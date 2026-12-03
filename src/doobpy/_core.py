"""Numerical core, shared by the public classes.

Deliberately written to mirror ``doobr``'s R implementation step for step: the
two packages must reproduce the same golden fixture to 1e-8.  Before changing
anything here, read ``DESIGN.md`` (the shared specification) and ``DECISIONS.md``
(the non-obvious choices and the failures that prompted them).
"""

from __future__ import annotations

import warnings

import numpy as np

EPS = np.finfo(float).eps
LAM_CAP = 50.0  # hard cap on |log sigma| so exp() stays finite

TRANSFORMS = {
    "none": (lambda x: x, lambda x: x),
    "log": (np.log, np.exp),
    "sqrt": (np.sqrt, lambda x: x ** 2),
}


def check_transform(name, y):
    """Return the (forward, inverse) pair, validating that the data supports it."""
    if name not in TRANSFORMS:
        raise ValueError(f"transform must be one of {sorted(TRANSFORMS)}")
    if name == "log" and np.any(y <= 0):
        raise ValueError(
            "transform='log' needs a strictly positive series; "
            f"{int(np.sum(y <= 0))} value(s) are <= 0"
        )
    if name == "sqrt" and np.any(y < 0):
        raise ValueError("transform='sqrt' needs a non-negative series")
    return TRANSFORMS[name]


def residual_state(vlag_source, e):
    """Residual-based state of the conditional-scale model.

    ``vlag_source='sq_res'`` lags the squared residuals, ``'res'`` the signed
    ones.  The same map is applied to out-of-fold residuals when fitting and to
    the simulated innovations when simulating, so the two cannot disagree.
    """
    return e ** 2 if vlag_source == "sq_res" else e


def raw_variance(var_target, g):
    """Raw conditional variance from the conditional-scale learner's output.

    ``'squared'`` and ``'resid'`` learners return a variance, ``'logabs'`` a
    log standard deviation.
    """
    g = np.asarray(g, dtype=float)
    if var_target == "logabs":
        return np.exp(2.0 * np.clip(g, -LAM_CAP, LAM_CAP))
    return np.maximum(g, EPS)


def format_lags(lags):
    """``[1, 7, 8, 9, 10]`` -> ``'1, 7-10'``: runs of three or more collapse."""
    lags = sorted({int(x) for x in np.atleast_1d(lags)})
    runs, cur = [], [lags[0]]
    for x in lags[1:]:
        if x == cur[-1] + 1:
            cur.append(x)
        else:
            runs.append(cur)
            cur = [x]
    runs.append(cur)
    return ", ".join(f"{r[0]}-{r[-1]}" if len(r) >= 3 else ", ".join(map(str, r))
                     for r in runs)


def robust_sd(x):
    """MAD-based scale, with a root-mean-square fallback."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    s = 1.4826 * np.median(np.abs(x - np.median(x)))
    if not np.isfinite(s) or s <= 0:
        s = float(np.sqrt(np.mean((x - x.mean()) ** 2)))
    return float(s)


def build_lag_matrix(x, idx, lags):
    """(len(idx), len(lags)) matrix with column j equal to ``x[idx - lags[j]]``."""
    idx = np.asarray(idx, dtype=int)
    out = np.empty((idx.size, len(lags)), dtype=float)
    for j, lag in enumerate(lags):
        out[:, j] = x[idx - lag]
    return out


def as_1d(v, n):
    """Coerce a predict function's return value to a 1-D array of length ``n``."""
    a = np.atleast_1d(np.asarray(v, dtype=float)).ravel()
    if a.size == 1 and n > 1:
        a = np.repeat(a, n)
    if a.size != n:
        raise ValueError(f"predict function returned {a.size} values, expected {n}")
    return a


def fisher_combine(pvals):
    """Fisher's method for combining independent p-values.

    Returns ``(statistic, df, p_value)``.
    """
    from scipy import stats as st

    p = np.asarray(
        [q for q in np.ravel(pvals) if q is not None and np.isfinite(q)], dtype=float
    )
    if p.size == 0:
        return np.nan, 0, np.nan
    p = np.clip(p, 1e-300, 1.0)
    stat = -2.0 * float(np.sum(np.log(p)))
    df = 2 * p.size
    return stat, int(df), float(st.chi2.sf(stat, df))


def quantise_bank(bank, b):
    """Quantise the innovation bank into ``b`` atoms with probabilities.

    Atoms are the within-stratum means of ``b`` equiprobable strata, then
    recentred so that ``sum(q e) == 0`` and rescaled so that
    ``sum(q e^2) == 1``.  Both corrections are O(n^-1/2) and buy the exact
    finite-sample conditions the scenario tree needs.
    """
    b = int(b)
    if b < 2:
        raise ValueError("each stage needs at least 2 branches")
    z = np.sort(np.asarray(bank, dtype=float))
    n = z.size
    if n < b:
        raise ValueError(f"innovation bank has {n} atoms, cannot form {b} strata")
    cuts = np.floor(np.linspace(0, n, b + 1)).astype(int)
    atoms = np.array([z[cuts[i]:cuts[i + 1]].mean() for i in range(b)])
    probs = np.diff(cuts) / n
    atoms = atoms - np.sum(probs * atoms)
    s2 = float(np.sum(probs * atoms ** 2))
    if s2 <= 0:
        raise ValueError("degenerate quantisation of the innovation bank")
    return atoms / np.sqrt(s2), probs


def make_folds(usable, h, n_folds):
    """Partition the tail of ``usable`` into contiguous folds of length ``h``."""
    k_max = usable.size // h
    if k_max < 2:
        raise ValueError(
            f"only {k_max} fold(s) of length {h} fit in {usable.size} usable observations"
        )
    k = k_max if n_folds is None else int(min(n_folds, k_max))
    if k < 2:
        raise ValueError("n_folds must be at least 2")
    tail = usable[usable.size - k * h:]
    return [tail[i * h:(i + 1) * h] for i in range(k)]


def bank_and_scale(oof_resid, oof_vraw, idx, sigma_floor_frac, sigma_ceiling_mult):
    """Build the innovation bank and the scale constant.

    The bank has mean exactly 0 and variance exactly 1, and the constant is
    CARRIED INTO the conditional variance rather than discarded: normalising the
    bank alone would destroy the self-correction against a multiplicative bias in
    ``v_hat``.  States where the fitted scale leaves the admissible range are
    EXCLUDED from the bank rather than clipped into it -- they are states where
    the scale model failed, and because their standardised residual is typically
    enormous a handful of them would otherwise dominate the constant.  This drops
    broken variance estimates, not large residuals: the innovation tails survive.

    Returns ``(bank, bank_idx, c_hat, oof_var, (s_lo, s_hi), n_failures, z_raw)``.
    """
    sd_raw = np.sqrt(oof_vraw[idx])
    res_scale = robust_sd(oof_resid[idx])
    s_lo = float(sigma_floor_frac * res_scale)
    s_hi = float(sigma_ceiling_mult * max(np.quantile(sd_raw, 0.995), res_scale))
    if not (np.isfinite(s_lo) and np.isfinite(s_hi) and 0 < s_lo < s_hi):
        s_lo, s_hi = EPS, np.inf

    bad = (sd_raw < s_lo) | (sd_raw > s_hi)
    n_failures = int(bad.sum())
    oof_vraw = oof_vraw.copy()
    oof_vraw[idx] = np.clip(sd_raw, s_lo, s_hi) ** 2

    if bad.all():
        raise ValueError(
            "the conditional-scale model failed at every state; check the learner "
            "or use var_target='logabs'"
        )
    if bad.mean() > 0.5:
        warnings.warn(
            f"the fitted conditional scale was out of bounds at {100 * bad.mean():.0f}% "
            "of states; the bank is built from the remainder. This usually means the "
            "conditional-scale model is badly specified (a least-squares fit to "
            "squared residuals going negative is the common cause).",
            RuntimeWarning,
            stacklevel=2,
        )
    keep = idx[~bad]

    z_raw = oof_resid[keep] / np.sqrt(oof_vraw[keep])
    z0 = z_raw - z_raw.mean()
    c_hat = float(np.sqrt(np.mean(z0 ** 2)))
    if not np.isfinite(c_hat) or c_hat <= 0:
        raise ValueError("degenerate scale constant: the innovation bank has no dispersion")

    oof_var = np.full_like(oof_vraw, np.nan)
    oof_var[keep] = oof_vraw[keep] * c_hat ** 2
    return z0 / c_hat, keep, c_hat, oof_var, (s_lo, s_hi), n_failures, z_raw
