"""Martingale-difference and calibration diagnostics.

All of these operate on out-of-fold quantities, so none is inflated by
in-sample optimism.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as _st

from ._core import fisher_combine
from .scores import es_score, vs_score

__all__ = ["md_test", "calibration_tests"]


def _bspline_basis(u, df):
    """Cubic B-spline basis on [0, 1] with ``df`` columns, no intercept."""
    from scipy.interpolate import BSpline

    deg = 3
    n_int = max(df - deg, 0)
    qs = np.linspace(0, 1, n_int + 2)[1:-1] if n_int > 0 else np.array([])
    knots = np.concatenate([np.zeros(deg + 1), qs, np.ones(deg + 1)])
    n_basis = len(knots) - deg - 1
    out = np.empty((u.size, n_basis))
    for j in range(n_basis):
        c = np.zeros(n_basis)
        c[j] = 1.0
        out[:, j] = BSpline(knots, c, deg, extrapolate=False)(np.clip(u, 0, 1))
    out = np.nan_to_num(out)
    return out[:, 1:] if n_basis > df else out


def md_test(y, lags=None, zero_mean=True, df=3, q=3, method="additive",
            test="F", B=499, random_state=None):
    """Martingale-difference hypothesis test.

    Regresses ``y`` on B-spline transforms of its lagged values mapped to the
    empirical copula scale.  Stronger than a test of zero autocorrelation: it
    has power against nonlinear predictable structure, and the copula transform
    makes it invariant to monotone transformations.

    In the scenario-generation pipeline this is applied to both estimation
    steps: to the out-of-fold residuals, and to the squared residuals net of the
    fitted conditional variance.

    Returns the p-value, or ``None`` if the design is singular.
    """
    rng = np.random.default_rng(random_state)
    y = np.asarray(y, dtype=float)
    n = y.size
    if lags is None:
        lags = np.arange(1, max(1, int(np.floor(n ** 0.3))) + 1)
    lags = np.asarray(lags, dtype=int)

    M = int(lags.max())
    n_obs = n - M
    if n_obs <= lags.size + 2:
        return None
    y_vec = y[M:]
    Z = np.column_stack([y[M - L:n - L] for L in lags])

    def copula(col):
        return _st.rankdata(col) / (n_obs + 1)

    if method in ("additive", "tensor"):
        base = np.column_stack([_bspline_basis(copula(Z[:, i]), df)
                                for i in range(Z.shape[1])])
        if method == "tensor" and base.shape[1] > 1:
            i, j = np.triu_indices(base.shape[1], 1)
            X = np.column_stack([np.ones(n_obs), base, base[:, i] * base[:, j]])
        else:
            X = np.column_stack([np.ones(n_obs), base])
    else:
        U = np.column_stack([copula(Z[:, i]) for i in range(Z.shape[1])])
        P = U @ rng.standard_normal((Z.shape[1], q))
        X = np.column_stack([np.ones(n_obs)] +
                            [_bspline_basis(copula(P[:, j]), df) for j in range(q)])

    if zero_mean:
        rss0, df0, e0 = float(np.sum(y_vec ** 2)), n_obs, y_vec
    else:
        c = y_vec - y_vec.mean()
        rss0, df0, e0 = float(np.sum(c ** 2)), n_obs - 1, c

    beta, *_ = np.linalg.lstsq(X, y_vec, rcond=None)
    resid = y_vec - X @ beta
    rank = np.linalg.matrix_rank(X)
    rss1 = float(np.sum(resid ** 2))
    df1 = n_obs - rank
    df_num = df0 - df1
    if df_num <= 0 or df1 <= 0 or rss1 <= 1e-10:
        return None

    if test == "F":
        f = ((rss0 - rss1) / df_num) / (rss1 / df1)
        return float(_st.f.sf(f, df_num, df1))
    if test == "Chisq":
        return float(_st.chi2.sf(n_obs * np.log(rss0 / rss1), df_num))
    if test == "HC3":
        XtX_inv = np.linalg.pinv(X.T @ X)
        h = np.clip(np.einsum("ij,jk,ik->i", X, XtX_inv, X), 0, 0.9999)
        omega = resid / (1 - h)
        meat = (X * omega[:, None]).T @ (X * omega[:, None])
        V = XtX_inv @ meat @ XtX_inv
        bs, Vs = (beta, V) if zero_mean else (beta[1:], V[1:, 1:])
        wald = float(bs @ np.linalg.pinv(Vs) @ bs)
        return float(_st.f.sf(wald / df_num, df_num, df1))

    # WildBoot
    f_obs = ((rss0 - rss1) / df_num) / (rss1 / df1)
    Q, _ = np.linalg.qr(X)
    boot = np.empty(B)
    for b in range(B):
        v = rng.choice([-1.0, 1.0], n_obs)
        y_star = e0 * v if zero_mean else y_vec.mean() + e0 * v
        rss0_s = (float(np.sum(y_star ** 2)) if zero_mean
                  else float(np.sum((y_star - y_star.mean()) ** 2)))
        r_s = y_star - Q @ (Q.T @ y_star)
        rss1_s = float(np.sum(r_s ** 2))
        boot[b] = ((rss0_s - rss1_s) / df_num) / (rss1_s / df1)
    return float(np.mean(boot >= f_obs))


def calibration_tests(windows, vs_p=0.5, alpha=0.05):
    """Three complementary tests of whether the realised path is distinguishable
    from the simulated ensemble, combined across folds by Fisher's method.

    ``windows`` is a list of arrays, one per fold, with column 0 the realised
    path and the rest the simulated ones.

    The **rank histogram** is marginal and blind to temporal dependence; note
    that it is invariant to a monotone transformation of the series whereas the
    other two are not.  The **permutation tests** on the energy and variogram
    scores are exact in finite samples by exchangeability.  **Band depth** is a
    path-level test; a p-value near one means the realised path is *more*
    central than the simulated ones, i.e. the ensemble is too dispersed.

    The pooled rank test treats ranks at adjacent steps within a fold as
    independent when they are positively dependent, so it is mildly liberal:
    read it against a baseline from a correctly specified model, not against the
    nominal level.
    """
    windows = list(windows)
    if not windows:
        raise ValueError("no evaluation windows")
    m = windows[0].shape[1] - 1

    ranks = np.concatenate([
        np.array([np.sum(W[t, 1:] < W[t, 0]) + 1 for t in range(W.shape[0])])
        for W in windows])
    nb = min(m + 1, 10)
    edges = np.linspace(0.5, m + 1.5, nb + 1)
    obs, _ = np.histogram(ranks, bins=edges)
    chi2, p_rank = _st.chisquare(obs)

    def perm(kind):
        ps = []
        for W in windows:
            a, S = W[:, 0], W[:, 1:]
            f = ((lambda o, d: es_score(o, d)) if kind == "ES"
                 else (lambda o, d: vs_score(o, d, p=vs_p)))
            s_obs = f(a, S)
            s_sim = [f(S[:, j], np.column_stack([np.delete(S, j, axis=1), a]))
                     for j in range(S.shape[1])]
            ps.append((np.sum(np.asarray(s_sim) >= s_obs) + 1) / (S.shape[1] + 1))
        ps = np.asarray(ps)
        stat, df, pv = fisher_combine(ps)
        return {"pvalues": ps, "fisher_stat": stat, "fisher_df": df,
                "fisher_pval": pv, "reject": pv < alpha}

    p_band = []
    for W in windows:
        a, S = W[:, 0], W[:, 1:]
        ctr = S.mean(axis=1)
        d_sim = np.sqrt(np.sum((S - ctr[:, None]) ** 2, axis=0))
        d_obs = np.sqrt(np.sum((a - ctr) ** 2))
        p_band.append((np.sum(d_sim >= d_obs) + 1) / (S.shape[1] + 1))
    p_band = np.asarray(p_band)
    bstat, bdf, bpv = fisher_combine(p_band)

    return {
        "rank": {"ranks": ranks, "chi2": float(chi2), "pval": float(p_rank),
                 "reject": p_rank < alpha},
        "perm_es": perm("ES"),
        "perm_vs": perm("VS"),
        "band": {"pvalues": p_band, "fisher_stat": bstat, "fisher_df": bdf,
                 "fisher_pval": bpv, "reject": bpv < alpha},
        "n_folds": len(windows), "n_paths": m, "alpha": alpha,
    }
