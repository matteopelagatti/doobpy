"""Applied example: Italian daily electricity load.

Run with::

    python examples/electricity.py

The companion R vignette is ``vignette("electricity", package = "doobr")`` and
reports the same findings on the same data.

The reason to run the method on this series rather than a simulated one is that
here it finds things.  Two of them are worth the whole example: a calendar
specification that *improves every score while being demonstrably wrong*, and a
conditional-scale target that improves the step-2 test by eighteen orders of
magnitude while barely moving the energy score.  Neither is visible without the
martingale-difference tests.
"""

import numpy as np

from doobpy import (ScenarioModel, calibration_tests, dummies, lm_model_fn,
                    lm_predict_fn, load_itaload)

d = load_itaload()
y = d["load"]
n = y.size
H = 7                                   # one week ahead
train = slice(0, n - H)
test = slice(n - H, n)
MLAGS = list(range(1, 15))

print(f"itaload: {n} days, {d['date'][0]} to {d['date'][-1]}, "
      f"mean {y.mean() / 1e3:.0f} GWh, cv {y.std() / y.mean():.3f}")

# ---------------------------------------------------------------------------
# Three calendars
# ---------------------------------------------------------------------------
# The calendar is deterministic and known arbitrarily far ahead, which is what
# the method requires of a regressor.  We try three versions, in increasing
# order of care.


def shift(x, k):
    """Shift by k steps, zero-padded (k > 0 moves the series forward in time)."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    if k > 0:
        out[k:] = x[:-k]
    elif k < 0:
        out[:k] = x[-k:]
    else:
        out[:] = x
    return out


dow = dummies(d["dow"], 7)                       # 6 columns, Monday is the base
hol = d["holiday"].astype(float)

X_dow = dow
X_hol = np.column_stack([dow, hol, d["bridge"].astype(float)])
X_full = np.column_stack([X_hol, shift(hol, -1), shift(hol, 1)])


def fit_mean(Xm, **kw):
    return ScenarioModel(
        horizon=H, mean_model_fn=lm_model_fn, predict_mean_fn=lm_predict_fn,
        mlags=MLAGS, random_state=1, **kw
    ).fit(y[train], xreg=Xm[train], n_paths_eval=100,
          md_kwargs={"method": "additive", "test": "F"})


def row(m):
    e = m.oof_resid[m.bank_idx]
    e0 = e - e.mean()
    ac = lambda k: float(np.sum(e0[k:] * e0[:-k]) / np.sum(e0 ** 2))
    dg = m.diagnostics()
    return dict(resid_sd=e.std(ddof=1), acf1=ac(1), acf7=ac(7),
                p_step1=dg["md"]["step1"], p_step2=dg["md"]["step2"],
                ES=dg["mean_es"], VS=dg["mean_vs"])


def table(rows):
    keys = list(next(iter(rows.values())).keys())
    w = max(len(k) for k in rows) + 2
    print("".join([" " * w] + [f"{k:>12}" for k in keys]))
    for name, r in rows.items():
        cells = []
        for k in keys:
            v = r[k]
            cells.append(f"{v:>12.3g}" if abs(v) < 1e-3 or abs(v) >= 1e5
                         else f"{v:>12.4g}")
        print(f"{name:<{w}}" + "".join(cells))


m_dow = fit_mean(X_dow)
m_hol = fit_mean(X_hol)
m_full = fit_mean(X_full)

print("\n--- step 1: three calendars ---")
table({"weekday only": row(m_dow),
       "+ holiday same day": row(m_hol),
       "+ holiday spillover": row(m_full)})

# Read the second row against the first.  Adding the holiday and bridge dummies
# cuts the residual standard deviation by 27% and the energy score by 14%.  On
# any fit or scoring criterion it is an improvement, and a large one.
#
# The step-1 martingale-difference test says it is a disaster: the p-value falls
# from 2.6e-03 to 9.5e-32 and the residual lag-1 autocorrelation jumps from
# 0.004 to 0.399.  Something that looks like a better model has acquired a gross
# violation of the property the whole method rests on.
#
# The diagnosis is in the structure of Italian holidays.  They cluster --
# Christmas to Epiphany, the 25 April / 1 May pair, mid-August -- and load stays
# depressed on the days AROUND a marked holiday, not only on the holiday itself.
# A same-day indicator removes the large central drop and leaves the shoulders
# behind as a run of correlated residuals.  The third row allows the effect to
# spill one day either side: the lag-1 autocorrelation returns to 0.041, the
# step-1 p-value recovers by twenty-four orders of magnitude, AND the residual
# standard deviation falls a further 20%.  The test did not trade fit for
# correctness; it pointed at a genuinely missing feature.
#
# This is the case for testing rather than scoring.  The energy score ranked the
# broken calendar above the bare one.  It was not wrong to do so -- the broken
# calendar does predict better -- but a scenario generator built on it resamples
# innovations that are 40% predictable from their own past, which is precisely
# what must not happen.
#
# WHAT IS LEFT OVER.  The best calendar still leaves a lag-7 autocorrelation of
# 0.23 and a step-1 p-value of 5e-08.  This is real and we have not removed it:
# annual harmonics, day-of-week by season interactions, a linear trend, lags up
# to 28, and heating and cooling degree days from the packaged temperature
# series each leave it between 0.22 and 0.26.  The practical consequence is that
# the innovation bank still contains predictable structure at the weekly lag, so
# the simulated paths understate how much a week-ahead outcome can be
# anticipated.  The ensembles below are usable but not innocent.

# ---------------------------------------------------------------------------
# Step 2: the conditional scale
# ---------------------------------------------------------------------------
# One thing to understand before setting n_folds.  The conditional-scale model
# is trained on OUT-OF-FOLD residuals, because in-sample residuals are exactly
# what the method exists to avoid.  So the step-2 training sample is the
# innovation bank -- n_folds * horizon observations -- not the length of the
# series.  Leave n_folds at its default and the series is partitioned
# exhaustively.
print(f"\nn_folds = {m_full.n_folds_}, bank = {m_full.bank.size}, "
      f"series = {m_full.spec_.w.size}")

# Cutting n_folds to 8 to save time would leave 49 observations to fit a
# 13-parameter scale model, and the fitted variances come out wild -- on this
# series that alone drives c_hat above 7.  If the scale model misbehaves, check
# the bank size first.


def fit_scale(vt):
    return ScenarioModel(
        horizon=H, mean_model_fn=lm_model_fn, predict_mean_fn=lm_predict_fn,
        mlags=MLAGS, variance_model_fn=lm_model_fn,
        predict_variance_fn=lm_predict_fn, vlags=[1, 7], var_target=vt,
        random_state=1,
    ).fit(y[train], xreg=X_full[train], n_paths_eval=100,
          md_kwargs={"method": "additive", "test": "F"})


m_sq = fit_scale("squared")
m_la = fit_scale("logabs")

print("\n--- step 2: three conditional-scale targets ---")
for name, m in (("constant", m_full), ("squared", m_sq), ("logabs", m_la)):
    dg = m.diagnostics()
    print(f"{name:<10} c_hat={m.c_hat:7.4f} kappa={m.kappa_hat:8.4f} "
          f"failures={m.n_scale_failures:4d} p_step2={dg['md']['step2']:10.3g} "
          f"ES={dg['mean_es']:9.0f}")

# The mirror image of the calendar story.  The energy score separates the three
# fits by about 1%.  By that measure there is nothing to choose.  The step-2 test
# separates them by eighteen orders of magnitude -- 2.7e-23 for the homoskedastic
# fit against 2.8e-05 for logabs.  The squared-residual target is WORSE than no
# scale model at all on this series.
#
# Two mechanisms, both visible in the table.
#
# (1) Least squares on squared residuals has no sign constraint, so at some
# states the fitted variance lands at or below zero.  Those states are EXCLUDED
# from the innovation bank rather than clipped into it.  Exclusion matters more
# than it looks: c_hat is a root-mean-square and is not robust, so a state whose
# fitted variance is near zero against an ordinary residual produces an enormous
# standardised residual, and a handful of those dominate the constant.  An
# earlier implementation clipped them in, which on this series drove c_hat to
# 8.67 and inflated the mean energy score from 230,247 to 753,751 -- a 75-fold
# inflation of the simulated scale, with every diagnostic computed on the
# normalised bank still passing.  Winsorising the standardised residuals was
# tried as an alternative and is wrong: it trims the tails of the innovation
# distribution, which is exactly what a scenario generator must reproduce.  The
# contamination comes from broken variance estimates, not from large residuals.
print(f"\nsquared: {m_sq.n_scale_failures} of "
      f"{m_sq.bank.size + m_sq.n_scale_failures} states excluded; "
      f"sigma in [{m_sq.sigma_range[0]:.0f}, {m_sq.sigma_range[1]:.0f}]")

# (2) Fitting log|e| is positive by construction, so logabs has nothing to
# exclude, and it needs only Var(log|eta|) finite rather than a fourth moment.
# The price is a multiplicative bias: least squares on log|eps| estimates
# log(sigma) + kappa with kappa = E log|eta|, about -0.635 for Gaussian
# innovations.
print(f"logabs : kappa_hat = {m_la.kappa_hat:.4f}, "
      f"implied factor = {np.exp(m_la.kappa_hat):.4f}, c_hat = {m_la.c_hat:.4f}")

# kappa_hat of -0.86 is more negative than the Gaussian value, consistent with
# innovations heavier-tailed than normal.  Exponentiating the fit without
# correction would understate the conditional standard deviation by a factor of
# 2.4.  c_hat removes that without knowing the innovation distribution -- and it
# is CARRIED INTO the conditional variance, not used to normalise the bank.
#
# A caveat on reading the step-2 column at all: the second test is a statement
# about e^2 - v GIVEN that the first step has produced genuine martingale
# differences.  Step 1 still rejects at 5e-08 here, so some of what step 2 sees
# may be mean misspecification arriving in the squared residuals.  The ranking of
# the three targets is informative; the absolute p-values are not clean.

# ---------------------------------------------------------------------------
# Calibration of the simulated paths
# ---------------------------------------------------------------------------
print("\n--- calibration ---")
print(f"{'':<10}{'p_rank':>12}{'p_energy':>12}{'p_variogram':>14}{'p_band':>12}")
for name, m in (("dow", m_dow), ("full", m_full), ("logabs", m_la)):
    c = m.diagnostics()["calibration"]
    print(f"{name:<10}{c['rank']['pval']:>12.3g}"
          f"{c['perm_es']['fisher_pval']:>12.3g}"
          f"{c['perm_vs']['fisher_pval']:>14.3g}"
          f"{c['band']['fisher_pval']:>12.3g}")

# The three blocks answer different questions, and here they disagree in an
# informative way.  The rank histogram rejects.  The permutation test on the
# energy score returns 0.93 and the band-depth test 0.90 -- and a p-value near
# ONE is itself a diagnosis, not a pass: it means the realised path is more
# central than the simulated ones, i.e. the ensemble is too dispersed as a
# trajectory.  Both findings point the same way: the mean model leaves
# predictable structure, that structure inflates the innovation bank, and the
# paths come out wider than the data warrants.  The signature is strongest
# exactly where the mean model is worst (the dow row).
#
# One caveat on the first column: the pooled rank test treats ranks at adjacent
# steps within a fold as independent when they are positively dependent, so it
# is mildly liberal -- under a correctly specified model it rejects 12-14% of the
# time at a nominal 5%.  Read it comparatively, as above, not against 0.05.

# ---------------------------------------------------------------------------
# The held-back week
# ---------------------------------------------------------------------------
# The future calendar is known, so it can be passed directly.
paths = m_la.simulate(n_paths=2000, newxreg=X_full[test], random_state=11)
qs = paths.quantiles((0.05, 0.25, 0.5, 0.75, 0.95)) / 1e3
act = y[test] / 1e3

print("\n--- held-back week (GWh) ---")
print(f"{'day':>4}{'q05':>9}{'q50':>9}{'q95':>9}{'realised':>10}{'pit':>7}")
pit = (paths.paths < y[test][:, None]).mean(axis=1)
for t in range(H):
    print(f"{t + 1:>4}{qs[0, t]:>9.1f}{qs[2, t]:>9.1f}{qs[4, t]:>9.1f}"
          f"{act[t]:>10.1f}{pit[t]:>7.3f}")

# Seven points say very little -- the out-of-fold calibration tests above are the
# assessment, because they average over 140 independent weeks.

# ---------------------------------------------------------------------------
# A scenario tree
# ---------------------------------------------------------------------------
# For a multistage stochastic program the flat ensemble is replaced by a tree
# that branches on the martingale component, so the Doob decomposition is
# inherited node by node.  The branching is front-loaded deliberately: early
# uncertainty is what a here-and-now decision must hedge, and the leaf count is
# the product of the branching vector, so late stages have to be thin.
tree = m_la.simulate_tree(branching=[5, 3] + [2] * (H - 2),
                          newxreg=X_full[test])
print("\n", tree)

# At the root the model forecast is computable directly, so the identity can be
# checked against it.
s = m_la.spec_
Mw = int(max(np.r_[s.mlags, s.vlags]))
w_tail = s.w[-Mw:]
lags = w_tail[len(w_tail) - s.mlags]
mu = float(np.atleast_1d(
    s.predict_mean_fn(s.trained["mean"], lags[None, :], X_full[test][:1]))[0])
ch = tree.stage(1)
tree_mean = float(np.sum(ch["cond_prob"] * ch["value_model"]))
print(f"root: tree mean {tree_mean:.6f}, model forecast {mu:.6f}, "
      f"abs error {abs(tree_mean - mu):.3e}")

# Deeper in the tree the conditional scale differs from node to node, but the
# ATOMS do not: the quantised innovation bank is shared by every node at a given
# stage.  So the standardised child deviations must coincide across all parents,
# which is checkable without knowing any node's conditional variance.
st2 = tree.stage(2)
pats = []
for p in np.unique(st2["parent"]):
    k = st2[st2["parent"] == p]
    dev = k["value_model"] - np.sum(k["cond_prob"] * k["value_model"])
    pats.append(dev / np.sqrt(np.sum(k["cond_prob"] * dev ** 2)))
pats = np.array(pats)
print("stage-2 atoms:", np.round(pats[0], 6))
print("max spread across the", len(pats), "parents:",
      f"{np.ptp(pats, axis=0).max():.3e}")

# The node-by-node verification of both moment identities, at every stage and
# under both the levels and the differenced recursion, is in the test suite.

# ---------------------------------------------------------------------------
# Why temperature is not in the model
# ---------------------------------------------------------------------------
X_temp = np.column_stack([X_full,
                          np.maximum(18 - d["temperature"], 0),
                          np.maximum(d["temperature"] - 21, 0)])
m_temp = fit_mean(X_temp)

print("\n--- temperature ---")
table({"no temperature": row(m_full), "with temperature": row(m_temp)})

# The energy score improves by 7% and the residual standard deviation by 3%.
# The step-1 p-value does not improve, which is the third appearance of the same
# lesson: a better score is not a better specification.
#
# The deeper problem is not statistical.  Those scores are the scores of
# simulations made GIVEN A KNOWN TEMPERATURE PATH, because the evaluation folds
# supply the realised temperature.  To simulate a genuine future you must pass
# newxreg, which means supplying a temperature path you do not have.  What comes
# out is then the conditional law of load given that path, not the predictive law
# of load.  The two differ by the variance contributed by temperature
# uncertainty, which for a week-ahead electricity forecast is not small.
#
# Three honest responses.  Use only deterministic regressors, as the main example
# does, and accept a wider but correct ensemble.  Condition deliberately on a
# named temperature scenario and report it as such, which is legitimate for
# stress testing.  Or model load and temperature jointly -- the multivariate
# extension, which is the right answer and is not yet implemented.  A
# single-equation method cannot resolve this, and a regressor whose future is
# unknown will always flatter the diagnostics while producing ensembles that are
# too narrow in use.

# ---------------------------------------------------------------------------
print("\n--- summary ---")
table({"bare": row(m_dow), "broken calendar": row(m_hol),
       "good calendar": row(m_full), "squared": row(m_sq), "logabs": row(m_la)})

# Four things to carry away.  A specification can improve every score while
# becoming grossly misspecified for simulation; only a test on the first
# estimation step catches it.  The second step needs its own test, because the
# energy score separates conditional-scale targets by 1% where the test
# separates them by eighteen orders of magnitude.  The logabs target avoids the
# sign problem of fitting squared residuals, at the cost of a constant that must
# be estimated and carried into the variance rather than discarded.  And a
# regressor is usable here only if its future path is genuinely known -- which,
# for weather, it is not.
