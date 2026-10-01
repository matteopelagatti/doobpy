"""Getting started with doobpy.

Run with::

    python examples/getting_started.py

The companion R vignette is ``vignette("doobr")``.  Same algorithm, same
numbers; the API style differs deliberately (scikit-learn style here, S3 in R).
"""

import numpy as np

from doobpy import ScenarioModel, lm_model_fn, lm_predict_fn

# ---------------------------------------------------------------------------
# The problem
# ---------------------------------------------------------------------------
# Scenario generation asks for plausible future paths.  The usual recipe is to
# fit a forecasting model, take its residuals, and resample them around the
# forecast.  The second step is what breaks: the residuals are evaluated at the
# very observations used to fit the model, so they are systematically too small
# and carry structure that is an artefact of the fitting procedure.  Resample
# them and the scenario set is overconfident and injects predictability that is
# not in the data.
#
# doobpy never uses an in-sample residual.  The series is cut into contiguous
# folds, each fold is predicted by a model that never saw it, and innovations
# are resampled from the resulting bank of out-of-fold standardised residuals.

rng = np.random.default_rng(1)
n = 500
y = np.empty(n)
y[0] = 50.0
for t in range(1, n):
    y[t] = 50 + 0.7 * (y[t - 1] - 50) + rng.standard_normal()

# ---------------------------------------------------------------------------
# The shortest possible example
# ---------------------------------------------------------------------------
m = ScenarioModel(
    horizon=8,
    mean_model_fn=lm_model_fn,
    predict_mean_fn=lm_predict_fn,
    mlags=[1, 2],
    random_state=1,
).fit(y, n_paths_eval=100, md_kwargs={"method": "additive", "test": "F"})

print(m)
d = m.diagnostics()
print(f"  bank      : {m.bank.size} atoms, mean {m.bank.mean():.2e}, "
      f"variance {np.mean(m.bank ** 2):.6f}")
print(f"  MDH        : step 1 = {d['md']['step1']:.4f}, step 2 = {d['md']['step2']:.4f}")
print(f"  mean scores: ES = {d['mean_es']:.4f}, VS = {d['mean_vs']:.4f}")

# The bank has mean exactly 0 and variance exactly 1 by construction.  The two
# MDH p-values test the two estimation steps.  The scores come from simulating
# each fold from models that never saw it.

# Simulating is a separate, cheap step: fitting costs 2K+2 model fits plus the
# diagnostics, after which paths and trees are cheap at any size.
paths = m.simulate(n_paths=500, random_state=2)
print("\n", paths)
print("quantiles of the terminal step:",
      np.round(paths.quantiles()[:, -1], 3))

# ---------------------------------------------------------------------------
# Supplying your own learner
# ---------------------------------------------------------------------------
# Any learner works.  Note the BATCH predict contract in Python:
#
#     model_fn(y, y_lags, xreg)        -> model
#     predict_fn(model, lags_mat, xreg) -> array
#
# ``lags_mat`` is (n, p).  This is the one intentional divergence from doobr,
# which keeps a single-row contract because users have adapters written against
# it; it is why the Python simulation engine is vectorised over paths.


def quad_model_fn(y, y_lags, xreg=None):
    """Least squares, quadratic in the lags."""
    parts = [np.ones((len(y), 1)), y_lags, y_lags ** 2]
    if xreg is not None:
        parts.append(np.asarray(xreg, dtype=float))
    X = np.column_stack(parts)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def quad_predict_fn(model, lags_mat, xreg=None):
    lags_mat = np.atleast_2d(lags_mat)
    parts = [np.ones((lags_mat.shape[0], 1)), lags_mat, lags_mat ** 2]
    if xreg is not None:
        parts.append(np.atleast_2d(xreg))
    out = np.column_stack(parts) @ model
    return float(out[0]) if out.shape[0] == 1 else out


m2 = ScenarioModel(
    horizon=8,
    mean_model_fn=lm_model_fn, predict_mean_fn=lm_predict_fn, mlags=[1, 2],
    variance_model_fn=quad_model_fn, predict_variance_fn=quad_predict_fn,
    vlags=[1], var_target="logabs",
    random_state=1,
).fit(y, n_paths_eval=100, md_kwargs={"method": "additive", "test": "F"})
print("\n", m2)

# ---------------------------------------------------------------------------
# The scale constant: the detail that looks cosmetic and is not
# ---------------------------------------------------------------------------
# With var_target="logabs" the conditional-scale model is fitted to log|e|,
# which is positive by construction and needs only Var(log|eta|) < inf rather
# than a fourth moment.  But least squares on log|eps| estimates
# log(sigma) + kappa, with kappa = E log|eta| ~ -0.635 for Gaussian
# innovations, so exponentiating the fit understates the standard deviation by
# a factor of about two.
print(f"\nc_hat = {m2.c_hat:.4f}, kappa_hat = {m2.kappa_hat:+.4f}, "
      f"implied factor = {np.exp(m2.kappa_hat):.4f}")

# c_hat removes that without knowing the innovation distribution -- and it is
# CARRIED INTO the conditional variance, not used to normalise the bank.
# Normalising the bank alone would destroy a self-correction: if v_hat is
# biased by a constant factor, the raw standardised residuals absorb it and the
# product sqrt(v) z is correctly scaled, whereas after normalising the bank the
# whole scale rests on the variance model.  The constant has to move from one to
# the other.  See DECISIONS.md section 1 -- getting this wrong inflated the
# simulated scale 75-fold on one real series.

# ---------------------------------------------------------------------------
# Working in logs
# ---------------------------------------------------------------------------
z = np.exp(np.cumsum(rng.normal(0, 0.02, 400)) + 5)
m3 = ScenarioModel(
    horizon=10,
    mean_model_fn=lm_model_fn, predict_mean_fn=lm_predict_fn, mlags=[1],
    transform="log", difference=True, random_state=1,
).fit(z, n_paths_eval=100, md_kwargs={"method": "additive", "test": "F"})
p3 = m3.simulate(n_paths=500, random_state=3)
print("\npaths are returned on the original scale:",
      np.round([p3.paths.min(), p3.paths.max()], 2))

# Simulating in logs and exponentiating is exactly right: simulation is a
# statement about the conditional law, and laws transform by change of
# variables.  No correction is involved.  What changes is the LABEL -- exp(mu)
# is the conditional median, not the mean.  The mean is exp(mu) times the
# smearing factor, which the ensemble already reproduces:
print("smearing factor at steps 1, 5, 10:",
      np.round(p3.smearing[[0, 4, 9]], 5))

# One consequence: the rank histogram is invariant to a monotone transformation
# because ranks are, whereas the energy, variogram and band-depth statistics are
# not.  Reporting those three requires naming a scale.

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
d2 = m2.diagnostics()
print("\nMDH p-values:", {k: round(v, 4) for k, v in d2["md"].items()})

# Step 1 tests E[eps_t | F_{t-1}] = 0: has the conditional mean captured all
# predictable structure in the level?  Step 2 tests E[eps_t^2 - v_t | F_{t-1}]
# = 0: has the conditional scale removed all predictable structure from the
# squared residuals?  A pipeline that passes the first and fails the second
# produces paths with the right drift and the wrong spread -- and, as
# examples/electricity.py shows on real data, the energy score will not tell
# you.
#
# These are not tests of zero autocorrelation.  They regress the series on
# B-spline transforms of its lagged values mapped to the empirical copula
# scale, so they have power against nonlinear predictable structure that a
# Ljung-Box test cannot see.

cal = d2["calibration"]
print("calibration:",
      {"rank": round(cal["rank"]["pval"], 4),
       "perm_es": round(cal["perm_es"]["fisher_pval"], 4),
       "perm_vs": round(cal["perm_vs"]["fisher_pval"], 4),
       "band": round(cal["band"]["fisher_pval"], 4)})

# The rank histogram is marginal: U-shaped means too little spread, hump-shaped
# too much.  The permutation tests are exact in finite samples by
# exchangeability.  Band depth is a path-level test, and a p-value near ONE is
# itself a diagnosis -- the realised path is more central than the simulated
# ones, i.e. the ensemble is too dispersed as a trajectory even if each
# marginal looks fine.
#
# The pooled rank test is mildly liberal: it treats ranks at adjacent steps
# within a fold as independent when they are positively dependent, and under a
# correctly specified model rejects 12-14% of the time at a nominal 5%.  Read it
# against a baseline, not against 0.05.

# ---------------------------------------------------------------------------
# Scenario trees
# ---------------------------------------------------------------------------
# For a multistage stochastic program the flat ensemble is replaced by a tree.
# doobpy branches on the MARTINGALE COMPONENT, so the tree inherits the Doob
# decomposition node by node.
tree = m.simulate_tree(branching=[5, 4, 3, 2, 2, 2, 2, 2])
print("\n", tree)

# At every non-leaf node sum(q e) == 0 and sum(q e^2) == 1 exactly, so the
# conditional mean on the tree equals the model forecast and the conditional
# variance equals the fitted one -- to machine precision.  Both are checkable
# here because this fit is homoskedastic, so the conditional scale is a known
# constant.
s = m.spec_
w_tail = s.w[-int(max(s.mlags)):]
lags = w_tail[len(w_tail) - s.mlags]
mu = float(np.atleast_1d(s.predict_mean_fn(s.trained["mean"], lags[None, :], None))[0])
sd1 = s.c_hat * min(max(np.sqrt(s.const_v), s.s_lo), s.s_hi)

ch = tree.stage(1)
e = (ch["value_model"] - mu) / sd1
print(f"mean identity: {np.sum(ch['cond_prob'] * e):+.3e}")
print(f"var  identity: {np.sum(ch['cond_prob'] * e ** 2) - 1:+.3e}")

# This is the property that makes the tree usable for intertemporal decisions:
# it introduces no spurious predictability at any node.  Tree size is
# prod(branching) leaves, so it grows fast; simulate_tree refuses anything above
# max_nodes with a message telling you how big you asked for.

# ---------------------------------------------------------------------------
# What the method assumes
# ---------------------------------------------------------------------------
# Two assumptions that are easy to miss.
#
# A pooled innovation bank requires a LOCATION-SCALE structure.  The martingale
# property controls the first conditional moment and the scale model the second,
# but drawing from a single bank identically across states is valid only if the
# conditional law has a shape that does not depend on the state.  A martingale
# difference with unit conditional variance can still have state-dependent
# skewness or tail index.  Martingale-difference plus correct conditional
# variance is necessary but not sufficient.
#
# The regressors must be DETERMINISTIC over the simulation span.  If a regressor
# is genuinely stochastic, what you get is the law conditional on a given
# regressor path, not the predictive law.  examples/electricity.py returns to
# this with a real covariate.
#
# DESIGN.md has the full specification; DECISIONS.md records the non-obvious
# choices and the failures that prompted them.
