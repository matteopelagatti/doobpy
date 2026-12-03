"""Learner adapters.

Any learner works by supplying a matched pair with these signatures::

    model_fn(y, y_lags, xreg) -> model
    predict_fn(model, lags_mat, xreg) -> scalar or 1-D array

``lags_mat`` is 1-D for a single row and 2-D (n, p) for a batch; the batch form
is what the simulation engine uses, so a vectorised predictor is much faster
than a loop.  Stochastic learners take a ``seed``: an unseeded random forest
gives different diagnostics on every run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["lm_model_fn", "lm_predict_fn", "make_rf", "rf_predict_fn",
           "make_svm", "svm_predict_fn", "make_xgb", "xgb_predict_fn",
           "garch_model_fn", "make_garch", "garch_predict_fn", "GarchFit"]


def _design(lags, xreg, intercept=True):
    L = np.atleast_2d(np.asarray(lags, dtype=float))
    parts = ([np.ones((L.shape[0], 1))] if intercept else []) + [L]
    if xreg is not None:
        parts.append(np.atleast_2d(np.asarray(xreg, dtype=float)))
    return np.column_stack(parts)


def lm_model_fn(y, y_lags, xreg=None):
    """Ordinary least squares on an intercept, the lags and any regressors."""
    X = _design(y_lags, xreg)
    beta, *_ = np.linalg.lstsq(X, np.asarray(y, dtype=float), rcond=None)
    return beta


def lm_predict_fn(model, lags_mat, xreg=None):
    X = _design(lags_mat, xreg)
    out = X @ model
    return float(out[0]) if out.shape[0] == 1 else out


def make_rf(seed=None, **kwargs):
    """Return a seeded random-forest ``model_fn``."""
    def fn(y, y_lags, xreg=None):
        from sklearn.ensemble import RandomForestRegressor

        X = _design(y_lags, xreg, intercept=False)
        m = RandomForestRegressor(random_state=seed, **kwargs)
        m.fit(X, np.asarray(y, dtype=float))
        return m
    return fn


def rf_predict_fn(model, lags_mat, xreg=None):
    X = _design(lags_mat, xreg, intercept=False)
    out = model.predict(X)
    return float(out[0]) if out.shape[0] == 1 else out


def make_svm(**kwargs):
    """Return an SVR ``model_fn``."""
    def fn(y, y_lags, xreg=None):
        from sklearn.svm import SVR

        X = _design(y_lags, xreg, intercept=False)
        m = SVR(**kwargs)
        m.fit(X, np.asarray(y, dtype=float))
        return m
    return fn


svm_predict_fn = rf_predict_fn


def make_xgb(seed=None, **kwargs):
    """Return a seeded XGBoost ``model_fn``."""
    def fn(y, y_lags, xreg=None):
        import xgboost as xgb

        X = _design(y_lags, xreg, intercept=False)
        m = xgb.XGBRegressor(random_state=seed, verbosity=0, **kwargs)
        m.fit(X, np.asarray(y, dtype=float))
        return m
    return fn


xgb_predict_fn = rf_predict_fn


# ---------------------------------------------------------------- GARCH --

@dataclass
class GarchFit:
    """A (GJR-)GARCH(1,1) fitted by :func:`garch_model_fn`."""

    coef: dict
    persistence: float
    backcast: float
    p: int
    gjr: bool
    loglik: float
    converged: bool

    def __repr__(self):
        name = "GJR-GARCH" if self.gjr else "GARCH"
        cf = ", ".join(f"{k}={v:.6g}" for k, v in self.coef.items())
        return (f"{name}(1,1) by Gaussian QML, truncated at {self.p} lags: {cf}; "
                f"persistence {self.persistence:.4f}")


def _garch_variance(coef, E2, E2n, s2):
    """Truncated ARCH(infinity) form of the (GJR-)GARCH(1,1) variance.

    One value per row of the lag matrices; column j holds lag j + 1.
    """
    p = E2.shape[1]
    b = coef["beta"]
    wj = b ** np.arange(p)
    intercept = coef["omega"] * (1 - b ** p) / (1 - b) if b < 1 else coef["omega"] * p
    return (intercept + coef["alpha"] * (E2 @ wj) + coef["gamma"] * (E2n @ wj)
            + b ** p * s2)


def garch_model_fn(y, y_lags, xreg=None, gjr=False, options=None):
    """GARCH(1,1), or GJR-GARCH(1,1) with ``gjr=True``, by Gaussian QML.

    Use with ``var_target='resid'`` and ``vlag_source='res'``, so that it
    receives the signed first-step residuals as the response and their lags as
    the state, and with ``vlags=range(1, p + 1)`` for a truncation lag ``p``
    (the columns of ``y_lags`` must be lags 1, ..., p in that order).

    The single-row predict contract gives the learner a finite window of lagged
    residuals and no lagged variance, so the recursion is unrolled into its
    ARCH(infinity) form and truncated at ``p`` lags::

        sigma2_t = omega (1 - beta^p) / (1 - beta)
                   + sum_j beta^(j-1) (alpha + gamma 1{e_{t-j} < 0}) e_{t-j}^2
                   + beta^p s2

    with the remainder ``beta^p sigma2_{t-p}`` replaced by the mean squared
    residual ``s2`` (the usual backcast).  The truncation error is
    O(beta^p).  Every row carries its own window, so fitting needs no
    contiguous sample.  Constraints: omega > 0, alpha, beta, gamma >= 0,
    alpha + beta + gamma / 2 < 1.  ``xreg`` is accepted and ignored.
    """
    from scipy.optimize import minimize

    y = np.asarray(y, dtype=float)
    L = np.atleast_2d(np.asarray(y_lags, dtype=float))
    if not np.any(y < 0):
        raise ValueError("garch_model_fn needs the signed residuals: "
                         "use var_target='resid'")
    if not np.any(L < 0):
        raise ValueError("garch_model_fn needs lags of the signed residuals: "
                         "use vlag_source='res'")
    s2 = float(np.mean(y ** 2))
    y2, E2 = y ** 2, L ** 2
    E2n = E2 * (L < 0)

    def expit(x):
        return 1.0 / (1.0 + np.exp(-x))

    def unpack(th):
        pers = 0.9999 * expit(th[1])
        beta = pers * expit(th[2])
        rest = pers - beta
        alpha = rest * expit(th[3]) if gjr else rest
        gamma = 2 * (rest - alpha) if gjr else 0.0
        return {"omega": s2 * (1 - pers) * np.exp(th[0]), "alpha": float(alpha),
                "beta": float(beta), "gamma": float(gamma)}

    def nll(th):
        v = _garch_variance(unpack(th), E2, E2n, s2)
        if not np.all(np.isfinite(v)) or np.any(v <= 0):
            return 1e100
        return float(np.sum(np.log(v) + y2 / v))

    logit = lambda q: float(np.log(q / (1 - q)))  # noqa: E731
    th0 = np.array([0.0, logit(0.95 / 0.9999), logit(0.9)] + ([0.0] if gjr else []))
    opts = {"maxiter": 5000, "maxfev": 10000, "xatol": 1e-8, "fatol": 1e-10}
    opts.update(options or {})
    res = minimize(nll, th0, method="Nelder-Mead", options=opts)
    cf = unpack(res.x)
    return GarchFit(coef=cf,
                    persistence=cf["alpha"] + cf["beta"] + cf["gamma"] / 2,
                    backcast=s2, p=L.shape[1], gjr=gjr,
                    loglik=-0.5 * (res.fun + y.size * np.log(2 * np.pi)),
                    converged=bool(res.success))


def make_garch(gjr=False, options=None):
    """Return a GARCH ``model_fn``; ``gjr=True`` adds the leverage term."""
    def fn(y, y_lags, xreg=None):
        return garch_model_fn(y, y_lags, xreg, gjr=gjr, options=options)
    return fn


def garch_predict_fn(model, lags_mat, xreg=None):
    """Conditional variance from a :class:`GarchFit`; vectorised over rows."""
    L = np.atleast_2d(np.asarray(lags_mat, dtype=float))
    out = _garch_variance(model.coef, L ** 2, L ** 2 * (L < 0), model.backcast)
    return float(out[0]) if out.shape[0] == 1 else out
