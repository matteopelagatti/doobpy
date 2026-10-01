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

import numpy as np

__all__ = ["lm_model_fn", "lm_predict_fn", "make_rf", "rf_predict_fn",
           "make_svm", "svm_predict_fn", "make_xgb", "xgb_predict_fn"]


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
