"""The public object-oriented API.

``ScenarioModel`` follows the scikit-learn convention: hyperparameters go to
``__init__``, data goes to ``fit``, which returns ``self``.  The R companion
package ``doobr`` exposes the same algorithm in S3 style, as ``doob_fit()``
followed by ``simulate()``; the numbers must agree (see DESIGN.md section 8).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._core import (
    EPS,
    LAM_CAP,
    as_1d,
    bank_and_scale,
    build_lag_matrix,
    check_transform,
    format_lags,
    make_folds,
    quantise_bank,
    raw_variance,
    residual_state,
)
from .diagnostics import calibration_tests, md_test
from .scores import es_score, vs_score

__all__ = ["ScenarioModel", "PathEnsemble", "ScenarioTree"]


@dataclass
class PathEnsemble:
    """Simulated sample paths.

    Attributes
    ----------
    paths : ndarray, shape (horizon, n_paths)
        On the ORIGINAL scale.
    paths_model : ndarray
        The modelling-scale counterpart.
    smearing : ndarray, shape (horizon,)
        Per-step ratio between the ensemble mean on the original scale and the
        back-transform of the modelling-scale mean.  This is a descriptive
        feature of a skewed conditional law, not a bias: the ensemble already
        carries the correct conditional mean.  It is reported because
        ``inv(mu)`` is the conditional *median*, so a decision problem on the
        original scale should take its mean from the ensemble, or as
        ``inv(mu) * smearing``.
    """

    paths: np.ndarray
    paths_model: np.ndarray
    smearing: np.ndarray
    horizon: int
    n_paths: int
    transform: str = "none"

    def quantiles(self, q=(0.05, 0.25, 0.5, 0.75, 0.95)):
        """Pointwise quantiles of the ensemble, shape ``(len(q), horizon)``."""
        return np.quantile(self.paths, q, axis=1)

    def __repr__(self):
        return (f"PathEnsemble({self.horizon} steps x {self.n_paths} paths, "
                f"transform={self.transform!r})")


@dataclass
class ScenarioTree:
    """A scenario tree branching on the martingale component.

    At every non-leaf node the children satisfy ``sum(q e) == 0`` and
    ``sum(q e^2) == 1`` exactly, so the conditional expectation of the
    next-stage value equals the model forecast to machine precision.

    ``nodes`` is a structured array with fields ``id``, ``parent``, ``stage``,
    ``value``, ``value_model``, ``cond_prob`` and ``prob``.
    """

    nodes: np.ndarray
    branching: np.ndarray
    horizon: int
    n_leaves: int
    transform: str = "none"

    def stage(self, t):
        """All nodes at stage ``t``."""
        return self.nodes[self.nodes["stage"] == t]

    def __repr__(self):
        return (f"ScenarioTree({self.horizon} stages, "
                f"branching={self.branching.tolist()}, {self.n_leaves} leaves, "
                f"{len(self.nodes)} nodes)")


@dataclass
class _Spec:
    """Everything ``simulate`` needs to continue the recursion."""

    mlags: np.ndarray
    vlags: np.ndarray
    has_var: bool
    predict_mean_fn: object
    predict_variance_fn: object
    transform: str
    difference: bool
    var_target: str
    vlag_source: str
    c_hat: float
    const_v: float
    s_lo: float
    s_hi: float
    fwd: object
    inv: object
    w: np.ndarray
    y_last: float
    sq_series: np.ndarray
    n_xreg: int
    res_series: np.ndarray = None
    tau: float = np.nan
    trained: dict = field(default_factory=dict)


class ScenarioModel:
    """Cross-fitted Doob scenario generation.

    Parameters
    ----------
    horizon : int
        Intended simulation horizon; also the default fold length, which is what
        makes a fold double as an evaluation window.
    mean_model_fn, predict_mean_fn, mlags
        Conditional-mean learner, its predictor, and its lag offsets.
    variance_model_fn, predict_variance_fn, vlags
        Conditional-scale learner.  ``None`` holds the conditional variance
        constant at the out-of-fold residual variance.
    transform : {'none', 'log', 'sqrt'}
        Applied to ``y`` before modelling; paths are mapped back automatically.
    difference : bool
        Model the first difference of the transformed series.
    var_target : {'squared', 'logabs', 'resid'}
        Response handed to the conditional-scale learner: the squared
        residuals, their log absolute value, or the signed first-step residuals
        themselves.  ``'resid'`` is for learners that choose their own loss --
        a GARCH-type model fitted by Gaussian QML such as
        :func:`garch_model_fn`, for instance.  With ``'squared'`` and
        ``'resid'`` the predict function returns a conditional *variance*;
        with ``'logabs'``, a log standard deviation.
    vlag_source : {'y', 'sq_res', 'res'}
        State of the conditional-scale model: lags of the modelling series,
        of the squared residuals, or of the signed residuals.  ``'y'`` keeps
        the state fully observed, which is what the asymptotic analysis
        assumes; ``'res'`` is what GARCH-type learners need (the sign is what
        an asymmetric, leverage term responds to).  With ``'sq_res'`` and
        ``'res'`` the lags are of out-of-fold residuals when fitting and of
        the simulated innovations when simulating.
    n_folds, fold_length, purge, trim_q
    sigma_floor_frac, sigma_ceiling_mult
        Operational form of the assumption that the conditional scale is bounded
        away from zero and from infinity.
    random_state : int, optional

    Notes
    -----
    Fitting costs ``2K+2`` model fits plus the diagnostics; paths and trees are
    cheap afterwards, at any size.
    """

    def __init__(
        self,
        horizon,
        mean_model_fn,
        predict_mean_fn,
        mlags,
        variance_model_fn=None,
        predict_variance_fn=None,
        vlags=None,
        transform="none",
        difference=False,
        var_target="squared",
        vlag_source="y",
        n_folds=None,
        fold_length=None,
        purge=None,
        trim_q=0.01,
        sigma_floor_frac=0.05,
        sigma_ceiling_mult=3.0,
        random_state=None,
    ):
        if var_target not in ("squared", "logabs", "resid"):
            raise ValueError("var_target must be 'squared', 'logabs' or 'resid'")
        if vlag_source not in ("y", "sq_res", "res"):
            raise ValueError("vlag_source must be 'y', 'sq_res' or 'res'")
        self.horizon = int(horizon)
        self.mean_model_fn = mean_model_fn
        self.predict_mean_fn = predict_mean_fn
        self.mlags = np.asarray(mlags, dtype=int)
        self.variance_model_fn = variance_model_fn
        self.predict_variance_fn = predict_variance_fn
        self.vlags = None if vlags is None else np.asarray(vlags, dtype=int)
        self.transform = transform
        self.difference = difference
        self.var_target = var_target
        self.vlag_source = vlag_source
        self.n_folds = n_folds
        self.fold_length = fold_length
        self.purge = purge
        self.trim_q = trim_q
        self.sigma_floor_frac = sigma_floor_frac
        self.sigma_ceiling_mult = sigma_ceiling_mult
        self.random_state = random_state
        self._fitted = False

    # ------------------------------------------------------------------ fit --
    def fit(self, y, xreg=None, evaluate=True, n_paths_eval=200,
            run_md_test=True, md_kwargs=None, var_test="standardised"):
        """Fit by purged K-fold cross-fitting.

        ``xreg`` has one row per observation of ``y``; future regressors are
        supplied to :meth:`simulate`, not here.

        ``var_test`` sets the form of the step-2 regressand. ``"standardised"``
        (the default) tests ``E[eps^2 / v - 1 | F] = 0``; ``"raw"`` tests
        ``E[eps^2 - v | F] = 0``. The two state the same null but are not the
        same test: with ``eps = sqrt(v) z``, the raw regressand has conditional
        variance ``v^2 Var(z^2)``, which varies with the state and hence with
        the lagged values the test regresses on, while the standardised one has
        the constant conditional variance ``Var(z^2)``. The raw form is badly
        oversized when the conditional variance varies strongly, and is kept
        only to reproduce results published before this became the default.
        Under a constant conditional variance the two differ by a constant
        factor and give the same p-value for a scale-invariant statistic.
        """
        rng = np.random.default_rng(self.random_state)
        md_kwargs = dict(md_kwargs or {})

        y = np.asarray(y, dtype=float)
        fwd, inv = check_transform(self.transform, y)
        y_t = fwd(y)
        w = np.diff(y_t) if self.difference else y_t.copy()
        n_w = w.size

        has_var = self.variance_model_fn is not None
        if has_var and (self.vlags is None or self.predict_variance_fn is None):
            raise ValueError("vlags and predict_variance_fn are required with "
                             "variance_model_fn")
        vlags = self.vlags if has_var else np.array([1], dtype=int)
        M_m, M_v = int(self.mlags.max()), int(vlags.max())

        if xreg is not None:
            xreg = np.asarray(xreg, dtype=float)
            if xreg.ndim == 1:
                xreg = xreg.reshape(-1, 1)
            if xreg.shape[0] != y.size:
                raise ValueError(
                    f"xreg must have one row per observation of y ({y.size}), "
                    f"got {xreg.shape[0]}")
            xreg_hist = xreg[1:, :] if self.difference else xreg
        else:
            xreg_hist = None

        def xr(idx):
            return None if xreg_hist is None else xreg_hist[np.asarray(idx, int), :]

        M = (M_m + M_v if (has_var and self.vlag_source in ("sq_res", "res"))
             else max(M_m, M_v) if has_var else M_m)
        purge = M if self.purge is None else int(self.purge)
        usable = np.arange(M, n_w, dtype=int)
        if usable.size < 3:
            raise ValueError("series too short for the requested lag structure")

        h = int(self.fold_length or self.horizon)
        folds = make_folds(usable, h, self.n_folds)
        K = len(folds)

        def train_idx(fold):
            lo, hi = fold[0] - purge, fold[-1] + purge
            return usable[(usable < lo) | (usable > hi)]

        # -- pass 1: out-of-fold conditional-mean residuals -------------------
        oof_resid = np.full(n_w, np.nan)
        mean_models = []
        for k, fold in enumerate(folds):
            tr = train_idx(fold)
            if tr.size <= self.mlags.size + 1:
                raise ValueError(f"fold {k}: training set too small after purging")
            m = self.mean_model_fn(w[tr], build_lag_matrix(w, tr, self.mlags), xr(tr))
            mean_models.append(m)
            pred = as_1d(self.predict_mean_fn(
                m, build_lag_matrix(w, fold, self.mlags), xr(fold)), fold.size)
            oof_resid[fold] = w[fold] - pred
        fitted_idx = np.sort(np.concatenate(folds))

        # -- pass 2: out-of-fold conditional scale ----------------------------
        oof_vraw = np.full(n_w, np.nan)
        var_models = [None] * K
        tau = np.nan
        const_v = np.nan

        if not has_var:
            const_v = float(np.var(oof_resid[fitted_idx], ddof=1))
            oof_vraw[fitted_idx] = max(const_v, EPS)
        else:
            if self.var_target == "squared":
                resp = oof_resid ** 2
            elif self.var_target == "resid":
                resp = oof_resid.copy()
            else:
                a = np.abs(oof_resid[fitted_idx])
                a = a[np.isfinite(a) & (a > 0)]
                tau = max(float(np.quantile(a, self.trim_q)) if a.size else EPS, EPS)
                resp = np.full(n_w, np.nan)
                resp[fitted_idx] = np.log(np.maximum(np.abs(oof_resid[fitted_idx]), tau))

            if self.vlag_source == "y":
                def vlag_of(i):
                    return build_lag_matrix(w, i, vlags)
                def keep_ok(i):
                    return i
            else:
                sq = np.full(n_w, np.nan)
                sq[fitted_idx] = residual_state(self.vlag_source, oof_resid[fitted_idx])
                def vlag_of(i):
                    return build_lag_matrix(sq, i, vlags)
                def keep_ok(i):
                    return np.asarray(
                        [j for j in i if np.all(np.isfinite(sq[np.asarray(j) - vlags]))],
                        dtype=int)

            oof_g = np.full(n_w, np.nan)
            for k, fold in enumerate(folds):
                tr = keep_ok(train_idx(fold))
                tr = tr[np.isfinite(resp[tr])]
                X = vlag_of(tr)
                ok = np.all(np.isfinite(X), axis=1)
                tr, X = tr[ok], X[ok]
                if tr.size <= vlags.size + 1:
                    raise ValueError(f"fold {k}: conditional-scale training set too small")
                vm = self.variance_model_fn(resp[tr], X, xr(tr))
                var_models[k] = vm
                fo = keep_ok(fold)
                oof_g[fo] = as_1d(
                    self.predict_variance_fn(vm, vlag_of(fo), xr(fo)), len(fo))

            valid = fitted_idx[np.isfinite(oof_g[fitted_idx])]
            oof_vraw[valid] = np.maximum(raw_variance(self.var_target, oof_g[valid]), EPS)
            fitted_idx = valid

        idx = fitted_idx[np.isfinite(oof_vraw[fitted_idx]) & np.isfinite(oof_resid[fitted_idx])]
        (bank, bank_idx, c_hat, oof_var, (s_lo, s_hi), n_fail, z_raw) = bank_and_scale(
            oof_resid, oof_vraw, idx, self.sigma_floor_frac, self.sigma_ceiling_mult)

        sq_series = np.where(np.isfinite(oof_resid), oof_resid ** 2, np.nan)
        res_series = np.where(np.isfinite(oof_resid), oof_resid, np.nan)

        # -- full-sample refit (scale on OUT-OF-FOLD responses) ---------------
        full_mean = self.mean_model_fn(
            w[usable], build_lag_matrix(w, usable, self.mlags), xr(usable))
        full_var = None
        if has_var:
            resp_full = {
                "squared": lambda: oof_resid[bank_idx] ** 2,
                "resid": lambda: oof_resid[bank_idx],
                "logabs": lambda: np.log(np.maximum(np.abs(oof_resid[bank_idx]), tau)),
            }[self.var_target]()
            Xf = build_lag_matrix(
                {"y": w, "sq_res": sq_series, "res": res_series}[self.vlag_source],
                bank_idx, vlags)
            good = np.all(np.isfinite(Xf), axis=1) & np.isfinite(resp_full)
            full_var = self.variance_model_fn(resp_full[good], Xf[good], xr(bank_idx[good]))

        self.spec_ = _Spec(
            mlags=self.mlags, vlags=vlags, has_var=has_var,
            predict_mean_fn=self.predict_mean_fn,
            predict_variance_fn=self.predict_variance_fn,
            transform=self.transform, difference=self.difference,
            var_target=self.var_target, vlag_source=self.vlag_source,
            c_hat=c_hat, const_v=const_v, s_lo=s_lo, s_hi=s_hi,
            fwd=fwd, inv=inv, w=w, y_last=float(y_t[-1]), sq_series=sq_series,
            n_xreg=0 if xreg_hist is None else xreg_hist.shape[1],
            res_series=res_series, tau=tau,
            trained={"mean": full_mean, "scale": full_var,
                     "fold_mean": mean_models, "fold_scale": var_models},
        )
        self.bank = bank
        self.bank_idx = bank_idx
        self.c_hat = c_hat
        self.kappa_hat = float(-np.log(c_hat)) if self.var_target == "logabs" else np.nan
        self.oof_resid = oof_resid
        self.oof_var = oof_var
        self.sigma_range = (s_lo, s_hi)
        self.n_scale_failures = n_fail
        self.folds = folds
        self.n_folds_ = K
        self.fold_length_ = h
        self.trim_tau = tau
        self._z_raw = z_raw
        self._xreg_hist = xreg_hist
        self._y_t = y_t
        self._rng = rng
        self._fitted = True

        if var_test not in ("standardised", "raw"):
            raise ValueError("var_test must be 'standardised' or 'raw'")
        self.md_ = {"step1": None, "step2": None, "var_test": var_test}
        if run_md_test:
            kw = dict(method="random", test="WildBoot", B=499)
            kw.update(md_kwargs)
            # The step-2 regressand is standardised by the fitted conditional
            # variance.  eps^2 - v has conditional variance proportional to
            # v^2, a function of the very lagged values the test regresses on;
            # eps^2/v - 1 has constant conditional variance.  See DECISIONS.md.
            e2 = oof_resid[bank_idx] ** 2
            step2 = (e2 / oof_var[bank_idx] - 1.0 if var_test == "standardised"
                     else e2 - oof_var[bank_idx])
            self.md_ = {
                "step1": md_test(oof_resid[bank_idx], **kw),
                "step2": md_test(step2, **kw),
                "var_test": var_test,
            }

        self.eval_ = self._evaluate(n_paths_eval) if evaluate else None
        return self

    # ------------------------------------------------------------- internals --
    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("call fit() before simulating")

    def _state_series(self):
        """History of the residual-based state of the scale model, or None."""
        s = self.spec_
        if not s.has_var or s.vlag_source == "y":
            return None
        return s.sq_series if s.vlag_source == "sq_res" else s.res_series

    def _recursion(self, mean_model, var_model, w_hist, q_hist, pool, eff_h,
                   n_paths, xreg_fut, scale_const, rng):
        # ``q_hist``: history of the residual-based state of the scale model
        # (squared or signed residuals, see residual_state), or None.
        s = self.spec_
        nh = w_hist.size
        wb = np.empty((nh + eff_h, n_paths))
        wb[:nh, :] = w_hist[:, None]
        res_state = q_hist is not None
        if res_state:
            nq = q_hist.size
            qb = np.empty((nq + eff_h, n_paths))
            qb[:nq, :] = q_hist[:, None]
        draws = rng.choice(pool, size=(eff_h, n_paths), replace=True)

        for t in range(eff_h):
            iy = nh + t
            ylag = wb[[iy - L for L in s.mlags], :].T
            xt = (np.tile(xreg_fut[t:t + 1, :], (n_paths, 1))
                  if xreg_fut is not None else None)
            mt = as_1d(s.predict_mean_fn(mean_model, ylag, xt), n_paths)

            if not s.has_var:
                v_raw = np.full(n_paths, max(s.const_v, EPS))
            else:
                vl = (wb[[iy - L for L in s.vlags], :].T if s.vlag_source == "y"
                      else qb[[nq + t - L for L in s.vlags], :].T)
                g = as_1d(s.predict_variance_fn(var_model, vl, xt), n_paths)
                g = np.where(np.isfinite(g), g, 0.0)
                v_raw = raw_variance(s.var_target, g)
            sd_t = scale_const * np.clip(np.sqrt(v_raw), s.s_lo, s.s_hi)
            wb[iy, :] = mt + sd_t * draws[t]
            if res_state:
                qb[nq + t, :] = residual_state(s.vlag_source, wb[iy, :] - mt)
        return wb[nh:nh + eff_h, :]

    def _to_original(self, raw, ref):
        s = self.spec_
        m = ref + np.cumsum(raw, axis=0) if s.difference else raw
        return m, s.inv(m)

    def _evaluate(self, n_paths):
        s = self.spec_
        rng = np.random.default_rng(self.random_state)
        windows, windows_model, es, vs = [], [], [], []
        q_all = self._state_series()
        for k, fold in enumerate(self.folds):
            start, eff_h = int(fold[0]), int(fold.size)
            keep = ~np.isin(self.bank_idx, fold)
            if keep.sum() >= 2:
                zk = self._z_raw[keep] - self._z_raw[keep].mean()
                ck = float(np.sqrt(np.mean(zk ** 2)))
                pool, scale = (zk / ck, ck) if np.isfinite(ck) and ck > 0 else (self.bank, s.c_hat)
            else:
                pool, scale = self.bank, s.c_hat
            raw = self._recursion(
                s.trained["fold_mean"][k], s.trained["fold_scale"][k],
                s.w[:start], None if q_all is None else q_all[:start],
                pool, eff_h, n_paths,
                None if self._xreg_hist is None else self._xreg_hist[start:start + eff_h, :],
                scale, rng)
            ref = self._y_t[start] if s.difference else 0.0
            pm, po = self._to_original(raw, ref)
            am = (self._y_t[start + 1:start + 1 + eff_h] if s.difference
                  else s.w[start:start + eff_h])
            ao = s.inv(am)
            windows_model.append(np.column_stack([am, pm]))
            windows.append(np.column_stack([ao, po]))
            es.append(es_score(ao, po))
            vs.append(vs_score(ao, po))
        es, vs = np.asarray(es), np.asarray(vs)
        return {"windows": windows, "windows_model": windows_model,
                "es": es, "vs": vs, "mean_es": float(es.mean()),
                "mean_vs": float(vs.mean()), "n_paths": n_paths}

    def _future_xreg(self, newxreg, horizon):
        s = self.spec_
        if s.n_xreg > 0:
            if newxreg is None:
                raise ValueError("newxreg is required: the model was fitted with regressors")
            newxreg = np.asarray(newxreg, dtype=float)
            if newxreg.ndim == 1:
                newxreg = newxreg.reshape(-1, 1)
            if newxreg.shape[0] < horizon:
                raise ValueError(f"newxreg needs at least {horizon} rows, "
                                 f"got {newxreg.shape[0]}")
            if newxreg.shape[1] != s.n_xreg:
                raise ValueError(f"newxreg has {newxreg.shape[1]} columns, the model "
                                 f"was fitted with {s.n_xreg}")
            return newxreg[:horizon, :]
        return None

    # ------------------------------------------------------------- simulate --
    def simulate(self, n_paths=100, horizon=None, newxreg=None, random_state=None):
        """Simulate a flat ensemble of sample paths.

        Returns a :class:`PathEnsemble` on the ORIGINAL scale.
        """
        self._check_fitted()
        s = self.spec_
        horizon = int(self.horizon if horizon is None else horizon)
        if horizon != self.fold_length_:
            import warnings as _w
            _w.warn(
                f"simulating {horizon} steps from a model whose evaluation folds are "
                f"{self.fold_length_} long; the calibration diagnostics validate the "
                f"{self.fold_length_}-step horizon only", stacklevel=2)
        xf = self._future_xreg(newxreg, horizon)
        rng = np.random.default_rng(
            self.random_state if random_state is None else random_state)
        raw = self._recursion(s.trained["mean"], s.trained["scale"], s.w,
                              self._state_series(),
                              self.bank, horizon, int(n_paths), xf, s.c_hat, rng)
        pm, po = self._to_original(raw, s.y_last)
        smear = (np.ones(horizon) if s.transform == "none"
                 else po.mean(axis=1) / s.inv(pm.mean(axis=1)))
        return PathEnsemble(po, pm, smear, horizon, int(n_paths), s.transform)

    def simulate_tree(self, branching, horizon=None, newxreg=None, max_nodes=100_000):
        """Build a scenario tree branching on the martingale component."""
        self._check_fitted()
        s = self.spec_
        horizon = int(self.horizon if horizon is None else horizon)
        branching = np.atleast_1d(np.asarray(branching, dtype=int))
        if branching.size == 1:
            branching = np.repeat(branching, horizon)
        if branching.size != horizon:
            raise ValueError(f"branching must have length 1 or {horizon}, "
                             f"got {branching.size}")
        n_leaves = int(np.prod(branching.astype(float)))
        n_nodes = int(np.sum(np.cumprod(branching.astype(float))))
        if n_nodes > max_nodes:
            raise ValueError(
                f"the requested tree has {n_nodes} nodes ({n_leaves} leaves), above "
                f"max_nodes={max_nodes}; reduce branching or raise max_nodes")
        xf = self._future_xreg(newxreg, horizon)

        Mw = int(max(list(s.mlags) + (list(s.vlags) if s.vlag_source == "y" else [0])))
        q_all = self._state_series()
        Mq = 0 if q_all is None else int(max(s.vlags))
        dt = np.dtype([("id", "i8"), ("parent", "i8"), ("stage", "i8"),
                       ("value", "f8"), ("value_model", "f8"),
                       ("cond_prob", "f8"), ("prob", "f8")])
        rows = [np.array([(1, -1, 0, float(s.inv(s.y_last)), s.y_last, 1.0, 1.0)], dtype=dt)]
        states = [{"w": s.w[-Mw:].copy(),
                   "q": q_all[-Mq:].copy() if Mq else np.empty(0),
                   "level": s.y_last, "prob": 1.0, "id": 1}]
        next_id = 2

        for t in range(horizon):
            atoms, probs = quantise_bank(self.bank, branching[t])
            xt = xf[t:t + 1, :] if xf is not None else None
            new_states, new_rows = [], []
            for st in states:
                ylag = st["w"][[-L for L in s.mlags]].reshape(1, -1)
                mt = float(as_1d(s.predict_mean_fn(s.trained["mean"], ylag, xt), 1)[0])
                if not s.has_var:
                    v_raw = max(s.const_v, EPS)
                else:
                    vl = (st["w"][[-L for L in s.vlags]] if s.vlag_source == "y"
                          else st["q"][[-L for L in s.vlags]]).reshape(1, -1)
                    g = float(as_1d(s.predict_variance_fn(s.trained["scale"], vl, xt), 1)[0])
                    if not np.isfinite(g):
                        g = 0.0
                    v_raw = float(raw_variance(s.var_target, g))
                sd_t = s.c_hat * float(np.clip(np.sqrt(v_raw), s.s_lo, s.s_hi))

                for j in range(len(atoms)):
                    inc = mt + sd_t * atoms[j]
                    lvl = st["level"] + inc if s.difference else inc
                    new_rows.append((next_id, st["id"], t + 1, float(s.inv(lvl)), lvl,
                                     probs[j], st["prob"] * probs[j]))
                    new_states.append({
                        "w": np.append(st["w"][1:], inc),
                        "q": (np.append(st["q"][1:], residual_state(s.vlag_source, inc - mt))
                              if Mq else np.empty(0)),
                        "level": lvl, "prob": st["prob"] * probs[j], "id": next_id})
                    next_id += 1
            rows.append(np.array(new_rows, dtype=dt))
            states = new_states

        return ScenarioTree(np.concatenate(rows), branching, horizon,
                            n_leaves, s.transform)

    # ---------------------------------------------------------- diagnostics --
    def diagnostics(self, alpha=0.05):
        """Martingale-difference p-values and the calibration tests."""
        self._check_fitted()
        out = {"md": dict(self.md_), "c_hat": self.c_hat,
               "kappa_hat": self.kappa_hat,
               "n_scale_failures": self.n_scale_failures}
        if self.eval_ is not None:
            out["mean_es"] = self.eval_["mean_es"]
            out["mean_vs"] = self.eval_["mean_vs"]
            out["calibration"] = calibration_tests(self.eval_["windows"], alpha=alpha)
        return out

    def __repr__(self):
        if not self._fitted:
            return f"ScenarioModel(horizon={self.horizon}, unfitted)"
        s = self.spec_
        source = {"y": "the series", "sq_res": "squared residuals",
                  "res": "residuals"}[s.vlag_source]
        scale = ("constant" if not s.has_var
                 else f"lags {format_lags(s.vlags)} on {source}, target={s.var_target}")
        return (f"ScenarioModel(fitted: {s.w.size} obs, mean lags {format_lags(s.mlags)}, "
                f"scale {scale}, {self.n_folds_} folds of {self.fold_length_}, "
                f"bank {self.bank.size}, c_hat={self.c_hat:.4f})")
