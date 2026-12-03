"""var_target='resid' and vlag_source='res': the conditional-scale learner sees
the signed first-step residuals, as GARCH-type learners need."""
import numpy as np
import pytest

from doobpy import (ScenarioModel, garch_model_fn, garch_predict_fn,
                    lm_model_fn, lm_predict_fn, make_garch)
from doobpy._core import format_lags
from doobpy.learners import GarchFit


def gjr_series(n=1000, omega=0.1, alpha=0.05, gamma=0.1, beta=0.85, phi=0.5, seed=1):
    rng = np.random.default_rng(seed)
    e, s2 = np.zeros(n), np.zeros(n)
    s2[0] = omega / (1 - alpha - gamma / 2 - beta)
    e[0] = np.sqrt(s2[0]) * rng.standard_normal()
    for t in range(1, n):
        s2[t] = omega + (alpha + gamma * (e[t - 1] < 0)) * e[t - 1] ** 2 + beta * s2[t - 1]
        e[t] = np.sqrt(s2[t]) * rng.standard_normal()
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + e[t]
    return y + 5, e, s2


def fit_scale(y, var_target, vlag_source, vfn, pfn, vlags, evaluate=False, horizon=10):
    return ScenarioModel(
        horizon=horizon, mean_model_fn=lm_model_fn, predict_mean_fn=lm_predict_fn,
        mlags=[1], variance_model_fn=vfn, predict_variance_fn=pfn, vlags=vlags,
        var_target=var_target, vlag_source=vlag_source, random_state=2,
    ).fit(y, evaluate=evaluate, n_paths_eval=20, run_md_test=False)


def assert_same_fit(a, b):
    np.testing.assert_allclose(a.bank, b.bank, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(a.bank_idx, b.bank_idx)
    assert a.c_hat == pytest.approx(b.c_hat, abs=1e-12)
    np.testing.assert_allclose(a.oof_var, b.oof_var, rtol=1e-12, equal_nan=True)
    if a.eval_ is not None:
        np.testing.assert_allclose(a.eval_["es"], b.eval_["es"], rtol=1e-10)
    np.testing.assert_allclose(a.simulate(30, random_state=9).paths,
                               b.simulate(30, random_state=9).paths, rtol=1e-12)
    ta = a.simulate_tree([3, 2, 2], horizon=3).nodes
    tb = b.simulate_tree([3, 2, 2], horizon=3).nodes
    for f in ("value", "value_model", "prob"):
        np.testing.assert_allclose(ta[f], tb[f], rtol=1e-12)


def sq_lags_fn(y, L, x):
    return lm_model_fn(y, np.asarray(L) ** 2, x)


def sq_lags_pred(m, L, x):
    return lm_predict_fn(m, np.asarray(L) ** 2, x)


def test_res_lags_squared_by_the_learner_equal_sq_res():
    y = gjr_series()[0]
    sq = fit_scale(y, "squared", "sq_res", lm_model_fn, lm_predict_fn, [1, 2], evaluate=True)
    rs = fit_scale(y, "squared", "res", sq_lags_fn, sq_lags_pred, [1, 2], evaluate=True)
    assert_same_fit(rs, sq)


def test_resid_target_squared_by_the_learner_equals_squared():
    y = gjr_series()[0]
    sq = fit_scale(y, "squared", "y", lm_model_fn, lm_predict_fn, [1, 2], evaluate=True)
    rs = fit_scale(y, "resid", "y", lambda r, L, x: lm_model_fn(np.asarray(r) ** 2, L, x),
                   lm_predict_fn, [1, 2], evaluate=True)
    assert_same_fit(rs, sq)


def test_learner_sees_signed_residuals_fitting_and_simulating():
    seen = {"resp": [], "fit_lags": [], "sim_lags": []}

    def vfn(r, L, x):
        seen["resp"].append(np.asarray(r))
        seen["fit_lags"].append(np.asarray(L))
        return sq_lags_fn(np.asarray(r) ** 2, L, x)

    def pfn(m, L, x):
        seen["sim_lags"].append(np.atleast_2d(L).copy())
        return sq_lags_pred(m, L, x)

    m = fit_scale(gjr_series()[0], "resid", "res", vfn, pfn, [1, 2])
    resp = np.concatenate(seen["resp"])
    assert np.any(resp < 0)
    assert np.any(np.concatenate([a.ravel() for a in seen["fit_lags"]]) < 0)
    assert np.all(np.isin(resp, m.oof_resid))

    seen["sim_lags"].clear()
    m.simulate(20, random_state=4)
    assert np.any(np.concatenate([a.ravel() for a in seen["sim_lags"]]) < 0)
    # the first simulated step is indexed by the last observed residuals
    first = seen["sim_lags"][0]
    np.testing.assert_allclose(first[0], m.spec_.res_series[[-1, -2]])
    assert np.all(first == first[0])


def test_truncated_garch_variance_reproduces_the_recursion():
    _, e, s2 = gjr_series(n=600)
    p = 250
    model = GarchFit(coef={"omega": 0.1, "alpha": 0.05, "beta": 0.85, "gamma": 0.1},
                     persistence=0.95, backcast=float(np.mean(e ** 2)), p=p,
                     gjr=True, loglik=np.nan, converged=True)
    ts = [300, 450, 599]
    L = np.array([e[t - np.arange(1, p + 1)] for t in ts])
    np.testing.assert_allclose(garch_predict_fn(model, L), s2[ts], rtol=1e-8)
    assert garch_predict_fn(model, L[0]) == pytest.approx(s2[300], rel=1e-8)


def test_garch_recovers_gjr_and_keeps_the_invariants():
    y, _, _ = gjr_series(n=1500)
    m = fit_scale(y, "resid", "res", make_garch(gjr=True), garch_predict_fn,
                  list(range(1, 31)), horizon=20)
    g = m.spec_.trained["scale"]
    assert g.converged
    assert g.coef["beta"] == pytest.approx(0.85, rel=0.1)
    assert g.coef["alpha"] + g.coef["gamma"] / 2 == pytest.approx(0.10, rel=0.3)
    assert g.coef["gamma"] > 0
    assert abs(m.c_hat - 1) < 0.1
    assert abs(m.bank.mean()) < 1e-12
    assert abs(np.mean(m.bank ** 2) - 1) < 1e-12
    assert np.isnan(m.kappa_hat)
    assert "lags 1-30 on residuals, target=resid" in repr(m)

    tr = m.simulate_tree([5, 3], horizon=2)
    s = m.spec_
    mu = lm_predict_fn(s.trained["mean"], s.w[-1:].reshape(1, -1), None)
    vl = s.res_series[-np.arange(1, 31)]
    sd_t = s.c_hat * np.clip(np.sqrt(garch_predict_fn(g, vl)), s.s_lo, s.s_hi)
    ch = tr.stage(1)
    lhs = float(np.sum(ch["cond_prob"] * ch["value_model"]))
    assert lhs == pytest.approx(mu, abs=1e-10)
    v_emp = float(np.sum(ch["cond_prob"] * (ch["value_model"] - lhs) ** 2))
    assert v_emp == pytest.approx(sd_t ** 2, rel=1e-10)


def test_garch_refuses_squared_inputs():
    rng = np.random.default_rng(5)
    e = rng.standard_normal(200)
    L = np.column_stack([np.r_[0, e[:-1]], np.r_[0, 0, e[:-2]]])
    with pytest.raises(ValueError, match="var_target='resid'"):
        garch_model_fn(e ** 2, L)
    with pytest.raises(ValueError, match="vlag_source='res'"):
        garch_model_fn(e, L ** 2)


def test_options_are_validated():
    with pytest.raises(ValueError, match="var_target"):
        ScenarioModel(10, lm_model_fn, lm_predict_fn, [1], var_target="abs")
    with pytest.raises(ValueError, match="vlag_source"):
        ScenarioModel(10, lm_model_fn, lm_predict_fn, [1], vlag_source="sq")


def test_format_lags():
    assert format_lags([1, 7, 8, 9, 10, 14, 15]) == "1, 7-10, 14, 15"
    assert format_lags(range(1, 51)) == "1-50"
