import numpy as np
import pytest

from doobpy import ScenarioModel, lm_model_fn, lm_predict_fn


def pos(n=400, seed=11):
    rng = np.random.default_rng(seed)
    return np.exp(np.cumsum(rng.normal(0, 0.02, n)) + 5)


def _m(y, **kw):
    d = dict(horizon=10, mean_model_fn=lm_model_fn, predict_mean_fn=lm_predict_fn,
             mlags=[1], difference=True, random_state=2)
    d.update(kw)
    return ScenarioModel(**d).fit(y, evaluate=False, run_md_test=False)


def test_log_equals_manual_log():
    y = pos()
    a = _m(y, transform="log")
    b = _m(np.log(y), transform="none")
    assert np.allclose(a.bank, b.bank, atol=1e-12)
    assert a.c_hat == pytest.approx(b.c_hat, abs=1e-12)
    pa = a.simulate(n_paths=50, random_state=5)
    pb = b.simulate(n_paths=50, random_state=5)
    assert np.allclose(pa.paths_model, pb.paths, atol=1e-12)
    assert np.allclose(pa.paths, np.exp(pb.paths), atol=1e-10)


def test_smearing_matches_exp_half_var_and_is_one_without_transform():
    p = _m(pos(), transform="log").simulate(n_paths=4000, random_state=7)
    assert np.allclose(p.smearing, np.exp(p.paths_model.var(axis=1) / 2), rtol=0.01)
    # the ensemble already carries the correct conditional mean
    assert np.allclose(p.paths.mean(axis=1),
                       np.exp(p.paths_model.mean(axis=1)) * p.smearing, rtol=1e-10)
    q = _m(pos(), transform="none").simulate(n_paths=20, random_state=7)
    assert np.allclose(q.smearing, 1.0)


def test_log_of_nonpositive_is_refused():
    with pytest.raises(ValueError, match="strictly positive"):
        _m(np.array([1.0, 2.0, -1.0, 4.0]), transform="log", horizon=2)


def test_xreg_contract():
    rng = np.random.default_rng(6)
    y = np.cumsum(rng.normal(0, 1, 300)) + 100
    X = rng.standard_normal((len(y), 1))
    with pytest.raises(ValueError, match="one row per observation"):
        _m(y, horizon=5, xreg_bad=None) if False else ScenarioModel(
            horizon=5, mean_model_fn=lm_model_fn, predict_mean_fn=lm_predict_fn,
            mlags=[1]).fit(y, xreg=X[1:], evaluate=False, run_md_test=False)
    m = ScenarioModel(horizon=5, mean_model_fn=lm_model_fn,
                      predict_mean_fn=lm_predict_fn, mlags=[1],
                      random_state=2).fit(y, xreg=X, evaluate=False, run_md_test=False)
    with pytest.raises(ValueError, match="newxreg"):
        m.simulate(n_paths=5)
    p = m.simulate(n_paths=5, newxreg=rng.standard_normal((5, 1)), random_state=1)
    assert p.paths.shape == (5, 5)
