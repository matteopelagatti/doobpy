import numpy as np
import pytest

from doobpy import ScenarioModel, lm_model_fn, lm_predict_fn, quantise_bank


def ar1(n=400, phi=0.6, seed=1):
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + rng.standard_normal()
    return y + 20


def basic(y=None, **kw):
    y = ar1() if y is None else y
    defaults = dict(horizon=10, mean_model_fn=lm_model_fn,
                    predict_mean_fn=lm_predict_fn, mlags=[1], random_state=2)
    defaults.update(kw)
    return ScenarioModel(**defaults).fit(y, evaluate=False, run_md_test=False)


def test_bank_moments_exact():
    m = basic()
    assert abs(m.bank.mean()) < 1e-12
    assert abs(np.mean(m.bank ** 2) - 1) < 1e-12


def test_constant_scale_and_c_hat():
    m = basic()
    v = m.oof_var[m.bank_idx]
    assert np.allclose(v, v[0])
    n = m.bank.size
    assert m.c_hat == pytest.approx(np.sqrt((n - 1) / n), abs=1e-12)
    assert m.n_scale_failures == 0


def test_simulate_shape_and_horizon_warning():
    m = basic()
    p = m.simulate(n_paths=37, random_state=3)
    assert p.paths.shape == (10, 37)
    assert np.all(np.isfinite(p.paths))
    with pytest.warns(UserWarning, match="calibration diagnostics"):
        m.simulate(n_paths=5, horizon=4)


@pytest.mark.parametrize("difference", [False, True])
def test_tree_identities(difference):
    m = basic(horizon=3, difference=difference)
    tr = m.simulate_tree(branching=[5, 4, 3])
    s = m.spec_
    ylag = s.w[[-L for L in s.mlags]].reshape(1, -1)
    mu = float(np.atleast_1d(s.predict_mean_fn(s.trained["mean"], ylag, None))[0])
    ch = tr.stage(1)
    lhs = float(np.sum(ch["cond_prob"] * ch["value_model"]))
    rhs = s.y_last + mu if difference else mu
    assert lhs == pytest.approx(rhs, abs=1e-10)
    v_emp = float(np.sum(ch["cond_prob"] * (ch["value_model"] - lhs) ** 2))
    sd_t = s.c_hat * np.clip(np.sqrt(max(s.const_v, np.finfo(float).eps)), s.s_lo, s.s_hi)
    assert v_emp == pytest.approx(sd_t ** 2, rel=1e-10)


def test_tree_probabilities_and_size():
    m = basic()
    tr = m.simulate_tree(branching=3, horizon=3)
    for t in range(4):
        assert np.sum(tr.stage(t)["prob"]) == pytest.approx(1.0, abs=1e-12)
    assert tr.n_leaves == 27
    with pytest.raises(ValueError, match="max_nodes"):
        m.simulate_tree(branching=10, horizon=10, max_nodes=10_000)


def test_quantise_bank_moments():
    rng = np.random.default_rng(4)
    atoms, probs = quantise_bank(rng.standard_normal(500), 7)
    assert np.sum(probs) == pytest.approx(1.0, abs=1e-12)
    assert abs(np.sum(probs * atoms)) < 1e-12
    assert abs(np.sum(probs * atoms ** 2) - 1) < 1e-12
