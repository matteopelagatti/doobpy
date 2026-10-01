import numpy as np
import pytest

from doobpy import (ScenarioModel, calibration_tests, es_score, fisher_combine,
                    lm_model_fn, lm_predict_fn, md_test, vs_score)


def test_md_test_white_noise_vs_ar1():
    rng = np.random.default_rng(1)
    assert md_test(rng.standard_normal(500), method="additive", test="F",
                   random_state=1) > 0.05
    x = np.zeros(500)
    for t in range(1, 500):
        x[t] = 0.5 * x[t - 1] + rng.standard_normal()
    assert md_test(x, method="additive", test="F", random_state=1) < 0.01


def test_md_test_degenerate_returns_none():
    assert md_test(np.ones(5), lags=[1]) is None


def test_fisher_combine():
    assert fisher_combine([0.5, 0.5])[1] == 4
    assert fisher_combine([1e-300, 0.5])[2] < 0.01
    assert np.isnan(fisher_combine([])[2])


def test_calibration_runs_and_is_in_range():
    rng = np.random.default_rng(1)
    y = np.zeros(400)
    for t in range(1, 400):
        y[t] = 0.6 * y[t - 1] + rng.standard_normal()
    m = ScenarioModel(horizon=10, mean_model_fn=lm_model_fn,
                      predict_mean_fn=lm_predict_fn, mlags=[1],
                      random_state=2).fit(y + 20, n_paths_eval=40, run_md_test=False)
    cal = calibration_tests(m.eval_["windows"])
    for p in (cal["rank"]["pval"], cal["perm_es"]["fisher_pval"],
              cal["perm_vs"]["fisher_pval"], cal["band"]["fisher_pval"]):
        assert 0.0 <= p <= 1.0


def test_scores():
    rng = np.random.default_rng(1)
    assert es_score(rng.standard_normal(5), rng.standard_normal((5, 20))) >= 0
    assert vs_score(np.array([1.0]), rng.standard_normal((1, 20))) == 0.0
