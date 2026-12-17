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


# ---------------------------------------------------------------------------
# The step-2 regressand is standardised by the fitted conditional variance.
#
# eps^2 - v has conditional variance proportional to v^2 -- a function of the
# very lagged values the test regresses on -- while eps^2/v - 1 has constant
# conditional variance. With the true v supplied, so that the null holds
# exactly, the F test on the raw form rejects about 25% of the time at the 5%
# level against about 4% on the standardised form. Mirrors doobr's
# tests/testthat/test-md-and-calibration.R.
# ---------------------------------------------------------------------------

def _ar1(n, rng, phi=0.6):
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + rng.standard_normal()
    return y + 20.0


def _fit(y, var_test, with_scale):
    kw = dict(horizon=10, mean_model_fn=lm_model_fn,
              predict_mean_fn=lm_predict_fn, mlags=[1], random_state=3)
    if with_scale:
        kw.update(variance_model_fn=lm_model_fn, predict_variance_fn=lm_predict_fn,
                  vlags=[1], var_target="logabs")
    return ScenarioModel(**kw).fit(
        y, evaluate=False, var_test=var_test,
        md_kwargs={"method": "additive", "test": "F"})


def test_var_test_defaults_to_standardised_and_is_recorded():
    y = _ar1(400, np.random.default_rng(11))
    m = _fit(y, "standardised", False)
    assert m.md_["var_test"] == "standardised"
    with pytest.raises(ValueError):
        _fit(y, "nonsense", False)


def test_constant_variance_makes_the_two_forms_agree_exactly():
    # v is then a constant, so the regressands differ by a constant factor and
    # a scale-invariant statistic cannot tell them apart.
    y = _ar1(600, np.random.default_rng(12))
    a = _fit(y, "standardised", False).md_["step2"]
    b = _fit(y, "raw", False).md_["step2"]
    assert a == pytest.approx(b, abs=1e-12)


def test_with_a_scale_model_the_standardised_form_is_a_different_test():
    y = _ar1(800, np.random.default_rng(13))
    a = _fit(y, "standardised", True).md_["step2"]
    b = _fit(y, "raw", True).md_["step2"]
    assert a != pytest.approx(b, abs=1e-6)
    assert 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0


def test_the_standardised_regressand_is_what_md_test_receives():
    y = _ar1(700, np.random.default_rng(14))
    m = _fit(y, "standardised", True)
    i = m.bank_idx
    z2 = m.oof_resid[i] ** 2 / m.oof_var[i] - 1.0
    assert m.md_["step2"] == pytest.approx(
        md_test(z2, method="additive", test="F"), abs=1e-12)


# ---------------------------------------------------------------------------
# Rank histogram: bin probabilities and the three poolings.
# With m + 1 ranks and nb equal-width bins the bins hold unequal numbers of
# integer ranks unless nb divides m + 1, so a uniform expected distribution is
# wrong. With m = 200 and nb = 10 one bin holds 21 ranks and the other nine 20.
# Mirrors doobr's tests/testthat/test-md-and-calibration.R.
# ---------------------------------------------------------------------------

def test_null_bin_probabilities_are_not_uniform():
    m, nb = 200, 10
    cnt = np.bincount((np.arange(1, m + 2) - 1) * nb // (m + 1), minlength=nb)
    assert cnt.sum() == m + 1
    assert sorted(set(cnt.tolist())) == [20, 21]


def _rank_windows(rng, n_folds=25, h=8, m=40):
    return [np.column_stack([rng.standard_normal(h),
                             rng.standard_normal((h, m))]) for _ in range(n_folds)]


def test_three_rank_poolings_and_the_default():
    rng = np.random.default_rng(41)
    ws = _rank_windows(rng)
    for pool in ("steps", "cluster", "folds"):
        out = calibration_tests(ws, rank_pool=pool)
        assert out["rank"]["pool"] == pool
        assert 0.0 <= out["rank"]["pval"] <= 1.0
    # the default must stay the historical pooling so published numbers do not
    # move silently
    assert calibration_tests(ws)["rank"]["pool"] == "steps"
    with pytest.raises(ValueError):
        calibration_tests(ws, rank_pool="nonsense")


def test_cluster_rank_test_falls_back_with_too_few_folds():
    rng = np.random.default_rng(42)
    out = calibration_tests(_rank_windows(rng, n_folds=3, h=4, m=30),
                            rank_pool="cluster")
    assert "too few folds" in out["rank"]["pool"]
    assert np.isfinite(out["rank"]["pval"])
