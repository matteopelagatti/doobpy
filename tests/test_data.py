"""Tests for the packaged datasets.

The reference values here are duplicated in doobr's
``tests/testthat/test-data.R``.  They are a cheap cross-language check that the
two packages ship the *same* series: if one copy is regenerated and the other is
not, both suites fail and say so.
"""

import numpy as np
import pytest

from doobpy import DOW_LEVELS, MONTH_LEVELS, dummies, load_itaload

# Reference values -- keep in sync with doobr/tests/testthat/test-data.R
N = 1004
LOAD_SUM = 428071007.164
TEMP_SUM = 14989.709963768115
N_HOLIDAY = 25
N_BRIDGE = 6


def test_shape_and_columns():
    d = load_itaload()
    assert set(d) == {"date", "load", "temperature", "holiday", "bridge",
                      "dow", "month"}
    assert all(v.size == N for v in d.values())


def test_reference_values():
    d = load_itaload()
    assert d["load"].sum() == pytest.approx(LOAD_SUM, rel=1e-12)
    assert d["temperature"].sum() == pytest.approx(TEMP_SUM, rel=1e-12)
    assert int(d["holiday"].sum()) == N_HOLIDAY
    assert int(d["bridge"].sum()) == N_BRIDGE
    assert d["load"][0] == pytest.approx(269120.357)
    assert d["load"][-1] == pytest.approx(459096.5)


def test_dates_are_consecutive_days():
    d = load_itaload()
    assert str(d["date"][0]) == "2023-01-01"
    assert str(d["date"][-1]) == "2025-09-30"
    assert np.all(np.diff(d["date"]).astype(int) == 1)


def test_calendar_codes_agree_with_the_dates():
    d = load_itaload()
    # dow is 1..7 Monday-first, matching R's factor levels Mon..Sun
    # 1970-01-01 was a Thursday, i.e. ISO weekday 4
    iso = (d["date"].astype("datetime64[D]").astype(int) + 3) % 7 + 1
    assert np.array_equal(d["dow"], iso)
    assert np.all((d["month"] >= 1) & (d["month"] <= 12))
    assert len(DOW_LEVELS) == 7 and len(MONTH_LEVELS) == 12


def test_holidays_never_fall_at_a_weekend():
    # By construction: the holiday flag marks national holidays that cost a
    # working day, so a holiday on a Saturday or Sunday is not flagged.
    d = load_itaload()
    assert not np.any(d["holiday"] & (d["dow"] >= 6))


def test_dummies_drops_the_first_level():
    d = load_itaload()
    D = dummies(d["dow"], 7)
    assert D.shape == (N, 6)
    assert np.array_equal(D.sum(axis=1) == 0, d["dow"] == 1)
    assert np.array_equal(dummies(d["month"], 12, drop_first=False).sum(axis=1),
                          np.ones(N))


def test_as_frame_is_optional_and_categorical():
    pd = pytest.importorskip("pandas")
    df = load_itaload(as_frame=True)
    assert len(df) == N
    assert list(df["dow"].cat.categories) == list(DOW_LEVELS)
    assert list(df["month"].cat.categories) == list(MONTH_LEVELS)
    assert df["load"].sum() == pytest.approx(LOAD_SUM, rel=1e-12)


def test_the_series_is_usable_end_to_end():
    """A smoke test at the smallest settings that still exercise the pipeline."""
    from doobpy import ScenarioModel, lm_model_fn, lm_predict_fn

    d = load_itaload()
    X = np.column_stack([dummies(d["dow"], 7), d["holiday"].astype(float)])
    m = ScenarioModel(horizon=7, mean_model_fn=lm_model_fn,
                      predict_mean_fn=lm_predict_fn, mlags=[1, 7],
                      n_folds=10, random_state=1).fit(
        d["load"], xreg=X, n_paths_eval=20,
        md_kwargs={"method": "additive", "test": "F"})
    assert m.bank.size == 70
    assert m.bank.mean() == pytest.approx(0.0, abs=1e-12)
    assert np.mean(m.bank ** 2) == pytest.approx(1.0, rel=1e-12)
    paths = m.simulate(n_paths=50, newxreg=X[:7], random_state=1)
    assert paths.paths.shape == (7, 50)
    assert np.all(paths.paths > 0)
