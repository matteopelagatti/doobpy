"""doobpy — nonparametric simulation of future sample paths for scenario generation.

Companion to the R package ``doobr``.  The algorithm is specified in DESIGN.md
and must produce the same numbers in both languages; the non-obvious choices are
recorded in DECISIONS.md.

Typical use::

    from doobpy import ScenarioModel, lm_model_fn, lm_predict_fn

    m = ScenarioModel(horizon=12,
                      mean_model_fn=lm_model_fn, predict_mean_fn=lm_predict_fn,
                      mlags=[1, 12, 13],
                      transform="log", difference=True).fit(y)
    paths = m.simulate(n_paths=500)
    tree  = m.simulate_tree(branching=[10, 5] + [2] * 10)
    m.diagnostics()
"""

from ._core import fisher_combine, quantise_bank, robust_sd
from .datasets import DOW_LEVELS, MONTH_LEVELS, dummies, load_itaload
from .diagnostics import calibration_tests, md_test
from .learners import (GarchFit, garch_model_fn, garch_predict_fn, lm_model_fn,
                       lm_predict_fn, make_garch, make_rf, make_svm, make_xgb,
                       rf_predict_fn, svm_predict_fn, xgb_predict_fn)
from .model import PathEnsemble, ScenarioModel, ScenarioTree
from .scores import es_score, vs_score

__version__ = "0.1.0"

__all__ = [
    "ScenarioModel", "PathEnsemble", "ScenarioTree",
    "md_test", "calibration_tests", "es_score", "vs_score",
    "fisher_combine", "quantise_bank", "robust_sd",
    "load_itaload", "dummies", "DOW_LEVELS", "MONTH_LEVELS",
    "lm_model_fn", "lm_predict_fn", "make_rf", "rf_predict_fn",
    "make_svm", "svm_predict_fn", "make_xgb", "xgb_predict_fn",
    "garch_model_fn", "make_garch", "garch_predict_fn", "GarchFit",
]
