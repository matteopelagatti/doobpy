# doobpy

Nonparametric simulation of future sample paths and scenario trees for a
univariate time series, without assuming a parametric data generating process.

Any learner may supply the conditional mean and the conditional scale. The
innovations are resampled from an honest bank of **out-of-fold** standardised
residuals obtained by purged K-fold cross-fitting, so the simulated increments
form a martingale difference sequence rather than inheriting the optimism of
in-sample residuals — which is what makes naive residual resampling inject
artificial predictability into generated scenarios.

Companion R package: [doobr](https://github.com/matteopelagatti/doobr). Both
implement the same algorithm and are checked against the same golden fixture.

## Install

```bash
pip install git+https://github.com/matteopelagatti/doobpy
```

or, from a clone,

```bash
pip install -e ".[test,learners]"
python -m pytest tests -q
```

## Use

```python
from doobpy import ScenarioModel, lm_model_fn, lm_predict_fn

m = ScenarioModel(
    horizon=12,
    mean_model_fn=lm_model_fn, predict_mean_fn=lm_predict_fn,
    mlags=[1, 12, 13],
    variance_model_fn=lm_model_fn, predict_variance_fn=lm_predict_fn,
    vlags=[1, 12],
    transform="log", difference=True, var_target="logabs",
).fit(y)

print(m)                       # fit, bank, scale constant
m.diagnostics()                # MDH p-values and the calibration tests

paths = m.simulate(n_paths=500)                      # 12 x 500, original scale
tree = m.simulate_tree(branching=[10, 5] + [2] * 10)
```

Any learner works by supplying a matched pair:

```python
model_fn(y, y_lags, xreg) -> model
predict_fn(model, lags_mat, xreg) -> array
```

Note the **batch** predict contract: `lags_mat` is `(n, p)`. This is the one
intentional divergence from doobr, which keeps a single-row contract because
users have adapters written against it; it is why the Python simulation engine
is vectorised over paths. Factories for random forests, SVR and XGBoost are
included.

## What it checks

- **Martingale-difference tests on both estimation steps** — on the out-of-fold
  residuals, and on the squared residuals standardised by the fitted
  conditional variance. A pipeline that passes the first and fails the second
  produces paths with the right drift and the wrong spread.
- **Calibration of the simulated paths** — rank histogram, permutation tests on
  the energy and variogram scores, and a band-depth test, combined across folds
  by Fisher's method.

All diagnostics run on out-of-fold quantities, so none is inflated by in-sample
optimism.

Two defaults are worth knowing. `fit(var_test=...)` standardises the step-2
regressand, because `eps**2 - v` is heteroskedastic in the very lagged values
the test regresses on; and `calibration_tests(rank_pool=...)` defaults to the
historical pooled rank histogram, which is liberal — pass `"cluster"` for a
correctly sized test. `DECISIONS.md` explains both.

## Data

`load_itaload()` returns Italian daily electricity load from 2023-01-01 to
2025-09-30 (1004 days) with daily mean temperature and the Italian calendar.
The same data ships with doobr as `data(itaload)`.

```python
from doobpy import load_itaload
d = load_itaload()                 # dict of NumPy arrays, needs only NumPy
df = load_itaload(as_frame=True)   # pandas DataFrame, dow/month categorical
```

## Examples

```bash
python examples/getting_started.py
python examples/electricity.py
```

## Documentation

`DESIGN.md` specifies the algorithm and is identical in both repositories;
`DECISIONS.md` records the non-obvious choices and the failures that prompted
them.

## Licence

GPL-3.
