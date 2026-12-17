# doobpy — working notes for Claude

Python package for nonparametric simulation of future sample paths and scenario
trees. Companion R package: **doobr** (separate repo, same algorithm, same
golden fixture). `DESIGN.md` is the shared specification and is **identical in
both repos** — change it in one and copy it to the other. `DECISIONS.md` records
the non-obvious choices and the failures that prompted them. **Read both before
touching `_core.py` or `model.py`.**

## Setup

```bash
pip install -e ".[test,learners]"
python -m pytest tests -q
```

PyPI is reachable from the cloud container, so dependencies install normally.
(CRAN is *not*, which constrains the R side — see doobr's CLAUDE.md.)

If `pyproject.toml` is missing the package is not installable and the suite runs
only with `src` on `PYTHONPATH`; that was the state of the repository until
17 Dec 2026. See `DECISIONS.md` section 15 for the two packaging details that
must not be lost — the `force-include` of `itaload.csv.gz`, and the
`datasets.py` / `data/` naming.

## Layout

| File | Contents |
|---|---|
| `src/doobpy/_core.py` | numerics: transforms, lag matrices, folds, `bank_and_scale`, `quantise_bank` |
| `src/doobpy/model.py` | `ScenarioModel`, `PathEnsemble`, `ScenarioTree` |
| `src/doobpy/diagnostics.py` | `md_test`, `calibration_tests` |
| `src/doobpy/scores.py` | `es_score`, `vs_score` |
| `src/doobpy/learners.py` | adapter pairs and factories |
| `src/doobpy/datasets.py` | `load_itaload`, `dummies` |

`_core.py` deliberately mirrors doobr's R code step for step. Keep it that way:
the parity tests are the only thing stopping the two implementations drifting.

## API style

Python is scikit-learn style — hyperparameters to `__init__`, data to `fit`,
which returns `self`; then `simulate()` and `simulate_tree()` are methods. R is
S3 — `doob_fit()` then `simulate()`. **The styles differ deliberately; the
numbers must not.**

The batch predict contract here is `predict_fn(model, lags_mat, xreg)` with a
2-D `(n, p)` matrix, against R's single-row contract. This is the one
intentional divergence, and it is why the Python simulation engine is vectorised
over paths while R loops.

## Invariants — break these and the method is wrong

1. **The bank has mean exactly 0 and variance exactly 1.**
2. **`c_hat` is carried into the conditional variance, never discarded.** See
   `DECISIONS.md` §1 — a real bug that inflated the simulated scale 75-fold.
3. **Scale failures are excluded from the bank, not clipped into it.** This
   drops broken variance estimates, *not* large residuals: the innovation tails
   must survive. Winsorising was tried and is wrong (§2).
4. **Tree nodes satisfy `sum(q e) == 0` and `sum(q e^2) == 1` exactly.**
5. **MDH tests on the modelling scale; paths and calibration tests on the
   original scale.**

## Traps found by running on real data

- **`n_folds` sets the step-2 sample size.** The conditional-scale model trains
  on out-of-fold residuals, so its training set is the bank
  (`n_folds * horizon`), not the series. `n_folds=8` with `horizon=7` on
  `itaload` leaves 49 observations for a 13-parameter scale model and drives
  `c_hat` to 7-9. Keep `n_folds=None` unless there is a reason.
  `DECISIONS.md` §10.
- **The step-2 regressand must be standardised.** `eps**2 - v` has conditional
  variance proportional to `v**2`, a function of the very lagged values the test
  regresses on; `eps**2/v - 1` has constant conditional variance. With the true
  variance supplied the F test on the raw form rejects 25.5% at a nominal 5%,
  against 3.7% standardised. `var_test="standardised"` is the default and
  `"raw"` exists only to reproduce older output; do not swap the default back.
  `DECISIONS.md` §13.
- **The rank histogram is liberal by default, and the fix is an argument.**
  Pooling all `n_folds * horizon` ranks treats positively dependent ranks
  (within-fold correlation 0.33-0.36) as independent, so under the oracle it
  rejects 10-15% at a nominal 5%. `calibration_tests(rank_pool="cluster")` is
  correctly sized and more powerful than `"folds"`. The default is still
  `"steps"` so published numbers do not move. `DECISIONS.md` §14.
- **Do not bin ranks with floating-point edges.** NumPy's `histogram` closes
  intervals on the left and R's `cut()` on the right, so a rank exactly on an
  edge went to different bins and broke cross-language agreement silently. Both
  packages bin by integer arithmetic now, pinned by `data/rank_windows.csv`.
- **A specification can improve every score while breaking the martingale
  property.** On `itaload`, adding same-day holiday dummies cuts the residual sd
  27% and the energy score 14% while taking the step-1 p-value from 2.6e-03 to
  9.5e-32, because Italian holiday effects spill onto adjacent days. Allowing
  the spillover restores it. This is the worked example in
  `examples/electricity.py`; do not "simplify" that three-calendar comparison
  away, it is the point of the example.
- `itaload` leaves a lag-7 residual autocorrelation of ~0.23 that annual
  harmonics, dow-by-season interactions, a trend, lags to 28, and heating and
  cooling degree days all fail to remove. Unexplained; stated as such. Do not
  claim it is fixed.

## Cross-language parity

Two fixtures, both shared with doobr:

- `data/golden_input.csv` → `data/golden_expected.csv`, checked by
  `tests/test_golden.py` to **1e-8**. Generated on the R side
  (`doobr/data-raw/make_golden.R`); this package only consumes it. It holds
  **fit quantities only** — bank, scale constant, out-of-fold moments, sigma
  range, quantiles — and no p-values, so changing a diagnostic does not require
  regenerating it.
- `data/rank_windows.csv` plus the expected statistics for all three rank
  poolings, to **1e-9**.

If a change here breaks parity, the change is wrong unless the spec changed
deliberately — in which case regenerate on the R side, copy the CSVs across, and
record why in `DECISIONS.md`.

Parity is asserted on the **fit**, not on simulated draws: anything depending on
the RNG (paths, wild-bootstrap p-values) differs between languages and is not
compared. Deterministic p-values are comparable and `md_["step2"]` was checked
to twelve decimals in both `var_test` modes.

## Pending

- V3 (Gaussian QML) has a slot but only a parametric learner; see doobr's
  `DECISIONS.md` §11.
- No score/LM statistic in `md_test`, and no sequential tests. The MDH paper
  that this test comes from has both, and now cites the separate `mdhtest`
  packages rather than doobpy.
- `md_test(method="tensor")` builds all pairwise products of basis columns,
  including within-lag ones. The MDH paper dropped that design in favour of
  cross-lag products only.
