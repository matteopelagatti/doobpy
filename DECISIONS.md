# Decisions, and why

Non-obvious choices, each with the reasoning and -- where there was one -- the
failure that prompted it. Several were found by running the code on real data;
they are not design preferences and should not be reverted without reproducing
the failure first.

**This record is shared with the R package [doobr](https://github.com/matteopelagatti/doobr)
and is kept in step with it.** Where a decision names an identifier, the R name
is given first and the Python equivalent in parentheses; the two packages
implement the same algorithm and are checked against the same golden fixture.
Python-specific entries are marked as such.

## 1. The scale constant is carried into `v_hat`, not discarded

**Decision.** `c_hat = sd(z_raw)`; the bank is `z_raw / c_hat` and the
conditional variance is `v_raw * c_hat^2`.

**Why.** Normalising the bank to unit variance *destroys* a self-correction. If
`v_hat` is $c^2$ times the truth, the raw standardised residuals have variance
$c^{-2}$ and the product $\sqrt{v}\,z$ is correctly scaled; after normalising the
bank, the entire scale rests on `v_hat`. The constant must move from one to the
other, not vanish.

**Failure that prompted it.** First implemented with the bank normalised and
`v_hat` untouched. The simulated ensembles were systematically over-dispersed by
the factor by which `v_hat` was biased. Caught on a synthetic design where the
true variance was known.

For `var_target="logabs"` this correction *is* the $e^{\kappa}$ factor,
$\kappa = \mathbb E\log|\eta| \approx -0.635$ for Gaussian innovations. Omitting
it understates the conditional standard deviation by about a factor of two —
while every diagnostic computed on the normalised bank still passes. On the
airline series `c_hat = 2.15`, so the conditional variance would be wrong by
$4.6\times$.

---

## 2. Scale failures are excluded from the bank, not clipped into it

**Decision.** States where the fitted scale leaves
$[s_{\mathrm{lo}}, s_{\mathrm{hi}}]$ are dropped from `bank_idx`.

**Why.** `c_hat` is a root-mean-square and is not robust. A state where `v_hat`
is near zero against an ordinary residual produces an enormous standardised
residual; a handful of them dominate `c_hat` and inflate the scale of every
simulated path.

**Failure that prompted it.** On Italian daily electricity load, a least-squares
fit to squared residuals went out of range at 14% of states. Clipping them into
the bank gave `c_hat = 8.67` — the simulated scale inflated 75-fold — and the
mean energy score rose from 230,247 to 753,751. Excluding them gives
`c_hat = 1.06` and ES 227,590.

**Rejected alternative: winsorising `z_raw`.** Tried, and wrong: it trims the
*tails of the innovation distribution*, which is exactly what scenario
generation must reproduce. The contamination comes from broken variance
estimates, not from large residuals, so the fix must target the former. A
constant-variance sanity case gave `c_hat = 0.9637` under winsorising instead of
the correct `1.000`, which is how the error was found.

**Consequence to preserve.** The floor is anchored to a robust estimate of the
**residual** scale, not to quantiles of the fitted scale — anchoring it to the
fitted values is useless precisely when those are pathological.

---

## 3. The state excludes lagged squared innovations (`vlag_source = "y"`)

**Decision.** Default to indexing the conditional-scale model by lags of the
modelling series. `"sq_res"` is retained for comparison.

**Why.** With lagged squared innovations in the state, the design of the second
regression is itself estimated, so the two-step nesting has a generated
*regressor* as well as a generated *regressand*. The regressor error is
first-order, $O_P(a_n)$, and `sigma_hat` stops being adaptive to a smooth
`sigma_0`. With lags of $y$ the state is fully observed and the contamination is
second-order, $O_P(a_n^2)$. Nothing is lost for ARCH: $\varepsilon_{t-j}$ is
itself a function of lagged observations.

**Cost, accepted knowingly.** Genuinely infinite memory (GARCH) is no longer
representable; truncating at $p$ lags leaves $O(\beta^p)$. Without structural
restrictions the optimal $p$ grows like $\sqrt{\log n}$ and the rate degrades to
$\exp(-c\sqrt{\log n})$ — consistent but sub-polynomial. With additive or
compositional structure the low-dimensional rate is restored.

---

## 4. The transformation is handled inside the package

**Decision.** `transform = "none" | "log" | "sqrt"`; the series is supplied on
its original scale.

**Why.** Not because the back-transformation needs correcting — it does not.
Simulation is a statement about the conditional law, and laws transform by
change of variables, so exponentiating a correct log-scale simulation is exactly
right. Verified against a known DGP: mean ratio 1.0003, median 1.0007, 1% and
99% quantiles within 0.3%.

The reasons are practical: it validates positivity before taking logs, it
returns paths on the scale the user judges them on, and it makes the
**diagnostics scale explicit**. The last is a real issue that was otherwise
invisible — the rank histogram is invariant to a monotone transformation but the
energy, variogram and band-depth statistics are not, so those three were
previously being reported in log units with no label.

**A claim that was wrong and is recorded here so it is not reintroduced.** An
earlier draft asserted that the log-scale martingale property "biases" the level
scale and needs correcting. It does not. If $\log X$ is a martingale then $X$ is
genuinely a submartingale, and the simulator reproducing that is correct
behaviour. What survives is a *labelling* point — $\exp(\hat\mu)$ is the
conditional median, not the mean — and the `smearing` output exists to serve
that, as a descriptive quantity. The one case where the scale genuinely matters
is a hard martingale constraint on the original scale (risk-neutral pricing),
which is a modelling choice, not a correction.

---

## 5. Fold length equals the simulation horizon

**Decision.** `fold_length` defaults to `horizon`.

**Why.** One partition then serves three purposes at once: honest innovations,
evaluation windows of the right length, and out-of-sample residuals for the
martingale tests. Purging by the model memory is **not optional** — with lagged
values in the state, omitting the fold alone does not break the dependence.

**Consequence.** Separating fit from simulate means someone will fit with
28-step folds and simulate 90 steps. Legitimate for the paths, but the
calibration diagnostics only validate the horizon they ran at, so
`simulate()` warns when asked for a different one.

---

## 6. `xreg` has one row per observation of `y`

**Decision.** Historical regressors go to `doob_fit(xreg=)` aligned with `y`;
future regressors go to `simulate(newxreg=)`.

**Why.** The predecessor required a single pre-concatenated matrix covering
history *and* future, with an off-by-one when differencing that was easy to get
wrong silently. Splitting them makes the contract checkable, and both lengths
are validated with explicit error messages.

---

## 7. Learner adapters keep the single-row predict contract

**Decision.** `predict_fn(model, lags_vec, xreg_row)` with a *named* vector.

**Why.** Users have their own adapters written against this contract.
Vectorising would be faster but breaks them. If vectorisation is added later it
must be opt-in with a compatibility path.

Stochastic learners take a `seed`. An unseeded random forest gives different
diagnostics on every run — the step-2 p-value ranged over 0.042–0.170 across 20
forest seeds on the airline series, straddling the conventional threshold, while
the energy score was stable to three decimals.

---

## 8. `c_hat` is not exactly 1 under constant variance

**Observed, not decided.** With `variance_model_fn = NULL`, `c_hat` comes out as
$\sqrt{(n-1)/n}$, because the constant uses `var()` (denominator $n-1$) while the
bank variance is a plain mean of squares. Their product is the $n$-denominator
variance of the out-of-fold residuals, which is self-consistent: the bank has
variance exactly 1 and the scale matches it.

Recorded because it looks like a bug and is not. Changing `var()` to the
$n$-denominator form in that branch would make `c_hat` exactly 1 with no other
effect; left as is because the current form is internally consistent.

---

## 9. The constant variance comes from out-of-fold residuals

**Decision.** `const_v = var(oof_resid)`, not the in-sample analogue.

**Why.** The homoskedastic branch was never exempt from the in-sample optimism
the whole method exists to correct — it was just invisible there. On the airline
series the out-of-fold variance is 2.9% larger, and the simulated dispersion
3.1% wider.

---

## 10. The number of folds sets the step-2 sample size

**Observed, and a trap.** The conditional-scale model is trained on *out-of-fold*
residuals, so its training sample is the innovation bank — `n_folds * horizon`
observations — not the length of the series. Reducing `n_folds` to save time
silently starves step 2.

**How it shows up.** On the packaged `itaload` series with `horizon = 7`,
`n_folds = 8` leaves 49 observations to fit a 13-parameter conditional-scale
model. The fitted scales are wild, `c_hat` comes out between 7 and 9 (against
about 2.1 with the default exhaustive partition), and the simulated ensembles are
over-dispersed by the same factor. The symptom looks exactly like a bug in the
scale constant and is not one.

**Consequence.** The default `n_folds = NULL` (partition the series
exhaustively) is the right default and should stay. Anything that reduces it is
a step-2 sample-size decision, and the documentation says so. If `c_hat` is far
from 1 for `var_target = "squared"` or far from `e^{-\kappa}` for `"logabs"`,
check `model.bank.size` before suspecting the estimator.

---

## 11. Pending

- **V3 (Gaussian QML) has a slot but only a parametric learner.**
  `var_target = "resid"` (§12) gives a learner the signed residuals and lets it
  choose its loss, so V3 no longer needs a loss argument in the adapter
  interface; `garch_model_fn` is the one learner provided. A nonparametric V3
  (boosting with the QML objective) would use the same slot.
- **The pooled rank test is mildly liberal.** Under a correctly specified model
  it rejects 12–14% of the time at the nominal 5%, because ranks at adjacent
  steps within a fold are treated as independent when they are positively
  dependent. Either document the baseline or use one rank per fold.
- **Multivariate extension**, which is where stochastic regressors belong.

---

## 12. Signed residuals as response and as state (`"resid"`, `"res"`)

**Decision.** `var_target = "resid"` passes the signed out-of-fold residuals to
the conditional-scale learner as its response; its predict function returns a
conditional *variance*, with the same link, clamp and admissible range as
`"squared"`. `vlag_source = "res"` indexes the scale model by lags of the signed
residuals, and the simulator feeds it the signed simulated innovations
$w_t - \hat\mu_t$. The model memory is $M_\mu + M_v$, as for `"sq_res"`.

**Why.** GARCH-type learners are fitted by quasi-likelihood on $\hat\varepsilon$,
not by least squares on a transform of it, and an asymmetric (GJR, EGARCH)
specification needs the sign, which both `"squared"` and `"logabs"` discard.
The two options are independent: `"resid"` with `"y"` lags is a V3 learner on a
fully observed state; `"squared"` with `"res"` lags lets a least-squares learner
see the sign of past shocks.

**`garch_model_fn`.** The single-row predict contract gives a learner a finite
window and no lagged variance, so GARCH(1,1) is unrolled into ARCH($\infty$) and
truncated at $p$ = `max(vlags)`, with the remainder $\beta^p\sigma^2_{t-p}$
backcast by the mean squared residual. Every row carries its own window, so the
fit needs no contiguous sample — the cross-fitting training sets, which have
holes, are used as they are. Verified: with $p = 250$ the truncated variance
matches the exact recursion to $10^{-8}$; on a simulated GJR-GARCH
($\alpha = 0.05$, $\gamma = 0.1$, $\beta = 0.85$, $n = 1500$, $p = 40$) QML gives
0.050 / 0.107 / 0.837, `c_hat = 1.004`, and all four calibration tests pass.

**Cost, accepted knowingly.** With residual lags the state contains a generated
regressor, with the first-order contamination §3 describes; this is the price of
GARCH memory and the reason `"y"` stays the default. Purging and the usable range
grow by $M_v$, and the first $M_v$ residuals of the series never enter the scale
model, so a long truncation lag costs bank atoms: keep $p$ at the smallest value
for which $\hat\beta^p$ is negligible.

**Invariants unchanged.** The bank, the scale constant and the exclusion rule
act on the raw variance after the learner, so they do not depend on what the
learner was fed. Tested: `"res"` with a learner that squares its lags reproduces
`"sq_res"`, and `"resid"` with one that squares its response reproduces
`"squared"`, to $10^{-12}$ in bank, constant, evaluation scores, paths and tree.

---

## 13. The step-2 diagnostic is standardised by the fitted variance

**Decision.** `doob_fit(var_test = "standardised")` (`ScenarioModel.fit(var_test="standardised")`) is the default: step 2 tests
$\E[\hat\varepsilon_t^2/\hat v_t-1\mid\F_{t-1}]=0$ rather than
$\E[\hat\varepsilon_t^2-\hat v_t\mid\F_{t-1}]=0$. `"raw"` keeps the old
form for reproducing earlier output.

**Why.** The two state the same null and are not the same test. With
$\hat\varepsilon_t=\sqrt{\hat v_t}\,z_t$,

| regressand | conditional variance |
|---|---|
| raw, $\hat\varepsilon_t^2-\hat v_t$ | $\hat v_t^2\,\mathrm{Var}(z_t^2)$ |
| standardised, $\hat\varepsilon_t^2/\hat v_t-1$ | $\mathrm{Var}(z_t^2)$ |

The raw regressand is heteroskedastic **in a function of the very lagged values
the test regresses on**, which is the worst case for any statistic that assumes
homoskedastic errors.

**Measured.** 400 replications, $n=2000$, with the TRUE conditional variance
supplied so that the null holds exactly and every rejection is size. Design A is
$\sigma_0^2=0.2+0.3x^2$, whose conditional variance spans a factor 1247 across
states; design B is $\log\sigma_0=-0.9+0.25x$, a factor 49.

| design | statistic | raw | standardised |
|---|---|---|---|
| A | F | **0.255** | **0.037** |
| A | HC3 | 0.168 | 0.120 |
| A | WildBoot | 0.070 | 0.033 |
| B | F | 0.075 | 0.037 |
| B | HC3 | 0.158 | 0.120 |
| B | WildBoot | 0.050 | 0.033 |

The standardisation makes even the plain F test usable for step 2, where before
only the wild bootstrap was safe. HC3 stays oversized either way, consistent
with the MDH paper's finding that the HC3 Wald is liberal.

**Consequence for earlier results.** This changes `md$step2` (`md_["step2"]`). Any table computed
with the raw form has to be regenerated. Nothing else moves: the golden fixture
holds fit quantities only, not p-values.

**Invariant worth keeping.** Under a constant conditional variance the two
regressands differ by a constant factor, so a scale-invariant statistic returns
the identical p-value; the tests assert this to $10^{-12}$. That pins the change
down as a change of scale, not of hypothesis. Cross-language parity of `step2`
was checked in both modes to twelve decimals against doobpy.

---

## 14. The rank histogram: bin probabilities, and pooling dependent ranks

**Decision.** Null bin probabilities proportional to the number of integer
ranks per bin; binning by integer arithmetic, not floating-point edges; and a
`rank_pool` argument offering `"steps"` (the default and historical
behaviour), `"cluster"` and `"folds"`.

**Why, and the three separate defects this fixes.**

*Unequal bins assumed equal.* With $m$ paths the rank takes $m+1$ integer
values, binned into `nb = min(m + 1, 10)` bins. Unless `nb` divides $m+1$ the
bins hold unequal numbers of ranks -- with $m=200$, one bin holds 21 and the
other nine hold 20 -- yet the test was run against $p_i=1/nb$. Real, but small:
the implied non-centrality is 0.223 at $N=1000$, moving size from 0.050 to
0.057. Fixed because it is free, not because it mattered.

*Pooling positively dependent ranks.* This is the one that mattered. The
measured within-fold correlation of consecutive ranks is 0.33--0.36 in the
Monte Carlo designs, so pooling all `n_folds * horizon` ranks and treating them
as independent overstates the effective sample size. Under the oracle -- the
true $\mu_0$ and $\sigma_0$ handed to the simulator, so the ranks are exactly
uniform -- the pooled test rejects 10.5% (design A) and 14.7% (design B) of the
time at a nominal 5%. `"folds"` (one rank per fold) gives 4.7% and 6.3%;
`"cluster"` (every rank kept, covariance of the bin proportions estimated
between folds, Hotelling-type Wald) gives 2.0% and 5.3% while being *more*
powerful than `"folds"` where it counts: on the heavy-tailed V1 cell it rejects
24.3% against 13.0%.

**The default stays `"steps"`** so that published numbers do not change
silently. New work should use `"cluster"`.

*Cross-language divergence, caught by the parity fixture.* Two bugs, both
silent. Floating-point bin edges made the result depend on interval closure,
and R's `cut()` closes on the right while NumPy's `histogram` closes on the
left, so a rank sitting exactly on an edge went to different bins in the two
packages. Both now bin by integer arithmetic, which has no edge cases.
Separately, the per-fold variant picked a different element in each language (R
is 1-indexed). The fixture plus the expected statistics for all three poolings
now pin this to 1e-9.

**An R trap worth remembering.** `%/%` binds tighter than `*`, so
`(x - 1) * nb %/% (m + 1)` evaluates `nb %/% (m + 1)` first, which is 0 whenever
`nb < m + 1`. Every rank then lands in bin 1 and the test returns `NaN`. The
parentheses in `bin_of()` are load-bearing.

---

## 15. Python-specific: packaging and the data file

**Observed, and a trap.** The repository was committed without
`pyproject.toml`, `README.md`, `DESIGN.md` or this file, so `pip install -e .`
failed and the suite ran only with `src` on `PYTHONPATH`. Restored 17 Dec 2026.

Two things the packaging must keep:

- `[tool.hatch.build.targets.wheel.force-include]` for
  `src/doobpy/data/itaload.csv.gz`. Hatchling copies `.py` files only, so
  without that line `load_itaload()` raises on an installed wheel while working
  fine from a source checkout -- a failure that does not show up in the tests.
- The module is `datasets.py` and the resource package is `data/`. Naming them
  both `data` collides: the directory shadows the module and
  `from .data import load_itaload` fails at import.

**Deliberate API divergence from doobr**, recorded so it is not "fixed": the
predict contract here is batch, `predict_fn(model, lags_mat, xreg)` with
`lags_mat` of shape `(n, p)`, while R keeps a single-row contract because users
have adapters written against it. This is why the Python simulation engine is
vectorised over paths and the R one loops. The numbers must not differ.
