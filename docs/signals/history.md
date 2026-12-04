# py_signals changelog (history before absorption)

Entries below were written for the standalone package `py-tidysignals` (imported as `py_tidysignals`; now `py_signals`) up to version 0.6.1. Later changes are in the main CHANGELOG.

## [Unreleased]

Ultra-review remediations merged after the dated 0.6.1 cut (PRs #4 and #5).
Package version remains 0.6.1.

### Added
- `collect_convergence_trials()` / `ConvergenceTrial` — settlement-gated Bernoulli trials
- `pooling="pooled"|"hierarchical"` and `calibration_ece` on `assess_signal` / `AssessmentResult`
- `test_hac_slope` available via `validate_signal(tests=...)` (not in the default battery)
- Top-level re-exports: `assess_signal`, `assess_signal_evolution`, `Recommendation`, `Confidence`, `TradeAction`
- `ExplanationResult.used_synthetic_features` (and a warning when SHAP reconstructs levels)
- `allow_look_ahead=` on `align()` / `VintagedForecast` to acknowledge `validate=False`

### Changed
- `assess_signal` splits `relative_threshold` (Bayesian) vs `absolute_threshold` (historical). `convergence_threshold` is a deprecated alias for the relative rule only
- `assess_signal(..., as_of=)` PIT-truncates to `observation_date <= as_of`
- Displayed and decision credible intervals both use **90%** coverage
- `validate_signal` applies BH-FDR **per family** (predictive vs stability); `ValidationTestResult` stores `fdr_pvalue`, `fdr_conclusion`, `raw_conclusion`, `family`. Overall verdict uses the predictive family
- `z_score()` default `within="month"` (pass `within=None` for the old pooled-across-targets behaviour)
- Bayesian trials require M+0 / `settlement_value`; nearer-horizon proxies and `|entry| < 1e-10` are censored (`BetaPosterior.n_censored`)
- `DivergencePanel(validate=True)` re-checks vintage on non-null `data_vintage`

### Fixed
- `align()` clears `settlement_value` where `relative_horizon > 0` so future settlements cannot mark incomplete cohorts complete

### Docs
- README / CLAUDE / `docs/` synced to the remediations; spec §5 remains stamped historical
- CLAUDE/README plot counts are 23

### Documented accepts (not implemented)
- Carry `day_count` is a no-op under monthly horizon approximation
- mypy remains informational (`continue-on-error`); ~293 pre-existing errors

---

## [0.6.1] — 2026-07-24

Roadmap completion (Batches A–D) from the Bayesian ultra-review: vintage integrity,
wrapper parity, statistical guardrails, timing heatmap, and docs/maintainability.

### Added
- **`plot_timing_heatmap`** (matplotlib + plotly) and `TimingAnalysis.plot_heatmap()`
- Shared `VALID_PRODUCT_TYPES` in `utils/product_types.py`
- `ConvergenceAnalysis.pct_converged` settlement-level scalar
- `ValidationResult.fdr_adjusted_pvalues` convenience property
- Optional `[xarray]` extra; reserved empty `[bayesian]` extra (scipy remains core)
- ADR: unified `as_of` PIT semantics (`docs/adr/0001-as-of-semantics.md`)

### Fixed
- **P0** `align(vintage_lag_days=…)` filters only — never rewrites `data_vintage`
- Reject NaT vintages; typed errors on mixed-tz vintage compares
- Property accessors return copies (immutability)
- `ForwardCurve.as_of` uses inclusive `<=` (PIT)
- Hierarchical Bayesian CI guard when all cohorts have `n_j=1`
- Percentage/log divergence maps `±inf` → `NaN`
- Panel wrappers forward `min_cohorts`, `regime_aware`, and timing defaults
- `metrics=` on `analyze_convergence` raises `ConfigurationError` (was silently ignored)
- `ConclusionEnum` / `TestConclusion` no longer triggers PytestCollectionWarning (`__test__ = False`)

### Changed / Docs
- README: 23 plot types; extras table matches `pyproject.toml`; EDA vs monitoring
  terminology; `z_score` default window clarified; assess vs `optimal_timing` note;
  carry `day_count` cancellation note; roll_convention documented as metadata-only

### Out of scope (unchanged)
- React SPA, Grafana/real-time monitoring, backtesting, sizing, execution (M9 futures remain deferred)

---

## [0.6.0] — 2026-05-30

Implements the full **27-item consolidated backlog** (deferred ultra-review bugs +
enhancements) on top of the whole-repository review fixes below. Every new statistical
method was adversarially quant-verified before being accepted. Scope boundary unchanged
(no backtesting / sizing / execution / training / real-time): the new analysis verbs are
diagnostics.

### Added — backlog (new analysis & assessment capability)
- **Overlapping-aware inference** (`analysis/inference.py`, #1): `hac_slope_test`
  (Newey–West HAC), `stationary_block_bootstrap` (Politis–Romano), `block_bootstrap_ci`,
  `block_bootstrap_pvalue` (with a `1/(B+1)` floor — never exactly zero), `auto_maxlags`,
  `effective_sample_size`. Now wired into `walk_forward_test` and the autocorrelation
  diagnostics so their p-values are no longer anti-conservative on overlapping cohort
  windows — closing the former iid-aggregation bugs (#7/#13/#14).
- **Mean-reversion half-life** (`analysis/mean_reversion.py`, #2): `estimate_half_life` /
  `HalfLifeEstimate` and `half_life_by_target` — OU/AR(1) decay rate with a
  serial-dependence-aware block-bootstrap CI (bootstraps φ, then maps CI endpoints
  through the monotonic half-life transform; bias-corrects block-bootstrap attenuation).
- **Hierarchical Bayesian convergence** (`analysis/bayesian.py`, #3):
  `hierarchical_convergence_probability` / `HierarchicalPosterior` — empirical-Bayes
  Beta-Binomial partial pooling whose posterior-predictive for a new cohort propagates
  between-cohort heterogeneity (wider than naïve pooling when cohorts differ; resolves the
  previously-undisclosed cohort-independence assumption, bug #30).
- **Posterior calibration** (#6): `calibration_report` / `CalibrationReport` (reliability
  table, Brier score, expected calibration error) and `plot_calibration_curve` (dual backend).
- **Carry-adjusted divergence** (`analysis/carry.py`, #8): `carry_adjusted_divergence` nets
  the expected cost-of-carry out of raw divergence (diagnostic; retains an auditable
  `expected_carry` column).
- **Spread/margin product mode** (#11): `product_type` ('outright'|'spread'|'margin') on
  `VintagedForecast` / `ForwardCurve` / `Settlements` and their factories; `align()`
  auto-steers percentage/log divergence to `simple` (with a `UserWarning`) for spread/margin
  products, where those are ill-defined.
- **`from_long_dataframe`** convenience constructors on `VintagedForecast` and `ForwardCurve`
  (#16; explicit column-name parameters — no magic inference).
- **`plot_panel_summary` plotly backend** (#20): full 2×3 plotly composite; the function
  now follows the `backend=None` resolution convention like every other plot.

### Changed — backlog (behaviour-affecting)
- **`test_predictive_power`** (#4) now detects proportional/partial reversion (β<1), not only
  over-convergence, via a **cohort-aware** one-sided permutation null against the mechanical
  (Galton) baseline. Also fixed a non-determinism (cohort identity used `id()` not the
  target period) that produced an identity shuffle and a degenerate p≈1.
- **`validate_signal`** (#5) controls the false-discovery rate (Benjamini–Hochberg) across
  the **full** test battery (not just within-horizon); adjusted p-values are exposed.
- **`assess_signal`** (#7, #10): regime-conditioned — a recent CUSUM break downgrades
  confidence (`regime_aware=True` by default); `risk_reward_ratio` / `expected_return` now
  reflect **economic** magnitude (expected move vs historical dispersion) **independently**
  of `convergence_probability` (previously collapsed to a fixed multiple of it, bug #9). New
  `statistical_significance`, `economic_significance`, `regime_break_detected` fields and
  `HistoricalContext.dispersion`.
- **`optimal_timing` / `expected_convergence`** (#13): days-to-convergence uses the per-cohort
  realised exit horizon (not a global minimum → removes a downward bias); the days interval
  is a proper Student-t CI on the expected mean (or `None` with `days_estimate_reliable=False`
  for n<2) instead of a degenerate zero-width `[mean, mean]`; `risk_free_rate` is deprecated
  (unused, out of scope).
- **z-score / percentile robustness** (#9, #12, #14): `z_score` / `percentile_rank` gain an
  opt-in `within=` grouping (relative_horizon / target_period / month) so standardisation
  happens within comparable groups (default unchanged for backward compatibility);
  seasonality-aware `deseasonalize()` and seasonal z-score; assessment percentile uses correct
  tie handling and a scale-invariant near-zero-dispersion guard (no more absurd z from a 1e-10
  divisor).
- **Exceptions** (#15): invalid-configuration paths in `timing`, `convergence`, and
  `visualization.config` now raise `ConfigurationError`, which **also subclasses the built-in
  `ValueError`** — fully backward-compatible with existing `except ValueError` / `pytest.raises(ValueError)`.

### Fixed — backlog
- `create_signal_report()` was silently dropping the assessment on **every** report (a
  3-positional `assess_signal` call swallowed by a broad `except`); reports now include the
  recommendation, confidence, and both significance dimensions. Regression test added.
- Cosmetic scipy `ConstantInputWarning` on constant rolling windows suppressed (#26).
- `Cohort.at_horizon` type hint now includes `range` (#19); `SignalAssessor(regime_recency=0)`
  correctly disables the recency window (was the `-0:` whole-slice trap).

### Documentation — backlog
- `convergence_threshold` units clarified — absolute (divergence units) in `convergence`,
  relative (fraction) in `bayesian`, now cross-referenced (#23); `pct_converged` documented as
  a settlement-level rate surfaced per horizon (#24); CLAUDE.md "Key Enums" corrected to the
  real 9-value `Recommendation` + simplified `TradeAction`, and `SignalStrength.NONE` (#22);
  README and CLAUDE.md updated for the new API surface.

### Tooling — backlog
- **CI** (`.github/workflows/ci.yml`) and **pre-commit** (`.pre-commit-config.yaml`) added
  (#27): ruff + black as blocking gates, mypy informational (pre-existing type debt under the
  strict config), pytest matrix on Python 3.10–3.12 installed with `[all,dev]` so the
  shap/sklearn/matplotlib/plotly paths run.
- Repository normalised with `black` (line-length 88) and `tests/` brought to a clean `ruff`
  state so the new gates pass repo-wide.

### Deferred (documented, not implemented)
- viz return type widened to `PlotFigure` (matplotlib/plotly union under `TYPE_CHECKING`,
  runtime `Any`) rather than a hard union (#21); a broader `ValueError→ConfigurationError`
  sweep beyond `timing`/`convergence`/`config` (other viz/explanation modules) and
  `from_long_dataframe` for `Settlements`/`DivergencePanel` remain as low-priority follow-ups.

---

### Earlier 0.6.0 work — whole-repository review fixes

#### Fixed (ultra-review follow-up batch)
- **Horizon mis-parse on non-ISO target periods (High)** — `align()` computed
  `relative_horizon` via `pd.to_datetime(period + "-01")`, which silently
  mis-parsed the documented `"Mar-25"` format to `2001-03-25` (horizon ≈ −286),
  corrupting all downstream horizon analysis. It now routes through the
  format-aware `utils.horizon.parse_period`. (`core/alignment.py`)
- **Three-vintage look-ahead now fully enforced (High)** — `VintagedForecast`
  validated only `data_vintage`; `model_vintage`/`forecast_timestamp` future-dating
  was accepted. All three layers are now validated. Comparison is at **day
  granularity**, so an intraday `forecast_timestamp` on the observation date is not
  treated as look-ahead, while genuine cross-day future-dating raises
  `VintageIntegrityError`. (`core/vintaged_forecast.py`, `utils/validation.py`)
- **`filter_dates` tz-aware crash (Medium)** — a tz-aware `observation_date`
  (DB/API ingest) raised an uncaught `TypeError`; the comparison bound's tz is now
  aligned to the column's. (`core/divergence_panel.py`)
- **`compression_rate` sign inversion (Medium)** — regressed *signed* divergence,
  so a converging negative-divergence cohort returned a negative slope (misread as
  diverging). Now regresses `abs(divergence)`. (`core/cohort.py`)
- **Undeclared `scikit-learn` (Medium)** — `explain_divergence()` imports sklearn;
  it is now declared in the `explanation` extra. (`pyproject.toml`)
- **`expected_convergence` guard (Low)** — now raises `ConfigurationError` when
  `exit_horizon >= entry_horizon` (previously returned negative nonsense); CI
  docstring clarified as a confidence interval on expected convergence, not a
  single-cohort prediction interval. (`analysis/timing.py`)
- **`assess_signal` period mis-parse (Low)** — `_compute_historical_context` used
  `pd.Period`, which collapsed `"Mon-YY"` to year 1 and corrupted the history mask;
  now uses `parse_period`-based keys. (`assessment/signal_assessor.py`)
- Added 8 regression tests (`tests/integration/test_fix_corrections.py`, now 22).
  Suite: **1149 passed, 6 skipped, 1 xfailed**; ruff clean.
- *Deferred (need a design call, mapped to NEXT_PHASE):* z-score/percentile-rank
  cross-target pooling, permutation-test one-sidedness, walk-forward overlap
  clustering, `risk_reward` collapse, dead `risk_free_rate`, and the
  `ValueError`→`ConfigurationError` consistency sweep.

#### Changed (behaviour-affecting — statistical methodology)
- **`test_predictive_power()`** now bases its verdict on a **permutation null**
  rather than the OLS p-value. Convergence is defined as `|entry| - |exit|`, so
  it mechanically contains the regressor and the naive OLS test was biased
  positive (regression to the mean / Galton). The observed slope is now compared
  against a seeded permutation null that preserves the mechanical identity but
  destroys any genuine entry→convergence link. `p_value` is the permutation
  p-value; `details` gains `permutation_pvalue`, `ols_hac_pvalue`,
  `null_mean_beta`, and `inference`.
- **`walk_forward_test()`** now tests directional hit-rate against the
  **majority-class baseline** (`max(q, 1-q)`) instead of a 0.5 coin flip, since
  convergence is usually positive under mean reversion and beating 0.5 is
  trivial. `details` gains `naive_baseline` and `base_rate_positive`.
- **`rolling_predictive_power()` / `predictive_power_by_horizon()`**: documented
  the upward IC bias from the contained-variable construction; these are now
  framed as descriptive diagnostics, with the corrected verdict deferred to
  `test_predictive_power()`.
- **`test_stability()`** docstring corrected: it screens the divergence
  *level/trend* series for structural breaks, not the predictive relationship.
- **`SignalAssessor`** gains `capture_rate` and `risk_expansion` constructor
  parameters; `expected_return` / `risk_reward_ratio` are now explicitly
  documented as *illustrative heuristics* (not calibrated forecasts or sizing
  rules) and labelled as such in `summary()`.
- **`assess_signal()`** now defaults `as_of` to the latest observation **for the
  requested target_period** (not the panel-wide max), and raises a guiding
  `InsufficientDataError` listing available targets when the target is unknown.

#### Fixed
- **Settlement fan-out**: `align()` now rejects duplicate `settlement_period`
  rows (defence-in-depth) that would otherwise silently multiply panel rows.
- **Spread-safe divergence**: `percentage`/`log` divergence in both `align()` and
  `DivergencePanel.compute_divergence()` now warn when the result is ill-defined
  (forward at/near zero, or non-positive values) — common for spread/margin
  products; `simple` is recommended for those.
- **Version single-source-of-truth**: `__version__` is no longer a stale literal
  (`0.4.1`); it is defined once in `py_tidysignals/__init__.py` and read
  dynamically by `pyproject.toml` via `[tool.hatch.version]`.
- **Lint gate**: `ruff check py_tidysignals/` now passes cleanly (was 158
  errors) — dead imports/locals removed, mutable default in `align()` replaced,
  `zip(strict=...)`, `raise ... from`, and `X | Y` annotations applied.
- Narrowed several broad `except Exception` handlers (notably the redundant
  `except (InsufficientDataError, Exception)` in `SignalAssessor`) so genuine
  errors are no longer masked as "insufficient data".

#### Tests
- Added `tests/integration/test_fix_corrections.py` (14 tests) locking in the
  permutation null, walk-forward baseline, settlement guard, spread-safe
  warnings, and assessment UX changes. Suite: **1141 passed, 6 skipped, 1 xfailed**.

---

## [0.5.0] — 2026-05-18

### Added
- **Bayesian convergence probability** (`analysis/bayesian.py`): `BetaPosterior` dataclass and `posterior_convergence_probability()` — Beta-Binomial conjugate prior update over completed cohorts, with `mean`, `mode`, `credible_interval()`, and `probability_above()` methods (requires `scipy`)
- **Assessment visualization** (`visualization/assessment.py`): three new plot functions — `plot_assessment_scorecard`, `plot_signal_evolution`, `plot_convergence_outcomes` — with full dual matplotlib/plotly backend support
- **`DivergencePanel.to_xarray()`**: exports panel to `xr.Dataset` with `(observation_date, target_period)` dimensions (requires `xarray`)
- **`Cohort.plot_path()`** and **`CohortCollection.plot_paths()`**: convenience wrappers delegating to existing plot functions
- **Example notebook 17**: `17_bayesian_convergence_probability.ipynb` — deep dive into prior sensitivity, sample-size shrinkage, regime shift effects, and the 90%-CI-lower-bound decision rule

### Changed
- **`detect_regime_breaks()`** replaced rolling z-score with **two-sided CUSUM** change-point detection; new `cusum_k` parameter (default 0.5); `threshold` now in σ units (default 4.0, was 2.0); output gains `cusum_pos` and `cusum_neg` columns
- **`align()` `compute_divergence` parameter**: new keyword argument `compute_divergence="simple"|"percentage"|"log"|False` replaces chained `.compute_divergence()` call (chained form remains supported)
- **`AssessmentResult`** gains `convergence_posterior: BetaPosterior | None` field and `convergence_credible_interval` property; `assess_signal()` uses the 90% CI lower bound as the operative convergence probability for confidence classification
- **`assess_signal()` signature**: `observation_date` / `as_of` are now keyword-only; old positional `assess_signal(panel, date, target)` form removed
- All end-to-end example notebooks (13–17) updated with Sprint 3 features and corrected API signatures

### Fixed
- `_compute_historical_context` in `SignalAssessor`: uses `pd.Period` comparison for target period ordering, fixing incorrect historical context for non-standard date strings
- `align()` `roll_convention` parameter: added clarifying comment that roll convention is stored for metadata only; calendar adjustment is out of scope
- `VintagedForecast.from_dataframe()`: added `forecast_timestamp` column mapping parameter
- Fisher z-transformation applied to IC before averaging across horizons (Sprint 2)
- ADF pre-check before Engle-Granger cointegration test (Sprint 2)
- FDR correction (Benjamini-Hochberg) applied to multiple testing in `validate_signal()` (Sprint 2)
- SHAP tests in `tests/explanation/` now skip gracefully when `shap` is not importable due to numba/numpy incompatibility

### Documentation
- `README.md` fully rewritten for v0.5.0 — removes all references to non-existent modules, corrects all API signatures, adds Bayesian and CUSUM reference sections
- `CLAUDE.md` updated: `analysis/bayesian.py` and `visualization/assessment.py` added to module map; API surface and test count updated

---

## [0.4.1] — prior release

Initial public release with core pipeline: vintage-aware data containers, DivergencePanel, cohort analysis, convergence analysis, timing optimisation, statistical validation, SHAP explanation, signal assessment, and 18 visualization functions.
