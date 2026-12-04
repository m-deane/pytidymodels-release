# Changelog

All notable changes to py-tidymodels will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed: predict with unquoted dotted column names

- `forge()` trusted formulaic's `required_variables`, which reports the parent of an unquoted dotted column (`feat.one` → `feat`, `fourier_p365.2_k1_sin` → `fourier_p365`). Fit succeeded and built the right design matrix; `predict` then raised `Required base columns missing`. Explicit formulas and `recipe_tune` (which joins raw column names) still hit this after #572 / #575 quoted rebuilt formulas and `y ~ .` expansion. `forge()` now maps that parent back to the design-matrix column.

### Fixed: `y ~ .` dot expansion quotes column names

- `ModelSpec.fit` expanded `y ~ .` with raw column names before `mold()` saw the formula. A recipe with `step_fourier(period=365.25)` under `y ~ .` (and any model fitted on a column such as `a.b`) still failed at `predict` with `Required base columns missing`. The case fixed in the previous entry was `y ~ date + x`. The expansion in `py_parsnip/spec.py` and in `mold()` now uses one quoting helper, `py_hardhat._formula_terms.formula_term`; `py_workflows._formula_terms` re-exports it. `forge()`'s fallback column check reads the raw name inside `Q('...')`.

### Fixed: formula quoting for recipe output, py_skills_ai packaging and recipe_tune

- A workflow that rebuilds its model formula from baked recipe columns now quotes every column name formulaic cannot read bare (`Q("...")`): dots, spaces, operators. Before, `step_fourier(period=365.25)` (columns `fourier_p365.2_k1_sin`, `_cos`) fit, but `predict` raised `ValueError: Required base columns missing from new_data: {'fourier_p365'}`. The helper is `py_workflows._formula_terms.formula_term`; it replaces two ad-hoc escapers that missed `.` and three formula sites that escaped nothing.
- `py_skills_ai`'s `skills/*/SKILL.md` and `README.md` are now package data, so `load_skill` works from a wheel or git install. It raised `FileNotFoundError` there; only an editable install had the files.
- `py_skills_ai` `recipe_tune` now applies each grid config: `linear_reg(**config)`, with unknown keys refused before fitting. It scores each fit on the held-out rows and returns `scores` (`config`, `rmse`, `n_assess`) and `best`. Before, every config fitted a plain `linear_reg()`, so the grid only set how many identical fits came back.

### Textbook: optimisation additions for broom verbs, path tables and desirability composition

- Chapter 50 teaches `OptimizeResult.tidy()` / `glance()` / `baseline_inputs`, `path_table()` and the public `derringer_desirability`.
- Chapter 60 teaches `optimize_desirability(group=)` on nested fits, and the composition options on the horizon path, including a refused combination.

### Textbook: backtest additions for broom verbs, origin stride, failure policy and stored-fit sensitivity

- Chapter 28 teaches `BacktestResults.tidy()` / `glance()` / `best_value()`, `rank_results(type="long")`, `VintageCV(step=)` and `on_all_failed=`.
- Chapter 93 teaches `keep_fits=True` with `BacktestResults.sensitivity()` / `BacktestResultsGrouped.sensitivity()`, `importance_over_vintages()` (with its refit cost) and the grouped `tidy()` / `glance()`.

### Textbook: signals additions for the WorkflowSet entry, series and quarterly dimensions, and inference

- Chapter 76 teaches `signals_from_workflow_set` and `SignalResultSet.collect_metrics()`, `group_col=` (with `assess=False` and per-group `assess_signal(..., group=)`), `target_period_format="Q"`, `forward_columns=` / `settlement_columns=`, and the `AssessmentResult` / `SignalAssessor` exports.
- Chapter 78 teaches `entry_exit_pairs()`, `inference=True` on `signal_ic` / `convergence_hit_rate` (block bootstrap, with a run where it is less cautious than the naive test), `as_of=` on the panel functions, and `panel.alignment_report`.

### Fixed: `step_boruta` MCP test no longer depends on whether BorutaPy is installed

- `test_build_recipe_step_boruta_with_columns_and_empty_params` used pure-noise data. With the optional `boruta` package installed, real Boruta correctly rejects every noise feature and the step raises "No features selected", so the test passed only on environments without BorutaPy. It now uses its own data in which `y` depends on `x1`, and passes with and without BorutaPy. The test still checks that `build_recipe` derives `outcome` from the formula.

### Fixed: as-of EDA notebook names `group_col` for `select_vintage`

- The intro of as-of notebook 01 and the claim it records (shared with 28-2) said `select_vintage(..., group_by=...)`, while the code calls `group_col=`. `group_by` is a deprecated alias of `group_col`. Both now name `group_col`. Notebooks 01 and 28-2 and `_state/belief_asof.json` are regenerated with the builder. Two notebook contract tests that matched the stale `group_by` text now assert the `group_col="group"` argument instead.

### Added: signals series and quarterly dimensions, WorkflowSet entry point, overlap-aware inference

- `signals_from_workflow_set(ws, ...)` runs `signals_from_workflow` once per workflow and returns a `SignalResultSet` with a long `collect_metrics()`. `signals_from_workflow` given a `WorkflowSet` raises `TypeError` pointing to it.
- `forward_columns=` / `settlement_columns=` rename the input columns; `restrict_forwards` reads the mapped column.
- `target_period_format=` takes a strftime format or the aliases `"M"` and `"Q"`. Quarterly periods are `YYYYQn`, `relative_horizon` counts quarters, and mixed cadences raise.
- `group_col=` carries a series key through `VintagedForecast`, `ForwardCurve`, `Settlements` and `align()`, which matches within group; metrics score per group. Ungrouped inputs behave as before. `group_col` needs `assess=False` and is refused before any refit otherwise; assess each series with `assess_signal(panel, tp, group=...)`.
- `signal_ic` / `convergence_hit_rate` take `inference=True` for block-bootstrap `p_value`, `conf_low`, `conf_high` and `n_eff`, which respect overlapping cohort pairs. No naive Spearman or binomial test is used. `entry_exit_pairs()` is public.
- The panel-first analysis functions take `as_of=` (equal to filtering with `panel.as_of` first), and the package docstring lists every point-in-time convention. `align()` records drop accounting on `panel.alignment_report`. `AssessmentResult` and `SignalAssessor` are exported.
- Mirrored in py-tidysignal (canonical-only `tidymodels.py` excluded).

### Changed

- `signal_ic` reports `n` as the number of cohorts used even when the IC is undefined (it was 0). MCP output and the dashboard Signals tab show "undefined" with that count.
- Two predictions for one target period raise a `ValueError` naming `target_period_format`, before `align()`.

### Deprecated

- `simulate_trades`, `default_trade_params` and `split_as_of_dates` take `panel=`; `panel_df=` and `df=` emit `DeprecationWarning`.

### Added: sensitivity caveats by default, point-in-time guard, backtest sensitivity

- `sensitivity()` takes a keyword-only `caveats=True`: the result's `metadata["caveats"]` holds the correlation and extrapolation caveats, and `caveats=False` skips the scan. The MCP server no longer scans a result twice, and `py_story` passes `caveats=False`. OAT is now treated as correlation-sensitive.
- `importance_over_resamples` raises `SensitivityError` when every analysed predictor in a split's assessment set is constant or NaN (for example, all blanked by point-in-time filling). Partial flattening does not trigger it.
- `BacktestResults.importance_over_vintages()` refits per vintage and reports importance over time; the docstring states the refit cost.
- `fit_backtests` / `fit_backtests_grouped` take `keep_fits=False`. With `True`, fold fits are stored (they survive `n_jobs>1`; an unpicklable fit becomes a named per-workflow error) and `BacktestResults.sensitivity()` / `BacktestResultsGrouped.sensitivity()` run on them. Results pickled before this change still load; the new readers raise `ValueError` asking for a refit with `keep_fits=True`.
- Chapter 34 (both textbook copies), the MCP guide and the final/34 notebook (regenerated) reflect the default caveats.

### Added: VintageCV origin stride, public `fold_context=`, `on_all_failed=`

- `VintageCV` / `vintage_cv` take a keyword-only `step=`, the stride between vintage origins. `None` keeps the old `skip` + `assess` spacing. `repr` shows `step=<n> dates`. This is VintageCV's own stride, not a port of `py_rsample.sliding`.
- `Workflow.fit` and `fit_global` take a public `fold_context=`. `_fold_context=` still works as an alias; passing both raises `TypeError`.
- `fit_backtests` / `fit_backtests_grouped` take `on_all_failed=None|"warn"|"raise"`. When every fit fails, the `UserWarning` now names `known_in_advance`, and the default also emits a `FutureWarning` that the default will become `"raise"` in a future release. Runs with at least one success emit nothing new.
- `py_backtest.analysis` exports `vintage_drift`, `forecast_horizon` and `revision_magnitude`, thin wrappers that delegate to the `BacktestResults` methods and return long frames.

### Deprecated

- `fit_backtests(group_col=...)` emits `DeprecationWarning` and delegates to `fit_backtests_grouped`, returning `BacktestResultsGrouped`. It used to raise.
- As-of notebooks 02 and 28-8 use `fold_context=` and `future_predictors="persistence"` in place of a hand-written `fillna`, and are regenerated from the builder.

### Added: optimisation path table and desirability composition

- `OptimizeResult.path_table()` returns a long, step-indexed frame (`.step`, date columns, decision variables, `.pred` or `.pred_<response>`) for horizon results from the `predict`, `forecast` and `roll_forward` scorers, and for the desirability horizon path.
- `optimize_desirability` takes `group=` to pick one group of a nested fit, and `scorer=`, `roll_forward=` and `history=` (one value, or a dict per response) on the horizon path. Combinations that have no defined meaning raise a `ValueError` that names them. The composition matrix is in the `py_optimize` docstring and `docs/api/optimisation.rst`. The nested-fit refusal message now also says "Pass group= to select one fitted group".
- `py_recipes.selection.derringer_desirability` is public. `scale` is an alias of `exponent`, giving both with different values raises, and unknown spec keys warn.
- `WorkflowFit.training_data` is a read-only property; `py_optimize` no longer reads the private `_raw_training_data`.
- The e2e-01 notebook gains an `optimize_inputs` step (Step 14), regenerated and executed.

### Added: broom verbs for backtest and optimisation results

- `BacktestResults` and `BacktestResultsGrouped` gain `tidy()` and `glance()`, and `rank_results(type="wide"|"long")`. The default stays `"wide"`, so existing frames are unchanged; `"long"` gives one row per workflow and metric. Any other `type` raises `ValueError`.
- `BacktestResults.best_value(metric)` returns the winning workflow's score, replacing the `rank_results().filter(like="rmse")` idiom in the as-of notebooks and their builder.
- `OptimizeResult` gains `tidy()` and `glance()` and a trailing `baseline_inputs` field, keyed like `best_inputs`, filled by every constructor (`optimize_inputs`, `optimize_path`, `optimize_desirability`, `optimize_shared`). Code that builds `OptimizeResult` positionally is unaffected, because the field comes last.
- As-of notebooks 04, 28-5 and 28-7 are regenerated from the builder.

### Fixed: Gdist notebook helpers

- `save_plotly`'s matplotlib PNG fallback, used when kaleido is missing, no longer draws bars as lines or drops heatmaps. It tries `fig.write_image` first, then draws each `make_subplots` cell on its own axes, bars with `plt.bar`/`plt.barh`, heatmaps with `plt.imshow` and scatters at their real x values. It coerces gaps to NaN and warns on trace types it cannot draw.
- `load_or_fit_backtest` builds one group-aware `VintageCV` and calls `WorkflowSet.fit_backtests_grouped`, instead of looping one `VintageCV` per group. It still returns `list[(group, BacktestResults)]`, with identical per-group metrics and predictions.

### Fixed: py_sensitivity docstrings

- `SensitivityResult` now documents what `importance_std` means for each of the 11 supported methods. Only PFI's value is repeat noise; Morris reports sigma, and the `__aggregate__` rows of a `compare_sensitivity` result carry the spread between models. It also lists every method and says which ones return `curves`.
- `ModelFit.sensitivity`'s docstring lists the supported methods instead of "Phase 1: pfi only", and the package docstrings name `WorkflowSet` instead of `WorkflowSetResults`.

### Fixed: time-series detection, PFI `n_jobs` and mixed perturb strategies in py_sensitivity

- `TIME_SERIES_MODEL_TYPES` now lists every raw-path time-series model type (`dynamic_reg`, `garch_reg`, `vecm_reg` and 14 others), and `is_time_series_fit` is False for `survival_reg`. A new `is_raw_path_fit()` (and `PreprocessBridge.is_raw_path()`) covers every `fit_raw` engine, survival included. The default perturb strategy, the baked fallback and the 2-D refusals use it, so `survival_reg` pdp/ice/ale behave as before, and SHAP still refuses raw-path fits with `NotImplementedError`.
- PFI warns that `n_jobs` is ignored when it is not 1, and `metadata['n_jobs']` records the value actually used (1).
- `compare_sensitivity` records `metadata['perturb_by_fit']`. When fits used different strategies it sets `perturb='mixed'` and warns, instead of reporting the first fit's strategy.
- The Morris case in `test_textbook_gaps.py` is skipped when SALib is not installed.

### Fixed: signal cohort completeness, zero-forward price ratio and missing publication column

- `Cohort.is_complete` now requires a non-null `settlement_value` on an M+0 or post-settlement row (`relative_horizon <= 0`). A settlement value on a pre-delivery row alone no longer marks the cohort complete. `align()` output already NaNs pre-settlement values, so its results are unchanged.
- `DivergenceExplainer`'s synthetic `price_ratio` is NaN where `forward_value` is zero, instead of a value near 1e10. Those rows drop out of surrogate training, and `explain()` on such an observation raises a `ValueError` naming the undefined features.
- `vintaged_forecast_from_predictions` raises `VintageIntegrityError` naming the frame and column when the publication-date column is missing, instead of a bare `KeyError`.
- `tests/test_signals/test_standalone_sync.py` now also checks the reverse direction: every `py_signals` module except `tidymodels.py` must exist in the standalone py-tidysignal copy.

### Textbook: addenda for SHAP fact sheets, `sup_f_test`, resample classes and nested result objects

- Chapter 18: "Reporting SHAP as facts" teaches `shap_fact_sheet()` (ranking, share of total, direction, additivity status incl. `violated`/`unchecked`) and `temporal_plot()` (which defaults to `show=True`, unlike the matplotlib SHAP plots) on a random forest of German daily gas demand.
- Chapter 21: "Testing for a break at an unknown date" teaches `sup_f_test` on the NW Europe Brent cracking margin (`refinery_margins.csv`): a break at 2019-12 with bootstrap p 0.005, why a naive `chow_test` p-value at the arg-max date is too small (0.028 vs sup-F 0.16 on a quiet stretch), conditioning on `X`, `n_boot=0` and the short-series error.
- Chapter 10: `ValidationSet`, `ManualRSet`, `SlidingResamples` and `ResampleAudit` (from `audit_resamples`), including `scheme="forward"` on a manual rset and the errors a shuffled `vfold_cv` gets when audited as forward.
- Chapter 14: reading `IterativeSearchResults` on real data, and crossing recipe options with `generate_recipe_combinations` / `count_recipe_combinations`.
- Chapter 82: `NestedResamples`, `NestedResultsSet` (from `nested_workflow_map`) and `NestedTuneGroupResults` (from `nested_tune_per_group`, with an undersized group in `skipped`).
- All 16 new code blocks run on real repository data and their pasted output was reproduced by re-running the blocks extracted from the chapters; `textbook-site/docs/chapters/` copies are byte-identical. No new chapter, so the canonical count stays 95.

### Fixed: per-group sort check for grouped lags; black dev pin; `suggest_recipe` series-id detection

- **Grouped windowed steps no longer warn on a correctly sorted panel.** `_warn_if_unsorted` ignored `group_by`, so a stacked panel sorted by series and then date (the right input for grouped lags) raised "Datetime column 'date' is not monotonically increasing" from `step_lag`, `step_diff`, `step_pct_change`, `step_rolling`, `step_lead`, `step_ewm`, `step_expanding`, `step_cumcount_sign` and `step_hampel` whenever `group_by=` was set. With `group_by` the check now runs within each group and warns only when a group's own time key (DatetimeIndex, first datetime column, or numeric index) decreases; the message names the first such group (e.g. `country='Belgium'`) and how many groups are affected. Without `group_by` the warning is unchanged. Checked on `european_gas_demand_weather_data.csv` (24 countries, sorted by country then date).
- **`black` dev pin matches CI.** The `dev` extra in `pyproject.toml` and `requirements-dev.txt` had `black>=24.0.0` while the lint job installs `black==26.10.1`; both now pin `black==26.10.1`. `tests/test_architecture/test_package_list_drift.py` asserts both equal the CI pin.
- **`suggest_recipe` series-id detection (behaviour change).** `_detect_panel_ids` could take any integer predictor that was unique within each date as the series id, such as an integer measure. Categorical/object/string columns are now tried first. An integer column is accepted only when it looks like an id: at most half as many levels as rows, and its (value, date) pairs fill at least half of the levels x dates grid. Choosing an integer id emits a `UserWarning` naming the column. New `suggest_recipe(..., group_by=None)` takes the id column(s) explicitly and skips detection; rows must still be in date order within each series. On `refinery_margins.csv` with `country` removed and an integer intake column added, no id is detected (it was picked before); with `country` present the id is still `country`. A within-date counter (1..k on every date) cannot be told apart from an integer id code, so it is still accepted, with the warning.

### Fixed: `suggest_recipe` lag leak on panel data, lossless result-bundle round trip; CI black covers all packages

- **`suggest_recipe` on stacked panel data (behaviour change).** The suggested `step_lag(lags=[1,2,3])` and `step_rolling(window=7)` on the outcome had no `group_by`, so they shifted by row across the whole frame. On `refinery_margins.csv` (sorted by date, then country) `lag_1` equalled the same-row outcome on 90% of rows. When a datetime column repeats, `suggest_recipe` now detects the series id (the categorical predictor with the fewest levels that makes date plus id unique, else all of them together; see the next entry for integer ids and `group_by=`), adds `group_by=<id>` to both steps and places them before encoding, since `step_dummy` drops the id column. If dates repeat but no column identifies the series, or rows are not in increasing date order within a series, no lag or rolling step is suggested and a `UserWarning` says why. Single-series output is unchanged. After the fix `lag_1` matches the outcome on 0% of refinery rows. Chapter 35 shows the new output.
- **Result bundle round trip.** `save_result_bundle`/`load_result_bundle` now keep `""` apart from missing values in text columns. The sidecar `schema` is a per-position list (name, label kind, dtype), so duplicate column labels save and load as they were (the earlier code mangled them to `x.1`), and integer, float and bool labels keep their type. Category columns keep a `""` category, their category order and the ordered flag. `datetime.date`, `datetime.datetime` and `pd.Timestamp` cells in object columns come back as those objects, not strings. tz-aware datetime columns that cross a DST change parse correctly. CSV files and `datetime_columns` are written as before, and bundles without a `schema` load through the old path. Remaining limits: Timestamp cells keep a fixed UTC offset rather than the zone name, other objects come back as `str()`, the index is not saved, and MultiIndex-column frames are written without a schema. Chapter 32 §32.10 is updated.
- **CI lint.** The `black --check` step in `.github/workflows/test.yml` now covers all 21 `py_*` packages except `py_signals` (it must stay byte-identical to the standalone py-tidysignal repo, formatted at line-length 88), plus `tests/`. black is pinned to `black==26.10.1` in the lint job (and, see the next entry, in the `dev` extra). flake8 and mypy scope are unchanged. `tests/test_architecture/test_package_list_drift.py` fails if a new package is left out of the black step, if black is unpinned, or if the blob-pinned yardstick fixture leaves the black exclude.

### Fixed: backtest failure warnings, outcome column and truth alignment

- `WorkflowSet.fit_backtests_grouped` docstring example now builds `VintageCV` with `group_col`, and both backtest examples pass `outcome_col` and `future_predictors="persistence"` so they run as written.
- Partial backtest failure (some workflows or workflow-group pairs fail, others succeed) now raises one aggregated `UserWarning` with the failure count and first error instead of printing each error to stdout. `fit_backtests_grouped` gains `suppress_warnings=False` to silence it. Errors remain in `.errors`.
- Backtest evaluation of a formula-less fit now scores against `VintageCV(outcome_col=...)` before falling back to the first numeric column.
- Backtest truth is aligned to predictions by index for any preprocessor (not only recipes) when predictions are shorter than the test split, so a leading dropped row no longer pairs `pred[0]` with the wrong actual. Positional trimming of unalignable vectors now warns.

### Fixed: py_backtest horizon and VintageCV docstrings; backtest plot `figsize`

- `BacktestResults.analyze_forecast_horizon` docstring now names the real output columns (`horizon`, `<metric>`, `n_folds`) and says the horizon is the fold-level lead time. It points to `collect_predictions_by_horizon` for per-step horizons.
- `collect_predictions_by_horizon(horizon_freq=...)` is deprecated. The argument was never used. Passing it now emits a `DeprecationWarning`; horizons are always counted in calendar months.
- `VintageCV` and `vintage_cv` docstrings cite `py_rsample.time_series_cv(cumulative=True)`. They previously named a non-existent `expanding` parameter.
- `plot_accuracy_over_time`, `plot_horizon_comparison`, `plot_vintage_drift` and `plot_revision_impact` on `BacktestResults` now document that they return a plotly `Figure`. Their `figsize` argument (inches, default `None`) now sets the figure width and height at 100 px per inch. It was previously ignored.

### Fixed: vintage noise on integer columns, the `first_release` warning and `len()` of a vintage split

- `create_vintage_data` no longer adds revision noise to integer or boolean columns (calendar fields such as month stay constant across vintages). A new keyword-only `noise_cols` chooses the noised columns explicitly.
- The `future_predictors="first_release"` FutureWarning in `VintageCV` is no longer used up by a fold where a warnings filter suppressed it. The next fold now still emits it.
- `len()` of a `VintageRSplit` now returns the number of training rows. It used to return 0.

### Fixed: input checks in py_optimize

- `optimize_desirability` now raises `ValueError` when `baseline` is passed together with `new_data` (the horizon frame replaces the baseline row, and a garbage baseline used to be silently ignored). It also raises when `baseline` is missing on the single-row path. `baseline` and `decision_vars` now default to `None` so horizon calls can omit `baseline`; `decision_vars` is still required.
- `py_optimize.predict.prediction_value` raises `ValueError` unless the `predict()` result has exactly one row. A multi-row result used to be silently reduced to its first row.
- `optimize_path(roll_forward=True)` and `scorer="forecast"` no longer report a broken import inside `py_optimize.roll_forward` or `py_optimize.forecast_score` as "not available yet". Only a missing module of that exact name gives the old message; any other import error propagates.

### Fixed: `control_bayes(acquisition="ucb")` in `tune_bayes` when minimising

- **`tune_bayes` with the `ucb` acquisition (behaviour change).** For a minimised metric, `_upper_confidence_bound` returned `mu - kappa * sigma`, but `_propose_location` maximises the acquisition score, so each guided pick moved toward the highest predicted value of the metric. The minimise branch now returns `kappa * sigma - mu`, the higher-is-better form that `ei` and `pi` already use, and maximise is unchanged. In chapter 94's seeded RMSE run the guided `ucb` picks were 1.25 to 1.29, the RMSE of the worst starting point; they're now 0.9956 to 0.9965 (#501).
- Acquisition names in the docs: chapter 14 described an `lcb` acquisition, which `control_bayes` refuses with `ValueError`, and its exercise passed `acquisition=` to `tune_bayes`, which has no such argument. Chapter 14 now describes `ucb` (for a minimised metric the score is `kappa * sigma - mu`), says `kappa` is used only by `ucb`, and its exercise sets `control_bayes(acquisition=...)` to `"ei"`, `"pi"` and `"ucb"`. Chapter 94 uses the same wording. `docs/examples/hyperparameter_tuning.rst` passed `acquisition="expected_improvement"` (`ValueError`) and `tune_bayes(iter=30)` (`TypeError`); it now uses `control_bayes(n_iter=30, acquisition="ei")`.

### Textbook: chapters 90-94, voice pass and addenda

- New chapters: 90 (the py-tidymodels skills repository), 91 (purged, combinatorial and walk-forward resampling for panels), 92 (cross-sectional ranks, rank IC and strategy-return metrics), 93 (point-in-time backtests) and 94 (tuning controls and selection steps: `control_race`, `control_bayes`, `control_last_fit`, `finalize_recipe`, `filter_parameters_anova`, `filter_parameters_bt`, `StepSelectIV`, `StepSelectGES`). The canonical chapter count is 94 (#489, #498).
- Voice pass on prose: chapters 1-49 went from 2,067 HARD and 214 FATAL voice-lint findings to 16 and 0, and chapters 50, 79 and 81-89 from 37 and 24 to 0 and 0. The Python code blocks of chapters 1-49 are unchanged apart from 7 new ones in chapter 36. Chapter 41 is now "Time-Varying Regression and Sequential Bayes Update" and chapters 84 and 87 start with "Planning"; the navs, the site index and the Streamlit listing carry the new titles (#489, #492, #498).
- Addenda: chapter 35 (selectors `ends_with`, `one_of`, `none_of`, `make_pattern_selector`), chapter 36 (`zero_inflated_reg`, `hurdle_reg`, `vecm_reg`, `dynamic_factor_reg`, `nnetar_reg`, `temporal_hierarchy`, `proportional_hazards`), chapter 63 (`plot_sensitivity`, `heatmap_2d`, `chart_fact_sheet`), chapter 82 (`nested_tune_random`, `nested_tune_race_anova`, `nested_tune_bayes`, `SelectionRule("pct_loss")`, `extract_procedure` into `nested_final_fit`) and chapter 85 (`py_yardstick.influence_diagnostics`) (#497, #498).
- Figures: 107 new PNGs under `textbook/textbook/images/`, all listed in `CHAPTER_ASSETS.md`. That's 36 for chapters 34, 50, 56-66, 69 and 75; 13 for the new chapters 90-93; 23 that plot table output in chapters 66-69, 84 and 87-89; 1 survival permutation-importance plot in chapter 34; 4 for chapters 82 and 85; and 30 for chapters 9, 20, 27, 35-39, 46, 47, 63, 71, 80, 82 and 94. Chapters 34, 50, 56-69 and 84-89 each have at least 4 figures (#489, #490, #492, #497, #498).
- Accuracy: chapter 13 shows the real `grid_random(param_info, size=20, seed=42)` grid. Chapter 15's `generate_recipe_grid` call passes step objects (the old `True` and `3` options raised `TypeError`). Chapter 27's crack share is 40% (it said 41%), chapter 46's naive Bayes test accuracy is 0.9 (it said 0.925), and chapters 01, 06, 36 and 37 give the current counts: 78 model spec files (77 active plus the deprecated `sarimax_reg`) and 99 registered (model, engine) pairs (#501).
- Data: `_md/__data/european_gas_demand_weather_data.csv` and `_md/__data/all_commodities_futures_collection.csv` are back in the repository, restored byte for byte from history. Chapters 02-08, 21, 31, 32 and 49 read them, and 23 tests that skipped without them now run.

### Changed: one name each for the date and group column arguments

- `py_backtest` and `py_workflowsets` now take `date_column` for the observation-date column and `group_col` for the group/series column, matching `py_rsample`. `group_col` keeps `group_by`'s type (a string or a list of strings).
- `group_by` is a deprecated alias for `group_col` on `VintageCV`, `vintage_cv`, `select_vintage`, `get_latest_vintage_data`, `final_revision_metrics`, `validate_known_in_advance`, `BacktestResults.analyze_revision_magnitude` and `BacktestResults.detect_revision_outliers`.
- `date_col` is a deprecated alias for `date_column` on `vintage_cv`, `BacktestResults`, `BacktestResultsGrouped`, `analyze_revision_magnitude`, `detect_revision_outliers`, `validate_known_in_advance`, `plot_forecast_vs_actual`, `hybrid_ts_workflowset` and `workflowset_from_template`. `vintage_cv` now accepts `date_column` in its third positional slot; `date_col` is keyword-only there.
- An old name still works and emits one `DeprecationWarning` naming the new parameter. Passing both names raises `TypeError`. Results are identical either way.
- Attributes keep their names (`VintageCV.date_col`, `VintageCV.group_by`, `BacktestResults.date_col`). Label-valued `group=` parameters (`optimize_inputs`, `optimize_path`, `optimize_desirability`, `BacktestResultsGrouped.get_group_results`) are unchanged: they name a group, not a column.
- The `VintageCV` panel-collapse error now says `group_col (formerly group_by)`.
- In-repo callers (`py_mcp`, the dashboard backend, the Gdist notebook builders), the textbook chapters 07, 15, 28 and 93 and the Sphinx backtest and workflowsets pages use the new names.

### Fixed: remaining review #428 findings

- **Penalised `linear_reg` (sklearn engine) influence (behaviour change).** `extract_outputs()` `leverage`/`cooks_d`/`student_resid` for Ridge, Lasso and ElasticNet fits now come from the penalised smoother, with the intercept unpenalised (`h_ii = 1/n + diag` of the centred smoother): Ridge `Xc (Xc'Xc + alpha I)^-1 Xc'`; Lasso the projection onto the nonzero coefficients (df = 1 + active-set size); ElasticNet `Xc_A (Xc_A'Xc_A + n alpha (1 - l1_ratio) I)^-1 Xc_A'` (sklearn's objective scaling). Cook's distance and studentized residuals use `p = trace(H)`, the effective degrees of freedom; `ols_influence(rank=)` accepts a float. Before, all three used the unpenalised OLS hat matrix and its rank. Other estimators get NaN columns and a `UserWarning`. `LinearRegression` and statsmodels output are unchanged. New helper `py_parsnip.utils.influence.penalized_hat_values`.
- **Diagnostic tests refuse to rank.** New `py_yardstick.DIAGNOSTIC_METRICS` (`runs_test`, `ljung_box`, `shapiro_wilk`, `adf_test` and their `*_stat`/`*_p` rows): `resolve_metric_direction` raises `ValueError` saying the name is a diagnostic test (statistic + p-value), not a score, unless `register_metric_direction()` opts in. `ljung_box`, `shapiro_wilk` and `adf_test` now carry `rankable = False` and `output_metrics` like `runs_test`.
- Dashboard: `MetricInfo` gains `rankable` (in `to_dict()` and `/api/workflow/metrics`), `False` for the four diagnostics. The primary-metric chooser skips them when falling back to `metrics.all`, an explicit diagnostic `metrics.primary` raises `ValueError`, and `/api/workflow/validate` reports it. The metrics are still computed and displayed.
- `Workflow._detect_outcome` (used by nested fits and per-group baking when a recipe declares no outcome) applies the same rule as `Recipe._resolve_outcome_name`: a declared outcome (workflow formula, recipe formula or `outcome` role) wins; `y`/`target`/`outcome` is guessed only when exactly one is a column and the recipe roles do not mark it a predictor; with no conventional name it keeps the first-numeric-column convention that `fit()` applies (with a warning) to a formula-less recipe, skipping columns the roles declare predictors. Several conventional names, or one declared a predictor, raise `ValueError` naming the candidates; `fit()` with a formula-less recipe also raises for several conventional names. It used to return the first conventional name present, ignoring declarations and roles. The first-numeric fallback is kept because nested and per-group fits of formula-less recipes on multivariate data depend on it (22 existing tests).

### Added: backtest-to-signals adapter and kept fits

- `py_signals.tidymodels.vintaged_forecast_from_backtest(results, *, wflow_id=None, product_type="spread")` builds a `VintagedForecast` from a `BacktestResults` without importing `py_backtest`: `vintage_date` becomes `observation_date` and `data_vintage`, the month of `results.date_col` becomes `target_period`, `.pred` becomes the forecast value (`value` in `to_dataframe()`). `wflow_id` is required when the results hold several workflows.
- `signals_from_workflow(..., keep_fits=False)` and `SignalResult.fits`: with `keep_fits=True`, `fits` is `{vintage: fitted workflow}` for `fit.sensitivity()` or `py_optimize`; default `None`. With `fit_at=`, the workflow is now fitted once and shared across vintages instead of refitted per vintage (same predictions).

### Fixed: review #428 follow-ups

- **`BlendedStack` intervals (behaviour change: bands are wider by default).** `predict(type="pred_int")` and `forecast(alpha=)` now use meta-learner residuals cross-fitted on 5 contiguous, unshuffled blocks of the out-of-fold candidate rows, instead of residuals scored on the rows the meta-learner was fitted to. `calibrate()` residuals still take precedence. Held-out coverage at nominal 90%: `rand_forest` meta-learner 0.760 → 0.905, `linear_reg` 0.876 → 0.887. Point predictions and coefficients are unchanged. Fewer than 4 stacking rows, or a meta-learner that cannot be copied, falls back to in-sample residuals with a `UserWarning`. The cross-fit cache is dropped when `meta_learner` is replaced.
- `blend_predictions(resamples=)` defaults to the new `"blocked"` option (contiguous, unshuffled k-fold); `"vfold"` still shuffles.
- The `blend_predictions` grid metric direction is resolved: a callable's `.direction` (`"minimize"`/`"maximize"`), else `py_yardstick.resolve_metric_direction(metric.__name__)`. `r_squared` is now maximised; target-valued metrics such as `bias` raise `ValueError`. `tuning_results.attrs["direction"]` records it.
- The parsnip meta-learner adapter matches columns by name; a renamed frame or a bare array raises `ValueError` instead of being mapped by position.
- **`stoch_vol_reg(engine="pymc")` in-sample variance (behaviour change).** `fit_data["cond_var"]`, `fitted_sd` (in-sample `conf_int` width), `conditional_variance`/`conditional_volatility` and train qlike are now the causal one-step-ahead variance E[exp(h_t) | r_1..r_{t-1}], from a bootstrap particle filter run per posterior draw (`one_step_variance()`; new engine args `filter_draws` and `filter_particles`, default 200). They were the full-sample smoothed variance, which looked ahead. `extra_outputs["log_variance"]` is still the smoothed state. Out-of-sample forecasts are unchanged.
- **`garch_reg` / `garch_multivariate_reg` prediction horizons.** Rows are placed by date: in-sample rows return fitted values and the filtered variance (mgarch: conditional correlation `R_t`, `.step` 0); future rows are forecast at their real step on the training frequency, so unsorted rows and gaps work. A future date off the training frequency raises `ValueError`. With exog, future exog is aligned by date, and a gap or duplicated future date raises. An irregular training calendar counts distinct future dates; numeric or missing dates keep the old row-order behaviour. Before, every row was forecast as steps 1..n in row order once any row was in the future, and mgarch ignored dates.
- PFI `feature_level="original"` realigns the re-baked permuted rows to the baseline, so a row-reordering recipe step (`step_arrange`) no longer inflates importances; a row-set or outcome mismatch raises `SensitivityError`. Duplicated caller indexes are supported.
- `select_auto._outcome_name` (used by `step_select_auto` and `step_predictor_retain`) and `Recipe._resolve_outcome_name` guess `y`/`target`/`outcome` only when exactly one is present and it is not a predictor; otherwise they raise or return `None`.
- `cubist_rules` with `neighbors > 0` warns at fit that in-sample fitted values and train metrics are optimistic and sets `fit_data["in_sample_optimistic"]`. Values are unchanged.
- `py_bayes` sampling falls back to numba when `pytensor.config.cxx` names a compiler that is not installed (`resolve_cxx()`).
- `runs_test` carries `rankable = False` and `output_metrics`.
- Dashboard: the feature-selection score table now covers `step_predictor_retain`. `/api/stacks/ensemble` `kind=simple` intervals are calibrated on out-of-fold ensemble residuals (members refit per fold); the response's `interval` gains `calibration` and `n_calibration`, bad `alpha`/`v` return 400. Held-out coverage at nominal 95% went from 0.9275 to at least 0.94.

### Changed: one history-step registry; sensitivity rejects unknown keywords

- `py_recipes/history_registry.py` is now the one list of recipe steps that read earlier rows. `py_sensitivity`'s `required_history_buffer`, the preprocess bridge and `py_workflows.history_bake` all use it. Before, the three lists disagreed. `step_lead`, `step_stationary`, `step_cumcount_sign`, `step_hampel`, `step_impute_locf` and others got no history buffer, so `perturb="raw"` was silently downgraded to `"baked"`. Steps that depend on every earlier row get the whole history. Selection-only steps such as `step_select_stationary` no longer trigger history prepending.
- `sensitivity()` raises `SensitivityError` for an unknown method keyword with a value, naming the key and the allowed keys. Before, `pdp(grid_resoluton=3)` silently used the 50-point default. A keyword passed as `None` counts as not set. `grid_resolution`, `n_bins`, `n_trajectories` and `shock_pct` stay accepted by every method, because `py_mcp` sends them to all methods.

### Changed: `garch_reg` intervals and ARMA-GARCH forecast variance

- `type="conf_int"` returns the two-sided `1 - alpha` interval from the fitted error distribution. `alpha` defaults to 0.05 (95%); it was a fixed 5%/95% pair (90%). Pass one `alpha`; several raise `ValueError` (use `type="quantile"`).
- With `ma_order > 0` (two-step ARMA-GARCH), `.pred_variance` is the outcome forecast-error variance `sum_{j<h} psi_j^2 * sigma2_{t+h-j}` from the ARMA's MA-infinity weights. It used to be the GARCH innovation variance alone, so intervals from h=2 were too narrow. Step 1 is unchanged.

### Changed: target-valued metrics refuse to rank; more metric directions

- `py_yardstick.TARGET_VALUED_METRICS` (`me`, `bias`, `tracking_signal` best at 0; `durbin_watson` best at 2; `interval_coverage` best at the nominal level) make `resolve_metric_direction` raise `ValueError`, so ranking, racing or backtest comparison by them fails instead of ranking by the wrong extreme. `me` used to be minimised. `register_metric_direction()` opts a metric back in.
- Now minimised: `hqic`, `wape`, `interval_width`, `winkler_score`, `quantile_score`, `expected_calibration_error`, `newsvendor_cost`, `rec_aoc`, `rroc_aoc`. Now maximised: `gini`, `pr_auc`, `auprc`.

### Added: `known_in_advance` for vintage backtests

`VintageCV`, `vintage_cv` and `VintageSplit` take `known_in_advance=[cols]`: predictors whose future values are known at forecast time (calendar features, holiday flags, scheduled inputs). In every `future_predictors` mode these columns keep the test key's first-release value. Before, `"unavailable"` set `month` to NaN and `"persistence"` copied the training-end month onto every test row. Nothing is exempt by default. The outcome, date, as-of and `group_by` columns, and columns not in the data, raise `ValueError`. A `future_predictors` callable never receives these columns and must not return them.

### Fixed: backtest plots use the observation date

Plots in `py_backtest.visualizations` choose the x-axis from an explicit `date_col`, then `BacktestResults.date_col` (the `VintageCV` date column), then the first datetime column that is not `vintage_date` or an as-of column. They used to take the first datetime column, often `vintage_date`, which stacked every observation of a fold on one x value.

### Fixed: `optimize_path(roll_forward=True)` rejects levers the recipe never saw

On a recipe fit, a decision variable that is not a column the recipe was prepared on raises `ValueError`. The recipe dropped it, so the search saw a flat objective and returned an arbitrary point.
### Changed: `optimize_shared` top line follows the nested NaN rule

`optimize_shared` used to report a finite mean `predicted`, `baseline_predicted` and `improvement`, while nested `optimize_inputs` reports NaN for the same stacked fields (the rule documented in `py_optimize/result.py`). Its docstring said the two used "the same stacking".

- `optimize_shared` now returns those three fields as NaN, and `to_dict()` gives `None`. Per-group values in `by_group`, `best_inputs`, `converged`, `method` and `n_evals` are unchanged.
- The shared mean the search maximised is still in `history["predicted"]` (feasible rows), and a warning points to it.
- Textbook chapters 60 and 84 print the new top line and read the shared mean from `history`.

### Fixed: backtest revision helpers on panels; `compare_vintage_vs_final` with `fit_resamples`

- `analyze_revision_magnitude` and `detect_revision_outliers` take `group_by=` (a column or a list). Revisions are keyed per group and date, and outlier statistics are computed within each group. Without `group_by`, a two-group panel used to collapse to one row per date. With the default `None` the output is unchanged.
- `compare_vintage_vs_final` accepts the result of `WorkflowSet.fit_resamples`, as its docstring said; before, it raised `AttributeError`. It still accepts a `BacktestResults`. Any other type raises `TypeError`.
- `final_revision_metrics` already supported `group_by` and is unchanged.

### Fixed: `optimize_path(roll_forward=True)` on real formula and recipe fits

`roll_forward=True` is meant to write each step's prediction into the next step's outcome lag. On real fits it did neither job. A formula fit such as `y ~ x + y_lag_1` was never detected, so every step reused the lag column in `new_data` without a warning. A recipe fit whose `step_lag` builds the lag crashed, because one row cannot produce a lag and a supplied `y_lag_1` collided with the one the recipe builds. The roll-forward tests used a stand-in fit, so neither route was covered.

- Formula route: `<outcome>_lag_<n>` predictor columns are rolled forward by name, with one `UserWarning` naming the rolled columns. Only row 0's lag values are read as history.
- Recipe route: `optimize_path` and `make_roll_forward_score_fn` take `history=`, the trailing raw rows from before the horizon. Step `t` scores `history` plus horizon rows `0..t`, with the outcome filled by earlier predictions, and takes the last prediction.
- A recipe-lag fit without `history=` raises `ValueError` naming it. So does a `history` that is too short, has missing values in the last lag rows, or lacks the outcome or a raw predictor.
- Textbook chapters 84 and 87 now use the working route. Chapter 84's earlier result (108.51) matched only because roll-forward did nothing.
- Not covered: recipes that also read the current row's outcome, such as `step_rolling` over the outcome.

### Fixed: MCP `run_signal_workflow` predicts M+0 and honours `date_col` / `pub_col`

The tool's point-in-time split fitted on rows dated up to the vintage and predicted strictly after it, so the settlement month (M+0) was never predicted. Its headline `signal_ic` and `convergence_hit_rate` were always null with `n` 0. It also accepted `date_col` and `pub_col` without passing them on, so renamed columns raised `KeyError`.

- The fit frame now holds published rows from months before the vintage month. The predict frame holds published rows from the vintage month on, the first `n_ahead + 1` of them (M+0 through M+`n_ahead`). On daily data the fit therefore sees slightly less history.
- `date_col` and `pub_col` are passed to `signals_from_workflow`.

### Changed: one metric direction across py_backtest, py_tune and py_workflowsets

Whether a higher metric value is better is now decided in one place, `py_yardstick.resolve_metric_direction`. It checks the `register_metric_direction` registry, then a metric function's `.direction` attribute, then the new `BUILTIN_METRIC_DIRECTIONS` table. An unknown name is minimised and raises a `UserWarning` that names the metric. An explicit `maximize=` argument still wins everywhere.

Behaviour changes:

- `WorkflowSet.rank_results` and the other py_workflowsets ranking paths now minimise `aic`, `bic`, `deviance`, `pinball`, `quantile_loss` and `rmsle`. They used to maximise them, which ranked the worst model first. Unregistered names are now minimised with a warning, matching py_tune. Diagnostics such as `durbin_watson`, `shapiro_wilk_stat`, `shapiro_wilk_p` and `ljung_box_stat` fall in this group: register a direction for them if you rank by them.
- py_backtest infers direction when `maximize=` is omitted. `BacktestResults.rank_results`, `extract_best_workflow` and `detect_performance_degradation`, and `BacktestResultsGrouped.rank_results`, `compare_groups`, `identify_problem_groups` and `analyze_group_stability` used to treat lower as better for every metric, so an `r_squared` of -1.0 ranked above 0.9. Each method takes `maximize: Optional[bool] = None`. For a maximise metric, `degradation_pct` is positive when the score falls, and `gap_from_best` stays non-negative.
- `py_tune` and `py_workflowsets` no longer keep their own direction tables. `py_workflowsets.ranking._MINIMIZE_METRICS` remains as a frozenset derived from the shared table, for its existing importer.

### Changed: py_signals metrics and `assess_signal` are group-aware

`signal_ic` and `convergence_hit_rate` used to deduplicate cohorts on `target_period` alone. On a stacked panel, such as two series that share target months, one group's cohorts replaced the other's. In a two-group example the per-group ICs are 1.0 and -1.0 (n 12 each), and the stacked panel returned -0.66 with n 12 and no warning.

- `signal_ic(panel, horizon=1, pooled=False)` and `convergence_hit_rate(...)` return one row per group, with columns `group, metric, value, n, horizon`. A panel without a `group` column is one group named `"all"`, the convention `py_signals.analysis.trading` already used. `pooled=True` appends a `"(pooled)"` row over every group's cohorts.
- On a single-group panel, `value` and `n` are unchanged. The frame gains a leading `group` column, so code that compares full column lists needs updating.
- `assess_signal(..., group=None)` and `DivergencePanel.assess_signal(..., group=None)` raise `ConfigurationError` on a panel with more than one group unless `group=` is given. The panel is filtered to that group before any other step.
- The private `_entry_exit` keeps its `(div, move, n)` return and pools every group.
- The dashboard `run_signals` response drops the `group` column for its single-series datasets, so the frontend `SignalsMetricRow` type is unchanged.
- Standalone port: `py_signals/tidymodels.py`, `py_signals/assessment/signal_assessor.py` and `py_signals/core/divergence_panel.py` changed and must be copied to `py_tidysignals`. `tests/test_signals/test_standalone_sync.py` checks this when the sibling checkout is present.


### Textbook: chapters 84-89 and figures for chapters 50-89

- New chapters: 84 (optimising a decision path and sharing a budget), 85 (diagnostic plots and residual tests), 86 (filter scores, retained predictors and supervised-step safety), and three `py_optimize` time-series case studies: 87 (refinery), 88 (gas pipeline location spreads) and 89 (gas storage).
- Chapters 50-83 had 3 chapters with figures; every chapter from 50 to 89 now has at least one (125 figures). Each figure is drawn with matplotlib from the chapter's own seeded data and real library output, by a re-runnable `textbook/scripts/generate_*_figures.py` script.
- Chapter 80 gains the two-step ARMA-GARCH mean and chapter 81 the `py_interpret` rule formatters.
- The chapters state the `py_optimize` limits they ran into: the `cumulative` path constraint bounds only the horizon total, `fixed=` is one scalar per path, `objective="cvar"` minimises the lower tail of `.pred`, and `roll_forward=True` does not compose with a `step_lag` recipe.

### Added: dashboard out-of-sample reconciliation

- `POST /api/reconcile/reconcile` accepts `new_data_file_id` (and optional `model_id`). The stored `<job>_nested.pkl` `NestedWorkflowFit` forecasts the uploaded file via `reconcile(..., new_data=...)` and returns the usual `ReconcileResult`. Unknown ids, missing hierarchy columns and unfitted groups return 4xx. The in-sample path is unchanged. Backend only; no frontend control yet.

### FoldContext on the global and cached-recipe paths

- **P2**: `Workflow.fit_global` takes `_fold_context`, and `WorkflowSet.fit_global_resamples` passes a
  `FoldContext(fold_index, n_folds)` per fold, so fold-aware recipe steps no longer see `None`. A cached
  recipe handed to `Workflow.fit(_prepared_recipe=...)` is stamped with the current fold's context on a
  copy. `fit_nested_resamples(flatten_folds=True, pre_prep_recipes=True)` now preps each fold's recipe on
  that fold's own training rows (new `_pre_prep_recipes_per_fold`) instead of sharing the last fold's
  recipe across all folds, which leaked later data into earlier folds on expanding windows.
### React dashboard

- **Classification fits on the standard path**: the executor predicted the held-out set with the
  default `type="numeric"`, which C5_rules, discrim_linear, discrim_quad, naive_bayes and
  logistic_reg reject, so every such run ended `completed_with_errors`. Classification fits now
  predict `type="class"` (fitted/forecast hold the labels, `prob_<class>` columns carry the
  probabilities, `residuals` is a 0/1 miss flag) and report a test `accuracy` stats row;
  regression is unchanged. Helpers live in `services/executor/classification.py`.
### R-parity diagnostics
- `py_parsnip.heteroscedasticity_tests(residuals, exog, endog=, tests=, alternative=, drop=)` runs
  Breusch-Pagan, White and Goldfeld-Quandt (statsmodels) and returns a tidy
  `test / statistic / p_value` frame. `linear_reg` (statsmodels and sklearn engines) now adds
  `white_stat`, `white_p`, `goldfeld_quandt_stat` and `goldfeld_quandt_p` to the `stats` frame next
  to the existing `breusch_pagan_*` pair. Goldfeld-Quandt uses observation order, as R `gqtest`
  does by default. White's auxiliary design grows with the square of the predictor count, so a
  White test over `white_max_cells` (default 20,000,000 cells) is skipped and reported as NaN;
  `heteroscedasticity_tests` warns when it skips, and `white_max_cells=None` lifts the budget.
- `poisson_reg` (statsmodels) now reports `leverage`, `cooks_d` and `student_resid` through
  `GLMInfluence`, like `glm`; `influence_outliers` works on it. `influence_outliers` on a fit
  without influence columns (e.g. `logistic_reg`/sklearn) now names the model type and engine and
  points to `glm(family="binomial")`.

### filtro parity (filter scores)
- `py_recipes.bind_scores`, `fill_safe_values` and `rank_best_score` (exported from
  `py_recipes`): bind tidy score frames into one wide predictor x score table (directions kept in
  `attrs`), replace missing/infinite scores by the worst (or, for best-side infinities, best)
  finite value for each score's direction, and rank predictors per score (`ties="min"|"dense"|...`)
  with a mean rank, without desirability functions.
- `step_filter_chisq(method="fisher")` now tests r x c tables with Fisher-Freeman-Halton (a seeded
  Monte-Carlo permutation p-value, 9999 resamples, `random_state=0`, also accepted by `step_filter_chisq()` and the `fisher_pval` score) instead of falling back to
  chi-squared with a warning (a scipy without r x c `fisher_exact` still warns and uses
  chi-squared). 2x2 tables are unchanged (exact `scipy.stats.fisher_exact`).
- `step_predictor_retain` docstring documents the explicit-formula caveat (use `y ~ .`).

### R-package parity: rule helpers

- `py_interpret`: R-parity rule helpers `rect_split_to_expr`, `combine_rule_elements`, `rule_expression`, `extract_rules(unit='rule'|'column')` (per-predictor `rule_fit` importance) and `num_ensemble_members` (trees, stack/ensemble members, rules). Existing `extract_rules`/`num_trees` output is unchanged.

### R-package parity: diagnostic plots

- `py_visualize`: R-parity diagnostics `plot_prediction` (predicted vs observed with y = x line), `plot_residual_lag1` (lag-1 residual scatter via `residual_lag1`), `plot_residual_boxplot` and `plot_residual_density` (multi-model |residual| boxplot and KDE overlay; accept fits, a dict/list of fits, predictions frames or `WorkflowSetResults` with `truth_col=`).

### Supervised steps

- **P2** (behaviour change): `Recipe.prep` raises the new `MissingOutcomeError` (a `ValueError`,
  exported from `py_recipes` and `py_workflows`) when a step with `is_supervised` true is prepped
  (`training=True`, the default) on a frame that has no outcome. A step can opt out for a
  configuration that never reads the outcome through `needs_outcome_for_prep()`
  (`StepSelectCorr(method="multicollinearity")`, `StepDegreeDays` with a fixed `base`), and an
  outcome named one level down (`StepSelectGeneticRL`'s `ga_step` / `ga_config`) counts. This replaces a silent no-op or a late unrelated failure. About
  70 allowlisted steps now declare `is_supervised = True` on the class; the
  `_SUPERVISED_STEP_TYPE_NAMES` allowlist stays only as the fallback for undeclared steps.
### Changed: StepBestNormalize scores transforms on time-series folds

- **Breaking default:** `StepBestNormalize` / `step_best_normalize()` default to `cv_type="timeseries"` (was `"kfold"`). The chosen transform can change on time-ordered data. `"kfold"` is still accepted and still warns that a shuffled fold can see future rows.
- **Fixed:** with `cv_type="timeseries"` or `"blocked"`, each fold was trained on every other fold's test rows, including later ones, so the "time-safe" option trained on the future. Each fold now trains on the splitter's own train rows, which all come before its test rows.
- **New:** `date_col=` sorts the rows by that column before the folds are cut and is never transformed. Without it, row order is taken as time order. The dashboard Best Normalize step defaults to time-series folds and passes `date_col` through.


### py_sensitivity design calls

- **P3**: `oat`, `tornado` and `elasticity` take `shock_type='proportional'|'additive'|'sd'`
  (default `proportional`, unchanged). `additive` moves the column by the shock in its own
  units, `sd` by that many standard deviations, so a ranking no longer depends on where the
  unit's zero sits. The type is stored in `metadata['shock_type']`; `tornado_chart` labels
  its traces to match.
- **P4, C64c** (behaviour change): `baseline=` is deprecated (`DeprecationWarning`); pass the
  baseline rows as `data`. Until it is removed, the baseline rows themselves are shocked and
  used as the reference, so tornado bars no longer carry a constant offset between a
  reference mean and a different set of shocked rows, and the elasticity denominator is the
  mean prediction of the shocked rows.
- **P6**: `h_statistic` is exported from `py_sensitivity`, takes `target` as optional (inferred
  from the fit) and is registered as `method='h_statistic'` (`pairs=`, `grid_resolution=`),
  scored one row per pair with `importance` = H².
- **P7**: `h_statistic` reports `interaction_variance`, the unnormalised
  `Var(PDP_12 - PDP_1 - PDP_2)`, next to `h_squared` and `h_stat`.
- **P11**: `method='morris'` takes `bounds={variable: (low, high)}` to override the sampled
  range, and reports `metadata['unsupported_share']` plus a `morris_off_support` caveat in
  `metadata['caveats']` with the share of design points that have no observed row nearby.
  The MCP caveat step now appends to engine caveats instead of replacing them.
- **C63a**: the sklearn PDP and ICE paths receive the shared quantile grid (minimum to maximum)
  as `custom_values`, so sklearn, statsmodels and raw paths sweep one grid. The sklearn
  path used to stop at the 5th and 95th percentiles.
- **C63b** (behaviour change): ICE `sample_size` keeps each curve's original observation id,
  builds the grid from all rows and subsamples only the curves. `metadata['n_observations']`
  is the number traced and `n_observations_total` the number of rows.
- **C63c** (behaviour change): ALE values are plotted at the bin centre as the mean of the two
  edge values (ALEPlot convention) instead of the upper-edge value, then centred with the
  bin-count weights. Every ALE curve value changes.
- **C64b**: `curve_line(result)` with no `feature` plots the top-ranked feature, not the first.
- **C66b, C66c** (breaking, one change): `ale_2d` weights importance and spread by cell count
  over non-empty cells, returns NaN `effect` for empty cells and reports `empty_cell_share`.
  `pdp_2d` subtracts each feature's 1-D partial dependence, so the surface is the interaction
  only (an additive model gives zero), reports `n_samples` per cell and `empty_cell_share`
  (grid cells with no nearest observation). All 2-D values and `importance` scores change.
- **C66d**: `plot_type='heatmap'` (`heatmap_2d`) draws `pdp_2d` and `ale_2d` surfaces and is
  their default plot.
- **C67b** (behaviour change): each PFI target draws from its own `SeedSequence` child keyed
  by the target's name. A target's permutations no longer change with `groups=`,
  `variables=` or ordering. Every PFI number changes once for a given `random_state`.
- **C68b**: `importance_bar` on a model or group comparison draws one trace per `model_id`
  (or `group`), grouped, instead of one merged trace.
- **C68e**: `WorkflowSet.sensitivity(train_data)` without `eval_data` emits a `FutureWarning`
  that `eval_data` will be required (it still scores on `train_data` for now).
- **C69c**: documented that a baked PDP on a binding with several baked columns averages
  separate one-column curves (not a joint effect); use `perturb='raw'` for the joint sweep.

### Changed (py_signals textbook gaps, chapters 76 to 78)

- `py_signals.tidymodels` (gap ch76-1): `signal_ic` and `convergence_hit_rate` score each target month once on panels with several observation dates per month and horizon (earliest entry at the horizon, latest M+0 exit). Before, `signal_ic` counted every row and `convergence_hit_rate` raised `ValueError`.
- `signals_from_workflow` (gap ch76-2): new `horizons=(1,)`, `date_col` and `pub_col` arguments; `metrics` has one `signal_ic` and one `convergence_hit_rate` row per horizon, and non-default column names reach `vintaged_forecast_from_predictions`.
- `signals_from_workflow` (gap ch76-3): the look-ahead check runs on each vintage's frames before that vintage is refit, so a leaky `frames_for` fails on its first bad vintage.
- `apply_style` / `reset_config` (gap ch77-4): `reset_config()` restores the matplotlib `rcParams` that `apply_style()` changed.
- `check_backend` (gap ch77-5): the error message lists backend names in sorted order.
- `convergence_by_quantile` (gap ch77-6): a target observed on several dates at the entry horizon enters once, so `n_cohorts` sums to at most the number of targets on sub-monthly panels.
- `stationary_block_bootstrap` (gap ch78-9): accepts a 2-D array and resamples whole rows; arrays with more than 2 dimensions raise `ConfigurationError`.
- `hac_slope_test` (gap ch78-10): `maxlags=0` is allowed and returns the plain OLS standard error; negative values still raise.
- Docstrings corrected (gaps ch78-8, ch78-11, ch78-12): `carry_adjusted_divergence` sign, `detect_regime_breaks` expanding metrics, `test_hac_slope` pairing.

### Added

- `garch_multivariate_reg()`: multivariate GARCH with constant (CCC) or
  dynamic (DCC) conditional correlation, `mgarch` engine (two-stage: arch
  univariate fits + scipy correlation stage; needs the `garch` extra).
  Raw-path multivariate outcome (`y1 + y2 ~ date`); predict types `numeric`,
  `conf_int`, `correlation`, `covariance`. GO-GARCH and copula models are
  deferred.
- `cubist_rules()`: Cubist rule-based model trees with committees and
  neighbour correction (`cubist` extra).
- `C5_rules()`: C5-style rule-set classifier with boosting. A pure-Python
  re-implementation, not the C5.0 binary.
- `py_interpret.extract_rules()` / `active_predictors()` accept
  `cubist_rules` and `C5_rules` fits and return the engine's rule table.
- `arfima_reg()`: ARFIMA(p,d,q) long-memory model with fractional `d`,
  `mle` engine (Whittle or CSS maximum likelihood).
- Supervised filter steps and `filter_scores` accept `case_weights=`. There
  is no case-weight role yet: drop the weight column from the formula.
- Bayesian PyMC engines for `arima_reg`, `garch_reg`, `exp_smoothing`,
  `gen_additive_mod` and `mars` (BART), and a new `stoch_vol_reg()`
  (AR(1) latent log-variance stochastic volatility, `pymc` engine).
- `py_bayes/utils/backend.py` restored (PyTensor numba fallback when no C++
  compiler is configured); `dynamic_reg` and the new PyMC time-series engines
  import it.
- Dashboard: the five new models are in the model catalogue; the PyMC
  engines are selectable on the five existing models, with the MCMC knobs
  (`draws`/`chains`/`tune`/`target_accept`, plus `garch_in_mean` and
  `trend_type`) routed through `ENGINE_EXTRA_ARGS`.
- `py_yardstick` strategy metrics ported from QS-Omega Strategy Lab
  `main/strategy_lab/metrics.py` (`7350089`): `sharpe`, `sortino`, `calmar`,
  `deflated_sharpe_ratio`, `deflated_sharpe_from_returns`, and `compute_pbo`.
  They return the same floats as Strategy Lab. Directions are registered
  (`sharpe` / `sortino` / `calmar` / `deflated_sharpe` / `dsr` maximize;
  `pbo` minimizes) so `py_tune` and `WorkflowSet.rank_results` agree.
- `rank_ic`: Spearman rank information coefficient for `metric_set` and
  `tune_*`. Pooled by default (the Optuna objective in Strategy Lab
  `_tune_xgb`); pass `group=` to average within-group correlations.
  Registered as maximize.

### Changed

- **py_optimize** (G2, breaking): `OptimizeResult.converged` now means the objective criterion is met. For `objective="target"` it is true when the prediction is within `py_optimize.search.TARGET_TOLERANCE` (1e-6, relative to `max(1, |target|)`) of the target, so an exact hit no longer reports `False` on the default budget, and a miss reports `False` even when the solver stopped cleanly. For every other objective it is the solver's success, as before. The solver's own flag is the new `OptimizeResult.solver_success` field, also in `to_dict()`. The MCP `optimize_inputs` text and the Optimise panel read the new meaning. `optimize_shared` follows the same rule: a shared-budget target hit within tolerance reports `converged=True` even when differential evolution exhausts its budget.
- **py_optimize** (G10): `docs/design/optimisation.md` states that `max_evals` is a target evaluation budget, not a hard cap. Behaviour is unchanged.
- **py_optimize** (G11, breaking): the monotone-bound shortcut no longer trusts the declared `expected_signs` blindly. It probes the fit at the lower bound, the midpoint and the upper bound, and when any step runs against the declared sign it skips the shortcut and runs the search. The warning stays and now gives the three predictions. A declared sign that the fit contradicts used to return `method="monotone_bound"` at the worse bound.
- **py_optimize** (G13, breaking): on a stacked nested result (`group=None`), `predicted`, `baseline_predicted` and `improvement` are NaN, and `to_dict()` reports them as `None`, because a mean of per-group outcomes (for example $/bbl per site) mixes units. A warning points to `by_group`. Passing `group=` still returns numeric values. `optimize_shared` keeps its mean, because that mean is the joint objective it optimises.
- **py_optimize** (G14): `baseline`, `decision_vars` and `fixed` accept a `{group: value}` dict on a nested fit, so each group can start from its own baseline row and search its own bounds. A keyed dict that leaves a fitted group out raises `ValueError`.
- **py_optimize** (G16): `optimize_inputs`, `optimize_path`, `optimize_shared` and `optimize_desirability` warn when a numeric decision bound passes the training range of that column by more than 5% of the observed range (`py_optimize.predict.RANGE_TOLERANCE`), because the model extrapolates there.
- **py_optimize** (G18): `optimize_desirability` adds a `pred_<response>` column per fit to `history` and sets the new `OptimizeResult.responses` field to each response's prediction at `best_inputs` (reduced over the horizon on a path search). `predicted` stays the composite.
- `pygam` moved from core dependencies to the optional `[gam]` extra
  (`pip install "py-tidymodels[gam]"`). PyPI pygam 0.12.0 requires
  `scipy<1.17`, so `py-tidymodels[mcp]` could not resolve into an
  environment locked at `scipy==1.17.1` (qs-omega: also numpy 2.4.6,
  pandas 3.0.5, xgboost 3.2.0, Python 3.11). `gen_additive_mod`, `lm_gam`,
  and `gam_boost` still import, construct, and register without pygam.
  Fitting any of them without the extra raises `ImportError` telling the
  caller to `pip install "py-tidymodels[gam]"`. `[all]` still includes
  pygam (and therefore `scipy<1.17`). `[mcp]` does not. GAM fit tests skip
  when pygam is absent, so the core gate stays green without it.
- `py_rsample.period_parser` builds timedeltas with an explicit unit.
  NumPy 2.5 deprecates `pd.Timedelta(days=n)` (generic unit) and will
  reject it. Period strings still mean the same spans.
- Package requires Python >=3.10. The 3.9 classifier, the NumPy 1-only
  environment marker, and the 3.9 CI jobs are gone. CI installs NumPy 2
  on Python 3.10, 3.11, and 3.12. The core pin stays `numpy>=1.25.0`, so
  a NumPy 1.x environment on 3.10+ still resolves. The `[report]` extra
  is `weasyprint>=67` (WeasyPrint 67+ needs Python >=3.10). The dashboard
  Space image installs NumPy 2 and keeps `nlopt<2.8`.
- `step_select_pcmci` ignores the `ddof` argument tigramite 5.2 still
  passes to `np.corrcoef`. NumPy 2 removed that argument (NumPy 1 ignored
  it). The workaround is active only around the PCMCI call.
- Core `numpy` requirement allows 1.x and 2.x. A clean install into an
  environment that already has `numpy==2.4.6`, `pandas==3.0.5`, and
  `xgboost==3.2.0` resolves without `--no-deps`. PyArrow stays `<26`,
  imodels `<2`, nlopt `<2.8`, and the `[bayes]` pymc/pytensor caps stay
  so a NumPy 1.x environment still resolves.

### Changed: py_stacks, py_story and fit_resamples design decisions

- G1/G19 `fit_resamples()` and `tune_grid()` predictions (`collect_predictions()`)
  now carry the outcome column, and `.row` is the row of the parent data
  (the split's `out_id`), not the position inside the fold's assessment frame.
  `Stacks.add_candidates()` finds the outcome without a hand-attached `actual`
  column. `last_fit()` predictions are unchanged.
- G4 `BlendedStack.predict(new_data, type="pred_int", alpha=0.05)` returns
  `.pred_lower` / `.pred_upper`: split-conformal bands from the meta-learner's
  out-of-fold residuals (the band `forecast(alpha=)` already used).
- G6 `WorkflowFit.evaluate(test_data, outcome_col=None, inplace=None)`. With
  `inplace=False` it returns an evaluated copy and leaves the fit unchanged.
  The default is still `inplace=True` this release and a `FutureWarning` says
  it will flip to `False`; pass `inplace=True` to keep today's behaviour.
- G22 `SimpleEnsemble.calibrate()` returns a new ensemble (like `refit()`)
  instead of mutating and returning `self`. Code that called `ens.calibrate(x)`
  and ignored the return value must now write `ens = ens.calibrate(x)`.
- G23 `SimpleEnsemble.refit(data, recalibrate=None)`. Calibration residuals
  still carry over, now with a `UserWarning` that the band describes the old
  members; `recalibrate=<hold-out frame>` calibrates the refit members instead.
- G11 A lag-named feature is `moderate` causal evidence only when a recipe
  `step_lag` of the fit produced it (source `temporal`, shown as "recipe lag
  step"). A name such as `brent_lag_1` typed into a formula is now `none`.
- G16 `check_enhanced_narrative(..., strict=True)` (and
  `NarrativeEnhancer(strict_guard=True)`) also rejects a causal verb the
  source lacks ("drives", "causes", "leads to", ...) and a dropped causal
  caveat ("causality not established", "has not been tested"). Off by default.
- G52 `NarrativeEnhancer.enhance_recommendations()` output passes the guard and
  falls back to the deterministic recommendations when it fails.
- G17 `variable_report(output="pdf")` falls back to the HTML string with a
  `UserWarning` when WeasyPrint is missing (it used to raise `ImportError`);
  `generate_pdf_report()` also catches missing Pango libraries and its warning
  names the file written.
- G28 The executive-summary direction clause prints the size of the effect:
  "Higher demand is associated with lower retail, by about 1.00 over its effect
  curve."
- G29 `ImportanceAnalyzer.analyze(method="coefficients")` on a linear model
  ranks by the standardised coefficient `|coefficient| * std(feature)`
  (`importance`; new columns `coefficient_standardized`, `feature_std`,
  `importance_basis`), so the order no longer depends on the units a column is
  stored in. `coefficient_abs` is still the raw value. Every linear-model
  narrative can change order.
- G30 The importance table adds `importance_share` and
  `importance_category_share` ('critical' at 30% of total importance and up,
  'moderate' at 10% and up, else 'minor'). `importance_category` (rank band) is
  unchanged. The feature narratives read the share column, so "a critical
  feature" now means a feature holding at least 30% of the total.
- G34 `relationship_type`, `linear_r_squared`, `slope` and `threshold_value`
  are computed on a fixed 50-point curve whatever `grid_resolution` is passed,
  so the label no longer flips with the resolution.
- G39 `analyze_time_varying_importance` anchors the last window on the final
  date and steps backwards (window dates change; the tail weeks are covered),
  and `window_size` accepts `weeks` (e.g. '26 weeks').
- G47 `generate_html_report(..., offline=False)` / `ModelStory.export_report(...,
  offline=)`: `offline=True` inlines plotly.js (about 3.5 MB) so the report
  works without a network and as a single file.
- G48 The PPTX executive summary is split across slides (about 1,200
  characters each) and written into the layout's body placeholder, so no empty
  placeholder is left behind; feature-story and recommendation slides use the
  placeholder too.
- G12 `StorySet.generate_all_stories(feature_units=, test_data=)` passes units to
  every story and evaluates each refit workflow on `test_data`.

### Unreleased (planned 1.2.0): migration

Package version is unchanged (still 1.1.0). These are the planned 1.2.0
behaviour changes, shipped so callers can migrate before that version bump.

- `future_predictors` now defaults to `"unavailable"` on `VintageCV`,
  `vintage_cv()`, and `VintageSplit`. Omitting it blanks predictor columns in
  `testing()` for test dates with no revision published by `vintage_date`
  (strict point-in-time). Pass `future_predictors="first_release"` to keep the
  previous fallback. That path still emits a `FutureWarning` when it fills
  test keys with values published after `vintage_date` (once per `VintageCV`;
  every `testing()` call on a standalone `VintageSplit`).
- `VintageCV` raises `ValueError` naming `group_by` when the frame has more
  than one row for the same observation date and as-of vintage and `group_by`
  is missing. Previously this emitted a `UserWarning` and vintage selection
  collapsed the panel to one row per date. Pass `group_by=` for panel /
  multi-series data. A single series with several revisions of one date
  (distinct as-of values) does not raise.

## [1.1.0] — 2026-10-28

### Fixed

- py_backtest: `BacktestResults.rank_results(by_vintage=False)` now computes
  `mean_<metric>`, `std_<metric>` and `n_vintages` from per-vintage metrics
  (previously `std_<metric>` was always NaN and `n_vintages` always 1).
- py_backtest: `plot_horizon_model_comparison(plot_type="bar")` no longer
  renders empty bars (horizon membership was checked against the integer
  index instead of the `relative_horizon` column).
- py_workflowsets: `WorkflowSet.fit_backtests()` now raises `NotImplementedError`
  when the resamples carry `VintageCV(group_by=...)`, matching the existing
  `group_col=` refusal. Previously it silently returned pooled predictions and
  metrics without the group column. Use `fit_backtests_grouped(resamples,
  group_col=...)` for per-group backtests. Direct `VintageCV(group_by=...)` use
  is unchanged.
- tests: `react-dashboard/tests/test_workflow_builder.py` is skipped under
  pytest (it is a standalone Playwright script for live servers; run it with
  `python react-dashboard/tests/test_workflow_builder.py`).
- tests: `test_package_list_drift.py` falls back to `tomli` on Python 3.10;
  `test_property_invariants.py` and `test_mcp/test_governance.py` skip when
  hypothesis / fastmcp are absent; `test_dashboard_main_sets_spawn_before_routes`
  skips when the dashboard backend deps (fastapi, slowapi, pydantic-settings,
  aiofiles) are absent.

### Changed

- Notebooks: `_md/06-vintage-backtest-goe-example.ipynb` stores a PNG next to
  every plotly figure (`pio.renderers.default = "plotly_mimetype+png"`) so the
  plots render on GitHub; `_md/05-forecasting-example-fs-recipes.ipynb`
  outputs refreshed.

### 2026-10-27 py_mcp agent-facing enhancements

Leakage audits, structured outputs and guidance for agents driving the library through MCP.
Everything is deterministic; no LLM is called anywhere.

#### Added
- `py_rsample.audit_resamples()` (with `ResampleAudit` / `AuditFinding`): checks resampling folds for train/test overlap, look-ahead (`test_not_after_train`), unsorted dates, insufficient gap for a label horizon, non-monotonic folds and group leakage. Returns structured findings instead of raising.
- `py_hardhat.formula_safety.check_formula()`: non-raising twin of `validate_formula` that collects every problem and suggests the nearest valid column. A test asserts it agrees with `validate_formula` on a corpus.
- `py_parsnip.engine_capabilities.capability_manifest()`: per-engine path (`standard`/`raw`), unsupported params and engine class, generated from the live registry.
- `py_causal.check_causal_assumptions()`: binary treatment, outcome/treatment leakage into covariates, missing or non-numeric covariates, arm sizes, covariate balance and propensity overlap; always notes that unconfoundedness is untestable.
- `py_interpret.shap_fact_sheet()`: ranked mean |SHAP|, share of total, effect direction and an additivity check.
- `py_sensitivity.sensitivity_caveats()`: correlated-feature, small-sample and sparse-ALE-bin caveats.
- `py_visualize.chart_fact_sheet()`: alt text and key statistics for residual and forecast charts.
- MCP tools (95 -> 105 tools, 15 -> 19 modules): `plan_resamples` (builds any rsample scheme and audits it), `get_engine_capabilities`, `check_causal_assumptions`, `estimate_treatment_effect` (refuses to run when the checks have errors), `snapshot_registered_dataset`, `list_dataset_snapshots`, `load_dataset_snapshot` (snapshot directory: `MCP_SNAPSHOT_DIR`).
- MCP tool `run_signal_workflow` (py_signals): runs the signal workflow from registered datasets, replacing the earlier plan to expose `signals_from_workflow`, whose callable argument (`frames_for`) cannot be an MCP argument.
- MCP prompts `split_planning`, `causal_analysis`, `hierarchical_forecast`, `reproducible_experiment`; resources `guide://leakage`, `guide://methods`, `guide://coverage`.
- Three tool-use eval pairs (engine capabilities, resample plan fold count, audit warning code); the set is now 13 pairs.
- `recommend_recipe_steps` alternatives: `py_mcp.recommend_engine.STEP_ALTERNATIVES` / `alternatives_for(step)` map every emitted step to alternative steps (each a real `Recipe` method) with a one-sentence "when". The markdown shows an **Alternatives** list under each recommendation and a separate "Alternatives by Step" JSON block; the `(priority, step, reason)` tuples and the Complete Step List array are unchanged, so the array still feeds `build_recipe` as-is.

#### Changed
- `generate_formula` now reports names that cannot be used safely (spaces, operators, `I()`), with a suggestion, instead of printing a formula that fails at fit time.
- `explain_with_shap` appends a JSON fact sheet to its markdown; `sensitivity_*` tools report `caveats` (markdown section and a `caveats` key in JSON output); `get_plot` appends JSON chart facts.
- The `time_series_forecast` prompt now has a leakage-check step using `plan_resamples`.

#### Not done (needs a decision or a missing dependency)
- py_mlflow tools `generate_model_card` and `detect_data_drift` are written but untested: `py_mlflow` imports `mlflow`, which is not installed in the development environment.
- Stacks and backtest tools already exist (`fit_stacks`, `run_backtest`, `run_vintage_backtest`).

### 2026-10-27 review and follow-ups (py_backtest + py_signals)

`py_signals` is the canonical copy of the signal-assessment code. The standalone
py-tidysignal package (`py_tidysignals`) mirrors it: the modules are identical after renaming
`py_signals` -> `py_tidysignals`, and `tests/test_signals/test_standalone_sync.py` checks this.
The `py_signals` entries below were made here and in the standalone package together.

#### Added
- `BacktestResults.diebold_mariano_test(model_a, model_b, h=None, loss="squared", alternative="two-sided", alpha=0.05, hln=True, by=None)`: a full Diebold-Mariano test on per-prediction loss differentials. The two models' predictions are paired on (`vintage_date`, `date`, plus any `by` columns). The variance is Newey-West (Bartlett kernel) with `h - 1` lags. By default the Harvey-Leybourne-Newbold small-sample factor is applied and the statistic is compared with t(T-1). `h=None` takes the largest number of predictions per vintage. (N7)
- `collect_predictions_by_horizon(zero_based=...)` and `compute_horizon_metrics(zero_based=...)`: `zero_based=True` labels same-month (M+0) predictions `"0M ahead"`. (N8)
- `VintageSplit` rejects a `future_predictors` value other than `"first_release"` or `"unavailable"` with a `ValueError`. The accepted values are listed in `py_backtest.vintage_split.FUTURE_PREDICTOR_POLICIES`. (N3)
- `py_signals.analysis.predictive_power_by_horizon()` returns `exit_ic` (Spearman(|entry|, |exit|)), `exit_slope` (OLS slope of |exit| on |entry|) and `mechanical_ic` (identical to `ic`), plus an opt-in `permutation_null=True` (`n_permutations`, `random_state`) that adds `perm_pvalue` / `perm_significant`. Existing columns and defaults are unchanged. (N6)
- `py_signals.analysis.rolling_predictive_power()` also returns `exit_ic` and `exit_slope`, computed per window on the same point-in-time pair set as `ic` (so `n_observations` applies to both). Constant input gives NaN with no `ConstantInputWarning`; there is no p-value, because overlapping windows violate iid. The new columns are appended after `n_observations`; the existing column order is unchanged (empty-result frames included).
- `py_signals` `posterior_convergence_probability()` raises a specific `InsufficientDataError` when cohorts have `settlement_value` but none has a `relative_horizon == 0` row; `align()` also warns when settlements matched rows but no `relative_horizon <= 0` rows exist.
- Regression tests: `tests/test_backtest/test_warn_policy.py` (11 tests), `tests/test_signals/analysis/test_predictive_power_statistic.py`, `tests/test_gdist_notebooks/test_goe_vintage_data.py`, `TestRankResultsMaximize::test_rank_summary_std_and_n_vintages_across_vintages` (`tests/test_backtest/test_backtest_review_fixes.py`) and `TestPlotHorizonModelComparison::test_bar_traces_have_data_for_present_horizons` (`tests/test_backtest/test_horizon_plots.py`).

#### Changed
- `py_signals` `rolling_predictive_power()` is point-in-time: a pair enters the window at date `d` only once its horizon-1 outcome is observed (`exit_date <= d`). Output dates move to month end and the NaN warm-up is longer. (PIT-1)
- `py_signals` `test_predictive_power`: `statistic` now comes from the same test as `p_value`. It is the one-sided permutation z-score `(beta - null_mean_beta) / std(null_betas)`: a negative value means the slope sits below the mechanical baseline, i.e. genuine reversion. It is 0.0 when the permutation null is degenerate. Before, `statistic` was the OLS-HAC t-statistic for slope = 0, which is large by construction because the slope is mechanically about 1 (it showed t=12.1 next to a permutation p=0.54). The OLS t is still available as `details["ols_hac_tstat"]`, next to `details["ols_hac_pvalue"]`. The docstring now calls the p-value "one-sided". Verdicts and p-values are unchanged.
- `examples/12_signal_quality_analysis.ipynb` (section 5): the output is now labelled "Permutation z" / "Permutation p", with the OLS HAC t shown for reference only. Removed the misleading note that said "a lower t-stat after horizon adjustment is expected".
- **VintageCV first_release `FutureWarning` fires once per `VintageCV`**, not once per fold. `VintageSplit` gains a private `_warn_state` field (`repr=False`, `compare=False`). `VintageCV` passes one shared once-flag to every fold; the flag is set only when the warning actually fires, so a CV where no fold needs the fallback never warns. A standalone `VintageSplit`/`VintageRSplit` still warns on every `testing()` call. The message, category and stacklevel are unchanged. Parallel workers each hold their own copy, so a loky run may warn once per worker process.
- **The horizon plots no longer emit the N8 `zero_based` `FutureWarning`.** `plot_horizon_error_timeline` and `plot_horizon_model_comparison` (bar and box) pass `zero_based=False` explicitly. Labels and values are identical to before (legacy labelling). The public `collect_predictions_by_horizon()` and `compute_horizon_metrics()` defaults are unchanged and still warn.
- The `test_model_significance` docstring now describes the method accurately (docs only). It is a fold-level paired t-test on per-vintage metric values, not a full DM test: it uses no per-prediction losses and has no Newey-West or HLN correction. The docstring points to `diebold_mariano_test`. Its behaviour and outputs are unchanged. (N7)
- Signal example CSVs: `settlement_value` is attached to horizon-0 (M+0) rows only; previously it was on all rows of a `target_period`.

#### Deprecated
- `future_predictors`: the default stays `"first_release"`. `VintageSplit.testing()` emits a `FutureWarning` when the first-release fallback fills test keys with values published after `vintage_date` (once per `VintageCV`, see Changed). The docstrings for `VintageSplit`, `VintageCV` and `vintage_cv` state that the default will flip to `"unavailable"` in a future minor release. Pass the value explicitly to pin the current behaviour and silence the warning. (N3)
- Horizon labels: by default (`zero_based=None`) M+0 predictions are still clamped to `"1M ahead"`, and a `FutureWarning` is emitted when that relabelling happens. The default will become `zero_based=True` in a future minor release. Pass `zero_based=False` to keep the legacy labels without the warning. (N8)

#### Fixed
- `BacktestResults.rank_results(by_vintage=False)`: `std_<metric>` and `n_vintages` are computed across the per-vintage metric values. Before, the metrics were averaged across vintages before the second group-by on `wflow_id`, so `std_<metric>` was always NaN and `n_vintages` was always 1. `mean_<metric>`, the returned columns, their order and the ranking order are unchanged. `by_vintage=True` is unchanged.
- `plot_horizon_model_comparison(plot_type="bar")` draws one bar per horizon present for each workflow. Before, the reindex list checked membership against the integer index from before `set_index`, so every bar trace was empty. Labels are unchanged (`zero_based=False`), and `plot_type="box"` is unchanged.
- `BacktestResults.analyze_coverage()` no longer raises `TypeError: type NAType doesn't define __round__ method` when a workflow's actual/interval columns use a nullable dtype (e.g. `Float64`) and every row is unscorable. Coverage is computed as a plain float. A workflow with no scorable rows reports `n_predictions=0`, `actual_coverage=NaN` and `is_valid=False`, matching the float64 behaviour.
- `analyze_coverage()` warns when it drops rows with a NaN actual or interval bound, instead of dropping them silently. (PB-3)
- `create_vintage_data()` raises a clear `ValueError` ("final_data has zero rows") for an empty `final_data`, instead of a raw pandas `KeyError` from the column reorder.
- `analyze_vintage_drift()` `drift_pct` is zero-baseline aware (`+/-inf` instead of a hard 0) and NaN when either value is missing, instead of `-inf`. (PB-2)
- `VintageCV` raises `ValueError` for an `outcome_col` not in the data, instead of silently skipping the outcome overlay. (PB-5)
- `VintageRSplit.testing()` and `select_vintage()` reset the index, so non-unique indexes no longer produce duplicated rows. (PB-1)
- `py_signals` `analyze_convergence` / `ConvergenceAnalysis.from_cohorts`: each horizon's `compression_rate` and `directional_consistency` compare it with the nearest further requested horizon that has data. Before, the comparison horizon was the neighbour in the requested `horizons` list, so a gap (a horizon missing from the panel, or e.g. `horizons=range(0, h+1)` on a `[h, 0]` slice) left both fields `None`. Results for gapped data change; dense data is unchanged.
- `py_signals` `ConvergenceAnalysis.compression_rate` and `.directional_consistency` (aggregate properties) return `nan` instead of `0.0` when no horizon has a value.
- `py_signals` docstrings: `analyze_convergence` / `from_cohorts` `horizons` and `DivergencePanel.at_horizon` say settlement is horizon 0. To measure entry horizon M+h to settlement, call `analyze_convergence(panel.as_cohorts(), horizons=[h, 0])` and read `get_horizon(0)`. `pct_converged` is a settlement-level scalar and does not vary by horizon.
- `py_signals` `predictive_power_by_horizon()` guards constant inputs (no `ConstantInputWarning`), and `CohortCollection.mean_path()` keeps numeric dtypes when empty. (STAT-1, F04)
- `py_signals` `test_stability` reads the three values statsmodels' `breaks_cusumolsresid` returns (it unpacked five, so it always returned `inconclusive`). Ported from standalone py-tidysignals.
- `py_signals` `SignalAssessor` defaults `reference_price` to the median forward value of rows observable on the assessment date, not the whole panel. An explicit `reference_price` is unchanged.
- `py_signals` `HistoricalContext.similar_cohorts` counts distinct settlement months; the row count is `similar_observations`, which the data-sufficiency gates still use, so recommendations and confidence levels are unchanged.
- `py_signals` `walk_forward_test` emits a `UserWarning` for windows skipped for too few cohorts and reports `windows_skipped_few_cohorts`, `min_train_cohorts` and `max_train_cohorts_seen` when it returns inconclusive.

#### Notebooks and example data
- `_md/__data/generate_gdist_fvm_synthetic.py`: put back the two-group panel generator (GOE_NW, GOE_MED; 1461 daily rows each, 2020-01-01..2023-12-31) that wip commit 10065ec03 had reverted. The gitignored `gdist_fvm_synthetic.csv` was regenerated (2922 rows).
- `_md/06-vintage-backtest-goe-example.ipynb`: the data cell builds the CSV when it is missing and selects the first `GOE*` group. It filtered on `group == "GOE"`, which gave an empty frame and a KeyError downstream. Re-run cleanly (45 cells).
- `_md/05-forecasting-example-fs-wflowsets.ipynb`: re-executed against the regenerated daily `__data/gdist_fvm_synthetic.csv`. All 32 cells run clean, and the stored outputs are refreshed (text only; the headless runner does not capture rich tables or plotly figures).
- `_md/05-forecasting-example-fs-recipes.ipynb`:
  - R-N11 `forecast` cell: the fit uses exogenous predictors, so `forecast(horizon=5)` with no `new_data` failed by design ("Required base columns missing from new_data"). The cell now passes the first 5 held-out predictor rows per group (outcome dropped) as `new_data`, and the horizon is inferred from them, giving 10 rows (5 x 2 groups).
  - `time_series_nested_cv` cell: `initial='36 months'` was sized for the old monthly data. On daily data it needs 1260 rows per group, but only about 1096 train rows exist, so it raised "Not enough data to create any splits". Changed to `initial='18 months'`, which gives 3 folds per group as before.
- The signal example notebooks (03, 06, 07, 08, 12-17) live in the standalone py-tidysignal repository and were repaired there; see its CHANGELOG.

#### Known issues
- `_md/05-forecasting-example-fs-recipes.ipynb`: stored outputs for `step_select_shap` and `step_safe_v2` are not refreshed. They need the optional extras `shap==0.48.0` ([interpret]) and `ruptures` ([regime]), which are not installed in the local venv.
- `py_signals` `predictive_power_by_horizon()` and `rolling_predictive_power()` measure the exit at horizon 1 (`divergence_at_horizon(1)`), not at settlement (horizon 0), although the `predictive_power_by_horizon()` summary line says "subsequent convergence to settlement". The column docs are accurate; the summary wording is not yet corrected.

### Earlier unreleased changes

#### Added
- **`py_signals`** (absorbed from the standalone `py-tidysignals` 0.6.1, import `py_tidysignals`): compares fundamental fair values with forward curves, builds divergence panels and cohorts, and scores whether a divergence converges to settlement. It sits in the consumer tier with `py_backtest` and `py_optimize`; no lower layer imports it. Needs Python 3.10+. `py_signals.tidymodels` refits a workflow at each forecast date and builds point-in-time fair values (`vintaged_forecast_from_predictions` raises `VintageIntegrityError` for any input published after its forecast date), plus `signal_ic`, `convergence_hit_rate` and `signals_from_workflow`. New `[signals]` extra (xarray). History and docs: `docs/signals/`.
- **Signals tab** in the React dashboard (classic shell and Spatial Hub): upload fundamentals, forward curves and settlements, refit a fair-value model at each forecast date, read the signal, see four server-drawn Plotly charts, run a fold-by-fold backtest, and copy a Python script that reproduces the divergences. Routes: `POST /api/signals/datasets`, `/run`, `/backtest/run`, `GET /api/signals/status/{job_id}` and `/figure/{job_id}/{kind}`. Every view carries "Research signal — not investment advice".
- `VintageCV(..., future_predictors="unavailable")` and `vintage_cv(...)`: blank predictor columns in `testing()` for dates with no revision by the forecast date, so test rows never carry values published after the vintage. The default stays `"first_release"`.
- `py_yardstick.register_metric_direction(name, "maximize"|"minimize")` and `get_metric_direction(name)`. `py_tune` and `WorkflowSet.rank_results` both read it first, so custom metrics rank in the same order in both.
- `scripts/regenerate_signal_panels.py` rebuilds the signal example panels with an M+0 observation per delivery month, writing only to `--out-dir`.
- Production-path example `notebooks/e2e_fit_forecast_postprocess_sql.py` (and the notebook beside it): fit `linear_reg` with `step_normalize(all_numeric_predictors())`, `forecast(h="6 months")`, `add_postprocessor(clip=(0, None))`, and `to_sql(..., dialect="sqlite")`. The smoke test is `tests/test_workflows/test_e2e_production_path.py`. It uses the `linear_reg` + normalize subset. The same exporter also scores poisson-log `glm` and sklearn `decision_tree`, and the extra steps from #304.

#### Changed
- `py_signals`: `DIVERGENCE_CMAP`, `OUTCOME_COLORS` and `DIRECTION_COLORS` are no longer in `py_signals.visualization.__all__`; they stay importable from `py_signals.visualization.config`.
- `py_signals`: `validate_vintage_integrity`, `validate_required_columns`, `validate_date_column`, `compute_relative_horizon` and `period_to_date` are now private (`_validate_...`, `_compute_relative_horizon`, `_period_to_date`) and no longer exported from `py_signals.utils`. Behaviour is unchanged.
- `py_signals.tidymodels`: `signal_ic` and `convergence_hit_rate` now share one rule for undefined rows. Rows with a zero move or zero divergence (hit rate), or constant input (IC), are excluded; `n` is the number of valid rows and both metrics are NaN when none remain. Before, a zero move scored 0.0 and a zero divergence with a zero move scored 1.0 in `convergence_hit_rate`, while `signal_ic` returned NaN. `signals_from_workflow` gains optional `fit_at`, `restrict_forwards` and `assess`; defaults are unchanged. The dashboard signals service now calls it instead of its own refit loop; route output is unchanged.
- `align()` warns when the forward curve's M+0 rows are dropped because the fair values stop at M+1; numeric results are unchanged.
- `calibration_report()` takes its Brier score and (uniform-bin) expected calibration error from `py_yardstick`.

#### Fixed
- Hierarchical Bayesian `update()` can be chained: a second `update()` raised `KeyError: 'mu_alpha'`; the hyperprior means and sds are now carried forward.
- Nested per-group `evaluate()` with a `group_by` lag no longer drops every test row; `WorkflowSet.evaluate` warns and records `evaluate_error` instead of printing.
- Selectors (including `make_selector`) are picklable, so fitted workflows with selector recipes can be saved; `where()` pickles lambda predicates through cloudpickle when it is installed and otherwise raises a clear `TypeError`.
- `predict()` keeps the original index labels of surviving rows when NaN-predictor rows are dropped.
- `step_eix` passes non-EIX columns through, can fit an unfitted booster in `prep()` (`fit_in_prep`), and honours a `columns` selection; the dashboard can select it (booster fitted on the training rows only).
- `step_select_genetic_algorithm` honours `columns=` and ignores datetime columns; `step_boxcox` and `step_cut` warn or reject instead of silently skipping; `step_fpca()` defaults to numeric predictors.
- Optional-dependency steps (`step_safe`, `step_safe_v2`, the pytimetk-backed finance steps, `step_detect_regime`, `step_clean_anomalies`, `step_select_pcmci`, `step_select_sage`) construct without the package and raise `<step> requires the '<pkg>' package. Install it with: pip install <pkg>` at `prep()`.
- XGBoost/LightGBM quantile predictions are sorted instead of cumulative-maxed; `huber_reg`, `quantile_reg`, `null_model`, `naive_reg` and `bayesian_ridge` return real `pred_int`/`conf_int` intervals (residual quantiles, not conformal).
- Metrics and yardstick warn with a count when they drop non-finite or zero-actual MAPE rows; R-squared is NaN for constant actuals; `quantile_reg` emits test rows after `evaluate()`.
- Workflows missing from a per-workflow `param_info` get `{}` plus a warning; `tune_genetic` raises when every candidate fails; `reconcile()` accepts named string methods; `drop_na_target` without `target=` warns.
- Dashboard: exported Python emits `all_numeric()`/`all_nominal()` to match what the backend runs; nested `/summary` lists every group; the pdp fallback uses the real training range (404 when none persisted); fitted-pickle failures no longer leave a truncated file and SQL export returns 409; threshold/buffer is rejected for classification models.
- **`py_signals` review fixes.** Rows with an unknown publication date now raise `VintageIntegrityError`; a predictions/rows length mismatch raises `ValueError`; `align()` no longer crashes on an unparsable forward-only period; `convergence_hit_rate` ignores NaN divergence and reports the valid count; `calibration_report` accepts numpy integer `n_bins` and rejects NaN probabilities.
- **Signals API.** Look-ahead input returns 422 naming `VintageIntegrityError` with the violations; a bad model, bad or unavailable dates, too few dates, over-folding and an empty forward curve return 400; job and dataset stores are capped; the fold backtest no longer drops the latest forecast date; figure and status payloads carry the research-signal label.
- **Signals tab.** Job polling stops on unmount, "Backtest by fold" uses the settings of the run on screen, and API validation errors show their message instead of `[object Object]`.
- **Packaging, docs and CI.** The `all` extra includes `xarray`; the codegen workflow triggers on `py_signals/**` and the signals backend; the layering test covers every package; `docs/signals/api/tidymodels.md` documents the adapter.
- `react-dashboard/deploy/Dockerfile` quotes its pip version specifiers (they were shell redirections), and the root dashboard Dockerfile copies `py_optimize`. Package lists (`ALL_PY_PACKAGES`, coverage source, CI smoke list) now include `py_optimize` and `py_signals`; `tests/test_architecture/test_package_list_drift.py` guards them.
- `py_backtest` plot functions default to `show=False`, so headless runs no longer open a browser.
- **High A1.** `import py_parsnip` then `import py_bayes`, and the reverse, both succeed. `pymc` is not imported until an engine method needs it. `get_engine` still loads `py_bayes` on a `pymc*` miss. Locked by `tests/test_architecture/test_parsnip_bayes_import_order.py`.
- The SQL tree size-guard test patches `sql_extra._MAX_TREE_NODES` on the module object. On Python 3.9, pytest 8's dotted `monkeypatch.setattr` raised `AttributeError` once the rest of the suite had imported `py_workflows.export`.

#### Performance
- `scripts/bench_dashboard_large.py` takes `--repeats` (median and minimum per scenario), records a host block, and adds scenario D: a many-group LightGBM nested fit with `step_normalize`, `step_lag`, and `step_naomit`. Scenarios A to C are unchanged. New `scripts/bench_dashboard_executor.py` runs the dashboard `WorkflowExecutor.execute()` and `save_results()` in-process on a grouped panel and a long single series, with per-phase timings and no server. Results for the local host are in `docs/reviews/dashboard-large-data-runtime-local-2026-10-24.md`.

## Pre-release (1.0.2 Beta) — 2026-10-23

Untagged Beta cut. `pyproject.toml` stays `version = "1.0.2"` with classifier `Development Status :: 4 - Beta`. GitHub Actions billing still blocks the release tag, so this heading is not a GitHub Release and there is no `v1.0.2` tag.

Work merged through `a14183cf` (#314) is summarised below, including filtro score objects (#305), the broader SQL scorer (#304), the large-fit performance pass (#310), complex-recipe hybrid fits (#311), the filtro catalogue (#307), nested `n_jobs` forwarding (#313), and the standard-VIF inverse (#314). Notes dated 2026-06-01 through 2026-08-16 were also unreleased; those headings now say 1.0.2 Beta. The 2026-05-20 `[1.0.2]` section is the previous written cut and is unchanged.

### Forecast
- `WorkflowFit.forecast` and `NestedWorkflowFit.forecast` take `h` as an alias of `horizon`, `conf_interval` as an alias of `conf_level`, and `alpha` as `1 - coverage`. A phrase such as `h="1 year"` is a `DateOffset` window at the inferred frequency (a daily year is 365, or 366 when 29 February is inside it). `actual_data` stacks ahead of the forecast. `conf_method` selects conformal split or conformal default. `keep_data` and `arrange_index` default to false. `conf_by_id` is rejected on a single fit.
- The dashboard forecast tab accepts the same phrase. Integers stay within 1–365. Invalid phrases return the library message as HTTP 400.

### Postprocessors
- `Workflow.add_postprocessor(clip=, round=, threshold=)` adjusts `predict`, `forecast`, and `conformal_predict` after the model scores. Forecast rows are adjusted before `actual_data` is stacked.
- Calibration (`calibrate="logistic"|"isotonic"|"beta"|"linear"`, `calibration_prop=`, or `fit(data_calibration=)`) trains on rows the model did not see. `buffer` with `threshold` writes an `equivocal` class. `expected_calibration_error` is in yardstick. `fit_nested` on a recipe workflow raises rather than calibrating in-sample.
- Quantile regression mode: `set_mode("quantile regression", quantile_levels=[...])` on `quantile_reg` (sklearn) and `boost_tree` (LightGBM, XGBoost, CatBoost).

### Recipes and filtro
- Column arguments on domain-constraint selection, grouped selection, DoWhy `treatment_cols`, and IV `instrument_cols` accept selector callables. `step_dummy(contrasts="treatment"|"sum"|"helmert"|"poly")` matches the R contrast helpers. `poly` requires an ordered categorical.
- `step_select_auto` blends training-only correlation, variance, and mutual-information scores. `suggest_model_type` labels an outcome as count, binary, continuous, or intermittent.
- Filtro-style scores (#305): `ScoreResult`, `score_corr`, `score_variance`, and `score_mutual_info` score training rows only. `step_predictors_best` and `step_predictors_desirability` delegate to `step_select_auto`. The selection catalogue lists those steps (#307).
- A recipe with no formula stamps a detected outcome before PCA, so that column stays in the baked frame, and `tune_grid` can score the PCA recipe. Raw hybrids recover dates by index when a recipe drops interior rows. `hybrid_model` trains on the baked frame. History-aware baking keeps test-row labels through lag and `step_naomit`. A missing nested group label still splits on pandas 2.3 (#311).

### SQL export
- `to_sql` scores a fitted `linear_reg`, gaussian-identity / binomial-logit / poisson-log `glm`, and sklearn `decision_tree` (#304). Steps include normalize, center, scale, mean/median/mode impute, dummy, log, sqrt, arithmetic mutate, raw poly, interact, and other. Natural logs use `LN`. Tree scores are nested `CASE WHEN` with a node and depth guard. Dialects: `ansi`, `sqlite`, `postgres`, `duckdb`. An unsupported step or model raises `NotImplementedError` that names it. There is no Spark path. `workflow_to_script` renders a refitting Python script. The dashboard has a SQL export tab and MCP exposes `export_workflow_sql`.

### Dashboard
- Filtered datasets keep roles for columns that survive a group exclusion and column drop. Data preview opens the fullscreen modal. A date window trims groups to a shared start or an inclusive range before the split. Per-group prep, pooled fallback, minimum group size, CV-metrics opt-in, and `n_jobs` sit in the WorkflowSet panel at the library defaults (prep on, fallback off, minimum 30, CV metrics off, one worker).
- Optional as-of vintage selection runs on preview, explore, recipe, workflow execution, forecast origin, what-if, and backtest. The What-If panel stores grouped permutation-importance groups. Compare explains SHAP over time, plots partial residuals, and profiles predictions on one shared axis. `pdp` is no longer a Compare analysis view.
- Variable-report PDF uses the optional `report` extra (`weasyprint>=62,<67`) and returns 501 with an install hint otherwise. Theme presets `dark`, `light`, and `bp` are opt-in for Dash (`theme_system="presets"`) and present on the React tokens. `bp` is a neutral placeholder.

### MCP and hygiene
- MCP `add_postprocessor`, `list_workflow_templates`, `create_workflow_from_template`, `sensitivity_importance`, `importance_stability`, `variable_report`, `optimize_inputs`, and `export_workflow_sql` follow the library surfaces above.
- Comparison callbacks receive the registered `workflow_results` object, and quoted Plotly, story, and AIPW names are imported (`flake8` `F821` clean). `plot_series_with_events` builds Plotly `customdata` from a NumPy object array so pandas 3 `StringDtype` does not raise. The CSV loader parses those date strings. A recipe that only drops leading lag rows is not reported as an unrecoverable outcome rescaling.
- Dashboard pytest collection no longer requires a machine-local gas-demand CSV, an unregistered `asyncio` mark, or Playwright.

### Performance
- Lone fits of at least 8,000 rows let sklearn `rand_forest`, `extra_trees`, and `bag_tree` use every core. Smaller fits stay on one thread. An explicit `set_inner_n_jobs()` still wins. Inside an outer `parallel_map` worker, those ensembles and XGBoost, LightGBM, and CatBoost stay on one thread. Predictions match the one-thread fit within 1e-8 (#310).
- `Workflow.fit_nested` with `per_group_prep=True` and `allow_pooled_fallback=False` does not prep the recipe on the full panel before each group. The pooled recipe is still built when prep is shared, when pooled fallback is on and a short group needs it, or when a group's own prep raises. Defaults stay prep on, fallback off, minimum group size 30.
- `step_vif(method="standard")` reads every column's VIF from one inverse of the standardized correlation matrix. On statsmodels 0.15 that matches `variance_inflation_factor` within 1e-8. statsmodels 0.14 does not standardize, and the same inverse matches it after that standardization. `method="ts"` is unchanged (#314).
- A standard multi-model fit honors `execution.n_jobs`. One nested workflow forwards `n_jobs` into the per-group fit, and the 120-group cap still applies. Several workflows in one set keep each inner fit sequential (#313).

### Documentation
- `docs/reviews/feature-selection-catalogue.md` lists every predictor-selection step. `docs/reviews/use-case-coverage.md` was rescored on `49b46563`. `docs/reviews/models-recipes-gap-review.md` records the 2025–26 delta. Textbook quickstart "Where sensitivity fits in the workflow" is executed by `tests/test_docs/test_sensitivity_workflow_placement.py`. Textbook-site chapters 07, 15, 21, 25, 27, 32, 34, 47, 49, and 50 match `textbook/textbook/chapters`.

The entries below are the same 2026-10-17 notes, kept in full.

### Performance
- `step_vif(method="standard")` computes every column's VIF from one inverse of the standardized correlation matrix. The values match statsmodels 0.15 `variance_inflation_factor` (standardized per-column OLS) within 1e-8 on a full-rank matrix. statsmodels 0.14 does not standardize, and the same inverse matches it after that standardization. A constant column still uses the per-column routine. `method="ts"` is unchanged.
- Large sklearn tree ensembles (`rand_forest`, `extra_trees`, `bag_tree`) use every core on a lone fit of at least 8,000 rows. Smaller fits stay on one thread. An explicit `set_inner_n_jobs()` still wins. Inside an outer `parallel_map` worker, those ensembles and XGBoost, LightGBM, and CatBoost stay on one thread so worker pools do not nest. Predictions match the one-thread fit within 1e-8.
- `Workflow.fit_nested` with the default `per_group_prep=True` and `allow_pooled_fallback=False` no longer preps the recipe on the full panel before fitting each group. The pooled recipe is still built when prep is shared, when pooled fallback is on and a short group needs it, or when a group's own prep raises. Group rows are split with one `groupby` pass. `per_group_prep` stays `True`, `allow_pooled_fallback` stays `False`, and `min_group_size` stays 30.

### Added
- **Quantile regression mode (R16)** — `set_mode("quantile regression", quantile_levels=[...])` on `quantile_reg` (sklearn) and `boost_tree` (LightGBM, XGBoost, CatBoost). Predict returns `.pred_q<level>` per level and `.pred` when 0.5 is requested. Existing regression-mode output, including `boost_tree(quantiles=)` columns such as `.pred_q10`, is unchanged. Other engines raise `ValueError` and name the supported engines. MCP `add_model` and `build_and_fit_workflow` take `mode` and `quantile_levels` and call `set_mode`. The same keys inside `model_params` or a workflow-set `params` dict are removed before the factory call.

- **Probability calibration and equivocal zones (R16)** — `Workflow.add_postprocessor(calibrate="logistic"|"isotonic"|"beta"|"linear", calibration_prop=)` fits the calibrator on the time-ordered tail; `Workflow.fit(data_calibration=)` takes an explicit held-out frame. The model never trains on those rows. `extract_postprocessor()` reports `calibrate` and `calibration_rows`. `buffer` with `threshold` writes an `equivocal` class, and class metrics drop it (`attrs["n_equivocal"]`). `expected_calibration_error` is in yardstick. The dashboard post-processing panel and the MCP `add_postprocessor` tool accept the same controls. `fit_nested` on a recipe workflow raises rather than calibrating in-sample.
- **Recipe selectors and dummy contrasts (R16).** Column arguments on domain-constraint selection, grouped selection, DoWhy `treatment_cols`, and IV `instrument_cols` accept the same selector callables as the other steps. `step_dummy(contrasts="treatment"|"sum"|"helmert"|"poly")` keeps full one-hot as `treatment` and matches R `contr.sum`, `contr.helmert`, and `contr.poly` otherwise. `poly` requires an ordered categorical. Recipe Studio exposes the contrasts control.
- **Filtro-style predictor scores (R14).** `ScoreResult` plus `score_corr`, `score_variance`, and `score_mutual_info` score training rows only. `step_predictors_best` and `step_predictors_desirability`, and the singular spellings, delegate to `step_select_auto` and keep the same columns.
- **Broader SQL scoring (R17).** `to_sql` also scores poisson-log `glm` (`EXP`) and sklearn `decision_tree` (nested `CASE WHEN`, with a node and depth guard). New steps: `step_log`, `step_sqrt`, arithmetic `step_mutate`, raw `step_poly`, `step_interact`, `step_impute_mode`, and `step_other`. Natural logs use `LN`. An unsupported step or construct still raises `NotImplementedError` and names it. No Spark.
- **Grouped permutation importance in What-If (R12).** `POST /api/whatif/sensitivity` accepts `groups` for `method="pfi"`, and `POST /api/whatif/importance-stability` accepts the same map. Every member must be a predictor of the fit. The What-If panel stores named groups and marks those rows. MCP `sensitivity_importance` takes the same JSON `groups` string as `importance_stability`.
- **Compare SHAP over time (R8).** `POST /api/results/shap-temporal` explains the named train or test rows (sampled past 200, cached per job) and returns mean absolute SHAP by period. Raw-path, Bayesian, and missing-shap fits return 422 with a pointer to What-If resample importance. `pdp` is no longer a Compare analysis view; the profiler and the What-If PDP panel cover that plot.
- **Variable report PDF (R32).** `GET /api/data/variable-report/{id}?format=pdf` returns a PDF when the optional `report` extra (`weasyprint>=62,<67`, the last line that supports Python 3.9) and Pango are installed, and 501 with an install hint otherwise. The Data Explorer PDF button stays disabled with that hint until `GET /api/data/variable-report-capabilities` reports WeasyPrint. The extra is not part of `all` because the dashboard image does not install Pango.
- **Dash dashboard theme presets (opt-in).** `create_dashboard(theme_system="presets")` (or `PY_TIDYMODELS_DASH_THEME_SYSTEM=presets`) applies the React dashboard's `dark`, `light` and `bp` presets to page chrome and live Plotly graphs through a preset selector. `bp` is a neutral placeholder pending confirmation. The default `theme_system="legacy"` keeps the original `emerald_dark` / `light` toggle unchanged, so rollback is one argument. Token values live in `py_visualize/dash/theme_presets.py`; a parity test parses `react-dashboard/frontend/src/theme/presets.ts` and fails on drift.
- **Compare partial residuals (R8).** `partial_residuals()` builds a tidy frame (`term`, `x`, `partial_residual`, `component`) from a fitted workflow's design matrix. The Dash comparison callback calls the same frame helper. `POST /api/results/partial-residuals` returns one panel per model, and the Compare analysis view plots those points with a smoother.
- **Workflow templates (R15)** — `core_tabular_workflowset()` and `hybrid_ts_workflowset()` in `py_workflowsets.templates` return an in-memory `WorkflowSet` (no recipe JSON). Missing optional engines are skipped with a warning. The dashboard gallery and MCP tools `list_workflow_templates` / `create_workflow_from_template` expose the same two setups.
- **Expected coefficient signs (R11)** — `Workflow.add_expected_signs({"price": -1, "income": 1})` stores one sign map. XGBoost, LightGBM, and CatBoost receive it as `monotone_constraints` in post-recipe column order. `check_sign_consistency` and `extract_outputs` flag linear coefficients that disagree, and the story narrative reports the check. The dashboard model step edits the same map.
- **Forecast argument parity (R23)** — `WorkflowFit.forecast` and `NestedWorkflowFit.forecast` accept `h` as an alias of `horizon`, `conf_interval` as an alias of `conf_level`, and `alpha` as `1 - coverage`. `actual_data` is stacked ahead of the forecast with `.key` of `actual` / `prediction`. `new_data` still supplies future exogenous rows on both the standard and raw paths.
- **Forecast leftovers (R23)** — a phrase such as `h="1 year"` is a `DateOffset` window at the inferred frequency, so a daily year is 365 or 366 when 29 February is inside it. `conf_method` selects `conformal_split` or `conformal_default`; omitting it keeps the conformal-then-native path. `keep_data` and `arrange_index` default to false. `conf_by_id` raises on a single fit and is accepted on a nested fit only when it equals `group_col`.
- **Forecast tab phrases (R23)** — the dashboard horizon accepts an integer or a phrase. Integers stay within 1–365. A phrase is previewed and forecast by the library, so a daily window that includes 29 February is 366 steps. `conf_method` appears only when a coverage is set. `keep_data` and `arrange_index` are off unless checked. Invalid phrases return the library message as HTTP 400.
- React dashboard theme presets (`dark`, `light`, `bp`) on the shared CSS tokens.
  `bp` is a neutral placeholder derived from the light preset; the palette is
  pending confirmation. Plotly themes of the same names are registered in
  `py_visualize.themes` (`light` and `bp` added; `dark` was already present).
- **Dashboard filtered datasets (R1, R5).** Data → Create filtered dataset
  keeps outcome, date, group, and predictor roles for columns that survive a
  group exclusion and column drop. Save as… stores a named copy with those
  roles in the dataset library. Auto-detect runs only when the parent has no
  roles. `POST /api/data/datasets/derive` applies the filter before any split.
- **Dashboard data preview (R4).** Expand data preview opens the existing
  fullscreen modal. Escape closes it. The inline table keeps its scroll window.
- **Dashboard date window (R3).** Trim all groups to the latest common start,
  or keep an inclusive start/end range. The Data tab banner shows rows and
  groups before and after. The same cut runs on preview and on workflow
  execution, before `initial_time_split`. Omitting the window leaves the
  uploaded rows unchanged.
- **Dashboard result-changing defaults (R7).** Per-group prep, pooled
  fallback, minimum group size, CV-metrics opt-in, and `n_jobs` sit in the
  WorkflowSet panel with the library defaults (prep on, fallback off,
  minimum 30, CV metrics off, one worker). The advanced fitting tab keeps
  the other fitting options.
- **Dashboard as-of data (R9, backend).** An optional
  `as_of = {vintage_column, as_of_date, selection}` keeps, for each date
  and group, the latest vintage known on that date via
  `py_backtest.vintage_utils.select_vintage`. Preview, explore, column
  profile, recipe bake and recommend, formula validate, auto_ml, workflow
  execution (before the split), forecast origin, what-if training rows,
  and backtest all apply it. The vintage column is removed from
  predictors. Run metadata stores `as_of`. Omitting it leaves the rows
  unchanged.
- **Dashboard as-of date (R9, frontend).** The Data tab sets one vintage
  column and as-of date. That snapshot is sent with preview, explore,
  recipe recommend, auto_ml, the workflow run, what-if, and backtest.
  A header badge shows it on every tab. Compare labels each run and
  warns when the dates differ. The forecast chart marks that date as
  the origin. Generated Python calls `select_vintage`. With no date set,
  those requests omit `as_of`.
- **py_optimize** (R21): `optimize_inputs()` searches decision-variable bounds over a fitted workflow without refitting. Predictions go through `fit.predict()` so the fitted recipe is applied. Continuous, integer, and categorical decisions, linear and callable constraints, and per-group nested fits are supported. Design: `docs/design/optimisation.md`.
- `importance_over_resamples()` scores PFI, leave-one-feature-out, or linear SHAP on each resample's assessment rows after fitting only on the analysis rows. User-defined `groups` permute or drop columns together. `plot_importance_stability()` draws the per-split spread. The What-If tab's Fold stability button and the MCP `importance_stability` tool call the same path.
- **Auto selection (R14)** — `step_select_auto(scores=[...], prop_terms=, top_n=)` blends training-only correlation, variance, and mutual-information scores with the Derringer ramp (the same function `py_workflowsets` uses). `suggest_model_type` labels an outcome as count, binary, continuous, or intermittent. `auto_ml(..., model_type="auto")` records that label.
- `variable_report()` and `variable_reports()` write a one-page EDA pack (distribution, stationarity, ACF, target relationship, selection votes). The Data Explorer downloads it as HTML, and the MCP `variable_report` tool returns the same page. PDF export uses WeasyPrint when that package is installed.
- Compare tab prediction profiler: `POST /api/whatif/profiler` scores each selected model with the existing What-If sweep on one shared axis (R8).
- **py_optimize** (R21): `method="auto"` solves an affine `linear_reg` with `scipy.optimize.linprog` or `milp`, and a one-dimensional expected sign with no constraint goes straight to the matching bound. `sign_check` flags a move that contradicts `expected_signs=` or `fit.expected_signs`. `optimize_desirability()` maximises a Derringer-Suich composite across several fitted responses.
- **py_optimize** (R21): the What-If tab has an Optimise panel backed by `POST /api/optimize`. The MCP tool `optimize_inputs` searches a registered fit. A textbook section and Sphinx pages document the API.
- **Script and SQL export (R17)** — `workflow_to_script` renders an in-memory workflow as Python that refits to the same predictions. `to_sql` scores a fitted `linear_reg` or gaussian/binomial `glm`, including normalize, center, scale, mean/median impute, and dummy steps. An unsupported step or model raises `NotImplementedError` that names it. The dashboard code export has a SQL tab (`POST /api/export/sql`) and MCP exposes `export_workflow_sql`.
- `Workflow.add_postprocessor(clip=, round=, threshold=)` applies clip, round, and a class threshold after `predict`, `forecast`, and `conformal_predict`. It does not train a calibrator. The MCP tool `add_postprocessor` sets the same object. Forecast rows are adjusted before `actual_data` is stacked, so reference rows are left unchanged. The dashboard model step sends the same adjustments on `POST /api/workflow/run`.

### Fixed
- A recipe with no formula and a PCA step now stamps the detected outcome before `prep`, so PCA leaves that column in the baked frame. A normalize-only recipe still scales every numeric column except `y`, `target`, and `outcome`. `tune_grid` on a PCA recipe can score `rand_forest` and `linear_reg`, including a `recipe_{index}_{field}` integer such as `num_comp`. `per_group_prep` stays `True`. The selector default stays `all_numeric_predictors()`. Nested group splits still keep a missing group label on pandas 2.3.
- Raw hybrids recover dates by index when a recipe drops interior rows, and fall back to the tail only for a leading lag drop that restarted the index. `Q("price-diff")` is unwrapped before `arima_boost` looks up exogenous columns. An irregular training index can still forecast when the recovered dates are passed as the forecast index.
- `hybrid_model` trains its submodels on the baked frame when PCA or dummy encoding removed those columns from the pre-recipe data, and predicts from that same frame.
- History-aware baking keeps the original test-row labels through lag and `step_naomit`, so a later date join can see an interior hole.

- Model-comparison interval, SHAP temporal, and PDP callbacks receive the `workflow_results` object registered with the page. Quoted Plotly, story, and AIPW names used in annotations are imported, so `flake8` `F821` is clean on those modules. Dash and NetworkX stay optional.
- `plot_series_with_events` builds Plotly event `customdata` from a NumPy object array. pandas 3 `StringDtype` values are an `ArrowStringArray`, and calling `.reshape` on it raises `NotImplementedError`. The same path still works on pandas 2.
- Dashboard pytest collection no longer requires a machine-local gas-demand CSV, an unregistered `asyncio` mark, or Playwright. Cancel-executor stubs accept the `cancel_check` argument. Sensitivity responses include `method`, `kind`, and `scores`. Iteration-state coverage uses `IterationState` after the formula-search routes were removed.
- The dashboard CSV loader parses date columns stored as pandas 3 `StringDtype`, so a date is not molded as a categorical factor. A recipe that only drops leading lag rows is no longer reported as an unrecoverable outcome rescaling. `IterationState.save` accepts a path-like destination.
- The dashboard review test for the advanced fit panel now requires the PR #268 wording that per-group prep stays on by default (`per_group_prep=True`), including the supervised-selection caveat.

### Documentation
- `docs/reviews/feature-selection-catalogue.md` lists every predictor-selection step with its implementation, supervised-allowlist flag, test, Recipe Studio entry, MCP category, and textbook mention. `step_safe_v2` is documented as the in-tree unfitted SAFE variant. The abbreviation BA is recorded as unverified (bat algorithm, bees algorithm, or backward elimination) and was not implemented.
- Textbook quickstart workflow reference: "Where sensitivity fits in the workflow" (split, fit, evaluate on the test split, `sensitivity()`, then the story), with an example executed by `tests/test_docs/test_sensitivity_workflow_placement.py`. Linked from chapter 7 and the Sphinx workflow and sensitivity guides.
- `docs/reviews/use-case-coverage.md`: use-case matrix rescored on `49b46563`. Clip, round, and threshold (`add_postprocessor`, #289), `optimize_inputs` (#259, #279, #285), and R1, R3, R4, R5, R7, R8, R9, R12, R21, and R32 are covered. Calibration on a separate split and a quantile-regression mode stay open under R16. Phrase horizons stay in `TODO.md`.
- Textbook site chapters 07, 15, 21, 25, 27, 32, 34, 47, 49, and 50 are byte-copies of `textbook/textbook/chapters` (50-chapter canon). Chapter 50 is in the site nav and index. The parity lock expects 50 canonical chapters.
- `docs/reviews/models-recipes-gap-review.md` gains a 2025–26 delta for workflows tailor post-processing, filtro, important, orbital, the parsnip quantile-regression mode, and recipes 1.3.0. Larger gaps are listed in `TODO.md` (calibration, equivocal zones, and the quantile mode under R16). `to_sql` for `linear_reg` and gaussian/binomial `glm` landed separately as R17; Spark and other models stay in `TODO.md`. `step_select_auto` landed separately as R14.

## [1.0.2 Beta] — 2026-08-16

### Fixed
- **Bayesian bug-hunt autopilot (9 rounds, 128 correctness bugs fixed + 3 direct regressions)** — an
  iterative find → adversarially-verify → fix → validate loop across the full stack (`py_parsnip` engines,
  `py_recipes` steps, `py_workflows`, `py_workflowsets`, `py_visualize`, `py_mcp` tools, `py_bayes`,
  `py_reconcile`, `py_mlflow`, `py_stacks`, and the dashboard). Every fix ships with a regression test.
  Commits: `1dd54f97`, `99f1d422`, `c74c7042` (round 7), `b1cc68d2` (round 8), `307ac78d` (round 9) — see
  each for full file:line detail, and `.claude_plans/bayesian_bug_hunt_autopilot_2026-08/checkpoint.md` for
  methodology and round-by-round history.
  - **Dead/silently-ignored parameters made real**: `croston_reg(alpha=...)` now genuinely controls SES
    smoothing (classic/sba only; validated + ignored-with-warning for optimized); `ets_boost(error=...)`
    now genuinely selects additive/multiplicative error (swapped stage-1 estimator to statsmodels
    `ETSModel`, the only class that models an explicit error term).
  - **Silent data corruption fixed**: NaN targets no longer corrupt `step_percentile`'s binning or
    `step_quantile_encode`'s `min_samples`/smoothing-weight gating; `apply_theme()` no longer permanently
    mutates the shared global theme registry via a shallow copy.
  - **Silent no-ops fixed**: the `add_step` MCP tool no longer discards the documented `columns=None`
    default into a zero-column selection; `create_workflowset` no longer silently collides model specs
    that share `model_type`+`engine` but differ in params.
  - **New validation added**: `seasonal_reg(seasonal_period_3=...)` now raises `ValueError` if
    `seasonal_period_2` is omitted (was silently producing `None`); `auto_ces(model=...)` and
    `theta_reg`/`auto_theta(decomposition_type=...)` now validate against their documented enum values
    at construction time instead of failing deep inside statsforecast/numba with an unlocalized error.
  - Plus fixes to `plot_panel_acf` (bare `ZeroDivisionError` on all-NaN `group_col`), `StepSafeV2` (spurious
    "already fitted" warning on every legitimate call), a dashboard light-theme Plotly trace-color bug, and
    a `conformal_predict()` crash on certain recipe row-drop combinations.

### Documentation
- `quickstart/COMPLETE_MODEL_REFERENCE.md`: `croston_reg` and `ets_boost` signatures updated to document
  the now-functional `alpha`/`error` parameters (previously omitted since the parameters were dead code).

## [1.0.2 Beta] — 2026-07-28

### Removed
- **Studio Formula search** — removed the `FormulaSearchPanel` UI (Build & Execute + Model Comparison), its
  `src/api/iteration.ts` client, Vitest/Playwright coverage (`iter.spec.ts`), and the dashboard-only backend
  wiring (`api/routes/iteration.py`, `services/iteration_search_executor.py`, `/api/iteration/*` routes).
  The underlying `py_workflowsets.iterative_search` / `py_workflows.IterationState` **library** feature is
  unaffected and remains available outside the dashboard (its own tests under `tests/` still cover it).

### Fixed
- `crypto.randomUUID()` is only defined in secure contexts, so the Formula Grid and Recipe Grid builders
  crashed on mount (`TypeError`, caught by the error boundary) whenever the dashboard was served over plain
  HTTP from a non-localhost origin (LAN IP, reverse proxy, container bridge). Added `src/utils/genId.ts` — a
  guarded UUID generator falling back to `crypto.getRandomValues()` (RFC 4122 v4, still cryptographic) — and
  routed all 25 call sites across the grid-builder components through it.
- `ModelComparisonTabNew.tsx` read `useWorkflowStore((s) => s.fitMode)`, but `fitMode` lives at
  `s.workflowSetConfig.fitMode`; the selector always returned `undefined`, silently defeating the
  nested-vs-standard fit check. `tsc` caught this — no CI job runs it.

## [1.0.2 Beta] — 2026-07-25

### Added
- **`py_workflowsets.iterative_search`** — multi-round WorkflowSet / formula search driven by `IterationState`
  (`shortlist_expand` / `pool_only` / `candidate_fn`, resume via `state_path`, empty-success raises).
- **Studio Formula search** — `POST /api/iteration/search/start` (+ status/cancel), `FormulaSearchPanel` in
  Build & Execute and Model Comparison (Promote to Compare); Vitest coverage.
- **Playwright Chromium E2E CI** — `react-dashboard/frontend/e2e/` journeys (NODATE, LAG, RECOMMEND, CANCEL, ITER)
  with hard-fail `.github/workflows/dashboard-e2e.yml` (traces uploaded on failure).
- Textbook Ch14 section + quickstart `ITERATIVE_WORKFLOW_SEARCH.md` + notebook cells for iterative formula search.

### Fixed
- Cooperative cancel before any successful `iterative_search` round returns `convergence_reason="cancelled"`
  (no longer misclassified as empty-success `RuntimeError`).
- Frontend `src/api/residuals.ts` Python-style docstring broke `tsc` — converted to a JSDoc comment.

## [1.0.2 Beta] — 2026-07-24

### Fixed
- **Consolidated ultrareview release-gate closeout (Waves 0–6):**
  - DOC-FIT: textbook / textbook-site / notebooks use data-first `spec.fit(train, formula)`
  - Workflow recipe fits now **extend** the formula with engineered columns (e.g. `step_lag` → `sales_lag_*`) so models and sensitivity PFI see lag descendants
  - Code-ledger Python round-trip preserves `includeCvMetrics`
  - Optional-dep regression modules (`shap` / `ruptures`+`kneed` / `feature_engine` / `prophet`) `importorskip` cleanly under `[dev]`
  - pytest warning pollution: `filterwarnings=always` + restore `warnings.warn` between tests
  - MCP markdown serialization falls back when `tabulate` is absent; `[mcp]` lists `tabulate`
  - sklearn PDP/ICE cast integer columns to float (sklearn ≥1.6 rejects int grids)
  - TUNE-EMPTY: parallel all-fold failure tests expect `RuntimeError` (no empty-success)
- **Bayesian ultrareview closeout (N1–N10 + live PyMC verification)** after PRs #91/#92:
  - `dynamic_reg` `conf_int` honors `alpha` and uses estimated `sigma_drift_*` × \(X^2\) for OOS intervals
  - Forecast API accepts inline `new_data` (FE CSV upload); phantom `upload_new_data` remediation removed
  - Frontend serializes `include_cv_metrics`; unknown recipe selectors raise instead of silent defaults
  - `WorkflowSet.tune_grid` used by the dashboard executor (partial per-workflow grids)
  - Stacking Comparison sub-tab ON by default (`VITE_ENABLE_STACKING=0` to hide)
  - Chart theme leftovers migrated to CSS design tokens

### Changed
- **CI main test job** ignores `tests/test_interpret/` (covered by hard-fail `test-optional`)
- **`[bayes]` extras pinned for numpy 1.x**: `pymc>=5.10,<5.26`, `pytensor>=2.30.2,<2.32`, `arviz>=0.16,<1`
  (avoids pymc 6 / pytensor 3 pulling numpy≥2 against the core `numpy<2` pin).
- **CI `test-bayes` job hardened**: installs `python3-dev`, runs on PRs, hard-fails (no `continue-on-error`),
  asserts numpy 1.x after install, runs dynamic_reg + sequential `update()` suites.

### Verified
- Live MCMC: `test_pymc_dynamic_reg` / `test_pymc_update` / hierarchical + poisson/logistic update — **all passed**
- Dashboard e2e harness `40_dynamic_reg_preem.json` — **PASS** (real coefficients + fitted series)
- Ultrareview blockers + dashboard executor regressions + frontend Vitest/`tsc` — **green**

## [1.0.2 Beta] — 2026-06-06

### Fixed
- **Reports tab (React dashboard) robustness** across single/multi-model, grouped, rank-only/CV-summary,
  time-series, classification, and empty/null result shapes: `coefficient_forest` no longer emits NaN
  SVG coordinates on null coefficients, `feature_importance` shows a placeholder instead of NaN bars,
  `acf_plot` sorts residuals by date and restricts to the first model, and the group slicer now filters
  the metrics table consistently with the charts. Print mode resets via `try/finally` so a throwing
  `window.print()` cannot leave the tile toolbar hidden.
- **Reports export routes** (`/api/export/{html,pdf,pptx,dashboard-snapshot}`): null
  `execution_time_seconds`, null coefficient estimates, and non-numeric (classification) prediction
  columns no longer 500 the report generators (new `_safe_float`, `_coefficients_are_numeric`,
  `_numeric_pred_series` helpers). Added the first regression tests for these routes
  (`react-dashboard/tests/test_export_reports.py`).

### Changed
- **Reports export menu** now offers HTML and "PDF (Print)" only. PDF is produced via the browser
  print dialog (works for imported results too — no backend renderer needed); the PowerPoint option was
  removed because its backend route is a stub (writes a `.pptx.json`, not a real deck) and `python-pptx`
  is not a dependency.
- Replaced deprecated `String.prototype.substr()` with `.slice()` in dashboard id generation
  (`components/ui/Toast.tsx`, `features/workflow/DataUploadSection.tsx`).

## [1.0.2 Beta] — 2026-06-05

### Changed
- **Recipe default-selector policy (outcome-safe by default)**: every recipe step whose column
  argument is omitted now defaults to `all_numeric_predictors()` (excludes the outcome), not
  `all_numeric()`. This prevents the outcome-leak class (scaling/transforming the target corrupts
  out-of-sample evaluation). To include the outcome — e.g. autoregressive lags via `step_lag` — pass
  `all_numeric()` explicitly or name the column. Applies across all value/feature steps and is
  mirrored in the React dashboard (catalog defaults, builder fallbacks, templates).
- **Univariate auto-detection**: when a predictors-style selection resolves to zero columns (a
  univariate series — only the outcome is numeric), steps automatically fall back to `all_numeric()`
  so `step_lag(lags=[1,7])` builds autoregressive features with no special-casing. Multivariate leak
  protection is untouched (fallback only fires when there are no predictors). Helper:
  `resolve_step_columns()` in `py_recipes/selectors.py`.
- **`per_group_prep` defaults to `True`** in the dashboard (nested/global grouped fits) so per-group
  recipe statistics never leak across series.

### Added
- **Causal meta-learners in workflows**: T/S/X/R-Learner now run through `py_workflows` and the React
  dashboard (new `tlearner_reg`/`slearner_reg`/`xlearner_reg`/`rlearner_reg` model specs + `py_causal`
  engines + dashboard model registry).
- **Model cards** (`py_mlflow/model_card.py`): self-contained HTML cards from `ModelStory` + MLflow metadata.
- **Dashboard `POST /api/results/import`** endpoint and **`/api/leaderboard`** with real per-fold CV
  sparklines (honest "pending" when fold data is unavailable).
- **Exact XGBoost TreeExplainer SHAP** path and genuine per-component `explain_hybrid` attribution.
- **Combinatorial E2E test infrastructure**: 80 dashboard configs + a seedable generator
  (`react-dashboard/tests/_e2e_gen.py`) driving the real `WorkflowExecutor` through honest detectors.

### Fixed
- **EnbPI conformal `.pred` outside its own interval** — MAPIE 1.2 `predict()` defaulted `ensemble=False`;
  pinned to `ensemble=True` on the EnbPI path so `lower <= pred <= upper` holds.
- **`~ .` formula bypassed the predictor allowlist** on the non-grouped dashboard fit path (re-admitted
  all columns) — now enforced on the real fit path.
- **`step_vif` included the outcome** in the VIF prune (could drop formula-required predictors) — outcome
  now excluded, mirroring the `step_select_*` convention.
- **Dead cross-validation surfaced**: a CV run where every fold fails now reports `completed_with_errors`
  with an explicit `cv` error instead of a silent `completed` with empty `cv_results`.
- **MLflow registration is content-idempotent**; **`n_jobs=-1` worker cap** added to prevent OOM at large
  group counts.

### Confirmed
- **WC-01/02 config defaults** (`min_group_size=30`, `conformal_method='auto'`, `strict_recipe_steps=True`)
  signed off as the intended product defaults.

## [1.0.2 Beta] — 2026-06-01

### Added
- **What-If group context selector**: group dropdown in WhatIfPanel seeds feature slider ranges/defaults from group-specific training data; syncs bidirectionally with the global dashboard filter store for cross-tab consistency.
- **Security review**: 4-agent parallel audit covering backend routes, deserialization, frontend, and supply chain. Full report at `docs/security/security-review-2026-05-26.md`.
- **py_hardhat/formula_safety.py**: new formula validation module — catches malformed formulas with informative errors before model fitting.
- **py_mcp/_model_constants.py**: centralised model constant definitions extracted from `metadata.py` for reuse across MCP tools.

### Added (docs)
- **REACT_DASHBOARD_GUIDE.md**: new quickstart guide covering Workflow Builder, dashboard tabs, What-If group context selector, global filter system, deployment notes, and security defaults.
- **visualization.rst React Dashboard section**: added React Dashboard section covering startup, tab descriptions, What-If group context selector, cross-tab filter sync, and security notes.
- **docs/api/hardhat.rst Formula Safety section**: documents `formula_safety.validate_formula()` and datetime auto-exclusion behaviour.
- **All quickstart and docs stats updated** to reflect actual test count (395 files, up from 371).
- **quickstart/README.md**: added guide #19 (React Dashboard) and "Interactive dashboard (no-code)" learning path.

### Fixed
- **Backend path-traversal (4 routes)**: `forecast.py`, `backtest.py`, `story.py`, `data.py` — added `validate_safe_id` + `validate_path_within_directory` guards before all `joblib.load` and `pd.read_csv` calls that used user-supplied IDs.
- **API docs exposure**: `/docs`, `/redoc`, `/openapi.json` now suppressed when `DEBUG=False`; root `/` no longer advertises them.
- **Network binding**: `API_HOST` default changed from `0.0.0.0` to `127.0.0.1` — backend no longer LAN-accessible by default.
- **CSP hardening**: added `object-src 'none'`, `base-uri 'self'`, `form-action 'self'` directives to `security_headers.py`.
- **py_mlflow deserialization**: path traversal guard added before `cloudpickle.load` in `flavor.py`; optional `trusted_dir` lock added to `load_blueprint()`.
- **`.gitignore`**: added `.env.*` wildcard and certificate file extensions; frontend `.gitignore` excludes `.vite/` cache.
- **Backend availability check**: `isBackendAvailable()` no longer caches `false` — avoids stale "backend not available" error when Execute is clicked before server finishes starting.
- **Route shadowing**: `GET /api/models/saved` moved before `/{model_type}` to fix FastAPI route priority.

## [1.0.2] — 2026-05-20

### Added

- **7 new model/engine pairs**: `bayesian_ridge` (sklearn), `huber_reg` (sklearn), `quantile_reg` (sklearn), `robust_reg` (statsmodels), `glm` (statsmodels, multi-family), `auto_ces` (statsforecast), `auto_theta` (statsforecast). All registered in MCP metadata with descriptions.
- **py_story new visualization modules**: `coefficient_plots` (forest plots, VIF charts), `residual_plots` (Q-Q, scale-location, diagnostics panel), `variable_deepdive`, `enhanced_dashboard` (executive summary, stakeholder view), `model_comparison` (metrics heatmap, prediction comparison, ranking table), `analysis/diagnostics` (DiagnosticAnalyzer with normality/homoscedasticity/autocorrelation tests).
- **Notebook 43** (`examples/43_new_models_demo.ipynb`): comprehensive demo of all 7 new models including quantile interval construction and model comparison.
- **Docs and quickstart updated**: `COMPLETE_MODEL_REFERENCE.md`, `docs/user_guide/time_series.rst`, `docs/user_guide/quickstart.rst`, `docs/user_guide/storytelling.rst`, `quickstart/MODEL_STORYTELLING_GUIDE.md` all extended with new model and visualization entries.

### Fixed

- **py_hardhat datetime-to-numeric conversion** (`mold.py`, `forge.py`): formulaic does not natively handle datetime columns; added `_convert_datetime_columns()` and `_convert_datetime_for_forge()` so formulas like `"y ~ date"` work in `fit_nested()`. Training and prediction apply the same ordinal-days conversion consistently.
- **py_story/visualizations `__init__.py`**: removed phantom `plot_ale` and `plot_pdp_comparison` imports that caused `ImportError` on any import from `py_story.visualizations`.
- **test_boost_tree.py**: 4 stale assertions updated from `importance` column name → `coefficient` (column was renamed in a prior release).

## [1.0.1] — 2026-05-18

### Added

- **Dashboard M3 — log-scale + facet-by-group toggles for TS plot** (`DataExplorationTab`): two new controls next to the chart-type selector — a Lin Y / Log Y button (switches Plotly `yaxis.type`) and a Facet button (renders each group as its own mini-Plot in a 3-column CSS grid). Prevents a dominant group from compressing all others into a flat line.
- **Dashboard — Hierarchical forecast reconciliation tab** (`ReconcilePanel`): new tab mounted in the dashboard sidebar. Exposes `/api/v1/reconcile/` backend routes for coherence check, single reconciliation (BottomUp/TopDown/MinTrace/OptimalCombination), and method comparison. Displays per-series base vs. reconciled means and adjustment statistics.

### Fixed

- `test_fold_context_integration.py`: three tests called `step.prep(X, y)` with the old two-argument signature; updated to the standard `prep(data_with_outcome, training=True)` convention used by `StepSelectTsStability`, `StepSelectFoldAwareImportance`, and `StepSelectBlockPermutation`.

### Documentation

- `quickstart/COMPLETE_RECIPE_REFERENCE.md`: corrected four stale API entries:
  - `step_vif`: added `method='ts'` (HAC-corrected VIF via Newey-West) with TS rationale
  - `step_select_corr`: added `drop_policy` and `corr_method='spearman_ts'` (first-differenced Spearman)
  - `step_select_ts_stability`: corrected signature — `n_splits` → `cv_folds`, removed non-existent `gap` param, added `outcome`, `initial`, `assess`, `pool_mode`
  - `step_select_fold_aware_importance`: corrected signature — removed `top_n`/`top_p`/`embargo_periods`/`n_estimators`; added `outcome`, `method`, `n_splits`, `n_features_to_select`; corrected default `guard` from `'holdout'` to `'inner_cv'`
- `docs/user_guide/supervised_feature_selection.rst`: updated `step_select_domain_constraints` example to use `step_select_fold_aware_importance(outcome=..., n_features_to_select=...)` (removed stale `top_n` param)

---

## [1.0.1-rc1] — 2026-05-14

### Added

- **`step_select_sage`** — SAGE (Shapley Additive Global importancE) feature selection. Uses `sage.MarginalImputer` + `sage.PermutationEstimator` for model-agnostic feature importance that correctly handles correlated predictors by sampling from marginal (not conditional) distributions. New params: `outcome`, `loss`, `n_background`, `n_permutations`, `top_n`, `threshold`, `embargo_rows`, `feature_groups`, `random_state`. Optional dep: `pip install sage-importance`. Recipe method: `rec.step_select_sage(...)`.
- **`StepSelectPurgedBackgroundSHAP.use_partition_explainer`** — new flag (default `False`) to use `shap.PartitionExplainer` (Owen values) instead of TreeExplainer. Required for non-tree models or when interventional SHAP is needed for tree models that lack direct TreeExplainer support. `feature_perturbation='auto'` is now explicitly forbidden (raises `ValueError`) to prevent silent semantic fallback.
- **`StepSelectBlockPermutation`** — three new capabilities:
  - `fdr_method` / `alpha`: BY-FDR (default `fdr_method='by'`, `alpha=0.10`) applied to block-PIMP permutation p-values; controls false discoveries when evaluating many features.
  - `feature_groups='auto'`: fold-local Spearman rank correlation → agglomerative clustering (average linkage, distance threshold 0.3 = |ρ| ≥ 0.7) auto-detects correlated feature groups. Requires `scipy`.
  - `cv_splitter` / `stability_` / `fold_importances_`: per-fold importance matrix + Nogueira-Brown φ stability index when a CV splitter is provided.
- **`StepSelectLofo.embargo`** — new param (default `0`): drops N rows at each train/test fold boundary via `PurgedWalkForwardCV` to prevent autocorrelation leakage across CV splits.
- **`StepSelectLofo.feature_groups`** — new param (default `None`): evaluate correlated feature clusters jointly under LOFO; group importance split equally among members.
- **`StepPvalue.fdr_method`** — default changed from no correction to `'by'` (Benjamini-Yekutieli). Valid under arbitrary test-statistic dependence; safer than BH for correlated predictors. `fdr_method=None` disables FDR correction. `fdr_method='bh'` now emits `DeprecationWarning`.

### Fixed

- `StepPvalue`: `fdr_method=None` previously raised `ValueError` — the dataclass now accepts `Optional[str]`, and `None` correctly disables FDR correction (returns raw p-values).
- `StepSelectBlockPermutation.prep()`: changed signature from non-standard `prep(X, y)` to recipe-convention `prep(data, training=True)`. The step now extracts `y = data[self.outcome]` internally, making it compatible with `Workflow.fit()` and the standard recipe pipeline.
- Recipe method `step_pvalue()`: removed silent `None → 'by'` normalization — passes `fdr_method` through unchanged so callers get the stated behavior.
- Recipe methods `step_select_lofo()`, `step_select_block_permutation()`: signatures updated to expose all new parameters.

### Tests

- 5 new / updated test files covering the above changes: `test_step_select_block_permutation.py`, `test_lofo_embargo_groups.py`, `test_block_perm_fdr_autoclusters.py`, `test_auto_clustering.py`, `test_feature_selection_workflow_integration.py`.
- All 88 targeted tests pass (0 failures).

---

## [1.0.0] - 2026-05-11

### Added

- **Phase 1–3 Feature Selection Steps (11 new Recipe methods):**
  - `step_select_autocorr_filter` — autocorrelation-based feature filtering for time series
  - `step_select_block_permutation` — block-permutation importance for time-correlated data
  - `step_select_corr_cluster` — correlation-cluster deduplication (keeps one representative per cluster)
  - `step_select_domain_constraints` — hard constraint enforcement (must-keep / forbidden / monotone)
  - `step_select_fold_aware_importance` — leak-free importance estimated per fold
  - `step_select_for_model` — couples feature selection to the downstream model's native importance signal
  - `step_select_grouped` — grouped selection that respects feature-group boundaries
  - `step_select_hsic_lasso` — kernel-based nonlinear HSIC LASSO selection
  - `step_select_knockoff` — model-X knockoff filter (FDR-controlled)
  - `step_select_ts_cv` — walk-forward CV importance for time series
  - `step_select_ts_stability` — stability-based selection across rolling windows
- **RL-guided GA feature selection (`StepSelectGeneticRL`)** — wraps `StepSelectGeneticAlgorithm` with a learned PyTorch MLP mutation policy. Supports CQL, IQL, and BC offline trainers; action masking for hard constraints; pickle-safe end-to-end. See `docs/user_guide/rl_feature_selection.md` and `examples/09_genetic_rl_feature_selection.ipynb`.
  - Full RL infrastructure in `py_recipes/rl/`: `ReplayBuffer`, `ActionMask`, `ImportanceCache`, `MLPPolicy`, trainers (`CQLTrainer`, `IQLTrainer`, `BCTrainer`), and `GeneticRLTrainer` factory.
- **`FoldContext` / `VintageContext`** (`py_recipes/fold_context.py`) — infrastructure for fold-aware preprocessing steps that need to know the current CV split index or as-of date.
- New docs: `docs/user_guide/rl_feature_selection.md`, `docs/user_guide/sensitivity.rst`, `docs/api/sensitivity.rst`
- New textbook chapter: `textbook/textbook/chapters/34-sensitivity-analysis.md`

### Changed

- Recipe step methods: **138** (was 127 on the v0.9.9 baseline; +11 new feature-selection methods)
- Step files: **70** across `py_recipes/steps/` (was 58; +12 new step files)
- Test files: **371** `test_*.py` files (was 346; +25 new test files covering all new steps and RL components)

### Counts

- Packages: 19 (unchanged)
- Models / engines / recipe steps: 44 / 51 / **138** (+11 feature-selection methods)
- Step files: **70** (was 58)
- Test files: **371** (was 346)

## [0.9.9] - 2026-04-20

### Added

- **py_sensitivity package** — new first-class subsystem for model sensitivity analysis. Engines: Permutation Feature Importance (PFI), Partial Dependence (PDP), Individual Conditional Expectation (ICE), Accumulated Local Effects (ALE, with vendored and PyALE implementations), One-At-a-Time (OAT), tornado diagrams, elasticity, scenario shocks, Morris elementary effects. Entry points: `WorkflowFit.sensitivity()`, `WorkflowSet.sensitivity()`, `compare_sensitivity()`, plus MCP tool registration. New optional extra `[sensitivity]` (SALib + PyALE) or use `[all]`. See `examples/28_sensitivity_demo.ipynb` and `tests/test_sensitivity/` (17 test files).
- `py_story.analysis` migrated to `py_sensitivity` shims for backward compatibility.
- **`Recipe.step_vip(..., top_n=N)`** — rank-based VIP selection as an alternative to threshold.
- **`Recipe.step_boruta(..., n_estimators=N|"auto")`** — expose the internal RandomForest size (was hardcoded).
- **`tune_random(..., n=N)` back-compat alias** — old `n` kwarg now accepted (emits `DeprecationWarning`, routes to `size`). Also: `param_info=None` now auto-discovers tunables from the workflow's `model_spec.args` via a new `_discover_tunables_from_workflow()` helper + `_DEFAULT_PARAM_RANGES` table covering regularisation / tree / kNN / SVM / MLP / ARIMA parameters.
- **`create_vintage_data` / `validate_vintage_data` / `VintageCV.__init__` / `select_vintage` / `get_latest_vintage_data` / `plot_decomposition`** — all now accept `date_column=` as the library-canonical name. Legacy `date_col=` still works with `DeprecationWarning` via the shared `_resolve_date_column()` helper in `py_backtest/vintage_utils.py`.

### Changed

- **`decision_tree` default mode flipped** `"unknown"` → `"regression"` — matches `linear_reg`, `boost_tree`, `svm_rbf`. Classification users still call `.set_mode("classification")` explicitly. Audit confirmed dual-mode models `rand_forest` / `bag_tree` / `rule_fit` deliberately keep `"unknown"` and are out of scope. Resolves the v0.9.8-era breakage introduced by commit `ca33bb4b`'s strict mode check.
- **Dashboard:** removed the "Regime-shift warning: N of M groups have negative test R²" banner from Model Details. Fired too often on legitimately-challenging test windows (e.g. 2020 COVID shock) and added noise rather than signal. The `evaluateGroupR2Regime` helper remains in `utils/metricThresholds.ts` for future reuse.
- **Dashboard security middleware** — `X-Frame-Options: DENY` + CSP `frame-ancestors 'none'` are now opt-out via `ALLOW_FRAME_EMBED=1` (relaxes to `'self' https://huggingface.co`) or `ALLOW_FRAME_ANCESTORS=<sources>` (explicit list). HuggingFace Spaces Dockerfile sets `ALLOW_FRAME_EMBED=1` so the Space renders inside the HF iframe UI instead of showing a broken-page icon.

### Fixed

- `03-forecasting-workflows-tune.ipynb` — `tune_random(..., n=...)` was broken after the rename; now works via back-compat alias (NB-F3).
- `34-recipe-steps-advanced.ipynb` — `decision_tree(tree_depth=5)` without `.set_mode()` was broken after commit `ca33bb4b`; now works via default-mode flip (NB-F2).
- `29-backtest-vintage-cv.ipynb`, `06-vintage-backtest-goe-example.ipynb`, `07-complete_visualization_gallery.ipynb`, `30-visualize-gallery.ipynb` — `date_col=` / `date_column=` kwarg drift closed by the shared resolver (NB-F1).
- **Cross-session notebook validation** — 36 `_md/*.ipynb` notebooks executed across 4 parallel agent partitions. Baseline before fixes: 28 pass, 6 fail, 1 timeout, 1 skip. Baseline after fixes: **34 pass**, 0 fail, 1 timeout (pre-existing `05-forecasting-all`), 1 skip (`07-trelliscope` — Dash `app.run` blocks nbconvert).

### Counts

- Packages: 18 → **19** (added `py_sensitivity` from v0.9.8 cycle)
- Tests: 342 → **346 files** (+4 from NB-F1/F2/F3 regression suites; 34 new test cases)
- Models / engines / recipe steps: 44 / 51 / 139 (unchanged)

### Notebook validation snapshot

Post-v0.9.9 `_md/` pass rate:

| Status | Count |
|---|---|
| PASS | 34 |
| FAIL | 0 |
| TIMEOUT (pre-existing) | 1 (`05-forecasting-all`) |
| SKIP (known) | 1 (`07-trelliscope`) |

Partition reports in `.claude_plans/notebook_validation_2026-04-20_partition_{A,B,C,D}.md`; fixes report in `.claude_plans/notebook_fixes_2026-04-20_report.md`.

## [0.9.8] - 2026-04-20

### Added

**Library — non-breaking kwargs for feature-selection steps (M-P4-6):**
- `Recipe.step_vip(..., top_n=N)` — keep the top-N highest-scoring variables by VIP (overrides `threshold`). Complements existing threshold-based selection.
- `Recipe.step_boruta(..., n_estimators=N|"auto")` — control the internal RandomForest size. `"auto"` (default) defers to BorutaPy's adaptive count; passing an int fixes it. The sklearn-fallback path coerces `"auto"` → 100.

**Dashboard — Phase 3 + Phase 4 walkthroughs (two post-v0.9.7 review passes covering feature engineering + feature selection flows).**

### Fixed

**Phase 3 — feature engineering (codegen + schema correctness):**
- **C-P3-1** — `pySelector` handles object-form column selectors (`{type: "all_outcomes"}`, `{type: "specific", columns: [...]}`). Previously stringified to `"[object Object]"` in Python, breaking every template-loaded recipe.
- **C-P3-2** — backend `step_detect_regime` schema realigned to `py_recipes.StepDetectRegime` (`model/n_bkps/penalty/min_size`), not ruptures-native aliases.
- **C-P3-3** — `step_lag` / `step_lead` coerce CSV-string lag values (`"1,3,12"`) to `[1, 3, 12]` int list.
- **C-P3-4** — backend `step_lag` schema renamed `lag` → `lags` to match library. Executor keeps `lag` fallback for legacy payloads.
- **H-P3-1** — `should_run_cv_metrics()` gates the CV-resample step (opt-in via explicit `cv.enabled`, `include_cv_metrics`, tunables, or `tuning_method=fit_resamples`). Previously ran unconditionally, causing 3-minute nested-fit times for trivial linear_reg.
- **H-P3-2** — verified `/api/data/quality` per-group outliers work; Phase 3 agent tested a stale dev server. Fixture-based regression test added.
- **H-P3-3** — `/summary` now emits both `{split}_{metric}` (final-fit) and `cv_{split}_{metric}` (CV-reassembly) to disambiguate the two metric sources.
- **H-P3-4** — `decideTemplateLoad` pure helper ensures Replace-Steps dialog precedes all mutation; Cancel is a no-op.
- **M-P3-1** — `fourierPeriodForFrequency` map auto-suggests period by detected frequency (monthly→12, weekly→52, quarterly→4, daily→365, yearly→1). Previously hardcoded 365.
- **M-P3-2** — `validateFormula` drops date + id/group/exclude roles from `.` expansion. "Valid formula - N predictors" now matches the picker's "N/N selected" count.
- **M-P3-3** — validator escalates unknown-param-with-non-trivial-value to error (instead of silent warning). Trivial/None values still warn.
- **M-P3-4** — validator accepts library-canonical selector names (`all_numeric_predictors` etc.) in addition to shorthand (`all_numeric`). Shorthand logs a DeprecationWarning.
- **M-P3-5** — workflow-status polling now ramps linearly from 1s → 5s over 10 polls (was hammering ~1s forever).
- **L-P3-1** — `/api/data/upload` shares the outcome-detection heuristic used by the Build page (detects common forecasting target tokens: `sales`, `demand`, `throughput`, `kbd`, `gwh`, etc.).
- **L-P3-2** — step-card drag handle taken out of the a11y tree (`aria-hidden="true"`); remove button has explicit `aria-label`.
- **L-P3-3** — comma-separated int-list inputs (lag/lead values) now inline-validate with amber error on bad input.
- **L-P3-4** — template-replace dialog Cancel contract pinned by Vitest regression tests.
- **L-P3-5** — "Estimated time: ~Ns" hides during execution; pill re-labelled "Initial estimate" to prevent false expectations.

**Phase 4 — feature selection (codegen + schemas + executor correctness):**
- **C-P4-1** — codegen now emits column selectors as kwargs (`columns=`, `column=`, `date_column=`) or drops them for FS steps whose library signatures have no selector (`step_boruta`, `step_rfe`, `step_vip`, `step_select_permutation`, `step_select_shap`, filter-family, select_{corr,pcmci,varlingam}). Every FS snippet now round-trips cleanly.
- **C-P4-2** — `/api/results/{job_id}/summary` uses `.get("group")` / `.get("metric")` / `.get("split")` instead of bare dict access. No more 500s on CV/global stat rows that omit the group key.
- **H-P4-1** — backend schemas for `step_boruta`, `step_rfe`, `step_pvalue`, `step_vip`, `step_select_shap`, `step_select_permutation` now declare `outcome` as a required parameter (was missing, silently ignored).
- **H-P4-2** — validator returns `valid:false` with explicit error when `outcome` is missing on a supervised FS step (was `valid:true` + warning).
- **H-P4-3** — `summary.formula` rebuilds from coefficients `variable` terms (post-bake predictor set) instead of the pre-bake recipe formula string.
- **H-P4-4** — `hasSupervisedSelectionStep` detector (frontend `AdvancedConfigSection`) now includes canonical library names (`step_boruta`, `step_rfe`, `step_pvalue`, `step_vip`, `step_vif`) alongside legacy aliases. Leakage-warning banner fires correctly.
- **H-P4-5** — `classify_workflow_status()` flags thread-pool exhaustion / BrokenExecutor / BrokenPipe as job-level `failed` instead of silently `completed`.
- **M-P4-1** — step-ordering hint banner when `step_normalize` and an FS step coexist ("Order affects selection").
- **M-P4-3** — `step_vip.num_comp` now a first-class UI parameter (was hardcoded).
- **M-P4-5** — backend `per_group_prep` default flipped `True` → `False` to match the frontend store; API-only callers now get the same behaviour as UI users.
- **L-P4-1** — `workflow_executor` `step_vip` branch threads `num_comp` from step params.
- **L-P4-2** — `RecipeConfig.name` optional with `"unnamed"` default; expanded docstring for OpenAPI.
- **L-P4-3** — `/api/recipes/validate` enforces `cv_type` enum (`"timeseries" | "blocked" | "kfold"`). Invalid strings now produce errors.
- **L-P4-4** — `workflow_executor` `step_vip` branch honours per-step `outcome` override (was using scoped `outcome_col`).

**Additional fixes (pre-Phase-3 follow-ups, same release cycle):**
- **L1** (original review) — tile-header contrast polish on Data Exploration (`text-muted` slate-500 → `text-secondary` slate-300/600 + `font-semibold`).
- **M2** (original review) — per-group correlation heatmap with "Mean across \<group_col\>" aggregation. Recovers within-group signal that pooling washes out.

### Counts

- Version: v0.9.8 across 18 py-tidymodels packages + pyproject.toml
- Tests: **327 test files** (+3 from 0.9.7)
- Dashboard regression suite: **84 passed** (up from 62 post-Phase-3-criticals)
- Frontend Vitest: **852 passed** across 36 test files (up from 777)
- Models / engines / recipe steps: 44 / 51 / 139 (unchanged)

### Deferred

- **M3** — TS y-axis log-scale / facet toggle (minor UX, design call outstanding)
- **L3** — Playwright tuning sub-tab click flake (couldn't reproduce; suspected automation-only)
- **Enh 9** — Coverage-matrix admin UI (stretch; recommended as standalone PR with dedicated scope)
- **M-P3-6** — Saved-datasets auto-expire (bulk delete shipped, age-based purge deferred)

See `.claude_plans/dashboard_phase_3_findings_2026-04-19.md` and `.claude_plans/dashboard_phase_4_findings_2026-04-19.md` for the full findings tables and commit SHAs.

## [0.9.7] - 2026-04-19

### Added

**Dashboard review 2026-04-19 — three-cluster implementation (D1 Correctness, D2 Security, D3 Enhancements).** No library API changes.

- **Correctness (D1):**
  - Actionable `forecast(horizon=N)` diagnostic when a model has exogenous predictors but no `new_data` (422 with remediation pointing to `recursive_reg`, `arima_reg`, `prophet_reg`).
  - Negative-test-R² banner on Model Details when > 50% of groups have negative test R².
  - VIF warning in coefficient table (amber > 10, red > 30) with `step_vif`/`step_corr` tooltip.
  - `sarimax_reg` now marked deprecated in `MODEL_DEFINITIONS` (frontend + backend), with a one-click "Switch to `arima_reg`" affordance.
  - Saved Datasets sidebar: search input + bulk-delete endpoint (`DELETE /api/data/uploads?prefix=test_data_`) + `file_id` tooltip on hover.
  - Per-group outlier detection when a `group` role is declared (was pooled across groups).
- **Security & production readiness (D2):**
  - `SecurityHeadersMiddleware`: `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, `X-Frame-Options: DENY`, baseline Plotly-compatible CSP.
  - CORS methods/headers now explicit + env-configurable (`CORS_METHODS`, `CORS_HEADERS`); no more `allow_methods=["*"]` with `allow_credentials=True`.
  - 100 MB upload cap enforced pre-read with 413 + remediation hint; UI caption beneath drop zone.
  - Production deployment guide (`react-dashboard/DEPLOYMENT.md`), multi-stage `Dockerfile` (node → python → nginx on `:8080` as non-root), `.env.production.example`.
- **Enhancements (D3):**
  - Tuner guardrails: warning banner when `pop_size * n_generations > 500`; `useRawEvaluator` toggle that emits `use_raw_evaluator=True` on `tune_genetic(...)` (~5.5× speedup on sklearn workflows).
  - Conformal calibration slice picker: `calibration_slice=last_20|first_20|custom`, plus `warnings: List[str]` on `ComparisonResult` so the C10 `UserWarning` reaches the UI (aria-live banner).
  - Classification-first UX: `inferTaskType(columnInfo)` auto-switches default metric set to `{accuracy, precision, recall, f1}` when target is object/categorical/boolean or low-cardinality integer.
  - Accessibility sweep (axe-core scoped rules): all 4 key pages pass. Report: `react-dashboard/docs/accessibility_2026-04-19.md`.
  - MLflow save/load round-trip integration test (`react-dashboard/tests/test_mlflow_round_trip.py`).
  - Frontend folder convention: `features/<name>/components/<X>.tsx` canonical; `components/` reserved for shared primitives. Docs: `react-dashboard/docs/frontend_folder_convention.md`. Migrated `components/tuning/` → `features/tuning/components/` as PoC.
  - Codegen round-trip CI workflow (`.github/workflows/dashboard-codegen.yml`) — caught 3 latent codegen bugs during implementation.
  - +27 snapshot tests for `components/charts/*` and `components/visualizations/*`.

### Fixed

- **C1** — Generated "Show Code" snippet now emits `time_series_cv(..., slice_limit=N)` (was `slices=N`, which raised `TypeError` on paste).
- **C2** — Generated snippet reports executor-parity train+test split metrics (was train-only). **Subsumes H3.**
- **H6** — `validate_safe_id` now applied to all 9 `{file_id}` handlers in `react-dashboard/backend/api/routes/data.py` (was relying on accidental 404 from missing-file lookups).
- **H-S1** — Removed dead `tune_landscape` / `tune_samples` references from frontend; neither exists in `py_tune/`.
- **M1** — Drill-Down bar x-axis labels rotate -45° when groups > 6 (was horizontal + overlapping).
- **M4** — Impute-median recommendation only fires when `missing_percentage > 0` (was firing at 0).
- **M8** — `ModelDetailsTab.tsx` was calling `fetchApi('/api/v1/results/...')` which double-prefixed through the base URL; dropped the leading `/api/v1` so the path resolves correctly.
- **Codegen latent bugs** (found by Enh 1 round-trip test): `metric_set([...])` list wrapping, `compute()` truth-kwarg collision with `yardstick` signature, `stats` / `train_stats` naming consistency.
- **Per-group-prep** helper text on the `AdvancedConfigSection` panel: "Prep runs once by default for speed; turn on only if your recipe has supervised selection steps."

### Counts

- Version: v0.9.7 across 18 py-tidymodels packages + pyproject.toml
- Tests: **324 test files** (+6 from 0.9.6), including new regression files:
  - `tests/dashboard_review_regression/test_review_2026_04_19.py`
  - `tests/dashboard_review_regression/test_codegen_round_trip.py`
  - `react-dashboard/tests/test_conformal_calibration.py`
  - `react-dashboard/tests/test_mlflow_round_trip.py`
- Backend dashboard tests: 176 passed, 11 failed, 13 errors (unchanged baseline + 9 new passing)
- Frontend tests: **777 passing** (+77 from 0.9.6 baseline of 700)
- Models / engines / steps: 44 / 51 / 139 (unchanged)

### Deferred

Shipped with plan-level documentation (`.claude_plans/dashboard_review_2026-04-19_deferred.md`):
- M2 — per-group correlation heatmap (design decision outstanding)
- M3 — time-series y-axis log-scale/facet toggle
- L1 — column-header contrast polish
- L3 — Playwright tuning sub-tab click intermittency (manual browsing works)
- Enh 9 — coverage-matrix admin UI (stretch; recommended as standalone PR)

See `.claude_plans/dashboard_review_2026-04-19_implementation.md` for the full per-finding commit table.

## [0.9.6] - 2026-03-26

### Added
- INT_PARAMS expansion: centralized integer parameter registry with auto-detect for `tune_sim_anneal` and `tune_bayes`
- `integer` type in ModelParam for proper int/float distinction in code generator and workflow inputs
- MCP tool enhancements: model-level filtering, combined filter, selection report, formula sampling, diagnostics 4-panel plot, `include_diagnostics` flag on `extract_outputs`, enhanced `explore_dataset` with skew/kurtosis/correlation pairs and target profiling
- MCP tools EDA + feature selection notebook (42)
- EDA Trelliscope Explorer notebook (41) with 37 displays
- Refinery margins EDA, feature selection & model evaluation notebook
- 30 new MCP tool tests

### Fixed
- Per-workflow `tune_grid` now shows full search landscape instead of single configuration
- `int()` casts added to 12 engines for integer-only parameters (tree_depth, min_n, etc.)
- Integer types recovered correctly through pandas merge + JSON serialization
- Trelliscope notebook updated to py-trelliscope2 Display API and runs end-to-end
- Dashboard UX: metrics-by-aggregation column sorting, coefficients/hyperparameters table layout, ETA countdown accuracy, progress bar stalls

### Changed
- Real backtest execution implemented — replaced stubs with `py_backtest` integration
- Consolidation audit: synced versions, models, and metadata across packages
- 17 quickstart guides updated to v0.9.5 content
- Dashboard: Quick Docs popup for models and recipe steps in workflow builder
- Dashboard: removed 1-hour client-side workflow timeout

## [0.9.5] - 2026-03-13

### Added
- `lm_gam` model: two-stage hybrid combining a Linear Model (OLS/Ridge/Lasso/ElasticNet) with LinearGAM on residuals for interpretable linear structure with smooth non-linear correction
- `hybrid_lm_gam` engine: pygam-backed implementation with linear stage coefficients, GAM diagnostics (AIC, GCV, pseudo R²), and prediction intervals via GAM
- `rule_fit` engine: fixed `tree_generator` parameter — now accepts string values ("gradient_boosting", "random_forest") in addition to estimator objects

### Changed
- Model count: 43 → 44 production models
- Engine count: 50 → 51 engine implementations

## [0.9.4] - 2026-03-10 — Housekeeping & Dependency Consolidation

### Housekeeping
- Version bumped to 0.9.4 across pyproject.toml and all 18 py_*/__init__.py files
- Added missing optional dependencies to pyproject.toml: dash, dash-bootstrap-components, fastmcp, ruptures, econml
- New optional dependency groups: `dashboard`, `mcp`, `regime`
- Updated `[all]` extras to include econml, dash, fastmcp, ruptures
- Updated requirements-optional.txt with dash, fastmcp entries
- Renamed "Model Health Dashboard" to "Tidymodels Studio" across README, tests, dashboard test files
- Consolidated .claude_plans/ — cleaned stale README index referencing removed archive
- Root directory verified clean — no orphan files, cleared bytecode cache

### Deprecated Feature Cleanup
- Removed deprecated MCP tool aliases: `predict`, `evaluate` (modeling.py), `conformal_intervals` (evaluation.py)
- Updated MCP test files to use canonical names: `predict_new_data`, `evaluate_model`, `compute_conformal_intervals`
- Documented remaining deprecated items for future removal: sarimax_reg, step_safe, preproc param, rank_metric param

### Cross-Compatibility Fix
- Added 8 missing metrics to dashboard metric_registry.py: specificity, bal_accuracy, mcc, log_loss, brier_score, ljung_box, shapiro_wilk, adf_test
- Dashboard now has full parity with all 29 py_yardstick metrics

### Audit Results (no issues found)
- Mock data/workaround audit: zero TODOs, FIXMEs, or mocks in source code
- All 57 NotImplementedError instances are intentional (TS engine dual-path stubs + documented guards)

### Documentation
- README version badge updated to 0.9.4
- Sphinx docs version updated from 0.9.1 to 0.9.4 (conf.py, index.rst, changelog.rst)
- CHANGELOG updated with v0.9.2-0.9.4 entries in docs/development/changelog.rst

## [0.9.3] - 2026-03-09 — Consolidation & New Recipe Steps

### New Recipe Steps (16 new step files, 58 total)
- `step_sir`: Sliced Inverse Regression — supervised dimension reduction
- `step_scaled_pca`: PCA with predictors pre-scaled by regression slope
- `step_fpca`: Functional PCA for windowed/panel data
- `step_quantile_encode`: Target quantile encoding with Bayesian smoothing
- `step_optimal_bin`: Supervised optimal binning with monotonicity constraints
- `step_mrmr`: Min-redundancy max-relevance feature selection
- `step_vmd`: Variational Mode Decomposition (native ADMM implementation)
- `step_best_normalize`: Cross-validated best normalizing transformation
- `step_breakpoint_dummies`: Structural breakpoint detection features
- `step_math_features`: Row-wise mathematical aggregation
- `step_relative_features`: Ratio/difference relative to reference column
- `step_dt_pred_features`: Decision tree prediction features
- `step_select_powershap`: PowerSHAP feature selection
- `step_select_shap_rfecv`: SHAP RFE with cross-validation
- `step_select_sgl`: Sparse Group LASSO selection
- `step_select_lasso`: LASSO-based feature selection

### New Models & Engines
- `lm_boost()` hybrid model with 3 engines: XGBoost, LightGBM, CatBoost
- `ets_boost()` hybrid model (ETS + XGBoost)
- `gam_boost()` hybrid model (GAM + XGBoost)
- `stl_boost()` hybrid model (STL + XGBoost)

### Consolidation & Housekeeping
- Version bumped to 0.9.3 across all 18 packages
- 3 new hybrid engines registered (stl_boost, ets_boost, gam_boost)
- 4 new hybrid models added to models/__init__.py
- py_mcp added to pyproject.toml packages and coverage
- MCP tools updated with 18 new recipe step entries
- tune_random support added to React dashboard frontend
- README and CLAUDE.md updated with accurate counts (43 models, 50 engines, 139 steps, 318 tests)
- Completed plans archived

## [0.9.2] - 2026-03-07

### Bug Fixes
- 12 E2E recipe bugs fixed (step_dummy spaces, step_discretize OOB, step_vip datetime, step_select_shap/permutation categoricals, 7 backend param mismatches)
- step_permutation_entropy: fixed invalid delay parameter to window
- 14 workflow step handler fixes in backend executor: step_boxcox, step_yeojohnson, step_bin, step_ns, step_indicate_na, step_other, step_nzv, step_rm, step_naomit, step_integer, step_unknown, step_novel, step_rename, step_rename_at
- Code generator: metric name mapping (rsq to r_squared), .set_mode("regression") on all models, export results section
- Frontend: MetricHeatmap tooltip fix, VariableFilterPanel null safety, DataExplorationTab chart rendering
- Frontend: ModelComparisonTabNew and ModelDetailsTab display fixes
- Frontend: MetricsByAggregationSection layout improvements
- Formula validation improvements in frontend

### Improvements
- 75 MCP tools (Phase 10 complete, +12 tools from Phase 9's 63)
- 96 engine fixes from comprehensive engine review (0 regressions)
- React dashboard: smart presets, NaN handling UI, workflow error surfacing
- E2E testing infrastructure: 8-agent sweep covering 55 recipe steps, 43 tests
- step_select_shap/permutation: auto-encode categoricals before internal model fit
- Workflow executor step handler coverage expanded (all recipe steps now have backend handlers)
- statsforecast added to pyproject.toml core dependencies (was only in requirements.txt)

### New Features
- 3 new backend recipe handlers: step_target_encode, step_impute_mice, step_woe
- step_cut auto-routes integer breaks to step_discretize

### Changed
- Version bumped 0.9.1 to 0.9.2 across pyproject.toml and all 18 py_*/__init__.py files
- Package count: 17 to 18 (py_mcp now counted in official package list)
- Notebook count: 90 to 94 (70 examples/ + 24 _md/)

### Documentation
- CLAUDE.md: updated counts (40 models, 43 engines, 120 steps, 39 step files, 18 packages)
- Quickstart guides audited for API accuracy
- _md/ notebooks re-tested and updated
- examples/ notebooks reviewed and verified

### Housekeeping
- Root directory cleanup: removed orphan screenshots and stale files
- .claude_plans/ consolidated into archive subdirectory
- Requirements files cross-referenced with pyproject.toml

---

## [0.9.1] - 2026-03-01

### Added

**React Dashboard v2 (Phase 1 + Phase 2 items)**

UX Quick Wins:
- Post-execution navigation CTA: toast with "View Results" button auto-navigates to Dashboard
- Collapsible sections in UnifiedWorkflowBuilder: Recipe and Model panels start collapsed with summary badges
- "Next Step" guidance banners after data upload and model configuration
- Confirmation dialog for Clear All Runs (prevents accidental data loss)
- Keyboard shortcuts: `Alt+3` for Data Exploration, `Ctrl+Enter` for Run Workflow
- Updated onboarding wizard counts (38 models, 119 steps) and landing action
- Fixed developer-facing import error message with user-friendly text

Accessibility:
- Fixed `ContextualTooltip` `aria-describedby` for screen reader tooltip announcement
- Fixed wizard step dot buttons to include step title and completion status
- Fixed muted text contrast: dark mode `#94a3b8` (7:1+), light mode `#475569`

New Features:
- **Live Code Preview**: toggle panel in Build tab showing generated Python code, updates reactively on store changes; extracted `src/utils/codeGenerator.ts` with 13 section generators
- **AutoML Tab**: frontend UI for backend AutoML presets (quick scan, thorough search, TS specialist); `src/features/dashboard/AutoMLTab.tsx` + `src/api/automl.ts`
- **Reports Tab**: re-enabled with template gallery (Executive Summary, Technical Deep-Dive, Model Comparison, TS Diagnostics); connected to PDF/PPTX/HTML export endpoints
- **Model Save/Load**: `SavedModelsPanel` component + backend `/models/save`, `/models/load`, `/models/list-saved` endpoints
- **What-If Analysis Polish**: fixed slider track visibility (gradient fill), retry buttons on errors, debounced waterfall computation, responsive chart height, theme-aware transparent backgrounds, Plotly transition animations
- **SHAP Interaction Plot**: verified integration in ModelDetailsTab
- **Context-aware metric colors**: `src/utils/metricThresholds.ts` replaces hardcoded thresholds; R-squared/MDA green/yellow/red, MAPE/SMAPE percentage thresholds, RMSE/MAE/AIC neutral gray
- **Data-aware smart presets**: `src/utils/dataPresetDetector.ts` with 19 preset rules; auto-detects time series frequency, financial indicators, weather data, panel structure; category filtering in Data Summary card
- **NaN handling UI**: 4 strategies (none, drop_na, truncate, truncate+drop) in DataUploadSection; per-group NaN stats, trailing vs scattered breakdown; config stored in `workflowStore.dataConfig.nanHandling`
- **Workflow error surfacing**: WorkflowHistoryPanel shows per-workflow error details; error messages visible in history entries

Chart & Theme Fixes:
- All Plotly chart backgrounds driven by CSS variables (paper_bgcolor/plot_bgcolor)
- Loading states with section-specific context messages ("Loading Model Details...")
- LoadingSkeleton wrapped with `role="status" aria-busy="true"`

**Core Library**

NaN Target Handling (py-rsample, py-hardhat, py-parsnip):
- `initial_time_split()`, `time_series_cv()`, `vfold_cv()`: new `target` and `drop_na_target` parameters for NaN-aware splitting
- `time_series_nested_cv()`, `time_series_global_cv()`: same NaN-aware parameters; shared `_filter_nan_target()` helper
- `mold()`: warns when NaN outcome rows are dropped; populates `extras['dropped_nan_indices']`
- `forge()`: warns when NaN predictor rows are dropped
- `evaluate()`: aligns test_data/predictions by valid predictor mask before residual computation
- `predict()`: warns when returning fewer rows than input

Recipe Steps:
- `step_impute_roll` and `step_impute_bag` wired into backend Recipe API and workflow executor

**New Model: causal_forest**
- `causal_forest()` model for heterogeneous treatment effect estimation via econml CausalForestDML
- `econml_causal_forest` engine (econml is an optional dependency)

### Changed
- Backend route count: 14 → 16 (added `whatif`, `automl`)
- Dashboard tabs: 3 → 4 (added `whatif` tab alongside details, comparison, tuning)
- Frontend test count: 482 → 566 tests across 26 test files
- Model count: 38 → 40 production models (added causal_forest, counting sarimax_reg deprecated)
- Engine count: 41 → 43 engine implementations (added econml_causal_forest, statsforecast_auto_arima)
- Step class count: 119 → 120; step file count: 38 → 39
- Recipe method count: 109 (step methods on Recipe class)
- Package count: 16 → 17 (added py_causal)

### Fixed
- 6 dashboard bugs found during gas demand panel data testing (commit 06e7a48e)
- 10 dashboard bugs found during gas demand CSV testing (commit c2dace9b)
- 35 recipe steps added to frontend recipe step catalog
- Data Exploration tab: fixed column rendering and chart display issues
- WorkflowHistoryPanel: improved error display with per-workflow error details
- NaN target safety net in supervised recipe steps (hardened against missing values)

### Tests
- 84 new frontend tests: `codeGenerator.test.ts` (54 tests), `metricThresholds.test.ts` (30 tests)
- Code generator tests cover all 13 section generators, CLAUDE.md API conventions, all 5 tuning methods
- Metric threshold tests cover higher-is-better, lower-is-better, neutral metrics, boundary values, aliases
- 55 new core library tests: rsample NaN handling (17), hardhat NaN warnings (11), parsnip NaN shape (8), integration NaN (19)

---

## [0.9.0] - 2026-02-25

### Added

**3 New Models**
- `extra_trees()` - Extremely Randomized Trees for regression and classification (sklearn); `trees`, `min_n`, `mtry` parameters; feature importances in coefficients DataFrame
- `naive_bayes()` - Naive Bayes classifier (sklearn); `var_smoothing` parameter; predict types: `"class"`, `"prob"`
- `stl_reg()` - STL decomposition forecasting via STLForecast + ARIMA(1,1,0) (statsmodels); `seasonal_period`, `trend_deg`, `seasonal_deg`, `low_pass_deg`, `robust` parameters

**New Tuning Method**
- `tune_random(workflow, resamples, param_info, size=20, metrics=None, n_jobs=1, seed=None)` — single-call random hyperparameter search; wraps `grid_random()` + `tune_grid()` for convenience

**Information Criteria Metrics (py-yardstick)**
- `aic()` - Akaike Information Criterion; compatible with `metric_set()`
- `bic()` - Bayesian Information Criterion; compatible with `metric_set()`
- `hqic()` - Hannan-Quinn Information Criterion; compatible with `metric_set()`

**ACF/PACF Diagnostic Plots (py-visualize)**
- `plot_acf()` - Plotly bar chart of autocorrelation function with 95% CI significance bands
- `plot_pacf()` - Plotly bar chart of partial autocorrelation function with 95% CI significance bands
- Both exported from `py_visualize/__init__.py`

**Convenience Enhancements**
- `naive_reg(seasonal_period=N)` shorthand — setting `seasonal_period` auto-activates `strategy="seasonal_naive"`
- `linear_reg(penalty, mixture)` Ridge/Lasso/ElasticNet: `penalty=None` → OLS, `mixture=0.0` → Ridge, `mixture=1.0` → Lasso, `0<mixture<1` → ElasticNet

### Changed
- Model count: 36 → 38 production models
- Engine count: 39 → 41 engine implementations
- Metric count: 22 → 25 predictive metrics
- Tuning methods: 6 → 7
- Version: 0.7.0 → 0.9.0 across all 17 packages and pyproject.toml

### Windows Compatibility (15 fixes)
- Added `encoding='utf-8'` to all file I/O in py_mlflow/ (flavor.py, deployment.py, blueprint_utils.py)
- `Path()` idiom replacing f-string paths in py_mlflow/monitoring.py and py_tune/tune.py
- Dash reloader disabled on Windows (`use_reloader=False` when `sys.platform == 'win32'`)
- pyearth ImportError now includes Windows-specific conda install guidance
- `Path.is_relative_to()` for cross-platform path validation in backend API
- `prophet` and `neuralprophet` moved from core to optional `[timeseries]` extra
- GitHub Actions CI matrix extended with windows-latest (Python 3.10, 3.12)
- E2E test files: all `/tmp/` hardcoded paths replaced with `tempfile.gettempdir()`
- Unused `ThreadPoolExecutor` import removed from workflow_executor.py

### Documentation
- quickstart/ guides audited and updated for all API changes
- quickstart/README.md index added
- CLAUDE.md: backtest visualization count corrected, Windows prerequisites added

### Tests
- 259 new tests added, 0 regressions

---

## [0.7.0] - 2026-01-10

### Breaking Changes

**Formula Backend Migration: patsy → formulaic**
- Replaced patsy formula parsing with formulaic throughout the codebase
- Blueprint class now uses `model_spec` (formulaic.ModelSpec) instead of `design_info` (patsy.DesignInfo)
- formulaic's ModelSpec is fully picklable, enabling true multiprocessing
- Existing MLflow-saved blueprints will need to be re-created

### Added - Phase 8: Performance & Parallel Processing

**True Multiprocessing with loky** (3-6x speedup vs threading)
- Restored joblib/loky backend for parallel processing
- `n_jobs` parameter on all parallel operations:
  - `WorkflowSet.fit_resamples()`, `fit_nested()`, `fit_global()`
  - `Workflow.fit_nested()`, `fit_global()`
  - `tune_grid()`, `fit_resamples()`, racing methods
- Significant performance gains for CPU-bound model fitting
- Works on all platforms including Windows

**Parallel Processing Utilities**
- `parallel_map()` function using joblib with loky backend
- `get_n_workers()` for resolving n_jobs parameter
- `validate_n_jobs()` with warnings for oversubscription
- `format_parallel_info()` for verbose progress output

**py-story Package (Model Storytelling)**
- Stakeholder-friendly model explanations and reporting
- ModelStory and StorySet classes for explanation generation
- Feature importance analysis (unified across SHAP, permutation, coefficients)
- LLM-enhanced narrative generation
- Interactive dashboards and HTML/PDF/PPTX reports

**Advanced Tuning Methods**
- `tune_race_anova()` - Statistical racing with ANOVA
- `tune_race_win_loss()` - Bradley-Terry racing
- `tune_sim_anneal()` - Simulated annealing optimization
- `tune_bayes()` - Gaussian Process Bayesian optimization

### Changed
- Package version: 0.6.0 → 0.7.0
- Dependencies: formulaic>=1.0.0 replaces patsy>=1.0.0
- Dependencies: joblib>=1.3.0 restored for loky multiprocessing
- py-mlflow now uses native Blueprint serialization (ModelSpec is picklable)
- Package count: 14 → 15 integrated packages

### Removed
- patsy dependency (replaced by formulaic)
- ThreadPoolExecutor-based parallel processing (replaced by loky)
- Complex patsy DesignInfo serialization workarounds in py-mlflow

### Fixed
- Dashboard Model Selection tab now defaults to no metrics/filters selected
- Blueprint pickling now works correctly (formulaic's ModelSpec is serializable)

### Documentation
- Updated CLAUDE.md with parallel processing section
- Updated Key Dependencies to reflect formulaic and joblib
- Added migration notes for patsy → formulaic

## [0.6.0] - 2025-11-22

### Added - Phase 6: Advanced Analytics

**py-bayes Package (67 tests, 95.5% passing)**
- Bayesian linear regression with PyMC backend
- Custom prior specification DSL (normal, student_t, half_cauchy, exponential, etc.)
- Hierarchical models with partial pooling (`pymc_hierarchical` engine)
- Bayesian Poisson GLM (`poisson_bayes()`)
- Bayesian Logistic regression (`logistic_bayes()`)
- MCMC diagnostics (Rhat, ESS, divergences)
- 4 prediction types: numeric, conf_int, posterior, predictive
- Prior sensitivity analysis via `compare_priors()`
- Example notebooks: 29, 33

**py-interpret Package (36 tests, 100% passing)**
- SHAP value computation for model explanations
- 5 visualization types: summary, waterfall, force, dependence, temporal
- SHAP interaction values for pairwise feature effects
- Auto-explainer selection (TreeExplainer, LinearExplainer, KernelExplainer)
- Per-group SHAP for nested models
- `explain()` and `explain_plot()` methods on all fit objects
- Example notebooks: 30, 34

**py-backtest Package (67 tests, 100% passing)**
- Point-in-time cross-validation for vintage data analysis
- VintageCV for as-of-date modeling
- 4 visualization types: accuracy_over_time, horizon_comparison, vintage_drift, revision_impact
- Data revision tracking and drift analysis
- WorkflowSet integration via `fit_backtests()`
- Example notebooks: 31, 35

**py-mlflow Package (109 tests, 97% passing)**
- Custom MLflow flavor for py-tidymodels
- Auto-logging for `tune_grid()` and `fit_resamples()`
- Model registry lifecycle (register, version, stage transitions)
- Deployment utilities (artifacts, validation, model cards)
- Production monitoring (predictions, drift detection)
- Blueprint serialization (patsy pickling workaround)
- Example notebooks: 32, 36

### Changed
- Updated package count to 14 integrated packages
- Total test count: 2,687+ (from 782+)
- Model count: 26 production models (23 standard + 3 Bayesian)
- Python requirement: >=3.9 (from >=3.10)

### Documentation
- 8 new demonstration notebooks (29-36)
- Phase 6 implementation summary in `.claude_plans/`
- Updated README.md with Phase 6 features
- Comprehensive installation guide with optional dependencies

## [0.5.0] - 2025-11-13

### Added - Conformal Prediction

**Conformal Prediction (50 tests, 100% passing)**
- Distribution-free uncertainty quantification with finite-sample coverage guarantees
- 5 methods: split, CV+, jackknife+, EnbPI (time series), auto-selection
- `conformal_predict()` method on ModelFit, NestedModelFit, WorkflowFit
- Integration with `extract_outputs()` via `conformal_alpha` parameter
- Per-group calibration for nested/panel models
- Time series support with EnbPI and temporal splitting
- Multiple confidence levels support (e.g., [0.05, 0.1, 0.2])
- WorkflowSet integration via `compare_conformal()`
- Example notebook: 22

**Grouped Modeling on ModelSpec**
- `fit_nested()` and `fit_global()` methods directly on ModelSpec
- Simpler API for formula-only grouped modeling (no workflow needed)
- Returns `NestedModelFit` with unified interface
- 21 comprehensive tests

### Changed
- Conformal intervals backward compatible (opt-in via parameters)
- Zero performance penalty when not using conformal prediction

## [0.4.1] - 2025-11-15

### Added
- **Genetic Algorithm Recipe Integration** (20 tests passing)
  - `step_select_genetic_algorithm()` fully integrated as Recipe method
  - Single-objective GA and multi-objective NSGA-II support
  - Statistical constraints (p-value, VIF, coefficient stability)
  - Ensemble mode and warm start options
  - Example notebooks: 23-28

### Fixed
- **Post-merge notebook fixes** (4/4 fixable notebooks in `_md/`)
  - Recipe import errors (step functions → methods)
  - Column name fixes ('rsq' → 'r_squared', '.metric' → 'metric')
  - Data path corrections
  - Automated diagnostic and fix tools created

## [0.4.0] - 2025-11-11

### Added - WorkflowSet Grouped Modeling

**WorkflowSet Grouped Modeling (20 tests passing)**
- `fit_nested()` - Fit all workflows across all groups simultaneously
- `fit_global()` - Fit all workflows globally with group as feature
- `WorkflowSetNestedResults` class with 5 key methods:
  - `collect_metrics(by_group, split)` - Per-group or averaged metrics
  - `rank_results(metric, by_group, n)` - Rank workflows
  - `extract_best_workflow(metric, by_group)` - Get best workflow
  - `collect_outputs()` - All predictions/actuals for all groups
  - `autoplot(metric, by_group, top_n)` - Visual comparison
- Example notebooks in `_md/` directory
- Per-group CV evaluation (`fit_nested_resamples()`, `fit_global_resamples()`)
- Supervised selection fix (automatic group column exclusion)
- `compare_train_cv()` helper for overfitting detection
- Verbose progress reporting

### Changed
- WorkflowSet now supports both standard CV and grouped modeling
- Unified result format across CV and grouped approaches

## [0.3.1] - 2025-11-10

### Added
- **Per-Group Preprocessing** for NestedWorkflowFit (5 tests passing)
  - `fit_nested()` now supports `per_group_prep=True` parameter
  - Each group gets its own PreparedRecipe
  - Automatic outcome column preservation
  - Small group fallback to global recipe
  - `get_feature_comparison()` utility method

### Fixed
- **step_poly() XOR errors** - Replaced `^` with `_pow_` in feature names
- **Datetime exclusion** - step_dummy() and discretization steps now exclude datetime columns
- **Infinity handling** - step_naomit() removes both NaN and ±Inf values

### Changed
- Reduction steps (step_ica, step_kpca, step_pls) now support selector functions
- Removed redundant `step_corr()` (use `step_select_corr()` instead)

## [0.3.0] - 2025-11-09

### Added - Phase 5

**VARMAX for Multivariate Time Series (62 tests passing)**
- `varmax_reg()` model for multiple correlated time series
- Requires 2+ outcome variables in formula
- Per-outcome predictions with confidence intervals
- Three-DataFrame outputs with `outcome_variable` column

**Auto ARIMA Engine (57 tests passing)**
- `arima_reg().set_engine("auto_arima")` for automatic order selection
- Parameters become MAX constraints (e.g., `non_seasonal_ar=2` → `max_p=2`)
- AIC/BIC-based model selection
- Returns optimal order in `fit.fit_data["order"]`

**Generic Hybrid Models (24 tests passing)**
- `hybrid_model()` combining any two models
- Three strategies: residual, sequential, weighted
- Flexible split points (int, float, date string)
- Works with all 23 model types

**Manual Regression (24 tests passing)**
- `manual_reg()` for user-specified coefficients
- Compare with external forecasts (Excel, R, SAS)
- Incorporate domain expert knowledge
- Standard three-DataFrame output

### Changed
- Total models: 23 → 26 (with 3 Bayesian in next release)
- Total tests: 782+ → 900+

## [0.2.0] - 2025-10-28

### Added - Phase 4A: Model Expansion (360% Growth)

**18 New Models (317+ tests)**
- **Baseline Models (2)**: null_model, naive_reg
- **Gradient Boosting (3 engines)**: XGBoost, LightGBM, CatBoost via boost_tree()
- **sklearn Regression (5)**: decision_tree, nearest_neighbor, svm_rbf, svm_linear, mlp
- **Time Series (3)**: exp_smoothing, seasonal_reg (STL), hybrid models
- **Hybrid Time Series (2)**: arima_boost, prophet_boost
- **Advanced Regression (3)**: mars, poisson_reg, gen_additive_mod

**6 Demo Notebooks (16-21)**
- 16_baseline_models_demo.ipynb
- 17_gradient_boosting_demo.ipynb
- 18_sklearn_regression_demo.ipynb
- 19_time_series_ets_stl_demo.ipynb
- 20_hybrid_models_demo.ipynb
- 21_advanced_regression_demo.ipynb

### Changed
- Model count: 5 → 23 (360% increase)
- Total test count: 559 → 782+
- Engine count: 8 → 30+

### Fixed
- MSTL seasonal component access (statsmodels API limitation)
- sklearn model API patterns (mode setting, formula syntax)
- Notebook testing cache issues
- py_yardstick DataFrame returns (not scalars)

## [0.1.2] - 2025-10-15

### Added - Phase 3: Advanced Features

**Recursive Forecasting (19 tests)**
- `recursive_reg()` for multi-step time series forecasting
- skforecast engine integration
- Flexible lag specification (int or list)
- Differentiation support
- Works with any sklearn-compatible base model
- Example notebook: 12

**Panel/Grouped Models (13 tests)**
- `fit_nested()` for separate models per group
- `fit_global()` for single model with group as feature
- `NestedWorkflowFit` class with unified interface
- Works with all model types including recursive
- Three-DataFrame outputs include group column
- Example notebook: 13

**py-visualize Package (47+ test classes)**
- `plot_forecast()` - Time series forecasting plots
- `plot_residuals()` - 4 diagnostic plot types
- `plot_model_comparison()` - Multi-model comparison
- `plot_decomposition()` - STL/ETS component visualization
- Plotly-based interactive visualizations
- Example notebook: 14

**py-stacks Package (10+ test classes)**
- Model ensembling via stacking
- Elastic net meta-learning
- Non-negative weights option
- Model weight visualization
- Example notebook: 15

### Fixed
- Formula I() transformations in forge() validation
- Datetime column handling in auto-generated formulas
- Dot notation formula expansion (excludes datetime columns)
- Time series model date-index conversion

## [0.1.1] - 2025-09-20

### Added - Phase 2: Scale & Evaluate

**py-recipes (265 tests, 51 steps)**
- 51 feature engineering steps across 8 categories
- Time series: lag, date, rolling, diff, fourier
- Feature selection: PCA, correlation, permutation, SHAP, stability
- Scaling: normalize, center, scale, range
- Encoding: dummy, one-hot, integer, target, ordinal
- Imputation: mean, median, mode, KNN, linear, bag
- Transformations: log, sqrt, Box-Cox, Yeo-Johnson
- Basis functions: splines, polynomial, interactions
- Example notebook: 05

**py-yardstick (59 tests, 17 metrics)**
- Regression: RMSE, MAE, MAPE, SMAPE, R², adjusted R², RSE
- Classification: Accuracy, Precision, Recall, F1, Specificity, MCC, AUC-ROC, Log Loss, Brier
- `metric_set()` for combining metrics
- Example notebook: 09

**py-tune (36 tests)**
- Grid search hyperparameter optimization
- `tune()` marker for parameters
- `grid_regular()` and `grid_random()` grid creation
- `tune_grid()` and `fit_resamples()` evaluation
- `TuneResults` with `show_best()`, `select_best()`, `select_by_one_std_err()`
- `finalize_workflow()` for best parameters
- Example notebook: 10

**py-workflowsets (40 tests)**
- Multi-model comparison framework
- `WorkflowSet.from_cross()` for workflow combinations
- `fit_resamples()` for CV evaluation
- `collect_metrics()`, `rank_results()`, `autoplot()`
- Example notebook: 11

### Changed
- Total test count: 105 → 559

## [0.1.0] - 2025-08-15

### Added - Phase 1: Foundation

**py-hardhat (14 tests)**
- Blueprint-based preprocessing
- `mold()` and `forge()` functions
- R-style formula parsing with patsy
- Categorical factor level enforcement
- Example notebook: 01

**py-rsample (35 tests)**
- `initial_time_split()` for chronological train/test splits
- `time_series_cv()` for rolling/expanding window CV
- `vfold_cv()` for standard k-fold CV
- Period parsing ("2 years", "6 months")
- Stratified sampling support
- Example notebook: 07

**py-parsnip (22+ tests, 5 models)**
- `linear_reg()` with sklearn and statsmodels engines
- `rand_forest()` with sklearn engine
- `prophet_reg()` with prophet engine
- `arima_reg()` with statsmodels engine
- Dual-path architecture (standard and raw)
- Three-DataFrame output structure
- Example notebooks: 02, 03, 04

**py-workflows (26 tests)**
- `workflow()` for pipeline composition
- `add_formula()`, `add_model()` methods
- `fit()`, `predict()`, `evaluate()` methods
- `extract_outputs()` for three-DataFrame outputs
- Example notebook: 08

**Integration Tests (11 tests)**
- End-to-end workflow tests
- Cross-package integration verification

### Architecture
- Layered architecture inspired by R tidymodels
- Immutable specifications pattern
- Registry-based engine system
- Standardized three-DataFrame outputs
- Comprehensive test coverage

---

## Version History

- **0.9.6** (2026-03-26) - INT_PARAMS, per-workflow tune_grid, backtest execution, MCP enhancements, EDA Trelliscope notebook, dashboard UX fixes
- **0.9.5** (2026-03-13) - lm_gam hybrid model, hybrid_lm_gam engine, rule_fit fix (44 models, 51 engines)
- **0.9.4** (2026-03-10) - Housekeeping, dependency consolidation, deprecated MCP alias cleanup, dashboard metric parity
- **0.9.3** (2026-03-09) - 16 new recipe step files (139 steps, 58 files), lm_boost/stl_boost/ets_boost/gam_boost hybrids
- **0.9.2** (2026-03-07) - 75 MCP tools, 96 engine fixes, 12 E2E recipe bug fixes, 3 new recipe handlers, dashboard improvements
- **0.9.1** (2026-03-01) - NaN target handling, causal_forest, data-aware smart presets, 16 dashboard bug fixes, py_causal package
- **0.9.0** (2026-02-25) - 3 new models (extra_trees, naive_bayes, stl_reg), tune_random(), AIC/BIC/HQIC, plot_acf/pacf(), Windows compat
- **0.7.0** (2026-01-10) - Phase 8: Performance (patsy→formulaic, loky multiprocessing, py-story)
- **0.6.0** (2025-11-22) - Phase 6: Advanced Analytics (Bayesian, SHAP, Backtesting, MLflow)
- **0.5.0** (2025-11-13) - Conformal Prediction & Grouped Modeling on ModelSpec
- **0.4.1** (2025-11-15) - Genetic Algorithm Integration & Post-merge Fixes
- **0.4.0** (2025-11-11) - WorkflowSet Grouped Modeling
- **0.3.1** (2025-11-10) - Per-Group Preprocessing & step_poly() Fixes
- **0.3.0** (2025-11-09) - Phase 5: VARMAX, Auto ARIMA, Hybrid & Manual Models
- **0.2.0** (2025-10-28) - Phase 4A: Model Expansion (360% Growth)
- **0.1.2** (2025-10-15) - Phase 3: Recursive, Grouped, Visualization, Stacking
- **0.1.1** (2025-09-20) - Phase 2: Recipes, Yardstick, Tune, WorkflowSets
- **0.1.0** (2025-08-15) - Phase 1: Foundation (Hardhat, Rsample, Parsnip, Workflows)

---

## Legend

- ✅ Complete - Feature fully implemented and tested
- 🔄 In Progress - Active development
- ⏳ Planned - Scheduled for future release
- 🆕 New - Recently added feature
