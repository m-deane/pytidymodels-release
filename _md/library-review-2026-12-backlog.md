# Library review (December 2026): open backlog

This file keeps the open work from the December 2026 library review. The working notes in `.claude_plans/library-review/` are gitignored, so this is the record that survives. Every row below comes from the review report (`report.md`, sections 2 to 6), the three low-severity re-check files (`low_verify_a.md`, `low_verify_b.md`, `low_verify_c.md`) or the per-unit findings files (`findings/u01` to `findings/u14`). Where the report and a findings file disagree, the row says so and follows the findings file.

## 1. Status

The review confirmed 60 distinct changes: 13 high, 43 medium and 4 low. All 13 high-severity changes are merged to `main` through PR #660 and PR #661. The commits are:

| Commit | Subject |
|---|---|
| `48f0767` | fix(hardhat,rsample): exclude LHS columns from dot expansion; balanced stratified vfold |
| `17b3533` | fix(tune,workflowsets,mcp): score classification models in tuning and resampling |
| `dd9fe6f` | fix(parsnip): mask ARIMA diffuse burn-in residuals; accept formula names in LightGBM |
| `8e86f7c` | fix(sensitivity): detect classifiers robustly so PFI works on CatBoost regressors |
| `352fa69` | fix(causal): Kunzel X-learner weighting; ATE CI from a refitting bootstrap |
| `4e9333c` | fix(recipes): step_select_grouped preps inner steps correctly; step_vip weights by y-loadings |
| `156d98e` | fix(workflows,mcp,story): lag-recipe forecast intervals; test-split DM test; time-varying SHAP |
| `27bf442` | fix(mcp): bound the meta-learner treatment-effect call by the computation timeout |

PR #661 also carries `702de6d` (fix(dashboard,workflows,parsnip,rsample,recipes): defects found running the bundled example datasets). That commit was not part of the review, but it touches review items 3, 40 and 44, so the tables below take it into account. The 43 medium and 4 low ranked changes and the 60 low-severity items listed below are still open.

## 2. Follow-ups left by the merged fixes

| Fix | Gap still open |
|---|---|
| #1 classification in tuners, `fit_resamples`, `auto_ml`, MCP | The `WorkflowSet` per-group, global and backtest fold loops still score numeric predictions only. `ModelFit.predict` and `WorkflowFit.predict` still default to `type="numeric"` (`py_parsnip/fit.py:180-183`, `:1157-1160` on `origin/main`): the fix chose the type in the fold loops, not at the root, so callers such as the sensitivity engines (rank 26) still hit the numeric default. `tune_genetic(use_raw_evaluator=True)` now raises for classification instead of scoring it (`py_tune/genetic.py`). |
| #3 ARIMA burn-in masking | Masked in `statsmodels_arima`, `statsforecast_auto_arima` and `hybrid_arima_boost` (xgboost) by `dd9fe6f`. `pmdarima_auto_arima` was later masked by `702de6d` (it reads `loglikelihood_burn`; checked on `origin/main`, line 221), so the handover's "not fixed in pmdarima" no longer holds. Still unmasked (no `burn` reference on `origin/main`): `statsmodels_sarimax`, `hybrid_arima_lightgbm`, `hybrid_auto_arima_boost`, `hybrid_auto_arima_lightgbm`, and `hybrid_arima_catboost` (it subclasses the lightgbm engine; a fit gives `burn_in=None`). |
| #4 `forecast(conf_level=)` with outcome-lag recipes | Intervals are now built on the recursively filled horizon, but their width comes from one-step residuals, so they understate multi-step uncertainty. |
| #5 X-learner weights | The Kunzel form `e*tau_0 + (1-e)*tau_1` is in place. With the default booster it did worse in simulation; that trade-off is documented, not resolved. |
| #6 `estimate_ate` / `estimate_cate` CI | The bootstrap refits the learner (`n_bootstrap=200` by default). The econml CI path is untested (econml is not installed). `tests/test_causal` now takes about 357 s because existing tests use the 200-refit default; pass `n_bootstrap=0` or a small value where the CI is not under test. |
| Test suite | Pre-existing failures on main at `3837949`, each also failing with this session's changes removed: `tests/test_recipes/test_feature_selection_catalogue.py::test_catalogue_file_lists_every_selection_step` (textbook chapter path); `tests/test_architecture/test_source_text_encoding.py::test_windows_suite_text_reads_declare_encoding` (`tests/test_recipes/test_pool_worker_thread_caps.py:175` calls `Path.read_text()` without `encoding='utf-8'`); `tests/test_architecture/test_consolidation_characterisation.py::test_report_fence_matches_a_fresh_script_run`. |

## 3. Open ranked changes (report section 2, ranks 14 to 60)

Ranks 14 to 56 are medium; 57 to 60 are low. 47 rows.

| Rank | Package | Location | Change | Severity |
|---|---|---|---|---|
| 14 | py_recipes | `target_encode.py:58-125` | Cache cross-fitted training encodings; use the global mean for unseen levels (in-sample correlation 0.9998). Reported high in u05, downgraded on re-check. | medium |
| 15 | py_recipes | `front_door/timeseries.py` (ewm, expanding, diff, pct_change) and siblings | Add `group_by=` (values cross group boundaries on stacked panels). Deseasonalize, detrend and impute_roll named in u05 but not confirmed. | medium |
| 16 | py_workflows | `workflow_spec.py:411-480`; `conformal.py:174-179` | Raise when the declared outcome is absent (ACI calibrates against `x1`). | medium |
| 17 | py_tune | `genetic.py:~640-740` | Use `forge()` on test folds with the training blueprint, not `mold()` per fold. | medium |
| 18 | py_recipes | `genetic_selection.py:301`; `model_fitness.py:351` | Infer `maximize` from the metric (`r_squared` with defaults minimises R²). u06 lists this as high; the report ranks it medium after re-check. | medium |
| 19 | py_recipes | `StepBoruta.prep` 221-305 | Raise or warn instead of silently using a different algorithm when `boruta` is missing; declare an extra. | medium |
| 20 | py_recipes | `advanced_selection.py:168-194` | Remove or implement `step_vif(method="ts")` (identical to `standard` to 1e-15); fix CLAUDE.md. | medium |
| 21 | py_bayes | `pymc_hierarchical.py:909`, `:952` | Use population-mean draws for unseen groups in `posterior`/`predictive` (`_gather_group_samples`). | medium |
| 22 | py_parsnip | `sklearn_nnetar.py:238`; `parsnip_temporal_hierarchy.py:176` | Add the `evaluation_data` test branch. u04 lists this as high; the report ranks it medium. | medium |
| 23 | py_parsnip | `conformal.py:277-284` | Cache on the requested method so `method="auto"` hits the cache. u02 lists this as high; the report ranks it medium. | medium |
| 24 | py_parsnip | `sklearn_decision_tree.py:264,278`; `sklearn_svm_rbf.py:237`; `sklearn_svm_linear.py:234`; `sklearn_nearest_neighbor.py:224`; `sklearn_mlp.py:300`; `gradient_boosting_utils.py:162`; `metrics_utils.py:47` | One shared classification path for `extract_outputs`. | medium |
| 25 | py_parsnip | `sklearn_svm_poly.py` | Set `probability=True` for classification. | medium |
| 26 | py_sensitivity | `ale.py:223`; `_common.py:150-170`; `scenario.py:177` | Predict probabilities for classifiers, or raise up front. | medium |
| 27 | py_interpret | `shap_engine.py:530-612` | Restore the dropped `Intercept` column for every engine (LightGBM, CatBoost, pygam), not only xgboost. Reported high in u11, downgraded on re-check. | medium |
| 28 | py_workflows / py_mcp | `workflow_fit.py:553-571`; `modeling.py` `generate_forecast` | Use the fitted date column name; `"date"` is still hard-coded on `origin/main` (`workflow_fit.py:573`, `:583`). | medium |
| 29 | py_parsnip | time-series engines (arima, theta, tbats, ces, ets, seasonal, stl) | Honour `alpha` for `conf_int`; add `alpha` to `predict_raw` for seasonal_reg and stl_reg. | medium |
| 30 | py_parsnip | statsmodels linear, poisson, gam, robust, glm, null_model | Route through `interval_alpha`; validate `type`. | medium |
| 31 | py_yardstick | `metrics.py` precision/recall/f_meas/specificity | Infer or require the event level; add averaging. | medium |
| 32 | py_backtest | `backtest_results.py:1499-1640` | `test_model_significance`: respect metric direction; raise on zero variance. | medium |
| 33 | py_visualize | `tuning.py:253`, `:319` | `plot_tune_results` show_best: aggregate per config and respect direction. | medium |
| 34 | py_tune | `tune.py:548-620` on racing results | Select only from fully evaluated configs. | medium |
| 35 | py_backtest | `vintage_split.py:389-410, 513`; `vintage_cv.py:117-121` | Warn or raise when `outcome_col=None` (test outcome is all NaN). | medium |
| 36 | py_reconcile | `reconciler.py:50-136`; `methods.py:189-249` | Add `history=` for TopDown instead of reusing `residuals`. | medium |
| 37 | py_mlflow | `monitoring.py:120-123`, `:544-547` | Raise on a length mismatch between actuals and predictions. | medium |
| 38 | py_mcp | `advanced.py:176-197`; `workflowsets.py:1792-1817` | Surface skipped groups and warnings. | medium |
| 39 | py_mcp | `workflowsets.py:18` vs `modeling.py:15-22` | Break the import cycle (use a leaf module). | medium |
| 40 | py_rsample | `time_series_cv.py:170-210`; `time_series_global_cv` | Snap cuts to date boundaries. Still open: `702de6d` snapped `initial_split` cuts only; `time_series_cv.py` on `origin/main` has no boundary snapping. | medium |
| 41 | py_rsample | `vfold_cv.py:~227-238, ~305` | Handle NaN strata and groups (own level, or raise). | medium |
| 42 | py_hardhat | `mold.py:242-254` | Check NaN only in columns the formula uses. | medium |
| 43 | py_hardhat | `mold.py:529-546` | Use true division for epoch days. | medium |
| 44 | py_rsample | `initial_split.py:~110-190` | Chained offsets; `searchsorted` boundaries. Partly addressed: `702de6d` replaced `idxmax`/`idxmin` with positional boundaries for panels. Re-checked on this branch: `train_end="start + 2 years + 1 month"` gives 25 training rows on a monthly series starting January 2020 (the `+ 1 month` tail is still dropped), and `"end - 6 months + 1 week"` still raises "Unknown reference point". | medium |
| 45 | py_rsample | `period_parser.py:46, 185` | Treat zero periods as 0; accept `np.integer`. | medium |
| 46 | py_hardhat | `lineage.py:42-95` | Parquet-normalised hash; validate columns and `name` (path escape). | medium |
| 47 | py_parsnip | `parsnip_temporal_hierarchy.py:33-40, 159-165` | Align blocks to the series end. | medium |
| 48 | py_parsnip | `statsmodels_exp_smoothing.py:207-217` | Seed the simulation. | medium |
| 49 | py_parsnip | `pyearth_mars.py:~60`; `pyproject.toml` | Declare an extra or change the default engine. | medium |
| 50 | py_sensitivity | `pdp.py:152, 230-275` | Fall back to the manual sweep (pygam). | medium |
| 51 | py_sensitivity | `_common.py:125-170`; `pfi.py:383` | Convert datetime columns as `forge()` does. | medium |
| 52 | py_story | `counterfactuals.py:92-101` | Distinct starts; exclude the outcome. Reported high in u12, downgraded on re-check. | medium |
| 53 | py_stacks | `stacks.py:597`, `:268` | Accept `.resample` as the out-of-fold marker. | medium |
| 54 | py_mcp | `data.py:166-215`, `:558` | Bound `Pow`; add a timeout. | medium |
| 55 | py_visualize | `forecast.py:676-760` | `plot_forecast_multi`: give each fit a unique label. | medium |
| 56 | py_signals | `tidymodels.py:454-486` | Return NaN inference cells when n < 2. | medium |
| 57 | py_workflowsets | `workflow_set.py:969` | Add `param_info` and `seed` to `WorkflowSet.tune_grid`. u08 lists this as medium. | low |
| 58 | py_parsnip | `utils/interval_utils.py` (tree and SVM `pred_int`) | Use OOB or held-out residuals, or warn. u03 lists this as medium; the report treats it as a design proposal because it is documented. | low |
| 59 | py_recipes | `timeseries_extended.py:252-440` | Document that the `step_fourier` period is in days. u05 lists this as medium. | low |
| 60 | py_recipes | `transformations.py:46-135` | `step_log`: handle zeros; use a documented offset. u05 lists this as medium (cites lines 46-75). | low |

## 4. Low-severity items confirmed on re-check

Re-check set A covered rsample, parsnip and recipes; set B workflows, tune/workflowsets, reconcile/yardstick and backtest/bayes; set C sensitivity/interpret/optimize, skills_ai/mlflow/story, mcp and visualize/signals. The proposed fix follows the findings file where one is stated; otherwise it is the direct correction of the defect described.

| # | Package | Item | Evidence | Proposed fix |
|---|---|---|---|---|
| A1 | py_rsample | `initial_split` alias comment says R-style random | `py_rsample/__init__.py:92`; the alias is chronological | Correct the comment, or make `initial_split` random as in R |
| A2 | py_rsample | purged and CPCV splits lack `split_args` | `purged_cv.py:114`, `combinatorial_purged_cv.py:226`; `get_split_args()` / `internal_calibration_split()` raise TypeError | Populate `split_args` on those RSplits |
| A3 | py_parsnip / py_mcp | `chronos_reg` missing from MCP constants | Absent from `MODEL_CATEGORIES`/`MODEL_DESCRIPTIONS`; `get_model_info` says "No description available" (u13). Conflicts with report section 5, which refutes this as deliberate; `tests/test_architecture/test_model_registry_parity.py:46-52` records a library-only exemption | Register it in MCP or extend the documented exemption to MCP (u02) |
| A4 | py_parsnip | `multi_predict` docs omit `penalty` | `multi_predict.py:15` module docstring and `fit.py` `ModelFit.multi_predict` list neighbors/trees only | Document the `linear_reg`/sklearn `penalty` path |
| A5 | py_parsnip | `mtry=1` read as a fraction | `xgboost_boost_tree.py:138`, `lightgbm_boost_tree.py:123` (`if mtry > 1`) | Treat integer 1 as one predictor |
| A6 | py_parsnip | glm binomial fails on category/str outcome | `statsmodels_glm.py:76-98`: "Unable to coerce to Series, length must be 2" | Encode the outcome levels before fitting |
| A7 | py_parsnip | xgboost prob columns unsorted | `xgboost_boost_tree.py:108`: `.pred_<class>` order mid, hi, lo | Sort class columns as other engines do |
| A8 | py_parsnip | `window_reg` `conf_int` silently returns `.pred` only | `parsnip_window_reg.py:202` | Return intervals or raise for `conf_int` |
| A9 | py_parsnip | `stl_boost` uses `season_period` | `models/stl_boost.py:8`; 15 other specs use `seasonal_period` | Rename to `seasonal_period`, keeping an alias |
| A10 | py_recipes | `step_novel` + `step_dummy` emit no `_new` column; `step_integer` maps unseen to NaN | u05 repro: unseen levels become all-zero rows | Keep the novel level through `step_dummy`; give `step_integer` a level for unseen values |
| A11 | py_recipes | `step_ragged_edge` drops the outcome | `ragged_edge.py:52`; output has no `y`, unlike `step_temporal_resample` | Keep the outcome column |
| A12 | docs | CLAUDE.md step count 183 vs 184 | Recipe has 184 `step_*` attributes | Update the count. Corrected in this session's uncommitted CLAUDE.md edit; drop the row once that edit is merged. |
| A13 | docs | CLAUDE.md lists 4 of 8 selector modes | `make_selector` also has `*_starts_with`/`*_ends_with` | List all 8 modes. Corrected in this session's uncommitted CLAUDE.md edit; drop the row once that edit is merged. |
| A14 | docs | `step_rolling` needs `window`; CLAUDE.md examples omit it | u05 | Add `window` to the examples. Corrected in this session's uncommitted CLAUDE.md edit; drop the row once that edit is merged. |
| A15 | py_recipes | `step_rfe` scale-dependent default | `feature_selection_advanced.py:427` (unscaled `LinearRegression`) | Standardise inside the step or document it |
| A16 | py_recipes | Export gaps | `StepSelectTwoStage`, `StepLagAuto`, `StepTargetEncode`, `StepWoe`, `StepLencode*`, `StepTsfresh`, `StepRfe` not exported top-level | Export them |
| A17 | py_workflows / py_recipes | `Prepared*` selection steps not flagged supervised | `supervised_steps.py:144`; `_recipe_requires_outcome` (`workflow_fit.py:1069`) returns False for PreparedStepBoruta, Rfe, Vip, SelectCorr and causal steps | Flag the prepared classes |
| A18 | py_recipes | NSGA-II puts NaN rows on front 0 | `nsga2.py:57,82`; `WorkflowSetResults.pareto` patches it caller-side, GA callers do not | Make `fast_non_dominated_sort` NaN-safe |
| B1 | py_workflows | ACI multi-alpha returns long format without `date` | `conformal.py:212`; other methods return wide `.pred_lower_95` and keep `date` | Return the same shape as other methods |
| B2 | py_workflows | `per_group_calibration=False` documented but raises | `nested_workflow_fit.py:811` `NotImplementedError` | Implement it or remove it from the docs |
| B3 | py_workflows | `min_group_size` applies only to recipe workflows | `workflow_spec.py:1372`; formula-only groups of 10 rows are fitted | Apply the skip to formula workflows too |
| B4 | py_workflows | Spurious `all_numeric_predictors` leak warning on pooled prep | `workflow_spec.py:941`; outcome verified untouched | Pass the known outcome so the warning does not fire |
| B5 | docs | Textbook uses `evaluate(metrics=)` | `textbook/textbook/chapters/09-judging-model-effectiveness.md:418`, `textbook/README.md:271`; the signature has no `metrics` | Fix the docs |
| B6 | py_workflows | Dead conformal helpers | `conformal.py:18,37,77`; `WorkflowFit.conformal_predict` duplicates them inline | Use the helpers or delete them |
| B7 | py_workflows | `IterationState` all-NaN metric KeyError | `iteration_state.py:201`: FutureWarning then `KeyError: nan` | Raise a clear error or skip the round |
| B8 | py_tune | ANOVA racing eliminates tied configs on NaN p-values | `racing.py:239`; three identical configs, b and c fail | Treat a NaN p-value as pass (u08) |
| B9 | docs | `from_cross` / `rank_results("rmse")` / `from_variants` drift | `from_cross(preprocessors=)` raises TypeError; `rank_results("rmse")` binds deprecated `rank_metric` (`docs/api/workflowsets.rst:67,156,180`); `WorkflowSet.from_variants` does not exist | Use `formulas=`/`recipes=` and `rank_metric=` in the docs; remove `from_variants` |
| B10 | py_workflowsets | `desirability` ignores the `scale` alias | `workflow_set_results.py:~535`; `{"scale": 3}` leaves the exponent at 1 | Accept `scale` as `exponent`; warn on unknown keys |
| B11 | py_reconcile | MinT shrinkage includes the diagonal | `methods.py:436` `_shrinkage_cov`; alpha 0.374 vs 0.282 off-diagonal only | Sum off-diagonal terms only |
| B12 | py_yardstick | `r_squared`/`rsq_trad` swapped vs R; wrong docstring values | `metrics.py:472,516,2726`; docstring 0.989796 vs actual 0.989, 0.994898 vs 0.99322 | Fix the docstrings; document the naming difference from R |
| B13 | py_reconcile | `collect_metrics` silently truncates | `results.py:84`; yardstick metrics put a nested DataFrame in `value` | Raise on length mismatch; accept yardstick metrics |
| B14 | py_reconcile | `HierarchySpec.__eq__` raises | `hierarchy.py:18` (ndarray in a frozen dataclass) | Define `__eq__` with array comparison |
| B15 | py_yardstick | `mase`/`rmsse` keyword names differ | `mase(train=, m=)` vs `rmsse(training_data=, seasonal_period=)` | Align the names, keeping aliases |
| B16 | py_backtest | `test_group_differences` ignores metric direction | `backtest_results_grouped.py:707`; "Best group" is the min median | Add `maximize` as the sibling methods have |
| B17 | py_bayes | `compare_models` not exported | `from py_bayes.analysis import compare_models` raises ImportError; no test | Export it and add a test |
| B18 | py_bayes | `parse_prior` does no validation | `prior_spec.py:46`; `normal(0,-1)`, `uniform(5,1)`, trailing text accepted | Validate parameters and anchor the regex |
| B19 | py_bayes | PyMC predictive noise uses a fixed seed 42 | 4 engines use `default_rng(42)` regardless of `random_seed` | Seed from the spec's `random_seed` |
| B20 | py_bayes | Deprecated xarray `to_array()` | 15 call sites per set B (u10 counts 30) in `diagnostics/convergence.py` and the engines | Use `to_dataarray()` |
| B21 | docs | CLAUDE.md py_bayes engine names | Registrations are `linear_reg/pymc`, `linear_reg/pymc_hierarchical`, `poisson_bayes/pymc`, `logistic_bayes/pymc` | Correct CLAUDE.md. Corrected in this session's uncommitted CLAUDE.md edit; drop the row once that edit is merged. |
| C1 | py_sensitivity | `n_repeats=0` gives all-NaN, unvalidated | `pfi.py:297` | Raise for `n_repeats < 1` |
| C2 | docs | `interpret.rst` `partial_effects` signature lacks `engine=` | `docs/api/interpret.rst:86` | Add `engine=` |
| C3 | py_interpret | `temporal_plot` defaults `show=True` | `shap_plots.py:430` | Default `show=False` like the other helpers |
| C4 | py_optimize | NaN/inf bound parsed as categorical | `space.py:64,98`; `(-1, np.nan)` becomes levels `[-1, nan]` | Refuse non-finite numeric bounds |
| C5 | py_skills_ai | `recipe_tune` with `folds=1` always fails | `recipe_tune.py:35,52`: "the training slice is empty" | Reject `folds < 2` in the guard |
| C6 | py_skills_ai | `fit_forecast` ignores an unknown `split` | `fit_forecast.py:14`; only `"random"` is refused | Refuse every non-temporal value |
| C7 | py_mlflow | `detect_data_drift` `method` unvalidated | `monitoring.py:252`; unknown strings run the simple test | Validate `method` |
| C8 | py_mlflow | ModelCard mixes metrics and metadata | `model_card.py:587`; formula/model_type in the metric table, train/test collapsed by name | Separate metadata; add a split column |
| C9 | py_story | `create_dashboard` docstring example wrong | `__init__.py:28`; first positional is `title`, nothing is written | Fix the example |
| C10 | py_mlflow | `signature='auto'` without `input_example` gives an opaque TypeError | `flavor.py:104` | Raise a clear error naming `input_example` |
| C11 | py_mlflow | Deployment check results are `np.bool_` | `deployment.py:343,351`; `json.dumps` fails | Cast to `bool` |
| C12 | py_mlflow | `export_for_serving` makes the directory before format validation | `deployment.py:588,667` | Validate the format first |
| C13 | docs | CLAUDE.md `from_cross(preprocessors=)` keyword wrong | The parameter is `preproc=` | Correct CLAUDE.md. Corrected in this session's uncommitted CLAUDE.md edit; drop the row once that edit is merged. |
| C14 | py_mcp | `test_prop` unchecked | `tuning.py:162`, `workflowsets.py:832`; `test_prop=1.5` gives train 100/test 100 of 200 | Validate as `build_and_fit_workflow` does |
| C15 | py_mcp | `MODEL_GROUPS` misses 46 models | `recommend_engine.py:34` | Regenerate from the model registry |
| C16 | py_mcp | 9 yardstick metrics missing from `METRIC_INFO`; `_import_metric_func` accepts any attribute | gini, wape, mse, rmsse, rank_ic, interval_coverage, winkler_score, expected_calibration_error, runs_test; `"metric_set"` accepted | Add the metrics; check names against the metric registry |
| C17 | py_mcp | Recipe step names unchecked | `recipes.py:104` and 5 copies; `"__init__"` re-initialises the recipe, `"prep"` returns a list | Require the `step_` prefix in one shared loop |
| C18 | py_mcp / py_mlflow | Drift silently drops categoricals | `governance.py:337`, `monitoring.py:231` ("features checked: 1") | Test categoricals or report the skipped columns |
| C19 | docs | MCP tool count 114 vs documented 112 | `explain_partial_effects`, `list_skills` not counted | Update the count. Corrected in this session's uncommitted CLAUDE.md edit; drop the row once that edit is merged. |
| C20 | py_visualize | Radar chart direction hard-coded | `comparison.py:338` (u14 says :337) | Use `py_yardstick.resolve_metric_direction` |
| C21 | py_signals | `bayesian.py` not black-clean at line length 88 | `black -l 88 --check` fails near lines 971 and 988; py_signals is outside the CI lint list | Run black at 88; add py_signals to CI at 88 |
| C22 | py_visualize | Dead `try: pass / except ImportError` in `apply_theme` | `themes.py:288` | Delete it |

Set C's header says 21 confirmed, but its list holds the 22 items above (C1 to C22), so this table has 61 rows against the 60 the three headers total.

### Refuted low-severity items

| Set | Item | Reason |
|---|---|---|
| A | nnetar constant-width intervals | Documented (`sklearn_nnetar.py:5`) |
| A | Multivariate `evaluate` outcome detection | The error names `outcome_col=`, which works |
| B | ACI accepts unsorted input | Documented contract |
| B | `auto_ml` ignores `group_column` | Documented as reserved |
| B | `OptimalCombination` is not an alias of `MinTrace("ols")` | Numerically equal |
| B | `zero_based` defaults inconsistent | Documented transition |
| C | PFI `metric='mae'` rejected | Documented sklearn scoring strings |
| C | Aggregate-method docs too narrow | The docs name the aggregatable set |
| C | `date_column` / `date_col` in `plot_decomposition` | Deliberate deprecation alias |

That is 9 rows. The three headers total 10 refuted (2 + 4 + 4), but set C's REFUTED line names only 3 items, so the tenth cannot be sourced. Report section 5 also refutes, separately: intercept-only boost_tree (documented constant mean), `step_select_aggregator` with unprepared steps (docs require prepared steps), `make_selector` exclude including the outcome (an explicit user selection), ModelStory using training rows (documented) and `chronos_reg` missing from MCP (see row A3 for the conflict).

## 5. Coverage gaps (report section 6)

The review did not reach these areas. pytest was missing from the venv during the review, so most units could not run their test suite. Optional extras not installed: lifelines, econml, pyearth, prophet, smooth, boruta, knockpy, SALib, umap, feature_engine, ruptures, PyWavelets.

| Unit | Not reached |
|---|---|
| hardhat / rsample / py_core | calibration_split, manual and validation_split internals, sliding period windows, `validate_formula`, `worker_threads` tail, `numeric_clean` heuristic |
| parsnip core | `NestedModelFit`, `update`, `result_bundle`, explain, capabilities, `utils/` |
| standard engines | survival, causal_forest, mars (not installed); rule internals; hurdle/ZI; sklearn_wrapper |
| time-series engines | prophet, adam, markov_switch, mgarch, vecm/varmax/dfm, skforecast, neuralforecast, PyMC time series, other boosters |
| recipe core steps | 98 steps with required arguments, fold_context, mice/knn, finance/spectral/wavelet, optional-dependency steps |
| recipe selection | Optional-package steps, causal selection, genetic_rl, powershap, regime/fold-aware, desirability maths |
| workflows | calibration, postprocessor, constraints, multi_horizon, export, fit_global, update |
| tune / workflowsets | bayes/sim_anneal internals, finalize, last_fit, nested maps, backtest paths |
| yardstick / stacks / reconcile / causal | curves, subpopulation, NestedEnsemble, econml path |
| backtest / bayes | Plots, stored_sensitivity, revision analysis, `update()` paths |
| interpret / sensitivity / optimize | Morris, PyALE, optuna/cma, hybrid SHAP, plots |
| story / mlflow / skills_ai | Layouts, LLM path, artifact handling, nested saves |
| mcp | optimize, signals, formula search, stacks, reconcile, readers, rate limits |
| signals / visualize | Standalone sync, signals analysis modules, dash callbacks |
