# W-G capability gap analysis

HEAD: `be460c08143cbdbf7189722fd104d547d0dbdaba`
Fingerprint: `.venv_review`, Python 3.12.3, NumPy 1.26.4
Outcome: **COMPLETE**

## Method

This matrix covers all 39 records in `WN_use_cases.json` whose `duplicate_of` is null. `UC-B02` is excluded because it aliases `UC-I01`. Surface outcomes use the frozen vocabulary. `class` is the dominant finding for the whole use case; the three surface columns are authoritative where coverage differs. `posterior` is confidence in that dominant classification.

Presence was checked against the package code, React backend/frontend catalogs, `py_mcp/tools`, the deterministic notebook ledger, and the specified examples before any `ABSENT` finding. A notebook dependency failure is not treated as proof that the underlying API is absent.

## UC × surface matrix

| uc_id | library | dashboard | mcp | class | posterior | evidence |
|---|---|---|---|---|---:|---|
| UC-A01 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.99 | Core formula/workflow/evaluate/extract contract is implemented; `WD_ledger.md` ran the template, and dashboard workflow routes plus MCP `build_and_fit_workflow`/`evaluate_model` expose the same path. |
| UC-A02 | EXTRA-BLOCKED | EXTRA-BLOCKED | EXTRA-BLOCKED | EXTRA-BLOCKED | 0.99 | The model specs/catalogs exist across all three surfaces, but the frozen environment and dashboard image omit optional engines such as Prophet; notebook 01 stopped at `ModuleNotFoundError: prophet`, so the criterion that every family run is not met in the deployed fingerprint. |
| UC-A03 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.96 | Recipe transforms, prep/bake, recipe UI catalog, and MCP dynamic recipe-step binding are present. Optional late selectors can block individual notebook branches, but the stated ten-pattern preprocessing comparison is supported. |
| UC-A04 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.95 | Lag/lead/rolling/expanding/EWM/Fourier/difference/calendar steps are implemented and cataloged; tune uses baked-row alignment, and dashboard/MCP can construct these steps and forecast. |
| UC-A05 | PRESENT-BUT-WRONG | PRESENT-BUT-WRONG | PRESENT-BUT-WRONG | PRESENT-BUT-WRONG | 0.99 | `fit_nested(per_group_prep=True)` exists everywhere, but groups below `min_group_size=30` silently receive a recipe prepped on pooled groups (`py_workflows/workflow.py`); dashboard fixes the same default at 30 and does not surface the warning. This violates the criterion that each group's prep uses only its rows. |
| UC-A06 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.94 | `Workflow.fit_global`, global dashboard execution, and MCP `fit_nested_workflow(mode="global")` support pooled group-as-predictor fits alongside nested fits. |
| UC-A07 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.97 | `py_tune` exposes grid/random/resamples and time-aware CV; the dashboard tuning branches call WorkflowSet tuning methods, and MCP tuning exposes grid/random/racing/Bayes/genetic/simulated annealing. |
| UC-A08 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.99 | `WorkflowSet.from_cross`, shared resampling, collection/ranking and plotting are implemented; notebook 04 and notebook 31 ran, with corresponding dashboard comparison and MCP workflow-set tools. |
| UC-A09 | EXTRA-BLOCKED | EXTRA-BLOCKED | EXTRA-BLOCKED | EXTRA-BLOCKED | 0.98 | The selector classes, dashboard recipe catalog, and MCP recipe application exist, but the full selector sweep includes optional SHAP/other selector dependencies absent from the fingerprint and dashboard image; grouped-selection notebooks stopped at missing SHAP. |
| UC-A10 | RUNNABLE | PRESENT-BUT-UNUSABLE | PRESENT-BUT-UNUSABLE | NOTEBOOK-ROT | 0.99 | `extract_outputs()` plus pandas CSV round-trip works, and dashboard/MCP export results, but neither product surface rehydrates an arbitrary four-CSV result bundle into the consumer view. The producer notebooks fail on a wrong generated schema and the consumer fails because the CSV artifacts do not exist. |
| UC-A11 | EXTRA-BLOCKED | ABSENT | ABSENT | EXTRA-BLOCKED | 0.99 | `py_visualize.dash.run_dashboard` exists, but Dash is absent and the notebook only has a commented launch call. The React app reads its own job store rather than arbitrary saved three-frame CSVs; MCP has no browser-app serving tool. |
| UC-A12 | ALREADY-HAVE-UNDERSOLD | RUNNABLE | RUNNABLE | ALREADY-HAVE-UNDERSOLD | 0.99 | `WorkflowFit.forecast(horizon=N)` and `NestedWorkflowFit.forecast` exist; a targeted smoke produced future dates/predictions. Dashboard `/api/forecast/generate` and MCP `generate_forecast` expose it. No `_md` notebook actually calls the API, so this is a teaching gap, not a product gap. |
| UC-B01 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.99 | Conformal methods, alpha-sensitive bounds, coverage/width metrics, dashboard conformal routes, and MCP single/workflow-set comparison tools exist; notebook 06 ran with warnings. |
| UC-C01 | EXTRA-BLOCKED | RUNNABLE | PRESENT-BUT-UNUSABLE | EXTRA-BLOCKED | 0.97 | Core Plotly diagnostics ran in notebook 30 and the React results UI covers model health, but the full library gallery also imports missing Dash/SHAP extras. MCP `get_plot` supports residuals/forecast/ACF/PACF/comparison, not decomposition, tuning-result and correlation coverage. |
| UC-C02 | EXTRA-BLOCKED | ABSENT | ABSENT | EXTRA-BLOCKED | 0.99 | The notebook relies on external `py-trelliscope2`, which is not installed and was not execution-checked because it starts a server. No React or MCP implementation provides sortable cognostic-driven small multiples; repository searches found only ordinary grouped plots. |
| UC-C03 | EXTRA-BLOCKED | RUNNABLE | ABSENT | EXTRA-BLOCKED | 0.98 | The legacy `py_visualize` Dash app exists but Dash is missing. The React dashboard supplies the leaderboard-to-model drill-down journey; MCP can return artifacts/plots but cannot serve an equivalent self-service application. |
| UC-C04 | RUNNABLE | RUNNABLE | PRESENT-BUT-UNUSABLE | PRESENT-BUT-UNUSABLE | 0.96 | Grouped/multi-model plotting and themes are implemented and notebook 41 ran; the React forecast views support grouped/model comparison. MCP's plot tool lacks grouped faceting, multi-model overlay, and theme controls. |
| UC-D01 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.99 | Recipe combination/grid/count helpers exist, notebook 08 ran, the dashboard builder exposes generated combinations, and MCP has `generate_recipe_grid_tool`. |
| UC-D02 | EXTRA-BLOCKED | EXTRA-BLOCKED | EXTRA-BLOCKED | EXTRA-BLOCKED | 1.00 | Vanilla GA and `StepSelectGeneticRL` are present, but the required offline PyTorch loop raised the ledger's explicit ImportError. `torch` is absent from the frozen environment and dashboard image, so dashboard/MCP execution shares the block. |
| UC-D03 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.98 | VIF/p-value/VIP/Boruta/RFE/MRMR/Granger steps are implemented and inspectable after prep; notebook 32 ran, and the catalogs/dynamic MCP recipe builder expose them. |
| UC-D04 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.99 | The current parameter spellings and output-producing TS steps are implemented; notebook 33 ran cleanly, and dashboard/MCP catalogs use the live signatures. |
| UC-D05 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.97 | Advanced/finance steps exist and notebook 34 ran. `StepBestNormalize` warns that its shuffled internal CV can leak future information, but the UC's demonstration/output criterion is met; it should not be promoted as time-safe selection. |
| UC-E01 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.96 | `panel_reg` implements random intercepts, ICC/variance output and unseen-group prediction; it is in dashboard/MCP model catalogs. The notebooks were blocked only by an unrelated missing `seaborn` import. |
| UC-E02 | RUNNABLE | PRESENT-BUT-UNUSABLE | RUNNABLE | PRESENT-BUT-UNUSABLE | 0.98 | `statsmodels_panel` consumes `slope_var` and emits slope variance/covariance plus AIC/BIC; MCP accepts arbitrary `model_params`. The dashboard `panel_reg` definition does not expose `slope_var`, so users cannot configure the defining random-slope comparison. |
| UC-E03 | RUNNABLE | PRESENT-BUT-UNUSABLE | RUNNABLE | PRESENT-BUT-UNUSABLE | 0.94 | Recipes and WorkflowSets can rank panel specs, and MCP can construct parameterized model entries. Dashboard workflow sets exist, but the missing random-slope control prevents the several-random-effects-specification journey. |
| UC-E04 | RUNNABLE | PRESENT-BUT-UNUSABLE | PRESENT-BUT-UNUSABLE | PRESENT-BUT-UNUSABLE | 0.95 | Panel engine stats include Durbin-Watson, Shapiro and Breusch-Pagan diagnostics and residual plots exist. Dashboard/MCP expose generic residuals and metrics, not the complete grouped diagnostic/influence battery and identification guidance as one usable flow. |
| UC-F01 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.99 | Hierarchy construction and all reconciliation methods are implemented; notebook 26 ran, dashboard `/api/reconcile` and MCP `reconcile_forecasts` expose method selection and coherence checking. |
| UC-F02 | RUNNABLE | PRESENT-BUT-UNUSABLE | PRESENT-BUT-WRONG | PRESENT-BUT-WRONG | 0.99 | `NestedWorkflowFit.reconcile(..., new_data=...)` is runnable and notebook 37 ran. Dashboard reconciliation accepts forecast frames but lacks the deferred fitted-nested OOS product flow. MCP documents `dataset_id` as generating new forecasts but only uses it to build the hierarchy, then reconciles existing `extract_outputs()` (often fitted/in-sample) values. |
| UC-G01 | RUNNABLE | RUNNABLE | PRESENT-BUT-UNUSABLE | PRESENT-BUT-UNUSABLE | 0.97 | `ModelStory`/`StorySet`, test-split summary, units, relationship tables and HTML export ran in notebooks 27/30; dashboard story routes include comparison/export. MCP `generate_model_story` handles one model and basic analyses but has no feature-units, explicit test-split, StorySet comparison, or document-export contract. |
| UC-G02 | RUNNABLE | RUNNABLE | PRESENT-BUT-UNUSABLE | PRESENT-BUT-UNUSABLE | 0.96 | Time-series storytelling notebook 38 ran and dashboard story routes can compare job models. MCP has only the single-model generic story tool, not a multi-candidate time-series narrative report. |
| UC-H01 | RUNNABLE | ABSENT | ABSENT | ABSENT | 0.99 | MLflow autologging/flavor/registry code exists and notebook 28 ran. Repository searches found no MLflow routes in the React backend and no MLflow tool in `py_mcp`. |
| UC-H02 | RUNNABLE | ABSENT | ABSENT | ABSENT | 0.99 | Nested WorkflowSet runs, version comparison, model cards and drift detection are in `py_mlflow`, and notebook 39 ran. Dashboard and MCP expose none of this governance flow. |
| UC-I01 | RUNNABLE | RUNNABLE | ABSENT | ABSENT | 0.99 | `VintageCV`, `WorkflowSet.fit_backtests`, drift/horizon reports exist and notebook 29 ran; dashboard has vintage-backtest routes. MCP `run_backtest` is ordinary rolling-origin `fit_resamples`, not point-in-time vintage/revision backtesting. |
| UC-I02 | RUNNABLE | ABSENT | ABSENT | ABSENT | 0.99 | `BacktestResults.test_model_significance` implements the Diebold-Mariano comparison and notebook 40 ran. No dashboard route or MCP tool references that helper; MCP also lacks vintage backtesting itself. |
| UC-J01 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.98 | `WorkflowSet.compare_conformal`, dashboard method comparison/calibration, and MCP `compare_conformal_workflowset` provide aligned coverage/width comparison; notebook 31 ran. |
| UC-J02 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.98 | Formula combination and leave-one-out helpers feed `from_cross`; dashboard formula builder/routes and MCP `generate_formula_combinations` expose the journey. This is generation/sweep support, not a request to revive removed Formula Search. |
| UC-J03 | EXTRA-BLOCKED | EXTRA-BLOCKED | EXTRA-BLOCKED | EXTRA-BLOCKED | 0.99 | All seven hybrid specs are registered across catalogs, and `lm_gam` ran, but the complete criterion includes Prophet-based hybrids while Prophet is missing from the environment/dashboard image; notebook 35 stopped on that dependency. |
| UC-J04 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.98 | Workflow/WorkflowSet PFI and comparison are implemented, notebook 42 ran, the dashboard has sensitivity views, and MCP exposes run/importance/curves/scenario tools. |
| UC-J05 | RUNNABLE | RUNNABLE | RUNNABLE | RUNNABLE | 0.99 | Per-workflow tuning dictionaries and fixed no-tunable members are implemented; notebook 42 ran. Dashboard multi-model branches now delegate to WorkflowSet tuning, and MCP exposes workflow-set fitting/ranking plus tuning. |

## Distinct capability holes (deduplicated)

1. **Leak-safe nested preprocessing for small groups.** `per_group_prep=True` is not an unconditional guarantee: groups under `min_group_size` reuse a globally prepped recipe. The same semantic hole reaches library, dashboard, and MCP; the dashboard hides the warning.
2. **True OOS nested reconciliation product flow.** The library API exists, but the dashboard does not wire a fitted nested model plus `new_data` end to end. MCP's `dataset_id` documentation overstates behavior: it builds hierarchy metadata but does not produce OOS forecasts before reconciliation.
3. **MLflow operations outside Python.** Experiment autologging, flavor round-trip, registry/version governance, model cards and drift checks have no dashboard or MCP surface.
4. **Vintage semantics in MCP.** MCP's tool called “backtest” is rolling-origin resampling, not `VintageCV`; it cannot represent revisions/as-of knowledge.
5. **Diebold-Mariano promotion evidence outside Python.** The library helper is real, but dashboard and MCP cannot run or display the model-significance comparison.
6. **Sortable high-cardinality panel review.** There is no supported React/MCP equivalent to Trelliscope cognostics; the only notebook relies on an uninstalled external interactive package.
7. **Dashboard random-slope controls.** `panel_reg` can fit random slopes, but `slope_var` is absent from the dashboard model definition, blocking UC-E02/E03.
8. **Saved-result rehydration.** Dashboard/MCP can export results but cannot import the established outputs/coefficients/stats/processed-data bundle as a browsable result without refitting.
9. **MCP reporting breadth.** MCP lacks full grouped/multi-model themed visualization and StorySet-grade narratives with units, test-split control, comparison and export.
10. **Optional-extra packaging for advertised end-to-end journeys.** Prophet, SHAP, Dash, PyTorch RL, and Trelliscope prevent the complete zoo/selector/hybrid/legacy-dashboard journeys in the frozen or deployed environment even though most registrations exist.

## Calibration and counts

- Canonical UCs walked: **39 / 39**
- Dominant `class = ABSENT`: **4** (`UC-H01`, `UC-H02`, `UC-I01`, `UC-I02`)
- Dominant `class = ALREADY-HAVE-UNDERSOLD`: **1** (`UC-A12`)
- Raw surface cells marked `ABSENT`: **12**; raw surface cells marked `ALREADY-HAVE-UNDERSOLD`: **1**
- The strongest false-gap refutation is UC-A12: forward `forecast(horizon=)` is shipped in library, dashboard, and MCP; only the `_md` teaching corpus omits the call.

## Top five real holes

1. Small-group pooled-recipe leakage under `per_group_prep=True`.
2. Missing/misleading OOS nested reconciliation wiring in dashboard/MCP.
3. No MLflow tracking/registry/governance surface in dashboard or MCP.
4. No vintage/revision-aware MCP backtest semantics.
5. No dashboard/MCP Diebold-Mariano model-significance flow.
