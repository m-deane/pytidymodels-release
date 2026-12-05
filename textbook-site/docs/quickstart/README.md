# py-tidymodels Quickstart Guides

> **Paired trees.** `quickstart/` and `textbook/textbook/quickstart/` are kept in sync
> for the twin guides (COMPLETE_*, GETTING_STARTED, and the other shared filenames).
> Streamlit teaching canon is still `textbook/textbook/` (chapters + these guides).
> When a twin drifts, reconcile **both** sides to the live library/dashboard API —
> do not assume either tree is uniformly ahead. Root-only: `REACT_DASHBOARD_GUIDE.md`.
> Textbook-only: `AGENTIC_WORKFLOWS.md`, `AUDIT_RESAMPLES.md`,
> `BOOST_TREE_FILL_SIDE_BY_SIDE.md`, `FEATURE_SELECTION_PLAYBOOK.md`,
> `ITERATIVE_WORKFLOW_SEARCH.md`, `OPTIMISATION_QUICKSTART.md`,
> `REACT_DASHBOARD_STUDIO.md`, `SENSITIVITY_QUICKSTART.md`, `SIGNALS_GUIDE.md`.

These guides provide focused documentation for all major features of py-tidymodels. For the full project overview and architecture details, see the [main README](https://github.com/m-deane/py-tidymodels2/blob/main/README.md) and [CLAUDE.md](https://github.com/m-deane/py-tidymodels2/blob/main/CLAUDE.md).

## Guide Index

| # | Guide | Description | Prerequisites |
|---|-------|-------------|---------------|
| 1 | [GETTING_STARTED_GUIDE.md](./GETTING_STARTED_GUIDE.md) | Installation, first model in 5 lines, core concepts, basic workflow examples | None (start here) |
| 2 | [DATA_PREPROCESSING_GUIDE.md](./DATA_PREPROCESSING_GUIDE.md) | Feature engineering with recipes, formula engine internals, Blueprint system | Guide 1 |
| 3 | [RESAMPLING_GUIDE.md](./RESAMPLING_GUIDE.md) | Train/test splits, k-fold CV, time series CV, group-aware CV | Guide 1 |
| 4 | [COMPLETE_MODEL_REFERENCE.md](./COMPLETE_MODEL_REFERENCE.md) | 78 model spec files (77 active + deprecated `sarimax_reg`). Default import registers 99 engines and 76 model types; `import py_bayes` adds four more engines (`linear_reg` `pymc` and `pymc_hierarchical`, `poisson_bayes`, `logistic_bayes`), giving 103 engines and 78 model types (counted from `ENGINE_REGISTRY` before and after the import) | Guide 1 |
| 5 | [COMPLETE_RECIPE_REFERENCE.md](./COMPLETE_RECIPE_REFERENCE.md) | 184 `Recipe.step_*` methods: imputation, encoding, normalization, time series (incl. `step_temporal_resample`), financial, selection | Guide 2 |
| 6 | [COMPLETE_WORKFLOW_REFERENCE.md](./COMPLETE_WORKFLOW_REFERENCE.md) | Workflow composition (formula + recipe + model), fit/predict/forecast, conformal intervals, where sensitivity fits | Guides 1-2 |
| 7 | [COMPLETE_TUNING_REFERENCE.md](./COMPLETE_TUNING_REFERENCE.md) | 8 tuning methods: grid, random, resamples, racing ANOVA, racing BT, simulated annealing, Bayesian, genetic | Guides 3, 6 |
| 8 | [COMPLETE_WORKFLOWSET_REFERENCE.md](./COMPLETE_WORKFLOWSET_REFERENCE.md) | Multi-model comparison, formula generation, recipe grids, parallel evaluation | Guides 6-7 |
| 8b | [ITERATIVE_WORKFLOW_SEARCH.md](./ITERATIVE_WORKFLOW_SEARCH.md) | Multi-round formula / WorkflowSet search with `iterative_search` (library and MCP only: the dashboard has no Formula search panel) | Guides 7-8 |
| 8c | [REACT_DASHBOARD_STUDIO.md](./REACT_DASHBOARD_STUDIO.md) | Spatial Hub (default `/`): 17 stations in four bands (Workflow, Explore, Models, Analyze). The leaderboard is inside Compare. Classic `/workflow/*` is opt-in | Guides 1, 8b |
| 8d | [REACT_DASHBOARD_GUIDE.md](https://github.com/m-deane/py-tidymodels2/blob/main/quickstart/REACT_DASHBOARD_GUIDE.md) (root tree) | Operator first-session walkthrough for Spatial Hub. Station table matches 8c (17 stations; leaderboard inside Compare) | Guides 1, 8c |
| 9 | [FORECASTING_GROUPED_ANALYSIS.md](./FORECASTING_GROUPED_ANALYSIS.md) | Panel time series: per-group models, global models, nested CV, WorkflowSet comparison | Guides 4, 6 |
| 10 | [COMPLETE_PANEL_GROUPED_GUIDE.md](./COMPLETE_PANEL_GROUPED_GUIDE.md) | Panel/grouped modeling deep dive: panel_reg, fixed/random effects, reconciliation | Guides 4, 6 |
| 11 | [TIME_SERIES_RECIPE_CONFIGURATION_GUIDE.md](./TIME_SERIES_RECIPE_CONFIGURATION_GUIDE.md) | Time series feature engineering: lag, diff, rolling, fourier, financial indicators, regime detection | Guide 5 |
| 12 | [GENETIC_ALGORITHM_FEATURE_SELECTION_GUIDE.md](./GENETIC_ALGORITHM_FEATURE_SELECTION_GUIDE.md) | Evolutionary feature selection: single/multi-objective NSGA-II, constraints, ensemble modes | Guide 5 |
| 12b | [FEATURE_SELECTION_PLAYBOOK.md](./FEATURE_SELECTION_PLAYBOOK.md) | When-to-use ladder, Hub Filtering/Screening/Genetic templates, RL-GA / SGL | Guides 5, 12; Chapter 68 |
| 12c | [AGENTIC_WORKFLOWS.md](./AGENTIC_WORKFLOWS.md) | Search (`iterative_search`), MCP host, plus a scheduled check you wire yourself | Guides 8b, 8c, 18; Chapter 89 |
| 13 | [MLFLOW_INTEGRATION_QUICK_START.md](./MLFLOW_INTEGRATION_QUICK_START.md) | Experiment tracking, model registry, deployment, production monitoring | Guides 6-7; `pip install mlflow` |
| 14 | [TROUBLESHOOTING_GUIDE.md](./TROUBLESHOOTING_GUIDE.md) | Common errors and solutions: formula issues, mapie 1.2 migration, parallel processing, sarimax_reg deprecation | Any guide |
| 15 | [MODEL_STORYTELLING_GUIDE.md](./MODEL_STORYTELLING_GUIDE.md) | Stakeholder-friendly model explanations: executive summaries, feature narratives, causal classification, StorySet comparison | Guides 1, 6 |
| 16 | [REFERENCE_DOCUMENTATION_SUMMARY.md](./REFERENCE_DOCUMENTATION_SUMMARY.md) | Master index of all documentation with cross-references and use-case pathways | None (navigation aid) |
| 17 | [LM_GAM_GUIDE.md](./LM_GAM_GUIDE.md) | lm_gam hybrid model: linear stage + GAM residual correction, parameter tuning, output interpretation | Guide 4; `pip install pygam` |
| 18 | [MCP_SERVER_GUIDE.md](./MCP_SERVER_GUIDE.md) | py-mcp: 112 `@mcp.tool` decorators plus `optimize_inputs` and `list_optimize_engines` (114 tools, 20 modules) | `pip install fastmcp` |
| 21 | [INTERPRET_QUICKSTART.md](./INTERPRET_QUICKSTART.md) | `partial_effects` on two scales, and a binary tree whose SHAP values keep their sign | `pip install -e ".[interpret]"` |
| 22 | [POINT_IN_TIME_BACKTEST_QUICKSTART.md](./POINT_IN_TIME_BACKTEST_QUICKSTART.md) | `audit_point_in_time` on one vintage fold, and `compute_horizon_metrics(by_vintage=True)` | Guide 6 |
| 23 | [SKILLS_AI_QUICKSTART.md](./SKILLS_AI_QUICKSTART.md) | In-repo `list_items`, three hooks, 20 eval cases | None |
| 19 | [OPTIMISATION_QUICKSTART.md](./OPTIMISATION_QUICKSTART.md) | `optimize_inputs` on a fitted workflow: bounds, one linear constraint, `tidy` / `glance`. Does not refit | Guide 6 |
| 20 | [SENSITIVITY_QUICKSTART.md](./SENSITIVITY_QUICKSTART.md) | `WorkflowFit.sensitivity(method="pfi")`: rank, importance, `importance_std` | Guide 6 |

## Suggested Learning Path

**Beginners:** 1 -> 2 -> 3 -> 4 -> 6 -> 7

**Time series focus:** 1 -> 4 -> 6 -> 9 -> 11 -> 10

**Feature engineering focus:** 1 -> 2 -> 5 -> 11 -> 12 -> 12b

**Production deployment:** 6 -> 7 -> 8 -> 13

**Stakeholder communication:** 1 -> 6 -> 8 -> 15

**LLM / agentic integration (py-mcp):** 18 then 12c (then 1-17 as reference)

**Interactive dashboard (no-code):** 1 -> 8c (Spatial Hub at `/`; Classic `/workflow/*` is opt-in)

**Decisions on a fitted model:** 6 -> 19 -> 20

## Teaching figures

Original Wave C / #184-palette diagrams live in
[`../images/quickstart/`](../images/quickstart/). They are **not** invented
Studio screenshots. Spatial Hub is the default shell.

| Guide | Figures |
|-------|---------|
| Getting Started | setup → Hub, first-model flow, four objects, beginner pitfalls, first session |
| Studio + Hub walkthrough | Hub vs Classic, first session, 17-station map, auth bind |
| Optimisation / Sensitivity | frozen fit → bounds → predict → tidy; shuffle → score → rank |
| Troubleshooting | diagnostic flow, error neighborhoods |
| Data preprocessing | holdout scale vs `prep`/`bake`; selector policy |
| Recipe / Model / Tuning / WorkflowSet references | categories, dual-path catalog, eight methods, `from_cross` |
| Resampling / TS recipes | rolling `time_series_cv`; lag → rolling → Fourier → `naomit` |
| Forecasting + Panel | nested vs global; `forecast(horizon=)`; skip vs pooled fallback |
| Workflow / Iterative search / MCP | compose; shortlist rounds; load → profile → fit |
| GA / MLflow / Story / lm_gam | NSGA-II; tracking loop; ModelStory; two-stage hybrid |
| Reference index | setup → Hub (same figure as Getting Started) |

Regenerate: `python textbook/scripts/generate_quickstart_figures.py` (30 PNGs).

## Optional Dependencies

Some guides reference features that require optional packages:

| Package | Install | Used by |
|---------|---------|---------|
| mlflow | `pip install mlflow` | Guide 13 (MLflow integration) |
| pymc, arviz | `pip install pymc arviz` | Guide 4 (Bayesian models) |
| shap | `pip install shap` | Guides 5, 15 (SHAP-based selection steps, model storytelling) |
| statsforecast | `pip install statsforecast` | Guide 4 (TBATS, Theta, Croston models) |
| ruptures | `pip install ruptures` | Guide 11 (regime/changepoint detection) |
| pygam | `pip install pygam` | Guide 17 (lm_gam hybrid model), Guide 4 (gen_additive_mod) |
| fastmcp | `pip install fastmcp` | Guide 18 (MCP server) |
