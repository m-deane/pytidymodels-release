# Tidy Modeling with Python

**A practical guide to machine learning and forecasting with py-tidymodels**

This textbook is a Python adaptation of *Tidy Modeling with R* (Kuhn & Silge, tmwr.org) for the py-tidymodels ecosystem. The early parts follow a split, a recipe, a fit, a resample, and a comparison. From Part V the chapters are time series, panels, signals, optimisation, sensitivity, and the tools around a fitted model.

![The modeling story as a 7-beat teaching sequence: Hook, Problem, Shift, System, Tune, Forecast, Proof — Recipe then Workflow then Tune then Forecast](images/visual_pipeline_carousel.png)

The Visual Atlas page collects these figures and the vault layout credits. Wave C opened chapters 34–41 with architecture cards. This visual upgrade adds teaching plots and titled code fences across early, middle, and late chapters — still one idea per figure, still no fake product screenshots.

The sidebar and this table of contents use the same part order. New resampling, metric, workflow, recipe, tuning, stack, and forecast APIs are indexed on [Parity API homes](parity-homes.md), each with the chapter section that holds its example.

## Modelling arcs

One path runs from the recipe through resampling, tuning, a workflow set, an ensemble, a stack, and a purged panel split. Each chapter below is the place that step is taught.

[Feature engineering with recipes](chapters/08-feature-engineering-with-recipes.md) builds the columns the model will see. Lags, rolling windows, and imputation live here, on the predictors, before a fit.

[Resampling for evaluating performance](chapters/10-resampling-for-evaluating-performance.md) spends the rows. Time-ordered folds and a single train or test split are both in this chapter.

[Comparing models with resampling](chapters/11-comparing-models-with-resampling.md) scores several workflows on the same resamples, so the ranking is not one lucky split.

[Model tuning and overfitting](chapters/12-model-tuning-and-overfitting.md) searches the hyperparameters inside one workflow and shows how that search can overfit the resamples it was scored on.

[Ensembles of models](chapters/20-ensembles-of-models.md) puts the candidates in one place. A workflow set is the comparison. A simple ensemble averages the members.

[Stacking with out-of-fold predictions](chapters/70-stacking-out-of-fold.md) learns the combination from predictions that did not train the member that produced them.

[Purged and combinatorial CV](chapters/91-purged-and-combinatorial-cv.md) is the panel ending of the same arc. Purge and embargo cover the label horizon, and the audit reports a gap that is too short.

---

## Download the book

Read offline or on an e-reader (reMarkable, Kindle-compatible EPUB readers, tablets):

- [Download PDF](ebook/py-tidymodels-textbook.pdf) — complete textbook, 1,570 pages, 52 MB
- [Download EPUB](ebook/py-tidymodels-textbook.epub) — reflowable edition, 32 MB

Both files are built from the chapters on this site as of the last textbook refresh.

---

## Table of Contents

The sidebar uses this order. Chapter files keep their numbers. The reasons are in [Structure decisions, December 2026](reviews/2026-12-structure-decisions.md).

### Part I. Foundations and data

| # | Chapter |
|---|---------|
| 1 | [Software for Modeling](chapters/01-software-for-modeling.md) |
| 2 | [A Python Data Science Primer](chapters/02-a-python-data-science-primer.md) |
| 3 | [Review of Python Modeling Fundamentals](chapters/03-review-of-python-modeling-fundamentals.md) |
| 4 | [The Ames Housing Data](chapters/04-the-ames-housing-data.md) |
| 5 | [Spending Our Data](chapters/05-spending-our-data.md) |

### Part II. Building a model

| # | Chapter |
|---|---------|
| 6 | [Fitting Models with Parsnip](chapters/06-fitting-models-with-parsnip.md) |
| 46 | [Classification with parsnip and yardstick](chapters/46-classification-workflows.md) |
| 7 | [A Model Workflow](chapters/07-a-model-workflow.md) |
| 8 | [Feature Engineering with Recipes](chapters/08-feature-engineering-with-recipes.md) |
| 17 | [Encoding Categorical Data](chapters/17-encoding-categorical-data.md) |
| 98 | [Likelihood encodings, sparse PCA and UMAP](chapters/98-likelihood-encodings-and-embeddings.md) |
| 16 | [Dimensionality Reduction](chapters/16-dimensionality-reduction.md) |

### Part III. Judging, resampling and tuning

| # | Chapter |
|---|---------|
| 9 | [Judging Model Effectiveness](chapters/09-judging-model-effectiveness.md) |
| 79 | [Curves for judging a regression](chapters/79-curves-for-judging-a-regression.md) |
| 85 | [Diagnostic plots and residual tests](chapters/85-diagnostic-plots-and-residual-tests.md) |
| 95 | [WAPE, Gini, calibration and shared residuals](chapters/95-wape-gini-calibration-and-shared-residuals.md) |
| 101 | [Calibrators, the Diebold-Mariano test and metrics you cannot rank by](chapters/101-calibrators-forecast-comparison-and-unrankable-metrics.md) |
| 10 | [Resampling for Evaluating Performance](chapters/10-resampling-for-evaluating-performance.md) |
| 11 | [Comparing Models with Resampling](chapters/11-comparing-models-with-resampling.md) |
| 12 | [Model Tuning and Overfitting](chapters/12-model-tuning-and-overfitting.md) |
| 13 | [Grid Search](chapters/13-grid-search.md) |
| 14 | [Iterative Search](chapters/14-iterative-search.md) |
| 94 | [Tuning controls and selection steps](chapters/94-tuning-controls-and-selection-steps.md) |
| 15 | [Screening Many Models](chapters/15-screening-many-models.md) |
| 82 | [Nested cross-validation](chapters/82-nested-cross-validation.md) |
| 102 | [Nested tuning with the genetic, racing and annealing tuners](chapters/102-nested-tuning-with-every-tuner.md) |
| 83 | [Predicting sub-models with multi_predict](chapters/83-predicting-sub-models-with-multi-predict.md) |
| 91 | [Purged, combinatorial and walk-forward resampling for panels](chapters/91-purged-and-combinatorial-cv.md) |

### Part IV. Uncertainty and combining forecasts

| # | Chapter |
|---|---------|
| 19 | [When Should You Trust Predictions?](chapters/19-when-should-you-trust-predictions.md) |
| 45 | [Quantile Intervals vs Conformal Prediction](chapters/45-quantile-vs-conformal.md) |
| 39 | [Panel Recipe Guards and Interval Metrics](chapters/39-panel-guards-and-interval-metrics.md) |
| 43 | [The Hybrid Residual-Correction Family](chapters/43-hybrid-residual-correction.md) |
| 38 | [Residual Boosting and Multi-Objective Ranking](chapters/38-residual-boosting-and-ranking.md) |
| 49 | [Evaluating a Forecast by the Decision It Drives](chapters/49-evaluating-by-the-decision.md) |

### Part V. Time series, panels and hierarchy

| # | Chapter |
|---|---------|
| 21 | [Time Series Forecasting](chapters/21-time-series-forecasting.md) |
| 103 | [One recursive forecaster for many series, and causal one-step volatility](chapters/103-multi-series-recursion-and-causal-volatility.md) |
| 40 | [Special Time Series and Sparse Models](chapters/40-special-ts-and-sparse-models.md) |
| 22 | [Bayesian Modeling](chapters/22-bayesian-modeling.md) |
| 41 | [Time-Varying Regression and Sequential Bayes Update](chapters/41-dynamic-reg-and-online-bayes.md) |
| 24 | [Panel Data and Nested Modeling](chapters/24-panel-data-and-nested-modeling.md) |
| 23 | [Hierarchical Reconciliation](chapters/23-hierarchical-reconciliation.md) |
| 28 | [Vintage Backtesting](chapters/28-vintage-backtesting.md) |
| 93 | [Point-in-time backtests: unpublished predictors, fills and panel guards](chapters/93-point-in-time-backtests.md) |
| 31 | [Financial Time Series Analysis](chapters/31-financial-time-series-analysis.md) |
| 80 | [Volatility and cross-commodity correlation](chapters/80-volatility-and-cross-commodity-correlation.md) |

### Part VI. Explaining and causality

| # | Chapter |
|---|---------|
| 18 | [Explaining Models and Predictions](chapters/18-explaining-models-and-predictions.md) |
| 81 | [Rule models and readable rules](chapters/81-rule-models-and-readable-rules.md) |
| 26 | [Causal Inference](chapters/26-causal-inference.md) |

### Part VII. Feature selection

| # | Chapter |
|---|---------|
| 47 | [Feature Selection Playbook](chapters/47-feature-selection-playbook.md) |
| 25 | [Advanced Feature Selection](chapters/25-advanced-feature-selection.md) |
| 33 | [Genetic Algorithm Feature Selection](chapters/33-genetic-algorithm-feature-selection.md) |
| 86 | [Filter scores, retained predictors and supervised-step safety](chapters/86-filter-scores-and-supervised-step-safety.md) |

### Part VIII. Operating the stack

| # | Chapter |
|---|---------|
| 32 | [Production Workflows](chapters/32-production-workflows.md) |
| 30 | [Interactive Visualizations and Dashboards](chapters/30-interactive-visualizations-and-dashboards.md) |
| 104 | [Model cards, monitoring data and the overlap plot](chapters/104-model-cards-monitoring-data-and-overlap.md) |
| 29 | [Experiment Tracking with MLflow](chapters/29-experiment-tracking-with-mlflow.md) |
| 44 | [Driving the Stack from an MCP Host](chapters/44-mcp-for-modelers.md) |
| 42 | [Approval gates: what exists](chapters/42-approve-gated-operator-sessions.md) |
| 48 | [Agentic Workflows](chapters/48-agentic-workflows.md) |

### Part IX. Reference

| # | Chapter |
|---|---------|
| 35 | [The Recipe Step Reference In Depth](chapters/35-recipe-steps-in-depth.md) |
| 36 | [The Model Catalog In Depth](chapters/36-the-model-catalog-in-depth.md) |
| 37 | [Submodule Deep Dives](chapters/37-submodule-deep-dives.md) |
| 96 | [Using the py-tidymodels skills](chapters/96-using-the-skills.md) |
| 105 | [What the skills can do, and when to use them](chapters/105-what-the-skills-can-do.md) |
| 97 | [How the skills are built and verified](chapters/97-how-the-skills-are-built-and-verified.md) |
| 90 | [The py-tidymodels skills repository](chapters/90-pytidymodels-skills-standalone.md) |

### Part X. Signals

| # | Chapter |
|---|---------|
| 51 | [Signals: Core Concepts](chapters/51-signals-core-concepts.md) |
| 52 | [Assessing Signals: Timing and Vintage](chapters/52-signal-assessment-timing-and-vintage.md) |
| 53 | [Commodity Signals: Refinery Margins and Natural Gas](chapters/53-commodity-signals-refinery-and-gas.md) |
| 54 | [Commodity Signals: Corn, Copper and the PSV-TTF Spread](chapters/54-commodity-signals-grains-metals-and-spreads.md) |
| 55 | [Bayesian Convergence Probability and Panel Operations](chapters/55-bayesian-convergence-and-panel-operations.md) |
| 76 | [Signals from a workflow](chapters/76-signals-from-a-workflow.md) |
| 77 | [Pictures of a signal panel](chapters/77-signals-plots-and-plot-config.md) |
| 78 | [Carry, half-life and overlapping horizons](chapters/78-signals-carry-half-life-and-inference.md) |
| 92 | [Cross-Sectional Ranks, Rank IC and Strategy-Return Metrics](chapters/92-ranking-signals-and-scoring-strategies.md) |
| 100 | [Simulating trades from a signal panel](chapters/100-simulating-trades-from-signals.md) |

### Part XI. Prescriptive optimisation

| # | Chapter |
|---|---------|
| 50 | [Choosing inputs for a fitted model](chapters/50-prescriptive-optimisation.md) |
| 56 | [Integer, categorical and fixed inputs](chapters/56-optimisation-input-types.md) |
| 57 | [Linear and callable constraints](chapters/57-optimisation-constraints.md) |
| 58 | [Exact solvers and search](chapters/58-optimisation-exact-vs-search.md) |
| 107 | [What kind of surface the fit has](chapters/107-surface-kind-trees-and-gams.md) |
| 106 | [Choosing slsqp, tree_milp, optuna or cma](chapters/106-choosing-a-solver.md) |
| 59 | [Expected signs and sign checks](chapters/59-optimisation-expected-signs.md) |
| 60 | [Per-refinery decisions with nested fits](chapters/60-optimisation-nested-groups.md) |
| 61 | [Margin against sulphur with desirability](chapters/61-optimisation-desirability.md) |
| 62 | [Refusals, extrapolation and what an optimum means](chapters/62-optimisation-refusals-and-limits.md) |
| 108 | [Reading an optimise result](chapters/108-reading-an-optimise-result.md) |
| 84 | [Planning a decision path over a horizon and sharing a budget](chapters/84-optimising-a-decision-path.md) |
| 87 | [Planning a refinery over a horizon](chapters/87-optimising-a-refinery-over-a-horizon.md) |
| 88 | [Gas pipeline location spreads](chapters/88-gas-pipeline-location-spreads.md) |
| 89 | [Gas storage injection and withdrawal](chapters/89-gas-storage-injection-and-withdrawal.md) |
| 99 | [Building an optimisation step by step with opt_spec](chapters/99-the-opt-spec-verb-api.md) |
| 109 | [Guards on the opt_spec grammar](chapters/109-opt-spec-guards.md) |
| 111 | [Which entry point to call](chapters/111-which-optimise-entry-point.md) |
| 110 | [Optimisation tools on the MCP server](chapters/110-mcp-optimisation-tools.md) |

### Part XII. Sensitivity analysis

| # | Chapter |
|---|---------|
| 34 | [Sensitivity analysis: how a fitted model responds to its inputs](chapters/34-sensitivity-analysis.md) |
| 112 | [Which question, which method](chapters/112-sensitivity-which-method.md) |
| 63 | [Effect curves: partial dependence, ICE and ALE](chapters/63-sensitivity-effect-curves.md) |
| 64 | [Shocks, tornadoes and elasticities](chapters/64-sensitivity-shocks-and-scenarios.md) |
| 65 | [Screening every input with Morris elementary effects](chapters/65-sensitivity-morris-screening.md) |
| 66 | [Finding interactions: 2-D PDP, 2-D ALE and the H-statistic](chapters/66-sensitivity-interactions.md) |
| 67 | [How much to trust an importance ranking](chapters/67-sensitivity-stability.md) |
| 68 | [Comparing sensitivity across models, workflow sets and groups](chapters/68-sensitivity-comparing-models.md) |
| 69 | [Recipes, time series and the limits of sensitivity](chapters/69-sensitivity-recipes-time-series-limits.md) |
| 113 | [Reading the caveat list](chapters/113-sensitivity-reading-caveats.md) |
| 114 | [Sensitivity on the fits a backtest kept](chapters/114-sensitivity-backtest-stored-fits.md) |
| 115 | [Permutation importance on a survival model](chapters/115-sensitivity-survival.md) |
| 116 | [Stories, the dashboard, and the MCP tools](chapters/116-sensitivity-story-dashboard-mcp.md) |
| 117 | [One winter stock draw](chapters/117-sensitivity-winter-plan.md) |

### Part XIII. Ensembles and model storytelling

| # | Chapter |
|---|---------|
| 20 | [Ensembles of models](chapters/20-ensembles-of-models.md) |
| 70 | [Stacking with out-of-fold predictions](chapters/70-stacking-out-of-fold.md) |
| 71 | [Blending, uncertainty and when a stack loses](chapters/71-stack-uncertainty-and-limits.md) |
| 27 | [Model storytelling and reporting](chapters/27-model-storytelling-and-reporting.md) |
| 72 | [Importance and relationships for stakeholders](chapters/72-story-importance-relationships.md) |
| 73 | [Diagnostics, counterfactuals and time-varying stories](chapters/73-story-diagnostics-counterfactuals.md) |
| 74 | [Comparing models with StorySet and variable reports](chapters/74-storyset-variable-reports.md) |
| 75 | [Reports and narrative safety](chapters/75-story-reports-narrative-safety.md) |

**Chapter 24** covers `fit_nested()` / `fit_global()`, the `panel_reg()` fixed/random effects model, and per-group prediction, evaluation, and forecasting via `NestedWorkflowFit`.

**Chapter 25** covers the full feature selection toolkit: VIF, p-value, SHAP, permutation, Boruta, RFE, PCMCI, VARLiNGAM, Granger causality, NSGA-II genetic algorithms, and ensemble selection methods.

**Chapter 26** covers `causal_forest()` via econml, meta-learners (T/S/X/R-Learner) in `py_causal`, diagnostics (`balance_check` / `overlap_check` / `estimate_cate`), and the React Causal Studio tab that calls the same helpers.

**Chapter 27** covers `py_story`: `ModelStory` / `StorySet` for unified importance analysis, narrative generation, and HTML / PDF / PPTX report export.

**Chapter 28** covers `py_backtest`: point-in-time cross-validation with `VintageCV`, `BacktestResults`, `WorkflowSet.fit_backtests` / `fit_backtests_grouped` (panel vintage rebuild), `final_revision_metrics`, and 11 visualization functions for drift detection and horizon analysis.

**Chapter 29** covers `py_mlflow`: custom flavor serialization, model registry lifecycle, `ModelCard` generation, and production drift monitoring.

**Chapter 30** covers the 17 `py_visualize` plotting functions plus `profile_panel()`, the Dash dashboard system, and the React Tidymodels Studio. **Spatial Hub (`/`)** is the default shell; §30.13 is the first-session walkthrough (SQL ingest, Server EDA, What-If, Monitoring). Classic `/workflow/*` is opt-in. See also [REACT_DASHBOARD_STUDIO.md](quickstart/REACT_DASHBOARD_STUDIO.md).

**Chapter 31** covers the financial recipe steps: `step_oscillators()` (MACD, RSI), `step_volatility()` (ATR, Bollinger), `step_trend()` (SMA, EMA, ADX), `step_risk()`, and `step_detect_regime()`, including multi-asset panel workflows.

**Chapter 32** consolidates production patterns: parallel processing via `n_jobs`, NaN target handling in py-rsample, formula and recipe grid generation, data leakage prevention, conformal prediction at scale, and Blueprint serialization.

**Chapter 33** is a deep dive into `step_select_genetic_algorithm`: GA operators (4 selection methods, 3 crossover operators, adaptive mutation), 5 statistical constraints as soft penalties, NSGA-II multi-objective optimization with Pareto front and knee-point selection, ensemble mode for robust selection, warm-start strategies, feature costs, and practical hyperparameter guidelines.

**Chapter 34** covers `py_sensitivity`: PFI / PDP / ICE / ALE / OAT / tornado / elasticity / scenario / Morris sensitivity methods, and the `WorkflowFit.sensitivity()` / `WorkflowSet.sensitivity()` / `compare_sensitivity()` API.

**Chapter 35** is the in-depth reference for all 169 recipe step methods across all 12 real step categories, including `step_temporal_resample` and full Tier-1 treatment of every feature selection step (Phase 1 traditional/statistical, Phase 2/3 named algorithms, Causal Selection, and TS-selection) — mechanism, argument-by-argument breakdown, a real executed worked example, and at least one pitfall per step.

**Chapter 36** is the in-depth reference for all 65 model specs (64 active + deprecated `sarimax_reg`) across every registered engine — including Discriminant, Survival, ADAM, and N-HiTS from #209.

**Chapter 37** is a package-level deep dive into every one of the 20 `py_*` submodules: what problem each solves, its most important public classes/functions, and how it composes with the rest of the stack.

**Chapter 38** is the teaching walkthrough for `get_group_residuals()` / `fit_residuals()`, the current `min_group_size` *skip* (not the old pooled-recipe leak), `time_series_global_cv()`, and `desirability()` / `pareto()`. Companion: `_md/45-nested-residuals-and-ranking.ipynb`.

**Chapter 39** teaches `step_hampel` / `step_cumcount_sign` / `step_impute_locf`, `RSplit.describe()`, `FoldContext`, and `interval_coverage` / `interval_width` / `winkler_score`. Companion: `_md/46-panel-guards-and-interval-metrics.ipynb`.

**Chapter 40** teaches `window_reg`, `croston_reg`, `tbats_reg`, `varmax_reg` (`y1 + y2 ~ date`), and `rule_fit().set_mode("regression")`. Companion: `_md/47-special-ts-and-sparse-models.ipynb`.

**Chapter 41** teaches `dynamic_reg` (`coef_trace`, frozen-state forecast) and `ModelFit.update()` on the four PyMC engines, plus the observed `NotImplementedError` holes. Companion: `_md/48-dynamic-reg-and-online-bayes.ipynb`. Causal metalearners remain Chapter 26 (companion `_md/49-causal-learners.ipynb`).

**Chapter 42** records that `OperatorSession` / `Proposal` and `/api/operator/*` no longer exist, and teaches what does: MCP tool annotations (the host's approval prompt), `plan_resamples`, and `IterationState` search memory (Chapter 14).

**Chapter 43** teaches the residual-correction family beyond ARIMA/Prophet boost: `lm_boost`, `ets_boost`, `stl_boost`, `gam_boost`, `lm_gam` (QuickStart [LM_GAM_GUIDE](quickstart/LM_GAM_GUIDE.md)), and why `hybrid_model()` is the wrong tool for raw-path TS pairs.

**Chapter 44** is the MCP teaching home: 102 `@mcp.tool`s across 18 modules, the stateful load → profile → fit → evaluate chain, leakage-audited split planning (`plan_resamples`), causal estimates with assumption checks, dataset snapshots, and one governance tool (`run_vintage_backtest`).

**Chapter 45** is the quantile-vs-conformal decision lesson: `boost_tree(quantiles=)`, `quantile_reg`, pinball vs coverage/Winkler, and when to wrap a point model instead of fitting a percentile.

**Chapter 46** (listed under Part II) is the classification teaching path: specs that actually classify, `type="class"` / `type="prob"`, and live yardstick names.

**Chapter 47** is the feature-selection **playbook**: what a select step is, the cheap→expensive ladder, when to use lasso / SGL / RL-GA / knockoff / Hub Filtering·Screening·Genetic templates. Chapter 25 remains the method catalog.

**Chapter 48** is the agentic **map**: `iterative_search` + MCP host + a scheduled residual check you wire yourself — how they nest, when a one-shot `fit()` is enough, and which Spatial Hub stations fire each loop.

**Chapter 49** scores a forecast by the cost of the decision it drives.

**Chapter 50** searches decision inputs on a fitted workflow. A horizon path (`optimize_path`, roll-forward, the forecast scorer, shared budgets, horizon desirability, and the MCP optimize tool) is the section [A path of decisions](chapters/50-prescriptive-optimisation.md#a-path-of-decisions). Part XI then reads input types, constraints, solvers, signs, nested groups, desirability, limits, the horizon, the refinery case, `opt_spec`, and the entry-point cookbook. The map is [Structure decisions, December 2026](reviews/2026-12-structure-decisions.md).

**Chapters 51–55** are the signals sequence: core concepts, timing and vintage, then commodity panels.

**Part XII** starts at Chapter 34, then the method map (Chapter 112), then Chapters 63–69, then caveats, stored backtest fits, survival, the story tools, and one winter stock draw (Chapters 113–117).

The tables above match the sidebar in `textbook/mkdocs.yml` and `textbook-site/mkdocs.yml`. [Parity API homes](parity-homes.md) is the index of the newer calls inside those chapters.

---

## Companion Notebooks

21 interactive Jupyter notebooks in [`notebooks/`](notebooks/) accompany chapters 1–21. Each notebook contains executable code matching the chapter examples.

---

## Related Resources

- **[Visual Atlas](visual-atlas.md)** — Wave C figure map, composition rules, and vault layout credits
- **[Chapter Assets](CHAPTER_ASSETS.md)** — Index of original diagrams and copied vault shots
- **[Gap Analysis](gap_analysis.md)** — Detailed comparison of py-tidymodels vs. R tidymodels parity (~65% overall), package-by-package
- **[Parity API homes](parity-homes.md)** — Where `sliding_*`, `weighted_interval_score`, `bound_prediction`, `glance` / `augment`, `last_fit`, `ForecastTable`, `step_arrange`, `step_corr`, validation splits, `finalize_model` / `fit_best`, `internal_calibration_split`, `fit_members`, `chronos_reg`, and horizon optimisation are taught
- **[Subject-matter gaps](subject-matter-gaps.md)** — What the live library can do that chapters 01–48 do not adequately teach (G1–G4 plus G5: feature-selection playbook ch 47, agentic workflows ch 48)
- **[Review Report](review_report.md)** — Code correctness review of chapters 1–23 (17 fixes applied)
- **[Extras Review Report](review_report_extras.md)** — Review notes for chapters 24–32
- **[Quickstart Guides](quickstart/README.md)** — task guides that sit beside the chapters
- **[Notebooks](notebooks/)** — the chapter notebooks
- **[CLAUDE.md](https://github.com/m-deane/py-tidymodels2/blob/main/CLAUDE.md)** — Authoritative API reference (parameter names, conventions)

---

## Package Map

| Package | Purpose | Key Entry Points |
|---------|---------|------------------|
| `py_hardhat` | Formula parsing, model matrices | `mold()`, `forge()`, `Blueprint` |
| `py_parsnip` | Unified model interface (65 model specs) | `linear_reg()`, `boost_tree()`, `arima_reg()`, ... |
| `py_rsample` | Data splitting and CV | `initial_time_split()`, `initial_validation_time_split()`, `sliding_period()`, `time_series_cv()`, `vfold_cv()` |
| `py_workflows` | Pipeline composition | `workflow()`, `.add_formula()`, `.add_recipe()`, `.add_model()`, `.fit()` |
| `py_recipes` | Feature engineering (169 step methods) | `recipe()`, `.step_lag()`, `.step_temporal_resample()`, `.step_normalize()`, `.step_dummy()`, ... |
| `py_yardstick` | Model metrics | `rmse()`, `mae()`, `r_squared()`, `weighted_interval_score()`, `metric_set()` |
| `py_tune` | Hyperparameter tuning (8 methods) | `tune_grid()`, `last_fit()`, `finalize_model()`, `fit_best()`, `fit_resamples()` |
| `py_workflowsets` | Multi-model comparison | `WorkflowSet.from_cross()`, `.fit_resamples()`, `.rank_results()` |
| `py_bayes` | Bayesian inference (PyMC) | `linear_reg(engine="pymc")`, `poisson_bayes()`, `logistic_bayes()` |
| `py_interpret` | SHAP explanations | `wf_fit.explain()`, `wf_fit.explain_plot()` |
| `py_backtest` | Vintage backtesting | `VintageCV`, `BacktestResults` |
| `py_mlflow` | Experiment tracking | `save_model()`, `load_model()`, `ModelCard` |
| `py_visualize` | Interactive plots (Plotly) | `plot_forecast()`, `plot_residuals()`, `create_dashboard()` |
| `py_stacks` | Model ensembling | `stacks()`, `.add_candidates()`, `.blend_predictions()`, `.fit_members()` |
| `py_optimize` | Decisions on a fitted model | `optimize_inputs()`, `optimize_path()`, `optimize_shared()`, `optimize_desirability()` |
| `py_story` | Model storytelling | `ModelStory`, `StorySet` |
| `py_reconcile` | Hierarchical reconciliation | `HierarchySpec`, `reconcile()`, `BottomUp`, `MinTrace` |
| `py_causal` | Causal inference | `causal_forest()` |

---

## API Quick Reference

```python
import pandas as pd

data = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=80, freq="D"),
    "x": range(80),
    "y": [float(i) + (i % 5) * 0.15 for i in range(80)],
})

# Split
from py_rsample.initial_split import initial_time_split
split = initial_time_split(data, prop=0.8, date_column="date")
train, test = split.training(), split.testing()

# Recipe
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors
rec = (
    recipe(train, "y ~ .")
    .step_lag(["y"], lags=[1, 7, 14])          # lags= is a list
    .step_rolling(["y"], window=7, stats=["mean"])  # stats= (not statistic=)
    .step_ewm(["y"], span=10, statistics=["mean"])  # statistics= for ewm
    .step_normalize(all_numeric_predictors())
    .step_naomit()
)

# Model
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.rand_forest import rand_forest
spec = boost_tree(trees=300, learn_rate=0.1, tree_depth=6)  # trees= not n_estimators=
rf   = rand_forest(trees=200, min_n=5)                      # trees= not n_estimators=

# Workflow
from py_workflows.workflow import workflow
wf = workflow().add_recipe(rec).add_model(spec)
fit = wf.fit(train)

# Evaluate
from py_yardstick.metrics import rmse, mae, metric_set
results = fit.evaluate(test, inplace=True)

# Extract
outputs, coefficients, stats = fit.extract_outputs()
# outputs: .pred, actuals, residuals, split
# coefficients: variable, coefficient, std_error, p_value
# stats: metric, value

# Tune
from py_tune.tune import tune, tune_grid
spec_t = boost_tree(trees=tune(), learn_rate=tune(), tree_depth=tune())
wf_t = workflow().add_recipe(rec).add_model(spec_t)
from py_rsample.vfold_cv import vfold_cv
folds = vfold_cv(train, v=2)
results = tune_grid(wf_t, resamples=folds, param_info={
    "trees": {"range": (50, 500), "type": "int"},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"},
    "tree_depth": {"range": (3, 10), "type": "int"},
}, grid=1, metrics=metric_set(rmse))
best = results.select_best("rmse", maximize=False)  # Returns dict
```

**Important parameter conventions (from CLAUDE.md):**
- `step_lag`: `lags=[1, 7, 14]` (list), not `lag=1`
- `step_rolling`: `stats=["mean"]`, not `statistic=` or `statistics=`
- `step_ewm` / `step_expanding`: `statistics=["mean"]`
- `initial_time_split`: `date_column=` (not `date_col=`)
- `rand_forest`: `trees=`, `mtry=`, `min_n=` (not `n_estimators=`, `max_depth=`)
- `boost_tree`: `trees=`, `tree_depth=`, `learn_rate=`, `min_n=` (not `n_estimators=`, `max_depth=`)
- Predict output column: `.pred`
- `evaluate()` returns results (call `extract_outputs()` separately for full outputs)
- `metric_set` result columns: `metric` and `value`
- `show_best("rmse", maximize=False)` for error metrics
- `select_best()` returns a dict, not a DataFrame
- Bayesian priors as string kwargs: `prior_coefs="normal(0, 1)"`
- Convergence keys: `rhat_ok`, `ess_ok`, `divergences_ok`

---

## Prerequisites

The first 20 chapters assume:
- Comfortable with Python and pandas (Chapter 2 is a refresher)
- Basic familiarity with supervised machine learning concepts
- No prior experience with R or tidymodels required

Chapters 21–32 are self-contained after Chapters 1–15 but benefit from the full foundation.

---

## Credits

This textbook was written as a companion to the py-tidymodels project. It follows the pedagogical structure and chapter sequence of *Tidy Modeling with R* by Max Kuhn and Julia Silge (tmwr.org), adapted for the Python ecosystem and extended with time series, Bayesian, causal inference, and production workflow topics unique to py-tidymodels.
