# Tidy Modeling with Python

**A practical guide to machine learning and forecasting with py-tidymodels**

This textbook is a Python adaptation of *Tidy Modeling with R* (Kuhn & Silge, tmwr.org) for the py-tidymodels ecosystem. The early parts follow a split, a recipe, a fit, a resample, and a comparison. From Part V the chapters are time series, panels, signals, optimisation, sensitivity, and the tools around a fitted model.

![The modeling story as a 7-beat teaching sequence: Hook, Problem, Shift, System, Tune, Forecast, Proof — Recipe then Workflow then Tune then Forecast](images/visual_pipeline_carousel.png)

The Visual Atlas page collects these figures and the vault layout credits. Wave C opened chapters 31, 33, 43, 50, 134, 157, 181 and 182 with architecture cards. This visual upgrade adds teaching plots and titled code fences across early, middle, and late chapters — still one idea per figure, still no fake product screenshots.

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

The sidebar uses this order. Chapter numbers are the chapter's position in the sidebar; the file names keep their original numbers so existing links and URLs still work. The reasons are in [Structure decisions, December 2026](reviews/2026-12-structure-decisions.md).

### Part I. Foundations and data

| # | Chapter |
|---|---------|
| 1 | [Software for Modeling](chapters/01-software-for-modeling.md) |
| 2 | [A Python Data Science Primer](chapters/02-a-python-data-science-primer.md) |
| 3 | [Review of Python Modeling Fundamentals](chapters/03-review-of-python-modeling-fundamentals.md) |
| 4 | [The Ames Housing Data](chapters/04-the-ames-housing-data.md) |
| 5 | [Spending Our Data](chapters/05-spending-our-data.md) |

**Getting started guides:** [Guide index](quickstart/README.md) · [Getting Started](quickstart/GETTING_STARTED_GUIDE.md) · [Installation](sphinx/user_guide/installation.md) · [Quick Start](sphinx/user_guide/quickstart.md) · [Core Concepts](sphinx/user_guide/concepts.md) · [Troubleshooting](quickstart/TROUBLESHOOTING_GUIDE.md) · [Troubleshooting](sphinx/user_guide/troubleshooting.md)

### Part II. Building a model

| # | Chapter |
|---|---------|
| 6 | [Fitting Models with Parsnip](chapters/06-fitting-models-with-parsnip.md) |
| 7 | [Classification with parsnip and yardstick](chapters/46-classification-workflows.md) |
| 8 | [A Model Workflow](chapters/07-a-model-workflow.md) |
| 9 | [Feature Engineering with Recipes](chapters/08-feature-engineering-with-recipes.md) |
| 10 | [Encoding Categorical Data](chapters/17-encoding-categorical-data.md) |
| 11 | [Likelihood encodings, sparse PCA and UMAP](chapters/98-likelihood-encodings-and-embeddings.md) |
| 12 | [Dimensionality Reduction](chapters/16-dimensionality-reduction.md) |

**Quickstarts, user guide and examples:** [Data Preprocessing](quickstart/DATA_PREPROCESSING_GUIDE.md) · [Complete Recipe Reference](quickstart/COMPLETE_RECIPE_REFERENCE.md) · [Complete Model Reference](quickstart/COMPLETE_MODEL_REFERENCE.md) · [Complete Workflow Reference](quickstart/COMPLETE_WORKFLOW_REFERENCE.md) · [Recipes](sphinx/user_guide/recipes.md) · [Workflows](sphinx/user_guide/workflows.md) · [Basic Regression](sphinx/examples/basic_regression.md) · [Classification workflow](sphinx/examples/classification_workflow.md)

**Model reference: regression, trees, classification:** [Baseline Models](sphinx/models/baseline_models.md) · [Linear Models](sphinx/models/linear_models.md) · [Count, GLM and robust](sphinx/models/count_robust_models.md) · [Tree Models](sphinx/models/tree_models.md) · [Ensemble Models](sphinx/models/ensemble_models.md) · [Classification and rules](sphinx/models/classification_models.md)

### Part III. Judging, resampling and tuning

| # | Chapter |
|---|---------|
| 13 | [Judging Model Effectiveness](chapters/09-judging-model-effectiveness.md) |
| 14 | [Curves for judging a regression](chapters/79-curves-for-judging-a-regression.md) |
| 15 | [Diagnostic plots and residual tests](chapters/85-diagnostic-plots-and-residual-tests.md) |
| 16 | [WAPE, Gini, calibration and shared residuals](chapters/95-wape-gini-calibration-and-shared-residuals.md) |
| 17 | [Calibrators, the Diebold-Mariano test and metrics you cannot rank by](chapters/101-calibrators-forecast-comparison-and-unrankable-metrics.md) |
| 18 | [Resampling for Evaluating Performance](chapters/10-resampling-for-evaluating-performance.md) |
| 19 | [Comparing Models with Resampling](chapters/11-comparing-models-with-resampling.md) |
| 20 | [Model Tuning and Overfitting](chapters/12-model-tuning-and-overfitting.md) |
| 21 | [Grid Search](chapters/13-grid-search.md) |
| 22 | [Iterative Search](chapters/14-iterative-search.md) |
| 23 | [Tuning controls and selection steps](chapters/94-tuning-controls-and-selection-steps.md) |
| 24 | [Screening Many Models](chapters/15-screening-many-models.md) |
| 25 | [Nested cross-validation](chapters/82-nested-cross-validation.md) |
| 26 | [Nested tuning with the genetic, racing and annealing tuners](chapters/102-nested-tuning-with-every-tuner.md) |
| 27 | [Predicting sub-models with multi_predict](chapters/83-predicting-sub-models-with-multi-predict.md) |
| 28 | [Purged, combinatorial and walk-forward resampling for panels](chapters/91-purged-and-combinatorial-cv.md) |

**Quickstarts, user guide and examples:** [Resampling Guide](quickstart/RESAMPLING_GUIDE.md) · [audit_resamples cookbook](quickstart/AUDIT_RESAMPLES.md) · [Complete Tuning Reference](quickstart/COMPLETE_TUNING_REFERENCE.md) · [Complete WorkflowSet Reference](quickstart/COMPLETE_WORKFLOWSET_REFERENCE.md) · [Iterative Workflow Search](quickstart/ITERATIVE_WORKFLOW_SEARCH.md) · [Resampling](sphinx/user_guide/resampling.md) · [Tuning](sphinx/user_guide/tuning.md) · [Hyperparameter Tuning](sphinx/examples/hyperparameter_tuning.md)

### Part IV. Uncertainty and combining forecasts

| # | Chapter |
|---|---------|
| 29 | [When Should You Trust Predictions?](chapters/19-when-should-you-trust-predictions.md) |
| 30 | [Quantile Intervals vs Conformal Prediction](chapters/45-quantile-vs-conformal.md) |
| 31 | [Panel Recipe Guards and Interval Metrics](chapters/39-panel-guards-and-interval-metrics.md) |
| 32 | [The Hybrid Residual-Correction Family](chapters/43-hybrid-residual-correction.md) |
| 33 | [Residual Boosting and Multi-Objective Ranking](chapters/38-residual-boosting-and-ranking.md) |
| 34 | [Evaluating a Forecast by the Decision It Drives](chapters/49-evaluating-by-the-decision.md) |

**User guide and examples:** [Conformal Prediction](sphinx/user_guide/conformal.md) · [Conformal Prediction](sphinx/examples/conformal_prediction.md) · [Quantile versus conformal](sphinx/examples/quantile_versus_conformal.md) · [Panel guards](sphinx/examples/panel_guards.md)

### Part V. Time series forecasting, panels and hierarchy

| # | Chapter |
|---|---------|
| 35 | [Time Series Forecasting](chapters/21-time-series-forecasting.md) |
| 36 | [Every Time Series Model in py_parsnip, and How to Choose](chapters/132-the-time-series-model-catalogue.md) |
| 37 | [The Forecasting Workflow: `predict`, `forecast`, Intervals, Exogenous Inputs and Rolling Origins](chapters/133-forecasting-workflow-forecast-and-intervals.md) |
| 38 | [Statistical Forecasting Models in Depth](chapters/134-statistical-forecasting-models-in-depth.md) |
| 39 | [Panel Forecasting: Nested, Global and Per-Group Workflows](chapters/135-panel-forecasting-nested-global.md) |
| 40 | [Hybrid and Machine-Learning Forecasters](chapters/136-hybrid-and-machine-learning-forecasters.md) |
| 41 | [Multivariate Series and Volatility Models](chapters/137-multivariate-series-and-volatility-models.md) |
| 42 | [One recursive forecaster for many series, and causal one-step volatility](chapters/103-multi-series-recursion-and-causal-volatility.md) |
| 43 | [Special Time Series and Sparse Models](chapters/40-special-ts-and-sparse-models.md) |
| 44 | [Panel Data and Nested Modeling](chapters/24-panel-data-and-nested-modeling.md) |
| 45 | [Hierarchical Reconciliation](chapters/23-hierarchical-reconciliation.md) |
| 46 | [Financial Time Series Analysis](chapters/31-financial-time-series-analysis.md) |
| 47 | [Volatility and cross-commodity correlation](chapters/80-volatility-and-cross-commodity-correlation.md) |

**Quickstarts, user guide and examples:** [Time Series Recipe Configuration](quickstart/TIME_SERIES_RECIPE_CONFIGURATION_GUIDE.md) · [Forecasting & Grouped Analysis](quickstart/FORECASTING_GROUPED_ANALYSIS.md) · [Panel Data & Grouped Modeling](quickstart/COMPLETE_PANEL_GROUPED_GUIDE.md) · [LM-GAM Hybrid Model](quickstart/LM_GAM_GUIDE.md) · [Time Series](sphinx/user_guide/time_series.md) · [Reconciliation](sphinx/user_guide/reconciliation.md) · [Time Series Forecasting](sphinx/examples/time_series_forecasting.md) · [Panel Models](sphinx/examples/panel_models.md)

**Model reference: time series:** [Time Series Models](sphinx/models/time_series.md) · [Further time series](sphinx/models/additional_time_series.md) · [Volatility and regimes](sphinx/models/volatility_models.md)

### Part VI. Bayesian modelling

| # | Chapter |
|---|---------|
| 48 | [Bayesian Modeling](chapters/22-bayesian-modeling.md) |
| 49 | [The py_bayes Engines, Priors and Diagnostics in Practice](chapters/138-the-py-bayes-engines-priors-and-diagnostics.md) |
| 50 | [Time-Varying Regression and Sequential Bayes Update](chapters/41-dynamic-reg-and-online-bayes.md) |
| 51 | [`dynamic_reg`, Sequential Bayesian Updating, and the Dashboard](chapters/139-dynamic-reg-sequential-update-and-dashboard.md) |

**User guide, examples and model reference:** [Bayesian Modeling](sphinx/user_guide/bayesian.md) · [Bayesian Modeling](sphinx/examples/bayesian_modeling.md) · [Bayesian Models](sphinx/models/bayesian_models.md)

### Part VII. Backtesting: vintage and point-in-time

| # | Chapter |
|---|---------|
| 52 | [Vintage Backtesting](chapters/28-vintage-backtesting.md) |
| 53 | [Vintage data and VintageCV folds, one parameter at a time](chapters/140-vintage-data-and-vintagecv-folds.md) |
| 54 | [Running backtests and reading the results](chapters/141-running-backtests-and-reading-results.md) |
| 55 | [Judging a backtest: significance, drift, revisions and importance over vintages](chapters/142-judging-a-backtest.md) |
| 56 | [Point-in-time backtests: unpublished predictors, fills and panel guards](chapters/93-point-in-time-backtests.md) |
| 57 | [Point-in-time policies, known-in-advance inputs and sensitivity on kept fits](chapters/143-point-in-time-policies-and-sensitivity.md) |

**Quickstart and user guide:** [Point-in-time backtests](quickstart/POINT_IN_TIME_BACKTEST_QUICKSTART.md) · [Backtesting](sphinx/user_guide/backtesting.md)

### Part VIII. Explaining models, relationships and causality

| # | Chapter |
|---|---------|
| 58 | [Explaining Models and Predictions](chapters/18-explaining-models-and-predictions.md) |
| 59 | [Feature importance four ways](chapters/144-feature-importance-four-ways.md) |
| 60 | [Reading the shape of a relationship](chapters/145-reading-the-shape-of-a-relationship.md) |
| 61 | [Interactions and signs](chapters/146-interactions-and-signs.md) |
| 62 | [Two partial-effect curves and a signed SHAP value](chapters/130-partial-effects-and-signed-shap.md) |
| 63 | [Rule models and readable rules](chapters/81-rule-models-and-readable-rules.md) |
| 64 | [Turning importance and relationships into a story, and checking it](chapters/147-story-relationships-in-plain-language.md) |
| 65 | [The Explain tab in the dashboard](chapters/148-dashboard-explain-tab.md) |
| 66 | [Explaining models and relationships to stakeholders](chapters/149-explaining-models-to-stakeholders.md) |
| 67 | [Causal Inference](chapters/26-causal-inference.md) |

**Quickstarts, user guide, examples and model reference:** [Interpret a fitted model](quickstart/INTERPRET_QUICKSTART.md) · [Interpretability](sphinx/user_guide/interpretability.md) · [SHAP Interpretability](sphinx/examples/shap_interpretability.md) · [Rule models](sphinx/examples/rule_models.md) · [Causal Models](sphinx/models/causal_models.md)

### Part IX. Feature selection

| # | Chapter |
|---|---------|
| 68 | [Feature Selection Playbook](chapters/47-feature-selection-playbook.md) |
| 69 | [Feature Selection Deep Dive, the Complete Catalogue](chapters/150-feature-selection-deep-dive-catalogue.md) |
| 70 | [Unsupervised Filters](chapters/151-unsupervised-filters.md) |
| 71 | [Supervised Filters](chapters/152-supervised-filters.md) |
| 72 | [Importance and Wrappers](chapters/153-importance-and-wrappers.md) |
| 73 | [Embedded and Search Selectors](chapters/154-embedded-and-search-selectors.md) |
| 74 | [Time-Series and Causal Selectors](chapters/155-time-series-and-causal-selectors.md) |
| 75 | [Extraction and Interaction Steps](chapters/156-extraction-and-interaction-steps.md) |
| 76 | [Meta Selectors](chapters/157-meta-selectors.md) |
| 77 | [Advanced Feature Selection](chapters/25-advanced-feature-selection.md) |
| 78 | [Genetic Algorithm Feature Selection](chapters/33-genetic-algorithm-feature-selection.md) |
| 79 | [Genetic Algorithm Selection with a Learned Mutation Policy](chapters/209-genetic-rl-feature-selection.md) |
| 80 | [Filter scores, retained predictors and supervised-step safety](chapters/86-filter-scores-and-supervised-step-safety.md) |

**Quickstarts and user guide:** [Feature Selection Playbook](quickstart/FEATURE_SELECTION_PLAYBOOK.md) · [Genetic Algorithm Feature Selection](quickstart/GENETIC_ALGORITHM_FEATURE_SELECTION_GUIDE.md) · [Supervised Feature Selection](sphinx/user_guide/supervised_feature_selection.md) · [Genetic Algorithm Selection](sphinx/user_guide/genetic_algorithm_selection.md) · [RL Feature Selection](sphinx/user_guide/rl_feature_selection.md) · [Causal Feature Selection](sphinx/user_guide/causal_feature_selection.md)

### Part X. Operating the stack, MCP, skills and agentic workflows

| # | Chapter |
|---|---------|
| 81 | [Production Workflows](chapters/32-production-workflows.md) |
| 82 | [Interactive Visualizations and Dashboards](chapters/30-interactive-visualizations-and-dashboards.md) |
| 83 | [Model cards, monitoring data and the overlap plot](chapters/104-model-cards-monitoring-data-and-overlap.md) |
| 84 | [Experiment Tracking with MLflow](chapters/29-experiment-tracking-with-mlflow.md) |
| 85 | [Driving the Stack from an MCP Host](chapters/44-mcp-for-modelers.md) |
| 86 | [The MCP Tool Inventory, Counted Mechanically](chapters/158-the-mcp-tool-inventory.md) |
| 87 | [Driving the MCP Server In Process](chapters/159-driving-the-server-in-process.md) |
| 88 | [Approval gates: what exists](chapters/42-approve-gated-operator-sessions.md) |
| 89 | [Agentic Workflows](chapters/48-agentic-workflows.md) |
| 90 | [Agentic Loops in Practice, and Choosing the Pieces](chapters/163-agentic-loops-in-practice.md) |
| 91 | [In-Repo Skills Files and `py_skills_ai`](chapters/160-in-repo-skills-files.md) |
| 92 | [Workflows and Hooks in `py_skills_ai`](chapters/161-workflows-and-hooks.md) |
| 93 | [Evals and Gen-AI Integration](chapters/162-evals-and-gen-ai-integration.md) |

**Quickstarts and user guide:** [React Dashboard Studio](quickstart/REACT_DASHBOARD_STUDIO.md) · [MLflow Integration](quickstart/MLFLOW_INTEGRATION_QUICK_START.md) · [MCP Server (114 Tools)](quickstart/MCP_SERVER_GUIDE.md) · [Agentic Workflows](quickstart/AGENTIC_WORKFLOWS.md) · [In-repo skills](quickstart/SKILLS_AI_QUICKSTART.md) · [MLflow Tracking](sphinx/user_guide/mlflow_tracking.md) · [Visualization](sphinx/user_guide/visualization.md)

### Part XI. Signals

| # | Chapter |
|---|---------|
| 94 | [Signals: Core Concepts](chapters/51-signals-core-concepts.md) |
| 95 | [Assessing Signals: Timing and Vintage](chapters/52-signal-assessment-timing-and-vintage.md) |
| 96 | [Commodity Signals: Refinery Margins and Natural Gas](chapters/53-commodity-signals-refinery-and-gas.md) |
| 97 | [Commodity Signals: Corn, Copper and the PSV-TTF Spread](chapters/54-commodity-signals-grains-metals-and-spreads.md) |
| 98 | [Bayesian Convergence Probability and Panel Operations](chapters/55-bayesian-convergence-and-panel-operations.md) |
| 99 | [Signals from a workflow](chapters/76-signals-from-a-workflow.md) |
| 100 | [Pictures of a signal panel](chapters/77-signals-plots-and-plot-config.md) |
| 101 | [Carry, half-life and overlapping horizons](chapters/78-signals-carry-half-life-and-inference.md) |
| 102 | [Cross-Sectional Ranks, Rank IC and Strategy-Return Metrics](chapters/92-ranking-signals-and-scoring-strategies.md) |
| 103 | [Simulating trades from a signal panel](chapters/100-simulating-trades-from-signals.md) |
| 104 | [Using py_signals: three tables, one panel, one assessment](chapters/193-using-py-signals-from-tables-to-assessment.md) |
| 105 | [Signals from a workflow on the bundled sample tables](chapters/194-signals-from-a-workflow-on-the-sample-tables.md) |
| 106 | [Evaluating a signal: IC, hit rate, inference and trade simulation](chapters/195-evaluating-a-signal-ic-hit-rate-inference-and-trades.md) |
| 107 | [Exploring a signal panel before you trust it](chapters/196-exploring-a-signal-panel.md) |
| 108 | [The dashboard Signals tab](chapters/197-the-dashboard-signals-tab.md) |
| 109 | [A signal research checklist: choosing tools, failure modes and what to report](chapters/198-a-signal-research-checklist.md) |

**Guide and examples:** [Signals Guide](quickstart/SIGNALS_GUIDE.md) · [Signal assessment](sphinx/examples/signal_assessment.md)

### Part XII. Prescriptive optimisation

| # | Chapter |
|---|---------|
| 110 | [Choosing inputs for a fitted model](chapters/50-prescriptive-optimisation.md) |
| 111 | [Integer, categorical and fixed inputs](chapters/56-optimisation-input-types.md) |
| 112 | [Linear and callable constraints](chapters/57-optimisation-constraints.md) |
| 113 | [Exact solvers and search](chapters/58-optimisation-exact-vs-search.md) |
| 114 | [What kind of surface the fit has](chapters/107-surface-kind-trees-and-gams.md) |
| 115 | [Choosing slsqp, tree_milp, optuna or cma](chapters/106-choosing-a-solver.md) |
| 116 | [Expected signs and sign checks](chapters/59-optimisation-expected-signs.md) |
| 117 | [Per-refinery decisions with nested fits](chapters/60-optimisation-nested-groups.md) |
| 118 | [Margin against sulphur with desirability](chapters/61-optimisation-desirability.md) |
| 119 | [Refusals, extrapolation and what an optimum means](chapters/62-optimisation-refusals-and-limits.md) |
| 120 | [Reading an optimise result](chapters/108-reading-an-optimise-result.md) |
| 121 | [Planning a decision path over a horizon and sharing a budget](chapters/84-optimising-a-decision-path.md) |
| 122 | [Planning a refinery over a horizon](chapters/87-optimising-a-refinery-over-a-horizon.md) |
| 123 | [Gas pipeline location spreads](chapters/88-gas-pipeline-location-spreads.md) |
| 124 | [Gas storage injection and withdrawal](chapters/89-gas-storage-injection-and-withdrawal.md) |
| 125 | [Building an optimisation step by step with opt_spec](chapters/99-the-opt-spec-verb-api.md) |
| 126 | [Guards on the opt_spec grammar](chapters/109-opt-spec-guards.md) |
| 127 | [Which entry point to call](chapters/111-which-optimise-entry-point.md) |
| 128 | [Optimisation tools on the MCP server](chapters/110-mcp-optimisation-tools.md) |
| 129 | [A first optimisation on the refinery margins file](chapters/199-first-optimisation-on-refinery-margins.md) |
| 130 | [Exploring the surface before you optimise](chapters/200-explore-the-surface-before-optimising.md) |
| 131 | [Checking an optimise answer before you act on it](chapters/201-checking-an-optimise-answer.md) |
| 132 | [The Optimise tab in the dashboard](chapters/202-the-optimise-tab-in-the-dashboard.md) |
| 133 | [Desirability and horizon plans on the refinery margins file](chapters/203-desirability-and-paths-on-refinery-margins.md) |

**Quickstart, user guide and examples:** [Optimisation](quickstart/OPTIMISATION_QUICKSTART.md) · [Optimisation](sphinx/user_guide/optimisation.md) · [Prescriptive optimisation](sphinx/examples/prescriptive_optimisation.md)

### Part XIII. Sensitivity analysis

| # | Chapter |
|---|---------|
| 134 | [Sensitivity analysis: how a fitted model responds to its inputs](chapters/34-sensitivity-analysis.md) |
| 135 | [Which question, which method](chapters/112-sensitivity-which-method.md) |
| 136 | [Effect curves: partial dependence, ICE and ALE](chapters/63-sensitivity-effect-curves.md) |
| 137 | [Shocks, tornadoes and elasticities](chapters/64-sensitivity-shocks-and-scenarios.md) |
| 138 | [Screening every input with Morris elementary effects](chapters/65-sensitivity-morris-screening.md) |
| 139 | [Finding interactions: 2-D PDP, 2-D ALE and the H-statistic](chapters/66-sensitivity-interactions.md) |
| 140 | [How much to trust an importance ranking](chapters/67-sensitivity-stability.md) |
| 141 | [Comparing sensitivity across models, workflow sets and groups](chapters/68-sensitivity-comparing-models.md) |
| 142 | [Recipes, time series and the limits of sensitivity](chapters/69-sensitivity-recipes-time-series-limits.md) |
| 143 | [Reading the caveat list](chapters/113-sensitivity-reading-caveats.md) |
| 144 | [Sensitivity on the fits a backtest kept](chapters/114-sensitivity-backtest-stored-fits.md) |
| 145 | [Permutation importance on a survival model](chapters/115-sensitivity-survival.md) |
| 146 | [Stories, the dashboard, and the MCP tools](chapters/116-sensitivity-story-dashboard-mcp.md) |
| 147 | [One winter stock draw](chapters/117-sensitivity-winter-plan.md) |
| 148 | [From a signal to a decision](chapters/131-from-a-signal-to-a-decision.md) |

**Quickstart, user guide and examples:** [Sensitivity](quickstart/SENSITIVITY_QUICKSTART.md) · [Sensitivity Analysis](sphinx/user_guide/sensitivity.md) · [Sensitivity analysis](sphinx/examples/sensitivity_analysis.md)

### Part XIV. Ensembles and model storytelling

| # | Chapter |
|---|---------|
| 149 | [Ensembles of models](chapters/20-ensembles-of-models.md) |
| 150 | [Stacking with out-of-fold predictions](chapters/70-stacking-out-of-fold.md) |
| 151 | [Blending, uncertainty and when a stack loses](chapters/71-stack-uncertainty-and-limits.md) |
| 152 | [Model storytelling and reporting](chapters/27-model-storytelling-and-reporting.md) |
| 153 | [Importance and relationships for stakeholders](chapters/72-story-importance-relationships.md) |
| 154 | [Diagnostics, counterfactuals and time-varying stories](chapters/73-story-diagnostics-counterfactuals.md) |
| 155 | [Comparing models with StorySet and variable reports](chapters/74-storyset-variable-reports.md) |
| 156 | [Reports and narrative safety](chapters/75-story-reports-narrative-safety.md) |

**Quickstart, user guide and examples:** [Model Storytelling & Reporting](quickstart/MODEL_STORYTELLING_GUIDE.md) · [Storytelling](sphinx/user_guide/storytelling.md) · [Model Stacking](sphinx/examples/model_stacking.md) · [Stacking intervals](sphinx/examples/stacking_intervals.md)

### Part XV. Submodule deep dives

| # | Chapter |
|---|---------|
| 157 | [Submodule Deep Dives](chapters/37-submodule-deep-dives.md) |
| 158 | [py_core](chapters/170-submodule-py_core.md) |
| 159 | [py_hardhat](chapters/171-submodule-py_hardhat.md) |
| 160 | [py_parsnip](chapters/172-submodule-py_parsnip.md) |
| 161 | [py_recipes](chapters/173-submodule-py_recipes.md) |
| 162 | [py_rsample](chapters/174-submodule-py_rsample.md) |
| 163 | [py_workflows](chapters/175-submodule-py_workflows.md) |
| 164 | [py_workflowsets](chapters/176-submodule-py_workflowsets.md) |
| 165 | [py_yardstick](chapters/177-submodule-py_yardstick.md) |
| 166 | [py_tune](chapters/178-submodule-py_tune.md) |
| 167 | [py_interpret](chapters/179-submodule-py_interpret.md) |
| 168 | [py_visualize](chapters/180-submodule-py_visualize.md) |
| 169 | [py_story](chapters/181-submodule-py_story.md) |
| 170 | [py_mlflow](chapters/182-submodule-py_mlflow.md) |
| 171 | [py_backtest](chapters/183-submodule-py_backtest.md) |
| 172 | [py_stacks](chapters/184-submodule-py_stacks.md) |
| 173 | [py_reconcile](chapters/185-submodule-py_reconcile.md) |
| 174 | [py_bayes](chapters/186-submodule-py_bayes.md) |
| 175 | [py_causal](chapters/187-submodule-py_causal.md) |
| 176 | [py_sensitivity](chapters/188-submodule-py_sensitivity.md) |
| 177 | [py_optimize](chapters/189-submodule-py_optimize.md) |
| 178 | [py_mcp](chapters/190-submodule-py_mcp.md) |
| 179 | [py_skills_ai](chapters/191-submodule-py_skills_ai.md) |
| 180 | [py_signals](chapters/192-submodule-py_signals.md) |

### Part XVI. Reference and skills

| # | Chapter |
|---|---------|
| 181 | [The Recipe Step Reference In Depth](chapters/35-recipe-steps-in-depth.md) |
| 182 | [The Model Catalog In Depth](chapters/36-the-model-catalog-in-depth.md) |
| 183 | [Reconciling the Model Catalogue Against the Live Registry](chapters/207-model-catalogue-reconciliation.md) |
| 184 | [Refreshing the Example Pages](chapters/208-refreshing-the-example-pages.md) |
| 185 | [Using the py-tidymodels skills](chapters/96-using-the-skills.md) |
| 186 | [What the skills can do, and when to use them](chapters/105-what-the-skills-can-do.md) |
| 187 | [How the skills are built and verified](chapters/97-how-the-skills-are-built-and-verified.md) |
| 188 | [The py-tidymodels skills repository](chapters/90-pytidymodels-skills-standalone.md) |

**Quickstart extras:** [boost_tree fill side by side](quickstart/BOOST_TREE_FILL_SIDE_BY_SIDE.md) · [Reference summary](quickstart/REFERENCE_DOCUMENTATION_SUMMARY.md)

**Chapter 44** covers `fit_nested()` / `fit_global()`, the `panel_reg()` fixed/random effects model, and per-group prediction, evaluation, and forecasting via `NestedWorkflowFit`.

**Chapter 77** covers the full feature selection toolkit: VIF, p-value, SHAP, permutation, Boruta, RFE, PCMCI, VARLiNGAM, Granger causality, NSGA-II genetic algorithms, and ensemble selection methods.

**Chapter 67** covers `causal_forest()` via econml, meta-learners (T/S/X/R-Learner) in `py_causal`, diagnostics (`balance_check` / `overlap_check` / `estimate_cate`), and the React Causal Studio tab that calls the same helpers.

**Chapter 152** covers `py_story`: `ModelStory` / `StorySet` for unified importance analysis, narrative generation, and HTML / PDF / PPTX report export.

**Chapter 52** covers `py_backtest`: point-in-time cross-validation with `VintageCV`, `BacktestResults`, `WorkflowSet.fit_backtests` / `fit_backtests_grouped` (panel vintage rebuild), `final_revision_metrics`, and 11 visualization functions for drift detection and horizon analysis.

**Chapter 84** covers `py_mlflow`: custom flavor serialization, model registry lifecycle, `ModelCard` generation, and production drift monitoring.

**Chapter 82** covers the 17 `py_visualize` plotting functions plus `profile_panel()`, the Dash dashboard system, and the React Tidymodels Studio. **Spatial Hub (`/`)** is the default shell; §30.13 is the first-session walkthrough (SQL ingest, Server EDA, What-If, Monitoring). Classic `/workflow/*` is opt-in. See also [REACT_DASHBOARD_STUDIO.md](quickstart/REACT_DASHBOARD_STUDIO.md).

**Chapter 46** covers the financial recipe steps: `step_oscillators()` (MACD, RSI), `step_volatility()` (ATR, Bollinger), `step_trend()` (SMA, EMA, ADX), `step_risk()`, and `step_detect_regime()`, including multi-asset panel workflows.

**Chapter 81** consolidates production patterns: parallel processing via `n_jobs`, NaN target handling in py-rsample, formula and recipe grid generation, data leakage prevention, conformal prediction at scale, and Blueprint serialization.

**Chapter 78** is a deep dive into `step_select_genetic_algorithm`: GA operators (4 selection methods, 3 crossover operators, adaptive mutation), 5 statistical constraints as soft penalties, NSGA-II multi-objective optimization with Pareto front and knee-point selection, ensemble mode for robust selection, warm-start strategies, feature costs, and practical hyperparameter guidelines.

**Chapter 134** covers `py_sensitivity`: PFI / PDP / ICE / ALE / OAT / tornado / elasticity / scenario / Morris sensitivity methods, and the `WorkflowFit.sensitivity()` / `WorkflowSet.sensitivity()` / `compare_sensitivity()` API.

**Chapter 181** is the in-depth reference for all 169 recipe step methods across all 12 real step categories, including `step_temporal_resample` and full Tier-1 treatment of every feature selection step (Phase 1 traditional/statistical, Phase 2/3 named algorithms, Causal Selection, and TS-selection) — mechanism, argument-by-argument breakdown, a real executed worked example, and at least one pitfall per step.

**Chapter 182** is the in-depth reference for all 65 model specs (64 active + deprecated `sarimax_reg`) across every registered engine — including Discriminant, Survival, ADAM, and N-HiTS from #209.

**Chapter 157** is a package-level deep dive into every one of the 20 `py_*` submodules: what problem each solves, its most important public classes/functions, and how it composes with the rest of the stack.

**Chapter 33** is the teaching walkthrough for `get_group_residuals()` / `fit_residuals()`, the current `min_group_size` *skip* (not the old pooled-recipe leak), `time_series_global_cv()`, and `desirability()` / `pareto()`. Companion: `_md/45-nested-residuals-and-ranking.ipynb`.

**Chapter 31** teaches `step_hampel` / `step_cumcount_sign` / `step_impute_locf`, `RSplit.describe()`, `FoldContext`, and `interval_coverage` / `interval_width` / `winkler_score`. Companion: `_md/46-panel-guards-and-interval-metrics.ipynb`.

**Chapter 43** teaches `window_reg`, `croston_reg`, `tbats_reg`, `varmax_reg` (`y1 + y2 ~ date`), and `rule_fit().set_mode("regression")`. Companion: `_md/47-special-ts-and-sparse-models.ipynb`.

**Chapter 50** teaches `dynamic_reg` (`coef_trace`, frozen-state forecast) and `ModelFit.update()` on the four PyMC engines, plus the observed `NotImplementedError` holes. Companion: `_md/48-dynamic-reg-and-online-bayes.ipynb`. Causal metalearners remain Chapter 67 (companion `_md/49-causal-learners.ipynb`).

**Chapter 88** records that `OperatorSession` / `Proposal` and `/api/operator/*` no longer exist, and teaches what does: MCP tool annotations (the host's approval prompt), `plan_resamples`, and `IterationState` search memory (Chapter 22).

**Chapter 32** teaches the residual-correction family beyond ARIMA/Prophet boost: `lm_boost`, `ets_boost`, `stl_boost`, `gam_boost`, `lm_gam` (QuickStart [LM_GAM_GUIDE](quickstart/LM_GAM_GUIDE.md)), and why `hybrid_model()` is the wrong tool for raw-path TS pairs.

**Chapter 85** is the MCP teaching home: 102 `@mcp.tool`s across 18 modules, the stateful load → profile → fit → evaluate chain, leakage-audited split planning (`plan_resamples`), causal estimates with assumption checks, dataset snapshots, and one governance tool (`run_vintage_backtest`).

**Chapter 30** is the quantile-vs-conformal decision lesson: `boost_tree(quantiles=)`, `quantile_reg`, pinball vs coverage/Winkler, and when to wrap a point model instead of fitting a percentile.

**Chapter 7** (listed under Part II) is the classification teaching path: specs that actually classify, `type="class"` / `type="prob"`, and live yardstick names.

**Chapter 68** is the feature-selection **playbook**: what a select step is, the cheap→expensive ladder, when to use lasso / SGL / RL-GA / knockoff / Hub Filtering·Screening·Genetic templates. Chapter 77 remains the method catalog.

**Chapter 89** is the agentic **map**: `iterative_search` + MCP host + a scheduled residual check you wire yourself — how they nest, when a one-shot `fit()` is enough, and which Spatial Hub stations fire each loop.

**Chapter 34** scores a forecast by the cost of the decision it drives.

**Chapter 110** searches decision inputs on a fitted workflow. A horizon path (`optimize_path`, roll-forward, the forecast scorer, shared budgets, horizon desirability, and the MCP optimize tool) is the section [A path of decisions](chapters/50-prescriptive-optimisation.md#a-path-of-decisions). Part XI then reads input types, constraints, solvers, signs, nested groups, desirability, limits, the horizon, the refinery case, `opt_spec`, and the entry-point cookbook. The map is [Structure decisions, December 2026](reviews/2026-12-structure-decisions.md).

**Chapters 94–109** are the signals sequence: core concepts, timing and vintage, commodity panels, plots, carry and inference, ranking, trade simulation, then the tutorials for using, exploring and evaluating a signal and the research checklist. The submodule page is Chapter 180.

**Part XIII** (sensitivity analysis) starts at Chapter 134, then the method map (Chapter 135), then Chapters 136–142, then caveats, stored backtest fits, survival, the story tools, one winter stock draw and the signal-to-decision chapter (Chapters 143–148).

The tables above match the sidebar in `textbook/mkdocs.yml` and `textbook-site/mkdocs.yml`. [Parity API homes](parity-homes.md) is the index of the newer calls inside those chapters.

---

## Companion Notebooks

21 interactive Jupyter notebooks in [`notebooks/`](notebooks/) accompany the early chapters (Parts I to III). Each notebook contains executable code matching the chapter examples.

---

## Related Resources

- **[Visual Atlas](visual-atlas.md)** — Wave C figure map, composition rules, and vault layout credits
- **[Chapter Assets](CHAPTER_ASSETS.md)** — Index of original diagrams and copied vault shots
- **[Gap Analysis](gap_analysis.md)** — Detailed comparison of py-tidymodels vs. R tidymodels parity (~65% overall), package-by-package
- **[Parity API homes](parity-homes.md)** — Where `sliding_*`, `weighted_interval_score`, `bound_prediction`, `glance` / `augment`, `last_fit`, `ForecastTable`, `step_arrange`, `step_corr`, validation splits, `finalize_model` / `fit_best`, `internal_calibration_split`, `fit_members`, `chronos_reg`, and horizon optimisation are taught
- **[Subject-matter gaps](subject-matter-gaps.md)** — What the live library can do that the textbook chapters did not adequately teach when the gap list was written (G1–G4 plus G5: feature-selection playbook ch 68, agentic workflows ch 89)
- **[Review Report](review_report.md)** — Code correctness review of chapters 1–45 (17 fixes applied)
- **[Extras Review Report](review_report_extras.md)** — Review notes for chapters 44–81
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

The first chapters assume:
- Comfortable with Python and pandas (Chapter 2 is a refresher)
- Basic familiarity with supervised machine learning concepts
- No prior experience with R or tidymodels required

The later parts are self-contained once you have read Parts I to III but benefit from the full foundation.

---

## Credits

This textbook was written as a companion to the py-tidymodels project. It follows the pedagogical structure and chapter sequence of *Tidy Modeling with R* by Max Kuhn and Julia Silge (tmwr.org), adapted for the Python ecosystem and extended with time series, Bayesian, causal inference, and production workflow topics unique to py-tidymodels.
