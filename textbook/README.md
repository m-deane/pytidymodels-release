# Tidy Modeling with Python

**A practical guide to machine learning and forecasting with py-tidymodels**

This textbook is a Python adaptation of *Tidy Modeling with R* (Kuhn & Silge, tmwr.org) for the py-tidymodels ecosystem. The early parts follow a split, a recipe, a fit, a resample, and a comparison. From Part V the chapters are time series, panels, signals, optimisation, sensitivity, and the tools around a fitted model.

---

## Table of Contents

The sidebar uses this order. Chapter files keep their numbers. The reasons are in [Structure decisions, December 2026](textbook/reviews/2026-12-structure-decisions.md).

### Part I. Foundations and data

| # | Chapter |
|---|---------|
| 1 | [Software for Modeling](textbook/chapters/01-software-for-modeling.md) |
| 2 | [A Python Data Science Primer](textbook/chapters/02-a-python-data-science-primer.md) |
| 3 | [Review of Python Modeling Fundamentals](textbook/chapters/03-review-of-python-modeling-fundamentals.md) |
| 4 | [The Ames Housing Data](textbook/chapters/04-the-ames-housing-data.md) |
| 5 | [Spending Our Data](textbook/chapters/05-spending-our-data.md) |

### Part II. Building a model

| # | Chapter |
|---|---------|
| 6 | [Fitting Models with Parsnip](textbook/chapters/06-fitting-models-with-parsnip.md) |
| 46 | [Classification with parsnip and yardstick](textbook/chapters/46-classification-workflows.md) |
| 7 | [A Model Workflow](textbook/chapters/07-a-model-workflow.md) |
| 8 | [Feature Engineering with Recipes](textbook/chapters/08-feature-engineering-with-recipes.md) |
| 17 | [Encoding Categorical Data](textbook/chapters/17-encoding-categorical-data.md) |
| 98 | [Likelihood encodings, sparse PCA and UMAP](textbook/chapters/98-likelihood-encodings-and-embeddings.md) |
| 16 | [Dimensionality Reduction](textbook/chapters/16-dimensionality-reduction.md) |

### Part III. Judging, resampling and tuning

| # | Chapter |
|---|---------|
| 9 | [Judging Model Effectiveness](textbook/chapters/09-judging-model-effectiveness.md) |
| 79 | [Curves for judging a regression](textbook/chapters/79-curves-for-judging-a-regression.md) |
| 85 | [Diagnostic plots and residual tests](textbook/chapters/85-diagnostic-plots-and-residual-tests.md) |
| 95 | [WAPE, Gini, calibration and shared residuals](textbook/chapters/95-wape-gini-calibration-and-shared-residuals.md) |
| 101 | [Calibrators, the Diebold-Mariano test and metrics you cannot rank by](textbook/chapters/101-calibrators-forecast-comparison-and-unrankable-metrics.md) |
| 10 | [Resampling for Evaluating Performance](textbook/chapters/10-resampling-for-evaluating-performance.md) |
| 11 | [Comparing Models with Resampling](textbook/chapters/11-comparing-models-with-resampling.md) |
| 12 | [Model Tuning and Overfitting](textbook/chapters/12-model-tuning-and-overfitting.md) |
| 13 | [Grid Search](textbook/chapters/13-grid-search.md) |
| 14 | [Iterative Search](textbook/chapters/14-iterative-search.md) |
| 94 | [Tuning controls and selection steps](textbook/chapters/94-tuning-controls-and-selection-steps.md) |
| 15 | [Screening Many Models](textbook/chapters/15-screening-many-models.md) |
| 82 | [Nested cross-validation](textbook/chapters/82-nested-cross-validation.md) |
| 102 | [Nested tuning with the genetic, racing and annealing tuners](textbook/chapters/102-nested-tuning-with-every-tuner.md) |
| 83 | [Predicting sub-models with multi_predict](textbook/chapters/83-predicting-sub-models-with-multi-predict.md) |
| 91 | [Purged, combinatorial and walk-forward resampling for panels](textbook/chapters/91-purged-and-combinatorial-cv.md) |

### Part IV. Uncertainty and combining forecasts

| # | Chapter |
|---|---------|
| 19 | [When Should You Trust Predictions?](textbook/chapters/19-when-should-you-trust-predictions.md) |
| 45 | [Quantile Intervals vs Conformal Prediction](textbook/chapters/45-quantile-vs-conformal.md) |
| 39 | [Panel Recipe Guards and Interval Metrics](textbook/chapters/39-panel-guards-and-interval-metrics.md) |
| 43 | [The Hybrid Residual-Correction Family](textbook/chapters/43-hybrid-residual-correction.md) |
| 38 | [Residual Boosting and Multi-Objective Ranking](textbook/chapters/38-residual-boosting-and-ranking.md) |
| 49 | [Evaluating a Forecast by the Decision It Drives](textbook/chapters/49-evaluating-by-the-decision.md) |

### Part V. Time series, panels and hierarchy

| # | Chapter |
|---|---------|
| 21 | [Time Series Forecasting](textbook/chapters/21-time-series-forecasting.md) |
| 103 | [One recursive forecaster for many series, and causal one-step volatility](textbook/chapters/103-multi-series-recursion-and-causal-volatility.md) |
| 40 | [Special Time Series and Sparse Models](textbook/chapters/40-special-ts-and-sparse-models.md) |
| 22 | [Bayesian Modeling](textbook/chapters/22-bayesian-modeling.md) |
| 41 | [Time-Varying Regression and Sequential Bayes Update](textbook/chapters/41-dynamic-reg-and-online-bayes.md) |
| 24 | [Panel Data and Nested Modeling](textbook/chapters/24-panel-data-and-nested-modeling.md) |
| 23 | [Hierarchical Reconciliation](textbook/chapters/23-hierarchical-reconciliation.md) |
| 28 | [Vintage Backtesting](textbook/chapters/28-vintage-backtesting.md) |
| 93 | [Point-in-time backtests: unpublished predictors, fills and panel guards](textbook/chapters/93-point-in-time-backtests.md) |
| 31 | [Financial Time Series Analysis](textbook/chapters/31-financial-time-series-analysis.md) |
| 80 | [Volatility and cross-commodity correlation](textbook/chapters/80-volatility-and-cross-commodity-correlation.md) |

### Part VI. Explaining and causality

| # | Chapter |
|---|---------|
| 18 | [Explaining Models and Predictions](textbook/chapters/18-explaining-models-and-predictions.md) |
| 81 | [Rule models and readable rules](textbook/chapters/81-rule-models-and-readable-rules.md) |
| 26 | [Causal Inference](textbook/chapters/26-causal-inference.md) |

### Part VII. Feature selection

| # | Chapter |
|---|---------|
| 47 | [Feature Selection Playbook](textbook/chapters/47-feature-selection-playbook.md) |
| 25 | [Advanced Feature Selection](textbook/chapters/25-advanced-feature-selection.md) |
| 33 | [Genetic Algorithm Feature Selection](textbook/chapters/33-genetic-algorithm-feature-selection.md) |
| 86 | [Filter scores, retained predictors and supervised-step safety](textbook/chapters/86-filter-scores-and-supervised-step-safety.md) |

### Part VIII. Operating the stack

| # | Chapter |
|---|---------|
| 32 | [Production Workflows](textbook/chapters/32-production-workflows.md) |
| 30 | [Interactive Visualizations and Dashboards](textbook/chapters/30-interactive-visualizations-and-dashboards.md) |
| 104 | [Model cards, monitoring data and the overlap plot](textbook/chapters/104-model-cards-monitoring-data-and-overlap.md) |
| 29 | [Experiment Tracking with MLflow](textbook/chapters/29-experiment-tracking-with-mlflow.md) |
| 44 | [Driving the Stack from an MCP Host](textbook/chapters/44-mcp-for-modelers.md) |
| 42 | [Approval gates: what exists](textbook/chapters/42-approve-gated-operator-sessions.md) |
| 48 | [Agentic Workflows](textbook/chapters/48-agentic-workflows.md) |

### Part IX. Reference

| # | Chapter |
|---|---------|
| 35 | [The Recipe Step Reference In Depth](textbook/chapters/35-recipe-steps-in-depth.md) |
| 36 | [The Model Catalog In Depth](textbook/chapters/36-the-model-catalog-in-depth.md) |
| 37 | [Submodule Deep Dives](textbook/chapters/37-submodule-deep-dives.md) |
| 96 | [Using the py-tidymodels skills](textbook/chapters/96-using-the-skills.md) |
| 105 | [What the skills can do, and when to use them](textbook/chapters/105-what-the-skills-can-do.md) |
| 97 | [How the skills are built and verified](textbook/chapters/97-how-the-skills-are-built-and-verified.md) |
| 90 | [The py-tidymodels skills repository](textbook/chapters/90-pytidymodels-skills-standalone.md) |

### Part X. Signals

| # | Chapter |
|---|---------|
| 51 | [Signals: Core Concepts](textbook/chapters/51-signals-core-concepts.md) |
| 52 | [Assessing Signals: Timing and Vintage](textbook/chapters/52-signal-assessment-timing-and-vintage.md) |
| 53 | [Commodity Signals: Refinery Margins and Natural Gas](textbook/chapters/53-commodity-signals-refinery-and-gas.md) |
| 54 | [Commodity Signals: Corn, Copper and the PSV-TTF Spread](textbook/chapters/54-commodity-signals-grains-metals-and-spreads.md) |
| 55 | [Bayesian Convergence Probability and Panel Operations](textbook/chapters/55-bayesian-convergence-and-panel-operations.md) |
| 76 | [Signals from a workflow](textbook/chapters/76-signals-from-a-workflow.md) |
| 77 | [Pictures of a signal panel](textbook/chapters/77-signals-plots-and-plot-config.md) |
| 78 | [Carry, half-life and overlapping horizons](textbook/chapters/78-signals-carry-half-life-and-inference.md) |
| 92 | [Cross-Sectional Ranks, Rank IC and Strategy-Return Metrics](textbook/chapters/92-ranking-signals-and-scoring-strategies.md) |
| 100 | [Simulating trades from a signal panel](textbook/chapters/100-simulating-trades-from-signals.md) |

### Part XI. Prescriptive optimisation

| # | Chapter |
|---|---------|
| 50 | [Choosing inputs for a fitted model](textbook/chapters/50-prescriptive-optimisation.md) |
| 56 | [Integer, categorical and fixed inputs](textbook/chapters/56-optimisation-input-types.md) |
| 57 | [Linear and callable constraints](textbook/chapters/57-optimisation-constraints.md) |
| 58 | [Exact solvers and search](textbook/chapters/58-optimisation-exact-vs-search.md) |
| 107 | [What kind of surface the fit has](textbook/chapters/107-surface-kind-trees-and-gams.md) |
| 106 | [Choosing slsqp, tree_milp, optuna or cma](textbook/chapters/106-choosing-a-solver.md) |
| 59 | [Expected signs and sign checks](textbook/chapters/59-optimisation-expected-signs.md) |
| 60 | [Per-refinery decisions with nested fits](textbook/chapters/60-optimisation-nested-groups.md) |
| 61 | [Margin against sulphur with desirability](textbook/chapters/61-optimisation-desirability.md) |
| 62 | [Refusals, extrapolation and what an optimum means](textbook/chapters/62-optimisation-refusals-and-limits.md) |
| 108 | [Reading an optimise result](textbook/chapters/108-reading-an-optimise-result.md) |
| 84 | [Planning a decision path over a horizon and sharing a budget](textbook/chapters/84-optimising-a-decision-path.md) |
| 87 | [Planning a refinery over a horizon](textbook/chapters/87-optimising-a-refinery-over-a-horizon.md) |
| 88 | [Gas pipeline location spreads](textbook/chapters/88-gas-pipeline-location-spreads.md) |
| 89 | [Gas storage injection and withdrawal](textbook/chapters/89-gas-storage-injection-and-withdrawal.md) |
| 99 | [Building an optimisation step by step with opt_spec](textbook/chapters/99-the-opt-spec-verb-api.md) |
| 109 | [Guards on the opt_spec grammar](textbook/chapters/109-opt-spec-guards.md) |
| 111 | [Which entry point to call](textbook/chapters/111-which-optimise-entry-point.md) |
| 110 | [Optimisation tools on the MCP server](textbook/chapters/110-mcp-optimisation-tools.md) |

### Part XII. Sensitivity analysis

| # | Chapter |
|---|---------|
| 34 | [Sensitivity analysis: how a fitted model responds to its inputs](textbook/chapters/34-sensitivity-analysis.md) |
| 112 | [Which question, which method](textbook/chapters/112-sensitivity-which-method.md) |
| 63 | [Effect curves: partial dependence, ICE and ALE](textbook/chapters/63-sensitivity-effect-curves.md) |
| 64 | [Shocks, tornadoes and elasticities](textbook/chapters/64-sensitivity-shocks-and-scenarios.md) |
| 65 | [Screening every input with Morris elementary effects](textbook/chapters/65-sensitivity-morris-screening.md) |
| 66 | [Finding interactions: 2-D PDP, 2-D ALE and the H-statistic](textbook/chapters/66-sensitivity-interactions.md) |
| 67 | [How much to trust an importance ranking](textbook/chapters/67-sensitivity-stability.md) |
| 68 | [Comparing sensitivity across models, workflow sets and groups](textbook/chapters/68-sensitivity-comparing-models.md) |
| 69 | [Recipes, time series and the limits of sensitivity](textbook/chapters/69-sensitivity-recipes-time-series-limits.md) |
| 113 | [Reading the caveat list](textbook/chapters/113-sensitivity-reading-caveats.md) |
| 114 | [Sensitivity on the fits a backtest kept](textbook/chapters/114-sensitivity-backtest-stored-fits.md) |
| 115 | [Permutation importance on a survival model](textbook/chapters/115-sensitivity-survival.md) |
| 116 | [Stories, the dashboard, and the MCP tools](textbook/chapters/116-sensitivity-story-dashboard-mcp.md) |
| 117 | [One winter stock draw](textbook/chapters/117-sensitivity-winter-plan.md) |

### Part XIII. Ensembles and model storytelling

| # | Chapter |
|---|---------|
| 20 | [Ensembles of models](textbook/chapters/20-ensembles-of-models.md) |
| 70 | [Stacking with out-of-fold predictions](textbook/chapters/70-stacking-out-of-fold.md) |
| 71 | [Blending, uncertainty and when a stack loses](textbook/chapters/71-stack-uncertainty-and-limits.md) |
| 27 | [Model storytelling and reporting](textbook/chapters/27-model-storytelling-and-reporting.md) |
| 72 | [Importance and relationships for stakeholders](textbook/chapters/72-story-importance-relationships.md) |
| 73 | [Diagnostics, counterfactuals and time-varying stories](textbook/chapters/73-story-diagnostics-counterfactuals.md) |
| 74 | [Comparing models with StorySet and variable reports](textbook/chapters/74-storyset-variable-reports.md) |
| 75 | [Reports and narrative safety](textbook/chapters/75-story-reports-narrative-safety.md) |

---

## Companion Notebooks

21 interactive Jupyter notebooks in [`textbook/notebooks/`](textbook/notebooks/) accompany chapters 1–21. Each notebook contains executable code matching the chapter examples.

---

## Related Resources

- **[Gap Analysis](textbook/gap_analysis.md)** — Detailed comparison of py-tidymodels vs. R tidymodels parity (~65% overall), package-by-package
- **[Review Report](textbook/review_report.md)** — Code correctness review of chapters 1–23 (17 fixes applied)
- **[Extras Review Report](textbook/review_report_extras.md)** — Review notes for chapters 24–32
- **[Quickstart Guides](../quickstart/)** — the root copies of the task guides
- **[Notebooks](textbook/notebooks/)** — the chapter notebooks
- **[CLAUDE.md](../CLAUDE.md)** — Authoritative API reference (parameter names, conventions)

---

## Package Map

| Package | Purpose | Key Entry Points |
|---------|---------|------------------|
| `py_hardhat` | Formula parsing, model matrices | `mold()`, `forge()`, `Blueprint` |
| `py_parsnip` | Unified model interface (44 models) | `linear_reg()`, `boost_tree()`, `arima_reg()`, ... |
| `py_rsample` | Data splitting and CV | `initial_time_split()`, `time_series_cv()`, `vfold_cv()` |
| `py_workflows` | Pipeline composition | `workflow()`, `.add_formula()`, `.add_recipe()`, `.add_model()`, `.fit()` |
| `py_recipes` | Feature engineering (139 steps) | `recipe()`, `.step_lag()`, `.step_normalize()`, `.step_dummy()`, ... |
| `py_yardstick` | Model metrics (25 metrics) | `rmse()`, `mae()`, `r_squared()`, `metric_set()` |
| `py_tune` | Hyperparameter tuning (7 methods) | `tune_grid()`, `tune_bayes()`, `tune_race_anova()`, `fit_resamples()` |
| `py_workflowsets` | Multi-model comparison | `WorkflowSet.from_cross()`, `.fit_resamples()`, `.rank_results()` |
| `py_bayes` | Bayesian inference (PyMC) | `linear_reg(engine="pymc")`, `poisson_bayes()`, `logistic_bayes()` |
| `py_interpret` | SHAP explanations | `wf_fit.explain()`, `wf_fit.explain_plot()` |
| `py_backtest` | Vintage backtesting | `VintageCV`, `BacktestResults` |
| `py_mlflow` | Experiment tracking | `save_model()`, `load_model()`, `ModelCard` |
| `py_visualize` | Interactive plots (Plotly) | `plot_forecast()`, `plot_residuals()`, `create_dashboard()` |
| `py_stacks` | Model ensembling | `stacks()`, `.add_candidates()`, `.blend_predictions()` |
| `py_story` | Model storytelling | `ModelStory`, `StorySet` |
| `py_reconcile` | Hierarchical reconciliation | `HierarchySpec`, `reconcile()`, `BottomUp`, `MinTrace` |
| `py_causal` | Causal inference | `causal_forest()` |

---

## API Quick Reference

```python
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
results = fit.evaluate(test, metrics=metric_set(rmse, mae))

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
folds = vfold_cv(train, v=5)
results = tune_grid(wf_t, resamples=folds, param_info={
    "trees": {"range": (50, 500), "type": "int"},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"},
    "tree_depth": {"range": (3, 10), "type": "int"},
}, grid=5, metrics=metric_set(rmse))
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
