# Chapter 1: Software for Modeling

![Part I opener: glowing layers of data tables stacked on a blueprint foundation with a small night owl on top.](../images/art/art-part01-foundations.jpg)

![Concept visual: modular packages orbiting a central core, like a toolbox exploded into parts.](../images/art/concept-ch01-ecosystem.jpg)

## Learning Objectives

- Understand the distinction between descriptive, inferential, and prediction models
- Recognize the "pit of success" philosophy that guides py-tidymodels design
- Map the py-tidymodels ecosystem to its component packages
- Identify which package handles each stage of the modeling workflow

## Types of Models

![Three model types: Descriptive models summarize patterns with smoothers, Inferential models test hypotheses with coefficients and confidence intervals, Prediction models maximize accuracy on unseen data](../images/ch01_model_types.png)

Statistical and machine learning models serve three broad purposes:

**Descriptive models** summarize data. A smoother through a scatterplot or a decomposition of a time series into trend, seasonal, and residual components are descriptive --- they help you see patterns but make no predictions and test no hypotheses. You fit them to the data you have, and the output is a visualization or summary statistic that says nothing about unseen observations.

**Inferential models** test hypotheses and quantify relationships. A linear regression that estimates the effect of advertising spend on sales, complete with confidence intervals and p-values, is inferential. The goal is understanding why. You care about which coefficients are statistically significant, whether the effect of price on demand is negative, and how large that effect is after controlling for confounders.

**Prediction models** maximize accuracy on unseen data. A gradient boosting model tuned on cross-validation folds to minimize RMSE is one. You may sacrifice interpretability for performance, and you evaluate success on held-out data rather than on coefficient significance. A 500-tree ensemble with no interpretable coefficients is perfectly acceptable if it generates the most accurate forecasts.

Most real modeling work blends these purposes. A sales forecasting project might use descriptive EDA to understand seasonality, an inferential model to confirm that promotion effects are statistically significant, and a prediction model to generate the actual forecasts. py-tidymodels supports all three.

The choice of model type shapes your entire workflow. Inferential models require careful variable selection and diagnostic checking. Prediction models require train/test splitting and cross-validation. Descriptive models may need neither. This textbook centers on the prediction workflow (the machinery of splitting, tuning, and evaluation), but the same tools support inferential analysis through coefficient extraction, p-values, and confidence intervals.

## The Pit of Success

![Pit of success: the easy sklearn path scales on every row then splits, leaking the holdout; a Workflow splits first, preps the recipe on train, and bakes test through the same Blueprint.](../images/ch01_pit_of_success.png)

Many modeling frameworks make it easy to do the wrong thing. Fitting on the full dataset, leaking future information into features, evaluating with training metrics --- these mistakes are one line of code away in raw scikit-learn or statsmodels.

py-tidymodels follows the **pit of success** philosophy: the easiest path through the API is the correct one. Specifically:

- **Immutable specifications** prevent accidental mutation of model configurations
- **Formula-based preprocessing** automatically handles categorical encoding and column alignment between training and prediction
- **Time-series-aware splitting** ensures chronological ordering is respected by default
- **Workflow composition** binds preprocessing and modeling together, preventing train/test leakage in feature engineering
- **Standardized outputs** return consistent DataFrames regardless of the underlying engine

You do not need to remember to call `fit_transform` on training data and `transform` on test data. The workflow handles it. You do not need to manually match columns between datasets. The blueprint handles it.

Consider the classic mistake of computing normalization parameters on the full dataset before splitting into train and test. In raw scikit-learn, nothing prevents this. It is a silent data leakage bug that inflates test metrics. In py-tidymodels, the `Workflow` object forces preprocessing to happen within the `fit()` call, using only the training data. The correct approach is automatic.

Another common pitfall is column mismatch between train and test data. If the training data has 28 neighborhoods and the test data has 25, dummy encoding produces different column counts. py-tidymodels' Blueprint records the exact column structure from training and enforces it during prediction, handling unseen levels gracefully rather than crashing or producing misaligned matrices.

## The py-tidymodels Ecosystem

![Package dependency map showing the four layers: Foundation (py-hardhat, py-parsnip, py-rsample), Processing (py-recipes, py-yardstick, py-workflows), Orchestration (py-tune, py-workflowsets), and Extensions (py-interpret, py-stacks, py-story, py-mlflow)](../images/ch01_package_dependency_map.png)

py-tidymodels is 23 importable packages. Each handles a specific concern in the modeling pipeline, and they compose together through a consistent interface.

![Style A: hardhat → parsnip → workflows → tune. Layer N may import 1..N-1; not a left-to-right pipeline.](../images/style-a/sa_ch01_eight_layers.png)

### Core Pipeline Packages

| Layer | Package | Purpose |
|-------|---------|---------|
| 0 | **py-core** | Foundation (`list_models`, `list_steps`). Imports no other `py_*` package |
| 1 | **py-hardhat** | Low-level data preprocessing (formula parsing, model matrices) |
| 2 | **py-parsnip** | Unified model interface (77 active model specs, 99 engine registrations on `import py_parsnip`) |
| 3 | **py-rsample** | Data splitting and resampling (train/test, cross-validation) |
| 4 | **py-workflows** | Compose preprocessing + model into a pipeline |
| 5 | **py-recipes** | Feature engineering (184 `step_*` methods; `py_core.list_steps()`) |
| 6 | **py-yardstick** | Scores with `metric` and `value` columns. Names in `DIAGNOSTIC_METRICS` are tests and stay out of ranking |
| 7 | **py-tune** | Hyperparameter tuning (7 optimization methods) |
| 8 | **py-workflowsets** | Multi-model comparison across preprocessing strategies |

### Extension Packages

| Package | Purpose |
|---------|---------|
| **py-bayes** | Bayesian inference with PyMC |
| **py-interpret** | SHAP-based model explanations |
| **py-backtest** | Vintage data backtesting |
| **py-mlflow** | Experiment tracking and model registry |
| **py-visualize** | Interactive Plotly visualizations and Dash dashboards |
| **py-stacks** | Model ensembling via stacking |
| **py-story** | Stakeholder-friendly model reports |
| **py-reconcile** | Hierarchical time series reconciliation |
| **py-causal** | Causal inference and treatment effects |
| **py-optimize** | Search decision variables on a fitted model (`optimize_inputs`). The fit stays put |
| **py-sensitivity** | Perturb a fitted model's inputs (`sensitivity`, `fit.sensitivity`). Part XII |
| **py-signals** | Fair value against the forward curve (`align`, `assess_signal`) |
| **py-mcp** | MCP server over the library (`python -m py_mcp`) |
| **py-skills_ai** | In-repo skills, workflows, hooks and evals |

### The Typical Workflow

A modeling project flows through the packages in a predictable order:

The layer figure above is the import rule: a higher layer may import a lower one. A fit does not walk that list from left to right. `Workflow.fit` calls hardhat's `mold()` on the training rows, preps the recipe there, then hands the matrix to the parsnip engine. rsample, tune and workflowsets repeat that pass.

```
Data → py-rsample (split) → py-recipes (features) → py-parsnip (model)
     → py-workflows (compose) → py-tune (search) → py-yardstick (evaluate)
     → py-workflowsets (compare)
```

In code, this looks like:

```python title="The pit-of-success path: split, recipe, workflow, metrics"
import pandas as pd
from py_rsample.initial_split import initial_time_split
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors
from py_parsnip.models.linear_reg import linear_reg
from py_workflows.workflow import workflow

# Daily German gas demand, weather as predictors (the dataset used from Chapter 2)
gas = pd.read_csv("_md/__data/european_gas_demand_weather_data.csv", parse_dates=["date"])
data = (
    gas[gas["country"] == "Germany"]
    .sort_values("date")
    .reset_index(drop=True)[["date", "gas_demand", "temperature", "wind_speed"]]
)

# 1. Split data
split = initial_time_split(data, prop=0.8, date_column="date")
train = split.training()
test = split.testing()

# 2. Define preprocessing
rec = (
    recipe(train, "gas_demand ~ .")
    .step_normalize(all_numeric_predictors())
)

# 3. Define model
model = linear_reg()

# 4. Compose into workflow
wf = workflow().add_recipe(rec).add_model(model)

# 5. Fit
fit = wf.fit(train)

# 6. Evaluate: score the held-out rows, then read the stats table
fit = fit.evaluate(test, inplace=True)
outputs, coefficients, stats = fit.extract_outputs()
print(stats[stats["split"] == "test"][["metric", "value"]].round(2).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   metric     value
     rmse 13990.55
      mae 11008.93
     mape    30.94
    smape    30.27
r_squared     0.32
      mda    54.30</div>

Each line uses exactly one package. The packages communicate through standard interfaces: DataFrames in, DataFrames out.

This composability is intentional. You can swap any layer without touching the others. Replace `linear_reg()` with `boost_tree()` and the rest of the code is unchanged. Replace the formula with a recipe and only the preprocessing section changes. Replace `initial_time_split()` with `vfold_cv()` and only the splitting layer is affected. This modularity is what makes it practical to explore dozens of configurations quickly.

## Package Map: What Lives Where

When you need to accomplish a specific task, here is where to look:

**"I need to split my data"** → `py_rsample`: `initial_time_split()`, `time_series_cv()`, `vfold_cv()`

**"I need to create features"** → `py_recipes`: `recipe()` with `.step_*()` methods (lag, rolling, normalize, dummy, PCA, etc.)

**"I need to fit a model"** → `py_parsnip`: `linear_reg()`, `rand_forest()`, `boost_tree()`, `arima_reg()`, etc.

**"I need to wrap preprocessing + model"** → `py_workflows`: `workflow()` with `.add_formula()` or `.add_recipe()` and `.add_model()`

**"I need to measure performance"** → `py_yardstick`: `rmse()`, `mae()`, `mape()`, `r_squared()`, `metric_set()`

**"I need to tune hyperparameters"** → `py_tune`: `tune_grid()`, `tune_bayes()`, `tune_race_anova()`, etc.

**"I need to compare many models"** → `py_workflowsets`: `WorkflowSet.from_cross()`, `.fit_resamples()`, `.rank_results()`

**"I need to explain my model"** → `py_interpret`: `.explain()`, `.explain_plot()` on fitted workflows

**"I need prediction intervals"** → `py_parsnip/py_workflows`: `.conformal_predict()` on fitted models/workflows

**"I need Bayesian estimation"** → `py_bayes`: `poisson_bayes()`, `logistic_bayes()`, hierarchical models with PyMC

**"I need to track experiments"** → `py_mlflow`: Auto-logging, model registry, deployment utilities

**"I need time series reconciliation"** → `py_reconcile`: Bottom-up, top-down, MinTrace, and optimal combination methods

## The Engine Abstraction

```mermaid
graph TD
    subgraph "Model Specification"
        S[boost_tree<br/>trees=500, tree_depth=6]
    end
    S --> E1[XGBoost Engine]
    S --> E2[LightGBM Engine]
    S --> E3[CatBoost Engine]
    style S fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style E1 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style E2 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style E3 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

![The engine abstraction: one model specification like boost_tree(trees=500) can be backed by XGBoost, LightGBM, or CatBoost engines with the same API](../images/ch01_engine_abstraction.png)

A critical design decision in py-tidymodels is the separation of **model specification** from **engine implementation**. When you write:

```python
from py_parsnip.models.boost_tree import boost_tree

model = boost_tree(trees=500, tree_depth=6)
```

You have specified *what* model you want (a gradient boosted tree with 500 trees and max depth 6) but not *which library* should fit it. The engine determines that:

```python
from py_parsnip.models.boost_tree import boost_tree

model_xgb = boost_tree(trees=500, tree_depth=6, engine="xgboost")
model_lgb = boost_tree(trees=500, tree_depth=6, engine="lightgbm")
model_cat = boost_tree(trees=500, tree_depth=6, engine="catboost")
```

All three specifications produce equivalent results through different backends. You can swap engines without changing any other code in your workflow. This is the power of the abstraction: your preprocessing, evaluation, and comparison code remains identical regardless of which library does the actual fitting.

The engine list is extensive. For linear models: scikit-learn and statsmodels. For gradient boosting: XGBoost, LightGBM, and CatBoost. For time series: statsmodels (ARIMA, ETS, VARMAX), Prophet, statsforecast (TBATS, Theta, Croston), NeuralProphet, and skforecast. For Bayesian models: PyMC. For causal inference: econml. `import py_parsnip` registers 99 (model type, engine) rows across 77 active spec files plus the deprecated `sarimax_reg`. `import py_bayes.engines` adds 4 rows (`linear_reg` / `pymc`, `linear_reg` / `pymc_hierarchical`, `poisson_bayes`, `logistic_bayes`), 103 in total. Chapter 6 prints both counts from `list_engines()`.

This matters practically. If your production environment cannot install XGBoost, switch to LightGBM with a one-word change. If you need p-values from a linear regression that scikit-learn does not provide, switch to the statsmodels engine. The rest of your pipeline --- data splitting, feature engineering, evaluation, comparison --- stays exactly the same.

> **Coming from R?** This mirrors exactly how R's parsnip works. `set_engine("xgboost")` becomes `engine="xgboost"` in the constructor. The philosophy is identical.

## Immutability by Design

Model specifications in py-tidymodels are **immutable**. Once created, they cannot be modified in place:

```python
from py_parsnip.models.linear_reg import linear_reg

model = linear_reg()
# model.penalty = 0.1  # This would raise an error

# Instead, create a new specification
model_ridge = linear_reg(penalty=0.1)
```

This prevents a class of subtle bugs where a shared model object is accidentally modified in one part of a pipeline, affecting other parts. Workflows, recipes, and blueprints follow the same principle.

> **py-tidymodels Extra:** Immutability is enforced through frozen dataclasses and `MappingProxyType` for dictionary attributes. This is stricter than R's tidymodels, where specifications are mutable R lists. The Python implementation makes it impossible to accidentally mutate a shared specification.

## Connections to the Broader Python Ecosystem

py-tidymodels does not replace scikit-learn, statsmodels, or XGBoost. It wraps them. The underlying engines are the same libraries you already know, with years of use behind them. What py-tidymodels adds is:

1. **A unified interface** across all engines (one `fit()` / `predict()` / `extract_outputs()` for everything)
2. **Composable pipelines** that bind preprocessing and modeling (preventing leakage by construction)
3. **Standardized outputs** (the three-DataFrame pattern: outputs, coefficients, stats)
4. **Multi-model comparison** infrastructure (WorkflowSet, fit_resamples, tune_grid)

If you already have a working scikit-learn pipeline, you do not need to migrate. py-tidymodels shines when you are comparing multiple models, engineering features for time series, or building workflows that need consistent preprocessing across train and test data. It is designed around the workflow.

## Who Is This Book For?

This textbook assumes you are a Python data scientist who is comfortable with pandas and numpy (Chapter 2 provides a refresher). You may be:

- An analyst moving from ad-hoc modeling to systematic workflow management
- An R user migrating from tidymodels who wants the same ergonomics in Python
- A scikit-learn user who wants better tooling for time series, model comparison, and feature engineering
- A team lead standardizing your team's modeling approach

No prior experience with R or tidymodels is required. Every concept is explained from first principles with Python code.

## Summary

py-tidymodels is 23 packages, built so the safe path is the short path. A project still splits with py-rsample, builds features with py-recipes, picks a spec in py-parsnip, binds them in py-workflows, searches with py-tune, and scores with py-yardstick. The extension table above is the rest (Bayes, sensitivity, signals, the MCP server, and the in-repo skills).

The engine argument is the library that fits the spec. Swap `engine=` and leave the surrounding code alone. Specs are frozen. `extract_outputs()` returns the same three frames across those specs, and `import py_parsnip` registers 99 (model type, engine) rows.

## Exercises

1. **Package Mapping**: For each of the following tasks, identify which py-tidymodels package you would use: (a) computing RMSE on test data, (b) creating lag features, (c) performing 5-fold cross-validation, (d) fitting an ARIMA model, (e) comparing 10 different model specifications.

2. **Engine Exploration**: Import `boost_tree` from `py_parsnip.models.boost_tree`. Create three specifications using the `"xgboost"`, `"lightgbm"`, and `"catboost"` engines. What default parameters differ between them?

3. **Immutability Check**: Create a `linear_reg()` specification and attempt to modify its attributes directly. What error do you get? How would you create a modified version instead?

4. **Workflow Sketch**: Write pseudocode (or real code) for a complete modeling pipeline that loads a CSV, splits chronologically, engineers features, fits a model, and evaluates on the test set. Identify which py-tidymodels package each line uses.
