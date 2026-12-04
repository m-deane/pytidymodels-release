# Quick Start Guide

This guide will get you started with py-tidymodels in 5 minutes.

## Basic Regression

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
frame = pd.DataFrame({
    "price": rng.uniform(1, 100, 40),
    "advertising": rng.uniform(1, 50, 40),
    "sales": rng.uniform(50, 200, 40),
})
train = frame.iloc[:30]
test = frame.iloc[30:]

wf = (
    workflow()
    .add_formula("sales ~ price + advertising")
    .add_model(linear_reg())
)
wf_fit = wf.fit(train).evaluate(test, inplace=True)
outputs, coefs, stats = wf_fit.extract_outputs()

print(coefs[["variable", "coefficient", "p_value"]])
test_stats = stats[stats["split"] == "test"]
print(test_stats[test_stats["metric"].isin(["rmse", "mae", "r_squared"])])
```

## Time Series Forecasting

Prophet is constructed here and printed. Fitting it needs the optional `prophet` package, which this environment does not install, so the fence stops at the spec.

```python
import numpy as np
import pandas as pd
from py_parsnip import prophet_reg
from py_rsample import initial_time_split, testing, training

rng = np.random.default_rng(1)
months = pd.date_range("2020-01-01", periods=36, freq="MS")
frame = pd.DataFrame({
    "date": months,
    "sales": 100 + np.arange(36) * 0.8 + rng.normal(0, 1, 36),
    "promotion": rng.integers(0, 2, 36),
})
split = initial_time_split(
    frame,
    date_column="date",
    train_start="2020-01-01",
    train_end="2022-03-01",
    test_start="2022-04-01",
    test_end="2022-12-01",
)
train = training(split)
test = testing(split)
print(len(train), len(test))

spec = prophet_reg(
    growth="linear",
    n_changepoints=10,
    seasonality_prior_scale=10.0,
    seasonality_mode="additive",
)
print(spec)
```

## Robust and Specialised Regression Models

```python
import numpy as np
import pandas as pd
from py_parsnip import bayesian_ridge, glm, huber_reg, quantile_reg, robust_reg

rng = np.random.default_rng(2)
n = 40
frame = pd.DataFrame({
    "price": rng.uniform(1, 20, n),
    "advertising": rng.uniform(1, 10, n),
    "sales": rng.uniform(20, 80, n),
    "num_events": rng.integers(0, 8, n),
})
frame["above_median"] = (frame["sales"] >= frame["sales"].median()).astype(int)
train = frame.iloc[:30]

bayesian_ridge().fit(train, "sales ~ price + advertising")
huber_reg(epsilon=1.35).fit(train, "sales ~ price + advertising")
quantile_reg(quantile=0.9).fit(train, "sales ~ price + advertising")
robust_reg(m_estimator="huber").fit(train, "sales ~ price + advertising")

glm(family="gaussian").fit(train, "sales ~ price + advertising")
glm(family="poisson").fit(train, "num_events ~ price + advertising")
glm(family="gamma", link="log").fit(train, "sales ~ price + advertising")
glm(family="binomial").fit(train, "above_median ~ price + advertising")
glm(family="tweedie").fit(train, "sales ~ price + advertising")
fit = glm(family="negative_binomial").fit(train, "num_events ~ price + advertising")
outputs, coefficients, stats = fit.extract_outputs()
print(stats.loc[stats["metric"] == "rmse", ["split", "value"]])
```

## Feature Engineering with Recipes

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

rng = np.random.default_rng(3)
n = 40
frame = pd.DataFrame({
    "price": rng.uniform(1, 20, n),
    "advertising": rng.uniform(1, 10, n),
    "category": rng.choice(["a", "b"], n),
    "sales": rng.uniform(20, 80, n),
})
frame.loc[0, "price"] = np.nan
train = frame.iloc[:30].copy()
test = frame.iloc[30:].copy()

rec = (
    recipe("sales ~ price + advertising + category", train)
    .step_impute_median()
    .step_normalize()
    .step_dummy(["category"])
    .step_interact([("price", "advertising")])
)
prepped = rec.prep(train)
train_processed = prepped.bake(train)
test_processed = prepped.bake(test)

wf = workflow().add_formula("sales ~ .").add_model(linear_reg())
fit = wf.fit(train_processed).evaluate(test_processed, inplace=True)
outputs, coefs, stats = fit.extract_outputs()
print(outputs[["actuals", "fitted"]].head())
```

## Hyperparameter Tuning

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import finalize_workflow, grid_regular, tune, tune_grid
from py_workflows import workflow
from py_yardstick import metric_set, r_squared, rmse

rng = np.random.default_rng(4)
n = 36
frame = pd.DataFrame({
    "price": rng.uniform(1, 20, n),
    "advertising": rng.uniform(1, 10, n),
    "sales": 10 + rng.uniform(1, 20, n) + rng.normal(0, 1, n),
})
train = frame.iloc[:28]

spec = linear_reg(penalty=tune(), mixture=tune())
wf = workflow().add_formula("sales ~ price + advertising").add_model(spec)
grid = grid_regular(
    {
        "penalty": {"range": (0.01, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
    },
    levels=2,
)
folds = vfold_cv(train, v=3)
results = tune_grid(wf, resamples=folds, grid=grid, metrics=metric_set(rmse, r_squared))
best = results.select_best("rmse", maximize=False)
print(best)
final_fit = finalize_workflow(wf, best).fit(train)
print(final_fit.extract_outputs()[2].query("metric == 'rmse'"))
```

## Multi-Model Comparison

```python
import numpy as np
import pandas as pd
from py_parsnip import boost_tree, linear_reg, rand_forest
from py_rsample import vfold_cv
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, rmse

rng = np.random.default_rng(5)
n = 36
frame = pd.DataFrame({
    "price": rng.uniform(1, 20, n),
    "advertising": rng.uniform(1, 10, n),
    "sales": 15 + rng.normal(0, 2, n) + np.arange(n) * 0.1,
})
train = frame.iloc[:28]

formulas = [
    "sales ~ price + advertising",
    "sales ~ price + advertising + I(price * advertising)",
]
models = [
    linear_reg(),
    rand_forest(trees=10),
    boost_tree(trees=10, tree_depth=2),
]
wf_set = WorkflowSet.from_cross(formulas=formulas, models=models)
results = wf_set.fit_resamples(
    resamples=vfold_cv(train, v=2),
    metrics=metric_set(rmse, mae),
)
top_models = results.rank_results(metric="rmse", n=3)
print(top_models[["wflow_id", "rmse_mean", "mae_mean"]])
best_wf = wf_set[top_models.iloc[0]["wflow_id"]]
best_fit = best_wf.fit(train)
print(best_fit.extract_spec_parsnip())
```

## Model Stacking

```python
import numpy as np
import pandas as pd
from py_parsnip import boost_tree, linear_reg, rand_forest
from py_stacks import stacks

rng = np.random.default_rng(6)
n = 36
frame = pd.DataFrame({
    "price": rng.uniform(1, 20, n),
    "advertising": rng.uniform(1, 10, n),
    "sales": 20 + rng.normal(0, 2, n),
})
train = frame.iloc[:28].copy()
test = frame.iloc[28:].copy()

fit1 = linear_reg().fit(train, "sales ~ price + advertising")
fit2 = rand_forest(trees=15).fit(train, "sales ~ price + advertising")
fit3 = boost_tree(trees=15, tree_depth=2).fit(train, "sales ~ price + advertising")

def candidate(fit):
    return pd.DataFrame({
        ".pred": fit.predict(train)[".pred"].to_numpy(),
        "actual": train["sales"].to_numpy(),
    })

stack_fit = (
    stacks()
    .add_candidates(candidate(fit1), name="linear_reg", fitted_models={"linear_reg": fit1})
    .add_candidates(candidate(fit2), name="rand_forest", fitted_models={"rand_forest": fit2})
    .add_candidates(candidate(fit3), name="boost_tree", fitted_models={"boost_tree": fit3})
    .blend_predictions(penalty=0.1, mixture=0.5, non_negative=True)
)
print(stack_fit.get_model_weights())
print(stack_fit.predict(test).head())
```

## Conformal Prediction Intervals

`WorkflowFit.conformal_predict` returns the interval columns. `conformal_alpha` is accepted by the parsnip fit's `extract_outputs`, so the workflow fit is unwrapped first.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(7)
n = 36
frame = pd.DataFrame({
    "price": rng.uniform(1, 20, n),
    "advertising": rng.uniform(1, 10, n),
    "sales": 20 + rng.normal(0, 2, n),
})
train = frame.iloc[:28]
test = frame.iloc[28:]

fit = (
    workflow()
    .add_formula("sales ~ price + advertising")
    .add_model(linear_reg())
    .fit(train)
    .evaluate(test, inplace=True)
)
conformal_preds = fit.conformal_predict(test, alpha=0.05)
print(conformal_preds[[".pred", ".pred_lower", ".pred_upper"]])
outputs, coefs, stats = fit.extract_fit_parsnip().extract_outputs(conformal_alpha=0.05)
print(outputs[[".pred_lower", ".pred_upper"]].head())
```

## Advanced Tuning Methods

Iterations for Bayesian search belong on `BayesControl`. `tune_bayes` has no `iter` argument.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import BayesControl, control_race, grid_regular, tune, tune_bayes, tune_race_anova
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(8)
n = 36
frame = pd.DataFrame({
    "price": rng.uniform(1, 20, n),
    "advertising": rng.uniform(1, 10, n),
    "sales": 12 + np.arange(n) * 0.05 + rng.normal(0, 1, n),
})
train = frame.iloc[:28]
wf = (
    workflow()
    .add_formula("sales ~ price + advertising")
    .add_model(linear_reg(penalty=tune(), mixture=tune()))
)
folds = vfold_cv(train, v=3)
grid = grid_regular(
    {
        "penalty": {"range": (0.01, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
    },
    levels=2,
)
race = tune_race_anova(
    wf,
    resamples=folds,
    grid=grid,
    metrics=metric_set(rmse),
    control=control_race(burn_in=2, alpha=0.05, randomize=True),
)
print(race.select_best("rmse", maximize=False))

bayes = tune_bayes(
    wf,
    resamples=folds,
    param_info={
        "penalty": {"range": (0.01, 1.0), "trans": "log"},
        "mixture": {"range": (0.0, 1.0)},
    },
    metrics=metric_set(rmse),
    control=BayesControl(
        n_iter=2,
        n_initial=2,
        acquisition="ei",
        kappa=2.576,
        xi=0.01,
        no_improve=2,
    ),
    seed=8,
)
print(bayes.select_best("rmse", maximize=False))
```

## Next Steps

* [concepts](concepts.md) - Learn core concepts and architecture
* [time series](time_series.md) - Deep dive into time series modeling
* [recipes](recipes.md) - Master feature engineering with recipes
* [bayesian](bayesian.md) - Bayesian modeling with PyMC
* [interpretability](interpretability.md) - Model explanations with SHAP
* [conformal](conformal.md) - Distribution-free prediction intervals
* [parsnip](../api/parsnip.md) - 78 model spec files (77 active, and the deprecated sarimax_reg)
* [basic regression](../examples/basic_regression.md) - More detailed examples
