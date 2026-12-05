# Chapter 77: Advanced Feature Selection

> **Deep dive:** for every selection step with an executed example and a master table, see [Chapter 69](150-feature-selection-deep-dive-catalogue.md) and Chapters 70 to 76.

This chapter is the **method catalog**. For the when-to-use playbook, Spatial Hub templates, regularization / RL-GA / remaining causal screens, see [Chapter 68](47-feature-selection-playbook.md). Genetic-algorithm operators live in [Chapter 78](33-genetic-algorithm-feature-selection.md). Agentic *formula* search lives in [Chapter 89](48-agentic-workflows.md) and is no select step.

![Style A: filter then screen then search then bake. Prep on train only.](../images/style-a/sa_ch25_select_ladder.png)

## Learning Objectives

- Understand the landscape of feature selection strategies and when to apply each
- Apply supervised selection methods: SHAP, permutation importance, Boruta, and RFE
- Use statistical filters: VIF for multicollinearity and p-value thresholding
- Implement causal selection with PCMCI, VARLiNGAM, and Granger causality
- Tune feature subsets with genetic algorithms (single- and multi-objective NSGA-II)
- Combine methods with ensemble, consensus, and meta-aggregator steps
- Detect and adapt to structural breaks with regime-aware selection

## The Feature Selection Landscape

Feature selection is the process of identifying which predictors actually contribute to a model's performance and which are noise, redundancy, or distraction. In py-tidymodels, feature selection steps are part of the recipe pipeline --- they run during `prep()` on training data and then filter columns during `bake()` on new data.

The selection methods available in py-tidymodels fall into several categories:

| Category | Methods | Speed | Interpretability |
|----------|---------|-------|-----------------|
| Filter (statistical) | VIF, p-value, variance, correlation | Fast | High |
| Supervised (model-based) | SHAP, permutation, Boruta, RFE | Moderate | High |
| Causal | PCMCI, VARLiNGAM, Granger | Moderate | Very high |
| Optimization | Genetic algorithm (GA, NSGA-II) | Slow | Moderate |
| Ensemble | Voting, Borda, consensus Boruta | Slow | Very high |
| Meta | Aggregator, screening, regime-aware | Varies | High |

All selection steps follow the same interface: they are called as methods on a `Recipe` object and return the recipe for method chaining.

![Style A: Filter / Wrapper / Causal / Evolve. Match the question to the step.](../images/style-a/sa_ch25_when_filter.png)

![Feature Selection Method Comparison](../images/ch25_method_comparison.png)

The heatmap above shows which features each method selects. Green cells with circles indicate selected features; grey crosses indicate excluded features. Methods often agree on core predictors (temperature, price, lag_1) but diverge on borderline features, motivating ensemble approaches.

```mermaid
graph TD
    FS[Feature Selection] --> STAT[Statistical Filters<br/>VIF, correlation, p-value]
    FS --> SUP[Supervised<br/>Boruta, RFE, permutation]
    FS --> CAUS[Causal<br/>PCMCI, Granger, VARLiNGAM]
    FS --> OPT[Optimization<br/>Genetic Algorithm, NSGA-II]
    FS --> ENS[Ensemble<br/>Consensus voting]
    style STAT fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style SUP fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style CAUS fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
    style OPT fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style ENS fill:#43222E,stroke:#F07178,color:#E6EDF7
```

## Statistical Filter Methods

### Variance Inflation Factor (`step_vif`)

Multicollinearity --- when predictors are highly correlated with each other --- inflates standard errors and makes coefficients unreliable. The Variance Inflation Factor quantifies this: a VIF of 1 means no collinearity, while a VIF of 10 means that predictor's variance is inflated 10x due to correlation with other features.

`step_vif()` iteratively removes the highest-VIF feature until all remaining features fall below the threshold:

The examples in this chapter assume a data frame named `data` with the outcome and the candidate predictors. Most of them are call patterns with illustrative column names; the first block builds a small seeded frame so the VIF output below is real. `wind_chill` and `heat_index` are noisy functions of `temperature`, so the three columns are close to collinear.

```python
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe

rng = np.random.default_rng(42)
n = 400
temperature = rng.normal(15, 8, n)
humidity = rng.uniform(30, 90, n)
wind_speed = rng.gamma(2.0, 2.0, n)
price = rng.normal(10, 2, n)
data = pd.DataFrame({
    "temperature": temperature,
    "humidity": humidity,
    "wind_speed": wind_speed,
    "price": price,
    "wind_chill": temperature - 0.7 * wind_speed + rng.normal(scale=0.2, size=n),
    "heat_index": temperature + 0.05 * humidity + rng.normal(scale=0.2, size=n),
    "noise": rng.normal(size=n),
})
data["sales"] = 100 + 2.0 * data["temperature"] - 4.0 * data["price"] + 0.3 * data["humidity"] + rng.normal(scale=3.0, size=n)

rec = (
    recipe(data, "sales ~ .")
    .step_vif(threshold=5.0, outcome="sales")
)

prepped = rec.prep(data)
baked = prepped.bake(data)
step = prepped.prepared_steps[-1]
print("removed:", step._removed_features)
print("remaining:", [c for c in baked.columns if c != "sales"])
```

```text
removed: ['temperature', 'wind_chill']
remaining: ['humidity', 'wind_speed', 'price', 'heat_index', 'noise']
```

The step dropped `temperature` first (its VIF was above 2,900) and `wind_chill` next, then stopped because every remaining column was under 5. It kept `heat_index`, which stands in for the dropped `temperature`. VIF only sees the predictors, so it does not know `temperature` drives sales while `noise` does not.

![Horizontal bar chart on a log axis of the variance inflation factor for seven columns. temperature and wind_chill have bars in the hundreds and thousands, in red; the other five columns sit at about 1 in teal. A dashed line marks the threshold of 5.](../images/ch25_vif_scores.png)

*VIF per column from the `step_vif` run above (synthetic frame, seed 42). Red bars are the dropped columns, shown at the value that got them dropped.*

The signature:

```python
recipe.step_vif(
    threshold: float = 10.0,
    columns: Optional[Union[str, List[str], Callable]] = None,
    outcome: Optional[str] = None,
    method: str = "standard",
    skip: bool = False,
    id: Optional[str] = None,
)
```

- `threshold`: VIF cutoff. Common choices are 5 (stringent) or 10 (moderate). Default is 10.
- `outcome`: Name of the outcome variable, excluded from VIF computation.
- `columns`: Which columns to check. Defaults to all numeric columns.
- `method`: `"standard"` (default) computes the classical VIF; `"ts"` uses HAC-corrected (Newey-West) auxiliary regressions for serially correlated data.

How `method="standard"` computes the values: the step standardizes the candidate columns and inverts their correlation matrix once per pass. The diagonal of that inverse is the VIF of every column at once, so a pass costs one `p × p` inversion rather than `p` separate auxiliary OLS fits. The numbers match statsmodels' `variance_inflation_factor`; the iterative loop (drop the highest-VIF column, recompute, repeat) is unchanged. If a column is constant, or the inverse fails or gives a non-finite or negative value, the step falls back to the per-column statsmodels routine for that pass. An exactly collinear set does not trigger the fallback: it returns very large finite VIFs, which the threshold then removes. `method="ts"` still runs one HAC regression per column.

After preparation, the step exposes `_vif_scores` (VIF for each feature) and `_removed_features` (which features were dropped).

> **py-tidymodels Extra:** py-tidymodels uses the short name `step_vif` (not `step_select_vif`). This convention applies to several selection steps: `step_vif`, `step_boruta`, `step_rfe`, `step_pvalue`.

### P-Value Filtering (`step_pvalue`)

This step fits a linear model and drops features whose coefficients are not statistically significant. It applies **Benjamini-Yekutieli (BY) FDR correction** by default to control the false discovery rate under arbitrary test-statistic dependence:

```python
rec = (
    recipe(data, "sales ~ .")
    .step_pvalue(threshold=0.05, outcome="sales")
    # fdr_method='by' is the default — BY-FDR corrects for multiple comparisons
    # under arbitrary dependence between test statistics (e.g. correlated predictors)
)
```

The `fdr_method` parameter controls how p-values are adjusted:

- `'by'` (**default**): Benjamini-Yekutieli: valid under **arbitrary** dependence between test statistics. Recommended whenever predictors are correlated (standard in time series).
- `'bh'`: Benjamini-Hochberg: less conservative, but only valid under independence or positive dependence. **Deprecated** (emits `DeprecationWarning`).
- `None`: No FDR correction: `threshold` is applied directly to raw p-values.

```python
# No FDR correction (for backward compatibility with pre-v1.0 behavior)
rec = (
    recipe(data, "sales ~ .")
    .step_pvalue(threshold=0.05, outcome="sales", fdr_method=None)
)
```

> **Why BY over BH?** OLS p-values for correlated predictors are positively dependent. BH assumes independence or positive dependence, which is met here, but BY is valid under *any* dependence structure and adds only a modest correction factor. For time series, where predictors are routinely autocorrelated with each other, BY is the safer default.

Features with adjusted p-values above the threshold are removed. This is a simple, fast filter that works well as a first pass, though it only captures linear relationships.

### Stepwise Regression (`step_select_stepwise`)

Stepwise selection adds or removes features one at a time based on an information criterion (AIC or BIC):

```python
rec = (
    recipe(data, "sales ~ .")
    .step_select_stepwise(
        outcome="sales",
        direction="both",   # "forward", "backward", or "both"
        criterion="aic",     # "aic" or "bic"
    )
)
```

Forward selection starts with no features and adds the most informative one at each step. Backward elimination starts with all features and removes the least useful. Bidirectional (`"both"`) combines the two approaches.

## Supervised Selection Methods

Supervised methods evaluate each feature's contribution by measuring its impact on model performance. They are more powerful than statistical filters but require fitting models, making them slower.

### SHAP-Based Selection (`step_select_shap`)

SHAP (SHapley Additive exPlanations) values provide a theoretically grounded measure of feature importance. This step trains a model, computes SHAP values, and retains the most important features:

```python
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=100, random_state=42)

rec = (
    recipe(data, "price ~ .")
    .step_select_shap(
        outcome="price",
        model=rf,
        top_n=10,
        cv_folds=5,
        cv_type="timeseries",
    )
)
```

The full signature:

```python
recipe.step_select_shap(
    outcome: str,
    model: Any,                    # sklearn-compatible estimator
    threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    top_p: Optional[float] = None,
    cv_folds: int = 5,
    cv_type: str = "timeseries",   # "timeseries", "blocked", or "kfold"
    cv_gap: int = 0,
    shap_samples: Optional[int] = None,
    random_state: Optional[int] = None,
)
```

**Key design decisions:**

- `cv_type` defaults to `"timeseries"`, which uses expanding-window cross-validation. This prevents temporal data leakage that would occur with standard k-fold CV on time series data. SHAP values are computed on CV test sets and averaged across folds.
- `top_n`, `threshold`, and `top_p` are mutually exclusive ways to determine how many features to keep. `top_n=10` keeps exactly 10 features. `threshold=0.01` keeps all features with mean absolute SHAP value above 0.01. `top_p=0.5` keeps the top half.
- The `model` parameter accepts any sklearn-compatible estimator. Tree-based models use the fast `TreeExplainer`; other models fall back to `KernelExplainer` (slower but universal).

> **py-tidymodels Extra:** The automatic time series CV in `step_select_shap` and `step_select_permutation` (via `cv_type="timeseries"`) is a py-tidymodels-specific feature designed to prevent data leakage in temporal datasets. This has no equivalent in R's recipes.

### Permutation Importance (`step_select_permutation`)

Permutation importance measures each feature's contribution by shuffling its values and observing the drop in model performance. It is model-agnostic and does not rely on model internals:

```python
from sklearn.ensemble import GradientBoostingRegressor

gbr = GradientBoostingRegressor(n_estimators=100, random_state=42)

rec = (
    recipe(data, "demand ~ .")
    .step_select_permutation(
        outcome="demand",
        model=gbr,
        top_n=15,
        n_repeats=10,
        cv_type="timeseries",
        n_jobs=-1,
    )
)
```

The step trains the model on each CV fold's training data, then computes permutation importance on the test data. Features are ranked by mean importance across folds and repeats. The `n_jobs=-1` parameter enables parallel permutation computation within each fold.

![Permutation Feature Importance](../images/ch25_permutation_importance.png)

The horizontal bar chart shows permutation importance with error bars from repeated shuffling. Green bars exceed the significance threshold (dashed line), indicating features with reliable contribution to prediction. Orange and red bars represent marginal or negligible features.

### Boruta Algorithm (`step_boruta`)

Boruta is a wrapper method that creates "shadow features" (randomly shuffled copies of each real feature), trains a random forest, and iteratively tests whether each real feature is significantly more important than the best shadow feature. Features that consistently beat the shadow threshold are "confirmed"; those that do not are "rejected."

```python
rec = (
    recipe(data, "sales ~ .")
    .step_boruta(outcome="sales", max_iter=100, random_state=42)
)
```

Boruta provides a clear three-way classification (confirmed, rejected, tentative) and is generally considered one of the most reliable selection methods, though it requires a random forest fit and can be slow on wide datasets.

### Recursive Feature Elimination (`step_rfe`)

RFE trains a model, removes the least important feature, retrains, and repeats until the desired number of features remains:

```python
rec = (
    recipe(data, "target ~ .")
    .step_rfe(outcome="target", n_features=10)
)
```

RFE is most effective with models that provide feature importance scores (e.g., linear models via coefficients, tree models via impurity-based importance).

## Causal Selection Methods

Standard feature selection picks predictors that *correlate* with the outcome. Causal selection methods go further, attempting to identify features that have a *causal* relationship --- critical for interpretation and decision-making.

### Granger Causality (`step_select_granger`)

Granger causality tests whether past values of a feature help predict the outcome beyond what the outcome's own past values provide. It is specifically designed for time series:

```python
rec = (
    recipe(data, "demand ~ .")
    .step_select_granger(
        outcome="demand",
        max_lag=5,
        alpha=0.05,
    )
)
```

Features whose lagged values Granger-cause the outcome (at the specified significance level) are retained. This is particularly useful for identifying leading indicators in economic or operational time series.

### PCMCI (`step_select_pcmci`)

PCMCI (Peter and Clark Momentary Conditional Independence) is a constraint-based causal discovery algorithm that identifies direct causal links in time series while controlling for confounders:

```python
rec = (
    recipe(data, "target ~ .")
    .step_select_pcmci(
        outcome="target",
        tau_max=3,       # longest lag to test
        pc_alpha=0.05,   # significance level for the conditional-independence tests
        top_n=10,        # keep at most 10 drivers
    )
)
```

The lag argument is `tau_max` (the longest lag searched) and the significance level is `pc_alpha`; `method="parcorr"` is the default independence test. PCMCI is more sophisticated than Granger causality --- it can distinguish direct causes from indirect ones (where A causes B which causes C, PCMCI correctly identifies B as the direct cause of C and rules out A).

### VARLiNGAM (`step_select_varlingam`)

VARLiNGAM identifies causal structure in time series by exploiting non-Gaussianity in the data. It assumes a linear model with non-Gaussian errors:

```python
rec = (
    recipe(data, "target ~ .")
    .step_select_varlingam(outcome="target", lags=3, top_n=10)
)
```

When the non-Gaussianity assumption holds, VARLiNGAM can identify causal direction (X causes Y vs. Y causes X), which Granger causality cannot do.

> **py-tidymodels Extra:** The causal selection steps (`step_select_pcmci`, `step_select_varlingam`, `step_select_granger`) integrate causal discovery algorithms directly into the recipe pipeline. This is unique to py-tidymodels and has no R recipes equivalent.

## Genetic Algorithm Selection

For the most thorough (and computationally expensive) approach, the genetic algorithm step searches the space of all possible feature subsets:

```python
from py_parsnip.models.linear_reg import linear_reg

rec = (
    recipe(data, "sales ~ .")
    .step_select_genetic_algorithm(
        outcome="sales",
        model=linear_reg(),
        metric="rmse",
        maximize=False,
        population_size=50,
        generations=100,
        mutation_rate=0.1,
        crossover_rate=0.8,
        cv_folds=5,
        random_state=42,
        verbose=True,
    )
)
```

The full signature:

```python
recipe.step_select_genetic_algorithm(
    outcome: str,
    model: Any,
    columns: Optional[Union[List[str], Callable]] = None,
    metric: str = "rmse",
    maximize: bool = False,
    top_n: Optional[int] = None,
    constraints: Optional[Dict[str, Dict[str, Any]]] = None,
    mandatory_features: Optional[List[str]] = None,
    forbidden_features: Optional[List[str]] = None,
    population_size: int = 50,
    generations: int = 100,
    mutation_rate: float = 0.1,
    crossover_rate: float = 0.8,
    cv_folds: int = 5,
    use_nsga2: bool = False,
    nsga2_objectives: Optional[List[str]] = None,
    random_state: Optional[int] = None,
    verbose: bool = False,
)
```

**How it works:** Each individual in the population is a binary chromosome where each gene represents whether a feature is included (1) or excluded (0). The fitness function trains the specified model on the selected features, evaluates it via cross-validation, and returns the metric score. The GA evolves the population through selection, crossover, and mutation over many generations.

### Constraints

The `constraints` parameter adds soft penalties for statistical violations:

```python
rec = (
    recipe(data, "sales ~ .")
    .step_select_genetic_algorithm(
        outcome="sales",
        model=linear_reg(),
        constraints={
            "vif": {"max": 5.0},
            "p_value": {"max": 0.05, "method": "bonferroni"},
            "coef_stability": {"min": 0.7, "method": "cv", "cv_folds": 5},
        },
        mandatory_features=["price"],
        forbidden_features=["internal_id"],
    )
)
```

Constraints act as soft penalties and never as hard filters. The GA penalizes solutions that violate constraints but may still select them if the performance benefit outweighs the penalty. For strict enforcement, increase penalty weights or use post-selection filtering.

### Multi-Objective Optimization (NSGA-II)

When you want to balance multiple competing objectives simultaneously --- say, minimize RMSE while also minimizing the number of features --- NSGA-II produces a Pareto frontier of non-dominated solutions:

```python
rec = (
    recipe(data, "sales ~ .")
    .step_select_genetic_algorithm(
        outcome="sales",
        model=linear_reg(),
        metric="r_squared",
        maximize=True,        # see the note below on minimised metrics
        use_nsga2=True,
        nsga2_objectives=["performance", "sparsity"],
        population_size=100,  # Must be even for NSGA-II
        generations=200,
    )
)
```

The objective names are `"performance"`, `"sparsity"` (number of features) and `"cost"`; any other name, such as `"rmse"` or `"n_features"`, raises `ValueError` when the step is built. In this version the `"performance"` objective points the wrong way for a minimised metric: with `metric="rmse"` and `maximize=False` a run on a seeded 24-predictor frame with four true drivers returned a Pareto set whose best RMSE was about 4.0 and chose a ten-column subset of noise columns (RMSE 3.9 against 0.98 for the four true drivers), while `metric="r_squared"` with `maximize=True` chose the three strongest drivers. Chapter 78 shows the check. Until that is fixed, give NSGA-II a metric that is maximised.

The result is a set of solutions ranging from "few features, moderate performance" to "many features, best performance." You get to choose where on that trade-off curve to operate.

![Pareto Frontier: RMSE vs Feature Count](../images/ch25_pareto.png)

The Pareto frontier (red line) shows the optimal trade-off between model error and feature count. Light blue points are dominated solutions; the green star marks the knee point --- the recommended operating point where adding more features yields diminishing returns.

> **py-tidymodels Extra:** The genetic algorithm feature selection with NSGA-II multi-objective optimization, statistical constraints, mandatory/forbidden features, and warm-start strategies is a comprehensive feature unique to py-tidymodels. It has no equivalent in R tidymodels or scikit-learn.

## Ensemble and Meta Selection

Individual selection methods can disagree. One method keeps a feature; another drops it. Ensemble selection methods combine multiple strategies for steadier results.

### Ensemble Voting (`StepSelectEnsemble`)

Runs multiple selection methods and keeps features that are selected by a threshold number of methods:

```python
from py_recipes.steps.ensemble_selection import StepSelectEnsemble

# This step is used via recipe.add_step() since it is not exposed
# as a direct recipe method:
rec = recipe(data, "sales ~ .")
rec = rec.add_step(StepSelectEnsemble(
    outcome="sales",
    methods=["rf_importance", "mutual_info", "correlation"],
    aggregation="voting",
    min_votes=2,  # Feature must be selected by at least 2 of 3 methods
))
```

### Consensus Boruta (`StepSelectConsensusBoruta`)

Runs Boruta multiple times with different random seeds and bootstrap samples, then keeps features that are consistently confirmed:

```python
from py_recipes.steps.ensemble_selection import StepSelectConsensusBoruta

rec = recipe(data, "sales ~ .")
rec = rec.add_step(StepSelectConsensusBoruta(
    outcome="sales",
    n_runs=10,
    consensus_threshold=0.8,  # Feature must be confirmed in 80% of runs
))
```

This approach addresses Boruta's sensitivity to random initialization. A feature confirmed in 8 out of 10 runs is far more trustworthy than one confirmed in a single run.

![Feature Selection Stability Across CV Folds](../images/ch25_stability.png)

The stability heatmap shows which features are selected in each cross-validation fold. The frequency column on the right summarizes consistency: green indicates highly stable features (selected in 80%+ of folds), orange indicates moderate stability, and red indicates unstable selections.

### Meta-Aggregator (`StepSelectAggregator`)

The aggregator combines results from multiple heterogeneous selection steps that have already been fitted:

```python
from py_recipes.steps.ensemble_selection import StepSelectAggregator
from py_recipes.steps.advanced_selection import StepVif
from py_recipes.steps.feature_selection_advanced import StepBoruta

# Prepare individual selection steps first
step_vif = StepVif(threshold=5.0, outcome="sales")
step_boruta = StepBoruta(outcome="sales", max_iter=50)

# Fit each step on training data
step_vif_prepped = step_vif.prep(data)
step_boruta_prepped = step_boruta.prep(data)

# Aggregate their results
rec = recipe(data, "sales ~ .")
rec = rec.add_step(StepSelectAggregator(
    outcome="sales",
    steps=[step_vif_prepped, step_boruta_prepped],
    aggregation="voting",  # "voting", "intersection", "union", or "weighted"
    top_n=10,
))
```

### Two-Stage Screening (`StepSelectScreening`)

For very wide datasets (hundreds or thousands of features), a two-stage approach applies a fast filter first, then a slower refined method on the survivors:

```python
from py_recipes.steps.ensemble_selection import StepSelectScreening

rec = recipe(data, "sales ~ .")
rec = rec.add_step(StepSelectScreening(
    outcome="sales",
    screening_method="variance",   # Fast first pass: 'correlation', 'mutual_info', 'variance' or 'anova'
    screening_top_n=50,            # Keep the top 50 from the fast pass
    refined_method="rf_importance",# Slow second pass on survivors: 'lasso', 'rf_importance', 'boruta' or 'rfe'
    refined_top_n=15,              # Keep the top 15 from the refined pass
    random_state=42,
))
```

This dramatically reduces computation time on wide datasets while still applying rigorous selection.

### Regime-Aware Selection (`StepSelectRegimeAware`)

In non-stationary data, the best features can change over time. Regime-aware selection assigns each row to a regime (by volatility, trend, k-means or a hidden Markov model), runs a selector inside each regime and combines the results:

```python
from py_recipes.steps.ensemble_selection import StepSelectRegimeAware

rec = recipe(data, "sales ~ .")
rec = rec.add_step(StepSelectRegimeAware(
    outcome="sales",
    n_regimes=3,
    regime_method="volatility",        # 'hmm', 'kmeans', 'volatility' or 'trend'
    selection_method="rf_importance",  # 'rf_importance', 'lasso' or 'correlation'
    top_n_per_regime=10,               # features kept within each regime
    aggregate=True,                    # combine the per-regime selections
    min_regime_samples=30,             # regimes with fewer rows are skipped
    random_state=42,
))
```

This is particularly useful for financial time series, where market regimes (bull, bear, sideways) shift the forecasting power of different indicators.

## Practical Example: Building a Selection Pipeline

Here is a realistic pipeline that combines multiple selection strategies for a time series forecasting problem:

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from py_recipes.recipe import recipe
from py_workflows.workflow import workflow
from py_parsnip.models.linear_reg import linear_reg

# --- 1. Fast statistical filters ---
rec = (
    recipe(data, "demand ~ .")
    .step_vif(threshold=5.0, outcome="demand")       # Remove multicollinear features
    .step_pvalue(threshold=0.05, outcome="demand")    # Remove statistically insignificant features
)

# --- 2. Supervised selection ---
rf = RandomForestRegressor(n_estimators=100, random_state=42)

rec_supervised = (
    recipe(data, "demand ~ .")
    .step_select_permutation(
        outcome="demand",
        model=rf,
        top_n=15,
        cv_type="timeseries",
        n_repeats=10,
    )
)

# --- 3. Causal selection ---
rec_causal = (
    recipe(data, "demand ~ .")
    .step_select_granger(
        outcome="demand",
        max_lag=5,
        alpha=0.05,
    )
)

# --- 4. Compare selection strategies in a WorkflowSet ---
from py_workflowsets.workflowset import WorkflowSet

recipes = {
    "statistical": rec,
    "supervised": rec_supervised,
    "causal": rec_causal,
}
models = [linear_reg()]

wf_set = WorkflowSet.from_cross(
    preproc=list(recipes.values()),
    models=models,
)
```

This approach lets you systematically compare whether statistical, supervised, or causal feature selection produces the best downstream model performance.

## Phase 2 and 3: Time-Series-Aware and Advanced Selection

The steps covered so far share a common limitation: they treat the dataset as a static table. In time series work, this is often inadequate. Features behave differently across time, importance may be inflated by temporal leakage, and panel data introduces cross-sectional heterogeneity that single-level selection ignores.

The following steps address these gaps. Several of them are **FoldContext-aware**: when used inside `fit_resamples()`, `tune_grid()`, or a vintage backtest (`VintageCV`), they automatically adapt their behaviour to the current CV fold: tightening stability thresholds on early folds, setting holdout boundaries at the `as_of_date`, or scaling block sizes to the training window length.

## `step_select_autocorr_filter`: Filter by Temporal Dynamics

In time series forecasting, a predictor that moves entirely differently from the target over time is unlikely to be useful, regardless of its instantaneous correlation. Consider a demand series with strong weekly seasonality and a competitor-price series that is essentially a random walk. Even if their levels are weakly correlated, their temporal structures are incompatible, so including the price series may add noise without contributing signal.

`step_select_autocorr_filter` detects this by removing the shared autocorrelation first. It fits an AR(p) model to each feature and to the target, takes the residuals, and computes their cross-correlation at lags 0 to `max_lag_ccf - 1`. A feature is kept only if its largest absolute residual cross-correlation reaches `threshold`; a feature whose raw correlation with the target came entirely from shared trend or seasonality has nothing left once the AR structure is removed, and is dropped.

This is intentionally a cheap step. It fits only small AR models, never the forecasting model, so it is best used early in the recipe as a pre-filter before more expensive methods like `step_boruta` or `step_select_shap`.

```python
rec = (
    recipe(data, "demand ~ .")
    .step_lag(lags=[1, 7, 14])
    .step_rolling(stats=["mean", "std"], window=7)
    .step_select_autocorr_filter(  # fast pre-filter
        outcome="demand",
        p=7,                       # AR order; None picks it by AIC
        threshold=0.1,             # minimum residual cross-correlation to survive
        max_lag_ccf=5,             # cross-correlation lags 0..4 are checked
    )
    .step_boruta(outcome="demand", max_iter=50)  # expensive step on survivors only
)
```

Key parameters:

- `p`: AR order used to remove the shared autocorrelation. `None` (the default) chooses it by AIC over lags 1 to `min(12, n // 4)`; set it to the dominant seasonal period (for example 7 for daily data with a weekly cycle) if you know it.
- `threshold`: Minimum residual cross-correlation (default 0.1). It is deliberately low: only features with virtually no signal left after the AR filtering are removed.
- `max_lag_ccf`: Number of cross-correlation lags checked, including lag 0 (default 5).

The step is cheap and conservative. Treat it as a first sieve for obviously spurious predictors. Do not use it as a ranking.

## `step_select_ts_stability`: Selection That Generalises Across Time

A feature selected on the first training window may not be selected on the second. In time series, this instability is the rule rather than the exception: economic conditions shift, seasonal patterns evolve, and new predictors become relevant. Including features that are only transiently important can harm out-of-sample performance.

Stability selection addresses this by requiring features to survive selection across multiple CV folds, not just on the full training dataset. Rather than fitting once, the step runs a base selection method on each fold of a `TimeSeriesSplit` and keeps only features that appear in a `frequency_threshold` fraction of fold selections.

When embedded inside `fit_resamples()` or `tune_grid()`, `step_select_ts_stability` is FoldContext-aware: it automatically tightens the `frequency_threshold` for early folds (where training windows are small and selection is noisier) and relaxes it for later folds where more data is available. This prevents the step from being overly lenient early in a backtest where feature stability is hardest to establish.

```python
from py_recipes.steps.feature_selection import StepSelectCorr

base = StepSelectCorr(outcome="sales", threshold=0.3, method="outcome")  # the selector run on every fold

rec = (
    recipe(data, "sales ~ .")
    .step_select_ts_stability(
        outcome="sales",
        base_step=base,                 # any selection step with prep/bake and _selected_features
        cv_folds=5,                     # number of rolling folds
        initial=104,                    # training rows in the first fold
        assess=13,                      # test rows per fold
        frequency_threshold=0.7,        # feature must survive in 70% of folds
    )
)

# When used inside tune_grid, FoldContext adjusts thresholds automatically:
from py_tune.tune import fit_resamples
from py_rsample import time_series_cv

cv = time_series_cv(data, date_column="date", initial=104, assess=13, skip=13)
results = fit_resamples(workflow().add_recipe(rec).add_model(linear_reg()), cv)
```

The `base_step` can be any selection step you have already built; the stability step re-runs it on every fold, keeps the features that survive in at least `frequency_threshold` of the folds, and then refits `base_step` on the full training data using only that stable set.

## `step_select_fold_aware_importance`: RF Importance with Leakage Guards

Standard random forest feature importance computed on a time series training set has a subtle problem: if the importance evaluation window includes any data that was generated after the features being evaluated, the importance scores may be inflated by future information. This is temporal leakage at the feature evaluation stage, and the model training stage is unaffected.

`step_select_fold_aware_importance` prevents this with two guard modes:

- **`inner_cv`** (default): Uses TimeSeriesSplit inner cross-validation: it fits on chronologically earlier splits, evaluates on later splits. Each fold's evaluation data is always chronologically after its training data.
- **`holdout`**: Holds out the last `holdout_frac` fraction of the training window for importance evaluation. The estimator trains on the earlier portion and evaluates importance on the held-out tail.

In vintage backtests using `VintageCV`, the step is FoldContext-aware: the holdout boundary automatically follows the fold's `as_of_date`, so the importance evaluation never crosses into data that was not yet available at that vintage.

```python
from sklearn.ensemble import RandomForestRegressor

rec = (
    recipe(data, "target ~ .")
    .step_lag(lags=[1, 7, 14])
    .step_select_fold_aware_importance(
        outcome="target",
        guard="holdout",           # "inner_cv" (default) or "holdout"
        holdout_frac=0.2,          # fraction held out when guard="holdout"
        n_splits=3,                # number of inner CV splits when guard="inner_cv"
        n_features_to_select=15,   # keep top N features (or use threshold=)
        estimator=RandomForestRegressor(n_estimators=200, random_state=42),
        random_state=42,
    )
)
```

The leakage guard does reduce the effective training data available for importance estimation, so consider a larger `n_estimators` (200+) to compensate for the smaller evaluation window.

## `step_select_block_permutation`: Permutation That Respects Autocorrelation

Standard permutation importance shuffles individual rows at random. For time series data this is destructive: shuffling row 100 with row 3,457 severs the autocorrelation structure that makes the feature informative in the first place. The result is that features with strong autocorrelation appear systematically more important than they are, because shuffling them disrupts more signal than a realistic missing-data scenario would.

Block permutation shuffles contiguous blocks of rows instead, preserving short-range temporal dependence within each block while still breaking the long-range correlation between blocks that creates the importance signal.

The choice of `block_size` should reflect the dominant autocorrelation horizon in your data. Daily data with weekly seasonality → blocks of 5–7; weekly data with monthly patterns → blocks of 4–5. When used inside a vintage backtest or `tune_grid`, the step is FoldContext-aware and scales `block_size` proportionally to the fold training length, so blocks remain meaningful for early folds with small training windows.

> **Important API note (v1.0+):** The `outcome` parameter is now required. The `prep()` method takes the full DataFrame (including the outcome column) and extracts `y = data[outcome]` internally. This is the standard recipe step convention and makes the step compatible with `Workflow.fit()`.

```python
rec = (
    recipe(data, "demand ~ .")
    .step_select_block_permutation(
        outcome="demand",          # required: name of the outcome column
        block_size=7,              # shuffle 7 consecutive rows as a unit
        n_repeats=10,              # permutation repetitions per feature
        n_features_to_select=15,   # keep top 15 features
        fdr_method='by',           # BY-FDR correction on permutation p-values (default)
        alpha=0.10,                # FDR significance level
        random_state=42,
    )
)
```

### Grouped Block Permutation

When features are highly correlated (e.g., a cluster of price-related features), permuting a single feature at a time leaves the cluster's signal intact, because the other cluster members compensate. Each individual feature appears unimportant even though the cluster as a whole is critical.

**Grouped permutation** solves this by shuffling all features in a group simultaneously:

```python
# Explicit groups based on domain knowledge
rec = (
    recipe(data, "demand ~ .")
    .step_select_block_permutation(
        outcome="demand",
        feature_groups={
            'price_cluster': ['price', 'discount', 'margin'],
            'weather':       ['temp', 'rain', 'wind'],
        },
        fdr_method='by',
        alpha=0.10,
        block_size=7,
    )
)

# Auto-detect clusters via Spearman rank correlation (requires scipy)
rec = (
    recipe(data, "demand ~ .")
    .step_select_block_permutation(
        outcome="demand",
        feature_groups='auto',     # Spearman + agglomerative clustering (|ρ| ≥ 0.7)
        n_features_to_select=5,
        block_size=7,
    )
)
# After prep(): step.steps[-1]._resolved_groups shows the discovered clusters
```

### FDR-Controlled Selection

When evaluating many features, some will appear important by chance. `fdr_method='by'` applies Benjamini-Yekutieli FDR correction to the block-PIMP permutation p-values. BY is valid under arbitrary dependence between test statistics, which matters for correlated predictors.

```python
# FDR-controlled selection (recommended for large feature sets)
rec = (
    recipe(data, "demand ~ .")
    .step_select_block_permutation(
        outcome="demand",
        fdr_method='by',    # default
        alpha=0.05,         # 5% FDR
        block_size=7,
    )
)
```

### Stability Assessment

Provide a `cv_splitter` to measure selection stability across CV folds using the Nogueira-Brown φ index:

```python
from sklearn.model_selection import TimeSeriesSplit
step = StepSelectBlockPermutation(
    outcome="demand",
    block_size=7,
    n_repeats=5,
    cv_splitter=TimeSeriesSplit(n_splits=5),
    random_state=42,
)
step.prep(train_data)
print(step.stability_)         # {'phi_hat': 0.72, 'ci_lo': ..., 'passes_gate': True}
print(step.fold_importances_)  # DataFrame: shape (n_features, n_folds)
```

Compare `step_select_block_permutation` with `step_select_permutation` (Chapter 77, earlier): use block permutation whenever your features have meaningful autocorrelation at lags shorter than your forecasting horizon. Use standard permutation only for cross-sectional or noise-free features.

## `step_select_hsic_lasso`: Nonlinear Feature Selection

Correlation, VIF, and linear regression p-values all measure linear relationships. Many real-world predictors have nonlinear, threshold-based, or interaction-driven relationships with the outcome, and linear measures miss those relationships entirely.

HSIC Lasso (Hilbert-Schmidt Independence Criterion Lasso) addresses this. It finds the smallest set of features that collectively have maximal statistical dependence on the target, measured by the Hilbert-Schmidt norm of the cross-covariance operator in a reproducing kernel Hilbert space. It also penalises redundancy among selected features, so the output is a compact, nonlinearly informative set rather than a collection of correlated proxies.

This step requires an optional dependency:

```bash
pip install -e ".[hsic]"
```

```python
rec = (
    recipe(data, "target ~ .")
    .step_select_hsic_lasso(
        outcome="target",
        n_features=10,             # number of features to select
        kernel="Gaussian",         # "Gaussian" (default) or "Linear"
        B=20,                      # batch size for block-HSIC approximation
        M=3,                       # number of permutations for p-value estimation
    )
)
```

HSIC Lasso is computationally intensive (kernel matrix is n × n), so use it after a fast pre-filter like `step_select_autocorr_filter` or `step_vif` to reduce the feature count first. For datasets with more than a few thousand observations, consider setting `subsample=2000` to approximate the kernel matrices on a random subsample.

> **When to choose HSIC Lasso over SHAP:** SHAP measures each feature's marginal contribution to a fitted model. HSIC Lasso is model-free: it measures raw statistical dependence. Use HSIC when you want to select features before choosing a model, or when the outcome-feature relationship is highly nonlinear and model-dependent importance measures may be unreliable.

## `step_select_domain_constraints`: Enforcing Business Rules

Statistical selection methods are agnostic to domain knowledge. They will drop a price variable that is statistically weak in a short training window, even if a business analyst knows that price is always causally relevant to demand. They will keep an internal-ID-derived feature that happens to correlate with the outcome in the training period but is pure data artefact.

`step_select_domain_constraints` enforces three types of business rules as a post-processing layer on top of any statistical selection:

- **`must_keep`**: These features survive regardless of what any upstream selection step decides. They are re-inserted even if they were dropped.
- **`forbidden`**: These features are always removed, regardless of their statistical importance score.
- **`monotonic_increasing` / `monotonic_decreasing`**: Lists of features you expect to move the outcome in one direction. These are recorded as metadata and do not filter anything on their own; they matter when a `forbidden` rule removes a column that was declared monotonic. `on_violation` (`"remove"`, `"warn"` or `"error"`) sets what happens when a rule is broken.

```python
rec = (
    recipe(data, "demand ~ .")
    .step_boruta(outcome="demand", max_iter=100)  # statistical selection first
    .step_select_domain_constraints(              # then enforce business rules
        must_keep=["price", "promotion_flag"],
        forbidden=["customer_id", "internal_batch_code"],
        monotonic_decreasing=["price"],
        monotonic_increasing=["promotion_flag"],
        on_violation="warn",
    )
)
```

The step takes no `outcome` argument. It is order-sensitive: place it after statistical selection steps to act as a final gatekeeper. A column named in both `must_keep` and `forbidden` raises a `ValueError`.

This pattern is especially useful when deploying models in regulated industries where certain predictors are mandated or prohibited by policy, or when hand-off to a business team requires that the model behaviour matches prior expectations.

## `step_select_for_model`: Routing to the Right Selection Strategy

When building a `WorkflowSet` that benchmarks multiple model types (a linear model, a gradient-boosted tree, and a time series model), a single fixed feature selection step may be suboptimal or even harmful for some model types. VIF removal is critical for linear regression (multicollinear predictors inflate standard errors and distort inference) but unnecessary for random forests (which handle correlated features natively). ADF stationarity testing matters for ARIMA-family models but not for neural networks.

`step_select_for_model` solves this by routing to the appropriate selection strategy based on the model type string passed at recipe creation time:

| `model_type` | Selection strategy applied |
|---|---|
| `"tree"` | Random forest feature importance |
| `"linear"` | VIF-based multicollinearity removal |
| `"ts"` | ADF stationarity test (non-stationary features removed) |
| `"neural"` | F-regression (univariate linear association) |
| `"unknown"` | Passthrough with a warning logged |

```python
# Build recipes for multiple model types from a single template
for model_type in ["linear", "tree", "ts"]:
    rec = (
        recipe(data, "demand ~ .")
        .step_lag(lags=[1, 7, 14])
        .step_rolling(stats=["mean"], window=7)
        .step_select_for_model(
            outcome="demand",
            model_type=model_type,
            top_n=15,
        )
    )
    recipes[model_type] = rec

wf_set = WorkflowSet.from_cross(
    preproc=list(recipes.values()),
    models=[linear_reg(), rand_forest(), arima_reg()],
)
```

This step is most useful when you want a single recipe template that adapts intelligently to each model in a cross-product `WorkflowSet`, rather than manually crafting separate recipes per model type.

## `step_select_knockoff`: FDR-Controlled Feature Selection

All the selection methods covered so far share an important limitation: they do not quantify how many of the selected features are expected to be spurious. If you select 20 features using permutation importance, you might accept that 3 or 4 of them are noise, but you have no formal bound on this false discovery rate.

Knockoff filtering provides exactly this guarantee. The method generates synthetic "knockoff" copies of each predictor, copies that mimic the correlation structure of the real features but are, by construction, independent of the outcome. These knockoff features act as built-in negative controls. A feature is selected only if it is substantially more important than its own knockoff copy. The threshold is chosen to control the false discovery rate (FDR) at a user-specified level `q`.

This step requires an optional dependency:

```bash
pip install -e ".[knockoff]"
```

```python
rec = (
    recipe(data, "target ~ .")
    .step_select_knockoff(
        outcome="target",
        fdr_level=0.1,          # accept at most 10% false discoveries
        statistic="lasso",      # feature statistic: "lasso", "ridge", "ols", "margcorr", "randomforest", ...
        ko_type="gaussian",     # knockoff sampler: "gaussian" (model-X) or "fx" (fixed-X)
        seed=42,
    )
)
```

Internally, the step uses `knockpy` to generate the knockoff matrix, computes W-statistics (importance score of real feature minus importance of its knockoff), and applies the knockoff+ threshold. Features with positive W-statistics above the threshold are selected; those with negative or small W-statistics are rejected.

The FDR guarantee holds under relatively mild assumptions (features are jointly Gaussian or the model-X knockoff construction is used). For time series data, the Gaussian assumption is often violated, so interpret the FDR bound as approximate rather than exact.

> **When to use knockoffs:** Regulatory filings, publication contexts, or any setting where the expected fraction of spurious selected features must be formally bounded. The FDR guarantee is a statistical certificate of selection quality that no other method in this chapter provides.

## `step_select_grouped`: Feature Selection for Panel Data

With panel data (multiple entities such as stores, customers or regions, each observed over time) the right selection strategy is not obvious. Pooling all groups and running selection once is fast, but it may include features that are important on average but irrelevant for most individual groups. Running selection separately per group avoids averaging, but small groups provide too little data for reliable selection, and cross-group signal is lost.

`step_select_grouped` takes a two-phase approach that balances both concerns:

**Phase 1 (pooled):** Pool all groups and run `global_step` (any selection step you pass in) on the whole panel. This captures features with broad cross-group relevance.

**Phase 2 (per-group pruning, optional):** If you pass `local_step`, it is run within each group on the Phase 1 survivors, and features it drops for a group are marked as group-level drops. The final feature set for each group is the Phase 1 survivors minus any group-level drops, never fewer than `min_local_features`. With `local_step=None` every group keeps the Phase 1 set.

```python
from py_recipes.steps.feature_selection import StepSelectCorr

rec = (
    recipe(panel_data, "sales ~ .")
    .step_lag(lags=[1, 4, 13])
    .step_select_grouped(
        outcome="sales",
        group_col="store_id",       # column identifying panel entities
        global_step=StepSelectCorr(outcome="sales", threshold=0.2, method="outcome"),
                                    # selector run on the pooled panel
        local_step=None,            # optional selector run inside each group
        min_global_features=3,      # never keep fewer than this many pooled features
        min_local_features=1,       # never keep fewer than this many per group
    )
)

# Works seamlessly inside fit_nested for per-group workflow fitting:
from py_workflows import workflow
from py_parsnip import linear_reg

wf = workflow().add_recipe(rec).add_model(linear_reg())
fitted = wf.fit_nested(panel_data, group_col="store_id")
```

After preparation, `step._phase1_features` shows the Phase 1 selected set, and `step._group_features` is a dict mapping each group to its final feature set. Groups with heterogeneous feature sets will have different column counts, and `bake()` handles this by returning the union of all group feature sets with NaN-fill for group-specific drops, so downstream models receive a consistent column schema.

> **Per-group prep vs. grouped selection:** `step_select_grouped` runs inside a single recipe `prep()` call on the full panel data. It is distinct from `per_group_prep=True` in `fit_nested()`, which applies the full recipe separately per group. Use `step_select_grouped` when you want feature selection to be panel-aware but still produce a single fitted recipe. Use `per_group_prep=True` when the entire preprocessing pipeline, selection included, should be fitted independently per group.

## In review

[Pull request 274](https://github.com/m-deane/py-tidymodels2/pull/274) adds `step_select_auto`. It is not in the current release. The step scores each numeric predictor on the training rows passed to `prep`, using any of `corr` (absolute correlation), `variance`, and `mutual_info`. Each score is mapped through a Derringer-Suich ramp, and the blend is the geometric mean, so a zero on any requested score zeros that column. `scores` defaults to `["corr"]`. `top_n` keeps that many columns; when `top_n` is unset, `prop_terms` keeps that fraction (at least one). Both of those arguments accept `tune()`.

## Summary

py-tidymodels provides a full feature selection toolkit built directly into the recipe pipeline:

- **Statistical filters** (`step_vif`, `step_pvalue`, `step_select_stepwise`) are fast and interpretable, ideal for a first pass
- **Supervised methods** (`step_select_shap`, `step_select_permutation`, `step_boruta`, `step_rfe`) measure the actual contribution to prediction, with built-in time series CV to prevent data leakage
- **Causal methods** (`step_select_granger`, `step_select_pcmci`, `step_select_varlingam`) identify features with causal rather than merely correlational relationships
- **Genetic algorithms** (`step_select_genetic_algorithm`) search the combinatorial space of feature subsets with optional multi-objective optimization via NSGA-II
- **Ensemble methods** (`StepSelectEnsemble`, `StepSelectConsensusBoruta`, `StepSelectAggregator`) combine multiple strategies for stable selection
- **Regime-aware selection** (`StepSelectRegimeAware`) handles non-stationary data where the useful features change over time

The general principle: start with fast filters to reduce dimensionality, then apply supervised or ensemble methods for refinement. Use causal methods when interpretability and actionability matter as much as prediction accuracy.

![Style A: prep learns the column mask on train; bake applies it. Never prep(test).](../images/style-a/sa_ch25_select_in_workflow.png)

## Regularization, RL-GA, and the rest of the catalog

Chapter 181 has the argument-by-argument reference. The playbook (when, Hub templates, default ladders) is Chapter 68. The methods below were easy to miss if you only read the Phase 1–3 sections above.

**Embedded / shrinkage.** `step_select_lasso` (`alpha=None` → `LassoCV`, `cv_type="timeseries"` by default), `step_select_ridge`, `step_select_elastic_net`, and `step_select_sgl` (sparse-group lasso; `pip install asgl`). These *are* linear models with a penalty and produce no importance scores. Use them when the downstream spec is linear-ish.

**RL-guided GA.** `step_select_genetic_rl` wraps Chapter 78's GA and replaces uniform bit-flip mutation with a CQL / IQL / BC policy (`ga_config=` *or* `ga_step=`, not both). Needs PyTorch. Skip it when `p ≤ 20`.

**More causal screens.** Transfer entropy, CCM, GES, dynotears, CI tests, causal impact, DoWhy, and IV (`step_select_transfer_entropy`, `step_select_ccm`, `step_select_ges`, `step_select_dynotears`, `step_select_ci_tests`, `step_select_causal_impact`, `step_select_dowhy`, `step_select_iv`). These drop columns; they do not estimate CATE (Chapter 67).

**TS + SHAP extras.** `step_select_stationary` / `step_select_cointegration` / `step_select_seasonal` / `step_select_ts_cv`; `step_select_powershap`, `step_select_shaprfecv`, `step_select_sage`, `step_select_purged_background_shap`; `step_select_psi` (distribution shift); `step_select_monotonic`; `step_select_univariate` / `step_select_probe` / `step_select_two_stage`.

**Studio.** Spatial Hub Build ships curated **Filtering**, **Screening**, and **Genetic** stages that call these same steps. Keep `per_group_prep=True` when a supervised select is on the recipe. Chapter 68 has the Hub path.

## Exercises

1. **VIF in Practice**: Generate a dataset with 3 highly correlated features (correlation > 0.95) and 5 independent features. Apply `step_vif(threshold=5.0)` and verify that the redundant features are removed while the independent ones survive.

2. **SHAP vs. Permutation**: Apply both `step_select_shap` and `step_select_permutation` (with `top_n=5`) to the same dataset. Do they agree on the top 5 features? If not, investigate why --- which features have high SHAP values but low permutation importance, and vice versa?

3. **Genetic Algorithm Exploration**: Use `step_select_genetic_algorithm` with `verbose=True` and observe the fitness progression over generations. Try varying `population_size` (20 vs. 100) and `mutation_rate` (0.01 vs. 0.2). How do these hyperparameters affect convergence speed and final solution quality?

4. **Multi-Objective NSGA-II**: Run `step_select_genetic_algorithm` with `use_nsga2=True` and `metric="r_squared"`, `maximize=True` and `nsga2_objectives=["performance", "sparsity"]`. Plot the Pareto frontier (number of features vs. RMSE). Where is the "elbow" --- the point of diminishing returns from adding more features?

5. **Ensemble Stability**: Compare the features selected by `step_boruta`, `step_select_shap`, and `step_select_permutation` individually. Then combine them using `StepSelectConsensusBoruta`. How many features are consistently selected across methods? Is the consensus set a strict subset of each method's selections?
