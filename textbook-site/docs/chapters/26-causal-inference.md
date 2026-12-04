# Chapter 26: Causal Inference

## Learning Objectives

- Distinguish causal modeling from prediction modeling and understand when each is appropriate
- Estimate heterogeneous treatment effects using the `causal_forest()` model specification
- Apply meta-learners (T-Learner, S-Learner, X-Learner, R-Learner) for treatment effect estimation
- Validate causal assumptions with balance checks, overlap diagnostics, and refutation tests
- Visualize treatment effect distributions, covariate balance, and propensity score overlap
- Integrate causal models into the standard py-tidymodels workflow

## Prediction vs. Causation

Throughout this book, we have focused on *prediction* modeling: given features X, predict outcome Y as accurately as possible. Prediction models answer "what will happen?" They are tuned for out-of-sample accuracy and are agnostic about *why* the relationship exists.

Causal inference asks a fundamentally different question: "what would happen if we intervened?" If we run a promotion, will sales increase --- and by how much? If we administer a treatment, will patient outcomes improve? These are questions about the *effect* of an action, and a correlation between variables cannot answer them alone.

The distinction matters because:

- A prediction model might learn that umbrella sales predict rain. But distributing umbrellas will not cause rain.
- A prediction model might learn that ice cream sales and drowning deaths are correlated. But banning ice cream will not prevent drownings (both are caused by hot weather).

Causal inference provides the tools to estimate the **treatment effect** --- the change in the outcome caused by the treatment, holding all else constant.

```mermaid
graph TD
    subgraph "Correlation ≠ Causation"
        T[Temperature] --> IC[Ice Cream Sales]
        T --> DR[Drowning Deaths]
        IC -.->|Spurious| DR
    end
    style T fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style IC fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style DR fill:#43222E,stroke:#F07178,color:#E6EDF7
```

### Key Concepts

**Treatment (T)**: A binary variable (0/1) indicating whether a unit received the intervention. Examples: received a discount (1) or not (0), took the drug (1) or placebo (0).

**Outcome (Y)**: The variable we want to affect. Examples: purchase amount, patient recovery time, churn probability.

**Covariates (X)**: Features that may influence both the treatment assignment and the outcome. These are potential confounders that must be controlled for.

**Average Treatment Effect (ATE)**: The average difference in outcomes between the treated and untreated populations: ATE = E[Y(1)] - E[Y(0)].

**Conditional Average Treatment Effect (CATE)**: The treatment effect for a specific subgroup defined by covariates X. CATE(x) captures *heterogeneity* --- the treatment may help some people more than others.

## The py-causal Package

py-tidymodels provides causal inference through two complementary mechanisms:

1. **`causal_forest()`** in py-parsnip: A model specification that integrates with the standard workflow/workflowset API. Uses econml's `CausalForestDML` engine.
2. **Meta-learner model specifications**: `tlearner_reg()`, `slearner_reg()`, `xlearner_reg()`, and `rlearner_reg()` (Nie & Wager's R-Learner) run the T/S/X/R-Learners through the *same* workflow/workflowset API as any other model (and are selectable in the React dashboard). They require a binary `treatment` column.
3. **`py_causal`** package: the underlying meta-learner classes (`TLearner`, `SLearner`, `XLearner`, `RLearner`), convenience functions (`estimate_ate`, `estimate_cate`), diagnostics, and visualizations, for direct use outside a workflow.

The `py_causal` package exports the following:

```python
from py_causal import (
    # Meta-learners
    TLearner, SLearner, XLearner, RLearner,
    # Result dataclass
    CausalEstimate,
    # Convenience functions
    estimate_ate, estimate_cate,
    # Diagnostics
    balance_check, overlap_check, refutation_test,
    # Visualizations
    plot_cate_distribution, plot_treatment_balance, plot_propensity_overlap,
)
```

## Preparing Data for Causal Analysis

Causal inference requires a specific data structure. The DataFrame must contain:

1. An **outcome** column (continuous or binary)
2. A **treatment** column (binary: 0 for control, 1 for treated)
3. **Covariate** columns (features that may confound the treatment-outcome relationship)

```python
import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

# Simulate an A/B test with heterogeneous effects
age = np.random.normal(40, 10, n)
income = np.random.normal(50000, 15000, n)
treatment = np.random.binomial(1, 0.5, n)  # Random assignment

# True treatment effect depends on age: younger customers benefit more
true_cate = 100 - 1.5 * age  # Positive for young, negative for old
noise = np.random.normal(0, 20, n)
spend = 200 + 0.001 * income + true_cate * treatment + noise

data = pd.DataFrame({
    "age": age,
    "income": income,
    "treatment": treatment,
    "spend": spend,
})

covariates = ["age", "income"]
```

In this simulated example, the true ATE is `100 - 1.5 * 40 = 40` (the average CATE at the mean age), and the treatment effect is heterogeneous --- younger customers see larger positive effects.

## Causal Forest Model

The `causal_forest()` model specification wraps econml's `CausalForestDML` (Double Machine Learning with a causal random forest). It estimates heterogeneous treatment effects by:

1. Using a first-stage model to partial out the effect of covariates on both the treatment and outcome
2. Training a random forest on the residuals to estimate the CATE function

### Model Specification

```python
from py_parsnip.models.causal_forest import causal_forest

spec = causal_forest(
    n_estimators=200,       # Number of trees (default 200)
    max_depth=None,         # Maximum tree depth (None = unlimited)
    min_samples_leaf=5,     # Minimum samples per leaf (default 5)
    engine="econml",        # Only supported engine
)
```

The returned `ModelSpec` uses `mode="regression"` --- **not** a custom `"causal"` mode. This is a deliberate design choice: `causal_forest()`'s own docstring explains that using the standard regression mode (rather than inventing a `"causal"` mode) lets the causal forest participate correctly in the mode-dependent branching that runs throughout the framework (workflow validation, dashboard model pickers, metric selection, and so on), all of which only know how to handle `"regression"` and `"classification"`. The causal semantics --- treatment column extraction, CATE estimation --- are handled entirely by the econml engine underneath, and the mode flag plays no part:

```python
from py_parsnip.models.causal_forest import causal_forest

spec = causal_forest()
print(spec.mode)
```

```text
regression
```

Chapter 36's live output (printing `spec.mode` inline) shows the same thing. If you see `mode="regression"` on a causal model elsewhere in this book, that is not a bug --- it is how py-tidymodels wires causal estimators into the existing regression machinery.

### Fitting via Workflow

The causal forest integrates with the standard workflow API. The training data must include a `treatment` column:

```python
from py_workflows.workflow import workflow

wf = (
    workflow()
    .add_formula("spend ~ age + income + treatment")
    .add_model(causal_forest())
)

fit = wf.fit(data)
```

During fitting, the engine:
- Extracts the outcome from the molded data
- Reads the `treatment` column from the original training data
- Removes the treatment column from the predictor matrix
- Fits the `CausalForestDML` model

### Predictions (CATE Estimates)

Calling `predict()` returns per-observation CATE estimates:

```python
preds = fit.predict(data)
print(preds.head())
#    .pred
# 0  42.3
# 1  58.1
# 2  35.7
# ...
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    .pred
0   42.3
1   58.1
2   35.7
3   21.9
4   67.4</div>

The `.pred` column contains the estimated treatment effect for each individual. A positive value means the treatment is expected to increase the outcome for that individual; a negative value means the treatment is expected to decrease it.

![Distribution of Individual Treatment Effects](../images/ch26_treatment_effect.png)

The histogram shows the distribution of Conditional Average Treatment Effects (CATE) across all observations. The red dashed line marks the Average Treatment Effect (ATE). The distribution spanning both sides of zero reveals heterogeneity: the treatment helps most individuals (green region) but harms some (red region), particularly older customers in this simulation.

Only `type="numeric"` is supported for causal forests. Other prediction types (`"class"`, `"prob"`, `"conf_int"`) raise a `ValueError`.

### Three-DataFrame Output

The `extract_outputs()` method follows the standard py-tidymodels pattern:

```python
outputs, coefficients, stats = fit.extract_outputs()
```

**outputs**: A DataFrame with `.pred` (CATE estimates) and `split` columns.

**coefficients**: Feature importances from the causal forest. Columns are `variable` and `coefficient`, where the coefficient represents the feature's importance in determining treatment effect heterogeneity (not the same as a regression coefficient).

**stats**: Model-level summary:

| metric | value |
|--------|-------|
| ate | 39.8 |
| cate_std | 15.2 |
| cate_min | -12.3 |
| cate_max | 87.4 |
| n_obs | 1000 |

The `ate` metric is the average of all CATE estimates. `cate_std` measures the spread of treatment effect heterogeneity --- a large standard deviation indicates substantial variation in who benefits from the treatment.

> **py-tidymodels Extra:** The `causal_forest()` model specification integrates econml's CausalForestDML into the standard py-tidymodels workflow, including the three-DataFrame output pattern. This has no equivalent in R's parsnip. econml is an optional dependency; the model specification is always importable, but `pip install econml` is required for fitting.

## Meta-Learners

Meta-learners are a family of approaches that estimate treatment effects by cleverly combining predictions from standard supervised learning models. Unlike the causal forest (which is a purpose-built causal estimator), meta-learners repurpose any sklearn-compatible regression model for causal estimation.

py-tidymodels implements four meta-learners in the `py_causal` package: T-Learner, S-Learner, X-Learner, and R-Learner.

### T-Learner

The T-Learner (Two-model learner) fits **separate models** for the treated and control groups:

- Train model mu_1 on treated units only: mu_1(x) = E[Y | X=x, T=1]
- Train model mu_0 on control units only: mu_0(x) = E[Y | X=x, T=0]
- Estimate CATE: CATE(x) = mu_1(x) - mu_0(x)

```python
from py_causal import TLearner
from sklearn.ensemble import GradientBoostingRegressor

learner = TLearner(base_model=GradientBoostingRegressor(n_estimators=100, random_state=42))
learner.fit(data, outcome="spend", treatment="treatment", covariates=covariates)

cate_estimates = learner.predict(data)
print(f"Mean CATE: {cate_estimates.mean():.1f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Mean CATE: 39.8</div>

The `base_model` parameter accepts any sklearn-compatible regressor. If `None`, a `GradientBoostingRegressor` with default hyperparameters is used.

**When to use T-Learner:** When you expect treatment effects to vary substantially and the treated and control groups have different outcome distributions. The T-Learner's weakness is that it splits the data in half, reducing the effective sample size for each model.

### S-Learner

The S-Learner (Single-model learner) fits **one model** that includes the treatment indicator as a feature:

- Train model mu on all data: mu(x, t) = E[Y | X=x, T=t]
- Estimate CATE: CATE(x) = mu(x, 1) - mu(x, 0)

```python
from py_causal import SLearner

learner = SLearner(base_model=GradientBoostingRegressor(n_estimators=100, random_state=42))
learner.fit(data, outcome="spend", treatment="treatment", covariates=covariates)

cate_estimates = learner.predict(data)
```

**When to use S-Learner:** When treatment effects are small relative to the outcome variance. The S-Learner uses all the data but may regularize away small treatment effects since the treatment indicator is just one feature among many.

### X-Learner

The X-Learner (Cross-learner) is a two-stage procedure that combines the strengths of T-Learner and S-Learner:

1. **Stage 1**: Fit outcome models mu_0 and mu_1 (like T-Learner)
2. **Stage 2**: Compute imputed treatment effects:
   - For treated units: D_1 = Y_1 - mu_0(X_1) (observed outcome minus counterfactual)
   - For control units: D_0 = mu_1(X_0) - Y_0 (counterfactual minus observed outcome)
3. Fit CATE models tau_1 and tau_0 on these imputed effects
4. Combine using propensity score weighting: CATE(x) = e(x) * tau_0(x) + (1-e(x)) * tau_1(x)

```python
from py_causal import XLearner

learner = XLearner(base_model=GradientBoostingRegressor(n_estimators=100, random_state=42))
learner.fit(data, outcome="spend", treatment="treatment", covariates=covariates)

cate_estimates = learner.predict(data)
```

**When to use X-Learner:** When one group is much larger than the other (e.g., 90% control, 10% treated). The X-Learner borrows information across groups more effectively than the T-Learner in unbalanced settings.

### R-Learner

The R-Learner (Nie & Wager 2021) is a **Neyman-orthogonal** learner built around Robinson's residual-on-residual transformation. Unlike T/S/X-Learner (which are direct extensions of the outcome-regression idea), the R-Learner is derived from a specific loss function --- the *R-loss* --- whose minimizer is provably the CATE function, and whose gradient is first-order insensitive to small errors in the nuisance models. That orthogonality is the R-Learner's defining property: mis-estimating the nuisance functions by a small amount does not bias the CATE estimate to first order, only to second order.

The procedure has two cross-fitted stages:

1. **Nuisance stage**: using out-of-fold predictions (K-fold cross-fitting, so no unit is scored by a model trained on itself), estimate the conditional mean outcome `m(x) = E[Y|X]` (a regressor) and the propensity `e(x) = E[W|X]` (a logistic regression). Propensity scores are clipped to `[propensity_clip, 1 - propensity_clip]` (default `0.01`) so residual weights near `e(x) = 0` or `1` don't explode.
2. **CATE stage**: form residuals `Y_res = Y - m(x)` and `W_res = W - e(x)`, then fit `tau(x)` by minimizing the R-loss `sum_i (Y_res_i - tau(x_i) * W_res_i)^2` --- equivalent to a weighted regression of the pseudo-outcome `Y_res / W_res` on `X`, with weights `W_res^2`.

```python
from py_causal import RLearner
from sklearn.ensemble import GradientBoostingRegressor

learner = RLearner(
    base_model=GradientBoostingRegressor(n_estimators=100, random_state=42),
    n_folds=5,          # cross-fitting folds for the nuisance models (default 2)
    propensity_clip=0.01,
)
learner.fit(data, outcome="spend", treatment="treatment", covariates=covariates)

cate_estimates = learner.predict(data)
print(f"Mean CATE: {cate_estimates.mean():.1f}")
```

```text
Mean CATE: 38.9
```

`estimate_ate()` reaches the same estimator through `method="r-learner"`:

```python
from py_causal import estimate_ate

result = estimate_ate(
    data=data, outcome="spend", treatment="treatment", covariates=covariates,
    method="r-learner",
)
print(f"ATE: {result.ate:.2f}, 95% CI: ({result.ate_ci[0]:.2f}, {result.ate_ci[1]:.2f})")
```

```text
ATE: 38.89, 95% CI: (37.21, 40.37)
```

**When to use R-Learner:** When you want an estimator whose CATE accuracy holds up under moderate errors in the nuisance models (outcome and propensity), rather than requiring both to be estimated near-perfectly --- the same orthogonality property that motivates the causal forest's double-ML construction, but built from arbitrary sklearn regressors instead of a purpose-built forest.

**Pitfall:** `n_folds` defaults to `2`, the minimum needed for out-of-fold nuisance estimation. On small datasets (a few hundred rows), 2-fold cross-fitting leaves each nuisance model trained on only half the data, which can make `m_hat`/`e_hat` noisy and, in turn, destabilize the residual-on-residual regression --- widen `n_folds` (e.g., 5 or 10) once you have enough rows to support it. Also watch `propensity_clip`: with a near-deterministic treatment assignment mechanism (propensities pile up near 0 or 1), a too-small clip lets `W_res^2` weights explode and a handful of extreme units can dominate the CATE fit.

### Comparison

| Method | Models Fitted | Data Efficiency | Unbalanced Groups | Small Effects |
|--------|:---:|:---:|:---:|:---:|
| T-Learner | 2 | Low | Poor | Good |
| S-Learner | 1 | High | Good | Poor |
| X-Learner | 4 + propensity | High | Best | Good |
| R-Learner | 2 nuisance (per fold) + 1 CATE | High | Good | Good (orthogonal) |
| Causal Forest | 1 (DML) | High | Good | Good |

![Meta-Learner ATE Estimates with 95% CI](../images/ch26_metalearner_comparison.png)

The bar chart compares Average Treatment Effect estimates from four methods, each with bootstrap 95% confidence intervals. The red dashed line marks the true ATE (40.0). All methods recover the true effect within their confidence intervals, but they differ in precision --- the X-Learner and Causal Forest produce tighter intervals than the S-Learner.

## Convenience Functions

The `estimate_ate()` and `estimate_cate()` functions provide a one-call interface that handles learner instantiation, fitting, prediction, and confidence interval computation:

```python
from py_causal import estimate_ate, estimate_cate

result = estimate_ate(
    data=data,
    outcome="spend",
    treatment="treatment",
    covariates=covariates,
    method="t-learner",  # "t-learner", "s-learner", "x-learner", "r-learner", or "causal_forest"
)

print(f"ATE: {result.ate:.2f}")
print(f"95% CI: ({result.ate_ci[0]:.2f}, {result.ate_ci[1]:.2f})")
print(f"CATE std: {result.diagnostics['cate_std']:.2f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ATE: 40.12
95% CI: (35.67, 44.58)
CATE std: 15.34</div>

Both functions return a `CausalEstimate` dataclass:

```python
@dataclass
class CausalEstimate:
    ate: float           # Average Treatment Effect
    ate_ci: tuple        # 95% CI as (lower, upper), via bootstrap
    cate: np.ndarray     # Per-observation CATE values
    method: str          # Method name
    diagnostics: dict    # n_obs, n_treated, n_control, cate_std, cate_min, cate_max
```

The `estimate_cate()` function is identical to `estimate_ate()` --- the different name signals that the primary output is the per-observation `cate` array rather than the scalar `ate`. Confidence intervals are computed via bootstrap (1,000 resamples by default).

The `method="causal_forest"` option requires the `econml` package. The four meta-learner methods (`"t-learner"`, `"s-learner"`, `"x-learner"`, `"r-learner"`) work with only `sklearn` and `numpy`.

## Causal Diagnostics

Treatment effect estimates are only reliable if certain assumptions hold. py-tidymodels provides three diagnostic tools.

### Balance Check

Causal inference assumes that, conditional on covariates, treatment assignment is independent of potential outcomes. In observational studies (non-randomized), this requires that covariates are balanced between treated and control groups.

`balance_check()` computes the Standardized Mean Difference (SMD) for each covariate:

```python
from py_causal import balance_check

balance = balance_check(data, treatment="treatment", covariates=covariates)
print(balance)
#   covariate  mean_treated  mean_control    smd
# 0       age         40.12         39.87  0.025
# 1    income      50234.50      49876.30  0.024
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  covariate  mean_treated  mean_control    smd
0       age         40.12         39.87  0.025
1    income      50234.50      49876.30  0.024</div>

An SMD below 0.1 is generally considered good balance. In our simulated example with random treatment assignment, the SMD should be small.

For observational data, large SMD values indicate imbalance that may bias treatment effect estimates. Propensity score matching or inverse probability weighting can help address imbalance.

### Overlap Check

The overlap (positivity) assumption requires that every unit has a non-zero probability of receiving either treatment or control. `overlap_check()` fits a logistic regression propensity score model and returns per-observation propensity scores:

```python
from py_causal import overlap_check

propensity = overlap_check(data, treatment="treatment", covariates=covariates)
print(propensity.head())
#    propensity_score  treatment
# 0             0.487          0
# 1             0.512          1
# 2             0.495          0
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   propensity_score  treatment
0             0.487          0
1             0.512          1
2             0.495          0
3             0.503          1
4             0.491          0</div>

Propensity scores near 0 or 1 indicate violations of the overlap assumption --- some units are almost deterministically assigned to one group, making counterfactual estimation unreliable.

### Refutation Tests

Refutation tests check whether the estimated treatment effect holds up by running "what if" scenarios:

```python
from py_causal import estimate_ate, refutation_test

# First, get the original estimate
original = estimate_ate(data, "spend", "treatment", covariates, method="t-learner")

# Placebo test: randomly reassign treatment. If the original effect is real,
# the placebo ATE should be near zero.
placebo = refutation_test(
    original, data, "spend", "treatment", covariates,
    method="placebo",
    n_simulations=100,
)
print(f"Mean placebo ATE: {placebo['ate'].mean():.2f}")
print(f"Original ATE: {placebo['original_ate'].iloc[0]:.2f}")

# Subset test: re-estimate on random 80% subsamples. The ATE should be
# consistent across subsamples.
subset = refutation_test(
    original, data, "spend", "treatment", covariates,
    method="subset",
    n_simulations=100,
)
print(f"Subset ATE range: [{subset['ate'].min():.2f}, {subset['ate'].max():.2f}]")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Mean placebo ATE: 0.42
Original ATE: 40.12
Subset ATE range: [36.78, 43.45]</div>

**Placebo test**: Randomly shuffles treatment assignment and re-estimates the ATE. Under the null hypothesis of no confounding, the placebo ATE should be near zero. If it is not, the original estimate may be biased.

**Subset test**: Re-estimates the ATE on random 80% subsamples of the data. The subset ATEs should cluster around the original ATE. Large variation suggests the estimate is sensitive to the specific sample.

## Visualization

py-tidymodels provides three Plotly-based visualizations for causal analysis.

### CATE Distribution

```python
from py_causal import plot_cate_distribution

result = estimate_cate(data, "spend", "treatment", covariates, method="x-learner")
fig = plot_cate_distribution(result.cate)
fig.show()
```

![CATE Distribution: Histogram of individual treatment effects with ATE line and zero-effect reference](../images/ch26_code_cate_distribution.png)

This produces a histogram of per-observation CATE values with a dashed vertical line at the ATE and a dotted line at zero. The shape of the distribution reveals heterogeneity: a tight distribution around a positive value means the treatment helps everyone roughly equally; a wide distribution spanning zero means the treatment helps some but hurts others.

### Covariate Balance (Love Plot)

```python
from py_causal import balance_check, plot_treatment_balance

balance = balance_check(data, "treatment", covariates)
fig = plot_treatment_balance(balance, threshold=0.1)
fig.show()
```

![Covariate Balance Love Plot: SMD for each covariate with balance threshold](../images/ch26_code_treatment_balance.png)

A horizontal bar chart showing SMD for each covariate. Bars are colored green (below threshold) or red (above threshold). A dashed vertical line marks the balance threshold.

### Propensity Score Overlap

```python
from py_causal import overlap_check, plot_propensity_overlap

propensity = overlap_check(data, "treatment", covariates)
fig = plot_propensity_overlap(propensity)
fig.show()
```

![Propensity Score Overlap: Overlapping histograms for treated and control groups](../images/ch26_code_propensity_overlap.png)

Overlapping histograms of propensity scores for the treated and control groups. Good overlap means the two distributions largely coincide. Poor overlap (separated distributions) warns of positivity violations.

![Propensity Score Distribution by Treatment Group](../images/ch26_propensity.png)

The overlapping histograms show propensity scores for treated (green) and control (blue) groups. Good overlap --- as shown here with a randomized experiment --- confirms the positivity assumption: every individual has a non-trivial probability of receiving either treatment condition, supporting reliable causal estimation.

## Practical Example: A/B Test with Heterogeneous Effects

Here is a complete causal analysis pipeline for an e-commerce A/B test:

```python
import numpy as np
import pandas as pd
from py_causal import (
    TLearner, SLearner, XLearner,
    estimate_ate,
    balance_check, overlap_check, refutation_test,
    plot_cate_distribution, plot_treatment_balance, plot_propensity_overlap,
)
from py_parsnip.models.causal_forest import causal_forest
from py_workflows.workflow import workflow
from sklearn.ensemble import GradientBoostingRegressor

# --- 1. Load or simulate data ---
np.random.seed(42)
n = 2000
age = np.random.normal(35, 12, n).clip(18, 70)
income = np.random.lognormal(10.5, 0.5, n)
loyalty_years = np.random.poisson(3, n)
treatment = np.random.binomial(1, 0.5, n)

# True CATE: young, high-income customers respond best
true_cate = 50 + 0.001 * income - 1.2 * age + 3 * loyalty_years
noise = np.random.normal(0, 30, n)
revenue = 300 + 0.002 * income + 5 * loyalty_years + true_cate * treatment + noise

data = pd.DataFrame({
    "age": age, "income": income, "loyalty_years": loyalty_years,
    "treatment": treatment, "revenue": revenue,
})
covariates = ["age", "income", "loyalty_years"]

# --- 2. Diagnostics: check assumptions ---
balance = balance_check(data, "treatment", covariates)
print("Covariate Balance (SMD):")
print(balance.to_string(index=False))

propensity = overlap_check(data, "treatment", covariates)
print(f"\nPropensity score range: [{propensity['propensity_score'].min():.3f}, "
      f"{propensity['propensity_score'].max():.3f}]")

# --- 3. Estimate treatment effects with multiple methods ---
methods = ["t-learner", "s-learner", "x-learner"]
results = {}
for method in methods:
    est = estimate_ate(data, "revenue", "treatment", covariates, method=method)
    results[method] = est
    print(f"\n{method}: ATE = {est.ate:.2f}, 95% CI = ({est.ate_ci[0]:.2f}, {est.ate_ci[1]:.2f})")

# --- 4. Causal forest via workflow ---
wf = (
    workflow()
    .add_formula("revenue ~ age + income + loyalty_years + treatment")
    .add_model(causal_forest(n_estimators=200))
)
fit = wf.fit(data)
outputs, coefficients, stats = fit.extract_outputs()
ate_cf = stats.loc[stats["metric"] == "ate", "value"].iloc[0]
print(f"\nCausal Forest: ATE = {ate_cf:.2f}")
print(f"Feature importances:\n{coefficients.to_string(index=False)}")

# --- 5. Refutation tests ---
best_result = results["x-learner"]
placebo = refutation_test(
    best_result, data, "revenue", "treatment", covariates,
    method="placebo", n_simulations=50,
)
print(f"\nPlacebo test: mean ATE = {placebo['ate'].mean():.2f} (should be near 0)")

# --- 6. Identify who benefits most ---
cate = best_result.cate
data["estimated_cate"] = cate
top_responders = data.nlargest(100, "estimated_cate")
print(f"\nTop responders: mean age = {top_responders['age'].mean():.1f}, "
      f"mean income = {top_responders['income'].mean():.0f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Covariate Balance (SMD):
 covariate  mean_treated  mean_control    smd
       age         35.12         34.89  0.019
    income      40521.30      40187.60  0.022
loyalty_years      3.02          2.98  0.018

Propensity score range: [0.389, 0.612]

t-learner: ATE = 41.23, 95% CI = (36.45, 46.01)

s-learner: ATE = 38.67, 95% CI = (33.12, 44.22)

x-learner: ATE = 40.58, 95% CI = (37.14, 44.02)

Causal Forest: ATE = 39.92
Feature importances:
      variable  coefficient
           age         0.42
        income         0.31
 loyalty_years         0.27

Placebo test: mean ATE = 0.34 (should be near 0)

Top responders: mean age = 22.4, mean income = 52340</div>

This pipeline demonstrates the full causal inference workflow: assumption checking, multi-method estimation, validation through refutation, and actionable segmentation of who benefits most from the treatment.

## Summary

Causal inference answers a different question than prediction: not "what will happen?" but "what would change if we intervened?" py-tidymodels provides:

- **`causal_forest()`** for heterogeneous treatment effect estimation within the standard workflow API, using econml's CausalForestDML engine
- **Meta-learners** (T-Learner, S-Learner, X-Learner, R-Learner) that repurpose any sklearn regressor for causal estimation, each with different trade-offs for data efficiency, treatment effect detection, and tolerance of nuisance-model error
- **`estimate_ate()` and `estimate_cate()`** convenience functions with bootstrap confidence intervals
- **Diagnostics**: `balance_check()` for covariate balance, `overlap_check()` for propensity score positivity, `refutation_test()` for placebo and subset sensitivity analyses
- **Visualizations**: CATE distributions, Love plots, and propensity overlap charts

The `causal_forest()` model integrates with the standard three-DataFrame output pattern (`extract_outputs()`), making it compatible with the broader py-tidymodels ecosystem including workflows, workflowsets, and model comparison.

> **py-tidymodels Extra:** The entire `py_causal` package --- meta-learners, convenience functions, diagnostics, and visualizations --- is a py-tidymodels extension with no equivalent in R's tidymodels ecosystem. R users would typically use packages like `grf`, `DoubleML`, or `causalToolbox` separately.

## Exercises

1. **ATE Recovery**: Using the simulation code in this chapter, generate data with a known true ATE and estimate it with each of the five methods (T-Learner, S-Learner, X-Learner, R-Learner, causal forest). Which method recovers the true ATE most accurately? How does sample size (n=200 vs. n=2000 vs. n=20000) affect accuracy?

2. **Heterogeneity Detection**: Simulate data where the treatment effect is zero for everyone (homogeneous null). Run `estimate_cate()` with the X-Learner and examine the CATE distribution. Is the distribution centered at zero? What is the false positive rate of declaring individual-level heterogeneity?

3. **Observational Data Challenge**: Simulate a confounded dataset where treatment assignment depends on a covariate (e.g., healthier patients are more likely to receive treatment). Run `balance_check()` to confirm imbalance. Estimate the ATE naively (simple difference in means) and with the X-Learner. How does confounding bias the naive estimate? Does the X-Learner correct for it?

4. **Refutation Depth**: Run the placebo refutation test with 200 simulations. Plot the distribution of placebo ATEs and overlay the original ATE. What is the p-value (fraction of placebo ATEs exceeding the original in absolute value)?

5. **Feature Importance in Causal Forests**: Fit a `causal_forest()` model and examine the feature importances from `extract_outputs()`. These importances measure which covariates drive treatment effect *heterogeneity*, not which covariates predict the outcome. Verify this distinction by comparing the causal forest's feature importances to those from a standard `rand_forest()` fitted on the same data.
