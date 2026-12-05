# Chapter 74: Time-Series and Causal Selectors

Fourteen steps for ordered data: Granger and PCMCI, VARLiNGAM, transfer entropy, causal impact, convergent cross mapping, conditional independence tests, GES, DYNOTEARS, a DoWhy-style estimator, instrumental variables, cointegration, best lag and an autocorrelation filter. This is the least forgiving family: several assume stationarity, non-Gaussian noise or deterministic dynamics, and a step that runs is not a step that is right for your data.

## Learning Objectives

- Run every time-series and causal step on one monthly series with a known two-month lead
- Read each result against the truth built into the data
- Know each method's main assumption and see what happens when it fails
- Prefer `step_select_granger` and `step_best_lag` as first tools, and treat the rest as research tools
- Spot a silent keep-all fallback

## Where this family sits in the dashboard

The Feature Selection page groups its method catalogue into seven families. This one is **Time series and causal** (14 steps). The page describes it as: "Lag, causality and causal-discovery tests for ordered data." Each method has a Parameters disclosure, and the description under every example below is read from the dashboard's own catalogue service on this install (`list_feature_selection_steps()`), not typed by hand.

The data in every example are synthetic and seeded, so each output can be reproduced. Every code block is self-contained. Outputs were produced by running that exact block in the repository's virtual environment.

Data: 240 months. `driver` leads `y` by two months by construction, `noise` is unrelated, `trend` is a random walk and `season` is a 12-month sine plus noise. The right answer is `driver`, at lag 2. Several results below depart from it; they are shown as run.

## The 14 steps

### `step_select_granger`

Keeps predictors that Granger-cause the outcome at `alpha`, testing lags up to `max_lag`.

- **When to use:** Which series lead the target.
- **Pros:** Interpretable lead-lag test with the lag it found.
- **Cons:** Linear predictive causality only; sensitive to non-stationarity.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_granger(outcome="y", max_lag=4)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_pvalues:", {k: round(float(v), 3) for k, v in step._pvalues.items()})
```

```text
kept: ['driver', 'noise']
_pvalues: {'driver': 0.0, 'noise': 0.048, 'trend': 0.066, 'season': 0.813}
```

`driver` leads `y` by two months by construction and shows p of about 0 at an optimal lag of 2. `noise` also passes with p = 0.048, just under the 0.05 cut: one false positive in four candidates.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; score chart: Granger test p-value (lower).

### `step_select_pcmci`

PCMCI causal discovery (tigramite): finds lagged parents of the outcome while conditioning on other series.

- **When to use:** Several interacting series and you want conditional, lagged parents.
- **Pros:** Conditions on other variables, not just pairs.
- **Cons:** Needs `tigramite`; assumes stationarity (the step warns).
- **Supervised (needs the outcome):** yes. **Optional package:** `tigramite`.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_pcmci(outcome="y", tau_max=3, top_n=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("effect_sizes:", {k: round(float(v), 3) for k, v in step.effect_sizes.items()})
```

```text
kept: ['driver', 'noise']
effect_sizes: {'driver': 0.904, 'noise': 0.262}
```

Warnings the run emitted (statsmodels `adfuller`/`kpss` return-type FutureWarnings and a pandas concat deprecation are omitted):

- `The test statistic is outside of the range of p-values available in the look-up table. The actual p-value is greater than the p-value returned.`
- `The test statistic is outside of the range of p-values available in the look-up table. The actual p-value is smaller than the p-value returned.`
- `PCMCI assumes stationarity, but the following variables appear non-stationary based on ADF/KPSS tests: ['trend']. Consider applying step_diff() or step_detrend() before c`

`driver` has by far the largest effect size (0.904); `noise` is second only because `top_n=2` forces two columns. The step warned that `trend` looks non-stationary: PCMCI assumes stationary inputs, so difference or detrend first.

**Dashboard.** runnable on this install; 6 parameters in its Parameters disclosure; marked `heavy`; score chart: PCMCI effect size (higher).

### `step_select_varlingam`

VARLiNGAM: VAR plus independent-component analysis to find a causal order for non-Gaussian data.

- **When to use:** Non-Gaussian multivariate series.
- **Pros:** Can identify direction without interventions.
- **Cons:** Needs non-Gaussian noise; ICA may not converge.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_varlingam(outcome="y")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['noise']
```

Warnings the run emitted (statsmodels `adfuller`/`kpss` return-type FutureWarnings and a pandas concat deprecation are omitted):

- `FastICA did not converge. Consider increasing tolerance or the maximum number of iterations.`

This implementation uses scikit-learn `FastICA` and statsmodels VAR (no `lingam` package). On this Gaussian data `FastICA` warned it did not converge, and the selection is not credible: `driver` is dropped. The data break the method's non-Gaussian assumption.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; marked `heavy`; this step publishes a causal matrix, not one score per column.

### `step_select_transfer_entropy`

Transfer entropy from each predictor to the outcome, with a permutation test; detects nonlinear information flow.

- **When to use:** Nonlinear lead-lag that Granger tests miss.
- **Pros:** Model free.
- **Cons:** Needs lots of data; permutation test is noisy at 20 permutations.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_transfer_entropy(outcome="y", top_n=2, n_permutations=20)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("te_scores:", {k: round(float(v), 3) for k, v in step.te_scores.items()})
```

```text
kept: ['driver', 'noise', 'trend', 'season']
te_scores: {'driver': 0.286, 'noise': 0.271, 'trend': 0.261, 'season': 0.336}
```

Warnings the run emitted (statsmodels `adfuller`/`kpss` return-type FutureWarnings and a pandas concat deprecation are omitted):

- `No features had Transfer Entropy significant at significance_level=0.05 for outcome 'y'. Keeping all features.`

With `n_permutations=20` nothing reached significance, and the step warned that it kept all features. The four scores are close (0.26 to 0.34). More permutations or more rows are needed before this means anything. The permutation test has no seed either: the scores repeat from run to run, but a rerun in this session kept only `season`, so the kept set is not reproducible at this setting.

**Dashboard.** runnable on this install; 6 parameters in its Parameters disclosure; marked `heavy`; score chart: transfer entropy (higher).

### `step_select_causal_impact`

Compares the outcome after an intervention date with a counterfactual built from the other series (Bayesian structural time series idea).

- **When to use:** A known intervention point and control series.
- **Pros:** Direct pre/post counterfactual.
- **Cons:** Needs an intervention that actually happened; here there is none.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_causal_impact(outcome="y", intervention_index=120)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("feature_weights:", {k: round(float(v), 3) for k, v in step.feature_weights.items()})
```

```text
kept: ['driver', 'noise', 'trend', 'season']
feature_weights: {'driver': 0.102, 'noise': 0.084, 'trend': 0.027, 'season': 0.198}
```

No intervention was built into this data, so the run only shows the call shape. It kept all four columns and published absolute regression weights, with `season` the largest.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; marked `heavy`; score chart: absolute regression weight (higher).

### `step_select_ccm`

Convergent cross mapping: tests for causal coupling in nonlinear dynamical systems by cross-mapping delay embeddings.

- **When to use:** Deterministic, nonlinear coupled systems.
- **Pros:** Handles nonlinear dynamics.
- **Cons:** Needs long, low-noise series; a stochastic AR process is not its use case.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_ccm(outcome="y", top_n=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("ccm_scores:", {k: round(float(v), 3) for k, v in step.ccm_scores.items()})
```

```text
kept: ['noise']
ccm_scores: {'driver': 0.125, 'noise': 0.22, 'trend': 0.248, 'season': 0.192}
```

CCM assumes a deterministic dynamical system, and this stochastic linear process does not suit it. The step has no seed: two runs of the same call kept `noise` and `trend` the first time and `noise` alone the second, and `driver` has the lowest skill (0.125) in the run shown.

**Dashboard.** runnable on this install; 5 parameters in its Parameters disclosure; marked `heavy`; score chart: CCM skill (higher).

### `step_select_ci_tests`

Runs several conditional-independence tests and keeps features that stay dependent on the outcome given others.

- **When to use:** A check that a dependence survives conditioning.
- **Pros:** Several tests, one verdict.
- **Cons:** Contemporaneous: ignores the two-month lag in this data.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_ci_tests(outcome="y", top_n=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['noise', 'trend']
```

It kept `noise` and `trend`, not `driver`. I believe the tests are contemporaneous while `driver` acts with a two-month lag, but I have not verified that from the source, so I will not call this a failure of the step.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; marked `heavy`; this step publishes one p-value per test and column, not one score.

### `step_select_ges`

Greedy Equivalence Search: learns a graph by greedily adding and removing edges under a BIC-type score.

- **When to use:** Static causal graph over tabular features.
- **Pros:** Score-based graph search.
- **Cons:** Greedy; contemporaneous only.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_ges(outcome="y", top_n=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['driver', 'noise', 'trend', 'season']
```

All four columns were kept even with `top_n=2`; the step publishes the learned graph rather than a per-column score, and I did not inspect it. It is a static graph, so the two-month lag is not used.

**Dashboard.** runnable on this install; 3 parameters in its Parameters disclosure; marked `heavy`; this step publishes the learned graph, not one score per column.

### `step_select_dynotears`

DYNOTEARS: learns contemporaneous and lagged edges of a dynamic Bayesian network with a continuous acyclicity penalty.

- **When to use:** Lagged causal graph on stationary series.
- **Pros:** Handles instantaneous and lagged effects.
- **Cons:** Optimisation can be numerically unstable; assumes stationarity.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_dynotears(outcome="y", top_n=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("edge_weights:", {k: round(float(v), 3) for k, v in step.edge_weights.items()})
```

```text
kept: ['driver', 'noise', 'trend', 'season']
edge_weights: {}
```

Warnings the run emitted (statsmodels `adfuller`/`kpss` return-type FutureWarnings and a pandas concat deprecation are omitted):

- `overflow encountered in matmul`
- `invalid value encountered in matmul`

This run raised numerical overflow warnings (listed after the output), the published `edge_weights` came back empty, and all four columns were kept, so it is effectively a keep-all result. `trend` is a random walk; I suspect that causes the overflow, but I did not test it. Difference the series first.

**Dashboard.** runnable on this install; 5 parameters in its Parameters disclosure; marked `heavy`; score chart: edge weight (higher).

### `step_select_dowhy`

A simplified DoWhy-style effect estimate per treatment (backdoor adjustment) ranked by effect size.

- **When to use:** A treatment-effect framing with adjustment.
- **Pros:** Familiar identification vocabulary.
- **Cons:** A simplified implementation: the docstring says it does not require the `dowhy` package.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_dowhy(outcome="y", top_n=2)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("causal_effects:", {k: round(float(v), 3) for k, v in step.causal_effects.items()})
```

```text
kept: ['driver', 'noise']
causal_effects: {'driver': 0.05, 'noise': 0.052, 'trend': 0.021, 'season': 0.048}
```

The step does not call the DoWhy library (its docstring says so). The estimated effects are nearly equal (0.05, 0.052, 0.021, 0.048), so the top two (`driver`, `noise`) are barely separated from `season`; do not read the ranking as causal.

**Dashboard.** runnable on this install; 3 parameters in its Parameters disclosure; marked `heavy`; score chart: estimated causal effect (magnitude).

### `step_select_iv`

Two-stage least squares with named instruments; keeps covariates whose first-stage F exceeds `min_f_stat`.

- **When to use:** You have a valid instrument for one treatment.
- **Pros:** Addresses an endogenous treatment.
- **Cons:** Needs a real instrument; here `noise` is a deliberately useless one.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_iv(outcome="y", treatment_col="driver", instrument_cols=["noise"])
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['driver', 'noise']
```

Warnings the run emitted (statsmodels `adfuller`/`kpss` return-type FutureWarnings and a pandas concat deprecation are omitted):

- `No covariate cleared min_f_stat=10.0 for treatment 'driver' with instruments ['noise']. No features selected (bake() will drop all candidate covariates, keeping only the `

The kept list is only the treatment (`driver`) and the instrument (`noise`), which are fixed inputs. `noise` is not a relevant instrument for `driver`, and the step warned that no covariate cleared `min_f_stat=10.0`, so no covariate is selected: the right answer for a useless instrument.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; no per-column score chart (kept and dropped lists only).

### `step_select_cointegration`

Keeps series cointegrated with the outcome (Engle-Granger style) at `alpha`.

- **When to use:** Non-stationary series that may share a stochastic trend.
- **Pros:** Finds long-run relationships.
- **Cons:** Needs integrated (I(1)) series; here only `trend` is.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_cointegration(outcome="y")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_pvalues:", {k: round(float(v), 3) for k, v in step._pvalues.items()})
```

```text
kept: ['driver', 'noise', 'trend', 'season']
_pvalues: {'driver': 0.0, 'noise': 0.0, 'trend': 0.0, 'season': 0.0}
```

All four p-values print as 0.0 here, including for stationary columns. Cointegration testing presumes I(1) series, and `driver`, `noise` and `season` are stationary, so I would not read these p-values as evidence of cointegration. I have not traced why they are all 0.

**Dashboard.** runnable on this install; 2 parameters in its Parameters disclosure; marked `heavy`; score chart: cointegration test p-value (lower).

### `step_best_lag`

Uses Granger tests to pick the best lag per predictor and adds the lagged columns.

- **When to use:** Deciding which lags of each driver to feed a model.
- **Pros:** Turns a lag search into columns.
- **Cons:** Adds columns rather than only dropping them; linear causality only.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_best_lag(outcome="y", max_lag=6)
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
```

```text
kept: ['driver', 'noise', 'trend', 'season', 'driver_lag2', 'driver_lag3', 'driver_lag4', 'driver_lag5', 'driver_lag6', 'noise_lag1']
```

It adds `driver_lag2` through `driver_lag6` and `noise_lag1` to the table. The lowest `driver` lag, 2, matches the two-month lead built into the data.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; this step records the lags it chose per column, not a score.

### `step_select_autocorr_filter`

Drops features whose correlation with the outcome is explained by autocorrelation alone (cross-correlation after pre-whitening).

- **When to use:** Spurious trend-driven correlations.
- **Pros:** Guards against shared-trend correlation.
- **Cons:** Needs enough rows for pre-whitening.
- **Supervised (needs the outcome):** yes. **Optional package:** none beyond the base install.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 240
driver = rng.normal(size=n)
y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.5 * y[t - 1] + 1.0 * driver[t - 2] + rng.normal(scale=0.5)
df = pd.DataFrame({
    "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
    "driver": driver,                                   # leads y by two months
    "noise": rng.normal(size=n),                        # unrelated
    "trend": np.cumsum(rng.normal(size=n)),             # random walk, non-stationary
    "season": np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(scale=0.3, size=n),
    "y": y,
})

rec = recipe(df, "y ~ .").step_select_autocorr_filter(outcome="y")
prepped = rec.prep(df)
print("kept:", [c for c in prepped.bake(df).columns if c not in ("y", "date")])
step = prepped.prepared_steps[-1]
print("_ccf_scores:", {k: round(float(v), 3) for k, v in step._ccf_scores.items()})
```

```text
kept: ['noise', 'season']
_ccf_scores: {'driver': 0.053, 'noise': 0.113, 'trend': 0.09, 'season': 0.123}
```

The step removed `driver`, which does lead `y`, because its cross-correlation score (0.053) is below the default `threshold=0.1`; `noise` (0.113) and `season` (0.123) clear it. I have not worked out why `driver` scores so low.

**Dashboard.** runnable on this install; 4 parameters in its Parameters disclosure; score chart: cross-correlation score (higher).

## The classes behind two causal methods

`step_select_ci_tests` and `step_select_dynotears` build `StepSelectCITests` and `StepSelectDYNOTEARS`, both exported from `py_recipes` (module `py_recipes.steps.causal_selection_advanced`). They are useful when you construct steps directly or inspect `recipe.steps`.

| Class | Signature (from `inspect.signature`) | Notes |
|---|---|---|
| `StepSelectCITests` | `(outcome, tests=None, alpha=0.05, top_n=10, conditioning_set_size=2, skip=False, id=None)` | Partial correlation, chi-square and mutual-information tests; `conditioning_set_size` caps how many other features are conditioned on |
| `StepSelectDYNOTEARS` | `(outcome, max_lag=1, top_n=10, lambda_1=0.01, lambda_2=0.01, max_iter=100, skip=False, id=None)` | Continuous DAG optimisation with an acyclicity constraint over contemporaneous and lagged structure; `max_lag` sets the temporal depth, `lambda_1` and `lambda_2` are the regularisation weights |

```python
r1 = recipe(df, "y ~ .").step_select_ci_tests(outcome="y", top_n=2)
r2 = recipe(df, "y ~ .").step_select_dynotears(outcome="y", top_n=2)
print(type(r1.steps[-1]).__name__, type(r2.steps[-1]).__name__)
```

```text
StepSelectCITests StepSelectDYNOTEARS
```

(`df` here is the frame built in the `step_select_ci_tests` example above.) Both are supervised, so the outcome must be named. Their selections on the lagged example are shown in the two sections above.

## Lead and lag in the example series

The seeded monthly series in the Granger example has `y[t] = 0.5 y[t-1] + driver[t-2] + noise`. The left panel plots how strongly each column, shifted by k months, correlates with `y`. The right panel is the `step_select_granger(max_lag=4)` result on the same frame.

![Two panels. Left: lead-lag correlation against lag k from 0 to 8 for driver, noise and season. The driver line peaks near 0.8 at k = 2 and falls to about 0.4 at k = 3; noise and season stay near zero. Right: bars of minus log10 Granger p-value, with driver at about 84 and noise, trend and season near or below the dashed 0.05 line.](../images/ch155_lead_lag_granger.png)

*Seeded monthly series, 240 rows, seed 0; lead-lag correlation computed on rows 8 onward so every lag has data.*

The two views agree. Contemporaneous correlation (k = 0) would have shown the driver as almost unrelated to `y`, and a step that ignores lags would drop it. That is why the lag-aware steps in this chapter exist.

```mermaid
flowchart TD
    A{"Time series question"} -->|"which series lead the target"| B["step_select_granger, step_best_lag"]
    A -->|"nonlinear or non-Gaussian"| C["step_select_transfer_entropy, step_select_varlingam"]
    A -->|"several interacting series"| D["step_select_pcmci, step_select_dynotears"]
    A -->|"intervention date"| E["step_select_causal_impact"]
    A -->|"trending series"| F["step_select_cointegration, step_select_autocorr_filter"]
    A -->|"treatment effect"| G["step_select_dowhy, step_select_iv"]
```
