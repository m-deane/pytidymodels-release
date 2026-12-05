# Chapter 69: Feature Selection Deep Dive, the Complete Catalogue

This is the map for a seven-chapter tour of **every** feature selection technique in py-tidymodels. Chapter 68 is the playbook (when to reach for which family), Chapter 77 is an older method catalogue and Chapter 78 is the genetic algorithm. This chapter and Chapters 70 to 76 do something narrower and more mechanical: they list every selection step in the library, run each one on seeded synthetic data, show the real output, and say what the dashboard's Feature Selection page does with it.

## Learning Objectives

- State how many feature selection steps the library has and reproduce the count from code
- Place any step in one of seven families and say whether it needs the outcome and an optional package
- Read the master table to shortlist methods for a problem
- Explain what the dashboard's Feature Selection page runs, how it scores consensus, and what it cannot run on a given install
- Know which of this book's examples were executed here and which were not

## How the steps were counted

A step is in scope when it is a `Recipe` method that chooses or drops predictors. The catalogue `docs/reviews/feature-selection-catalogue.md` defines that as every `step_select_*`, every `step_filter_*`, the named selectors `step_boruta`, `step_rfe`, `step_vip`, `step_pvalue`, `step_vif`, `step_mrmr`, `step_sir`, `step_safe`, `step_safe_v2`, `step_eix`, `step_splitwise`, `step_best_lag`, `step_h_stat`, `step_zv`, `step_nzv` and `step_lincomb`, plus the two R-name aliases `step_predictors_best` and `step_predictors_desirability`. `step_select` (keep named columns) and `step_rm` are column edits and are left out.

```python
from py_recipes import Recipe

methods = sorted(n for n in dir(Recipe) if n.startswith("step_"))
by_prefix = [n for n in methods if n.startswith(("step_select_", "step_filter_"))]
named = ["step_boruta", "step_rfe", "step_vip", "step_pvalue", "step_vif", "step_mrmr",
         "step_sir", "step_safe", "step_safe_v2", "step_eix", "step_splitwise",
         "step_best_lag", "step_h_stat", "step_zv", "step_nzv", "step_lincomb"]
aliases = ["step_predictors_best", "step_predictors_desirability"]
selectors = set(by_prefix) | set(named) | set(aliases)

print("Recipe step methods:", len(methods))
print("step_select_* / step_filter_*:", len(by_prefix))
print("named selectors:", len(named), "| R-name aliases:", len(aliases))
print("selection steps in total:", len(selectors))
print("every one is a Recipe method:", all(callable(getattr(Recipe, n, None)) for n in selectors))
```

```text
Recipe step methods: 184
step_select_* / step_filter_*: 60
named selectors: 16 | R-name aliases: 2
selection steps in total: 78
every one is a Recipe method: True
```

**The enumerated count is 78 steps**: 60 by prefix, 16 named, 2 aliases. The dashboard parses the same catalogue file and must agree:

```python
import sys
sys.path.insert(0, "react-dashboard/backend")

from collections import Counter
from services.feature_selection_catalogue import load_feature_selection_catalogue
from py_recipes import Recipe

rows = load_feature_selection_catalogue()
print("catalogue rows:", len(rows))
for family, n in Counter(r["group"] for r in rows).items():
    print(f"  {n:2d}  {family}")
by_prefix = {n for n in dir(Recipe) if n.startswith(("step_select_", "step_filter_"))}
print("prefix-matched steps missing from the catalogue:", sorted(by_prefix - {r["step"] for r in rows}))
```

```text
catalogue rows: 78
  10  Unsupervised filters
  16  Supervised filters
  17  Importance and wrappers
   7  Embedded and search
  14  Time series and causal
   6  Extraction and interactions
   8  Meta selectors
prefix-matched steps missing from the catalogue: []
```

The families below are the dashboard's own seven groups, so the chapter split follows the page.

| Chapter | Family | Steps |
|---|---|---|
| 151 | Unsupervised filters | 10 |
| 152 | Supervised filters | 16 |
| 153 | Importance and wrappers | 17 |
| 154 | Embedded and search | 7 |
| 155 | Time series and causal | 14 |
| 156 | Extraction and interactions | 6 |
| 157 | Meta selectors | 8 |

![Horizontal bar chart of selection step counts per dashboard family: unsupervised filters 10, supervised filters 16, importance and wrappers 17, embedded and search 7, time series and causal 14, extraction and interactions 6, meta selectors 8.](../images/ch150_family_counts.png)

*Steps per family, read from the dashboard's own catalogue service on this install (78 rows).*

Three caveats on the count. `step_predictors_best` and `step_predictors_desirability` call `step_select_auto`, so they are aliases rather than separate algorithms (the catalogue and the dashboard still list them as 78 rows). `step_safe` is deprecated and constructs `step_safe_v2`. And three steps do not drop columns: `step_sir` replaces columns with projections, `step_h_stat` adds interaction columns, and `step_best_lag` adds lag columns. They are in the catalogue because they are supervised and reshape the feature set.

## The one pattern every step shares

A selection step is a recipe step. `prep()` learns a column mask on the training rows, and `bake()` applies it. Put one inside a `Workflow` and the mask never sees the holdout.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({"x1": x1, "x2": x2, "x4": x4, "const": 1.0})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)

rec = recipe(df, "y ~ .").step_zv()      # 1. describe the step
prepped = rec.prep(df)                   # 2. learn the mask on the training rows
print(type(prepped).__name__)
print(list(prepped.bake(df).columns))    # 3. apply it (to training or new data)
```

```text
PreparedRecipe
['x1', 'x2', 'x4', 'y']
```

Every example in the next seven chapters repeats this, adding a data frame and one step. Where a step publishes per-column scores, the example also prints them by reading a private attribute of the prepared step (for example `_importances`). Those names are the same ones the dashboard reads (`_STEP_SCORES` in `services/feature_selection_service.py`). They are not a public API and can change.

Selection inside a workflow looks like this:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 300
x1, x2, x4 = rng.normal(size=(3, n))
df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x1 + rng.normal(scale=0.1, size=n), "x4": x4})
df["y"] = 2 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n)
train, test = df.iloc[:225], df.iloc[225:]

rec = recipe(train, "y ~ .").step_select_lasso(outcome="y", threshold=0.1)
fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
print(fit.predict(test).head(3))
```

```text
        .pred
225  3.578022
226 -0.693852
227 -0.714053
```

## The master table

All 78 steps. "Supervised" is the catalogue's allowlist flag (`py_workflows/supervised_steps.py`): a step on it needs the outcome during `prep()`, and a workflow treats it as supervised. "When", "Pros" and "Cons" are guidance I wrote from each step's documented mechanics and the run shown in its chapter. They are judgments, not benchmark results.

| Step | Family | Supervised | Optional package | When to use | Pros | Cons |
|---|---|---|---|---|---|---|
| `step_zv` | Unsupervised filters | no | none | First step of any recipe | Free and deterministic | Misses near-constant columns |
| `step_nzv` | Unsupervised filters | no | none | After `step_zv`, before any model | Cheap, catches rare-flag columns | Rule-of-thumb cut-offs; can drop a rare but real signal |
| `step_lincomb` | Unsupervised filters | no | none | Before OLS, GLM or anything that inverts X'X | Removes exact rank deficiency | Only exact (to `threshold`) dependence; says nothing about near-collinearity |
| `step_filter_missing` | Unsupervised filters | no | none | Before imputation, to avoid imputing a column that is mostly empty | Trivial to explain and audit | Does not ask whether missingness is informative |
| `step_vif` | Unsupervised filters | no | none | Linear and GLM models where coefficients must be interpretable | Directly targets multicollinearity | Does not look at the outcome, so it can drop the better member of a pair |
| `step_select_psi` | Unsupervised filters | no | `feature_engine` | Models that will be scored on data from a later period | Cheap drift screen | Needs `feature_engine`; compares halves, not a true train/serve split |
| `step_select_variance_threshold` | Unsupervised filters | no | none | A scale-aware version of the near-zero-variance screen | One number to tune | Variance depends on units, so standardise or compare like with like |
| `step_select_stationary` | Unsupervised filters | no | none | Time-series features you will difference or model in levels | Removes random-walk regressors that create spurious fits | Unit-root tests have low power on short series; keeps what looks stationary, not what predicts |
| `step_select_seasonal` | Unsupervised filters | no | none | When you want only features carrying the calendar cycle | Quick seasonality screen | Keeps strong seasonality only; silent about trend or lead-lag |
| `step_select_domain_constraints` | Unsupervised filters | no | none | Last step, to enforce what the business insists on | Encodes domain knowledge explicitly | Overrides the statistics; a wrong rule is silently obeyed |
| `step_select_corr` | Supervised filters | yes | none | A fast redundancy prune that does look at the outcome | Cheap; the outcome decides which copy survives | Pairwise and linear only; a chance difference in correlation picks the winner |
| `step_select_corr_cluster` | Supervised filters | yes | none | Groups of mutually correlated predictors, not just pairs | Order independent; one representative per cluster | Cut height (`threshold`) needs thought; correlation is linear only |
| `step_select_smart_corr` | Supervised filters | yes | `feature_engine` | When you already use feature-engine | Group-wise rather than pairwise | Optional dependency |
| `step_filter_anova` | Supervised filters | yes | none | Quick first screen for a numeric outcome | Very fast; deterministic | Univariate and linear: blind to interactions and redundancy |
| `step_filter_rf_importance` | Supervised filters | yes | none | Nonlinear signal, mixed scales, no parametric assumption | Catches nonlinearity and interactions | Impurity importance favours correlated and high-cardinality columns; random seed matters |
| `step_filter_mutual_info` | Supervised filters | yes | none | Nonlinear monotone or non-monotone dependence | Not limited to linear relationships | Estimator is noisy on small samples; redundancy is ignored |
| `step_filter_roc_auc` | Supervised filters | yes | none | Binary or multiclass classification screens | Threshold has a plain meaning (0.5 is chance) | Univariate; classification only |
| `step_filter_chisq` | Supervised filters | yes | none | Categorical predictors and a class outcome | Classical test with a p-value | Built for categorical predictors; behaviour on continuous columns not checked here |
| `step_pvalue` | Supervised filters | yes | none | Inference-minded linear or GLM work | Multiplicity-adjusted, interpretable | Model-based: assumes the fitted model's form is right |
| `step_select_univariate` | Supervised filters | yes | none | When you want a named scikit-learn score | Familiar scores | Same blind spots as any univariate filter |
| `step_select_auto` | Supervised filters | yes | none | A defensible default when you do not want to pick one score | Several scores in one step; `top_n` and `prop_terms` can be tuned | Scores are still univariate |
| `step_predictors_best` | Supervised filters | yes | none | If you know the R `recipes` / `colino` vocabulary | Same as `step_select_auto` | Same as `step_select_auto` |
| `step_predictors_desirability` | Supervised filters | yes | none | Same as `step_select_auto` when you want to supply your own desirability specification | Same as `step_select_auto` | Same as `step_select_auto` |
| `step_select_probe` | Supervised filters | yes | none | You want a data-driven noise floor instead of a hand-set threshold | Threshold comes from the data itself | Depends on the estimator and on probe count; seeded randomness |
| `step_mrmr` | Supervised filters | yes | none | Many correlated candidates and a fixed budget of features | Explicitly penalises redundancy | Greedy; needs `n_features` up front |
| `step_select_hsic_lasso` | Supervised filters | yes | `pyHSICLasso` | Nonlinear dependence with redundancy control | Handles nonlinearity and redundancy together | Optional dependency; kernel computation grows with rows |
| `step_select_shap` | Importance and wrappers | yes | `shap` | Tree or linear models where attribution should match the fitted model | Model-specific, additive attributions | Needs `shap`; costs a model fit per fold; correlated columns share credit |
| `step_select_permutation` | Importance and wrappers | yes | none | Model-agnostic importance on held-out data | Works with any estimator; uses held-out rows | Shuffling a column breaks its link to correlated ones, which can mislead |
| `step_select_lofo` | Importance and wrappers | yes | none | Small to medium feature sets where one fit per feature is affordable | Direct 'what do we lose without it' answer | One refit per feature per fold; a correlated pair each looks unimportant because the twin covers for it |
| `step_boruta` | Importance and wrappers | yes | none | You want every relevant feature, not a minimal set | Principled test against shadow features | Slow on wide data; all-relevant is a different goal from minimal |
| `step_rfe` | Importance and wrappers | yes | none | A fixed feature budget with a model that exposes coefficients or importances | Simple, well known | Needs the target count in advance; greedy |
| `step_vip` | Importance and wrappers | yes | none | Many correlated predictors where partial least squares is natural | Handles collinearity through latent components | Linear; the 1.0 threshold is a convention |
| `step_select_powershap` | Importance and wrappers | yes | `powershap` | You want a statistical test around SHAP importance | Gives a significance decision, not just a rank | Optional dependency; many fits |
| `step_select_shaprfecv` | Importance and wrappers | yes | `probatus` | A model-aware elimination path with a CV-chosen size | Chooses the feature count by CV | Optional dependency; many fits |
| `step_select_sage` | Importance and wrappers | yes | `sage` | You want a global, loss-based Shapley importance | Accounts for feature interactions in the attribution | Optional dependency; needs an estimator |
| `step_select_purged_background_shap` | Importance and wrappers | yes | `shap` | SHAP on autocorrelated data | Avoids background rows that leak the test period | Needs `shap`; slower than plain SHAP |
| `step_select_block_permutation` | Importance and wrappers | yes | none | Time-series features where an i.i.d. shuffle would fool the test | Respects serial dependence; FDR-aware | Block size matters; more repeats cost time |
| `step_select_fold_aware_importance` | Importance and wrappers | yes | none | Selection that sits inside an outer resampling loop | Leakage-safe by construction | Costs an inner CV; method and guard are choices to make |
| `step_select_knockoff` | Importance and wrappers | yes | `knockpy` | You need an explicit FDR guarantee | Controls FDR rather than a score cut-off | Optional dependency; the guarantee rests on the knockoff assumptions |
| `step_select_stability` | Importance and wrappers | yes | none | Noisy, high-variance selectors you want to steady | Selections that survive resampling | Many fits; frequency threshold is a tuning knob |
| `step_select_ts_stability` | Importance and wrappers | yes | none | Wrap any selector to demand it holds up across time | Turns any selector into a stability test | `base_step` must be a step object, so the wrapped step's own cost multiplies by folds |
| `step_select_ts_cv` | Importance and wrappers | yes | none | Selection must line up with the outer CV's folds | Same folds as the model validation | You must build and pass a CV object |
| `step_select_consensus_boruta` | Importance and wrappers | yes | none | A steadier all-relevant answer than one Boruta run | Reduces run-to-run variation | n_runs times the cost of Boruta |
| `step_select_lasso` | Embedded and search | yes | none | Linear signal, many predictors, a need for a sparse model | Selection and fitting in one step; alpha chosen by CV | Linear; with a correlated pair it tends to keep one |
| `step_select_ridge` | Embedded and search | yes | none | Correlated predictors where you only want a ranking | Stable with collinearity | Ridge never sets a coefficient to zero, so you must choose the cut |
| `step_select_elastic_net` | Embedded and search | yes | none | Correlated predictors where Lasso would arbitrarily keep one | Groups of correlated predictors survive together | Two penalties to set (`alpha`, `l1_ratio`) |
| `step_select_sgl` | Embedded and search | yes | `asgl` | Lag families or grouped dummies you want kept or dropped together | Group-level selection | Optional dependency; you must define the groups |
| `step_select_stepwise` | Embedded and search | yes | none | Small linear models where an information criterion is the goal | Classical and quick | Greedy; known to overfit and give optimistic p-values |
| `step_select_genetic_algorithm` | Embedded and search | yes | none | Subset interactions matter and a fit per candidate is affordable | Searches subsets, not single columns | Expensive; results depend on population, generations and seed |
| `step_select_genetic_rl` | Embedded and search | yes | `torch` | A GA that stalls on a wide table | Learned mutation can explore better than uniform bit flips | Needs PyTorch for its default settings; most complex method in the library |
| `step_select_granger` | Time series and causal | yes | none | Which series lead the target | Interpretable lead-lag test with the lag it found | Linear predictive causality only; sensitive to non-stationarity |
| `step_select_pcmci` | Time series and causal | yes | `tigramite` | Several interacting series and you want conditional, lagged parents | Conditions on other variables, not just pairs | Needs `tigramite`; assumes stationarity (the step warns) |
| `step_select_varlingam` | Time series and causal | yes | none | Non-Gaussian multivariate series | Can identify direction without interventions | Needs non-Gaussian noise; ICA may not converge |
| `step_select_transfer_entropy` | Time series and causal | yes | none | Nonlinear lead-lag that Granger tests miss | Model free | Needs lots of data; permutation test is noisy at 20 permutations |
| `step_select_causal_impact` | Time series and causal | yes | none | A known intervention point and control series | Direct pre/post counterfactual | Needs an intervention that actually happened; here there is none |
| `step_select_ccm` | Time series and causal | yes | none | Deterministic, nonlinear coupled systems | Handles nonlinear dynamics | Needs long, low-noise series; a stochastic AR process is not its use case |
| `step_select_ci_tests` | Time series and causal | yes | none | A check that a dependence survives conditioning | Several tests, one verdict | Contemporaneous: ignores the two-month lag in this data |
| `step_select_ges` | Time series and causal | yes | none | Static causal graph over tabular features | Score-based graph search | Greedy; contemporaneous only |
| `step_select_dynotears` | Time series and causal | yes | none | Lagged causal graph on stationary series | Handles instantaneous and lagged effects | Optimisation can be numerically unstable; assumes stationarity |
| `step_select_dowhy` | Time series and causal | yes | none | A treatment-effect framing with adjustment | Familiar identification vocabulary | A simplified implementation: the docstring says it does not require the `dowhy` package |
| `step_select_iv` | Time series and causal | yes | none | You have a valid instrument for one treatment | Addresses an endogenous treatment | Needs a real instrument; here `noise` is a deliberately useless one |
| `step_select_cointegration` | Time series and causal | yes | none | Non-stationary series that may share a stochastic trend | Finds long-run relationships | Needs integrated (I(1)) series; here only `trend` is |
| `step_best_lag` | Time series and causal | yes | none | Deciding which lags of each driver to feed a model | Turns a lag search into columns | Adds columns rather than only dropping them; linear causality only |
| `step_select_autocorr_filter` | Time series and causal | yes | none | Spurious trend-driven correlations | Guards against shared-trend correlation | Needs enough rows for pre-whitening |
| `step_safe` | Extraction and interactions | yes | `ruptures`, `kneed` | Prefer `step_safe_v2` | Interpretable binned features | Deprecated; needs `ruptures` and `kneed` |
| `step_safe_v2` | Extraction and interactions | yes | `ruptures` | A transparent model that keeps a black box's nonlinearity | Selection and feature construction together | Needs `ruptures`; adds many columns |
| `step_eix` | Extraction and interactions | yes | none | A boosted model is the end goal and you want its interactions | Uses the trees' own gain statistics | Needs a fitted boosted model; adds interaction columns |
| `step_splitwise` | Extraction and interactions | yes | none | Linear models that should capture thresholds | Transparent encodings; decides per column | Replaces columns, so the feature set changes shape |
| `step_sir` | Extraction and interactions | yes | none | Wide predictors with a low-dimensional signal | Supervised, unlike PCA | Outputs new axes (`SIR_1`, ...), not original columns |
| `step_h_stat` | Extraction and interactions | yes | none | Looking for interactions to hand to a linear model | Measures interaction strength directly | Quadratic in the number of predictors; adds columns |
| `step_select_two_stage` | Meta selectors | yes | none | A cheap filter followed by an expensive ranker | Names a common pattern | Order matters: the first stage decides which of a collinear pair survives |
| `step_select_aggregator` | Meta selectors | yes | none | You have run several selectors and want a consensus | Transparent vote counts | Steps must be prepared and expose a selected-feature list |
| `step_select_ensemble` | Meta selectors | yes | none | A one-step consensus without building each step | No need to prepare steps yourself | Fixed list of method names |
| `step_select_screening` | Meta selectors | yes | none | Thousands of candidate columns | Makes an expensive method affordable | A screen that misses a feature cannot be undone later |
| `step_select_for_model` | Meta selectors | yes | none | You do not want to choose a method per model | Model-aware default | A fixed policy; the routing is not a substitute for checking the result |
| `step_select_grouped` | Meta selectors | yes | none | Panel data where stacking rows would let big groups dominate | Group-aware selection | Needs a group column; the per-group `local_step` path raised warnings in my test |
| `step_select_monotonic` | Meta selectors | yes | none | A model that should respect a monotone relationship | Rank-based, so robust to outliers and monotone nonlinearity | Blind to non-monotone effects |
| `step_select_regime_aware` | Meta selectors | yes | none | Relationships that differ between calm and turbulent periods | Selection that is aware of regime changes | Regime detection is itself a modelling choice |

## What ran and what did not

Each step's example was executed in this repository's virtual environment. **68 of 78 ran to completion; 10 raised an `ImportError` because an optional package is missing**, and the chapter shows the real error:

`step_select_psi`, `step_select_smart_corr`, `step_select_hsic_lasso`, `step_select_powershap`, `step_select_shaprfecv`, `step_select_sage`, `step_select_knockoff`, `step_select_sgl`, `step_safe`, `step_safe_v2`.

Some of the 78 ran but gave results that should not be trusted on this data, and each chapter says so where it happened (for example `step_select_varlingam` on Gaussian noise, or `step_filter_chisq` returning all-zero scores). A step that runs is not evidence that the method is right for your data.

One environment detail: `torch` was not installed when I started and appeared in the shared virtual environment during the session. `step_select_genetic_rl` therefore raised `ImportError` on my first attempt and runs in the final examples. The dashboard screenshots below were captured earlier and show it as not runnable.

## The dashboard Feature Selection page

The page lives in the classic sidebar as **Feature Selection** and works on an uploaded CSV or Parquet, or on the dataset loaded on the Data tab. The backend routes are under `/api/feature-selection` (`react-dashboard/backend/api/routes/feature_selection.py`), the logic is in `services/feature_selection_service.py`, and the front end is `frontend/src/features/featureSelection/`. Every score and every kept or dropped column comes from a real `py_recipes` step; the service says in its header that nothing is fabricated.

What the code does, as read from those files:

- `GET /steps` returns the catalogue with one `runnable` flag per step. A step is not runnable when it needs an optional package that is missing or a group column that has not been chosen. This install, right now:

```python
import sys
sys.path.insert(0, "react-dashboard/backend")

from services.feature_selection_service import list_feature_selection_steps

steps = list_feature_selection_steps()
blocked = [s for s in steps if not s["runnable"]]
print("runnable:", len(steps) - len(blocked), "of", len(steps))
for s in blocked:
    print(" ", s["step"], "->", s["not_runnable_reason"])
```

```text
runnable: 67 of 78
  step_select_psi -> needs the optional package 'feature_engine', which is not installed
  step_select_smart_corr -> needs the optional package 'feature_engine', which is not installed
  step_select_hsic_lasso -> needs the optional package 'pyHSICLasso', which is not installed
  step_select_powershap -> needs the optional package 'powershap', which is not installed
  step_select_shaprfecv -> needs the optional package 'probatus', which is not installed
  step_select_sage -> needs the optional package 'sage', which is not installed
  step_select_knockoff -> needs the optional package 'knockpy', which is not installed
  step_select_sgl -> needs the optional package 'asgl', which is not installed
  step_safe -> needs the optional packages 'ruptures' and 'kneed', which are not installed
  step_safe_v2 -> needs the optional package 'ruptures', which is not installed
  step_select_grouped -> needs a group column: choose one under Column roles
```

- `GET /eda/{file_id}` returns a column profile, correlations and VIF over the file before you run anything.
- `POST /run` runs each selected method in its own spawned process, `n_jobs` at a time, with a cap of 25 methods (`MAX_METHODS`). A method that fails is reported as `error` for that method; it never fails the whole request. A run with a `run_id` can be cancelled.
- The response carries per-method `kept` and `dropped` lists with status `ok`, `error`, `skipped` or `cancelled`, and a consensus table. A method that kept every column as a fallback casts no vote.
- `stability_folds` (2 to 10) adds a stability table: how often each method keeps each column across leave-one-block-out folds.
- With **Run per group** ticked and a group column chosen, each method runs on every group's own rows, and the page adds a cross-group consensus. Groups with fewer than `min_group_rows` (default 30) rows are skipped and reported, never pooled.
- Methods are limited to the page's catalogue. Object parameters (an estimator, a nested step, a CV splitter) are built server-side from an allowlist in `services/feature_selection_objects.py`, never from a class name sent by the client.

### Screenshots

These are real captures of the dashboard running locally on the bundled `refinery_margins` example (the capture notes are in the screenshot catalogue). The first shows the dataset picker, column roles and the method catalogue.

![Feature Selection page: dataset picker, column roles and the method catalogue with its families.](../images/dash/dash_featsel_catalogue.png)

The method catalogue is grouped into the seven families, each with a count, and every method has a Parameters disclosure. Methods that cannot run say why, and steps flagged `heavy` are the slow ones.

![Method catalogue expanded: Embedded and search family, with heavy badges and a not-runnable note for step_select_sgl (asgl) and step_select_genetic_rl (torch).](../images/dash/dash_featsel_methods.png)

After ticking the five-method starter set (`step_zv`, `step_vif`, `step_select_corr`, `step_select_lasso`, `step_filter_rf_importance`) the Run button reads "Run 5 methods" with 17 candidate columns.

![Feature Selection page before a run: Run 5 methods, 17 candidate columns, empty Results panel.](../images/dash/dash_featsel_before_run.png)

The results table shows one row per method with status, kept and dropped counts and time. In this capture the stacked-panel warning appears because the group column `country` has 10 groups and "Run per group" was off. The Apply button reads "Apply 13 columns (kept by at least 3 of 5 methods)".

![Results table for the five starter methods with a stacked-panel warning and an Apply button.](../images/dash/dash_featsel_results.png)

The consensus view charts how many methods kept each column (0 to 5) next to a Column, Votes and Kept-by table.

![Consensus bar chart: methods keeping each column, with a votes table.](../images/dash/dash_featsel_consensus.png)

I could not capture per-group results, the score charts or the stability table, and no screenshot of those exists in the catalogue, so the chapters describe them from the code only.

## Which family first

```mermaid
flowchart TD
    A["Start: candidate columns"] --> B{"Constant, collinear or mostly missing?"}
    B -->|yes| C["Unsupervised filters, Ch 151"]
    B -->|no| D{"Need a fast rank against the outcome?"}
    D -->|yes| E["Supervised filters, Ch 152"]
    D -->|no| F{"Predictors are lagged series?"}
    F -->|yes| G["Time series and causal, Ch 155"]
    F -->|no| H{"Want a sparse linear model?"}
    H -->|yes| I["Embedded and search, Ch 154"]
    H -->|no| J["Importance and wrappers, Ch 153"]
    C --> K["Combine with meta selectors, Ch 157"]
    E --> K
    G --> K
    I --> K
    J --> K
```

## Choosing, in one table

| Situation | Start with | Chapter |
|---|---|---|
| Constant, collinear or mostly missing columns | `step_zv`, `step_nzv`, `step_filter_missing`, `step_vif` | 151 |
| A fast rank against the outcome | `step_filter_anova`, `step_filter_mutual_info`, `step_select_auto` | 152 |
| Which columns a model uses | `step_select_permutation`, `step_boruta`, `step_select_shap` | 153 |
| Sparse linear model | `step_select_lasso`, `step_select_elastic_net` | 154 |
| Which series leads the target | `step_select_granger`, `step_best_lag`, `step_select_pcmci` | 155 |
| Interactions or thresholds for a linear model | `step_h_stat`, `step_splitwise` | 156 |
| Combine several selectors | `step_select_ensemble`, `step_select_aggregator` | 157 |

## Exercises

1. Run `step_select_corr` with `drop_policy="higher_index"` and with the default on the data in Chapter 71, and explain why the two keep different members of the `x1`/`x3` pair.
2. Pick three steps from the master table that you expect to disagree on a correlated pair and check on your own data.
3. On the dashboard, run the starter set on a file of your own, then tick "Run per group" and compare the cross-group consensus with the pooled one.
