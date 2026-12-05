# Chapter 68: Feature Selection Playbook

> **Deep dive:** Chapters 69 to 76 enumerate all 78 feature selection steps, run each one, and describe the dashboard Feature Selection page. Start at [Chapter 69](150-feature-selection-deep-dive-catalogue.md).

![Part VII opener: a funnel sieving a cloud of particles so only a few bright ones pass through, with a night owl beside it.](../images/art/art-part07-feature-selection.jpg)

Chapter 77 is the method catalog. Chapter 78 is the genetic-algorithm chapter. Chapter 12 is dimensionality *reduction* (new axes instead of dropped columns). This chapter is the missing **playbook**: what feature selection *is*, when each family earns its keep, how the same steps run in a `Recipe` / `Workflow`, and how Spatial Hub's Build templates fire those steps without reimplementing them.

![Style A: filter (VIF / corr / NZV) then screen (perm / knockoff) then search (GA / NSGA-II) then bake the survivor mask. Prep on train only.](../images/style-a/sa_ch47_select_ladder.png)

## Learning Objectives

- Distinguish selection (keep named columns) from reduction (PCA / PLS invent axes) and from formula screening (`DatasetVariant`, Chapter 24)
- Place every `step_select_*` / `step_vif` / `step_boruta` family on a cheap → expensive ladder
- Choose a first-pass recipe for tabular, time-series, panel, and causal questions
- Run regularization as *embedded* selection (`step_select_lasso` / `step_select_sgl`) versus a filter (`step_vif`)
- Know when `step_select_genetic_rl` is worth the extra wall-clock over vanilla GA
- Drive the same steps from Spatial Hub Build (Filtering / Screening / Genetic templates) with `per_group_prep=True`

## What it is (and is not)

Feature selection is a **recipe step**. During `prep()` on the training window it learns a column mask; during `bake()` it applies that mask to new data. The outcome column is excluded by the default selector (Chapter 9 / 181). If the step sits inside a `Workflow`, the mask cannot see the holdout; that is the leak-safe contract.

`step_select_auto` is the blended filter. It scores each numeric predictor on the training rows only (`corr`, `variance`, `mutual_info`), maps each score through the same Derringer ramp the workflow-set desirability table uses, and keeps `top_n` columns or a `prop_terms` fraction. Both of those arguments accept `tune()`. `score_corr`, `score_variance`, and `score_mutual_info` return a `ScoreResult` for one of those scorers. `step_predictors_best` and `step_predictors_desirability` (singular: `step_predictor_best`, `step_predictor_desirability`) call `step_select_auto` and keep the same columns. Desirability defaults to all three scores. `suggest_model_type(data, outcome)` labels the outcome as count, binary, continuous, or intermittent; `auto_ml(..., model_type="auto")` records that label on the result.

It is **not**:

- Dimensionality reduction (`step_pca`, `step_pls`, `step_ica`, `step_kpca`): those *replace* columns with components. See Chapter 12.
- Formula screening (`generate_formula_combinations`, `WorkflowSet.from_cross`): those compare *whole recipes × models*, not columns inside one recipe. See Chapter 24.
- Hyperparameter search (`tune_genetic`): that evolves `trees=` / `learn_rate=`, not a feature mask. See Chapter 22 vs Chapter 78.

![Style A: selection keeps named columns (price stays, id dropped); reduction invents PC1 / PC2.](../images/style-a/sa_ch16_reduce_vs_select.png)

!!! tip "Key Point"
    If you still need to *name* the lever (price, promo, lag_7), select. If you only need a lower-dimensional numeric block for a black-box model, reduce.

## When to reach for which family

![Style A: Filter (fast VIF), Wrapper (Boruta / RFE / SHAP), Causal (Granger / PCMCI), Evolve (GA / RL-GA).](../images/style-a/sa_ch47_when_to_use.png)

| Question you are actually asking | Reach for | Do not start with |
|----------------------------------|-----------|-------------------|
| "Which columns are collinear / near-zero / drifting?" | `step_vif`, `step_nzv` / `step_select_corr`, `step_select_psi` | GA |
| "Which columns should several cheap scores agree on?" | `step_select_auto(scores=["corr", "variance"], top_n=10)` | a single filter |
| "Which columns a *model* actually uses?" | `step_select_permutation`, `step_select_shap`, `step_boruta`, `step_rfe` | VIF alone |
| "Which series *lead* the target?" | `step_select_granger`, `step_select_pcmci`, `step_select_varlingam` | contemporaneous corr |
| "Which *subset* is jointly best?" | `step_select_genetic_algorithm` (Chapter 78) | single-feature ranks |
| "The GA stalled on a wide table" | `step_select_genetic_rl` (CQL / IQL / BC mutation) | more generations of uniform bit-flip |
| "I must keep promo and forbid `customer_id`" | `step_select_domain_constraints` after any statistical step | hoping the GA notices |
| "Linear model, grouped lags" | `step_select_sgl` (`pip install asgl`) | independent lasso |
| "FDR, not a score threshold" | `step_select_knockoff` (`[knockoff]` extra) | unadjusted p-values |
| "Nonlinear relevance + redundancy" | `step_select_hsic_lasso` (`[hsic]` extra) | Pearson corr |
| "Panel: one recipe, many stores" | `step_select_grouped` | pooled SHAP on stacked rows |
| "Route by the *downstream* model" | `step_select_for_model(model_type=…, estimator=…)` | one method for trees *and* OLS |

!!! warning "Warning"
    Supervised steps (`step_select_shap`, `step_select_permutation`, `step_select_lofo`, GA, …) must prep on **train** (or the inner CV fold). Spatial Hub flags this: if those steps are on the recipe, leaving `per_group_prep=False` on a nested fit can leak other groups' rows into the mask.

## The cheap-to-expensive ladder

A default that does not embarrass you:

1. **Filter**: `step_nzv` / `step_select_variance_threshold` → `step_select_corr` / `step_select_smart_corr` / `step_select_corr_cluster` → `step_vif(threshold=5)`. `method="ts"` fits each auxiliary regression with a HAC covariance, but VIF depends only on R², so it returns the same values as the default `method="standard"`; see Chapter 181.
2. **Time-series screens** (only if the table is a series): `step_select_autocorr_filter` → `step_select_stationary` / `step_select_cointegration` / `step_select_seasonal` → `step_select_ts_stability` or `step_select_ts_cv`.
3. **Screen**: `step_select_permutation` or `step_select_fold_aware_importance` (inner-CV / holdout guard) or `step_select_block_permutation` when autocorrelation would fool i.i.d. shuffles.
4. **Search** (optional): GA / NSGA-II on the survivors. Warm-start from the screen.
5. **Gate**: `step_select_domain_constraints(must_keep=…, forbidden=…)`.

```python title="A leak-safe selection recipe inside a Workflow"
from sklearn.linear_model import LinearRegression
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

rec = (
    recipe(train, "demand ~ .")
    .step_lag(["demand"], lags=[1, 7, 14])
    .step_vif(threshold=5.0, outcome="demand")
    .step_select_autocorr_filter(outcome="demand", p=7, threshold=0.1)
    .step_select_permutation(outcome="demand", model=LinearRegression(), top_n=20, cv_type="timeseries")
    .step_select_domain_constraints(must_keep=["promo"], forbidden=["store_id"])
    .step_normalize()
    .step_naomit()
)
fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
```

The permutation step needs a plain scikit-learn estimator, because it clones the model per fold. A parsnip `linear_reg()` doesn't work there. `step_select_autocorr_filter` takes the AR order `p` and a residual cross-correlation `threshold`; there is no `lags` argument.

![Style A: prep learns the mask on train; bake applies it to new_data. Never prep(test).](../images/style-a/sa_ch25_select_in_workflow.png)

### Worked example: the ladder on 57 rows of refinery margins

This runs the recipe above on `_md/__data/preem.csv` (57 monthly rows; columns shortened for readability). That is a small sample, and the example is built to show why: the selection is not stable. The final model is fitted on the first 44 rows; the three windows at the end refit the same recipe on overlapping slices of 30 rows.

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

d = pd.read_csv("_md/__data/preem.csv", encoding="utf-8-sig", parse_dates=["date"]).drop(columns=["totaltar"])
d.columns = ["date", "diesel_crack", "hsfo_crack", "lsfo_crack", "ulsfo_crack",
             "gasoline_crack", "vlsfo_crack", "sweet_margin", "target"]
train, test = d.iloc[:44], d.iloc[44:]

rec = (
    recipe(train, "target ~ .")
    .step_vif(threshold=5.0, outcome="target")
    .step_select_autocorr_filter(outcome="target", p=3, threshold=0.1)
    .step_select_permutation(outcome="target", model=LinearRegression(), top_n=4, cv_type="timeseries", n_jobs=1, random_state=42)
    .step_select_domain_constraints(must_keep=["sweet_margin"], forbidden=["vlsfo_crack"])
    .step_normalize()
    .step_naomit()
)
fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
print(fit.extract_outputs()[1][["variable", "coefficient"]].round(3).to_string(index=False))

# How stable is the selection? Refit the same recipe on three overlapping windows.
for lo, hi in [(0, 30), (7, 37), (14, 44)]:
    w = d.iloc[lo:hi]
    r = (recipe(w, "target ~ .")
         .step_vif(threshold=5.0, outcome="target")
         .step_select_autocorr_filter(outcome="target", p=3, threshold=0.1)
         .step_select_permutation(outcome="target", model=LinearRegression(), top_n=4,
                                  cv_type="timeseries", n_jobs=1, random_state=42))
    f = workflow().add_recipe(r).add_model(linear_reg()).fit(w)
    print(f"rows {lo}-{hi}:", sorted(set(f.extract_outputs()[1]["variable"]) - {"Intercept"}))
```

Output, as run:

```text
    variable  coefficient
   Intercept       99.642
diesel_crack       -5.432
  hsfo_crack       -2.670
  lsfo_crack       -0.801
sweet_margin       10.064
rows 0-30: ['diesel_crack', 'gasoline_crack', 'hsfo_crack', 'lsfo_crack']
rows 7-37: ['diesel_crack', 'gasoline_crack', 'hsfo_crack', 'lsfo_crack']
rows 14-44: ['diesel_crack', 'hsfo_crack', 'sweet_margin', 'vlsfo_crack']
```

The three windows keep different predictors; only `diesel_crack` and `hsfo_crack` appear in all three, `gasoline_crack` and `lsfo_crack` appear in two, and `sweet_margin` is kept in only the last window. With 30 to 44 rows, a permutation screen cannot tell several of these columns apart, so do not read any one kept set as the answer. That is the case for `step_select_ts_stability` (chapter 77), which keeps only the columns that survive in most windows, and for `step_select_domain_constraints`, which lets you force in a column you know belongs (here `sweet_margin`, which two of the three windows dropped) regardless of what the screen decides on a given window.

![Heatmap of which predictors the permutation screen kept in three overlapping windows of the refinery margin data. Diesel and HSFO cracks are kept in all three; the other columns come and go.](../images/ch47_selection_stability.png)

*Each row is a refit on a different window of 30 rows. Dark cells are kept predictors. Only two columns appear in every row.*


Studio's curated Build stages are this ladder with catalog names:

| Hub template (`curatedRecipeGridStageTemplates.ts`) | Library steps |
|-----------------------------------------------------|---------------|
| **Initial Variable Filtering** | `step_nzv`, `step_select_corr`, `step_vif`, `step_select_smart_corr`, `step_select_corr_cluster` |
| **Initial Variable Screening** | permutation, LOFO, `step_select_for_model`, SGL, knockoff, Granger, stationary / cointegration / ts-CV / ts-stability, autocorr filter |
| **Genetic algorithm** | `step_select_genetic_algorithm` |

![Style A: Hub Filtering → Screening → Genetic templates, then Run on Mission Overview.](../images/style-a/sa_ch47_studio_templates.png)

**Hub path:** Mission Overview → **Build a workflow** → add a Filtering stage, then a Screening stage → **Run workflow** on Overview (`POST /api/workflow/run`). Keep `per_group_prep` on when any screening step is supervised. Classic `/workflow/*` is opt-in.

## Regularization as selection

![Style A: L1/SGL shrink inside a linear model; VIF drops collinear columns with no model fit.](../images/style-a/sa_ch47_regularize.png)

Use these when the *downstream* model is linear-ish and you want sparsity as part of estimation instead of a separate importance score.

```python title="LassoCV (time-series folds) then sparse-group lasso"
rec = (
    recipe(train, "sales ~ .")
    .step_select_lasso(outcome="sales", cv_type="timeseries", top_n=25)
    # ridge / elastic_net share the same CV knobs (cv_initial / cv_assess / cv_slice_limit)
    .step_select_sgl(outcome="sales", alpha=0.05, l1_ratio=0.5)  # needs asgl
)
```

- `step_select_lasso`: L1; `alpha=None` runs `LassoCV` with `cv_type="timeseries"` by default.
- `step_select_ridge` / `step_select_elastic_net`: same CV contract; ridge shrinks and is a hard selector only if you threshold coefficients.
- `step_select_sgl`: sparse-group lasso (`penalization="sgl"|"gl"|"lasso"`). Groups auto-detected from `_lag_` / `__` name patterns, or pass `groups=`. Requires `asgl`.
- `step_select_univariate` / `step_select_stepwise` / `step_select_probe`: fast linear diagnostics; stepwise is aggressive (dashboard e2e often kept ~2 columns). Treat it as a screen and check the survivors.

## RL-guided GA

Chapter 78's GA flips bits uniformly. `step_select_genetic_rl` keeps the same selection / crossover / elitism / CV fitness and **replaces mutation** with a small MLP policy trained offline (CQL default, or IQL / BC).

![Style A: vanilla GA uses uniform bit-flip; RL-GA learns mutation with CQL / IQL / BC.](../images/style-a/sa_ch47_ga_vs_rl.png)

**When:** dozens to a few hundred candidates, vanilla GA has plateaued, you can spend ~1–3× wall-clock, and PyTorch is installed.

**When not:** `p ≤ 20` (the vanilla GA already covers the cube) or you cannot afford a second evolution pass (`rl_online_train=True`).

```python title="GA+RL hybrid on a recipe (needs PyTorch)"
from py_parsnip import linear_reg

rec = recipe(train, "y ~ .").step_select_genetic_rl(
    ga_config=dict(
        outcome="y",
        model=linear_reg().set_engine("sklearn"),
        population_size=40,
        generations=25,
        cv_folds=5,
        random_state=42,
    ),
    rl_offline_algorithm="cql",
    rl_offline_epochs=50,
    rl_seed=42,
)
```

Pass exactly one of `ga_step=` (a pre-built `StepSelectGeneticAlgorithm`) or `ga_config=` (kwargs including required `outcome` and `model`). Passing both, or neither, raises.

## Remaining causal discovery (beyond Granger / PCMCI / VARLiNGAM)

Chapter 77 already teaches Granger, PCMCI, and VARLiNGAM. The rest of the causal *selection* catalog is the same idea; keep columns that look like causes; with different assumptions:

| Step | Assumption / extra | Use when |
|------|--------------------|----------|
| `step_select_transfer_entropy` | Nonlinear directed information; binning `k=` | Granger is too linear |
| `step_select_ccm` | Convergent cross-mapping (state-space) | Short ecological / coupled series |
| `step_select_ges` / `step_select_dynotears` | Score-based / time-varying NOTEARS DAG | You want a graph, not a lag test |
| `step_select_ci_tests` | Conditional independence battery | Constraint-based discovery |
| `step_select_causal_impact` | Interrupted series | A known intervention date |
| `step_select_dowhy` / `step_select_iv` | DoWhy identification / instruments | You have a treatment + instrument story (Chapter 67 is the *model* side) |

These are **selection** steps (they drop columns). They do not estimate CATE; that is `causal_forest` / metalearners in Chapter 67.

## Time-series and SHAP-family extras

| Step | What it answers |
|------|-----------------|
| `step_select_stationary` | ADF: keep series that already look stationary |
| `step_select_cointegration` | Engle-Granger vs the outcome |
| `step_select_seasonal` | Seasonal strength worth keeping |
| `step_select_ts_cv` / `step_select_ts_stability` | Importance that repeats across expanding windows (`FoldContext` tightens early folds) |
| `step_select_powershap` | Bootstrap SHAP vs a noise probe (`power_alpha=0.01`) |
| `step_select_shaprfecv` | SHAP-guided RFE with CV |
| `step_select_sage` | Global loss-reduction Shapley (`pip install sage-importance`); zeros features that only look important in one regime |
| `step_select_purged_background_shap` | SHAP with a purged background (no future in the imputer) |
| `step_select_monotonic` | Domain: keep features whose partial effect has the required sign |
| `step_select_two_stage` / `step_select_screening` | Fast filter → slow refined (wide tables) |
| `step_select_psi` | Drop features whose distribution already shifted (PSI) |

`step_select_for_model(outcome=, model_type=, estimator=)` routes: tree/forest/boosting `ModelSpec` values are coerced to the matching sklearn estimator; a non-tree `ModelSpec` raises `ValueError`. Omit `estimator` and you get `RandomForestRegressor`. `model_type="linear"` is a VIF-oriented route; do not assume it is "lasso in disguise" (Chapter 181 documents the executed behaviour).

## Supervised filters: score every column against the outcome

The cheap filters above (variance, correlation clusters, VIF) never look at the target. The supervised filters do. Each one scores every candidate column against the outcome on the training rows, ranks the columns, and keeps a set by rule. They sit between the cheap filters and the model-based screens, because each score needs one pass over the data and no model fit per column.

| Step | Score (higher is better) | Outcome | Predictor |
|------|--------------------------|---------|-----------|
| `step_filter_anova` | `-log10(p)` of the F test, or F with `use_pvalue=False` | numeric or categorical | numeric |
| `step_filter_rf_importance` | random forest impurity importance | either | either |
| `step_filter_mutual_info` | k-nearest-neighbour mutual information | either | either |
| `step_filter_roc_auc` | `max(AUC, 1 - AUC)` | categorical | numeric or categorical |
| `step_filter_chisq` | `-log10(p)` of a chi-squared (or `method="fisher"`) test | categorical | categorical |

All five are `Recipe` methods and share the same selection arguments: `top_n` or `top_p` (a count rule, never both), and `threshold` (a score cutoff). Give both a count and a cutoff and `combine="and"` (the default) keeps columns that pass both, while `combine="or"` keeps columns that pass either. Every prepared step stores a tidy `scores_` frame with `variable`, `score`, `rank` and `selected`. The outcome and datetime columns are never scored, and `case_weights="w"` names a weight column that is never scored itself.

The data below is synthetic: 240 weekly rows with a Brent move driven by four of eight columns. `curve_slope` is a noisy copy of `wti_spread`, so a filter that scores columns one at a time can't see that it adds little.

```python
import warnings
warnings.simplefilter("ignore")
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_recipes.steps.filter_supervised import StepFilterRfImportance, StepFilterMutualInfo

rng = np.random.default_rng(47)
n = 240
x = pd.DataFrame({c: rng.normal(size=n) for c in
                  ["wti_spread", "inventory_surprise", "dollar_index", "rig_count",
                   "opec_cut", "noise_a", "noise_b"]})
x["curve_slope"] = 0.9 * x["wti_spread"] + 0.3 * rng.normal(size=n)
signal = (2.0 * x.wti_spread - 1.5 * x.inventory_surprise
          + 0.8 * np.tanh(2 * x.dollar_index) + 1.0 * x.opec_cut)
reg = x.assign(brent_move=signal + rng.normal(size=n))


def ranked(step_rec, data):
    prepared = step_rec.prep(data)
    scores = prepared.steps[0].scores_
    kept = [c for c in prepared.bake(data).columns if c != "brent_move"]
    return scores, kept


anova, kept = ranked(recipe(reg, "brent_move ~ .").step_filter_anova(outcome="brent_move", top_n=4), reg)
print("ANOVA kept:", kept)
print(anova.round(2).to_string(index=False))

rf = recipe(reg, "brent_move ~ .").add_step(
    StepFilterRfImportance(outcome="brent_move", top_n=4, trees=200, random_state=1))
mi = recipe(reg, "brent_move ~ .").add_step(
    StepFilterMutualInfo(outcome="brent_move", top_n=4, random_state=1))
for label, rec in [("RF importance", rf), ("Mutual information", mi)]:
    _, kept = ranked(rec, reg)
    print(f"{label} kept:", kept)
```

```text
ANOVA kept: ['wti_spread', 'inventory_surprise', 'opec_cut', 'curve_slope']
          variable  score  rank  selected
        wti_spread  30.90     1      True
       curve_slope  29.25     2      True
inventory_surprise  13.82     3      True
          opec_cut   4.41     4      True
      dollar_index   2.20     5     False
           noise_a   0.21     6     False
           noise_b   0.17     7     False
         rig_count   0.05     8     False
RF importance kept: ['wti_spread', 'inventory_surprise', 'opec_cut', 'curve_slope']
Mutual information kept: ['wti_spread', 'inventory_surprise', 'opec_cut', 'curve_slope']
```

All three agree on the same four winners, and none of them notices that `curve_slope` and `wti_spread` carry the same information. A univariate filter ranks each column alone, so a near-duplicate scores almost as well as the original. That is why the ladder runs `step_vif` or `step_select_corr_cluster` first.

![Three horizontal bar charts of the ANOVA, random forest importance and mutual information scores for the eight columns. wti_spread and curve_slope top all three, with inventory_surprise and opec_cut next.](../images/ch47_filter_scores.png)

*The three filters score the same eight columns. The near-duplicate curve_slope sits right beside wti_spread in every panel.*

`step_filter_rf_importance` and `step_filter_mutual_info` accept `random_state` on the step class but not on the `Recipe` method, so the example adds the step with `add_step`. An unseeded forest gives a different `scores_` frame on each run.

### Classification outcomes: ROC AUC and chi-squared

`step_filter_roc_auc` and `step_filter_chisq` need a categorical outcome. Make the label a `pd.Categorical`. A pandas 3 `str` column is not recognised as categorical by either step, and every column silently scores 0.5 (ROC AUC) or 0 (chi-squared) with no warning.

```python
cl = reg.drop(columns="brent_move").copy()
cl["up_week"] = pd.Categorical(np.where(signal + rng.normal(size=n) > 0, "up", "down"))
cl["curve_shape"] = pd.Categorical(np.where(cl.curve_slope > 0, "backwardation", "contango"))
cl["quarter"] = pd.Categorical(rng.choice(["Q1", "Q2", "Q3", "Q4"], size=n))

prepared = recipe(cl, "up_week ~ .").step_filter_roc_auc(outcome="up_week", threshold=0.6).prep(cl)
print("AUC kept:", [c for c in prepared.bake(cl).columns if c != "up_week"])
print(prepared.steps[0].scores_.head(7).round(3).to_string(index=False))

prepared = recipe(cl, "up_week ~ .").step_filter_chisq(outcome="up_week", threshold=1.3).prep(cl)
print("chi-squared kept:", [c for c in prepared.bake(cl).columns if c != "up_week"])
print(prepared.steps[0].scores_.head(4).round(3).to_string(index=False))
```

```text
AUC kept: ['wti_spread', 'inventory_surprise', 'opec_cut', 'curve_slope', 'curve_shape']
          variable  score  rank  selected
        wti_spread  0.788     1      True
       curve_slope  0.787     2      True
inventory_surprise  0.767     3      True
       curve_shape  0.713     4      True
          opec_cut  0.624     5      True
      dollar_index  0.556     6     False
           noise_b  0.529     7     False
chi-squared kept: ['curve_shape']
    variable  score  rank  selected
 curve_shape  9.948     1      True
     quarter  0.283     2     False
 curve_slope  0.000     3     False
dollar_index  0.000     4     False
```

ROC AUC scores numeric columns directly: 0.5 is a coin flip and 1.0 is a perfect separator, folded so that a column that predicts the wrong way round still scores above 0.5. `step_filter_chisq` only tests pairs where both sides are categorical. Every numeric column gets a score of 0, which means "not applicable", not "tested and useless". Bin a numeric column first if you want it tested.

The chi-squared cutoff of 1.3 is `-log10(0.05)`. `quarter` is random by construction and scores 0.28, well under it. With many categorical candidates, though, about 1 random column in 20 clears a 5% cutoff. Tighten the cutoff, or use `step_select_knockoff` for false discovery control.

### Count rule and cutoff together

```python
for combine in ["and", "or"]:
    rec = recipe(reg, "brent_move ~ .").step_filter_anova(
        outcome="brent_move", top_n=2, threshold=5.0, combine=combine)
    _, kept = ranked(rec, reg)
    print(f"top_n=2, threshold=5, combine={combine!r}:", kept)
```

```text
top_n=2, threshold=5, combine='and': ['wti_spread', 'curve_slope']
top_n=2, threshold=5, combine='or': ['wti_spread', 'inventory_surprise', 'curve_slope']
```

`"and"` takes the top 2 columns and drops any that fall under the cutoff. `"or"` takes the union, so it can keep more than `top_n`. `top_n`, `top_p` and `threshold` accept `tune()`, and `tune_random` finds them as `recipe_{index}_{field}`.

### Model-based screens: permutation and SHAP

`step_select_permutation` shuffles one column at a time and measures how much a fitted model's score drops. It takes a plain scikit-learn estimator (`model=`), cross-validation settings (`cv_type`, `cv_folds`, `cv_gap`), and `n_repeats`. The default `cv_type="timeseries"` keeps training rows before the scored rows. This example uses `"kfold"` because the rows are exchangeable.

```python
from sklearn.linear_model import LinearRegression

perm = recipe(reg, "brent_move ~ .").step_select_permutation(
    outcome="brent_move", model=LinearRegression(), top_n=4,
    n_repeats=5, cv_type="kfold", cv_folds=5, random_state=1)
scores, kept = ranked(perm, reg)
print("permutation kept:", kept)
print(scores.round(3).to_string(index=False))
```

```text
permutation kept: ['wti_spread', 'inventory_surprise', 'dollar_index', 'opec_cut']
          variable  score  rank  selected
        wti_spread  0.719     1      True
inventory_surprise  0.563     2      True
          opec_cut  0.231     3      True
      dollar_index  0.091     4      True
       curve_slope  0.019     5     False
         rig_count  0.001     6     False
           noise_a -0.001     7     False
           noise_b -0.002     8     False
```

A linear model splits the credit between `wti_spread` and its noisy copy `curve_slope` in a way the univariate filters don't: here the permutation screen keeps `dollar_index` and drops `curve_slope`. Permutation importance depends on the model you hand it, so use an estimator close to the one you will deploy.

`step_select_shap` has the same signature as `step_select_permutation` (`outcome`, `model`, `top_n`/`top_p`/`threshold`, the `cv_*` arguments, `shap_samples`, `random_state`) and scores columns by mean absolute SHAP value on the held-out folds. It needs the `shap` package, which is not installed in the environment that built this chapter, so no output is shown. Without it, prep raises `ImportError: SHAP library is required for step_select_shap. Install with: pip install shap`.

### The score registry: `py_recipes.filter_scores`

The same scorers are available without a recipe, for a quick look at a table or for building your own comparison. `py_recipes.filter_scores` holds a `FILTER_SCORES` registry of `FilterScore` entries (`name`, `fn`, `direction`, `description`), 15 in all, and one `score_*` function per entry. `list_filter_scores()` lists them, `score_filter(name, data, outcome)` runs one, and `compute_filter_scores(data, outcome, scores=[...])` returns a wide table with one column per score. Import from the submodule. `py_recipes.score_mutual_info` at the package top level is a different function that belongs to `step_select_auto`.

```python
from py_recipes.filter_scores import (FILTER_SCORES, compute_filter_scores,
                                      get_filter_score, list_filter_scores)

print(list_filter_scores()[["name", "direction"]].to_string(index=False))
print(type(get_filter_score("aov_pval")).__name__, len(FILTER_SCORES))
table = compute_filter_scores(reg, "brent_move",
                              ["cor_pearson", "aov_fstat", "mutual_info", "imp_rf"],
                              options={"imp_rf": {"trees": 200}})
print(table.round(3).to_string())
```

```text
                   name direction
            cor_pearson  maximize
           cor_spearman  maximize
               variance  maximize
              aov_fstat  maximize
               aov_pval  minimize
                roc_auc  maximize
            mutual_info  maximize
              info_gain  maximize
             gain_ratio  maximize
symmetrical_uncertainty  maximize
             chisq_pval  minimize
            fisher_pval  minimize
                 imp_rf  maximize
     imp_rf_permutation  maximize
     imp_rf_conditional  maximize
FilterScore 15
                    cor_pearson  aov_fstat  mutual_info  imp_rf
variable                                                       
wti_spread                0.662    185.541        0.253   0.243
inventory_surprise        0.469     67.238        0.066   0.207
dollar_index              0.176      7.577        0.000   0.065
rig_count                 0.009      0.019        0.000   0.043
opec_cut                  0.262     17.574        0.098   0.127
noise_a                   0.033      0.260        0.022   0.044
noise_b                   0.026      0.167        0.060   0.047
curve_slope               0.648    172.348        0.275   0.225
```

`direction` tells you which way is good: `aov_pval`, `chisq_pval` and `fisher_pval` are p-values, so lower wins, and the other twelve are scores where higher wins. Mixing both kinds in one rank needs a flip first. `step_select_auto` does that through a Derringer ramp.

Reading the table across a row is the cheap sturdiness check: a column that ranks high on correlation, F, mutual information and forest importance together is a safer keep than one that tops a single score.

!!! warning "Supervised filters need train-only prep"
    These scores use the outcome. Prep them on the training window or the inner CV fold, never on the full table, and keep the step inside a `Workflow` so the holdout can't reach it.

## A default playbook by problem shape

| Shape | First recipe | Hub |
|-------|--------------|-----|
| Cross-section, `p < 40` | VIF → permutation `top_n=15` | Filtering + Screening |
| Wide (`p > 200`) | variance / corr cluster → screening `fast_top_n` → GA on survivors | Filtering then Genetic |
| Daily / weekly series | lag + rolling → autocorr filter → block permutation or ts-stability | Screening (keep `cv_type` / `cv_initial` / `cv_assess`) |
| Panel stores | `step_select_grouped` **or** `fit_nested(..., per_group_prep=True)` with a simple select | Nested toggle on; do not pool |
| Need FDR | knockoff after a cheap filter | Screening template includes knockoff |
| Need a named promo lever | any statistical select + `step_select_domain_constraints` | add the constraint step in Build |

## Verified catalogue

`docs/reviews/feature-selection-catalogue.md` checks each selector in this chapter against the library: the `Recipe` method, whether it needs an outcome and sits on the supervised allowlist, and whether Recipe Studio, the MCP step catalogue, a test, and the textbook name it. `step_safe_v2` is this library's unfitted-surrogate variant of ModelOriented SAFE and is no second published algorithm. The shortlist abbreviation BA was not implemented: bat algorithm, bees algorithm, and backward elimination are all plausible, and backward elimination is already `step_select_stepwise(direction="backward")` plus `step_rfe`.

## What this chapter does not add

- Argument-by-argument reference: Chapter 181 (Tier 1 for every select step).
- GA operators, NSGA-II knee, ensemble mode: Chapter 78 and the Genetic Algorithm quickstart.
- Causal *models* (CATE, metalearners): Chapter 67.
- Agentic *loops* that *choose* formulas rather than columns: Chapter 89.

## Blending scores: `step_select_auto`

`step_select_auto` sits with the cheap filters. It scores each column on the training rows only, with `corr`, `variance` and `mutual_info` or any name from the `py_recipes.filter_scores` registry above, blends the scores, and keeps `top_n` columns or a `prop_terms` fraction. Both cutoffs accept `tune()`. The `desirability=` argument sets a Derringer ramp per score (`goal`, `low`, `high`, `weight`), so p-values and correlations can share one rank, and a zero on any weighted score zeroes the blend. Reach for permutation, Boruta, or the genetic search only after that shortlist exists.

## Selection cookbook

One recipe can chain the four selectors this chapter otherwise teaches apart. `step_mrmr` ranks by relevance minus redundancy. `step_boruta` keeps every column that beats its shadow features. `step_select_fold_aware_importance` scores importance on rows the estimator did not fit, with `guard="holdout"` or `guard="inner_cv"`. `step_select_purged_background_shap` draws the SHAP background from the purged training fold; the gap parameter is `embargo_rows`.

The fence below only constructs the recipe. It does not call `prep` or `bake`, so Boruta and SHAP do not run. `textbook/textbook/notebooks/47-selection-cookbook.ipynb` is the same chain.

```python
import pandas as pd
from py_recipes import recipe

df = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x1": [0.1, 0.2, 0.3, 0.4], "x2": [1.0, 0.0, 1.0, 0.0]})
rec = (
    recipe(df, "y ~ .")
    .step_mrmr(outcome="y", n_features=1)
    .step_boruta(outcome="y", max_iter=1)
    .step_select_fold_aware_importance(outcome="y", method="permutation", guard="holdout")
    .step_select_purged_background_shap(outcome="y", embargo_rows=1, n_background=8)
)
```

## Exercises

1. **Ladder.** On a series with 40 lagged predictors, time the three-step ladder (VIF → permutation `top_n=15` → GA `generations=10`) against GA-from-scratch. Did the ladder keep the same core columns cheaper?
2. **Studio.** In Spatial Hub Build, add the Filtering template then Screening. Confirm `per_group_prep` stays on. Run from Mission Overview. Which columns did Screening drop that Filtering kept?
3. **RL vs GA.** On `p ≥ 40`, run `step_select_genetic_algorithm` and `step_select_genetic_rl` with the same `ga_config`. Compare selected sets and wall-clock. If they agree, the extra RL pass was not worth it.
4. **Select vs reduce.** Swap the select steps for `step_pca(threshold=0.9)` and try to write a one-sentence stakeholder story. That pain is why Chapter 12 and this chapter are different tools.
