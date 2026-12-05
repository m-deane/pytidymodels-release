# Chapter 23: Tuning controls and selection steps

Chapters 21 and 22 tune a workflow. They call `tune_grid`, `tune_race_anova` and `tune_bayes`, and they say little about the small objects and helpers around those calls. Those are the subject here.

The tuning half has five pieces: `control_race` and `control_bayes`, which set how a search behaves; `filter_parameters_anova` and `filter_parameters_bt`, which ask whether a configuration is still in the running; `finalize_recipe`, which fills in a tuned recipe; and `control_last_fit`, which goes with `last_fit`. The selection half runs two causal-flavoured recipe steps, `StepSelectIV` and `StepSelectGES`, and reads what each one learns.

If you build the model, every block runs on seeded simulated data, and you can check each claim against a printed number. Two findings come out of it: a race can stop a configuration the full filter would keep, and `StepSelectGES` is a greedy search for the outcome's parents, which is a smaller thing than its name suggests.

## Learning Objectives

- Build `control_race` and `control_bayes` objects and read the errors they raise on bad settings
- Run `filter_parameters_anova` and `filter_parameters_bt` on a finished grid, and compare them with what a race eliminated
- Compare the `ei` and `ucb` acquisition settings on one set of starting points
- Fill `tune()` placeholders in a recipe with `finalize_recipe`, by id or by step slot
- Score a held-out split with `last_fit` and `control_last_fit`
- Run `StepSelectIV` and `StepSelectGES` through their recipe methods, and read `treatment_ate`, `iv_estimates`, `f_statistics` and `scores`

## The scenario

The data are **synthetic**. A seeded random number generator makes them, so every number here can be rerun, and nothing describes a real market.

The outcome is a weekly spread in $/bbl, built from 6 standardised drivers over 240 weeks. Three drivers carry signal (`demand`, `temp`, `freight`) and three (`n1` to `n3`) are noise. An elastic net gives a 2-parameter search space: `penalty` and `mixture`.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_rsample import vfold_cv, initial_split
from py_tune import tune, tune_grid
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(9412)
n = 240
drivers = ["demand", "temp", "freight", "n1", "n2", "n3"]
x = pd.DataFrame(rng.normal(size=(n, 6)), columns=drivers)           # standardised drivers
spread = 2.0 + 1.5 * x["demand"] - 1.0 * x["temp"] + 0.5 * x["freight"] + rng.normal(0, 1.0, n)
df = x.assign(spread=spread)[["spread"] + drivers]
print(df.shape, "true signal in demand, temp, freight; n1-n3 are noise")

wf = workflow().add_formula("spread ~ .").add_model(
    linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}
folds = vfold_cv(df, v=5, seed=1)
ms = metric_set(rmse)
```

```text
(240, 7) true signal in demand, temp, freight; n1-n3 are noise
```

`wf` has `tune()` placeholders in both arguments. `pi` gives each one a range, and `folds` is 5-fold cross-validation with a fixed seed.

## Control objects check themselves

`control_race` and `control_bayes` build small settings objects (dataclasses). Each one validates its arguments when you build it, so a bad value fails before a search has spent any time.

`burn_in` is the number of resamples every configuration gets before the race may eliminate anything. `alpha` is the significance level of the elimination test. `randomize=False` keeps the resamples in fold order, which makes a race repeatable. For Bayes, `n_initial` is the number of random starting points, `n_iter` the number of guided picks after them, and `no_improve` stops the search after that many guided picks without a new best.

```python
from py_tune import control_race, control_bayes

race = control_race(burn_in=2, alpha=0.05, randomize=False)
bayes = control_bayes(n_initial=6, n_iter=4, acquisition="ei", xi=0.01, no_improve=10)
print(race)
print(bayes)
for make, kw in [(control_race, {"burn_in": 0}), (control_race, {"alpha": 1.5}),
                 (control_race, {"parallel_over": "folds"}), (control_bayes, {"acquisition": "lcb"}),
                 (control_bayes, {"kappa": 0}), (control_bayes, {"n_iter": 0})]:
    try:
        make(**kw)
    except ValueError as err:
        print(make.__name__, kw, "->", err)
```

```text
RaceControl(burn_in=2, alpha=0.05, randomize=False, verbose_elim=False, num_ties=2, parallel_over='resamples', save_pred=False, save_workflow=False, pkgs=[])
BayesControl(n_initial=6, n_iter=4, acquisition='ei', kappa=2.576, xi=0.01, no_improve=10, verbose=False, save_pred=False, save_workflow=False)
control_race {'burn_in': 0} -> burn_in must be >= 1, got 0
control_race {'alpha': 1.5} -> alpha must be between 0 and 1, got 1.5
control_race {'parallel_over': 'folds'} -> parallel_over must be 'resamples' or 'everything', got 'folds'
control_bayes {'acquisition': 'lcb'} -> acquisition must be one of ['ei', 'pi', 'ucb']
control_bayes {'kappa': 0} -> kappa must be > 0
control_bayes {'n_iter': 0} -> n_iter must be >= 1
```

The two objects print every field, including the ones this chapter leaves at their defaults. The valid `acquisition` values are `ei`, `pi` and `ucb`, and any other name raises the error the last block shows. Chapter 22 describes `ucb`: when the metric is minimised it scores `kappa * sigma - mu`, the negative of the lower confidence bound.

## Filtering a finished grid

`tune_grid` evaluates every configuration on every fold. `filter_parameters_anova` takes that finished result and asks which configurations an ANOVA on the per-fold metric still puts in the running. `filter_parameters_bt` asks the same with a Bradley-Terry win and loss model. Both return one row per configuration with a boolean `pass` column.

A race asks the question while the search runs. So the useful check is whether a race, given a burn-in of 2 folds, stops the configurations the filters reject.

```python
from py_tune import tune_race_anova, filter_parameters_anova, filter_parameters_bt

full = tune_grid(wf, folds, param_info=pi, grid=4, metrics=ms)
anova = filter_parameters_anova(full, alpha=0.05, metric_name="rmse")
bt = filter_parameters_bt(full, alpha=0.05, metric_name="rmse")
print(anova.columns.tolist(), bt.columns.tolist())
tab = anova.merge(bt[[".config", "ability", "pass"]], on=".config", suffixes=("_anova", "_bt"))
print(tab.round(4).to_string(index=False))

raced = tune_race_anova(wf, folds, param_info=pi, grid=4, metrics=ms, control=race)
folds_used = raced.metrics.groupby(".config").size()
print(folds_used.value_counts().sort_index().to_dict())
print(sorted(folds_used[folds_used < 5].index))
```

```text
['.config', 'mean', 'pass'] ['.config', 'mean', 'ability', 'pass']
   .config   mean  pass_anova  ability  pass_bt
config_001 0.9964        True     -0.2     True
config_002 0.9964        True     -0.2     True
config_003 0.9963        True     -0.2     True
config_004 0.9963        True     -0.2     True
config_005 0.9964        True     -0.2     True
config_006 0.9963        True     -0.6     True
config_007 0.9959        True     -0.6     True
config_008 0.9956        True      0.0     True
config_009 0.9965        True     -0.2     True
config_010 1.0097        True     -0.2     True
config_011 1.0063        True     -0.6     True
config_012 1.0067        True     -0.2     True
config_013 0.9966        True     -0.6     True
config_014 1.4859       False     -1.0    False
config_015 1.5896       False     -1.0    False
config_016 1.7601       False     -1.0    False
{2: 3, 4: 2, 5: 11}
['config_011', 'config_012', 'config_014', 'config_015', 'config_016']
```

The 3 configurations with a penalty of 1.0 and a mixture above 0 are the ones both filters reject. Their RMSE is 1.49, 1.59 and 1.76 against about 1.0 for everything else.

The race ran each of those 3 for 2 folds and stopped them. It also stopped `config_011` and `config_012` after 4 folds, and the two filters kept both. Their mean RMSE over all 5 folds is 1.0063 and 1.0067, against a best of 0.9956. The race read a small, early gap and acted on it.

![Bar chart of mean RMSE for 16 grid configurations, with 3 red bars near 1.5 to 1.76 labelled 2 folds, two green bars labelled 4 folds, and the rest labelled 5 folds](../images/ch94_race_vs_anova_filter.png)

Both filters agree here, and they would not always. The filter uses all 5 folds and the race uses what it had at each step. If you need every configuration judged on every fold, run `tune_grid` and filter it. If you want the saving, take the race and accept that it can stop a near-tie early.

## Bayesian controls: `ei` and `ucb`

The Bayes controls decide where the guided picks go. The block below runs the same 6 starting points with two acquisition settings, then lists the best 3 configurations of the `ei` run. `seed=7` fixes the starts and the Gaussian process.

```python
from py_tune import tune_bayes

bo = tune_bayes(wf, folds, param_info=pi, control=bayes, metrics=ms, seed=7)
ucb_ctrl = control_bayes(n_initial=6, n_iter=4, acquisition="ucb", kappa=1.96, no_improve=10)
bo_ucb = tune_bayes(wf, folds, param_info=pi, control=ucb_ctrl, metrics=ms, seed=7)
for name, res in (("ei", bo), ("ucb", bo_ucb)):
    rmse_by_config = res.metrics.groupby(".config")["value"].mean()
    print(name, "start best:", round(rmse_by_config.iloc[:6].min(), 4),
          "| guided picks:", rmse_by_config.iloc[6:].round(4).tolist())
print(bo.show_best("rmse", n=3, maximize=False).round(4).to_string(index=False))
best = bo.select_best("rmse", maximize=False)
print({k: round(float(v), 4) for k, v in best.items() if k in ("penalty", "mixture")})
```

```text
ei start best: 0.9958 | guided picks: [0.996, 0.9964, 0.9955, 0.9963]
ucb start best: 0.9958 | guided picks: [0.9965, 0.9964, 0.9956, 0.9963]
   .config   mean  mixture  penalty
config_009 0.9955   1.0000   0.0130
config_005 0.9958   0.7971   0.0253
config_002 0.9960   0.7757   0.0047
{'mixture': 1.0, 'penalty': 0.013}
```

Both runs share the same 6 starts, and the best of them is 0.9958. With `ei` the 4 guided picks stay near 1.0 and one of them, 0.9955, beats every start. With `ucb` at `kappa=1.96` the guided picks land at 0.9956 to 0.9965, so both settings find the same region. One `ucb` pick, 0.9956, beats every start.

![Line chart of mean RMSE by evaluation order for two Bayes runs: the ei and ucb lines coincide for the 6 starts and both stay between 0.995 and 0.997 for the 4 guided picks](../images/ch94_bayes_ei_vs_ucb.png)

An earlier version of this chapter showed `ucb` picking the worst start on a minimised metric. That was a sign error in `py_tune/bayes.py`: for a minimised metric the score was `mu - kappa * sigma`, and the proposer maximises the score, so it moved toward the highest predicted RMSE. The score is now `kappa * sigma - mu`, the same "higher is better" form that `ei` and `pi` use. The block above is the rerun after that fix.

## Finalizing a recipe

`finalize_workflow` and `finalize_model` fill `tune()` placeholders in a workflow and a model. `finalize_recipe` does the same for recipe steps. It takes a `Recipe` and a dict or one-row table of values and returns a new recipe. The original keeps its placeholders.

A value finds its slot in 3 ways: the `tune("id")` id, the slot name `recipe_{index}_{field}`, or a field name that exactly one step has. Anything that matches no slot is ignored.

```python
from py_recipes import recipe
from py_tune import finalize_recipe

rec = recipe(df, "spread ~ .").step_normalize().step_pca(num_comp=tune("k"))
fixed = finalize_recipe(rec, {"k": 3})
by_slot = finalize_recipe(rec, {"recipe_1_num_comp": 4})
print(fixed.steps[1].num_comp, by_slot.steps[1].num_comp, type(rec.steps[1].num_comp).__name__)
print(finalize_recipe(rec, {"penalty": 0.1}) is rec)
try:
    finalize_recipe(linear_reg(), {"k": 3})
except TypeError as err:
    print(err)

baked = fixed.prep(df).bake(df)
print(baked.columns.tolist())
```

```text
3 4 TuneParameter
True
x should be a recipe, not ModelSpec.
['spread', 'PC1', 'PC2', 'PC3']
```

The `k` id set the PCA to 3 components, and the slot name `recipe_1_num_comp` set it to 4. The original recipe still holds a `TuneParameter`. A table that matches nothing, here a `penalty` value, returns the very same object. Handing it a model specification raises a `TypeError` that says what it expects. After `finalize_recipe` with 3 components, `prep` and `bake` give the outcome and `PC1` to `PC3`.

## Scoring the held-out split

`last_fit` fits a workflow on the analysis part of one split and scores the assessment part. `control_last_fit` sets its options. `verbose=True` prints one event line after scoring. `event_level` is `first` or `second` and is reserved for class metrics. `allow_par` is accepted and ignored, because one split is one fit, and it warns if you set it.

The block takes the best `ei` configuration from the last section and finalizes the workflow with it.

```python
from py_tune import control_last_fit, last_fit, finalize_workflow

split = initial_split(df, prop=0.75)  # chronological: initial_split takes no seed
chosen = finalize_workflow(wf, best)
lf = last_fit(chosen, split, control=control_last_fit(verbose=True), metrics=ms)
print(lf)
print(lf.collect_metrics()[["metric", "value", ".resample"]].round(4).to_string(index=False))
print(lf.collect_notes()["type"].tolist(), lf.analysis_n, lf.assessment_n)
print(control_last_fit(event_level="second"))
try:
    control_last_fit(event_level="third")
except ValueError as err:
    print(err)
```

```text
event=last_fit; analysis_n=180; assessment_n=60; split_id=Split1
LastFitResults
  id: train/test split
  split: analysis=180, assessment=60
  metrics: 1 rows
  predictions: 60 rows
  notes: 1 events
  workflow: fitted on the analysis set
metric  value        .resample
  rmse 1.1262 train/test split
['event'] 180 60
LastFitControl(verbose=False, event_level='second', allow_par=False)
event_level must be 'first' or 'second'.
```

The fit used 180 rows and scored 60, and the held-out RMSE is 1.1262. That is above the 0.9955 the folds gave the same configuration, and the 60-row split is small. The notes frame holds one `event` row.

## Selection steps that ask a causal question

Chapters 77 and 68 cover `step_select_shap` and `step_select_permutation`, which rank columns by what a fitted model uses. `StepSelectShap` needs the optional `shap` package, which is not installed here, so this chapter does not run it.

The two steps below ask a different question. Each has a recipe method: `step_select_iv` and `step_select_ges`. Chapters 77 and 68 mention both and run neither, so this section runs them.

### `StepSelectIV`: instruments for a treatment

An instrumental-variables step is for a treatment you cannot trust, because a hidden confounder moves it and the outcome together. You name the `treatment_col` and the `instrument_cols`. The instruments move the treatment and, you assume, nothing else that matters.

The step then ranks the other numeric columns by the size of their own second-stage coefficient, net of the instrumented treatment. It keeps the top `top_n`. It never ranks the treatment or the instruments.

The data below have a hidden confounder `u` that raises both `treat` and `y`. The true effect of `treat` on `y` is 1.5.

```python
import warnings
from py_recipes import recipe

rng = np.random.default_rng(5521)
m = 400
z1, z2, u = rng.normal(size=(3, m))                       # two instruments and a hidden confounder
treat = 0.8 * z1 + 0.6 * z2 + 0.7 * u + rng.normal(0, 0.5, m)
x1, x2, x3 = rng.normal(size=(3, m))
y = 1.5 * treat + 1.0 * x1 - 0.8 * x2 + 1.2 * u + rng.normal(0, 1.0, m)
iv_df = pd.DataFrame({"y": y, "treat": treat, "z1": z1, "z2": z2, "x1": x1, "x2": x2, "x3": x3})

ols = np.linalg.lstsq(np.column_stack([np.ones(m), treat, x1, x2, x3]), y, rcond=None)[0]
prep_iv = (recipe(iv_df, "y ~ .")
           .step_select_iv(outcome="y", treatment_col="treat", instrument_cols=["z1", "z2"], top_n=2)
           .prep(iv_df))
step = prep_iv.prepared_steps[0]
print("true effect 1.5 | OLS on treat:", round(float(ols[1]), 3), "| 2SLS treatment_ate:", round(step.treatment_ate, 3))
print("selected:", step.selected_features)
print({k: round(float(v), 3) for k, v in step.iv_estimates.items()})
print({k: round(float(v), 1) for k, v in step.f_statistics.items()})
print(prep_iv.bake(iv_df).columns.tolist())

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    weak = (recipe(iv_df, "y ~ .")
            .step_select_iv(outcome="y", treatment_col="treat", instrument_cols=["z1", "z2"], min_f_stat=1000.0)
            .prep(iv_df))
print(weak.prepared_steps[0].selected_features, "|", str(caught[0].message)[:62])
```

```text
true effect 1.5 | OLS on treat: 1.971 | 2SLS treatment_ate: 1.448
selected: ['x1', 'x2']
{'x1': 0.981, 'x2': 0.762, 'x3': 0.009}
{'x1': 261.4, 'x2': 262.3, 'x3': 261.7}
['y', 'treat', 'z1', 'z2', 'x1', 'x2']
[] | No covariate cleared min_f_stat=1000.0 for treatment 'treat' w
```

Plain regression puts the effect of `treat` at 1.971. The step's `treatment_ate`, a 2SLS estimate that controls for every candidate column, gives 1.448, close to the 1.5 the generator used. The sample has 400 rows, so a gap of 0.05 is within noise.

![Left panel: bars for the true effect of 1.50, the OLS estimate of 1.97 and the 2SLS estimate of 1.45. Right panel: absolute second-stage coefficients for x1 at 0.98, x2 at 0.76 and x3 at 0.01, with x1 and x2 selected](../images/ch94_iv_estimates_and_selection.png)

`iv_estimates` holds the absolute coefficient per candidate, so `x1` and `x2` are kept and `x3` is dropped. `f_statistics` is a different thing. It is the first-stage strength of the instruments with that candidate in the model, and it hardly moves across candidates (261.4, 262.3 and 261.7). It works as a gate. A candidate whose F falls below `min_f_stat` leaves `iv_estimates` altogether. Set `min_f_stat=1000.0` and nothing clears the gate, so the step selects nothing and warns.

`bake` keeps `y`, `treat`, `z1` and `z2` and keeps `x1` and `x2` from the candidates. The treatment and the instruments pass through untouched.

### `StepSelectGES`: a greedy search for the outcome's parents

The name points at Greedy Equivalence Search, which learns a whole graph. The step is smaller than that. It adds columns to the outcome's parent set one at a time, each time taking the column that lowers the score the most, and it stops when no column helps or when `max_parents` is reached. Its own docstring calls it a simplified implementation.

`scores` is the order of entry, with 1 for the first column. `top_n` keeps the first columns in that order. `learned_graph` holds the outcome and its parents.

```python
ges_rows = []
for score in ("bic", "aic", "cv"):
    ges = (recipe(iv_df, "y ~ .")
           .step_select_ges(outcome="y", score_type=score, top_n=6, max_parents=6)
           .prep(iv_df)).prepared_steps[0]
    ges_rows.append((score, ges.selected_features))
    if score == "bic":
        print(ges.learned_graph, ges.scores)
for score, feats in ges_rows:
    print(score, feats)

short = (recipe(iv_df, "y ~ .").step_select_ges(outcome="y", top_n=2, max_parents=4).prep(iv_df))
print(short.prepared_steps[0].selected_features, short.prepared_steps[0].learned_graph["y"])
print(short.bake(iv_df).columns.tolist())
```

```text
{'y': ['treat', 'x1', 'x2', 'z1', 'z2']} {'treat': 1, 'x1': 2, 'x2': 3, 'z1': 4, 'z2': 5}
bic ['treat', 'x1', 'x2', 'z1', 'z2']
aic ['treat', 'x1', 'x2', 'z1', 'z2', 'x3']
cv ['treat', 'x1', 'x2', 'z1', 'z2']
['treat', 'x1'] ['treat', 'x1', 'x2', 'z1']
['y', 'treat', 'x1']
```

Under BIC the search adds `treat`, `x1`, `x2`, `z1` and `z2` in that order and stops with `x3` left out. AIC penalises extra columns less and adds `x3` as a 6th parent. The `cv` setting gives the BIC answer, because the code scores `cv` as BIC.

The two instruments get in because the step cannot tell an instrument from a driver. It looks only at how much a column improves a regression fit of the outcome. With `top_n=2` the step keeps `treat` and `x1`, and `learned_graph` still holds all 4 parents the search found before `top_n` cut it down.

![Dot chart of the order in which columns entered the parent set: BIC enters treat, x1, x2, z1 and z2, and AIC adds x3 as a sixth](../images/ch94_ges_entry_order.png)

Use `StepSelectIV` when you have a defensible instrument. Use `StepSelectGES` as a fast screen that ranks columns by forward selection. Neither one proves a cause.

## What to remember

- `control_race` and `control_bayes` check their arguments when you build them. `acquisition` accepts `ei`, `pi` and `ucb`.
- `filter_parameters_anova` and `filter_parameters_bt` judge a finished grid on every fold. A race judges on the folds it has seen, and here it stopped 2 configurations the filters kept.
- On this data `ucb` at `kappa=1.96` and `ei` both stayed near 1.0 after the starts. `ucb` on a minimised metric needs a library version that includes the sign fix.
- `finalize_recipe` returns a new recipe and fills `tune()` slots by id, by `recipe_{index}_{field}` or by a unique field name. It ignores values that match no slot.
- `last_fit` scores one split, and `control_last_fit` only sets `verbose` and `event_level`. `allow_par` has no effect.
- `StepSelectIV` ranks candidates by their own second-stage coefficient and reports the treatment effect as `treatment_ate`. Its `f_statistics` gate the instruments and do not rank columns.
- `StepSelectGES` is a greedy forward search for the outcome's parents. `scores` is the entry order, and `cv` is scored as BIC.
- `StepSelectShap` needs the `shap` package, which is not installed here, so it was not run.
