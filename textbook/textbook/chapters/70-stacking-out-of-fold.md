# Chapter 150: Stacking with out-of-fold predictions

Chapter 149 averaged 3 pump-price models with equal weights. A stack lets the data pick the weights instead. It fits a small regression whose inputs are the 3 models' predictions and whose target is the real retail price.

That only works if the predictions it learns from were made on weeks each model never saw. Feed it in-sample predictions and it'll hand most of the weight to whichever model memorised the training set best, which on this data is the boosted trees.

If you act on the result, here's the short version. Build the stack from out-of-fold predictions (the saved predictions now carry the outcome), give every member a fitted model with exactly the same name, and check the held-out error before you trust the weights.

On this data the stack puts a weight of 0.58 on the boosted model and scores 9.081 cents/gal on the held-out year, against 8.214 for the boosted model alone. Chapter 151 takes that result apart.

If you build the model, the rest of the chapter goes through `stacks()`, `add_candidates()`, `blend_predictions()` and `BlendedStack`, writes the meta-learner down as an equation, runs every guard the library has on the scenario, and shows how a `tune_grid()` result stacks and why a `WorkflowSet` result needs splitting first.

## Learning Objectives

- Generate out-of-fold predictions with `fit_resamples(..., control={"save_pred": True})` and read the outcome and parent row (`.row`) they carry
- Build a stack with `stacks()`, `add_candidates(..., name=, fitted_models=)` and `blend_predictions()`
- Read `get_model_weights()`, including the intercept and `contribution_pct`
- Write the elastic-net meta-learner as an objective and say what `penalty`, `mixture` and `non_negative` change
- Predict new weeks with `BlendedStack.predict()` and know the exact-name binding rule it enforces
- Recognise the row-alignment guards, and the `WorkflowSet` input that needs splitting
- Build the same stack on `time_series_cv` folds

## The scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. Nothing here describes a real market.

Retail gasoline (cents/gal) is modelled weekly over 260 weeks from Brent ($/bbl), the RBOB crack ($/bbl), US gasoline stocks (million bbl), refinery utilisation (%) and gasoline demand (million b/d). Below 222 million bbl of stocks, the generator adds a tight-stock premium that a straight line can't bend to. The last 52 weeks are held out, and `folds` is a 5-fold `vfold_cv` on the 208 training weeks.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, rand_forest, boost_tree
from py_rsample import vfold_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet

rng = np.random.default_rng(1307)
n = 260                                                              # 5 years of weekly data
week = pd.date_range("2020-01-06", periods=n, freq="W-MON")
season = np.sin(2 * np.pi * (np.arange(n) - 10) / 52.0)              # peaks in the driving season
brent = 72.0 + 8.0 * np.sin(np.arange(n) / 23.0) + rng.normal(0, 3.0, n)   # Brent, $/bbl
crack = 22.0 + 9.0 * season + rng.normal(0, 3.0, n)                  # RBOB crack, $/bbl
stocks = 232.0 - 12.0 * season + rng.normal(0, 6.0, n)               # US gasoline stocks, million bbl
util = np.clip(90.0 + 3.0 * season + rng.normal(0, 2.0, n), 78, 97)  # refinery utilisation, %
demand = 8.9 + 0.5 * season + rng.normal(0, 0.15, n)                 # gasoline demand, million b/d
retail = (95.0 + 2.38 * brent + 1.9 * crack - 0.35 * (stocks - 232.0)
          + 1.4 * np.clip(222.0 - stocks, 0, None) ** 1.5               # tight-stock premium
          - 1.2 * (util - 90.0) + rng.normal(0, 4.0, n))                # retail gasoline, cents/gal
gasoline = pd.DataFrame({"week": week, "retail": retail, "brent": brent, "crack": crack,
                         "stocks": stocks, "util": util, "demand": demand})
units = {"brent": "$/bbl", "crack": "$/bbl", "stocks": "million bbl", "util": "%",
         "demand": "million b/d", "retail": "cents/gal"}

train, test = gasoline.iloc[:208].copy(), gasoline.iloc[208:].copy()  # last 52 weeks held out
formula = "retail ~ brent + crack + stocks + util + demand"
specs = {"linear": linear_reg(),
         "forest": rand_forest(trees=300, min_n=5).set_mode("regression"),
         "boost": boost_tree(trees=300, tree_depth=3, learn_rate=0.05).set_mode("regression")}
fits = {name: workflow().add_formula(formula).add_model(spec).fit(train) for name, spec in specs.items()}
folds = vfold_cv(train, v=5, seed=1307)
wf_set = WorkflowSet.from_cross(formulas=[formula], models=specs)
print(gasoline.shape, len(train), len(test), len(folds))
print(gasoline[["retail", "brent", "stocks"]].describe().round(1).loc[["mean", "min", "max"]])
```

```text
(260, 7) 208 52 5
      retail  brent  stocks
mean   311.9   72.4   232.3
min    248.0   60.2   206.9
max    414.0   85.4   255.7
```

`fits` holds the 3 members fitted on all 208 training weeks. They're what the stack will call when it predicts. The weights come from somewhere else: predictions made inside the folds.

## What a stack learns from

Think of a stack as a second model sitting on top of the first 3. Its rows are weeks, its columns are the members' predictions for that week, and its target is what retail actually did.

The trap is the source of those predictions. Ask the boosted model to predict the weeks it trained on and it'll be close to perfect (its training RMSE is under 2 cents in Chapter 152). A meta-learner fed those numbers learns "trust boost" from a score boost earned by remembering.

So each prediction in the stack's training table has to come from a copy of the model that never saw that week. With 5 folds, every training week sits in exactly 1 assessment set, and the model fitted on the other 4 folds predicts it. Those are **out-of-fold** predictions, and 5 folds give 208 of them per model.

## Out-of-fold predictions and where the truth comes from

`fit_resamples()` with `save_pred` keeps every fold's predictions (Chapter 18 covers resampling itself). Run it once per member on the same `folds` and keep one frame per model:

```python
from py_tune import fit_resamples
from py_stacks import stacks

oof = {name: fit_resamples(workflow().add_formula(formula).add_model(spec), resamples=folds,
                           control={"save_pred": True}).collect_predictions()
       for name, spec in specs.items()}
print(list(oof["linear"].columns), len(oof["linear"]))
print(oof["linear"][".resample"].unique().tolist())
print(oof["linear"].head(3))
```

```text
['.pred', '.resample', '.config', 'retail', '.row'] 208
['Fold01', 'Fold02', 'Fold03', 'Fold04', 'Fold05']
        .pred .resample     .config      retail  .row
0  300.588422    Fold01  config_001  303.360483   164
1  339.584347    Fold01  config_001  369.359634    76
2  273.760931    Fold01  config_001  275.590778    93
```

The saved predictions carry the outcome, `retail`, next to `.pred`, the way R's `tune` saves them. The `.row` column is the row of `train` each prediction belongs to, so a prediction joins back to its week without any bookkeeping.

The predictions come back in fold order, `Fold01` to `Fold05`, and within a fold in the order of that fold's assessment rows. Check the link to `train` before you trust it, and check the predictions themselves: refit linear on the first fold's training rows and predict its testing rows.

```python
d = oof["linear"]
print(len(d), [len(s.testing()) for s in folds], d[".row"].is_unique)
print(np.allclose(train.loc[d[".row"], "retail"].to_numpy(), d["retail"].to_numpy()))

f1 = folds[0]
refit = workflow().add_formula(formula).add_model(linear_reg()).fit(f1.training())
saved = d.loc[d[".resample"] == "Fold01", ".pred"].to_numpy()
print(np.allclose(refit.predict(f1.testing())[".pred"].to_numpy(), saved))
```

```text
208 [42, 42, 42, 41, 41] True
True
True
```

The `.row` values are all different and cover `train` once, and `retail` matches `train` at those rows. The refit reproduces the saved `Fold01` predictions exactly. The outcome travels with the predictions, so there's nothing to rebuild from the folds and no way to attach it in the wrong order.

> **Note:** `.row` is the row of the data you passed to `vfold_cv()` (or `time_series_cv()`), which here is `train`. Inside the fold's own assessment frame the position restarts at 0; that's what `.row` used to hold.

## Building the stack

Each candidate is a frame with 3 columns: `.pred`, `actual` and `.fold`. The `.fold` column tells `add_candidates()` these are out-of-fold rows, which silences its leakage warning.

It also keeps the member's name equal to the candidate's name. A `.config` column would split the frame by configuration and rename the member `linear_config_001`, which breaks the name binding below.

```python
cands = {name: pd.DataFrame({".pred": d[".pred"].to_numpy(), "actual": d["retail"].to_numpy(),
                             ".fold": d[".resample"].to_numpy()})
         for name, d in oof.items()}
truth = cands["linear"]["actual"]                     # the outcome, in out-of-fold order
st = stacks()
for name in ["linear", "forest", "boost"]:
    st = st.add_candidates(cands[name], name=name, fitted_models={name: fits[name]})
blended = st.blend_predictions()
print(cands["boost"].head(3))
print(type(blended).__name__, blended.feature_names)
print(blended.meta_learner)
```

```text
        .pred      actual   .fold
0  304.115326  303.360483  Fold01
1  378.119080  369.359634  Fold01
2  275.349091  275.590778  Fold01
BlendedStack ['linear', 'forest', 'boost']
ElasticNet(alpha=0.01, l1_ratio=1.0, max_iter=10000, positive=True,
           random_state=42)
```

`add_candidates()` returns the same `Stacks` object, so the loop could be a chain. `fitted_models` is a dict because one candidate frame with a `.config` column can hold several members; here each call adds one.

`blend_predictions()` returns a `BlendedStack`. With no arguments it uses `penalty=0.01`, `mixture=1.0` and `non_negative=True`, and you can see them arrive in scikit-learn's `ElasticNet` as `alpha`, `l1_ratio` and `positive`.

## Reading the weights

```python
w = blended.get_model_weights()
print(w)
print(round(w.loc[w["model"] != "(Intercept)", "weight"].sum(), 3))
for name, c in cands.items():
    print(name, round(float(np.sqrt(((c["actual"] - c[".pred"]) ** 2).mean())), 3))
resid = pd.DataFrame({k: c["actual"] - c[".pred"] for k, c in cands.items()})
print(resid.corr().round(3))
```

```text
         model     weight  contribution_pct
0        boost   0.578657         54.395178
1       linear   0.318818         29.969723
2       forest   0.166326         15.635100
3  (Intercept) -20.005716               NaN
1.064
linear 8.939
forest 8.885
boost 7.387
        linear  forest  boost
linear   1.000   0.528  0.474
forest   0.528   1.000  0.761
boost    0.474   0.761  1.000
```

Read it as a recipe for the price: take 0.579 of boost's prediction, 0.319 of linear's and 0.166 of forest's, add them, then subtract 20.0 cents.

3 things in that table trip people up.

- **The weights don't sum to 1.** They sum to 1.064, and the intercept of -20.0 cents pulls the total back down. With predictions near 312 cents, 0.064 × 312 is about 20 cents, so the two roughly cancel. Nothing in the meta-learner forces a sum of 1.
- **`contribution_pct` is a share of absolute weight**, |w| over the sum of |w| across members. Boost's 54.4% is 0.579 / 1.064. It's no measure of how much of the price boost explains.
- **The order is by absolute weight**, with `(Intercept)` always last and its `contribution_pct` set to NaN.

The out-of-fold RMSEs rank the members the same way as the weights at the top: boost is clearly best (7.387), and linear and forest are close (8.939 and 8.885).

But linear gets nearly twice forest's weight. The residual correlations say why: forest's out-of-fold errors track boost's at 0.761, both being tree ensembles, while linear's track them at 0.474. Linear misses in different weeks, so it adds more to the blend.

A stack rewards a member for what it adds to the others, and an individual score can't tell you that.

![Two scatter plots of out-of-fold residuals in cents/gal. Left, forest against boost with the points close to a rising line (correlation 0.761). Right, linear against boost with a wider scatter (correlation 0.474).](../images/ch70_oof_residual_correlation.png)

## The meta-learner in maths

Write $p_{ik}$ for member $k$'s out-of-fold prediction of week $i$ and $y_i$ for the truth, over $n = 208$ weeks and $K = 3$ members. `blend_predictions(penalty=λ, mixture=α, non_negative=True)` solves

$$
\min_{b,\,w}\; \frac{1}{2n}\sum_{i=1}^{n}\Big(y_i - b - \sum_{k=1}^{K} w_k\,p_{ik}\Big)^2
\;+\; \lambda\Big(\alpha \sum_k |w_k| + \frac{1-\alpha}{2}\sum_k w_k^2\Big)
\quad\text{subject to } w_k \ge 0 .
$$

That's scikit-learn's `ElasticNet` objective with `fit_intercept=True`, `max_iter=10000` and `random_state=42` (`py_stacks/stacks.py`, `blend_predictions`). The intercept $b$ isn't penalised. `mixture=1.0` is the lasso end, which can set a weight to exactly 0; `mixture=0.0` is ridge, which shrinks without zeroing.

`non_negative=False` drops the constraint, so a member can get a negative weight. That can fit the training rows a little better, and it's hard to explain to a desk ("we bet against the forest"). The default keeps every weight at 0 or above.

The default `penalty=0.01` is tiny next to the squared errors here. The members predict prices around 312 cents, so the data term dominates and the stack is close to ordinary least squares on the 3 prediction columns. Check that by hand:

```python
P = np.column_stack([cands[k][".pred"] for k in blended.feature_names])
coef_ols, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(P)), P]), truth.to_numpy(), rcond=None)
print({k: round(float(v), 3) for k, v in zip(["(Intercept)"] + blended.feature_names, coef_ols)})
free = st.blend_predictions(penalty=0.0001, non_negative=False)
print(free.get_model_weights().round(3))
fitted = blended.meta_learner.predict(pd.DataFrame(P, columns=blended.feature_names))
print("data term", round(float(((truth.to_numpy() - fitted) ** 2).mean() / 2), 3),
      "penalty term", round(0.01 * float(np.abs(blended.meta_learner.coef_).sum()), 4))
```

```text
{'(Intercept)': -20.012, 'linear': 0.319, 'forest': 0.166, 'boost': 0.579}
         model  weight  contribution_pct
0        boost   0.579            54.394
1       linear   0.319            29.971
2       forest   0.166            15.636
3  (Intercept) -20.012               NaN
data term 22.808 penalty term 0.0106
```

Plain least squares gives an intercept of -20.012 and weights 0.319, 0.166 and 0.579, which match the default stack to 3 decimals in the weights and to 0.006 cents in the intercept. Turning the penalty down to 0.0001 and the sign constraint off lands on the least-squares answer, because every weight was positive anyway: the constraint never bound.

The last line puts numbers on "tiny". At the default fit, the squared-error half of the objective is 22.808 and the penalty half is 0.0106, so the penalty barely moves anything. Chapter 151 sweeps it from 0.0001 to 100 and watches the weights and the held-out error move.

> **Note:** `blend_predictions()` also accepts a `metric` argument. The meta-learner never reads it: the fit is the `ElasticNet` objective above whatever you pass, so the library now raises a `UserWarning` when you set it, and the docstring says the argument is not used.

> **Tip:** Calling `blend_predictions()` a second time on the same `Stacks` object refits the meta-learner and replaces `st.blend_fit`. A `BlendedStack` you saved earlier, like `blended`, keeps its own meta-learner and doesn't change.

## Predicting new weeks

`BlendedStack.predict()` asks each bound member for its prediction, stacks them in the column order the meta-learner was fitted on, and applies the weights.

The members are the ones in `fits`, fitted on all 208 weeks. The weights were learned from fold models fitted on about 166 weeks each. That's the usual stacking trade, the same one R's `fit_members()` makes.

```python
from py_yardstick import rmse

pred = blended.predict(test)
print(pred.head(3), pred.shape, list(pred.columns))
members = {k: fits[k].predict(test)[".pred"].to_numpy() for k in blended.feature_names}
by_hand = blended.meta_learner.intercept_ + sum(
    wk * members[k] for k, wk in zip(blended.feature_names, blended.meta_learner.coef_))
print(np.allclose(by_hand, pred[".pred"].to_numpy()))
print(rmse(test["retail"], pred[".pred"]))
for k in blended.feature_names:
    print(k, round(rmse(test["retail"], pd.Series(members[k]))["value"].iloc[0], 3))
```

```text
        .pred
0  284.260724
1  305.128438
2  303.576297 (52, 1) ['.pred']
True
  metric     value
0   rmse  9.081451
linear 12.625
forest 11.585
boost 8.214
```

The output is a frame with a single `.pred` column and no date, so join it back to `test` by position. There's no `type=` or `alpha=` argument: a `BlendedStack` gives point predictions only, and Chapter 151 uses `SimpleEnsemble` for intervals.

On the held-out year the stack scores 9.081 cents/gal. That's better than linear and forest and worse than boost alone at 8.214. The stack's own in-sample scorecard says the opposite, and Chapter 151 is about which one to believe.

![Line chart over the 52 held-out weeks of actual retail price and the predictions of the linear model, forest, boost and the stack. All series follow the seasonal path; the two spikes in May and June are underpredicted by every model, with boost closest.](../images/ch70_heldout_predictions.png)

## Guards that protect you

A stack combines its candidates by position. Row 17 of linear's predictions is blended with row 17 of boost's, so anything that shifts one frame against another silently blends predictions for different weeks.

The library checks for that, and for a few naming mistakes. Each guard below runs on the scenario.

```python
import warnings

def show(fn):
    try:
        fn()
    except (ValueError, KeyError) as e:
        print(f"{type(e).__name__}: {e.args[0]}\n")

show(lambda: st.add_candidates(cands["boost"], name="boost"))
show(lambda: stacks().add_candidates(cands["linear"], name="linear")
     .add_candidates(cands["boost"].iloc[:200], name="boost").blend_predictions())
shuffled = cands["boost"].sample(frac=1, random_state=1).reset_index(drop=True)
show(lambda: stacks().add_candidates(cands["linear"], name="linear")
     .add_candidates(shuffled, name="boost").blend_predictions())
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    stacks().add_candidates(cands["linear"].drop(columns=".fold"), name="linear")
print(caught[0].message)
```

```text
ValueError: Candidate name 'boost' is already registered (existing candidate names: ['linear', 'forest', 'boost']). Reusing a candidate name would silently overwrite the previously-registered fitted model and create duplicate meta-feature columns. Pass a distinct `name=` for this add_candidates() call.

ValueError: Candidate predictions have mismatched row counts and cannot be stacked positionally: {'linear': 208, 'boost': 200}. All candidates must come from the same resampling configuration (same folds, same rows in the same order), e.g. a single fit_resamples() run.

ValueError: Candidate 'boost' has actual values that do not match the other candidates row-for-row. Candidates appear to be misaligned (different rows, row order, or CV configuration); stacking them positionally would blend predictions for different observations. Regenerate all candidate predictions from the same resamples.

Candidate predictions have no '.fold' or '.config' column. These may not be out-of-fold predictions, which can cause data leakage in the meta-learner. Consider using fit_resamples() to generate proper out-of-fold predictions.
```

The duplicate-name check fires before anything changes, so `st` still holds its 3 candidates.

The misalignment check compares the `actual` columns, so it catches a frame whose rows were reordered. It can't catch a frame whose predictions and outcome were both reordered the same way, or candidates built from different folds that happen to hold the same outcome; use the same `folds` object for every member.

The last one is a warning. It's a hint: the library can't tell in-sample predictions from out-of-fold ones, only whether you labelled them.

The binding guards protect `predict()`. A fitted model binds to a member only when its key in `fitted_models` equals the member's name exactly.

```python
show(lambda: stacks()
     .add_candidates(cands["linear"], name="linear", fitted_models={"lin": fits["linear"]})
     .add_candidates(cands["boost"], name="boost", fitted_models={"boost": fits["boost"]})
     .blend_predictions())
half = (stacks().add_candidates(cands["linear"], name="linear")
        .add_candidates(cands["boost"], name="boost", fitted_models={"boost": fits["boost"]})
        .blend_predictions())
show(lambda: half.predict(test))
show(lambda: stacks().blend_predictions())
```

```text
KeyError: No exact fitted-model match for member 'linear'. Refusing to bind by prefix to ambiguous name(s) ['lin'] (this would attach the wrong model). Rename the fitted model to exactly 'linear'. Available fitted model names: ['lin', 'boost'].

ValueError: Missing fitted models for: ['linear']. Available: ['boost']

ValueError: No candidates added. Use add_candidates() first.
```

`lin` is a prefix of `linear`, so the stack refuses to guess and raises at blend time. A name with no overlap at all (say `ols`) stays unbound without an error, and the stack fails later, at `predict()`, with the "Missing fitted models" message. A stack with no fitted models at all blends fine and raises "No fitted base models available for prediction" when you call `predict()`.

## Inputs from a WorkflowSet and from tune_grid

The `add_candidates()` docstring says it takes results from `workflow_set.fit_resamples()` or `tune_grid()`. Both produce predictions for several members in one frame. A `tune_grid()` result stacks as it is. A `WorkflowSet` result still needs splitting, and the library now warns you when you don't.

Start with the `WorkflowSet` from Chapter 24. It crosses the formula with the 3 specs and runs them on the same folds:

```python
warnings.filterwarnings("ignore", category=UserWarning)
ws_preds = wf_set.fit_resamples(folds, control={"save_pred": True}).collect_predictions()
print(list(ws_preds.columns), len(ws_preds))
print(ws_preds.groupby("wflow_id", sort=False)[".config"].unique())
import textwrap
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    merged = stacks().add_candidates(ws_preds, name="ws").blend_predictions().get_model_weights()
print(textwrap.fill(str(caught[0].message), 90))
print(merged)
```

```text
['.pred', '.resample', '.config', 'retail', '.row', 'wflow_id'] 624
wflow_id
formula_1_linear    [config_001]
formula_1_forest    [config_001]
formula_1_boost     [config_001]
Name: .config, dtype: object
Candidate 'ws' holds 3 distinct 'wflow_id' values, but candidates are split into members
by '.config' only. Workflows that share a '.config' (every WorkflowSet workflow uses
'config_001') are merged into a single member. Pass one frame per workflow, each with its
own name=.
           model     weight  contribution_pct
0  ws_config_001   1.050930             100.0
1    (Intercept) -16.021494               NaN
```

The frame has 624 rows, 208 per workflow, and every workflow's `.config` is `config_001`. `add_candidates()` splits a frame into members by `.config` alone and ignores `wflow_id` (`py_stacks/stacks.py`, `_prepare_meta_features`). So the 3 models become 1 member, `ws_config_001`, and the meta-learner regresses the truth on all 624 predictions pooled into a single column.

There's no error, and the table still shows a "stack" of 1 member with weight 1.051 and 100% of the contribution. What tells you something is wrong is the `UserWarning` above, which `add_candidates()` raises whenever a frame holds more than 1 `wflow_id`. The outcome column, `retail`, is what the stack uses as the target here.

The fix is the one you've already used: one frame per member. Splitting is the only supported route today; reading `wflow_id` into the member name would change how members are named, so it stays a design decision.

```python
ws_stack = stacks()
for wid, d in ws_preds.groupby("wflow_id", sort=False):
    ws_stack = ws_stack.add_candidates(
        pd.DataFrame({".pred": d[".pred"].to_numpy(), "actual": d["retail"].to_numpy(),
                      ".fold": d[".resample"].to_numpy()}), name=wid)
print(ws_stack.blend_predictions().get_model_weights())
```

```text
              model     weight  contribution_pct
0   formula_1_boost   0.578657         54.395178
1  formula_1_linear   0.318818         29.969723
2  formula_1_forest   0.166326         15.635100
3       (Intercept) -20.005716               NaN
```

Same folds, same models, same weights as `blended`, to the last digit. The `WorkflowSet` saves you writing the 3 `fit_resamples()` calls; it doesn't save you splitting the result. To predict with this stack, pass `fitted_models={wid: fit}` keyed by the `wflow_id` strings, since those are now the member names.

A `tune_grid()` result (Chapter 21) needs no splitting, because each configuration has its own `.config`. Tune the boosted model's depth over 3 values (with 100 trees, to keep the run short):

```python
from py_tune import tune, tune_grid

depth_spec = boost_tree(trees=100, tree_depth=tune(), learn_rate=0.05).set_mode("regression")
tg_preds = tune_grid(workflow().add_formula(formula).add_model(depth_spec), resamples=folds,
                     grid=pd.DataFrame({"tree_depth": [2, 4, 6]}),
                     control={"save_pred": True}).collect_predictions()
print(len(tg_preds), tg_preds[".config"].unique().tolist())
print(stacks().add_candidates(tg_preds, name="depth").blend_predictions().get_model_weights())
```

```text
624 ['config_001', 'config_002', 'config_003']
              model     weight  contribution_pct
0  depth_config_001   0.750604         69.073662
1  depth_config_002   0.336067         30.926329
2  depth_config_003   0.000000          0.000000
3       (Intercept) -27.296051               NaN
```

The 3 depths become 3 members, `depth_config_001` to `depth_config_003`, each with its own 208 rows. The target is the first configuration's `retail` rows. The column repeats once per configuration; when a frame also has an `actual` column, every other block is checked against the first, so a misaligned configuration raises the "do not match row-for-row" error.

The stack gives depth 2 a weight of 0.751, depth 3 a weight of 0.336 and depth 4 exactly 0: the lasso penalty drops the member that adds least. Their contributions are 69%, 31% and 0%. To predict with it, pass `fitted_models` keyed by those member names, one fitted workflow per depth.

## Time-ordered folds

`vfold_cv` shuffles weeks into folds, so the fold model that predicts a week in 2021 trained on weeks from 2023. For a price series that leaks a little of the future into every out-of-fold prediction. `time_series_cv` keeps the order: each slice trains on the past and predicts the next block.

```python
from py_rsample import time_series_cv

tscv = time_series_cv(train, date_column="week", initial=104, assess=26)
for s in tscv:
    print(s.training()["week"].min().date(), s.training()["week"].max().date(), "->",
          s.testing()["week"].min().date(), s.testing()["week"].max().date())
ts_stack = stacks()
for name, spec in specs.items():
    d = fit_resamples(workflow().add_formula(formula).add_model(spec), resamples=tscv,
                      control={"save_pred": True}).collect_predictions()
    print(name, round(float(np.sqrt(((d["retail"].to_numpy() - d[".pred"].to_numpy()) ** 2).mean())), 3))
    ts_stack = ts_stack.add_candidates(
        pd.DataFrame({".pred": d[".pred"].to_numpy(), "actual": d["retail"].to_numpy(),
                      ".fold": d[".resample"].to_numpy()}), name=name, fitted_models={name: fits[name]})
ts_blend = ts_stack.blend_predictions()
print(ts_blend.get_model_weights())
print(rmse(test["retail"], ts_blend.predict(test)[".pred"]))
```

```text
2020-01-06 2021-12-27 -> 2022-01-03 2022-06-27
2020-01-06 2022-06-27 -> 2022-07-04 2022-12-26
2020-01-06 2022-12-26 -> 2023-01-02 2023-06-26
2020-01-06 2023-06-26 -> 2023-07-03 2023-12-25
linear 9.722
forest 8.337
boost 7.744
         model     weight  contribution_pct
0        boost   0.453648         42.711019
1       forest   0.452404         42.593843
2       linear   0.156082         14.695138
3  (Intercept) -19.652333               NaN
  metric     value
0   rmse  9.333833
```

The 4 slices grow from 104 weeks of training to 182, and each predicts the next 26. That gives 104 out-of-fold rows, half as many as the 5 folds gave, and none for the first 2 years: those weeks are only ever training data. The outcome comes with the predictions, as before, and `.row` points each one back to `train`.

The weights move a lot. Forest climbs from 0.166 to 0.452 and linear drops from 0.319 to 0.156, because on later weeks predicted from the past, linear does worst (9.722) and forest closes on boost. The held-out RMSE is 9.334, a little worse than the shuffled-fold stack's 9.081, and still worse than boost alone.

So which weights are right? The time-ordered ones answer the question you'll face in production (predict next season from the past) on fewer rows; the shuffled ones use every week but let each fold model peek at later weeks. With 104 rows and 4 slices, I'd treat the gap between the 2 weight vectors as the uncertainty in the weights, and Chapter 151 asks whether the stack is worth keeping at all.

The in-sample route is the trap this chapter opened with, so run it once. Build the candidates from each fitted model's predictions on `train` instead of from the folds, and blend them the same way:

```python
ins = stacks()
for name in ["linear", "forest", "boost"]:
    ins = ins.add_candidates(
        pd.DataFrame({".pred": fits[name].predict(train)[".pred"].to_numpy(),
                      "actual": train["retail"].to_numpy(), ".fold": "in_sample"}),
        name=name, fitted_models={name: fits[name]})
ins_blend = ins.blend_predictions()
print(ins_blend.get_model_weights().round(3))
print(rmse(test["retail"], ins_blend.predict(test)[".pred"]))
```

```text
         model  weight  contribution_pct
0        boost   1.006             100.0
1       linear   0.000               0.0
2       forest   0.000               0.0
3  (Intercept)  -1.899               NaN
  metric     value
0   rmse  8.193642
```

The boosted model's training RMSE is 1.79 cents/gal against 7.39 out of fold, so on its own training rows it looks nearly perfect, and the meta-learner gives it the whole weight (1.006) and the other two none. The stack has become the boosted model. Its held-out RMSE, 8.194, is level with boost alone at 8.214.

Don't read that as the in-sample recipe working. Here the model that memorised the training weeks happens to be the best one on the held-out year, so handing it all the weight costs nothing. The weights say nothing about that: the same recipe would pick the memoriser on a year where it isn't the best. Labelling the rows `.fold="in_sample"` only silences the library's leakage warning; it doesn't make them out-of-fold.

![Left, grouped bars of the meta-learner weights on linear, forest and boost for three stacks: shuffled folds (0.32, 0.17, 0.58), time-ordered folds (0.16, 0.45, 0.45) and in-sample predictions (0, 0, 1.01). Right, the held-out RMSE of each stack: 9.08, 9.33 and 8.19, against 8.21 for boost alone.](../images/ch70_stack_weights_by_source.png)

> **Tip:** Adding `skip=26` to the same call gives only 2 slices, so 52 out-of-fold rows. That's thin for 3 weights and an intercept. Check `len(d)` before you blend.

> **Coming from R?** The R `stacks` package runs `stacks() |> add_candidates(res) |> blend_predictions() |> fit_members()`. There, `add_candidates()` reads tuning results saved with `control_stack_resamples()`, which keep the outcome and the workflows, and `fit_members()` refits the members that got non-zero weight. Here `collect_predictions()` carries the outcome, and `fitted_models=` plays the part of `fit_members()`: you fit the members and hand them over. R's `blend_predictions()` also takes a vector of penalties and picks one by resampling; here `penalty` is a single number and nothing is tuned.

## Summary

- `fit_resamples(..., control={"save_pred": True}).collect_predictions()` returns `.pred`, the outcome (`retail`), `.resample`, `.config` and `.row`; `.row` is the row of the data you resampled, and a `Fold01` refit reproduces the saved predictions exactly.
- Give each candidate `.pred`, `actual` and `.fold`, a `name=` and `fitted_models={name: fit}` with the same name.
- The default stack weights boost 0.579, linear 0.319 and forest 0.166 with an intercept of -20.0; the weights sum to 1.064 and `contribution_pct` is |w| / Σ|w|.
- The meta-learner is `ElasticNet(alpha=penalty, l1_ratio=mixture, positive=non_negative)` with an unpenalised intercept. At `penalty=0.01` it's close to least squares on the 3 prediction columns. `metric=` is accepted but not used, and warns.
- `BlendedStack.predict()` returns `.pred` only. On the held-out year the stack scores 9.081 against 8.214 for boost alone.
- The guards catch duplicate names, mismatched row counts, misaligned `actual` columns and prefix-only name matches, and warn when nothing marks the rows as out-of-fold.
- A `WorkflowSet.fit_resamples()` result still collapses into 1 member (`ws_config_001`, weight 1.051), because members are split by `.config` and every workflow's is `config_001`; `add_candidates()` now warns about the extra `wflow_id` values. Split it into one frame per workflow and the stack matches the hand-built one exactly. A `tune_grid()` result stacks directly: each `.config` becomes a member and the target is taken from the first configuration's rows.
- Stacking each model's in-sample predictions gives boost a weight of 1.006 and the others 0: the stack collapses into the model that memorised the training weeks (held-out RMSE 8.194).
- On `time_series_cv(initial=104, assess=26)` folds the stack learns from 104 rows and weights boost 0.454, forest 0.452 and linear 0.156; its held-out RMSE is 9.334.

## Exercises

1. Build the `linear` candidate from `folds` and the `boost` candidate from a second `vfold_cv(train, v=5, seed=7)` object. Does any guard fire? Compare the weights and held-out RMSE with the correct stack, and say why sorting both frames by `.row` fixes the alignment.
2. The in-sample stack above gave boost all the weight. Add a fourth member, `rand_forest(trees=300, min_n=20)`, to both the in-sample and the out-of-fold stacks. Does the in-sample stack still ignore the forests, and how do the 2 stacks' held-out RMSEs compare with boost alone?
3. Fit the stack with `mixture=0.0` and with `mixture=0.5` at `penalty=10.0`. Which weights move most, and does any reach 0?
4. Add a fourth candidate, `rand_forest(trees=300, min_n=20)`, with its own out-of-fold predictions and fitted model. Does the stack give the 2 forests similar weights, or does it pick one?
5. Write a helper `oof_candidate(predictions, outcome)` that turns one `collect_predictions()` frame into a stackable candidate, and assert that its `.fold` labels run `Fold01` to `Fold05` in order.
6. Rebuild the time-ordered stack with `assess=13`. How many slices and out-of-fold rows do you get, and do the weights land closer to the shuffled-fold stack or to the `assess=26` one?
