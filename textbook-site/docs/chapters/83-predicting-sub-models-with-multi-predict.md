# Chapter 27: Predicting sub-models with multi_predict

You fit a boosted model with 500 trees and want to know whether 100 would have done as well. Or you fit a 15-neighbour model and want to see 1, 5 and 15 side by side. Refitting for each value works, but for some models the smaller models are already inside the bigger one. `multi_predict()` reads them out of a single fit.

If you act on the result, here's the short version. It supports three cases, and for each of them the sub-model predictions equal a real refit with that value: `neighbors=` for sklearn `nearest_neighbor()`, `trees=` for xgboost and lightgbm `boost_tree()`, and `penalty=` for sklearn `linear_reg()`. For the penalty case it is a refit under the hood, so it saves code but not time. Anything else raises `NotImplementedError`.

If you build the models, the rest of the chapter shows the output shape, checks the equality claim, and lists the refusals.

## Learning Objectives

- Call `multi_predict()` (or `fit.multi_predict()`) and read the long result frame
- Say which model and engine pairs are supported, and which parameter each varies
- Check that a sub-model prediction equals a refit
- Explain why the `penalty=` case costs one refit per value, unlike `trees=`
- Recognise the refusals: unsupported models, values out of range, quantile boosting and unpenalised linear fits

## The scenario

The data are **synthetic**, from a seeded generator, so every number can be rerun. 160 rows, three predictors, `y = 2*x1 - x2 + 0.5*x3^2 + noise` with noise standard deviation 0.3. The first 120 rows train and the last 40 are the test set. The formula is `y ~ x1 + x2 + x3`.

```python
import numpy as np, pandas as pd
from py_parsnip import boost_tree, linear_reg, multi_predict, nearest_neighbor

rng = np.random.default_rng(3); n = 160
x1, x2, x3 = rng.normal(size=(3, n))
y = 2.0*x1 - x2 + 0.5*x3**2 + rng.normal(scale=0.3, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})
train, test = df.iloc[:120].reset_index(drop=True), df.iloc[120:].reset_index(drop=True)
F = "y ~ x1 + x2 + x3"
rmse = lambda p: float(np.sqrt(np.mean((test["y"].to_numpy() - p) ** 2)))
```

## Neighbours

```python
knn = (nearest_neighbor(neighbors=15).set_engine("sklearn")
       .set_mode("regression").fit(train, F))
mp = multi_predict(knn, test, neighbors=[1, 5, 15])
print(mp.groupby("neighbors")[".pred"].agg(["count", "mean"]).round(4))
```

```text
           count    mean
neighbors
1             40  0.6321
5             40  0.3672
15            40  0.2727
```

The result is one long frame. The parameter column comes first (`neighbors`), then the usual prediction columns (`.pred`), with one block of 40 rows per value, in the order you gave. The index is the test rows' own labels, so each block lines up with `test`.

Held-out RMSE for each size:

```python
{k: round(rmse(g[".pred"].to_numpy()), 4) for k, g in mp.groupby("neighbors")}
```

```text
{1: 0.9478, 5: 0.8462, 15: 1.104}
```

Five neighbours did best on this test set. With 40 test rows that ranking is noisy, so use it to see the shape of the curve and leave the final value to a proper tuning run. The neighbour case works by copying the fitted estimator and changing `n_neighbors`; the fitted index is shared, so the cost is the predictions only.

## Boosting rounds

```python
xgb = (boost_tree(trees=60, learn_rate=0.1, tree_depth=3).set_engine("xgboost")
       .set_mode("regression").fit(train, F))
mt = xgb.multi_predict(test, trees=[5, 20, 60])
{k: round(rmse(g[".pred"].to_numpy()), 4) for k, g in mt.groupby("trees")}
```

```text
{5: 1.7106, 20: 0.9593, 60: 0.6498}
```

Boosting builds trees in order, so the first 20 rounds of a 60-round model are a 20-round model. That makes `trees=` exact. Check it against a real refit:

```python
ref = (boost_tree(trees=20, learn_rate=0.1, tree_depth=3).set_engine("xgboost")
       .set_mode("regression").fit(train, F).predict(test)[".pred"].to_numpy())
float(np.max(np.abs(mt.loc[mt.trees == 20, ".pred"].to_numpy() - ref)))
```

```text
0.0
```

The largest difference between the sub-model and the refit was exactly 0.0 here. lightgbm works the same way. Asking for more trees than the model has raises a `ValueError`: you can only read out the first rounds, and the model can't grow.

![Left: predictions of the multi_predict 20-tree sub-model against a real 20-tree refit, lying on the diagonal with a largest gap of 0.0; right: predicted against actual y for the 5, 20 and 60 tree sub-models](../images/ch83_submodel_parity.png)

*Left: the equality check from the code above, one point per held-out row. Right: the three sub-models of one 60-round fit; the 5-round model under-predicts the large values and the 60-round model tracks them best.*

> **Note:** Row subsampling doesn't break the equality here. With `sample_size=0.6` set on both the 60-tree fit and the 20-tree refit, the largest difference was still 0.0 on this data. The check is worth repeating for your own engine settings, since it is a property of the seeded fit and the interface does not guarantee it.

## Penalty

```python
lin = linear_reg(penalty=0.1, mixture=1.0).set_engine("sklearn").fit(train, F)
mpen = lin.multi_predict(test, penalty=[0.001, 0.1, 1.0])
{k: round(rmse(g[".pred"].to_numpy()), 4) for k, g in mpen.groupby("penalty")}
```

```text
{0.001: 0.8058, 0.1: 0.8191, 1.0: 1.5174}
```

Each value takes a clone of the fitted Ridge, Lasso or ElasticNet, sets the penalty, and refits on the training matrix the engine already keeps. The answer equals a refit, because it is one. It is not the warm-started coefficient path that glmnet computes in a single pass, so don't expect it to be faster than looping over `fit()` yourself. What you save is the code, plus the guarantee that every value uses the same data and the same preprocessing. Values must be greater than zero.

![Held-out RMSE against neighbors 1 to 30, boosting rounds 1 to 60 and lasso penalty 0.001 to 2, each curve from a single multi_predict call, with the chapter's example values marked in red](../images/ch83_validation_curves.png)

*Each curve is one `multi_predict()` call on the 40 held-out rows, over a denser grid than the chapter's three-value examples (red dots). Left: neighbors dips to 0.818 at 4 and then rises steadily, so 5 sits in a noisy valley. Middle: the boosting curve is still falling at 60 rounds. Right: the lasso is flat to a penalty of about 0.1 and then climbs steeply.*

## Where it refuses

```python
multi_predict(linear_reg().fit(train, F), test, penalty=[0.1])
```

```text
NotImplementedError: multi_predict penalty= needs a penalised linear_reg fit (Ridge/Lasso/ElasticNet); this fit is unpenalised.
```

| Case | Result |
| --- | --- |
| `linear_reg()` with no penalty, or `penalty=0` | `NotImplementedError` (plain least squares) |
| `linear_reg()` on the statsmodels engine | `NotImplementedError` |
| `decision_tree()`, `rand_forest()`, catboost and other engines | `NotImplementedError`, naming the supported pairs |
| Quantile `boost_tree()` | `NotImplementedError`, because each quantile is a separate model |
| `trees=` above the fitted count | `ValueError` |
| `neighbors=` above the training row count | `ValueError` |
| The wrong parameter for the model, or none, or several | `ValueError` |

Pass exactly one parameter list that matches the model. `multi_predict()` also works on a `WorkflowFit`, where the recipe or formula runs as usual before the sub-model predicts: `wf_fit.multi_predict(test, neighbors=[3, 9])`.

> **Warning:** The frame you get back is the product. The returned sub-fits are used only to predict, and their specs still show the original `penalty`, `mixture` or `trees`. Don't read hyperparameters off them.

## Tuning with it

`multi_predict()` shows a validation curve over one parameter from a single fit, which is a quick way to see where to centre a grid before you spend a nested run on it (Chapter 25). It doesn't replace resampling. The curves above come from one 40-row test set.

## Summary

- `multi_predict(fit, new_data, **{param: [values]})` returns a long frame: the parameter column first, then `.pred`, one block per value.
- Supported: `neighbors=` (sklearn `nearest_neighbor`), `trees=` (xgboost and lightgbm `boost_tree`) and `penalty=` (sklearn `linear_reg` with a penalty). Everything else raises `NotImplementedError`.
- In the demo, the 20-tree sub-model matched a real 20-tree refit with a maximum difference of 0.0; test RMSE for 5, 20 and 60 trees was 1.711, 0.959 and 0.650.
- `neighbors=` of 1, 5 and 15 gave test RMSE of 0.948, 0.846 and 1.104; `penalty=` of 0.001, 0.1 and 1.0 gave 0.806, 0.819 and 1.517.
- `trees=` and `neighbors=` reuse the fitted model; `penalty=` refits once per value and is no faster than a loop.
- Values out of range, the wrong parameter, quantile boosting and unpenalised linear fits are all refused.

## Exercises

1. Fit `boost_tree(trees=200)` and plot test RMSE against `trees=range(10, 201, 10)` from one `multi_predict()` call. Where does the curve flatten?
2. Repeat the exact-equality check for lightgbm. What is the largest difference?
3. Set `sample_size=0.6` on both fits and rerun the equality check. Is the difference still zero, and what does that say about how the engine seeds each round?
4. Time `multi_predict(lin, test, penalty=grid)` against a loop of `linear_reg(penalty=p).fit(...)` calls for 50 penalty values. Which is faster?
5. Call `multi_predict()` on a `decision_tree()` fit and read the error text. Which pairs does it name?
6. Use `multi_predict()` on a `WorkflowFit` with a `step_normalize()` recipe and check that its `neighbors=9` block equals `wf_fit.predict(test)`.
