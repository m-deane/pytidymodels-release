# Chapter 31: Panel Recipe Guards and Interval Metrics

Chapter 9 introduces recipes. Chapter 13 introduces `metric_set`. Chapter 29 introduces conformal intervals. Chapter 181 catalogs every step. This chapter is the short teaching walkthrough for three 2026 *panel-safe* steps and the three interval metrics that notebooks were not calling.

![Style A: trailing MAD window → flag / impute / cap. center=False is causal.](../images/style-a/sa_ch39_hampel.png)

Companion notebook: `_md/46-panel-guards-and-interval-metrics.ipynb`.

## Learning Objectives

- Despike with `step_hampel` (trailing MAD; `flag` / `impute` / `cap`)
- Build causal same-sign streaks with `step_cumcount_sign`
- Fill gaps with `step_impute_locf` without importing the future
- Rank a numeric column inside each date with `step_cs_rank`
- Bake a point-in-time regime label onto a later window
- Stamp `FoldContext` through `Recipe.prep(..., fold_context=)`
- Score conformal bounds with `interval_coverage`, `interval_width`, and `winkler_score`

## Three leak-safe panel steps

All three default to `all_numeric_predictors()` (outcome excluded). Pass `group_by=` on stacked panels so windows and fills reset at each series boundary. They assume the frame is sorted in time.

| Step | What it emits | Leak rule |
|---|---|---|
| `step_hampel` | `flag` adds `<col>_hampel_outlier`; `impute`/`cap` rewrite the source | `center=False` (default) is trailing. `center=True` uses future points, so use it for EDA only |
| `step_cumcount_sign` | `<col>_signrun` | Causal scan. `zero_handling="own_sign"` / `"carry"` / `"reset"` |
| `step_impute_locf` | in-place fill | `direction="forward"` is LOCF. `"backward"` / `"both"` warn and leak |

![Panel-safe steps and interval metrics: step_hampel (trailing MAD), step_cumcount_sign (causal streak), step_impute_locf (forward fill), then interval_coverage, interval_width, and winkler_score. Pass group_by= on stacked panels.](../images/ch39_panel_guards.png)

```python title="Hampel flag + sign-run + forward LOCF on a panel"
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe, FoldContext
from py_rsample import initial_time_split
from py_workflows import workflow
from py_yardstick import interval_coverage, interval_width, winkler_score

rng = np.random.default_rng(1)
n = 80
ret = rng.normal(0.01, 0.02, n)
ret[20] = 0.35
price = 100 + np.cumsum(ret * 10)
price[30:32] = np.nan
df = pd.DataFrame({
    "date": pd.date_range("2022-01-01", periods=n, freq="D"),
    "group": ["A"] * (n // 2) + ["B"] * (n // 2),
    "price": price,
    "ret": ret,
    "y": 3.0 + 0.4 * np.nan_to_num(price / 100.0, nan=1.0) + rng.normal(0, 0.15, n),
})

rec = (
    recipe("y ~ price + ret", df)
    .step_hampel(["price"], window=7, n_sigmas=3.0, strategy="flag", group_by="group")
    .step_cumcount_sign(["ret"], group_by="group")
    .step_impute_locf(["price"], direction="forward", max_gap=3, group_by="group")
)
baked = rec.prep(df).bake(df)
assert "price_hampel_outlier" in baked.columns
assert "ret_signrun" in baked.columns
```

`max_gap` is the pandas ffill/bfill `limit`. `None` fills unlimited consecutive NaNs.

![Top, the 80-day price series with 7 days circled by step_hampel and the two missing days at rows 30 and 31 filled forward at 106.0. Bottom, bars of the run length of same-sign returns for each day.](../images/ch39_hampel_locf_signrun.png)

*Drawn from the baked frame of the recipe above. Seven days are flagged, the two missing prices are filled with 106.002, and the sign-run column counts the current streak of up or down days.*

> **Composition.** Impute *before* Hampel. A NaN in the window poisons the rolling median/MAD; Chapter 181's Hampel pitfall is exactly this order.

## Rank inside one date

`step_cs_rank` (`py_recipes/steps/cs_rank.py`, `cross_sectional_rank`) overwrites each numeric column with its average-tie percentile inside `date_column`. `prep` stores nothing. `bake` ranks only the rows in the frame it is given, so a date-blocked fold never sees another date. Pass the full cross-section for that date. The smallest rank in a date of `n` names is `1/n`.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(2026)
frame = pd.DataFrame(
    {
        "date": np.repeat(pd.to_datetime(["2024-01-02", "2024-01-03"]), 3),
        "name": ["A", "B", "C"] * 2,
        "mom": [1.0, 3.0, 2.0, 10.0, 10.0, 40.0],
        "y": rng.normal(size=6),
    }
)
baked = (
    recipe("y ~ mom + name")
    .step_cs_rank(["mom"], date_column="date")
    .prep(frame)
    .bake(frame)
)
print(baked[["date", "name", "mom"]].to_string(index=False))
```

On 2 January the raw values 1, 3 and 2 become 0.333, 1 and 0.667. On 3 January the tied 10s share 0.5 and 40 becomes 1. `step_percentile` is the other tool: it bins against breakpoints learned on the training frame.

## A later window keeps the last regime label

`step_detect_regime_causal` labels row `t` from that column's values at positions `<= t` (`StepDetectRegimeCausal` in `py_recipes/steps/step_regime_causal.py`). `prep` stores one label per training row. A bake of the same length writes those labels back. A shorter frame, the usual `bake(new_data)`, repeats the last stored label on every row.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

train = pd.DataFrame({"y": np.concatenate([np.zeros(20), np.full(20, 100.0)])})
future = pd.DataFrame({"y": np.full(8, -50.0)})
prepped = (
    recipe()
    .step_detect_regime_causal(columns=["y"], n_bkps=1, min_size=5, model="l2")
    .prep(train)
)
train_labels = prepped.bake(train)["regime_y"].tolist()
future_labels = prepped.bake(future)["regime_y"].tolist()
print(train_labels[19], train_labels[20], future_labels[0], len(set(future_labels)))
```

The level shift is at row 20: twenty `regime_1`, then twenty `regime_2`. The eight future rows sit at -50, and every one bakes as `regime_2`. Reading the stored list from the front would have stamped `regime_1` onto them. Chapter 181 shows the same-length case, where extending the series leaves the earlier labels alone.

![Training y is 0 for rows 0-19 (regime 1) and 100 for rows 20-39 (regime 2). Eight later rows at -50 are marked in the regime 2 colour.](../images/ch39_regime_bake_repeats_last.png)

*The vertical line is the end of training. The future points are a separate bake, and they all carry the last training label.*

## `RSplit.describe()` and `FoldContext`

```python
import numpy as np
import pandas as pd
from py_recipes import recipe, FoldContext
from py_rsample import initial_time_split

rng = np.random.default_rng(1)
n = 80
ret = rng.normal(0.01, 0.02, n)
price = 100 + np.cumsum(ret * 10)
df = pd.DataFrame(
    {
        "date": pd.date_range("2022-01-01", periods=n, freq="D"),
        "price": price,
        "ret": ret,
        "y": 3.0 + 0.4 * (price / 100.0) + rng.normal(0, 0.15, n),
    }
)
rec = recipe("y ~ price + ret", df).step_impute_locf(["price"], direction="forward")
split = initial_time_split(df, prop=0.75, date_column="date")
print(split.describe())

ctx = FoldContext(fold_index=0, n_folds=3, as_of_date=df["date"].iloc[35])
prepped = rec.prep(df, fold_context=ctx)
print(prepped.fold_context.fold_index, prepped.fold_context.as_of_date)
```

```text
                               0
split_id                  Split1
n_train                       60
n_test                        20
n_total                       80
prop_train                  0.75
train_start  2022-01-01 00:00:00
train_end    2022-03-01 00:00:00
test_start   2022-03-02 00:00:00
test_end     2022-03-21 00:00:00
0 2022-02-05 00:00:00
```

The first frame is `split.describe()` transposed for width: the split is one row, 60 training days and 20 test days, and the fold context carries the as-of date you gave it.

`Workflow.fit(fold_context=...)` (and `fit_global`) accept this object; the vintage and tune loops construct it for you, and the older `_fold_context=` spelling stays as an alias. Steps read `X.attrs.get("_fold_context")` *during* `prep()` / `bake()`.

> **Observed hole.** `PreparedRecipe.bake()` assigns `result.attrs["_fold_context"]` at the start of the loop. A later step that returns a fresh DataFrame can drop those attrs, so the *final* baked frame may show `None`. Do not treat post-bake `attrs` as the source of truth; inspect `prepped.fold_context` or read attrs inside the step.

## Interval metrics take Series, not column names

`conformal_predict` returns `.pred`, `.pred_lower`, `.pred_upper`. Yardstick interval helpers do **not** take a prediction DataFrame and column names.

- `interval_coverage(truth, lower, upper)` returns the fraction inside the interval
- `interval_width(lower, upper)` returns the mean `(upper - lower)`; inverted bounds are dropped
- `winkler_score(truth, lower, upper, alpha=0.05)` returns the width plus `(2/alpha)` miss penalty; lower is better

`method="split"` needs enough calibration rows (`n > 1/alpha`). On a short series use `method="cv+"` (or more data).

![Winkler score = interval width plus a (2/α) penalty on misses. Two truth points sit outside the band and are marked; a narrow undercovering interval loses on Winkler even if it looks precise.](../images/ch39_winkler.png)

```python title="Coverage, width, and Winkler on conformal bounds"
train, test = split.training(), split.testing()
fit = workflow().add_formula("y ~ price + ret").add_model(linear_reg()).fit(train)
conf = fit.conformal_predict(test, alpha=0.2, method="cv+", cv=4)

truth = test["y"].reset_index(drop=True)
lo = conf[".pred_lower"].reset_index(drop=True)
hi = conf[".pred_upper"].reset_index(drop=True)
print(interval_coverage(truth, lo, hi))
print(interval_width(lo, hi))
print(winkler_score(truth, lo, hi, alpha=0.2))
```

```text
              metric  value
0  interval_coverage    0.8
           metric     value
0  interval_width  0.337686
          metric     value
0  winkler_score  0.517069
```

Coverage is 0.80 on 20 test rows, which matches the nominal level for `alpha=0.2`; the Winkler score is the 0.338 width plus the penalty for the misses.

Always report coverage next to width (Chapter 13). A narrow, under-covering interval loses on Winkler and is the wrong winner. The weighted interval score, which also scores the point forecast, is [Chapter 13](09-judging-model-effectiveness.md#weighted-interval-score).

## Not in this chapter

`step_select_knockoff` and `step_select_hsic_lasso` need `[knockoff]` / `[hsic]`. They live in Chapter 77 / 181.

## Exercises

1. Flip Hampel to `strategy="impute"` and confirm `price_hampel_outlier` is *not* created.
2. Call `step_impute_locf(..., direction="backward")` and capture the leakage `UserWarning`.
3. Compare `winkler_score` at `alpha=0.2` vs `alpha=0.05` on the same bounds. Why did the score change even though the interval did not?
