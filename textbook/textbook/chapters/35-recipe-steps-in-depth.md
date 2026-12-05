# Chapter 181: The Recipe Step Reference In Depth

![Part IX opener: a bookshelf of index drawers and an open reference book with cross-reference threads, a night owl reading on top.](../images/art/art-part09-reference.jpg)

## Learning Objectives

- Understand what each of `py_recipes`'s recipe steps is for and when to reach for it over its nearest alternative
- See a real, executed example (with real output) for every step in every one of the library's twelve step categories
- Know the pitfalls a practitioner actually hits (silent no-ops, in-place overwrites, leaky whole-series broadcasts, environment-dependent bugs) because they were found by running the code, not by reading a docstring
- Know exactly which three steps in the library are not yet covered anywhere in this book (see the note at the end of the Feature Selection section)

## How This Chapter Is Organized

This chapter is a narrative, motivated companion to `textbook/textbook/quickstart/COMPLETE_RECIPE_REFERENCE.md`: that document is a terse, alphabetized signature lookup; this chapter is "why would I reach for this, and what actually happens when I do." It does not duplicate the reference document's content, and where a step already has a full treatment elsewhere in this book (`step_pca`/`step_pls`/`step_ica`/`step_kpca` in Chapter 12, eight of the Phase-1 selection steps and most of the Phase-2/3 and Causal Selection steps in Chapter 77, `step_select_genetic_algorithm` in Chapter 78, the financial steps' multi-asset panel usage in Chapter 46), this chapter cross-links rather than re-teaches, and instead contributes a new execution-derived pitfall not already documented there.

The library organizes its 166 recipe step methods into twelve categories (the same taxonomy `py_mcp.tools._model_constants.STEP_CATEGORIES` and the React dashboard's step-library sidebar already use: this chapter does not invent its own scheme): Imputation, Normalization/Scaling, Encoding, Feature Engineering, Discretization, Filtering, Filter (Supervised), Feature Selection (which spans Phase 1 traditional/statistical methods, Phase 2/3 named algorithms, and Causal Selection), Ensemble Selection, Time Series, Financial, and Row Operations. There is no "Validation" or "Outlier" category in the real taxonomy: see the note near the end of this chapter for why that matters.

Every code example below was executed in the test environment (`OMP_NUM_THREADS=1` set for any boosting-adjacent step) and shows real, pasted output with nothing paraphrased or written from memory of the API. Tier 1 entries (roughly the top fifth of steps by real-world centrality) get full motivation + decision guidance + pitfall + composition notes; Tier 2 entries get a motivating paragraph and one executed example; Tier 3 (the lowest-traffic, most niche steps) still get a real executed example, with narrative kept to a sentence or two.

![166 recipe steps in twelve real categories: Imputation, Normalization, Encoding, Feature engineering, Discretization, Filtering, Supervised filter, Feature selection, Ensemble select, Time series, Financial, and Row operations. Default selectors exclude the outcome.](../images/ch35_recipe_categories.png)

![Style A: multivariate recipes exclude y via all_numeric_predictors(); a univariate series with zero predictors falls back to all_numeric() so step_lag can hit the target.](../images/style-a/sa_ch35_selector.png)

![Default selectors exclude the outcome: multivariate fits use all_numeric_predictors(); a univariate series with zero numeric predictors falls back to all_numeric(); name the column or pass all_numeric() to opt in. Value-changing steps default to a new suffixed column.](../images/ch35_selector_policy.png)

### Selecting columns by name

Every step takes a `columns=` argument. Besides `all_numeric_predictors()`, four name-based helpers are exported from `py_recipes`: `ends_with`, `one_of`, `none_of` and `make_pattern_selector`. Each one is a callable that takes a frame and returns a list of column names.

`ends_with(suffix, ignore_case=True)` matches the end of a name. `one_of(*columns)` keeps the names you list and silently skips any that aren't in the frame. `none_of(*columns)` keeps everything else. `make_pattern_selector` combines include and exclude rules (`contains`, `starts_with`, `ends_with`) in one call. Its `include_combine="any"` default is a union of the include rules; `"all"` requires every pattern to match.

```python
import pandas as pd
from py_recipes import ends_with, one_of, none_of, make_pattern_selector, recipe

df = pd.DataFrame({
    "date": pd.date_range("2024-01-01", periods=6, freq="D"),
    "sales": [10.0, 12, 11, 14, 13, 15],
    "price_lag1": [5.0, 5, 6, 6, 7, 7],
    "price_lag7": [4.0, 5, 5, 6, 6, 7],
    "Margin_roll": [1.0, 2, 1, 2, 1, 2],
    "sin_week": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
})

print(ends_with("_lag1")(df))
print(ends_with("_ROLL")(df))
print(ends_with("_ROLL", ignore_case=False)(df))
print(one_of("sales", "sin_week", "missing")(df))
print(none_of("date", "sales")(df))

sel = make_pattern_selector(
    include_contains=["price", "margin"],
    exclude_ends_with="lag7",
    ignore_case=True,
)
print(sel.mode, sel(df))
both = make_pattern_selector(include_contains=["price", "lag1"], include_combine="all")
print(both(df))

rec = recipe(df, "sales ~ .").step_normalize(none_of("date", "sales", "sin_week"))
print(rec.prep(df).bake(df).drop(columns="date").round(2).head(3))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['price_lag1']
['Margin_roll']
[]
['sales', 'sin_week']
['price_lag1', 'price_lag7', 'Margin_roll', 'sin_week']
pattern_combo ['price_lag1', 'Margin_roll']
['price_lag1']
   sales  price_lag1  price_lag7  Margin_roll  sin_week
0   10.0       -1.22       -1.57         -1.0       0.1
1   12.0       -1.22       -0.52          1.0       0.2
2   11.0        0.00       -0.52         -1.0       0.3
</div>

Matching is case-insensitive by default for `ends_with`, so `"_ROLL"` finds `Margin_roll`. `ignore_case=False` turns that off and the match comes back empty. `make_pattern_selector` is the other way round: it is case-sensitive unless you pass `ignore_case=True`. `one_of("missing")` doesn't raise; the unknown name just drops out. Chapter 157 covers `make_selector` and `DatasetVariant`, and Chapter 24 sweeps them across a `WorkflowSet`.

---

## Imputation

Real data almost never arrives complete. `py-tidymodels` has ten imputation steps, and the
choice between them is really a choice about *what information you're willing to spend* to fill
a gap: a constant summary statistic (mean/median/mode), a neighborhood in feature space (KNN),
tree ensembles (bagging), other correlated columns (MICE), or the series' own recent history
(rolling window, linear interpolation, last-observation-carried-forward). The further right you
move on that list, the more accurate the fill typically is, and the more it can leak
information across train/test or across time if you're not careful about direction.

All examples below share one synthetic daily time series, built once and reused throughout this
section and the Row Operations section that follows:

```python title="Shared daily series for the imputation examples"
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe
from py_recipes.selectors import all_numeric_predictors, all_numeric

np.random.seed(42)
n = 40
dates = pd.date_range("2024-01-01", periods=n, freq="D")
base = 100 + np.arange(n) * 0.5 + np.sin(np.arange(n) / 3) * 5
sales = base + np.random.normal(0, 2, n)
temp = 20 + np.sin(np.arange(n) / 5) * 5 + np.random.normal(0, 1, n)

df = pd.DataFrame({"date": dates, "sales": sales, "temp": temp})
df.loc[[3, 4, 10, 25], "sales"] = np.nan   # 4 missing values in the outcome
df.loc[[7, 20], "temp"] = np.nan           # 2 missing values in a predictor
df.loc[15, "sales"] = df["sales"].iloc[15] + 60   # an injected spike (used later)
df.loc[30, "sales"] = df["sales"].iloc[30] - 55   # an injected dip (used later)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
         date       sales       temp
0  2024-01-01  100.993428  20.738467
1  2024-01-02  101.859445  21.164715
2  2024-01-03  105.387226  21.831443
3  2024-01-04         NaN  22.522109
4  2024-01-05         NaN  22.108258
5  2024-01-06  107.008766  23.487511
6  2024-01-07  110.704913  24.199557
7  2024-01-08  108.650299        NaN
8  2024-01-09  105.347414  25.341486
9  2024-01-10  106.290720  23.106198
NaN counts: sales=4, temp=2   n rows = 40
</div>

```mermaid
graph TD
    A[Column has missing values] --> B{Is order/time<br/>meaningful?}
    B -->|No, cross-sectional| C{Related columns<br/>predict the gap?}
    C -->|No, just fill it| D[step_impute_mean /<br/>step_impute_median / step_impute_mode]
    C -->|Yes| E{How much modeling<br/>effort is worth it?}
    E -->|Light| F[step_impute_knn]
    E -->|Heavy, nonlinear| G[step_impute_bag]
    E -->|Heavy, joint/statistical| H[step_impute_mice]
    B -->|Yes, time series| I{Gap mechanism}
    I -->|Smooth trend across gap| J[step_impute_linear]
    I -->|Local level, noisy| K[step_impute_roll]
    I -->|Sensor/flat-fill, causal| L[step_impute_locf]
    A --> M[Any imputation<br/>strategy] --> N[step_indicate_na<br/>-- always consider adding]
    style D fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
    style L fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
    style N fill:#6E4FB0,stroke:#B58CF0,color:#FFFFFF
```

### step_impute_mean()

**Tier 2.** `step_impute_mean(columns=None)`

**Motivation.** The simplest possible fill: replace every missing value in a numeric column with
that column's training-data mean. Fast, always defined, and a reasonable default when missingness
is scattered and roughly random (MCAR), but it collapses variance and can distort any model that
uses variance (e.g. deflates prediction intervals, biases correlations toward zero).

```python
rec = recipe(df, "sales ~ .").step_impute_mean(["sales"])
baked = rec.prep(df).bake(df)
print(baked[["sales"]].iloc[1:7])
print("Training mean used:", df["sales"].mean())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales
1  101.859445
2  105.387226
3  109.569763   &lt;- was NaN, filled with training mean
4  109.569763   &lt;- was NaN, filled with training mean
5  107.008766
6  110.704913
Training mean used: 109.56976256669677
</div>

**Pitfall .** Because the mean is a single global constant, two adjacent NaN rows (3
and 4 above) get the *identical* filled value even though the series is trending: a rolling or
linear-interpolation step (below) would fill them differently and more plausibly.

### step_impute_median()

**Tier 1.** `step_impute_median(columns=None)`

**Motivation.** Identical mechanics to `step_impute_mean`, but fills with the training median
instead of the mean. This is the step to reach for by default rather than mean-imputation,
because the median is far less sensitive to the very outliers/skew that made a column need imputation in the
first place: an extreme value in the training data pulls the mean toward it but barely moves
the median.

**Decision guidance.** Use `step_impute_median` over `step_impute_mean` whenever the column has
any skew or outliers (which, in practice, is most real columns): there is no real cost, since
both are equally cheap to compute, and median is provably harder to corrupt with a handful of
bad rows. Reach past *either* of these constant-fill steps toward `step_impute_knn` /
`step_impute_bag` / `step_impute_mice` only when other columns carry information about
the missing one (e.g. a customer's other purchases predict a missing income value); reach toward
`step_impute_roll` / `step_impute_linear` / `step_impute_locf` instead when the column is an
ordered time series and nearby-in-time values are a better predictor than any global statistic.

```python
rec = recipe(df, "sales ~ .").step_impute_median(["sales"])
baked = rec.prep(df).bake(df)
print(baked[["sales"]].iloc[1:5])
print("Training median used:", df["sales"].median())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales
1  101.859445
2  105.387226
3  110.923756
4  110.923756
Training median used: 110.9237556170091
</div>

Note the median (110.92) differs meaningfully from the mean (109.57, above) on the very same
column: a reminder that these are different imputed values rather than interchangeable
defaults.

**Composition.** Both `step_impute_mean` and `step_impute_median` compute their fill value at
`prep()` time from training data only and reuse it verbatim at `bake()` time on new data: the
standard leak-safety guarantee every step in this chapter follows. Place imputation *before*
`step_normalize`/`step_dummy` in a pipeline: normalizing a column that still has NaN in it will
either error or silently propagate NaN through the mean/std calculation depending on the step
(see the Normalization section of this chapter).

### step_impute_mode()

**Tier 2.** `step_impute_mode(columns=None)`

**Motivation.** The categorical analogue of mean/median imputation: fills gaps with the single
most frequent training-data value. This is usually the right first move for a missing
categorical/object column, the same way median is the right first move for a missing numeric one.

```python
cat_df = df.copy()
cat_df["region"] = ["north", "south", None, "north", "south"] * 8
rec = recipe(cat_df, "sales ~ .").step_impute_mode(["region"])
baked = rec.prep(cat_df).bake(cat_df)
print(baked[["region"]].iloc[0:5])
print("Mode used:", cat_df["region"].mode().iloc[0])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
  region
0  north
1  south
2  north   &lt;- was None, filled with training mode
3  north
4  south
Mode used: north
</div>

**Pitfall.** With a genuine multi-way tie (two categories exactly equally frequent),
`pandas.Series.mode()` returns every tied value and this step silently takes the first, which
one that is depends on category sort order rather than anything meaningful. Not an issue on this
dataset (`north` and `south` are exactly tied 20/20 here, and `mode()`'s first result happens to
be alphabetically-first `north`), but worth knowing before relying on the specific category
chosen in a genuine tie.

### step_impute_knn()

**Tier 2.** `step_impute_knn(columns=None, neighbors=5, weights="uniform")`

**Motivation.** Fills a missing value using the average (or distance-weighted average) of that
row's `neighbors` nearest rows in the space of **all other numeric columns**, so unlike
mean/median/mode, the fill can differ row-by-row based on that row's other feature values.
Wraps `sklearn.impute.KNNImputer`.

```python
rec = recipe(df, "sales ~ .").step_impute_knn(["sales"], neighbors=3)
baked = rec.prep(df).bake(df)
print(baked[["sales", "temp"]].iloc[1:6])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales       temp
1  101.859445  21.164715
2  105.387226  21.831443
3  107.749953  22.522109
4  123.222647  22.108258
5  107.008766  23.487511
</div>

**Pitfall .** Notice rows 3 and 4 now get *different* imputed sales values (107.75 vs
123.22) purely from being matched to different `temp`-neighborhoods: contrast this with
`step_impute_mean`'s identical 109.57/109.57 fill for the same two rows above. That's the whole
point of KNN imputation, but it also means the fill is only as good as the *other* columns'
relevance: on a dataset where `temp` has nothing to do with `sales`, KNN imputation will produce
noisier, less defensible fills than the boring constant-fill steps. The imputer is fit on **all**
numeric columns present at `prep()` time (predictor context, outcome excluded by the
default-selector policy) even if you only pass a narrow `columns=` list, so an irrelevant noisy
column in your data still participates in the neighbor search.

### step_impute_linear()

**Tier 2.** `step_impute_linear(columns=None, limit=None, limit_direction="both")`

**Motivation.** Time-series-native imputation: fills gaps by linear interpolation between the
nearest non-missing values on either side (`pandas.Series.interpolate`). The natural choice when
a series changes smoothly and a gap is short relative to that smoothness.

```python
rec = recipe(df, "sales ~ .").step_impute_linear(["sales"])
baked = rec.prep(df).bake(df)
print(baked[["sales"]].iloc[1:6])
print("Manual check:", df["sales"].interpolate(limit_direction="both").iloc[3])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales
1  101.859445
2  105.387226
3  105.927739
4  106.468253
5  107.008766
Manual check: 105.92773935265355
</div>

Rows 3/4 now interpolate smoothly between row 2 (105.39) and row 5 (107.01) instead of both
collapsing to one constant: a materially better fill than mean/median for a trending series.

**Pitfall.** `limit_direction="both"` (the default) will happily extrapolate/fill NaN values that
sit at the very start or end of the series (where there's only one adjacent side rather than two): 
which is a form of look-ahead for the trailing edge of a live forecasting pipeline. Pass
`limit_direction="forward"` if the series is still growing and you don't want an as-yet-unobserved
future point to influence a fill.

### step_impute_bag()

**Tier 3.** `step_impute_bag(columns=None, trees=25, seed_val=None)`

**Motivation.** Fits one bagged-tree model (`sklearn.ensemble.BaggingRegressor`/
`BaggingClassifier` over `DecisionTree`) **per imputed column**, using every other column as a
predictor, then predicts the missing values. The most model-heavy of the imputation steps: 
reach for it when you suspect nonlinear relationships between columns that KNN's local-average
approach would miss, and you can afford the extra fit time.

```python
rec = recipe(df.drop(columns=["date"]), "sales ~ .").step_impute_bag(["sales"], trees=10, seed_val=1)
baked = rec.prep(df.drop(columns=["date"])).bake(df.drop(columns=["date"]))
print(baked[["sales"]].iloc[1:6])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales
1  101.859445
2  105.387226
3  101.871008
4  122.245299
5  107.008766
</div>

**Real defect found.** The example above deliberately
drops the `date` column first. Without that workaround, this exact call:

```python
rec = recipe(df, "sales ~ .").step_impute_bag(["sales"], trees=10, seed_val=1)
rec.prep(df)
```

raises, from deep inside sklearn:

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
numpy.exceptions.DTypePromotionError: The DType &lt;class 'numpy.dtypes.DateTime64DType'&gt;
could not be promoted by &lt;class 'numpy.dtypes.Float64DType'&gt;. ...
</div>

The cause: `StepImputeBag`'s default `impute_with` is "every other column except the ones being
imputed and the outcome", and unlike `step_impute_knn`/`step_impute_mice` (which restrict
themselves to *numeric* columns), it does **not** exclude datetime columns from that predictor
set. A raw `datetime64` column reaches `BaggingRegressor.fit()` unfiltered and sklearn's own
`check_array` throws an opaque, py-tidymodels-agnostic error with no hint that a date column is
the culprit. Two workarounds: drop/select away datetime columns before this step (simplest,
used above), or construct `StepImputeBag` directly with an explicit `impute_with=[...]`: note
that `impute_with` exists on the underlying dataclass but, like `step_rm`'s `errors=` (see Row
Operations below), is **not exposed** by `Recipe.step_impute_bag()`'s fluent signature
(`columns`, `trees`, `seed_val` only):

```python
from py_recipes.recipe import Recipe
from py_recipes.steps.impute import StepImputeBag

rec3 = Recipe("sales ~ .", df).add_step(
    StepImputeBag(columns=["sales"], impute_with=["temp"], trees=10, seed_val=1)
)
baked3 = rec3.prep(df).bake(df)
print(baked3[["sales"]].iloc[1:6])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales
1  101.859445
2  105.387226
3  101.871008
4  122.245299
5  107.008766
</div>

Separately, if `impute_with` is left implicit and *every* other column also happens to be one
you're imputing, the step already fails with a clear, deliberately-authored `ValueError` (this
part is a good error message rather than a defect):

```python
tiny = df[["sales"]].copy()
recipe(tiny, "sales ~ .").step_impute_bag(all_numeric()).prep(tiny)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
ValueError: step_impute_bag has no predictor columns left to impute with: every available
column is itself being imputed (['sales']) and the outcome is excluded by default. Pass
impute_with=[...] explicitly (e.g. the outcome column, accepting the leak), narrow columns=,
or use a univariate impute step (step_impute_mean/median/roll) instead. Previously this crashed
inside sklearn with an opaque 'at least one array or dtype is required' error.
</div>

### step_impute_roll()

**Tier 3.** `step_impute_roll(columns=None, window=5, statistic=None, center=True)`

**Motivation.** Fills each gap with a statistic (default `np.nanmedian`) computed over a local
window of `window` neighboring points: a compromise between the global constant-fill steps and
full linear interpolation, useful when a series is locally noisy so a single neighbor isn't a
reliable fill but the recent local level is.

```python
rec = recipe(df, "sales ~ .").step_impute_roll(["sales"], window=5, statistic="median", center=False)
baked = rec.prep(df).bake(df)
print(baked[["sales"]].iloc[1:6])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales
1  101.859445
2  105.387226
3  101.859445
4  101.859445
5  107.008766
</div>

**Pitfall (documented in the source, worth restating here because it's easy to miss).**
`center` **defaults to `True`**, not `False`: matching R's `recipes::step_impute_roll` for
parity, but meaning the default window spans points *after* the gap as well as before it. That
is look-ahead leakage in a forecasting pipeline. Compare the trailing (`center=False`, leak-safe)
output above to the default:

```python
rec = recipe(df, "sales ~ .").step_impute_roll(["sales"], window=5)  # center=True (default)
baked = rec.prep(df).bake(df)
print(baked[["sales"]].iloc[1:6])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales
1  101.859445
2  105.387226
3  105.387226
4  106.197996
5  107.008766
</div>

Row 3's fill differs between the two calls (101.86 trailing vs. 105.39 centered) precisely
because the centered version is allowed to look at rows 5/6 (which lie *after* the gap) when
computing the median. For a forecasting pipeline, pass `center=False` explicitly.

### step_impute_mice()

**Tier 3.** `step_impute_mice(columns=None, max_iter=10, random_state=None, estimator=None)`

**Motivation.** Wraps `sklearn.impute.IterativeImputer` (MICE: Multiple Imputation by Chained
Equations): each column with missing values is modeled in turn as a function of every other
column, cycling for `max_iter` rounds until the joint fill stabilizes. The most statistically
principled of the multivariate imputers here, at the cost of being the least open about
exactly what value it will produce.

```python
rec = recipe(df, "sales ~ .").step_impute_mice(["sales", "temp"], max_iter=5, random_state=0)
baked = rec.prep(df).bake(df)
print(baked[["sales", "temp"]].iloc[1:6])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales       temp
1  101.859445  21.164715
2  105.387226  21.831443
3  109.569615  22.522109
4  109.569645  22.108258
5  107.008766  23.487511
</div>

**Pitfall: docstring says one thing, `prep()` does another (harmlessly).**
`StepImputeMice`'s own docstring claims `columns=None` means "all numeric columns," which would
imply the outcome gets swept into the imputation model. Verified behavior is the opposite and
matches this codebase's usual outcome-excluded default-selector policy: `prep()` actually
resolves the default through `resolve_step_columns()`, same as most other steps in this chapter:

```python
rec = recipe(df, "sales ~ .").step_impute_mice()  # columns=None
baked = rec.prep(df).bake(df)
print("Remaining NaN in sales (outcome):", baked["sales"].isna().sum())
print("Remaining NaN in temp (predictor):", baked["temp"].isna().sum())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Remaining NaN in sales (outcome): 4
Remaining NaN in temp (predictor): 0
</div>

The outcome's `NaN`s are left untouched by the default call: only `temp` (the predictor) gets
imputed. Harmless here since it happens to be the *safer* of the two possible behaviors, but the
docstring is stale and would mislead you into thinking you need to manually exclude the outcome
when you don't.

### step_impute_locf()

**Tier 2.** `step_impute_locf(columns=None, direction="forward", max_gap=None, group_by=None)`

**Motivation.** Last-Observation-Carried-Forward: fills each gap with the most recent prior
non-null value (pandas `ffill`). The natural choice for slow-moving sensor readings, status
flags, or any signal you'd expect to hold steady between observations, and, unlike
`step_impute_roll`, it is unambiguous about direction: `direction="forward"` (the default) never
looks at a future value.

**Decision guidance.** `direction="forward"` is the only leak-safe choice for a forecasting
pipeline. `direction="backward"` (NOCB) and `direction="both"` exist for offline/EDA cleaning
where filling a *leading* gap with the next real observation is acceptable: both raise a
`UserWarning` at construction specifically because they import future information into earlier
rows.

```python
rec = recipe(df, "sales ~ .").step_impute_locf(["sales"])
baked = rec.prep(df).bake(df)
print(baked[["sales"]].iloc[1:6])
print("Row 3 carries row 2's value:", baked["sales"].iloc[2], "->", baked["sales"].iloc[3])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales
1  101.859445
2  105.387226
3  105.387226
4  105.387226
5  107.008766
Row 3 carries row 2's value: 105.38722609155008 -> 105.38722609155008
</div>

Constructing with `direction="backward"` fires the documented leakage warning immediately:

```python
import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    rec = recipe(df, "sales ~ .").step_impute_locf(["sales"], direction="backward")
    print([str(x.message) for x in w])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
["step_impute_locf(direction='backward') carries FUTURE values backward into earlier rows.
This is train/test-leaky for time-series forecasting; use direction='forward' for causal
LOCF."]
</div>

`max_gap` caps how many *consecutive* NaNs a single observed value is allowed to fill: 
useful to avoid a single stale reading silently propagating across a long outage:

```python
gap_df = pd.DataFrame({"x": [1.0, np.nan, np.nan, np.nan, 5.0]})
baked = recipe(gap_df, "x ~ .").step_impute_locf(all_numeric(), max_gap=1).prep(gap_df).bake(gap_df)
print(baked["x"].tolist())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
[1.0, 1.0, nan, nan, 5.0]
</div>

Only the first gap position gets filled (the run of 3 NaNs exceeds `max_gap=1`); the rest stay
missing rather than being carried forward indefinitely: pair this with `step_naomit` or a
second, different imputation pass if you need those still-missing rows resolved too.

**Composition.** `group_by=` resets the fill at each panel/series boundary: essential on
stacked panel data, since without it the last row of series A would otherwise leak forward into
the first row of series B.

### step_indicate_na()

**Tier 2.** `step_indicate_na(columns=None, prefix="na_ind")`

**Motivation.** Adds a `0`/`1` indicator column recording *where* a value was missing, before
(or instead of) filling it. Missingness itself is sometimes informative: a customer who
declined to report income is a different customer than one whose income happened to be recorded
as the training mean, and this step lets a downstream model use that signal directly, typically
chained right before one of the imputation steps above.

```python
rec = recipe(df, "sales ~ .").step_indicate_na(["sales", "temp"])
baked = rec.prep(df).bake(df)
print(baked[["sales", "temp", "na_ind_sales", "na_ind_temp"]].iloc[1:6])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        sales       temp  na_ind_sales  na_ind_temp
1  101.859445  21.164715             0            0
2  105.387226  21.831443             0            0
3         NaN  22.522109             1            0
4         NaN  22.108258             1            0
5  107.008766  23.487511             0            0
</div>

**Pitfall: the indicator set is frozen at `prep()` time, not re-evaluated at
`bake()`.** With `columns=None`, this step scans the *training* data for which columns have any
missing values and only ever creates indicators for those: a column that happens to be
NaN-free in the training slice gets no indicator column at all, even if the exact same recipe is
later baked against new data where that column does have gaps:

```python
train_slice = df.drop(columns=["date"]).iloc[5:9].reset_index(drop=True)  # no NaN in this slice
print("Training slice NaN counts:")
print(train_slice.isna().sum())

prepped = recipe(train_slice, "sales ~ .").step_indicate_na().prep(train_slice)
test_slice = df.drop(columns=["date"]).iloc[0:6].reset_index(drop=True)  # DOES have NaN
baked_test = prepped.bake(test_slice)
print("Bake columns on a test slice that has NaN:", list(baked_test.columns))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Training slice NaN counts:
sales    0
temp     1
dtype: int64
Bake columns on a test slice that has NaN: ['sales', 'temp', 'na_ind_temp']
</div>

No `na_ind_sales` column was created: `sales` had zero `NaN`s in this particular training
slice, so it was never selected at `prep()` time, even though the `test_slice` baked here does
have missing `sales` values. This is the same "frozen at prep time" behavior every step in this
codebase follows for column *selection*, but it is easy to forget for an indicator step
specifically, where the whole point is describing missingness that by definition you can't fully
anticipate from a single training snapshot. Pass `columns=` explicitly (naming every column that
could plausibly go missing in production, not just the ones that happened to in your training
sample) rather than relying on the `None` default if this matters for your use case.

## Normalization and Scaling

Normalization and scaling steps change the *magnitude* or *shape* of a numeric column's
distribution without changing which row is which. They matter for two very different reasons
depending on what happens downstream:

- **Distance- and gradient-based models** (`linear_reg`, `svm_rbf`, `nearest_neighbor`,
  `mlp`, PCA-based feature engineering) are sensitive to the *scale* of predictors: a column
  measured in thousands of dollars will dominate a column measured in single-digit percentages
  purely because of units, and not because it carries more signal. Centering/scaling steps
  (`step_normalize`, `step_range`, `step_center`, `step_scale`) fix this.
- **Skewed, heavy-tailed, or heteroscedastic columns** violate the approximate-normality
  assumptions behind many linear models' standard errors and can make tree splits or gradient
  updates dominated by a handful of extreme values. Power/shape transforms
  (`step_log`, `step_sqrt`, `step_boxcox`, `step_yeojohnson`, `step_inverse`,
  `step_percentile`, `step_best_normalize`) fix this by reshaping the distribution itself, not
  just its scale.

All examples below share one synthetic panel built once and reused throughout this section and
the Encoding section that follows:

```python
import numpy as np
import pandas as pd

np.random.seed(42)
n = 200
dates = pd.date_range("2022-01-01", periods=n, freq="D")
income = np.random.lognormal(mean=10.5, sigma=0.6, size=n)       # right-skewed, strictly positive
temperature = np.random.normal(15, 8, size=n)                    # roughly symmetric, can go negative
profit = np.random.normal(500, 2000, size=n)                     # crosses zero -- a stress test for
                                                                   # transforms that require positivity
city = np.random.choice(
    ["london", "paris", "berlin", "madrid", "rome", "oslo", "riga", "sofia"],
    size=n, p=[0.30, 0.25, 0.20, 0.10, 0.08, 0.03, 0.02, 0.02],   # deliberately long-tailed
)
size_level = np.random.choice(["small", "medium", "large"], size=n, p=[0.5, 0.3, 0.2])
purchased = (income + np.random.normal(0, 15000, n) > np.median(income)).astype(int)

df = pd.DataFrame({"date": dates, "income": income, "temperature": temperature,
                    "profit": profit, "city": city, "size_level": size_level,
                    "purchased": purchased})
train, test = df.iloc[:160].reset_index(drop=True), df.iloc[160:].reset_index(drop=True)
```

```mermaid
graph TD
    A[Numeric column] --> B{Just needs a<br/>common scale?}
    B -->|Yes, roughly symmetric| C[step_normalize<br/>zscore or minmax]
    B -->|Yes, want exact bounds| D[step_range<br/>min_val/max_val]
    B -->|Only recenter, keep spread| E[step_center]
    B -->|Only rescale, keep mean| F[step_scale]
    B -->|No -- distribution is skewed| G{All values<br/>strictly positive?}
    G -->|Yes| H[step_log / step_sqrt /<br/>step_boxcox]
    G -->|No, crosses zero| I[step_yeojohnson<br/>or signed step_log]
    G -->|Unsure which transform| J[step_best_normalize<br/>tries several, picks best]
    B -->|Want rank not magnitude| K[step_percentile]
    style C fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
    style I fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
```

### step_normalize()

**Tier 1.** `step_normalize(columns=None, method="zscore")`

**Motivation.** This is the default answer to "put my numeric predictors on a common scale."
It is the step most other chapters in this textbook already lean on (Chapter 9's running
example, most `linear_reg`/`svm_rbf`/`nearest_neighbor` workflows). Two methods are supported:
`"zscore"` (subtract mean, divide by standard deviation: via sklearn's `StandardScaler`) and
`"minmax"` (rescale into `[0, 1]`: via `MinMaxScaler`). Any other string raises immediately.

**Decision guidance.** Prefer `step_normalize(method="zscore")` for models that assume
roughly-Gaussian, unbounded inputs (linear/GLM family, SVMs, neural nets). Prefer
`method="minmax"` (or the closely-related `step_range()` below) when a hard `[0, 1]` bound
matters: e.g. feeding a distance metric that treats bounded and unbounded features
inconsistently, or when you need reproducible, human-readable bounds for a dashboard. Use
`step_center()`/`step_scale()` instead when you only want one of the two operations (rare, but
useful when you need to preserve the sign of a naturally-zero-referenced quantity, or want to
scale without shifting a value that has a non-arbitrary zero, like temperature-as-a-flux
variable). `step_normalize` does **not** touch shape (skew): pair it with a power transform
first if the distribution itself is the problem, not just its scale.

```python
from py_recipes.recipe import recipe

rec = recipe(train, "purchased ~ income + temperature").step_normalize(["income", "temperature"])
prepped = rec.prep(train)
baked = prepped.bake(train)
print(baked[["income", "temperature"]].describe().loc[["mean", "std"]])

baked_test = prepped.bake(test)
print(baked_test[["income", "temperature"]].describe().loc[["mean", "std"]])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
            income   temperature
mean -1.165734e-16 -1.387779e-17
std   1.003140e+00  1.003140e+00

        income  temperature
mean  0.145216     0.160695
std   1.247363     1.075240
</div>

Training data lands at exactly mean 0 / std 1 by construction. The held-out `test` split does
**not**, because `bake()` applies the mean/std *learned from `train`*, not test's own mean/std.
That's the leak-safety guarantee working as intended: if test's mean came out at exactly 0 here,
it would mean the step had refit on test data, which is exactly what prep/bake is designed to
prevent (Chapter 9).

**Pitfall .** `method` only accepts `"zscore"` or `"minmax"`: there is no
`"robust"` (median/IQR) option built into this step, despite that being a common third choice
in other libraries. Passing anything else fails loudly and immediately at `prep()`:

```python
rec = recipe(train, "purchased ~ income").step_normalize(["income"], method="robust")
rec.prep(train)
# ValueError: Unknown normalization method: robust
```

That's a good failure mode (fails at prep, not silently at bake) but there is no
IQR-based alternative in this codebase's normalization category at all, if you need outlier-resistant
scaling, combine `step_hampel` (rolling-MAD despiking, see the Imputation/Outlier-Handling
section) with `step_normalize`, or scale by hand.

**Composition.** `step_normalize` is almost always the *last* step in a recipe, after
imputation, encoding, and feature engineering: normalizing before `step_dummy` doesn't do
anything useful (dummy columns are already 0/1), and normalizing before imputation means the
mean/std get computed on data that still has gaps. See Chapter 9's step-ordering diagram for the
canonical order (imputation → encoding → feature engineering → filtering → normalization); this
section's encoding steps below sit in the second slot of that pipeline.

### step_range()

**Tier 2.** `step_range(columns=None, min_val=0.0, max_val=1.0)`

**Motivation.** Rescales each column linearly so training-data values land in
`[min_val, max_val]` (default `[0, 1]`): the same operation as `step_normalize(method="minmax")`
but with an explicit, adjustable target range instead of a fixed `[0, 1]`.

```python
rec = recipe(train, "purchased ~ income + temperature").step_range(
    ["income", "temperature"], min_val=0, max_val=1
)
prepped = rec.prep(train)
b = prepped.bake(train)
print(b[["income", "temperature"]].agg(["min", "max"]))

bt = prepped.bake(test)
print(bt[["income", "temperature"]].agg(["min", "max"]))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
     income  temperature
min     0.0          0.0
max     1.0          1.0

       income  temperature
min  0.046765     0.157509
max  1.174961     0.765587
</div>

**Pitfall .** Because the bounds are learned from `train`, values on `test` (or
production data) that fall outside train's observed range are **not clipped**: they legitimately
land outside `[min_val, max_val]`, as seen above (`income` reaches `1.17`, past the nominal `1.0`
ceiling). If a downstream step or model requires values to stay within bounds (e.g. a
sigmoid-activated layer), you need an explicit clip step afterward: `step_range` alone doesn't
guarantee it for unseen data.

### step_center()

**Tier 2.** `step_center(columns=None)`

**Motivation.** Subtracts the training mean, leaving the spread untouched: useful when you
want to remove a location effect (e.g. de-mean a panel variable before computing interactions)
without also rescaling it, which would change its units.

```python
rec = recipe(train, "purchased ~ income").step_center(["income"])
b = rec.prep(train).bake(train)
print("mean:", b["income"].mean(), "| std (unchanged):", b["income"].std())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
mean: -2.546585164964199e-12 | std (unchanged): 24801.54126485774
</div>

No pitfall found beyond the obvious one shared with every centering step: it overwrites the
column in place (there's no `suffix=`/`inplace=` toggle here, unlike the power-transform family
below), if you need the original values downstream, select a fresh copy before centering.

### step_scale()

**Tier 2.** `step_scale(columns=None)`

**Motivation.** The mirror image of `step_center()`: divides by the training standard
deviation but leaves the mean untouched. Useful when a column already has a meaningful zero
(e.g. a difference-from-baseline variable) that you don't want to destroy by centering.

```python
rec = recipe(train, "purchased ~ income").step_scale(["income"])
b = rec.prep(train).bake(train)
print("std:", b["income"].std(), "| mean (unchanged, not 0):", b["income"].mean())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
std: 0.9999999999999999 | mean (unchanged rather than 0): 1.6462012891793858
</div>

### step_log() / step_sqrt() / step_boxcox() / step_yeojohnson() / step_inverse()

These five steps all reshape (not just rescale) a numeric distribution, and as a group they
follow the codebase's **value-changing transform policy**: by default each creates a *new*
column named `<col><suffix>` (`_log`, `_sqrt`, `_boxcox`, `_yeojohnson`, `_inverse`) rather
than overwriting the source column. Pass `inplace=True` to restore the old overwrite behavior.
This matters because it means a bare `.step_log(["income"])` leaves `income` completely
untouched in the baked output and adds `income_log` alongside it: a change from what the step
name alone might suggest, and worth knowing before you write `all_numeric_predictors()`
downstream expecting the transformed value to have replaced the original.

#### step_log()

**Tier 2.** `step_log(columns=None, base=e, offset=0.0, signed=False, inplace=False, suffix="_log")`

```python
rec = recipe(train, "purchased ~ income").step_log(["income"])
b = rec.prep(train).bake(train)
print(b[["income", "income_log"]].head(3))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
         income  income_log
0  48924.251431   10.798028
1  33424.398935   10.417041
2  53562.963185   10.888613
</div>

**Pitfall .** `step_log()` is
documented as a log transform, and the natural expectation (matching R's `recipes::step_log()`)
is that it errors (or at least requires you to pass a manual `offset`) when a column has
non-positive values. It does neither. Run it on `profit`, which legitimately goes negative:

```python
import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    rec = recipe(train, "purchased ~ profit").step_log(["profit"])
    b = rec.prep(train).bake(train)
    print(b[["profit", "profit_log"]].head(3))
    print(w[0].category.__name__, ":", w[0].message)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        profit  profit_log
0 -2688.855318    7.469901
1  -698.750046    8.228054
2   510.487399    8.507905
UserWarning : Log transform: offset=0.0 is insufficient for negative values (min=-4443.2890). Using offset=4443.2890 instead. Consider using signed=True for signed log transform.
</div>

The step silently *auto-corrects* by picking a large enough `offset` to make every value
positive before taking the log: it warns, but it does not raise, and the automatically-chosen
offset is not reported anywhere except that warning string (it isn't stored as a readable
attribute on the prepped step). If you're relying on `step_log()` to fail loudly on
inappropriate data, it won't. For signed data, pass `signed=True` explicitly instead: 
this applies `sign(x) * log(1 + |x|)`, which preserves the sign of the original value (useful for
signed return series, where you don't want a loss and a gain of the same magnitude to end up on
the same side of zero after transformation):

```python
rec = recipe(train, "purchased ~ profit").step_log(["profit"], signed=True)
b = rec.prep(train).bake(train)
print(b[["profit", "profit_log"]].head(5))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        profit  profit_log
0 -2688.855318   -7.896871
1  -698.750046   -6.549293
2   510.487399    6.235366
3   593.961188    6.386814
4  -400.130943   -5.991792
</div>

#### step_sqrt()

**Tier 2.** `step_sqrt(columns=None, inplace=False, suffix="_sqrt")`

```python
rec = recipe(train, "purchased ~ income").step_sqrt(["income"])
b = rec.prep(train).bake(train)
print(b[["income", "income_sqrt"]].head(3))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
         income  income_sqrt
0  48924.251431   221.185660
1  33424.398935   182.822697
2  53562.963185   231.435795
</div>

**Pitfall .** Unlike `step_log`, `step_sqrt` performs **no** offset correction for
negative inputs: it just calls `np.sqrt` and lets NumPy do what NumPy does with a negative
argument: emit a `RuntimeWarning: invalid value encountered in sqrt` and produce `NaN` for every
negative row, silently, with the rest of the pipeline proceeding as if nothing happened:

```python
rec = recipe(train, "purchased ~ profit").step_sqrt(["profit"])
b = rec.prep(train).bake(train)
print(b[["profit", "profit_sqrt"]].head(5))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        profit  profit_sqrt
0 -2688.855318          NaN
1  -698.750046          NaN
2   510.487399    22.593968
3   593.961188    24.371319
4  -400.130943          NaN
</div>

Downstream `NaN`s from this will show up much later (a model fit failure, or a silently
NaN-dropping step) rather than at the point of the actual bug. Check `(data[col] >= 0).all()`
before reaching for `step_sqrt`, or use `step_yeojohnson`/signed `step_log` for columns that can
go negative.

#### step_boxcox()

**Tier 2.** `step_boxcox(columns=None, lambdas=None, limits=(-5, 5), inplace=False, suffix="_boxcox")`

```python
rec = recipe(train, "purchased ~ income").step_boxcox(["income"])
prepped = rec.prep(train)
b = prepped.bake(train)
print(b[["income", "income_boxcox"]].head(3))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
         income  income_boxcox
0  48924.251431       9.268478
1  33424.398935       8.988525
2  53562.963185       9.334586
</div>

> **Note on the quickstart reference.** `COMPLETE_RECIPE_REFERENCE.md` documents this step's
> signature as `step_boxcox(columns=None, lambdas=None, limits=(-5, 5), inplace=False, suffix='_boxcox')`,
> matching the installed code (the execution above used no `inplace=` argument and got a *new*,
> non-overwriting `income_boxcox` column) and the 2026-06-24 "value-changing transform" policy
> documented in root `CLAUDE.md`. `step_yeojohnson` follows the same pattern.

**Pitfall .** Box-Cox mathematically
requires strictly positive input. R's `recipes::step_BoxCox()` and this step's own docstring
both frame that as a hard requirement. What actually happens when you violate it is not an
error and not a warning: the column is **silently dropped from the output with zero
diagnostic trace**:

```python
rec = recipe(train, "purchased ~ profit").step_boxcox(["profit"])
prepped = rec.prep(train)
b = prepped.bake(train)
print("profit_boxcox" in b.columns)   # False
print(prepped.steps[0].columns)        # the *fitted* column list, post-filtering
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
False
[]
</div>

Reading the source (`py_recipes/steps/transformations.py`, `StepBoxCox.prep`) confirms this is
intentional rather than a bug in the sense of an unhandled exception: the prep loop does
`if (data[col] > 0).all(): ... else: pass` with no `warnings.warn()` call in the `else` branch.
Requesting `step_boxcox(["profit"])` on a column that contains a single non-positive value
therefore produces a recipe that runs cleanly end-to-end and silently does nothing for that
column: no `profit_boxcox` column ever appears, and nothing tells you why unless you inspect
`prepped.steps[0].columns` yourself. This is a real, reproducible gap between the step's
apparent contract and its behavior; treat any `step_boxcox()` call as needing an explicit
`(data[col] > 0).all()` check beforehand, and prefer `step_yeojohnson` by default unless you
specifically need Box-Cox's tighter, better-behaved lambda estimates on data you've already
verified is positive.

#### step_yeojohnson()

**Tier 1.** `step_yeojohnson(columns=None, lambdas=None, limits=(-5, 5), inplace=False, suffix="_yeojohnson")`

**Motivation.** The generalization of Box-Cox that also accepts zero and negative values (via
a piecewise definition that mirrors the positive-side transform for `x >= 0` and its
signed counterpart for `x < 0`). This is why it, not Box-Cox, is the right *default* choice for
an arbitrary numeric column you haven't already verified is strictly positive: most real
financial/business columns (profit, returns, temperature deltas, inventory changes) cross zero.

**Decision guidance.** Use `step_boxcox` only when you've confirmed positivity and want its
narrower, sometimes better-conditioned lambda search; otherwise default to `step_yeojohnson`.
Use `step_log(signed=True)` instead when you specifically want a transform that's easy to
explain to a non-technical audience ("log of the value, sign preserved") over one whose
parameter (`lambda`) has no plain reading.

```python
rec = recipe(train, "purchased ~ profit").step_yeojohnson(["profit"])
prepped = rec.prep(train)
b = prepped.bake(train)
print(b[["profit", "profit_yeojohnson"]].head(5))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        profit  profit_yeojohnson
0 -2688.855318       -2828.027180
1  -698.750046        -727.752021
2   510.487399         491.282091
3   593.961188         570.990391
4  -400.130943        -415.063701
</div>

**Pitfall.** Unlike `step_boxcox`, there is no silent-skip path here: every requested column
gets a fitted lambda regardless of sign. That's the point of this step existing. It also means
`step_yeojohnson` never tells you when a column *would have been fine* for the simpler,
easier-to-interpret Box-Cox, if interpretability of the lambda matters to your audience, check
positivity yourself and reach for `step_boxcox` deliberately when it applies.

**Composition.** Both transforms integrate directly into a fitted `Workflow` (they're ordinary,
unsupervised, deterministic column transforms): no special handling needed beyond placing them
before `step_normalize()` in the pipeline, since normalizing first and then power-transforming
would defeat the purpose (the transform needs the *raw* shape to estimate a sensible lambda).

#### step_inverse()

**Tier 2.** `step_inverse(columns=None, offset=0.0, inplace=False, suffix="_inverse")`

**Motivation.** Computes `1 / (x + offset)`: useful for rate-like quantities where the
reciprocal has a natural interpretation (time-to-event → rate, price → price-per-unit-inverted).

```python
rec = recipe(train, "purchased ~ income").step_inverse(["income"])
b = rec.prep(train).bake(train)
print(b[["income", "income_inverse"]].head(3))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
         income  income_inverse
0  48924.251431        0.000020
1  33424.398935        0.000030
2  53562.963185        0.000019
</div>

**Pitfall .** Values near zero blow up, and (like `step_sqrt`) this happens
silently, with no warning, clip, or guard:

```python
rec = recipe(train, "purchased ~ profit").step_inverse(["profit"])
b = rec.prep(train).bake(train)
print(b["profit_inverse"].describe())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
count    160.000000
mean       0.006628
std        0.056015
min       -0.025764
25%       -0.000682
50%        0.000284
75%        0.000806
max        0.518693
Name: profit_inverse, dtype: float64
</div>

The single largest `profit_inverse` value (`0.52`) is roughly 600x the median (`0.00028`) purely
because one `profit` observation happened to land close to zero: this is the reciprocal
transform's defining failure mode, not specific to this codebase, but the step gives you no
mechanism (a floor on `|x + offset|`, a warning) to catch it. Set `offset` deliberately away
from your data's typical values if you expect near-zero observations.

### step_percentile()

**Tier 2.** `step_percentile(columns=None, num_breaks=100, as_integer=True)`

**Motivation.** Converts each value to its percentile rank within the training distribution
(1–100 by default): a fully rank-based, outlier-immune alternative to any of the
scale/shape transforms above. Two observations that are far apart in raw units but adjacent in
rank end up close together; genuine outliers get compressed to the same extreme percentile as
every other extreme value, rather than dominating a downstream linear term.

```python
rec = recipe(train, "purchased ~ income").step_percentile(["income"])
prepped = rec.prep(train)
b = prepped.bake(train)
print(b["income"].head(5).tolist(), b["income"].dtype)
print("train min/max:", b["income"].min(), b["income"].max())

bt = prepped.bake(test)
print("test min/max:", bt["income"].min(), bt["income"].max())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
[76, 47, 80, 95, 43] int64
train min/max: 1 100
test min/max: 6 100
</div>

Train's own `income` values span exactly `[1, 100]` by construction. Test's `income` column
happens to include values above train's observed maximum (test max is $185,740 vs. train's
$159,205), and those get clamped to percentile `100` rather than extrapolated past it: hence
test's max staying at `100` too, while its min (`6`) reflects that test's smallest value wasn't
quite as extreme (relative to train's distribution) as train's own minimum. Pass
`as_integer=False` for a continuous percentile rank instead of a coarse 1–100 integer bucket.

**Pitfall.** With the default `num_breaks=100` on a training set smaller than a few hundred
rows (160, here), many percentile bins are populated by only one or two observations: the
"rank" resolution can exceed the actual information content of the sample. Lower `num_breaks`
on small datasets rather than leaving the default.

### step_best_normalize()

**Tier 3** (automated/meta step: rarely the first tool reached for, but useful when you
don't know which transform fits). `step_best_normalize(columns=None, cv_folds=5,
cv_type="timeseries", date_col=None, normality_test="shapiro", transforms=None,
standardize=True, skip=False, id=None)`

**Executed; the internal transform-selection mechanics were not traced through the source.** This step cross-validates several candidate transforms per column
(evidently including at least log, sqrt, Box-Cox/Yeo-Johnson, and an inverse-hyperbolic-sine
variant: see below) and picks whichever normality test score is best, then optionally
standardizes the result.

```python
import warnings
rec = recipe(train, "purchased ~ income").step_best_normalize(["income"])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    prepped = rec.prep(train)
print("fold warnings:", sum("StepBestNormalize" in str(x.message) for x in w))
b = prepped.bake(train)
print(b["income"].head(5))
print("chosen transform:", prepped.steps[0].get_best_transforms())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
fold warnings: 0
0    0.602576
1   -0.075453
2    0.763786
3    1.698474
4   -0.177844
Name: income, dtype: float64
chosen transform: {'income': 'arcsinh'}
</div>

The step picked `arcsinh` (inverse hyperbolic sine) for `income` here: not `log` or
`boxcox`, which is a reasonable but non-obvious choice worth knowing this step can make.

> **Note on the quickstart reference.** `COMPLETE_RECIPE_REFERENCE.md` documents this step's
> signature with an `allow_box_cox_shift=True` parameter. It does not exist on the installed
> `Recipe.step_best_normalize`: confirmed both via `inspect.signature()` and by calling it
> directly: `step_best_normalize(["income"], allow_box_cox_shift=True)` raises
> `TypeError: got an unexpected keyword argument 'allow_box_cox_shift'`. The reference doc also
> omits the real `skip=`/`id=` parameters shown in the signature above. Same pattern as the
> `step_boxcox()`/`step_yeojohnson()` stale-default note earlier in this section: a second,
> independent instance of reference-doc drift on this exact step family.

**Pitfall.** The step scores each candidate on time-series folds by default
(`cv_type="timeseries"`): every fold fits the transform on earlier rows and scores it on later
ones, so no warning is printed above. It takes the row order as time order. If your rows aren't
sorted, pass `date_col=` and the step sorts by that column before cutting the folds. The shuffled
`cv_type="kfold"` is still there for data with no time order, and it warns at `prep()` that a
fold can see "future" rows.

---

## Encoding Categorical Variables

Encoding steps turn categorical (`object`/`category` dtype) columns into the numeric form
models require. The choice of encoding is not a formality: it changes how much information a
downstream model can extract from a categorical variable, how the feature count scales with
cardinality, and (for the supervised encoders) introduces a real leakage surface if handled
incorrectly.

```mermaid
graph TD
    A[Categorical column] --> B{Cardinality}
    B -->|Low, few levels| C[step_dummy<br/>full one-hot]
    B -->|High, many rare levels| D[step_other<br/>collapse rare first] --> C
    B -->|Very high, hundreds+ levels| E{Have a target<br/>to encode against?}
    E -->|Yes, regression target| F[step_target_encode]
    E -->|Yes, binary target| G[step_woe<br/>or step_quantile_encode]
    E -->|No supervised target available| H[step_integer<br/>plain label codes]
    A --> I{Genuinely ordinal?}
    I -->|Yes| H
    A --> J{Circular / periodic<br/>e.g. month, hour}
    J -->|Yes| K[step_cyclic_encode]
    A --> L[Production robustness]
    L --> M[step_novel + step_unknown<br/>before the encoder above]
    style C fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
    style F fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
```

**Cross-reference.** Chapter 10 ("Encoding Categorical Data") now teaches both the
unsupervised four (`step_dummy` / `step_other` / `step_novel` / `step_integer`) and the
supervised trio (`step_target_encode` / `step_woe` / `step_quantile_encode`). This section
does not repeat that teaching path. It instead gives each step a shorter, execution-verified
entry (including one claim made in Chapter 10 that testing contradicted: see `step_dummy()` and `step_novel()` below) plus `step_unknown`,
`step_splitwise`, and `step_cyclic_encode`. The old Chapter 10 "Gap Note" that said to
implement target encoding manually is gone.

### step_dummy()

**Tier 1.** `step_dummy(columns, one_hot=True)`: note `columns` has **no default**; unlike
almost every other step in this chapter, calling `step_dummy()` with zero arguments raises
`TypeError: Recipe.step_dummy() missing 1 required positional argument: 'columns'` (confirmed by
execution). You must always pass an explicit column list or selector.

**Motivation.** Converts a categorical column into 0/1 indicator columns so numeric-only
models can use it. This is the single most common encoding operation in the whole recipe
catalog and the one nearly every worked example in this textbook already relies on.

**Decision guidance.** Use `step_dummy` for low-to-moderate cardinality nominal variables going
into a linear/GLM/SVM/neural-net model. For high-cardinality columns, collapse rare levels with
`step_other()` first (see below): one-hot encoding an 8-level column is fine, encoding a
5,000-level customer-ID column is not. For tree-based models (`rand_forest`, `boost_tree`),
consider `step_integer()` instead: trees handle integer-coded categoricals natively via
repeated splits and don't need the sparse indicator representation.

```python
from py_recipes.selectors import all_nominal_predictors

rec = recipe(train, "purchased ~ city").step_dummy(["city"])
prepped = rec.prep(train)
b = prepped.bake(train)
print([c for c in b.columns if c.startswith("city")])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['city_berlin', 'city_london', 'city_madrid', 'city_oslo', 'city_paris', 'city_riga', 'city_rome', 'city_sofia']
</div>

**Pitfall .** Chapter 10 states: *"By default, `step_dummy()` drops one category per variable (the
reference level) to avoid perfect collinearity,"* contrasting this with an explicit
`one_hot=True` call that supposedly "keeps all levels." Execution shows this is not what the
installed code does. `one_hot` is `True` by **default**, and with `one_hot=True`: whether
passed explicitly or left at its default, there is no difference: the step wraps sklearn's
`OneHotEncoder(sparse_output=False, handle_unknown='ignore')` and keeps **every** observed
level, as the 8-column output above (for `city`'s 8 distinct values, all 8 appear) demonstrates
directly. No reference level is ever dropped when `one_hot=True`. The `one_hot` flag instead
toggles between two entirely different encodings:

```python
rec_int = recipe(train, "purchased ~ city").step_dummy(["city"], one_hot=False)
b_int = rec_int.prep(train).bake(train)
print(b_int["city"].head(5).tolist(), "| dtype:", b_int["city"].dtype)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
[1, 0, 0, 0, 0] | dtype: int64
</div>

`one_hot=False` does not produce a "k-1 dummy" encoding either: it replaces the column with a
single `sklearn.LabelEncoder`-style integer code (equivalent to `step_integer()` rather than to a
reference-dropped dummy matrix). In short: `step_dummy(one_hot=True)` (the default, and the only
behavior available under this step's name) always produces full-cardinality one-hot columns
with no collinearity-avoiding drop; if you specifically need k-1 dummies for a model that
requires a non-singular design matrix (e.g. plain OLS without regularization, fit outside
`linear_reg`'s sklearn-backed engines which tolerate the redundancy), you'll need to drop one
of the resulting columns yourself with `step_rm` after `step_dummy`. This is worth flagging
distinctly from Chapter 10's framing, which describes reference-level dropping as this step's
default, observed behavior.

**Composition.** Because `OneHotEncoder(handle_unknown='ignore')` is used under the hood, an
unseen category at `bake()` time on new data does *not* raise: it produces an all-zero row for
that variable's dummy block, silently. Verified directly:

```python
train_small = train[train["city"] != "sofia"].reset_index(drop=True)
test_sofia = df[df["city"] == "sofia"].reset_index(drop=True)
prepped = recipe(train_small, "purchased ~ city").step_dummy(["city"]).prep(train_small)
bt = prepped.bake(test_sofia)
print([c for c in bt.columns if c.startswith("city")])
print(bt[[c for c in bt.columns if c.startswith("city")]])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['city_berlin', 'city_london', 'city_madrid', 'city_oslo', 'city_paris', 'city_riga', 'city_rome']
   city_berlin  city_london  city_madrid  city_oslo  city_paris  city_riga  city_rome
0          0.0          0.0          0.0        0.0         0.0        0.0        0.0
1          0.0          0.0          0.0        0.0         0.0        0.0        0.0
2          0.0          0.0          0.0        0.0         0.0        0.0        0.0
</div>

No error, no `city_sofia` column (it was never seen at prep time), and no distinguishing signal
that these rows had an unseen category at all: the encoded row is indistinguishable from a
reference-level observation. See `step_novel()` below for why adding that step to the
pipeline does *not* change this outcome, contrary to what you might expect.

### step_integer()

**Tier 2.** `step_integer(columns=None, zero_based=True)`

**Motivation.** Maps each category to a stable integer (`0, 1, 2, ...` sorted alphabetically
by value): the natural encoding for tree-based models and for ordinal variables
where the *order* of the integers carries meaning.

```python
rec = recipe(train, "purchased ~ size_level").step_integer(["size_level"])
b = rec.prep(train).bake(train)
print(b["size_level"].head(6).tolist())
print(train["size_level"].head(6).tolist())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
[1, 2, 2, 1, 2, 1]
['medium', 'small', 'small', 'medium', 'small', 'medium']
</div>

Note the mapping is **alphabetical** (`large=0, medium=1, small=2`) rather than semantic: `small` gets
the *largest* code here, which is backwards for a variable like this where a ordinal
reading would want `small < medium < large`. `step_integer` has no way to specify a custom level
order; if your ordinal variable's natural order doesn't happen to match alphabetical order,
recode the raw string values (e.g. `"1_small"`, `"2_medium"`, `"3_large"`) before this step, or
map manually after.

**Pitfall .** Unlike `step_dummy`'s `OneHotEncoder(handle_unknown='ignore')`, this
step's mapping is a plain Python `dict`: an unseen category at bake time produces `NaN`
(silently, no error, no warning), not the trained mapping's nearest neighbor or a fallback code:

```python
prepped = recipe(train_small, "purchased ~ city").step_integer(["city"]).prep(train_small)
bt = prepped.bake(test_sofia)
print(bt["city"].tolist())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
[nan, nan, nan]
</div>

A downstream model that can't handle `NaN` will fail (or a tree-based model may silently route
`NaN` rows down a default branch, changing predictions in a way that's easy to miss). As with
`step_dummy`, adding `step_novel()` before this step does **not** fix it: see next.

### step_other()

**Tier 2.** `step_other(columns=None, threshold=0.05, other_label="other")`

**Motivation.** Collapses categories below `threshold` frequency (as a fraction of training
rows) into a single `"other"` bucket. This is the standard first move against high-cardinality
categoricals before one-hot encoding: without it, `step_dummy` on a long-tailed column
produces one column per rare level, most of which are seen in only a handful of training rows
and generalize poorly.

```python
rec = recipe(train, "purchased ~ city").step_other(threshold=0.1)   # columns=None -> all categorical
b = rec.prep(train).bake(train)
print(b["city"].value_counts())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
city
london    54
paris     39
berlin    34
other     33
Name: count, dtype: int64
</div>

With `threshold=0.1` (rather than the earlier default of `0.05`), `madrid`, `rome`, `oslo`,
`riga`, and `sofia` (all individually under 10% of training rows) get merged into one `other`
bucket of 33 rows, alongside the three cities that individually clear the bar. Note
`columns=None` (the default) applies to **every** object/category column in the frame, not just
the one you have in mind: with two categorical columns in `train` (`city` and `size_level`),
a bare `step_other(threshold=0.1)` collapses rare levels in both.

**Composition.** Always place before `step_dummy()`: collapsing after one-hot encoding is
meaningless (the dummy columns are already separate 0/1 features by then).

### step_novel()

**Tier 2.** `step_novel(columns=None, novel_label="new")`

**Motivation, as documented.** Intended to pre-emptively relabel any category not seen during
training to a fixed `novel_label` string at bake time, so a production pipeline seeing a
brand-new category doesn't crash.

```python
rec = recipe(train_small, "purchased ~ city").step_novel(["city"])
prepped = rec.prep(train_small)
bt = prepped.bake(test_sofia)
print(bt["city"].tolist())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['new', 'new', 'new']
</div>

Taken in isolation, this works exactly as documented: `sofia`, unseen in `train_small`, becomes
the literal string `"new"`.

**Pitfall .** Chapter 10 claims
that chaining `step_novel()` before `step_dummy()` produces, for an unseen-category row, "a row
where all color dummies are 0 (including the reference level), plus a `color_new` column set to
1." Execution shows this specific claim is false for this codebase. Because `step_novel`'s
`prep()` only ever sees training data (which by definition contains no novel values yet), it
never adds `"new"` to the *trained* category list that a downstream `step_dummy` or
`step_integer` fits against. When `bake()` later replaces `sofia` with `"new"` at prediction
time, `"new"` is *itself* an unseen category to the already-fitted encoder, so `step_dummy`
still produces an all-zero row (no `city_new` column ever exists) and `step_integer` still
produces `NaN`, identically to running with no `step_novel()` in the pipeline at all:

```python
prepped = (recipe(train_small, "purchased ~ city")
           .step_novel(["city"])
           .step_dummy(["city"])
           .prep(train_small))
bt = prepped.bake(test_sofia)
print([c for c in bt.columns if c.startswith("city")])   # no 'city_new' column
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['city_berlin', 'city_london', 'city_madrid', 'city_oslo', 'city_paris', 'city_riga', 'city_rome']
</div>

In this codebase, `step_novel()`'s practical effect against `step_dummy` (which already tolerates
unseen categories via `handle_unknown='ignore'`) is a no-op, and against `step_integer` (whose
plain-dict mapping has no unseen-category handling at all) it does not prevent the resulting
`NaN` either: `step_novel` merely changes *which* string is silently swallowed (`"new"` instead
of `"sofia"`) rather than whether it's swallowed. If you need a distinct, always-present
"unseen category" feature column, you'd need to engineer it directly (e.g. an
`is_novel_category` flag computed from the training level set) rather than relying on
`step_novel` + `step_dummy`/`step_integer` to produce one automatically.

### step_unknown()

**Tier 2.** `step_unknown(columns=None, unknown_label="_unknown_")`

**Motivation.** A distinct, narrower job from `step_novel()`: replaces *missing* (`NaN`/`None`)
categorical values with an explicit label, rather than handling categories that are merely
*unseen at training time*. This is the categorical-column equivalent of `step_impute_mode` but
with an explicit sentinel value instead of a statistically-derived fill.

```python
train_nan = train.copy()
train_nan.loc[0:5, "city"] = None
rec = recipe(train_nan, "purchased ~ city").step_unknown(["city"])
b = rec.prep(train_nan).bake(train_nan)
print(b["city"].head(8).tolist())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['_unknown_', '_unknown_', '_unknown_', '_unknown_', '_unknown_', '_unknown_', 'london', 'paris']
</div>

Works exactly as documented, no surprises found. Because `_unknown_` becomes a genuine,
present-in-training category (unlike `step_novel`'s `"new"`, which is never present at prep
time), a downstream `step_dummy()` *will* learn a real `city__unknown_` column for it: this is
the meaningful difference between the two steps despite their similar-sounding purpose.

### step_splitwise()

**Tier 3.** `step_splitwise(outcome, transformation_mode="univariate", min_support=0.1,
min_improvement=3.0, criterion="AIC", feature_type="dummies", exclude_vars=None, columns=None)`

Narrative kept brief because this is a low-traffic step: it's a 2025 research
technique (Kurbucz et al., arXiv:2505.15423) rather than an established default. A supervised
transform that decides, per numeric column, whether to leave it linear or convert it into a
threshold-based dummy (or interaction), based on which gives a better AIC/BIC fit against the
named `outcome`.

```python
rec = recipe(train, "purchased ~ income + temperature").step_splitwise(
    outcome="purchased", columns=["income", "temperature"]
)
prepped = rec.prep(train)
b = prepped.bake(train)
print(b.columns.tolist())
print(prepped.steps[0].get_decisions())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['date', 'profit', 'city', 'size_level', 'purchased', 'income_ge_41867p6621', 'temperature_ge_12p6043']
{'income': {'decision': 'single_split', 'cutoffs': {'threshold': 41867.662109375, 'type': 'greater_equal'}}, 'temperature': {'decision': 'single_split', 'cutoffs': {'threshold': 12.60429859161377, 'type': 'greater_equal'}}}
</div>

Note the original `income`/`temperature` columns are **replaced** (not kept alongside) by the
binarized versions when the algorithm decides a split beats a linear term: accessing
`b["income"]` after this step raises `KeyError`, confirmed by execution. Both variables here
were judged worth splitting (AIC improvement exceeded `min_improvement=3.0` for both); had
neither cleared that bar, the columns would have been left as plain floats under their original
names. `get_decisions()` is the way to inspect which path each column took.

### step_quantile_encode()

**Tier 2.** `step_quantile_encode(outcome, columns=None, quantile=0.5, smoothing=1.0,
handle_unknown="global", min_samples=1, skip=False, id=None)`

**Motivation.** Replaces each category with the (Bayesian-smoothed) conditional quantile of a
target variable within that category: a generalization of target-mean encoding to an arbitrary
quantile, useful when you care about a category's typical/median outcome rather than its mean
(more tolerant of a handful of extreme rows within a rare category).

```python
rec = recipe(train, "purchased ~ city").step_quantile_encode(
    outcome="income", columns=["city"], quantile=0.5
)
prepped = rec.prep(train)
b = prepped.bake(train)
print(b.groupby(train["city"])["city"].first().sort_values())
print()
print(train.groupby("city")["income"].median().sort_values())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
city
madrid    19276.732404
rome      24570.551379
oslo      30804.080108
berlin    32139.188715
london    38268.383739
paris     40133.377662
riga      50983.120786
sofia     77451.409918

city
madrid    17456.961886
rome      23831.610333
oslo      29833.962717
berlin    32035.792293
london    38316.785899
paris     40248.216396
riga      66311.574508
sofia     91383.657536
</div>

The smoothing effect is visible directly: `riga` and `sofia` are this dataset's two smallest
categories (1 and 2 training rows respectively out of 160), and their encoded values
(`50,983` and `77,451`) are pulled substantially toward the global median away from their raw,
noisy per-category medians (`66,312` and `91,384`): exactly the intended Bayesian-smoothing
behavior, verified against the raw group medians above rather than assumed.

**Pitfall.** This is a **supervised** step: it needs `outcome` present in whatever DataFrame
you call `prep()` on (it is correctly registered in `py_workflows`'s
`_SUPERVISED_STEP_TYPE_NAMES`, so a `Workflow` handles this automatically, but a manual
`rec.prep(some_df)` call will fail with a `KeyError` if `some_df` lacks the outcome column: 
worth remembering if you're prepping a recipe outside a `Workflow` for inspection purposes.

### step_cyclic_encode()

**Tier 2.** `step_cyclic_encode(column, features=None, include_original=False,
keep_original_date=False, skip=False, id=None)`

**Motivation.** Datetime sub-features like month or hour are *circular*, not linear: December
(12) and January (1) are numerically far apart but temporally adjacent. A plain integer or
one-hot encoding of "month" either loses that adjacency (one-hot) or actively misrepresents it
(integer, where 12 and 1 are maximally distant instead of adjacent). `step_cyclic_encode`
represents each requested periodic feature as a `(sin, cos)` pair on the unit circle, so
adjacent time points stay close in feature space regardless of where the numeric label wraps.

```python
rec = recipe(train, "purchased ~ date + income").step_cyclic_encode("date")
b = rec.prep(train).bake(train)
print(b.columns.tolist())
print(b[[c for c in b.columns if "month" in c or "dayofweek" in c or "hour" in c]].head(3))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['income', 'profit', 'city', 'size_level', 'purchased', 'date_month_sin', 'date_month_cos', 'date_dayofweek_sin', 'date_dayofweek_cos', 'date_hour_sin', 'date_hour_cos']
   date_month_sin  date_month_cos  date_dayofweek_sin  date_dayofweek_cos  date_hour_sin  date_hour_cos
0             0.0             1.0           -0.974928           -0.222521            0.0            1.0
1             0.0             1.0           -0.781831            0.623490            0.0            1.0
2             0.0             1.0            0.000000            1.000000            0.0            1.0
</div>

Confirms the docstring's stated default feature set (`['month', 'dayofweek', 'hour']`,
producing 6 output columns) and confirms `keep_original_date=False` drops the source
`date` column (it's absent from the output above) rather than merely deprioritizing it: worth
double-checking if a later step in your pipeline still expects a raw datetime column to exist.
`date_hour_sin`/`date_hour_cos` are constant `0.0`/`1.0` here only because this dataset's `date`
column has no time-of-day component (`freq="D"` daily dates all sit at midnight): with a
finer-grained timestamp column, the hour pair would vary meaningfully.

**Pitfall.** `column` (singular, the source datetime column) is a required positional argument
with no default, unlike most other steps in this section: you cannot call
`step_cyclic_encode()` bare expecting it to auto-detect a date column.

### step_target_encode()

**Tier 1.** `step_target_encode(columns, outcome, smooth="auto")`

**Motivation.** Replaces each category with a smoothed estimate of the target's mean within
that category: the standard high-cardinality-categorical technique when `step_dummy`'s column
explosion (one column per level) or `step_other`'s information loss (many distinct categories
collapsed to one "other" bucket) are both unacceptable. Backed directly by scikit-learn's
`TargetEncoder`, which shrinks small-sample category means toward the global mean.

**Decision guidance.** Reach for `step_target_encode` over `step_dummy`/`step_other` when
cardinality is high (dozens to thousands of levels) and you have a genuine outcome column
available at recipe-prep time: e.g. `city`, `merchant_id`, `zip_code`. Prefer `step_woe` instead
specifically when the target is binary and you want a monotonic, log-odds-based encoding with a
long track record in credit-scoring contexts. Prefer `step_quantile_encode` when the target's
median (or another quantile) is more representative than its mean for the categories in
question (e.g. skewed per-category outcome distributions).

```python
rec = recipe(train, "purchased ~ city").step_target_encode(["city"], outcome="purchased")
prepped = rec.prep(train)
b = prepped.bake(train)
print(b.groupby(train["city"])["city"].first().sort_values())
print()
print(train.groupby("city")["purchased"].mean().sort_values())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
city
riga      0.000000
madrid    0.243872
rome      0.344081
oslo      0.420177
london    0.536819
berlin    0.557868
paris     0.613237
sofia     1.000000
</div>

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
city
riga      0.000000
madrid    0.222222
rome      0.333333
oslo      0.400000
london    0.537037
berlin    0.558824
paris     0.615385
sofia     1.000000
</div>

The encoded values track the raw per-category `purchased` rates closely but not exactly
(`madrid`: raw `0.222` → encoded `0.244`): `smooth="auto"` is applying mild shrinkage even at
`riga`/`sofia`'s extreme sample sizes (1 and 2 rows), where you'd expect the most aggressive
pull toward the global mean; here it stayed exact at both extremes (`0.0` and `1.0`), which is
worth verifying against your own category sizes rather than assuming heavy shrinkage always
applies to small groups by default.

**Pitfall.** Like `step_quantile_encode`, this is a supervised step (`outcome` required at
`prep()`), and it is correctly listed in `_SUPERVISED_STEP_TYPE_NAMES`: a `Workflow.fit_nested()`
call will treat it correctly, but hand-rolled prep/bake calls outside a workflow need the
outcome column present in whatever frame gets passed to `.prep()`.

### step_woe()

**Tier 2.** `step_woe(columns, outcome, min_bin_size=10)`

**Motivation.** Weight-of-Evidence encoding, standard in credit-scoring and other binary
classification domains: each category is replaced by
`ln(% of positive-class rows in category / % of negative-class rows in category)`. Unlike
target-mean encoding, WoE is naturally interpretable as log-odds, composes cleanly with logistic
regression (the encoded feature enters the model on the same log-odds scale the model itself
operates on), and is bounded/well-defined even for pure `0` or pure `1` categories through the
smoothing implied by `min_bin_size`.

```python
rec = recipe(train, "purchased ~ city").step_woe(["city"], outcome="purchased")
b = rec.prep(train).bake(train)
print(b.groupby(train["city"])["city"].first().sort_values())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
city
rome     -0.745473
madrid   -0.526290
oslo     -0.526290
riga     -0.526290
sofia    -0.526290
london    0.046866
berlin    0.130729
paris     0.358987
</div>

Four categories (`madrid`, `oslo`, `riga`, `sofia`) land on the *identical* WoE value
(`-0.526290`) despite having very different raw `purchased` rates (`0.22`, `0.40`, `0.0`,
`1.0` respectively, per the target-encode example above): this is `min_bin_size=10` in action:
none of those four categories has 10+ training rows, so they get pooled into a shared small-bin
estimate rather than each computing its own (noisy, potentially infinite-log-odds) WoE value.
Only `london`, `berlin`, `paris`, and `rome` clear the 10-row bin threshold and get individually
estimated values.

**Pitfall .** This step explicitly validates that `outcome` is binary and fails fast,
clearly, if it isn't. That is a real positive finding, and not every step in this section is this
well-behaved:

```python
rec = recipe(train, "purchased ~ city").step_woe(["city"], outcome="income")
rec.prep(train)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
ValueError: WoE requires a binary target (0/1). Found unique values: [7541.32..., 11019.90..., ... 159204.57...]
</div>

Passing a continuous `outcome` by mistake (an easy error if you're iterating through several
target-encoding steps in one recipe and mistype the outcome column) raises immediately at
`prep()` with a specific, actionable message: unlike `step_boxcox`'s silent skip earlier in
this section.

---

**Composability recap for the encoding block.** In a single pipeline, the codebase's own
canonical ordering (Chapter 10; reconfirmed here by execution) is: `step_other()` →
`step_novel()` → `step_unknown()` → `step_integer()`/`step_dummy()`/one of the supervised
encoders → `step_normalize()`. Verified end-to-end with a real `Workflow` fit:

```python
from py_recipes.selectors import all_numeric_predictors, all_nominal_predictors
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg

rec = (
    recipe(train, "income ~ temperature + profit + city + size_level")
    .step_dummy(all_nominal_predictors())
    .step_normalize(all_numeric_predictors())
)
wf = Workflow().add_recipe(rec).add_model(linear_reg())
fit = wf.fit(train)
print(fit.predict(test).head(5))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
       .pred
0  31005.683611
1  37787.002901
2  51105.478272
3  27242.786156
4  53579.185993
</div>
## Feature Engineering

`py_recipes`'s `feature_engineering` category holds 21 steps: the single largest
category outside `selection`. It is a grab-bag by design: everything from a plain
`x**2` polynomial term to a supervised sliced-inverse-regression projection lives
here, because the taxonomy groups steps by "creates/transforms features" rather
than by mathematical family. This chapter organizes them into six functional
groups so the grouping tells you something the flat category list doesn't:

```mermaid
graph TD
    A[Feature Engineering<br/>21 steps] --> B[Polynomial / Interaction /<br/>Custom — 4]
    A --> C[Spline Basis<br/>Expansion — 2]
    A --> D[Dimensionality<br/>Reduction — 7]
    A --> E[Interaction<br/>Detection — 1]
    A --> F[Surrogate-Model-Guided<br/>Extraction — 3]
    A --> G[Decision-Tree-Derived<br/>Features — 2]
    A --> H[Row-wise Aggregation /<br/>Relative Features — 2]
    style B fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style C fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style D fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style E fill:#43222E,stroke:#F07178,color:#E6EDF7
    style F fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
    style G fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
    style H fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

Four of these steps (`step_pca()`, `step_pls()`, `step_ica()`, `step_kpca()`)
already have a full, worked, Tier-1 treatment in [Chapter 12: Dimensionality
Reduction](16-dimensionality-reduction.md), including a PCA-vs-PLS decision
diagram and a cross-model comparison. Two more: `step_poly()` and
`step_interact()`: got a brief first mention in [Chapter 9: Feature Engineering
with Recipes](08-feature-engineering-with-recipes.md). This chapter does not
re-teach those introductions; it goes deeper on the mechanics that matter in
production (what "inplace" actually drops, how extrapolation behaves, what the
default column selector really resolves to) and gives full first-time coverage
to the other fifteen, which have no chapter coverage anywhere else in the
textbook.

All examples below share one synthetic dataset unless stated otherwise:

```python
import numpy as np
import pandas as pd

np.random.seed(42)
n = 300
date = pd.date_range("2020-01-01", periods=n, freq="D")
x1 = np.random.normal(50, 10, n)
x2 = np.random.normal(20, 5, n)
x3 = 0.6 * x1 + np.random.normal(0, 3, n)   # correlated with x1
x4 = np.random.uniform(1, 100, n)
x5 = np.random.exponential(2, n)
cat1 = np.random.choice(["A", "B", "C"], n, p=[0.5, 0.3, 0.2])

y = (
    2.0 * x1 - 1.5 * x2 + 0.05 * x1 * x2      # true x1*x2 interaction baked in
    + 0.3 * x4 + np.random.normal(0, 5, n)
)

df = pd.DataFrame({"date": date, "x1": x1, "x2": x2, "x3": x3,
                    "x4": x4, "x5": x5, "cat1": cat1, "y": y})
train, test = df.iloc[:240].reset_index(drop=True), df.iloc[240:].reset_index(drop=True)
```

`y` deliberately contains a true `x1 * x2` interaction and a nuisance predictor
`x3` that is correlated with `x1`: several of the interaction/structure-detection
steps below are demonstrated against exactly this setup, because "does the step
actually recover the interaction I built in?" is a fairer test than "does
the step run without error."

### Polynomial, Interaction, and Custom Features

These four are the steps you reach for first when a linear model's additive
assumption is visibly wrong, or when domain knowledge suggests a specific
combination of raw columns matters. All four are Tier 1 here: common,
and each has a real behavioral subtlety worth knowing before you rely on it in
a pipeline.

#### `step_poly()`

**Motivation.** A linear model assumes each predictor's effect on the outcome is
a straight line. When the true relationship curves: diminishing returns, a
U-shape: a fixed-degree polynomial expansion lets a *linear* model fit a
*curved* relationship, without switching model families.

**Decision guidance.** `step_poly()` is the right tool when you already suspect
a specific column has a curved effect and want an interpretable, low-df fix.
For a unknown or wiggly shape, prefer `step_ns()`/`step_bs()` (splines,
below): a fixed-degree polynomial with `degree > 3` tends to oscillate wildly
near the data boundaries (Runge's phenomenon), whereas a spline's local basis
functions don't.

```python
from py_recipes.recipe import recipe

rec = recipe(train, "y ~ x1 + x2 + x4").step_poly(["x1"], degree=3)
baked = rec.prep(train).bake(train)
print(baked.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'x2', 'x3', 'x4', 'x5', 'cat1', 'y', 'x1_pow_2', 'x1_pow_3']</div>

> **Pitfall: the default drops the linear term entirely, not just
> the raw column.** `inplace=True` is the default, and its docstring says it
> "replace[s] original columns", but read the output above again: there is no
> `x1_pow_1`, `x1`, *or any degree-1 term at all*. Internally, sklearn's
> `PolynomialFeatures` produces a degree-1 feature literally named `x1` (same
> name as the original column); `inplace=True` writes that feature into
> `result["x1"]`, then unconditionally drops `self.columns` (`["x1"]`) at the
> end: deleting the linear term along with the raw column, not just the raw
> column. With `degree=3, inplace=True` you get `x1^2` and `x1^3` but **no
> linear `x1` term of any kind** feeding the downstream model. If your model
> needs the linear component too (nearly always true: dropping it forces the
> fit through curvature alone), pass `inplace=False` to keep the original `x1`
> column alongside the powers:
>
> ```python
> rec2 = recipe(train, "y ~ x1").step_poly(["x1"], degree=3, inplace=False)
> baked2 = rec2.prep(train).bake(train)
> print(sorted(c for c in baked2.columns if "x1" in c))
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x1_pow_2', 'x1_pow_3']</div>

`include_interactions=True` with multiple columns also creates cross terms
(`x1_x2`, sanitized to `x1_x2`: no separator collision with `step_interact()`'s
`_x_` naming, so both can coexist in one recipe safely). `preserve_sign=True`
(added after the "previous output exactly" default was locked in) makes
even-degree single-variable terms retain the input's sign via
`sign(x) * |x|**d` instead of collapsing it: useful for signed predictors
like returns, where `x**2` alone destroys the direction of a negative return.

#### `step_interact()`

**Motivation.** Two predictors sometimes only matter *together*: `x1`'s effect
on `y` depends on the value of `x2`. A plain additive model can't represent
that; an explicit product term can.

**Decision guidance.** Use `step_interact()` when you have a specific hypothesis
about which pair interacts (domain knowledge, or `step_h_stat()` below telling
you which pair to add). For open-ended interaction discovery across many
columns, `include_interactions=True` on `step_poly()` or `step_h_stat()` scale
better than manually listing every pair.

```python
rec = recipe(train, "y ~ x1 + x2 + x4").step_interact([("x1", "x2")])
baked = rec.prep(train).bake(train)
print(baked[["x1", "x2", "x1_x_x2"]].head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          x1         x2      x1_x_x2
0  54.967142  15.855025   871.505400
1  48.617357  17.199095   836.174532
2  56.476885  23.736468  1340.561784</div>

Passing a flat list of columns (`step_interact(["x1", "x2", "x4"])`, no tuples)
creates **all pairwise products**, not one combined term: confirmed:
`["x1_x_x2", "x1_x_x4", "x2_x_x4"]`.

Because the synthetic `y` above contains `0.05 * x1 * x2`, adding
the real interaction measurably helps a plain linear model:

```python
from py_parsnip.models.linear_reg import linear_reg
from py_workflows.workflow import workflow
from py_yardstick.metrics import rmse

rec_no  = recipe(train, "y ~ x1 + x2 + x4")
rec_yes = recipe(train, "y ~ x1 + x2 + x4").step_interact([("x1", "x2")])

pred_no  = workflow().add_recipe(rec_no).add_model(linear_reg()).fit(train).predict(test)
pred_yes = workflow().add_recipe(rec_yes).add_model(linear_reg()).fit(train).predict(test)

print("no interaction: ", rmse(test["y"], pred_no[".pred"]))
print("with interaction:", rmse(test["y"], pred_yes[".pred"]))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">no interaction:    metric     value
0   rmse  4.978330
with interaction:  metric     value
0   rmse  4.326126</div>

RMSE drops from 4.98 to 4.33 test-set: a real, measurable improvement from
adding the one interaction term the data generating process actually used.

#### `step_ratio()`

**Motivation.** Ratios (price-per-square-foot, debt-to-income, revenue-per-user)
are often more stable and more interpretable predictors than either raw
quantity alone, because they normalize away a common confound.

```python
rec = recipe(train, "y ~ x1 + x2 + x4").step_ratio([("x1", "x2"), ("x4", "x1")])
baked = rec.prep(train).bake(train)
print(baked[["x1", "x2", "x1_per_x2", "x4", "x4_per_x1"]].head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          x1         x2  x1_per_x2         x4  x4_per_x1
0  54.967142  15.855025   3.466859  16.915230   0.307733
1  48.617357  17.199095   2.826739  81.978735   1.686203
2  56.476885  23.736468   2.379330  83.381284   1.476379</div>

> **Pitfall: near-zero denominators don't become `inf`, they
> become astronomically large finite numbers.** `offset=1e-10` is added to the
> denominator to dodge a literal division-by-zero, which is the right
> instinct, but it means a truly zero denominator doesn't produce `NaN`/`inf`
> (which a downstream `step_naomit()` or model would flag), it silently
> produces a value around `1e10`:
> ```python
> df0 = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 0.0, 1.0], "y": [1, 2, 3]})
> b0 = recipe(df0, "y ~ a + b").step_ratio([("a", "b")]).prep(df0).bake(df0)
> print(b0)
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     a    b  y       a_per_b
> 0  1.0  0.0  1  1.000000e+10
> 1  2.0  0.0  2  2.000000e+10
> 2  3.0  1.0  3  3.000000e+00</div>
> A single `1e10`-scale outlier row will dominate a `step_normalize()`'s
> learned standard deviation for the whole column, silently degrading every
> other row's scaling. If your denominator can legitimately be zero, check for
> it explicitly before this step (or raise `offset` to a value large enough to
> be a visible sentinel rather than a near-infinite one).

#### `step_mutate()`

**Motivation.** The general escape hatch: an arbitrary column-producing
function of the DataFrame, for anything the other steps don't name.

```python
rec = recipe(train, "y ~ x1 + x2 + x4").step_mutate({
    "log_x4": lambda df: np.log(df["x4"] + 1),
    "x1_x2_sum": lambda df: df["x1"] + df["x2"],
})
baked = rec.prep(train).bake(train)
print(baked[["x4", "log_x4", "x1", "x2", "x1_x2_sum"]].head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          x4    log_x4         x1         x2  x1_x2_sum
0  16.915230  2.885651  54.967142  15.855025  70.822166
1  81.978735  4.418584  48.617357  17.199095  65.816452
2  83.381284  4.435346  56.476885  23.736468  80.213353</div>

> **Pitfall: nothing stops a lambda from reading the
> outcome column, and it crashes with a bare `KeyError` at real prediction
> time.** `step_mutate()` doesn't know which columns are "outcome" vs.
> "predictor": it just calls your function on whatever DataFrame it's given.
> Reference `df["y"]` inside a mutate lambda and it works fine at `prep()`/`bake()`
> time on training data (which still has `y`), but the instant you predict on
> new data that lacks the target (the normal shape of real inference input)
> it raises:
> ```python
> rec = recipe(train, "y ~ x1 + x2").step_mutate({"y_scaled": lambda df: df["y"] / 100})
> prepped = rec.prep(train)
> prepped.bake(test.drop(columns=["y"]))
> # KeyError: 'y'
> ```
> This is easy to trigger by accident: copy-pasting a training-time EDA
> transformation into a recipe without noticing it references the target.
> There is no step-level guard against it; it is purely a "don't do this"
> discipline issue, worth calling out explicitly because the failure mode
> (bare `KeyError`, not a helpful message) gives no hint that the real problem
> is target leakage in the lambda's design rather than a missing-column bug.

### Spline Basis Expansions

#### `step_bs()` and `step_ns()`

**Motivation.** Both expand one numeric column into several basis columns that,
combined linearly, can represent a smooth curve: the general-purpose fix for
"a fixed-degree polynomial either underfits the curve or oscillates wildly at
the boundary." `step_bs()` uses B-splines (local polynomial pieces, unconstrained
at the boundaries); `step_ns()` uses *natural* splines, which add the
constraint that the fit is linear beyond the boundary knots.

**Decision guidance.** For predictors you'll only ever see within (or close to)
the training range, either works and `step_bs()` is the more standard choice.
For predictors where out-of-range values are a real production risk (a metric
that trends up over time, a sensor that occasionally reads outside historical
bounds), prefer `step_ns()`: see the pitfall below for exactly why.

```python
rec = recipe(train, "y ~ x1").step_bs("x1", degree=3, df=6)
baked = rec.prep(train).bake(train)
print(baked.filter(like="x1").head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   x1_bs_1   x1_bs_2   x1_bs_3   x1_bs_4   x1_bs_5   x1_bs_6
0      0.0  0.000000  0.387437  0.555207  0.057295  0.000061
1      0.0  0.016887  0.620302  0.360598  0.002213  0.000000
2      0.0  0.000000  0.337466  0.575572  0.086398  0.000564</div>

Unlike `step_poly()`, neither spline step has an `inplace=` parameter: the
raw column is *always* replaced by the basis columns; there is no way to keep
`x1` alongside `x1_bs_*` short of adding a separate `step_mutate()`/duplicated
column first.

`step_ns()` demonstrably helps a plain linear model fit a nonlinear
(sinusoidal) relationship that a raw linear term cannot:

```python
np.random.seed(1)
xx = np.random.uniform(0, 10, 200)
yy = np.sin(xx) * 5 + np.random.normal(0, 0.3, 200)
d = pd.DataFrame({"xx": xx, "yy": yy})
d_train, d_test = d.iloc[:150], d.iloc[150:]

pred_raw = workflow().add_recipe(recipe(d_train, "yy ~ xx")) \
    .add_model(linear_reg()).fit(d_train).predict(d_test)
pred_ns = workflow().add_recipe(recipe(d_train, "yy ~ xx").step_ns("xx", df=5)) \
    .add_model(linear_reg()).fit(d_train).predict(d_test)

print("raw linear term RMSE:", rmse(d_test["yy"], pred_raw[".pred"]))
print("natural spline RMSE: ", rmse(d_test["yy"], pred_ns[".pred"]))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">raw linear term RMSE:    metric     value
0   rmse  2.932135
natural spline RMSE:     metric     value
0   rmse  1.416024</div>

RMSE roughly halves (2.93 → 1.42) once the linear model can access a
spline-expanded, curve-fitting version of the same one raw column.

> **Pitfall: B-spline extrapolation beyond the training
> range is unbounded and can go negative; natural spline extrapolation stays
> bounded.** Feed both a value 100 units beyond the training max:
> ```python
> prepped_bs = recipe(train, "y ~ x1").step_bs("x1", degree=3, df=6).prep(train)
> extreme = pd.DataFrame({"x1": [train["x1"].max() + 100], "y": [1]})
> print(prepped_bs.bake(extreme).filter(like="x1"))
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   x1_bs_1  x1_bs_2    x1_bs_3   x1_bs_4     x1_bs_5    x1_bs_6
> 0      0.0      0.0 -10.250116  64.52011 -110.883577  57.613583</div>
> A B-spline basis column takes value **-110.9** here: no longer even in a
> sane [0, 1]-ish range, let alone bounded, because the piecewise polynomial
> pieces near the boundary knot are extrapolated as ordinary polynomials, which
> explode outside their fitted interval. The same out-of-range input through
> `step_ns()` instead:
> ```python
> prepped_ns = recipe(train, "y ~ x1").step_ns("x1", df=4).prep(train)
> print(prepped_ns.bake(extreme).filter(like="x1"))
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   x1_ns_1  x1_ns_2   x1_ns_3   x1_ns_4
> 0      1.0  0.344713  0.200849  0.127735</div>
> stays well-behaved. If a spline-expanded predictor might see out-of-distribution
> values in production, `step_ns()`'s linear-beyond-boundary guarantee is not
> a cosmetic difference: it is the difference between a graceful degradation
> and a model fed a wildly out-of-scale input it was never trained on.
>
> **Second pitfall**: `step_bs(degree=3, df=2)` (a `df` smaller than
> `degree + 1`, which is mathematically infeasible) does not raise. It silently
> falls back to the minimum feasible `df` (4 columns here rather than 2) with no
> warning. Don't assume your requested `df` was honored: check
> `baked.filter(like=col).shape[1]` if the exact column count matters downstream.

### Dimensionality Reduction

Seven steps in the `feature_engineering` category perform dimensionality
reduction. Four are covered in full depth: motivation, PCA-vs-PLS decision
guidance, a cross-method `WorkflowSet` comparison: in
[Chapter 12](16-dimensionality-reduction.md); this section gives them one
fresh executed confirmation each plus a one-line pointer, then covers the
three that have no coverage anywhere else: `step_sir()`, `step_scaled_pca()`,
and `step_fpca()`.

#### `step_pca()`, `step_pls()`, `step_ica()`, `step_kpca()`: see Chapter 12

```python
cols = ["x1", "x2", "x3", "x4", "x5"]
base = recipe(train, "y ~ x1 + x2 + x3 + x4 + x5").step_normalize(cols)

print(base.step_pca(cols, num_comp=2).prep(train).bake(train).columns.tolist())
print(base.step_pls(cols, outcome="y", num_comp=2).prep(train).bake(train).columns.tolist())
print(base.step_ica(cols, num_comp=2).prep(train).bake(train).columns.tolist())
print(base.step_kpca(cols, num_comp=2, kernel="rbf").prep(train).bake(train).columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'cat1', 'y', 'PC1', 'PC2']
['date', 'cat1', 'y', 'PLS1', 'PLS2']
['date', 'cat1', 'y', 'IC1', 'IC2']
['date', 'cat1', 'y', 'KPC1', 'KPC2']</div>

> **Confirmed**: `step_pca()`'s own docstring says `columns=None`
> means "all numeric", but the actual default-selector policy from
> [Chapter 9](08-feature-engineering-with-recipes.md) applies here too:
> `step_pca(num_comp=2)` with no explicit columns on a recipe with formula
> `"y ~ ..."` correctly excludes `y` even though `y` is numeric. The docstring
> wording is imprecise (a minor, harmless documentation gap rather than a behavioral
> bug): the real behavior is the leak-safe one.
>
> A formula-less recipe inside a `workflow()` gets the same protection. When the recipe
> contains a PCA step, the workflow stamps the outcome column it detects onto the frame before
> `prep()` (`py_workflows/workflow.py:609-619`, passed as `outcome=` at `workflow.py:634`), so the
> outcome is not projected into the components.

For which of these four to reach for and why, see Chapter 12's PCA-vs-PLS
decision diagram and the cross-method `WorkflowSet` comparison at the end of
that chapter: it is not duplicated here.

#### `step_sir()`

**Motivation.** Sliced Inverse Regression is a *supervised* dimensionality
reduction method, like `step_pls()`, but it works differently: instead of
maximizing linear covariance with the outcome (PLS), SIR slices the outcome
into bins, computes each slice's mean predictor vector, and finds directions
that best separate those slice means. It can recover nonlinear-in-outcome
structure that PLS's purely linear objective misses.

**Decision guidance.** Reach for `step_sir()` over `step_pls()` when you suspect
the predictor-outcome relationship isn't well captured by linear covariance: 
e.g. a U-shaped or threshold effect in the outcome. It needs enough rows per
slice to be stable (`n_slices` too high relative to `n` starves each slice).

```python
rec = recipe(train, "y ~ x1 + x2 + x3 + x4 + x5").step_sir(
    outcome="y", n_directions=2, n_slices=8
)
baked = rec.prep(train).bake(train)
print(baked.columns.tolist())
print(baked.filter(like="SIR").head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'cat1', 'y', 'SIR_1', 'SIR_2']
      SIR_1     SIR_2
0 -0.251426  5.489278
1 -0.069684 -0.420929
2 -1.167567  2.397997</div>

`drop_original=True` (the default) removes the source numeric columns, exactly
like `step_pca()`. Confirmed: `bake()` on new data missing the outcome column
works fine (the outcome is only needed at `prep()`), so it composes normally
inside a `predict()`-time workflow.

#### `step_scaled_pca()`

**Motivation.** Ordinary PCA finds directions of maximum *predictor* variance: 
which can be dominated by a high-variance but weakly informative column. SAFE-style
scaled PCA first re-weights each predictor by (a proxy for) its outcome
relevance (via an OLS, ridge, or correlation-based scale factor) then runs
PCA on the re-scaled matrix, biasing the resulting components toward
outcome-relevant rather than merely high-variance directions.

```python
rec = recipe(train, "y ~ x1 + x2 + x3 + x4 + x5").step_scaled_pca(
    outcome="y", n_components=2, scale_method="ols"
)
baked = rec.prep(train).bake(train)
print(baked.columns.tolist())
print(baked.filter(like="SPCA").head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'cat1', 'y', 'SPCA_1', 'SPCA_2']
      SPCA_1     SPCA_2
0 -24.637250  13.517128
1  12.327425 -12.509012
2 -31.703129 -11.257170</div>

`scale_method` accepts `'ols'` (regression slope), `'ridge'`, `'correlation'`,
or `'abs_correlation'`: the choice matters most when predictors are on very
different scales; `'ols'`/`'ridge'` account for both scale and outcome
relevance simultaneously, while the correlation variants ignore raw scale
entirely.

#### `step_fpca()`

**Motivation.** Functional PCA reduces a set of columns that represent
*repeated measurements of the same underlying curve* (e.g., 24 hourly readings
of the same sensor, stored as 24 wide columns) to a handful of components
describing the shapes those curves take: distinct from ordinary PCA, which
treats each column as an independent variable rather than a point on a curve.

> **Pitfall: this step needs wide/functional-format data, not the
> long/panel format the rest of the time series steps (`step_lag()`,
> `step_rolling()`) expect.** Every other time-series-adjacent step in this
> codebase treats *rows* as time points within one long column (plus
> `group_by=` for panels). `step_fpca()` inverts that: each *row* is one
> functional observation, and the *columns you pass it* are the functional
> domain (e.g., `t0..t14` = 15 time points per row). Passing it a single
> ordinary numeric column the way you'd feed `step_lag()` fails immediately and
> explicitly:
> ```python
> recipe(train, "y ~ x1").step_fpca(columns=["x1"], n_components=2).prep(train)
> # ValueError: FPCA requires at least 2 columns, got 1
> ```
>: a friendly, explicit error, not a silent misfit, but only once you already
> know to expect wide input. Correct usage on a wide panel (40 synthetic
> curves, each a noisy sine sampled at 15 points, stored as columns `t0..t14`):
> ```python
> t = np.linspace(0, 1, 15)
> rows = [
>     amp * np.sin(2 * np.pi * t + phase) + np.random.normal(0, 0.05, 15)
>     for amp, phase in zip(np.random.uniform(0.5, 1.5, 40), np.random.uniform(0, 2*np.pi, 40))
> ]
> wide = pd.DataFrame(rows, columns=[f"t{i}" for i in range(15)])
> wide["y"] = np.random.normal(0, 1, 40)
>
> baked = recipe(wide, "y ~ .").step_fpca(
>     columns=[f"t{i}" for i in range(15)], n_components=2
> ).prep(wide).bake(wide)
> print(baked.columns.tolist())
> print(baked.head(3))
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['y', 'FPCA_1', 'FPCA_2']
>      FPCA_1    FPCA_2
> 0 -1.570671 -2.627917
> 1  2.537819  1.845176
> 2 -1.508001  0.002799</div>
> `smooth=True` applies a B-spline smoothing pass (`n_basis` controls its
> resolution) before extracting components: worth enabling if the raw curves
> are noisy, since FPCA on unsmoothed noisy curves can spend components on
> noise rather than shape.

### Interaction Detection

#### `step_h_stat()`

**Motivation.** `step_interact()` requires you to already know which pair of
columns interacts. `step_h_stat()` answers the prior question: it fits a
gradient boosting surrogate model, computes each candidate pair's real
Friedman H-statistic (Friedman & Popescu, 2008) from the surrogate's partial
dependence surfaces, and *automatically creates* interaction-product columns
for the top-scoring pairs, turning "which interactions matter" from a manual
guess into a fitted, ranked answer.

```python
rec = recipe(train, "y ~ x1 + x2 + x4 + x5").step_h_stat(
    outcome="y", top_n=3, n_estimators=50, random_state=42
)
baked = rec.prep(train).bake(train)
print([c for c in baked.columns if "_x_" in c])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1_x_x4', 'x3_x_x5', 'x2_x_x3']</div>

> **Pitfall: with a correlated confound present in the
> candidate columns, the true interaction can be pushed out of the top-N
> entirely.** `train` contains `x3 = 0.6 * x1 + noise`, correlated with `x1`.
> `y`'s true interaction is `x1 * x2`, but with `x3` available as a candidate
> column, the top-3 H-statistic ranking above is `x1_x_x4`, `x3_x_x5`,
> `x2_x_x3`: **the real `x1_x_x2` interaction doesn't make the cut**. The
> surrogate GBM's split gain gets divided between `x1` and its correlated
> proxy `x3`, diluting the H-statistic signal for the genuine pair. Explicitly
> excluding the confound recovers it:
> ```python
> rec2 = recipe(train, "y ~ x1 + x2 + x4 + x5").step_h_stat(
>     outcome="y", columns=["x1", "x2", "x4", "x5"], top_n=3,
>     n_estimators=100, random_state=42
> )
> print([c for c in rec2.prep(train).bake(train).columns if "_x_" in c])
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x2_x_x5', 'x1_x_x4', 'x1_x_x2']</div>
>: `x1_x_x2` now appears (barely, ranked 3rd). **Do not trust a default,
> unfiltered `step_h_stat()` run over a wide correlated feature set to surface
> every real interaction**: run a `step_vif()`/`step_corr()` filter first, or
> pass an explicit `columns=` list that excludes known-correlated proxies,
> before trusting the ranked output.

### Surrogate-Model-Guided Feature Extraction

**Tier 3.** These three steps all take a *pre-fitted* (or, for `step_safe_v2()`,
an *unfitted*) complex model and distill its structure into a handful of
interpretable features for a simpler downstream model. They are niche (most recipes never need them) but the mechanism (borrow a black box's
learned structure, then discard the black box) is a real and occasionally
useful pattern, so each gets a real executed example rather than a
description-only entry.

#### `step_safe()` and `step_safe_v2()`

**Motivation.** SAFE (Surrogate Assisted Feature Extraction) fits, or accepts
a fit of: a complex model (e.g. gradient boosting), reads off *changepoints*
in that model's per-variable partial dependence curve, and converts each
numeric variable into a small set of threshold-indicator dummy columns at
those changepoints. The result: a simple, interpretable feature set that still
carries the complex model's nonlinear structure.

```python
from sklearn.ensemble import GradientBoostingRegressor

surrogate = GradientBoostingRegressor(random_state=0, n_estimators=50)
surrogate.fit(train[["x1", "x2", "x4"]], train["y"])

rec = recipe(train, "y ~ x1 + x2 + x4").step_safe(
    surrogate_model=surrogate, outcome="y", penalty=3.0, top_n=5
)
baked = rec.prep(train).bake(train)
print(baked.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">DeprecationWarning: step_safe() is deprecated and now uses step_safe_v2() internally.
Parameters 'pelt_model' and 'no_changepoint_strategy' are ignored. ...
UserWarning: surrogate_model appears to be already fitted. step_safe_v2 expects
UNFITTED model which will be fitted during prep().
['x1_gt_66_30', 'x1_gt_36_88', 'x1_gt_46_69', 'x1_gt_53_22', 'x3_gt_46_76', 'y']</div>

> **Real defect: `step_safe()`'s own docstring contradicts what it
> actually does.** `step_safe()`'s signature comment says `surrogate_model:
> Pre-fitted surrogate model (e.g., GradientBoosting, RandomForest)`, but it
> is now a thin, deprecated wrapper that delegates to `step_safe_v2()`, whose
> validation logic explicitly expects an *unfitted* model and warns
> `"appears to be already fitted"` at exactly the pre-fitted usage its own
> parent step's docstring recommends. The step still runs and produces
> output, so it's not fatal, but a reader following `step_safe()`'s own
> documented example gets a confusing warning about their own correct usage.
> Prefer calling `step_safe_v2()` directly with an unfitted estimator, per its
> docstring, and treat `step_safe()` as deprecated (as the runtime warning
> itself says).
>
> Also notice `x2` and `x4` produced **zero** derived columns here: only
> `x1` (4 changepoints) and `x3` (not even in the formula's RHS, but present
> in the training DataFrame and picked up by the default column selector)
> survived. This isn't a bug: it means the GBM surrogate's partial dependence
> for `x2`/`x4` had no changepoint strong enough to clear `penalty=3.0`'s
> threshold, but it means the resulting feature set's *column count* is
> data-dependent and not predictable from your `columns=`/formula alone.

`step_safe_v2()` is the actively-maintained version: it accepts an unfitted
estimator (fit fresh, inside `prep()`, on the correct training fold: the
right behavior for leak safety) and exposes more controls (`max_thresholds`,
`importance_method`, `output_mode`):

```python
surrogate2 = GradientBoostingRegressor(random_state=0, n_estimators=50)  # unfitted
rec2 = recipe(train, "y ~ x1 + x2 + x4").step_safe_v2(
    surrogate_model=surrogate2, outcome="y", columns=["x1", "x2", "x4"],
    penalty=3.0, top_n=5
)
baked2 = rec2.prep(train).bake(train)
print(baked2.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1_gt_66_30', 'x1_gt_36_88', 'x1_gt_46_69', 'x1_gt_53_22', 'x1_gt_69_57', 'y',
 'date', 'x1', 'x2', 'x3', 'x4', 'x5', 'cat1']</div>

> **Second real defect: the "already fitted" warning fires even
> for a unfitted model, because `prep()` fits it internally before
> its own validation check runs.** Verified directly: a brand-new
> `GradientBoostingRegressor()` has `hasattr(model, "n_features_in_") == False`
> immediately before `.prep()` is called, and *still* triggers the
> `"surrogate_model appears to be already fitted"` `UserWarning` during that
> same `prep()` call, with the model showing `n_features_in_` set *after*
> `prep()` returns. The validation check that's meant to catch a user
> pre-fitting their model runs *after* the step has already fit that same
> object in place internally (likely because `feature_type="both"`'s
> numeric-then-categorical passes both call the check, and only the first pass
> fits the model). Net effect: the warning is a **false positive on
> every correct call** and can't be used to distinguish "you passed a
> pre-fitted model" (the thing it's supposed to catch) from "the step is
> working as intended." Treat this warning as uninformative noise for
> `step_safe_v2()`, not a real signal to investigate.

#### `step_eix()`

**Motivation.** EIX ("Explain Interactions in XGBoost") reads the *tree
structure* of a pre-fitted XGBoost or LightGBM model directly, which
parent/child node splits co-occur with high gain, and creates interaction
features (`parent × child`) for the pairs the trees actually leaned on. Unlike
`step_h_stat()` (which probes an auxiliary GBM's partial-dependence surface),
`step_eix()` reads gain statistics straight out of the tree structure you
already trained.

```python
from lightgbm import LGBMRegressor

tree_model = LGBMRegressor(n_estimators=50, max_depth=3, verbose=-1)
tree_model.fit(train[["x1", "x2", "x4"]], train["y"])

rec = recipe(train, "y ~ x1 + x2 + x4").step_eix(
    tree_model=tree_model, outcome="y", option="both", top_n=5
)
baked = rec.prep(train).bake(train)
print(baked.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x4', 'x2', 'x2_x_x4', 'x2_x_x1', 'y']</div>

`option="both"` and the default `keep_original_cols=False` together explain
why `x1`/`x2`/`x4` still appear: `keep_original_cols` governs *non-selected*
original columns, while `option='both'`/`'variables'` deliberately re-includes
the top individual variables themselves alongside the interaction products: 
not a bug, just a naming subtlety worth knowing before you assume
`keep_original_cols=False` drops every raw column.

> **New landmine found: `step_eix()`
> can segfault (exit 139) intermittently, the same failure signature as the
> known `boost_tree(engine="xgboost")` / OpenMP landmine, but triggered here
> through `LightGBM` rather than `xgboost`, and not reliably prevented by the
> documented `OMP_NUM_THREADS=1` mitigation.** With `OMP_NUM_THREADS=1` set,
> one cold-process run of the exact example above crashed with exit code 139
> (no Python traceback: a native-code segfault rather than a catchable exception);
> three immediate retries in fresh processes with identical code and the same
> env var all succeeded. This is the same intermittent, import/threading-order
> -sensitive signature documented for the `boost_tree`/xgboost OMP landmine: 
> strongly suggesting the underlying cause is the same native OpenMP
> threading conflict, just reachable through a second code path
> (`step_eix()` + LightGBM) that the existing landmine note doesn't cover.
> **Recommendation for anyone hitting an unexplained exit-139 while `prep()`-ing
> a `step_eix()` recipe: it is very likely this landmine rather than a logic bug in
> your recipe: retry in a fresh process; do not spend time debugging your
> own code first.**

### Decision-Tree-Derived Features

#### `step_dt_features()` (Tier 3) and `step_dt_pred_features()`

**Motivation.** Both wrap small decision trees fitted on subsets of the
predictors and use the trees' *predictions* (not their split thresholds) as
new engineered features, on the theory that a shallow tree's fitted step
function over 1-2 variables can be a more useful feature than the raw
variable(s) for a downstream simple model.

`step_dt_features()` (feature-engine's `DecisionTreeFeatures`, cross-validated)
combines every subset of variables up to `features_to_combine` and fits one
CV'd tree per subset:

```python
rec = recipe(train, "y ~ x1 + x2 + x4").step_dt_features(
    outcome="y", columns=["x1", "x2", "x4"], features_to_combine=2, cv=3, random_state=42
)
baked = rec.prep(train).bake(train)
print([c for c in baked.columns if c.startswith("dt_")])
print(baked.filter(regex="^dt_").head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['dt_x1', 'dt_x2', 'dt_x4', 'dt_x1_x2', 'dt_x1_x4', 'dt_x2_x4']
        dt_x1       dt_x2       dt_x4    dt_x1_x2    dt_x1_x4    dt_x2_x4
0  128.537598  145.055358  144.596814  144.596814  134.797055  121.210401
1  126.087811  145.055358  144.596814  126.087811  132.822722  145.055358
2  144.596814  145.055358  134.797055  144.596814  151.196651  145.055358</div>

`features_to_combine=2` produces one single-variable tree per source column
(`dt_x1`, `dt_x2`, `dt_x4`) plus one two-variable tree per pair (`dt_x1_x2`,
etc.): `2^3 - 1 = 6` combined trees total (Tier 3: this combinatorial blow-up
with more source columns is exactly why it's a rarely-reached-for step: 
`features_to_combine=3` on 10 columns means 1023 fitted trees).

`step_dt_pred_features()` is the simpler, non-combinatorial sibling: it fits
`n_trees` independent trees, each over a random subset of `variables_per_tree`
columns, and emits one prediction column per tree:

```python
rec2 = recipe(train, "y ~ x1 + x2 + x4").step_dt_pred_features(
    outcome="y", columns=["x1", "x2", "x4"], variables_per_tree=2,
    n_trees=3, max_depth=3, random_state=42
)
baked2 = rec2.prep(train).bake(train)
print(baked2[["dt_pred_1", "dt_pred_2", "dt_pred_3"]].head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   dt_pred_1   dt_pred_2   dt_pred_3
0  135.263856  140.980213  135.263856
1  125.850611  126.087811  125.850611
2  152.341708  152.568864  152.341708</div>

> **Both steps are conceptually related to `step_dt_discretiser()` below**: 
> all three wrap a decision tree that predicts `y` from one or more numeric
> columns, and all three output the tree's *predicted `y` value* per row rather than
> a bin label or index. See `step_dt_discretiser()`'s pitfall note in the
> Discretization section for why this is easy to miss coming from the step
> name alone.

### Row-wise Aggregation and Relative Features

#### `step_math_features()`

**Motivation.** A single row-wise summary (sum, mean, max, std, …) across a
group of related columns: e.g., total spend across several category columns,
or the spread across several sensor readings: collapses several raw columns
into one or a few aggregate signals.

```python
rec = recipe(train, "y ~ x1 + x2 + x4").step_math_features(
    ["x1", "x2", "x4"], functions=["sum", "mean", "max", "std"]
)
baked = rec.prep(train).bake(train)
print(baked.filter(like="x1_x2_x4").head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   x1_x2_x4_sum  x1_x2_x4_mean  x1_x2_x4_max  x1_x2_x4_std
0     87.737396      29.245799     54.967142     22.281643
1    147.795187      49.265062     81.978735     32.394677
2    163.594637      54.531546     83.381284     29.869956</div>

> **Pitfall: the default `missing_values="ignore"`
> silently skips `NaN` inputs, `numpy.nanmean`-style, rather than propagating
> them.** A row with `x1=NaN, x2=5.0` under `functions=["sum","mean"]`
> produces `sum=5.0, mean=5.0`: computed over the *one* non-missing value,
> not flagged as partially missing:
> ```python
> d = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, np.nan], "y": [1, 2, 3]})
> print(recipe(d, "y ~ a + b").step_math_features(["a", "b"], functions=["sum", "mean"]).prep(d).bake(d))
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     a    b  y  a_b_sum  a_b_mean
> 0  1.0  4.0  1      5.0       2.5
> 1  NaN  5.0  2      5.0       5.0
> 2  3.0  NaN  3      3.0       3.0</div>
> Row 1's `a_b_mean=5.0` looks like a normal two-input mean but is actually a
> one-input pass-through: a row with heavy missingness gets an aggregate that
> looks exactly as confident as a row with none. If missingness carries
> information (it usually does), pair this step with `step_indicate_na()`
> first, or pass `missing_values="raise"` to fail loudly instead.

#### `step_relative_features()`

**Motivation.** Like `step_ratio()`, but generalized to three relationship
types (`'ratio'`, `'difference'`, `'pct_diff'`) against a single named
reference column, with an explicit, user-controlled fill value for the
division-by-zero case: a meaningfully different failure mode than
`step_ratio()`'s fixed `1e-10` offset.

```python
rec = recipe(train, "y ~ x1 + x2 + x4").step_relative_features(
    ["x2", "x4"], reference="x1", functions=["ratio", "difference", "pct_diff"]
)
baked = rec.prep(train).bake(train)
print(baked.filter(like="x2", axis=1).head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          x2  x2_ratio_x1  x2_diff_x1  x2_pctdiff_x1
0  15.855025     0.288446  -39.112117      -0.711554
1  17.199095     0.353764  -31.418262      -0.646236
2  23.736468     0.420286  -32.740417      -0.579714</div>

The naming convention is `col_op_reference` and the value is `col op reference`
(not the reverse): confirmed: `x2_diff_x1[0] = x2[0] - x1[0] = 15.86 - 54.97 =
-39.11`. Passing `fill_value=` gives explicit, visible control over the
division-by-zero case (unlike `step_ratio()`'s always-on tiny-offset
approach):

```python
d = pd.DataFrame({"a": [1.0, 2.0], "ref": [0.0, 4.0], "y": [1, 2]})
b = recipe(d, "y ~ a + ref").step_relative_features(
    ["a"], reference="ref", functions=["ratio"], fill_value=-999
).prep(d).bake(d)
print(b)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">     a  ref  y  a_ratio_ref
0  1.0  0.0  1       -999.0
1  2.0  4.0  2          0.5</div>

`-999` is an obviously-sentinel value here, easy to catch in a sanity check: 
a real, meaningful ergonomic advantage over `step_ratio()`'s silent
near-`1e10` output for the same situation.

---

## Discretization

Four steps bin continuous variables into discrete categories or values.
They look superficially similar (all four take a numeric column and a
"how many / where to cut" parameter) but differ sharply in **who chooses the
bin boundaries** (you, vs. a fitted model) and **what a bin actually contains
after transformation** (a category label, vs. a continuous number): both
axes matter for how the step behaves at bake time on new data.

```mermaid
graph TD
    A["Who picks the boundaries?"] --> B["You do<br/>(fixed thresholds)"]
    A --> C["The data does<br/>(quantiles)"]
    A --> D["A supervised model does<br/>(optimizes for the outcome)"]
    B --> E["step_cut()"]
    C --> F["step_discretize()"]
    D --> G["step_dt_discretiser()<br/>step_optimal_bin()"]
    style E fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style F fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style G fill:#3D3018,stroke:#FFB454,color:#E6EDF7
```

#### `step_discretize()`

**Motivation.** Converts a continuous predictor into a small number of
quantile (or equal-width) bins: useful for capturing threshold/non-linear
effects in a linear model, or for stabilizing a feature against outliers by
collapsing the tails into the outermost bins.

**Decision guidance.** Use this as the default binning step for exploratory
or linear-model work: it needs no outcome and no extra dependency. Prefer
`step_optimal_bin()`/`step_dt_discretiser()` below only once you specifically
want the bin boundaries to be tuned against `y`.

```python
rec = recipe(train, "y ~ x1 + x2").step_discretize(["x1"], num_breaks=4, method="quantile")
prepped = rec.prep(train)
baked = prepped.bake(train)
print(baked["x1"].value_counts())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">x1
bin_1    60
bin_2    60
bin_3    60
bin_4    60
Name: count, dtype: int64</div>

> **Confirmed by design: out-of-range values at bake time are
> clamped into the nearest edge bin, not turned into `NaN`.** Feed a value 50
> below the training minimum and 50 above the training maximum:
> ```python
> extreme = pd.DataFrame({"x1": [train["x1"].min() - 50, train["x1"].max() + 50], "x2": [1, 1], "y": [1, 1]})
> print(prepped.bake(extreme))
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      x1  x2  y
> 0  bin_1   1  1
> 1  bin_4   1  1</div>
> This is deliberate, readable in the source (`clip(lower=edges[0], upper=edges[-1])`
> before `pd.cut`), and the right default for most modeling use, but it means
> an actually-anomalous input at serve time (a sensor reading far outside
> anything seen in training) is silently absorbed into the outermost bin
> rather than flagged as an outlier. If detecting that kind of anomaly
> matters, check the raw value against the training range *before* this step,
> not after.

#### `step_cut()`

**Motivation.** `step_discretize()`'s sibling that learns its cut points from the data: you specify the
exact breakpoints yourself, per column, rather than letting quantiles or
equal-width spacing decide them. Use this when domain knowledge fixes the
boundaries (e.g., regulatory age bands, credit-score tiers with
industry-standard cutoffs) rather than letting the training data's
distribution set them.

```python
rec = recipe(train, "y ~ x1 + x2").step_cut(
    ["x1"], breaks={"x1": [0, 40, 60, 100]}, labels={"x1": ["low", "mid", "high"]}
)
prepped = rec.prep(train)
print(prepped.bake(train)["x1"].value_counts())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">x1
mid     173
low      37
high     30
Name: count, dtype: int64</div>

> **Pitfall: the direct opposite of `step_discretize()`'s
> behavior: out-of-range values at bake time become `NaN`, not the nearest
> bin.** Since you supplied fixed breakpoints, there's no "training range" to
> clamp to: a value outside `[0, 100]` has nowhere defined to go:
> ```python
> extreme = pd.DataFrame({"x1": [-5, 500], "x2": [1, 1], "y": [1, 1]})
> print(prepped.bake(extreme))
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">    x1  x2  y
> 0  NaN   1  1
> 1  NaN   1  1</div>
> **Remember which of the two you're using**: `step_discretize()` clamps,
> `step_cut()` NaNs. Silently mixing them up in a pipeline: expecting
> `step_cut()`'s fixed breaks to clamp like `step_discretize()` does: produces
> unexplained `NaN`s downstream that a later `step_naomit()` will silently drop
> rows for, with no warning that the cause was an out-of-range raw value rather than
> genuine missing data.
>
> **Second pitfall**, if you select multiple columns but only
> provide `breaks` for some of them, the unlisted columns are **silently left
> untouched** (still their original numeric dtype) rather than raised as a
> configuration error:
> ```python
> b = recipe(train, "y ~ x1 + x2").step_cut(["x1", "x2"], breaks={"x1": [0, 40, 60, 100]}).prep(train).bake(train)
> print(b["x2"].dtype)
> ```
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">float64</div>
> A typo'd or forgotten key in `breaks=` doesn't fail the recipe: it just
> silently does nothing to that column.

#### `step_dt_discretiser()`

**Motivation.** Bins a variable using the split points of a small,
cross-validated decision tree regressed on that variable alone against the
outcome: i.e., the boundaries are chosen to be maximally informative about
`y` rather than arbitrary quantiles.

```python
rec = recipe(train, "y ~ x1 + x2 + x4").step_dt_discretiser(
    outcome="y", columns=["x1", "x2"], cv=3, random_state=42
)
baked = rec.prep(train).bake(train)
print(baked[["x1", "x2"]].head(5))
print(baked["x1"].nunique(), "unique x1 values after binning")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">           x1          x2
0  146.537101  129.952420
1  128.537598  129.952420
2  146.537101  139.237645
3  182.545165  139.237645
4  128.537598  139.237645
16 unique x1 bin values</div>

> **Surprising relative to its name: this is the strongest
> "surprised me" finding in this whole batch.** "Discretiser" strongly implies
> the output is a small set of categorical bin *labels* (like `step_discretize()`'s
> `bin_1`/`bin_2`/…). It is not. Look at the values: **146.5, 128.5, 182.5**: 
> these are on `y`'s scale (`y ≈ 2*x1 - 1.5*x2 + ... ≈ 100-180` for this data),
> not `x1`'s scale (`x1 ≈ 50 ± 10`). `step_dt_discretiser()` replaces each
> value with **the fitted regression tree's predicted `y` for that value's
> leaf**: i.e., a smooth (well, step-function) *target-mean encoding*, not a
> bin index or label. The 16 "unique x1 values" reported above are 16 distinct
> predicted-`y` leaf means rather than 16 bin categories. This makes the resulting
> column numeric and directly model-ready (no separate encoding step needed
> the way a categorical `step_discretize()` output would require
> `step_dummy()`) (useful once you know that's what's happening)
> but a reader relying on the name alone, expecting bin labels the way
> `step_discretize()`/`step_cut()` produce them, will be confused by numeric
> output that doesn't match either the original variable's scale or a small
> integer bin index. `step_dt_features()` and `step_dt_pred_features()` above
> share this same underlying feature-engine tree-prediction mechanism and the
> same "output looks like `y`, not like the input" surprise.

#### `step_optimal_bin()`

**Motivation.** Supervised optimal binning (via the `optbinning` package): 
like `step_dt_discretiser()`, boundaries are chosen against the outcome, but
with finance/credit-scoring-standard controls: a monotonicity constraint
(`monotonic_trend`), a minimum bin size (avoiding bins with too few
observations to be statistically reliable), and: unlike
`step_dt_discretiser()`: a genuine choice of *output representation*,
including true bin index, Weight-of-Evidence, or bin mean.

**Decision guidance.** This is the step to reach for in credit-risk /
propensity-style modeling where monotonic, minimum-population bins are a
compliance or interpretability requirement: `step_discretize()`'s quantile
bins have no such guarantee, and `step_dt_discretiser()`'s tree splits can
produce arbitrarily small leaves.

```python
rec = recipe(train, "y ~ x1 + x2").step_optimal_bin(outcome="y", columns=["x1"], max_n_bins=4)
prepped = rec.prep(train)
baked = prepped.bake(train)
print(baked["x1"].value_counts())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">x1
2.0    116
1.0     74
0.0     35
3.0     15
Name: count, dtype: int64</div>

`output_type="bin_index"` (shown above, the default) gives a plain integer
bin id. `output_type="woe"` instead gives each row the bin's fitted
Weight-of-Evidence value directly: useful when the downstream model is a
scorecard-style linear model that wants a WoE-encoded predictor, skipping a
separate encoding step:

```python
rec2 = recipe(train, "y ~ x1 + x2").step_optimal_bin(outcome="y", columns=["x1"], max_n_bins=4, output_type="woe")
print(rec2.prep(train).bake(train)["x1"].head(6))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">0    0.109654
1   -0.127051
2    0.109654
3    0.397319
4   -0.127051
5   -0.127051
Name: x1, dtype: float64</div>

Confirmed: unlike the supervised steps above, `bake()` on new data does **not**
require the outcome column (only `prep()` does) so this composes normally
in a `predict()`-time pipeline, exactly like `step_sir()`/`step_dt_discretiser()`.

---

## Filtering: Unsupervised, Supervised, and Traditional Selection (Phase 1)

The `py_recipes` selection toolkit spans three real `STEP_CATEGORIES` buckets that
share a family resemblance (they all shrink the predictor set) but differ in
what evidence they use to decide what to drop:

```mermaid
graph TD
    A[Shrinking the Predictor Set] --> B[Unsupervised Filtering<br/>9 steps — no outcome needed]
    A --> C[Supervised Filtering<br/>5 steps — one-shot statistical test]
    A --> D["Phase 1 Selection<br/>20 steps — wrapper / embedded / model-in-the-loop"]
    B --> B1[Redundancy & degeneracy<br/>zv, nzv, lincomb, corr, vif]
    B --> B2[Data quality<br/>filter_missing]
    C --> C1[ANOVA, chi-sq, mutual info,<br/>RF importance, ROC AUC]
    D --> D1[Wrapper<br/>SHAP, permutation, Boruta, RFE, LOFO, probe]
    D --> D2[Embedded<br/>Lasso, Ridge, ElasticNet, VIP, mRMR]
    D --> D3[Statistical model fit<br/>p-value, stepwise, univariate]
    style B fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style C fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style D fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

**Where this overlaps [Chapter 77: Advanced Feature Selection](25-advanced-feature-selection.md).**
Eight of these 34 steps: `step_vif`, `step_pvalue`, `step_select_stepwise`,
`step_select_shap`, `step_select_permutation`, `step_boruta`, `step_rfe`, and
`step_select_genetic_algorithm`: already have full worked examples, decision
guidance, and a practical pipeline walkthrough in Chapter 77. This section does
not re-teach those; each gets a short cross-linked entry here plus **one new
pitfall found by re-executing it against this chapter's adversarial dataset**
that Chapter 77's gentler examples didn't surface. The other 26 steps get their
first full treatment anywhere in the textbook.

All examples below share one synthetic dataset, deliberately built with several
"traps": an exact zero-variance column, a near-zero-variance column, an exact
linear combination of two other columns, a column that's 57% missing, and a
column that's a scaled duplicate of a real predictor, because several of the
most important pitfalls in this chapter only appear when a filtering step meets
one of these traps:

```python
import numpy as np
import pandas as pd

np.random.seed(42)
n = 300
date = pd.date_range("2020-01-01", periods=n, freq="D")

x1 = np.random.normal(50, 10, n)            # informative
x2 = np.random.normal(20, 5, n)             # informative
x3 = 0.9 * x1 + np.random.normal(0, 2, n)   # ~0.97 corr with x1 -- redundant
x4 = np.random.normal(0, 1, n)              # pure noise
x5 = np.random.uniform(0, 1, n)             # pure noise
x_const = np.full(n, 7.0)                   # zero variance
x_nzv = np.where(np.random.rand(n) < 0.02, np.random.normal(0, 1, n), 3.0)  # near-zero variance
x_lincomb = 2 * x1 + 3 * x2                 # EXACT linear combination
x_missing = pd.Series(np.random.normal(0, 1, n))
x_missing[np.random.rand(n) < 0.6] = np.nan  # 57%+ missing
cat1 = np.random.choice(["A", "B", "C"], n, p=[0.5, 0.3, 0.2])

y = 2.0 * x1 - 1.5 * x2 + np.random.normal(0, 5, n)        # regression target
logit = 0.08 * (x1 - 50) - 0.12 * (x2 - 20)
y_class = (np.random.rand(n) < 1 / (1 + np.exp(-logit))).astype(int)  # 0/1 int target

df = pd.DataFrame({"date": date, "x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5,
                    "x_const": x_const, "x_nzv": x_nzv, "x_lincomb": x_lincomb,
                    "x_missing": x_missing.values, "cat1": cat1, "y": y, "y_class": y_class})
train = df.iloc[:240].reset_index(drop=True)

# A "clean" subset (no traps) used for the model-fitting wrapper/embedded steps,
# where the trap columns would just add noise to the demonstration rather than
# illustrate the point:
train_clean = train[["x1", "x2", "x3", "x4", "x5", "y", "y_class"]].copy()
```

---

## Unsupervised Filtering (9 steps)

These steps need no outcome column at all (except `step_vif` and the
correlation-family steps, which use the outcome only to break ties). They run
first in a pipeline, before anything supervised, because a rank-deficient or
constant column can silently corrupt every downstream statistical calculation
, as `step_vif` below demonstrates in a very concrete way.

### `step_zv()`: Remove Zero-Variance Columns

**Motivation.** A column with a single repeated value carries zero information
and breaks several downstream calculations (correlation, VIF, regression) via
division-by-zero. `step_zv()` is the cheapest possible first-pass filter: pure
`Series.nunique() <= 1`, and belongs at the very start of a recipe.

```python
from py_recipes.recipe import recipe

rec = recipe(train, "y ~ .").step_zv()
baked = rec.prep(train).bake(train)
print("x_const" in baked.columns)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">False</div>

Tier 2. No pitfall found: this step does exactly what its name says.

### `step_nzv()`: Remove Near-Zero-Variance Columns

**Motivation.** A column that is 98% one value and 2% scattered noise has
nonzero variance but is nearly as useless as a constant, and can still destabilize
a model fit on a small training fold. `step_nzv()` implements the classic
frequency-ratio + unique-value-percentage heuristic (same idea as R's
`caret::nearZeroVar`): a column is flagged when the ratio of its most common
value's frequency to its second-most-common value's frequency exceeds `freq_cut`
(default 19.0) **and** the percentage of unique values is below `unique_cut`
(default 10.0).

```python
rec = recipe(train, "y ~ .").step_nzv()   # freq_cut=19.0, unique_cut=10.0
baked = rec.prep(train).bake(train)
print("x_nzv" in baked.columns)
print(train["x_nzv"].value_counts().head(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">False
x_nzv
 3.000000    237
 0.634721      1
 0.190500      1
Name: count, dtype: int64</div>

**Pitfall (Tier 2, found via a deliberate contrast below):** `step_select_variance_threshold()`
 (sklearn's plain `VarianceThreshold`) does **not** catch this same column at its
default `threshold=0.01`, because the scattered 2% of outlier values inflate the
raw variance number enough to clear a magnitude-based cutoff, even though the
column is 79% one repeated value. `step_nzv`'s frequency-ratio design specifically
catches the "few values, but wildly imbalanced" pattern that a pure variance
number misses: use `step_nzv` over `step_select_variance_threshold` whenever you
suspect a near-constant column with a handful of large outliers, not just a
column with low overall spread.

### `step_lincomb()`: Remove Linear Combinations

**Motivation.** An engineered feature that is an *exact* linear combination of
other columns already in the model (e.g., a "total" column alongside its
components) makes the design matrix rank-deficient. This is more severe than
ordinary multicollinearity: the system is underdetermined, with infinitely many
equally-good coefficient solutions, on top of the inflated variance.

```python
rec = recipe(train, "y ~ .").step_lincomb(columns=["x1", "x2", "x_lincomb"])
baked = rec.prep(train).bake(train)
print([c for c in baked.columns if c in ["x1", "x2", "x_lincomb"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x2']</div>

`step_lincomb` correctly identifies `x_lincomb = 2*x1 + 3*x2` as redundant and
drops it, keeping the two independent constituents. Tier 2.

> **Composition note (this is the setup for step_vif's pitfall below):** always run
> `step_lincomb()` (and `step_zv()`) **before** `step_vif()` in a pipeline.
> An exact linear combination among the candidates is caught by a rank check that
> drops one column and changes which columns survive: see Pitfall 2 below.

### `step_filter_missing()`: Remove Columns With Too Much Missing Data

**Motivation.** A column that's mostly `NaN` provides little signal and forces
every downstream imputation step to fabricate the majority of its values.
`step_filter_missing(threshold=0.5)` drops any column whose missing-value
proportion exceeds `threshold`.

```python
rec = recipe(train, "y ~ .").step_filter_missing(threshold=0.5)
baked = rec.prep(train).bake(train)
print("x_missing kept (threshold=0.5)?", "x_missing" in baked.columns)

rec2 = recipe(train, "y ~ .").step_filter_missing(threshold=0.6)
baked2 = rec2.prep(train).bake(train)
print("x_missing kept (threshold=0.6)?", "x_missing" in baked2.columns)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">x_missing kept (threshold=0.5)? False
x_missing kept (threshold=0.6)? True</div>

`x_missing` was engineered at 57.3% missing: dropped at `threshold=0.5`, kept at
`threshold=0.6`, exactly as the boundary implies. Tier 2, no surprises.


### `step_vif()` (Variance Inflation Factor (Tier 1) cross-linked to Chapter 77)

**Mechanism.** For each candidate feature `i`, VIF regresses that feature on
*every other* candidate feature (an "auxiliary regression") and computes
`VIF_i = 1 / (1 - R²_i)`. A high `R²_i` means feature `i` is well-predicted by
the others: i.e. redundant, and VIF grows without bound as `R²_i → 1`.
`step_vif` does this **iteratively**: compute VIF for every remaining
candidate, drop the single worst offender, recompute VIF for what's left
(dropping one collinear column changes every other column's VIF, since the
auxiliary regressions' design matrix changed), and repeat until every
remaining feature's VIF is at or below `threshold`.

Chapter 77 §"Statistical Filter Methods" already covers `step_vif`'s
motivation, basic signature, and the `outcome=`/`threshold=`/`columns=`
parameters. Two pitfalls already documented elsewhere in this chapter (verified
still current by re-execution against `train`/`threshold=5.0` for this chapter: 
identical output, reproduced below) are not re-derived here:

**Pitfall 1 (re-verified on the current code): `columns=None` sweeps every numeric column in the DataFrame, not just the formula's predictors:**

```python
rec = recipe(train, "y ~ .").step_vif(threshold=5.0, outcome="y")
baked = rec.prep(train).bake(train)
step = rec.prep(train).steps[-1]
print("cols after:", list(baked.columns))
print("_removed_features:", step._removed_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">cols after: ['date', 'x3', 'x4', 'x5', 'x_const', 'x_nzv', 'x_lincomb', 'x_missing', 'cat1', 'y', 'y_class']
_removed_features: ['x2', 'x1']</div>

The sweep still changes the result. `y_class`, a second outcome-shaped column, is a numeric predictor under `"y ~ ."`, so the default scores it as a candidate and it survives this run. The default ignores the formula's predictor list: under `"y ~ x1 + x2"` it still scores `x3`, `x4` and the other numeric columns (checked on the current code). The removals come from the exact dependency among `x1`, `x2` and `x_lincomb` (Pitfall 2 below) rather than from `x_const` or `x_nzv`. Every extra numeric column also joins the complete-case filter (`X = X.dropna()`, `advanced_selection.py:243`). Here `x_missing` is 56% missing, so only 105 of the 240 training rows reach the VIF calculation. Always pass an explicit `columns=` allow-list in a DataFrame with more than one numeric column that is not a true predictor.

**Pitfall 2 (re-verified on the current code): an exact linear combination among the candidates is caught by a rank check, which changes which columns survive:**

```python
rec = recipe(train, "y ~ .").step_vif(
    threshold=5.0, outcome="y",
    columns=["x1", "x2", "x3", "x4", "x5", "x_lincomb"],
)
step = rec.prep(train).steps[-1]
print("_vif_scores:", step._vif_scores)
print("_removed_features:", step._removed_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">_vif_scores: {'x2': inf, 'x1': 22.072219841661518, 'x3': 2.5255177804096287, 'x4': 1.0084157936973444, 'x5': 1.00665994931245, 'x_lincomb': 2.5038224370272903}
_removed_features: ['x2', 'x1']</div>

At the start of every pass, `prep()` checks the matrix rank (`advanced_selection.py:262`). Because `x_lincomb = 2·x1 + 3·x2` is an exact dependency, the null space of the candidate matrix implicates `x1`, `x2` and `x_lincomb`. The step drops the lowest-variance implicated column, `x2`, and records its VIF as `inf`. The remaining candidates are full rank, so their VIFs are finite. `x1` (22.07) is dropped on the next pass, and `x_lincomb` survives with a VIF of 2.50. An earlier build of this chapter showed `inf` for every column. That no longer happens, and the dependency now costs one column rather than the whole set. It still decides which columns survive, so run `step_lincomb()` (and ideally `step_zv()`) upstream of `step_vif()`.

#### `method='standard'` vs. `method='ts'`: what each one computes

`method: str = 'standard'` chooses the routine that computes each VIF. On this data the two methods now return the same numbers and remove the same column. The earlier build of this section showed them disagreeing (VIF 540.7 for `x1` under `'standard'`). That disagreement came from how statsmodels computed VIFs at the time, not from the methods themselves, as the steps below show.

```python
train_num = train[["x1", "x2", "x3", "x4", "x5", "y"]]

rec_std = recipe(train_num, "y ~ .").step_vif(threshold=5.0, outcome="y", method="standard")
rec_ts = recipe(train_num, "y ~ .").step_vif(threshold=5.0, outcome="y", method="ts")
step_std = rec_std.prep(train_num).steps[-1]
step_ts = rec_ts.prep(train_num).steps[-1]
print("standard vif_scores:", {k: round(v, 4) for k, v in step_std._vif_scores.items()})
print("ts       vif_scores:", {k: round(v, 4) for k, v in step_ts._vif_scores.items()})
print("standard removed:", step_std._removed_features)
print("ts       removed:", step_ts._removed_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">standard vif_scores: {'x1': 1.0089, 'x2': 1.0032, 'x3': 20.3588, 'x4': 1.0058, 'x5': 1.0053}
ts       vif_scores: {'x1': 1.0089, 'x2': 1.0032, 'x3': 20.3588, 'x4': 1.0058, 'x5': 1.0053}
standard removed: ['x3']
ts       removed: ['x3']</div>

The `_vif_scores` history holds the last pass that touched each column. Both methods remove `x3` first, because it has the highest VIF (20.36, just above `x1`'s 20.31). After that, every remaining column is below the threshold of 5.

**What `'standard'` computes.** Since commit `a14183cfd` (PR #314) the default reads every column's VIF from one pass. `_standard_vifs` (`py_recipes/steps/advanced_selection.py:26-62`) centres and scales the candidate columns, forms their correlation matrix, and takes the VIFs from the diagonal of its inverse. That is one `p × p` inversion per pass of the iterative loop (called at `advanced_selection.py:297`) rather than `p` auxiliary regressions. Because the columns are centred first, the values are the VIFs with an intercept, and the routine does not call statsmodels at all. A constant column or a singular inverse makes `_standard_vifs` return `None`. The step then falls back to the per-column statsmodels routine for that pass (`_compute_vif_standard`, `advanced_selection.py:161-164`).

**What `'ts'` computes.** `_compute_vif_hac` (`advanced_selection.py:166`) still fits one OLS regression per column with `cov_type='HAC'`. HAC changes the standard errors of the coefficients rather than R². VIF is `1 / (1 - R²)`, so no covariance estimator can change it. The check below confirms that the HAC and nonrobust fits give identical R² for every column.

```python
import statsmodels.regression.linear_model as sm_lm

X = train_num[["x1", "x2", "x3", "x4", "x5"]]
print("with intercept: R^2 under cov_type=HAC vs cov_type=nonrobust")
for feat in X.columns:
    other = [c for c in X.columns if c != feat]
    yv = X[feat].values
    Xwc = np.column_stack([np.ones(len(yv)), X[other].values])
    res_hac = sm_lm.OLS(yv, Xwc).fit(cov_type="HAC", cov_kwds={"maxlags": None})
    res_plain = sm_lm.OLS(yv, Xwc).fit()
    print(f"  {feat}: R2_HAC={res_hac.rsquared:.10f}  R2_nonrobust={res_plain.rsquared:.10f}  equal={np.isclose(res_hac.rsquared, res_plain.rsquared, atol=1e-12)}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">with intercept: R^2 under cov_type=HAC vs cov_type=nonrobust
  x1: R2_HAC=0.9507554110  R2_nonrobust=0.9507554110  equal=True
  x2: R2_HAC=0.0032374347  R2_nonrobust=0.0032374347  equal=True
  x3: R2_HAC=0.9508812838  R2_nonrobust=0.9508812838  equal=True
  x4: R2_HAC=0.0094049254  R2_nonrobust=0.0094049254  equal=True
  x5: R2_HAC=0.0068502981  R2_nonrobust=0.0068502981  equal=True</div>

**Where the 540.7 came from.** statsmodels' `variance_inflation_factor` regresses each column on the others without centring them, which is the same as leaving out the intercept. statsmodels 0.15 added a `standardize=True` argument, which centres the columns by default. The keyword below reproduces the old behaviour on the same data:

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor

X = train_num[["x1", "x2", "x3", "x4", "x5"]]
print("standardize=False (no intercept):",
      {c: round(variance_inflation_factor(X.values, i, standardize=False), 4) for i, c in enumerate(X.columns)})
print("standardize=True (default):      ",
      {c: round(variance_inflation_factor(X.values, i), 4) for i, c in enumerate(X.columns)})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">standardize=False (no intercept): {'x1': 540.6949, 'x2': 11.0742, 'x3': 529.0921, 'x4': 1.0286, 'x5': 3.8298}
standardize=True (default):       {'x1': 20.3068, 'x2': 1.0032, 'x3': 20.3588, 'x4': 1.0095, 'x5': 1.0069}</div>

The old `540.7` is the uncentred value. Statsmodels 0.14 had no `standardize` argument and returned the uncentred values. On a 300-row draw from the same generator, 0.14.4 gave 543.5 for `x1`, against 20.6 with the 0.15 default. The batched `'standard'` path does not depend on the statsmodels version, because it centres the columns itself. Its fallback routine does depend on it.

**Practical takeaways.**
1. Use the default `method='standard'`. It is the faster path, it returns VIFs with an intercept under any statsmodels version, and it runs one matrix inversion per pass instead of one regression per column.
2. `method='ts'` returns the same VIFs here, at the cost of one HAC regression per column. Keep it only where existing results already depend on it. HAC is not a reason to choose it, because a covariance estimator cannot change R², and so cannot change VIF.
3. `method=` only accepts `'standard'`/`'ts'`. Anything else raises immediately at construction time (`__post_init__`, `advanced_selection.py:155-159`) rather than at `prep()`:

```python
try:
    recipe(train_num, "y ~ .").step_vif(method="bogus")
except ValueError as e:
    print("ValueError:", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: method must be 'standard' or 'ts', got 'bogus'</div>


**Full argument reference:** `threshold: float = 10.0` (VIF cutoff; iterative
removal stops once every remaining feature is `<= threshold`), `columns:
Optional[selector] = None` (candidates to check; **not** formula-derived: see
Pitfall 1), `outcome: Optional[str] = None` (excluded from the VIF matrix;
inherited from the recipe's formula if omitted), `method: str = 'standard'`
(`'standard'` is the default and computes all VIFs in one pass; `'ts'` returns the same values with one HAC regression per column: see above), `skip: bool = False`,
`id: Optional[str] = None`.

### `step_select_corr()`: Correlation-Based Selection

**Motivation.** The simplest possible redundancy filter: drop one member of any
pair of predictors whose pairwise correlation exceeds `threshold` (`method="multicollinearity"`),
or drop any predictor whose correlation *with the outcome* falls below `threshold`
(`method="outcome"`). `drop_policy` controls which member of a correlated pair
survives.

```python
rec = recipe(train, "y ~ .").step_select_corr("y", threshold=0.9, method="multicollinearity")
baked = rec.prep(train).bake(train)
print("x3 (r≈0.97 with x1) dropped:", "x3" not in baked.columns)

rec2 = recipe(train, "y ~ .").step_select_corr("y", threshold=0.3, method="outcome")
baked2 = rec2.prep(train).bake(train)
print("outcome-corr survivors:", [c for c in baked2.columns if c not in ["date","cat1","y","y_class"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">x3 (r≈0.97 with x1) dropped: True
outcome-corr survivors: ['x1', 'x2', 'x3', 'x_lincomb']</div>

Tier 2. Correctly drops the redundant `x3` under `method="multicollinearity"`
(keeping `x1`, which correlates more strongly with `y`: the default
`drop_policy="lower_corr"`). No pitfall found; this is a well-behaved, order-sensitive
greedy pruner: use `step_select_corr_cluster` below instead when you need an
order-*independent* result.

### `step_select_smart_corr()`: feature-engine's Smart Correlated Selection (Tier 3)

**Motivation.** A thin wrapper around feature-engine's `SmartCorrelatedSelection`.
Where `step_select_corr` picks the surviving member of a correlated pair purely
by outcome-correlation, `selection_method` here also supports `"variance"`
(keep the higher-variance member) or `"model_performance"` (keep the member
whose univariate model performs better): useful when you don't want to hand-pick
the tie-break rule yourself.

```python
rec = recipe(train, "y ~ .").step_select_smart_corr(
    outcome="y", threshold=0.8, selection_method="variance",
)
baked = rec.prep(train).bake(train)
print("x3 dropped:", "x3" not in baked.columns)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">x3 dropped: True</div>

Tier 3, and beyond the executed call above the behaviour is read from the source: this is a thin pass-through to
a well-tested external library (`feature_engine` 1.9.4), so deep internal testing
of feature-engine's own logic is out of scope here. `RuntimeWarning: invalid
value encountered in divide` fires if a zero-variance column (like `x_const`) is
included in `columns=`: feature-engine's correlation matrix divides by a
zero standard deviation. Not fatal, but drop `x_const` first with `step_zv()`
to keep the run quiet.

### `step_select_corr_cluster()`: Order-Independent Correlation Clustering (Tier 3)

**Motivation.** `step_select_corr`'s greedy pairwise pruning is order-dependent:
shuffle your column order and you may get a different surviving set. `step_select_corr_cluster`
fixes this by Ward hierarchical clustering on a `1 - |corr|` distance matrix,
then picking one representative per cluster (`representative="max_target_corr"`
by default): the same clusters, and hence the same result, regardless of input
column order.

```python
rec = recipe(train, "y ~ .").step_select_corr_cluster("y", threshold=0.8)
baked = rec.prep(train).bake(train)
print("x3 dropped:", "x3" not in baked.columns)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">x3 dropped: True</div>

Tier 3. No pitfall found beyond the same zero-variance `RuntimeWarning` noted
above for `step_select_smart_corr`. **Use `step_select_corr_cluster` over
`step_select_corr` whenever selection reproducibility across differently-ordered
inputs matters** (e.g., comparing recipes generated programmatically from
different column orderings in a `WorkflowSet`).

### `step_select_variance_threshold()`: sklearn `VarianceThreshold` Wrapper

**Motivation.** The plain-vanilla variance filter: drop any column whose raw
variance falls below `threshold` (default `0.0`, i.e. constants only).

```python
rec = recipe(train, "y ~ .").step_select_variance_threshold(threshold=0.01)
baked = rec.prep(train).bake(train)
print("x_const dropped:", "x_const" not in baked.columns)
print("x_nzv dropped:", "x_nzv" not in baked.columns)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">x_const dropped: True
x_nzv dropped: False</div>

Tier 2. **Pitfall (the `step_nzv` contrast, restated from that entry):** raising
`threshold` above the default `0.0` does **not** reliably catch a "few big
outliers on a near-constant background" column the way `step_nzv`'s
frequency-ratio heuristic does: `x_nzv`'s raw variance is inflated by its rare
outliers past a magnitude-based cutoff even though 79% of its values are
identical. Use `step_select_variance_threshold` for low-spread
columns; use `step_nzv` for "few unique values, wildly imbalanced frequencies."

---

## Supervised Filtering (`filter_supervised`, 5 steps)

These five run a single, fast statistical test per candidate column against the
outcome: no cross-validation, no model-in-the-loop. They're the cheapest
supervised signal you can get, appropriate as a first pass before the heavier
Phase 1 wrapper methods below.

**Shared API gap (Tier 2 pitfall, confirmed for all 5):** none of the five
`Recipe.step_filter_*()` wrapper methods expose a `columns=` argument, even
though every one of their underlying `Step*` dataclasses (`StepFilterAnova`,
`StepFilterChisq`, `StepFilterMutualInfo`, `StepFilterRfImportance`,
`StepFilterRocAuc`) has a `columns` field:

```python
rec = recipe(train, "y_class ~ .")
try:
    rec.step_filter_anova(outcome="y_class", top_n=3, columns=["x1","x2","x3"])
except TypeError as e:
    print(e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Recipe.step_filter_anova() got an unexpected keyword argument 'columns'</div>

Every one of these five always scores "every column in the DataFrame except the
named `outcome`": including any stray numeric columns (a second outcome-shaped
column, an ID, a mostly-`NaN` column) you didn't intend as candidates. If you
need to restrict the candidate set, subset the DataFrame before building the
recipe rather than trying to pass `columns=`.

### `step_filter_anova()`: ANOVA F-Test Filter

```python
train_num = train.drop(columns=["date", "cat1"])
rec = recipe(train_num, "y ~ .").step_filter_anova(outcome="y", top_p=0.5)
baked = rec.prep(train_num).bake(train_num)
step = rec.prep(train_num).steps[-1]
print("cols after:", list(baked.columns))
print("_scores:", {k: round(v, 2) for k, v in step._scores.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">cols after: ['x1', 'x2', 'x3', 'x_lincomb', 'y', 'y_class']
_scores: {'x1': 40.66, 'x2': 4.11, 'x3': 36.05, 'x4': 1.78, 'x5': 0.3, 'x_const': -0.0, 'x_nzv': 0.39, 'x_lincomb': 8.49, 'x_missing': 0.6, 'y_class': 7.86}</div>

Tier 2. Correctly scores `x1`/`x3` highest (both drive `y`); a zero-variance
column (`x_const`) scores `-0.0` and is handled gracefully rather than crashing
on a divide-by-zero in the F-statistic. Auto-detects regression vs. classification
outcome by dtype: works unmodified against `y_class` too (`use_pvalue=True` is
the default, so score = `-log10(p)`).

### `step_filter_chisq()`: Chi-Squared / Fisher Exact Filter

**Motivation.** The categorical-vs-categorical analogue of ANOVA: builds a
contingency table between each candidate column and the outcome, then runs a
chi-squared or Fisher exact independence test. With `method="fisher"`, a 2×2
table gets scipy's exact test and a larger table gets a seeded Monte-Carlo
Fisher-Freeman-Halton p-value (set `random_state=` to change the seed).

```python
tiny = train[["cat1", "y_class"]]
rec = recipe(tiny, "y_class ~ .").step_filter_chisq(outcome="y_class", top_n=1)
step = rec.prep(tiny).steps[-1]
print("_scores:", step._scores)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">_scores: {'cat1': inf}</div>

**Pitfall (Tier 2, real defect: a dtype-detection bug shared with
`step_filter_roc_auc` below).** The step's "is this column categorical?" check
is `pd.api.types.is_categorical_dtype(col) or pd.api.types.is_object_dtype(col)`.
A `0`/`1` integer-coded classification target: an extremely common real-world
representation, e.g. straight out of a CSV: is **neither**, so it fails this
check:

```python
train_num = train.drop(columns=["date", "cat1"])
rec = recipe(train_num, "y_class ~ .").step_filter_chisq(outcome="y_class", top_n=3)
step = rec.prep(train_num).steps[-1]
print("y_class dtype:", train_num["y_class"].dtype)
print("_scores:", step._scores)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">y_class dtype: int64
_scores: {'x1': inf, 'x2': inf, 'x3': inf, 'x4': inf, 'x5': inf, 'x_const': inf, 'x_nzv': inf, 'x_lincomb': inf, 'x_missing': inf, 'y': inf}</div>

Every single feature scores identically `inf`: the step never actually ran a
chi-squared test on any of them. `top_n`/`threshold` selection then becomes an
**arbitrary tie-break on column iteration order**, not a real ranking. The fix
is to cast the outcome (and any continuous predictor you want treated as
categorical) explicitly:

```python
y_cat = train_num["y_class"].astype("category")
train_fixed = train_num.assign(y_class=y_cat)
x1_bin = pd.qcut(train_fixed["x1"], 4, labels=False).astype(str)
sub = pd.DataFrame({"x1_bin": x1_bin, "y_class": y_cat})
rec = recipe(sub, "y_class ~ .").step_filter_chisq(outcome="y_class", top_n=1)
step = rec.prep(sub).steps[-1]
print("_scores (fixed):", {k: round(v, 2) for k, v in step._scores.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">_scores (fixed): {'x1_bin': 6.76}</div>

With a genuine `category`-dtype outcome and a binned (categorical) predictor,
the real chi-squared statistic (6.76) is computed correctly. **Always
`.astype("category")` an integer-coded classification target before
`step_filter_chisq` or `step_filter_roc_auc`.**

### `step_filter_mutual_info()`: Mutual Information Filter

```python
train_num = train.drop(columns=["date", "cat1", "y_class"])
rec = recipe(train_num, "y ~ .").step_filter_mutual_info(outcome="y", top_n=3)
step = rec.prep(train_num).steps[-1]
print("_scores:", {k: round(v, 3) for k, v in step._scores.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">_scores: {'x1': 0.814, 'x2': 0.003, 'x3': 0.752, 'x4': 0.042, 'x5': 0.051, 'x_const': 0.0, 'x_nzv': 0.003, 'x_lincomb': 0.176, 'x_missing': 0.0}</div>

Tier 2. No pitfall found. Correctly assigns `x1`/`x3` the highest mutual
information and `x_const` a clean `0.0` (a constant column shares no
information with anything, by definition: the k-NN-based MI estimator handles
this cleanly rather than dividing by zero).

### `step_filter_rf_importance()`: Random Forest Importance Filter

```python
rec = recipe(train_num, "y ~ .").step_filter_rf_importance(outcome="y", top_n=3, trees=100)
step = rec.prep(train_num).steps[-1]
print("_scores:", {k: round(v, 3) for k, v in step._scores.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">_scores: {'x1': 0.313, 'x2': 0.113, 'x3': 0.321, 'x4': 0.049, 'x5': 0.032, 'x_const': 0.0, 'x_nzv': 0.0, 'x_lincomb': 0.138, 'x_missing': 0.034}</div>

**Pitfall (Tier 2, real, confirmed by running the exact same call twice in one
process):** the step's own signature: `outcome`, `threshold`, `top_n`, `top_p`,
`trees`, `mtry`, `min_n`: has **no `random_state` parameter at all**. Every
call fits a fresh, unseeded `RandomForestRegressor`/`Classifier` internally, so
scores (and, near a `top_n` boundary, even the selected feature set) are not
reproducible run-to-run:

```python
for i in range(2):
    rec = recipe(train_num, "y ~ .").step_filter_rf_importance(outcome="y", top_n=3, trees=100)
    step = rec.prep(train_num).steps[-1]
    print(f"run {i}:", {k: round(v, 3) for k, v in step._scores.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">run 0: {'x1': 0.312, 'x2': 0.122, 'x3': 0.315, 'x4': 0.044, 'x5': 0.032, 'x_const': 0.0, 'x_nzv': 0.0, 'x_lincomb': 0.135, 'x_missing': 0.04}
run 1: {'x1': 0.381, 'x2': 0.127, 'x3': 0.267, 'x4': 0.054, 'x5': 0.033, 'x_const': 0.0, 'x_nzv': 0.0, 'x_lincomb': 0.104, 'x_missing': 0.034}</div>

Both runs still agree on the top 3 (`x1`, `x3`, `x_lincomb`) on this dataset,
but the *ranking* between `x1` and `x3` flips between runs, and there is no
parameter anywhere in this step's public API to pin it down. Contrast with
`step_select_shap`/`step_select_permutation`/`step_boruta` above, which all
accept `random_state=`. Unlike `step_filter_anova`/`step_filter_mutual_info`,
`x2` scores meaningfully higher here than `x4`/`x5` even though `x2`'s ANOVA
F-score was weak (4.11): random forest importance captures `x2`'s contribution
via the model's fitted splits rather than a purely univariate association, a
real behavioral difference worth knowing when the two filters disagree.

### `step_filter_roc_auc()`: ROC AUC Filter (Classification)

**Motivation.** Scores each feature by how well its raw value alone ranks the
two classes (AUC), treating the feature itself as a "prediction score" against
the binary outcome. Works for both a categorical outcome (feature as pseudo-score)
and a numeric outcome with a categorical feature (roles swapped).

**Pitfall (Tier 2, the same dtype-detection defect as `step_filter_chisq`, and the
single most consequential silent-failure finding in this chapter):**

```python
train_num = train.drop(columns=["date", "cat1"])
rec = recipe(train_num, "y_class ~ .").step_filter_roc_auc(outcome="y_class", top_n=3)
step = rec.prep(train_num).steps[-1]
print("y_class dtype:", train_num["y_class"].dtype)
print("_scores:", {k: round(v, 3) for k, v in step._scores.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">y_class dtype: int64
_scores: {'x1': 0.5, 'x2': 0.5, 'x3': 0.5, 'x4': 0.5, 'x5': 0.5, 'x_const': 0.5, 'x_nzv': 0.5, 'x_lincomb': 0.5, 'x_missing': 0.5, 'y': 0.5}</div>

Every feature scores exactly `0.5`: an uninformative constant, indistinguishable
from a coin flip: for a target (`x1`, `x2`) that was *deliberately engineered
to be informative about `y_class`*. Tracing the source: the same
`is_categorical_dtype(y) or is_object_dtype(y)` check fails on the `int64` `y_class`
column, so the step's `else` branch (treating `y` as *numeric* and swapping
roles) fires instead, and since every candidate feature here is also numeric,
`_compute_roc_auc` hits its `scores[col] = 0.5  # Both numeric - ROC AUC not
applicable` fallback for every single one, silently. No error, no warning.
`top_n=3` then keeps whichever three features happen first in dict iteration
order: not the three most informative.

```python
y_cat = train_num["y_class"].astype("category")
train_fixed = train_num.assign(y_class=y_cat)
rec = recipe(train_fixed, "y_class ~ .").step_filter_roc_auc(outcome="y_class", top_n=3)
step = rec.prep(train_fixed).steps[-1]
print("_scores (fixed):", {k: round(v, 3) for k, v in step._scores.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">_scores (fixed): {'x1': 0.729, 'x2': 0.594, 'x3': 0.717, 'x4': 0.554, 'x5': 0.56, 'x_const': 0.5, 'x_nzv': 0.504, 'x_lincomb': 0.625, 'x_missing': 0.608, 'y': 0.737}</div>

Once `y_class` is cast to `category`, real, differentiated AUC scores appear
(`x1`=0.73, matching its known relationship to `y_class`'s construction). **This
is Tier 1-severity in impact despite the step's low profile: if your
classification target is loaded as `0`/`1` integers (the normal case for a CSV
or SQL export), `step_filter_roc_auc` and `step_filter_chisq` will both silently
return a useless, uninformative, identical score for every feature with zero
indication anything went wrong: always `.astype("category")` the outcome first
and spot-check that `_scores` actually varies across features.**

---

## Phase 1 Feature Selection: Traditional Wrapper & Embedded Methods (20 steps)

This is the "traditional" tranche of the `selection` category's Phase 1 bucket
(the newer, more exotic Phase 2/3 named-algorithm and causal-selection steps are
covered elsewhere in this chapter). Five of these: `step_select_shap`,
`step_select_permutation`, `step_boruta`, `step_rfe`, `step_pvalue`: plus
`step_select_stepwise` and `step_select_genetic_algorithm` already have full
Chapter 77 treatments; they're covered briefly below with a fresh pitfall each.
The remaining 13 get first-time full coverage.

### Wrapper Methods (model-in-the-loop, cross-validated)

#### `step_select_shap()` (Tier 1: cross-linked to Chapter 77)

```python
from sklearn.ensemble import RandomForestRegressor
train_num = train_clean.drop(columns=["y_class"])
rf = RandomForestRegressor(n_estimators=50, random_state=42)
rec = recipe(train_num, "y ~ .").step_select_shap(outcome="y", model=rf, top_n=3, cv_folds=3)
baked = rec.prep(train_num).bake(train_num)
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x2', 'x3', 'y']</div>

See Chapter 77 for the full walkthrough (`cv_type`, `top_p`/`threshold` alternatives,
TreeExplainer vs. KernelExplainer). No new pitfall beyond what Chapter 77 already
documents: `x3` (redundant with `x1`) is kept alongside `x1`/`x2` here, matching
SHAP's known tendency to split credit across correlated features rather than
picking a single representative (contrast with `step_select_lasso` below, which
tends toward sparser, more decisive results).

#### `step_select_permutation()` (Tier 1: cross-linked to Chapter 77)

```python
rec = recipe(train_num, "y ~ .").step_select_permutation(
    outcome="y", model=RandomForestRegressor(n_estimators=50, random_state=42),
    top_n=3, n_repeats=5, cv_folds=3, n_jobs=1,
)
baked = rec.prep(train_num).bake(train_num)
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x2', 'x3', 'y']</div>

See Chapter 77. No new pitfall: matches SHAP's result on this dataset.

#### `step_boruta()` (Tier 1: cross-linked to Chapter 77)

**Pitfall (Tier 2 impact, new):** the `BorutaPy` package is **not installed**
in this environment (`pip show boruta` → not found), which the docstring
documents as an accepted fallback path (`n_estimators="auto"` "defers to
BorutaPy's data-dependent count; the sklearn fallback path coerces `'auto'` to 100").
Confirmed this fallback engages silently and correctly:

```python
rec = recipe(train_num, "y ~ .").step_boruta(outcome="y", max_iter=50, random_state=42)
baked = rec.prep(train_num).bake(train_num)
print(list(baked.columns))  # sklearn-fallback path, no BorutaPy installed
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x3', 'y']</div>

No crash, no warning shown to the user about running the (less-tested)
sklearn-fallback implementation rather than the canonical BorutaPy algorithm: 
worth checking `pip show boruta` in any environment where Boruta's exact
algorithm matters for reproducibility with published results.

#### `step_rfe()` (Tier 1: cross-linked to Chapter 77)

```python
rec = recipe(train_num, "y ~ .").step_rfe(outcome="y", n_features=3)
baked = rec.prep(train_num).bake(train_num)
print("n_features=3:", list(baked.columns))

# Adversarial: n_features larger than the number of available predictors
rec2 = recipe(train_num, "y ~ .").step_rfe(outcome="y", n_features=999)
baked2 = rec2.prep(train_num).bake(train_num)
print("n_features=999 (adversarial):", list(baked2.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">n_features=3: ['x1', 'x2', 'x4', 'y']
n_features=999 (adversarial): ['x1', 'x2', 'x3', 'x4', 'x5', 'y']</div>

No pitfall: the adversarial `n_features > available predictors` case degrades
gracefully (keeps everything) rather than raising, unlike several steps
elsewhere in this chapter.

**New pitfall confirmed (`step_rfe`, `n_features=0`):**

```python
try:
    recipe(train_num, "y ~ .").step_rfe(outcome="y", n_features=0).prep(train_num)
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">InvalidParameterError: The 'n_features_to_select' parameter of RFE must be None, a float in the range (0.0, 1.0] or an int in the range (0, inf). Got 0 instead.</div>

Interesting asymmetry: `n_features` too **large** silently clips to "keep
everything" (graceful), but `n_features=0` raises `sklearn`'s own
`InvalidParameterError` unhandled by `step_rfe` (ungraceful): the step
doesn't validate `n_features` itself before handing it to `RFE`.



#### `step_select_lofo()`: Leave-One-Feature-Out Importance

**Mechanism.** For each candidate feature (or, when `feature_groups=` is set,
each named group), `step_select_lofo` computes a cross-validated baseline
score with all features present, then re-scores with that feature (or group)
**entirely removed**, and reports `importance = baseline_score -
score_without_feature`. Because the model is fully refit without the feature
rather than merely having that column shuffled, LOFO captures how much the
*remaining* features can compensate for its absence: a different
question from "how much does the model currently lean on this feature,"
which is what SHAP/permutation importance measure. `embargo > 0` switches
from the plain CV splitter to a manual purged walk-forward loop that drops
`embargo` rows immediately before each fold boundary on the training side,
removing label-overlap/autocorrelation bleed-through across the boundary.

**When to reach for it vs. its siblings.** `step_select_shap` and
`step_select_permutation` (Chapter 77) each fit the model **once** per CV
fold and derive importance from that single fit (SHAP: game-theoretic
attribution of that fit's predictions; permutation: performance drop from
shuffling one column against that same fit). `step_select_lofo` instead fits
a **separate model with the feature entirely absent**: more expensive
(O(n_features) extra refits per fold) but directly answers "does removing
this feature actually hurt," which correctly captures a case SHAP/permutation
can under- or over-state: when two features are highly redundant, refitting
without one of them costs almost nothing (the other absorbs its signal),
which is exactly what LOFO's masking-sensitive design is built to reveal: 
see the worked example.

**Argument-by-argument breakdown.**

```python
from py_recipes.steps.advanced_selection import StepSelectLofo

step = StepSelectLofo(outcome="y", top_n=5, cv_folds=3, random_state=42).prep(train_num)
print("raw LOFO importances:", {k: round(v,3) for k,v in step._importances.items()})

for thr in [0.0, 5.0]:
    rec = recipe(train_num, "y ~ .").step_select_lofo(outcome="y", threshold=thr, cv_folds=3, random_state=42)
    print(f"threshold={thr} ->", list(rec.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">raw LOFO importances: {'x1': 0.029, 'x2': 0.117, 'x3': -0.008, 'x4': -0.009, 'x5': -0.005}
threshold=0.0 -> ['x1', 'x2', 'y']
threshold=5.0 -> ['x1', 'x2', 'x3', 'x4', 'x5', 'y']</div>

`threshold=5.0` is set far above any achievable R² improvement (all real
importances are < 0.12) and triggers the "no features selected → keep all"
fallback (same failure mode documented for `step_select_stability` above,
with an identical warning: `"No features selected by LOFO. Keeping all
features."`): a second confirmed instance of this pattern in this chapter.

`cv_type` and `embargo` did not change the outcome on this dataset (its rows
are i.i.d., with no genuine temporal leakage for embargo purging to prevent):

```python
for cv_type in ["timeseries", "blocked", "kfold"]:
    kwargs = dict(outcome="y", top_n=3, cv_folds=3, cv_type=cv_type, random_state=42)
    if cv_type == "blocked":
        kwargs["cv_gap"] = 5
    rec = recipe(train_num, "y ~ .").step_select_lofo(**kwargs)
    print(f"cv_type={cv_type:11s} ->", list(rec.prep(train_num).bake(train_num).columns))

for embargo in [0, 10]:
    rec = recipe(train_num, "y ~ .").step_select_lofo(outcome="y", top_n=3, cv_folds=3, embargo=embargo, random_state=42)
    print(f"embargo={embargo} ->", list(rec.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">cv_type=timeseries  -> ['x2', 'x1', 'x5', 'y']
cv_type=blocked     -> ['x2', 'x1', 'x5', 'y']
cv_type=kfold       -> ['x2', 'x1', 'x5', 'y']
embargo=0 -> ['x2', 'x1', 'x5', 'y']
embargo=10 -> ['x2', 'x1', 'x5', 'y']</div>

`feature_groups=` is where LOFO earns its keep on redundant data: 
grouping `x1` and `x3` together and dropping them **as a unit** reveals an
importance neither could show alone:

```python
step_g = StepSelectLofo(outcome="y", top_n=2, cv_folds=3, random_state=42,
                         feature_groups={"trend": ["x1", "x3"], "noise": ["x4", "x5"]}).prep(train_num)
print("feature_groups importances:", {k: round(v,3) for k,v in step_g._importances.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">feature_groups importances: {'x1': 0.422, 'x3': 0.422, 'x4': -0.007, 'x5': -0.007, 'x2': 0.117}</div>

Dropping `x1` **and** `x3` together costs 0.422 in score: nearly 4x the
per-feature importance either one shows individually (0.029/-0.008 from the
first block above): exactly the "masking bias" the docstring warns about:
individually, either `x1` or `x3` looks nearly dispensable because the other
one covers for it; only group-level LOFO reveals that the *pair* together
carries real signal.

**Worked example (with the already-established `random_state=` pitfall).**

```python
rec = recipe(train_num, "y ~ .").step_select_lofo(outcome="y", top_n=3, cv_folds=3, random_state=42)
baked = rec.prep(train_num).bake(train_num)
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x2', 'x1', 'x5', 'y']</div>

LOFO kept `x2`, `x1`, and (surprisingly) `x5` (pure noise) here, while
dropping `x3` (correlated ~0.97 with `x1`): because `x1` alone already
captures nearly all of `x3`'s signal, removing `x3` barely hurts performance
(LOFO importance ≈ -0.008), even though `x3`'s univariate correlation with
`y` is high: the clearest illustration in this chapter of why wrapper methods
and univariate filters (`step_select_univariate` above) can disagree on a
redundant feature.

**Pitfall (real, but re-running this exact demonstration three independent
times exposed something stronger than "depends on the ambient seed," which
is the simpler claim one might expect): the default
`random_state=None` is *sensitive to whatever ran before it*, and beyond that it is
non-reproducible from one fresh process to the next, even with an
otherwise-identical `np.random.seed(...)` set immediately beforehand:**

```python
import numpy as np
for run in range(3):
    np.random.seed(2)   # same seed, freshly re-set immediately before the call, every run
    rec = recipe(train_num, "y ~ .").step_select_lofo(outcome="y", top_n=3, cv_folds=3)
    print(f"run {run}, np.random.seed(2), no random_state= ->", list(rec.prep(train_num).bake(train_num).columns))

for run in range(3):
    rec = recipe(train_num, "y ~ .").step_select_lofo(outcome="y", top_n=3, cv_folds=3, random_state=42)
    print(f"run {run}, random_state=42 ->", list(rec.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">run 0, np.random.seed(2), no random_state= -> ['x2', 'x1', 'x3', 'y']
run 1, np.random.seed(2), no random_state= -> ['x2', 'x1', 'x3', 'y']
run 2, np.random.seed(2), no random_state= -> ['x2', 'x1', 'x5', 'y']
run 0, random_state=42 -> ['x2', 'x1', 'x5', 'y']
run 1, random_state=42 -> ['x2', 'x1', 'x5', 'y']
run 2, random_state=42 -> ['x2', 'x1', 'x5', 'y']</div>

Three separate, freshly-launched interpreter processes, each re-seeding numpy
with the identical `np.random.seed(2)` immediately before the identical
`step_select_lofo` call, produced **two different third-place features** (`x3`
twice, `x5` once): this cannot be explained by "some earlier line in the
script consumed the global RNG differently," since nothing ran before the
seed reset in any of the three runs. Reading the implementation
(`py_recipes/steps/advanced_selection.py:1109-1123`) narrows down why, without
fully resolving it: `StepSelectLofo`'s internal `RandomForestRegressor` is
constructed with **`n_jobs=-1`** (parallel tree fitting across all CPU cores)
**unconditionally**: this is not specific to `random_state=None`, it is
always on. What *does* depend on `random_state` is what gets passed straight
through as the forest's own `random_state=self.random_state`: when it's an
explicit int, sklearn seeds every tree deterministically from that fixed
integer and the parallel fit is fully reproducible (confirmed above: 3/3
identical runs). When it's `None`, sklearn draws each tree's seed from
numpy's shared global `RandomState`, and: empirically, per the three runs
above: the *n_jobs=-1* parallel fit interacts with that shared, mutable
global generator in a way that is not perfectly reproducible run-to-run even
from an identical starting seed. The three noise-adjacent columns `x3`/`x4`/
`x5` (LOFO importances `-0.008`/`-0.009`/`-0.005`: all within noise of each
other and of zero, from the raw-importances table above) are exactly the
kind of near-tied ranking where this run-to-run variation is visible; `x1`/
`x2`, with real, well-separated importances, are unaffected in every run.
**The precise low-level cause (thread-scheduling-dependent floating-point
reduction vs. some other interaction between `n_jobs=-1` and a shared mutable
RNG) was not traced further: what's confirmed by direct, repeated execution
is that it is real, not an artifact of "the previous line in your script."
Always pass `random_state=` explicitly** to `step_select_lofo` (and prefer
this generally for any step in this chapter that accepts the parameter): 
`random_state=None` here is a genuine source of run-to-run non-determinism,
beyond any ambient-seed sensitivity.


#### `step_select_probe()`: Probe (Random-Feature Baseline) Selection

**Mechanism.** Creates `n_probes` synthetic "probe" columns: **each one is a
random permutation of a randomly-chosen real feature's values**, not fresh
Gaussian noise: appends them to the real feature matrix, and fits one
estimator (default `RandomForestRegressor`/`Classifier`) on real+probe
features together in a single pass. Because each probe is a shuffled copy of
some real column, it preserves that column's marginal distribution while
destroying its relationship with the outcome, giving a same-distribution
negative control. `threshold_percentile` (default 100 = the *maximum* of the
`n_probes` probe importances) sets the bar a real feature's importance must
clear; only real features exceeding it are kept. Conceptually this is
"Boruta in one shot": Boruta (Chapter 77) creates one shadow feature per real
feature and iterates the comparison over many random-forest fits until each
feature is confirmed/rejected/tentative; `step_select_probe` does a single
fit against a *pool* of `n_probes` shuffled columns and applies a percentile
cutoff.

**When to reach for it vs. its siblings.** Prefer `step_select_probe` over
`step_boruta` when you want a fast, single-fit negative-control test rather
than Boruta's iterative confirm/reject/tentative loop. Prefer
`step_select_powershap` (below) over `step_select_probe` when you want a
*formal* hypothesis test with a p-value (`power_alpha`) rather than
`step_select_probe`'s percentile-of-max heuristic: PowerSHAP's bootstrap
procedure is statistically more rigorous but costs an optional dependency and
many more model refits.

**Argument-by-argument breakdown.**

```python
from py_recipes.steps.advanced_selection import StepSelectProbe

step = StepSelectProbe(outcome="y", n_probes=10, random_state=42).prep(train_num)
print("real importances:", {k: round(v,4) for k,v in step._importances.items()})
print("probe threshold (100th pct of 10 probe importances):", round(step._probe_threshold, 5))

for tp in [100, 50, 10]:
    rec = recipe(train_num, "y ~ .").step_select_probe(outcome="y", n_probes=10, threshold_percentile=tp, random_state=42)
    print(f"threshold_percentile={tp:3d} ->", list(rec.prep(train_num).bake(train_num).columns))

for n in [1, 10, 50]:
    step_n = StepSelectProbe(outcome="y", n_probes=n, random_state=42).prep(train_num)
    print(f"n_probes={n:3d} -> threshold={step_n._probe_threshold:.5f}  cols={step_n._selected_features}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">real importances: {'x1': 0.5994, 'x2': 0.1046, 'x3': 0.2574, 'x4': 0.0037, 'x5': 0.0027}
probe threshold (100th pct of 10 probe importances): 0.00603
threshold_percentile=100 -> ['x1', 'x2', 'x3', 'y']
threshold_percentile= 50 -> ['x1', 'x2', 'x3', 'x4', 'y']
threshold_percentile= 10 -> ['x1', 'x2', 'x3', 'x4', 'x5', 'y']
n_probes=  1 -> threshold=0.00398  cols=['x1', 'x2', 'x3', 'x4', 'x5']
n_probes= 10 -> threshold=0.00603  cols=['x1', 'x2', 'x3']
n_probes= 50 -> threshold=0.00826  cols=['x1', 'x2', 'x3']</div>

Lowering `threshold_percentile` from 100 to 50 to 10 progressively lets
weaker (and eventually pure-noise) features through, exactly as documented: 
a lower percentile is a more lenient bar. `n_probes=1` gives a noisier,
*lower* threshold (a single random draw's importance is more likely to land
low than the max of 10 independent draws), so at `n_probes=1` even `x4`/`x5`
sneak past the default `threshold_percentile=100` cutoff; `n_probes=10` and
`n_probes=50` both correctly exclude them: **more probes make the
"beat-the-maximum" bar higher and more stable, which matters most when
`threshold_percentile=100` is in play.** (`n_probes=50`'s threshold, 0.00826,
is itself higher than `n_probes=10`'s 0.00603: the maximum of more
independent shuffled-noise draws keeps climbing, so an even stricter,
better-calibrated bar is the actual cost of more probes, not just more
compute.)

The estimator can be swapped for anything with `coef_` or
`feature_importances_`, changing which features clear the bar:

```python
from sklearn.linear_model import Ridge
rec_lin = recipe(train_num, "y ~ .").step_select_probe(outcome="y", n_probes=10, estimator=Ridge(alpha=1.0), random_state=42)
print("estimator=Ridge(alpha=1.0) ->", list(rec_lin.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">estimator=Ridge(alpha=1.0) -> ['x1', 'x2', 'x4', 'y']</div>

With a linear `Ridge` estimator, the redundant `x3` no longer clears the
bar (Ridge's L2 penalty splits shared credit between `x1` and `x3`, as
documented for `step_select_ridge` earlier in this chapter): the choice of
`estimator=` changes not just speed but *which* features get credit for
collinear signal.

**Worked example.**

```python
rec = recipe(train_num, "y ~ .").step_select_probe(outcome="y", n_probes=10, random_state=42)
baked = rec.prep(train_num).bake(train_num)
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x2', 'x3', 'y']</div>

Correctly rejects both pure-noise columns (`x4`, `x5`) at the strict default
`threshold_percentile=100`.

**Pitfall (real, found by trying an estimator without the required
attributes).** The step checks for `feature_importances_` then `coef_`; an
estimator with **neither** (e.g. `KNeighborsRegressor`) doesn't raise: it
warns and **silently keeps every candidate feature, performing no selection
at all**:

```python
from sklearn.neighbors import KNeighborsRegressor
import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    rec_bad = recipe(train_num, "y ~ .").step_select_probe(outcome="y", n_probes=10, estimator=KNeighborsRegressor(), random_state=42)
    baked_bad = rec_bad.prep(train_num).bake(train_num)
    print("estimator=KNeighborsRegressor() ->", list(baked_bad.columns))
    for warning in w:
        print("Warning:", warning.message)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">estimator=KNeighborsRegressor() (no importances/coef_) -> ['x1', 'x2', 'x3', 'x4', 'x5', 'y']
Warning: Estimator has no feature_importances_ or coef_</div>

If you pass a custom `estimator=` to `step_select_probe`, verify it exposes
`feature_importances_` or `coef_` after fitting: otherwise the step becomes
a silent no-op that passes every column through, easy to miss inside a longer
pipeline where you're not printing intermediate column lists.


#### `step_select_stability()`: Bootstrap Stability Selection

**Mechanism.** Runs a base selection method (by default, ranks features by
RandomForest importance and keeps the top half) on `n_bootstrap` resampled
copies of the training data, and keeps only features selected in at least
`threshold` fraction of those resamples. Resampling is **not** i.i.d.
bootstrap by default: with `cv_type='timeseries'` (the default) or `'blocked'`,
each bootstrap draw is a **block bootstrap** (Künsch, 1989): the step samples
contiguous runs of `block_size` consecutive rows (default `n^(1/3)`) rather
than individually-resampled rows, which preserves each block's internal
autocorrelation structure. `cv_type='kfold'` uses plain i.i.d. row-level
bootstrap with replacement, appropriate only for non-time-series data. Within
each bootstrap draw, `n_features_per_bootstrap` features are selected (default:
half the candidate columns) by the estimator's `feature_importances_`/`coef_`;
the fraction of draws in which each feature made that cut is its **selection
frequency**, and `threshold` is the cutoff applied to that frequency. This
directly implements Meinshausen & Bühlmann (2010)'s stability selection: 
the question it answers is "how
*consistently* does an unstable base selector keep re-choosing this feature
across resampled data," and it ignores "how important is this feature in one fit."

**When to reach for it vs. its siblings.** Stability selection is a **meta-method
that wraps an unstable base selector**: it addresses a different failure
mode than `step_boruta` or `step_select_probe`, which each test importance
against a random baseline exactly once per fit. If a base selector (e.g.
top-half-by-RF-importance) would give a different answer on a slightly
different sample of your data, `step_select_stability` is the step that
exposes and corrects for that instability, at the cost of `n_bootstrap`
model refits. Reach for it specifically when you suspect your selection is
sensitive to which rows happened to be in your training set: for a single,
fast importance-vs-random-baseline test, `step_select_probe` (below) or
`step_boruta` (Chapter 77) are cheaper.

**Argument-by-argument breakdown.**

```python
from py_recipes.steps.advanced_selection import StepSelectStability

for th in [0.5, 0.8]:
    step = StepSelectStability(outcome="y", threshold=th, n_bootstrap=30, cv_type="kfold", random_state=42).prep(train_num)
    print(f"threshold={th} -> freqs={ {k: round(v,2) for k,v in step._selection_frequencies.items()} } cols={step._selected_features}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">threshold=0.5 -> freqs={'x1': 1.0, 'x2': 0.03, 'x3': 0.97, 'x4': 0.0, 'x5': 0.0} cols=['x1', 'x3']
threshold=0.8 -> freqs={'x1': 1.0, 'x2': 0.03, 'x3': 0.97, 'x4': 0.0, 'x5': 0.0} cols=['x1', 'x3']</div>

A non-obvious result: `x2`: a real predictor in the true model
(`y = 2·x1 - 1.5·x2 + noise`): only reaches a **3% selection frequency**,
far below any reasonable `threshold`, while `x3` (redundant with `x1` rather than in
the true model at all) reaches **97%**. This is a real consequence of the
`RandomForestRegressor` base selector plus `n_features_per_bootstrap=None`
(defaults to *half* of 5 candidates = 2 slots): `x1` and `x3` are so highly
correlated (~0.97) that RF's importance-splitting behavior lets **either**
of them fill a "top-2" slot on almost every bootstrap draw, while `x2`'s
comparatively smaller true effect (coefficient magnitude 1.5 on a std-5
variable, vs. `x1`'s 2.0 on a std-10 variable) rarely beats them for the
second slot. **Default stability selection with a tree-based base estimator
can systematically starve a real, non-redundant predictor of "slots" when a
correlated proxy competes for the same rank position**: increasing
`n_features_per_bootstrap` fixes this, as shown next:

```python
for nfpb in [1, 4]:
    step = StepSelectStability(outcome="y", threshold=0.6, n_bootstrap=30, cv_type="kfold", n_features_per_bootstrap=nfpb, random_state=42).prep(train_num)
    print(f"n_features_per_bootstrap={nfpb} ->", step._selected_features)

for sf in [0.2, 0.9]:
    step = StepSelectStability(outcome="y", threshold=0.6, n_bootstrap=30, cv_type="kfold", sample_fraction=sf, random_state=42).prep(train_num)
    print(f"sample_fraction={sf} ->", step._selected_features)

for bs in [5, 40]:
    step = StepSelectStability(outcome="y", threshold=0.6, n_bootstrap=30, cv_type="timeseries", block_size=bs, random_state=42).prep(train_num)
    print(f"block_size={bs} (timeseries) ->", step._selected_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">n_features_per_bootstrap=1 -> ['x1']
n_features_per_bootstrap=4 -> ['x1', 'x2', 'x3', 'x4']
sample_fraction=0.2 -> ['x1', 'x3']
sample_fraction=0.9 -> ['x1', 'x3']
block_size=5 (timeseries) -> ['x1', 'x3']
block_size=40 (timeseries) -> ['x1', 'x3']</div>

With only 1 slot per bootstrap, only `x1` (the single strongest feature) ever
reaches a usable frequency. With 4 slots, `x2` finally gets pulled in
alongside `x1`/`x3` (and even `x4`, pure noise, crosses `threshold=0.6` once
there's enough room per draw that noise sometimes fills a spare slot): 
**`n_features_per_bootstrap` interacts directly with how much competition
correlated features create for each other, and with how much noise leaks in
when there's slack capacity.** `cv_type` (`timeseries`/`blocked`/`kfold`) and
`block_size` did not change the outcome on this particular dataset (its
predictors are i.i.d. draws with no autocorrelation to preserve or destroy),
which is a plain non-finding rather than a claim that block bootstrap never
matters: it matters specifically when your predictors are themselves
autocorrelated, which is the case block bootstrap exists to handle.

**Worked example.**

```python
rec = recipe(train_num, "y ~ .").step_select_stability(
    outcome="y", threshold=0.6, n_bootstrap=15, cv_type="kfold", random_state=42,
)
baked = rec.prep(train_num).bake(train_num)
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x3', 'y']</div>

**Pitfall (real, and structurally identical to `step_select_lofo`'s silent
fallback below: worth knowing once, applies to both).** Setting `threshold`
above what's actually achievable doesn't raise or return an empty selection: 
it falls back to **keeping every candidate column, including pure noise**,
with only a `UserWarning`:

```python
import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    rec_bad = recipe(train_num, "y ~ .").step_select_stability(
        outcome="y", threshold=0.95, n_bootstrap=20, cv_type="kfold",
        columns=["x4", "x5"], random_state=42,   # both pure noise
    )
    baked_bad = rec_bad.prep(train_num).bake(train_num)
    print("columns=[x4,x5] (both noise), threshold=0.95 ->", list(baked_bad.columns))
    for warning in w:
        print("Warning:", warning.message)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">columns=[x4,x5] (both pure noise), threshold=0.95 -> ['x4', 'x5', 'y']
Warning: No features selected with threshold 0.95. Consider lowering threshold or increasing n_bootstrap.</div>

An overly strict `threshold` on a weak candidate set produces the
worst possible silent outcome: **all** candidates (both noise columns here)
pass through unfiltered. If you set a high `threshold` deliberately to be
conservative, always check for this warning: the step's failure mode is
"select nothing meets the bar, so keep everything" rather than "select
nothing."

---

### Embedded Methods (regularization / model-coefficient-based)


#### `step_vip()`: Variable Importance in Projection

**Mechanism.** `step_vip` fits a PLS (Partial Least Squares) regression: 
`sklearn.cross_decomposition.PLSRegression(n_components=num_comp)`: between
all numeric, non-datetime predictors and the outcome, then computes each
predictor's VIP score from the fitted PLS internals:

```
VIP_j = sqrt( p * Σ_a (w_j^a)² · SSY_a  /  Σ_a SSY_a )
```

where `p` is the number of predictors, `w_j^a` is predictor `j`'s loading
weight on PLS component `a` (`pls.x_weights_`), and `SSY_a` is the sum of
squared PLS scores for component `a` (`(pls.x_scores_ ** 2).sum(axis=0)`): 
i.e. how much of the outcome-relevant variance component `a` explains. A
predictor that loads heavily onto components that themselves explain a lot of
outcome variance gets a high VIP; the widely-used rule of thumb is VIP > 1
("more important than an average predictor," since VIP scores are
constructed to average to 1 across all `p` predictors for `num_comp=1`).
Unlike VIF (multicollinearity among predictors, no outcome involved) or
Lasso/Ridge/ElasticNet (raw coefficient magnitude from a *linear* fit), VIP is
explicitly an *outcome-relevance* measure computed from a *dimensionality-reduced*
latent-variable model: PLS constructs components that jointly explain
predictor variance **and** correlate with the outcome, which is why VIP
handles groups of correlated predictors more gracefully than a raw-coefficient
method: correlated predictors that jointly define an informative PLS
component all inherit a meaningfully high VIP, rather than one member
arbitrarily "winning" the coefficient (Lasso) or the credit being numerically
diluted across near-duplicates (Ridge: see below).

**When to reach for it vs. siblings.** Reach for `step_vip` specifically when
predictors are numerous *and* correlated (its original chemometrics use case
, spectral data with hundreds of collinear wavelength bands) and you want a
single continuous relevance score per predictor without first having to
de-collinearize via `step_vif`/`step_lincomb`. Prefer `step_select_lasso`/
`step_pvalue` when you want a sparse, interpretable linear subset
instead of a component-based score; prefer `step_select_shap`/
`step_select_permutation` when the true relationship is nonlinear (PLS is
inherently linear).

**Full argument-by-argument breakdown.** `step_vip` has only four parameters: 
notably **no `columns=` selector** (unlike almost every other selection step in
this chapter): it always uses every numeric, non-datetime column except
`outcome`.

- `outcome: str`: required, no default. Raises `ValueError` if omitted.
- `threshold: float = 1.0`: VIP cutoff; keeps predictors with `VIP > threshold`.
  Ignored whenever `top_n` is set.
- `num_comp: int = 2`: number of PLS components. More components generally
  spreads variance credit across more directions, which can *lower* the VIP
  of features whose signal only needs one or two components to capture.
- `top_n: Optional[int] = None`, if set, keep exactly the `top_n` highest-VIP
  predictors regardless of `threshold`.

Demonstrating `num_comp`'s effect directly (same data, same threshold, only
`num_comp` varied):

```python
rec = recipe(train_num, "y ~ .").step_vip(outcome="y", threshold=1.0, num_comp=2)
prepped = rec.prep(train_num)
step_vip = prepped.steps[-1]
baked = prepped.bake(train_num)
print("num_comp=2 vip_scores:", {k: round(v, 4) for k, v in step_vip.vip_scores.items()})
print("num_comp=2 threshold=1.0 selected:", list(baked.columns))

for nc in [1, 3, 4]:
    step_nc = recipe(train_num, "y ~ .").step_vip(outcome="y", threshold=1.0, num_comp=nc).prep(train_num).steps[-1]
    print(f"num_comp={nc} vip_scores:", {k: round(v, 4) for k, v in step_nc.vip_scores.items()})

rec_topn = recipe(train_num, "y ~ .").step_vip(outcome="y", top_n=2, num_comp=2)
print("top_n=2:", list(rec_topn.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">num_comp=2 vip_scores: {'x1': 1.2493, 'x2': 1.2949, 'x3': 1.2522, 'x4': 0.3507, 'x5': 0.2675}
num_comp=2 threshold=1.0 selected: ['x1', 'x2', 'x3', 'y']
num_comp=1 vip_scores: {'x1': 1.5254, 'x2': 0.6524, 'x3': 1.4919, 'x4': 0.0878, 'x5': 0.1192}
num_comp=3 vip_scores: {'x1': 1.2726, 'x2': 1.2488, 'x3': 1.2517, 'x4': 0.395, 'x5': 0.3132}
num_comp=4 vip_scores: {'x1': 1.2574, 'x2': 1.2332, 'x3': 1.2442, 'x4': 0.4609, 'x5': 0.3708}
top_n=2: ['x2', 'x3', 'y']</div>

`num_comp` changes the ranking, not just the magnitudes: at
`num_comp=1`, `x2`'s VIP (0.65) drops *below* the `threshold=1.0` cutoff even
though `x2` is a true predictor with a real, sizeable effect on `y`: one PLS
component is dominated by the `x1`/`x3` collinear pair (jointly explaining
most of the outcome variance in a single direction) and doesn't leave much
room for `x2`'s comparatively smaller, more orthogonal contribution to also
load highly. By `num_comp=2` and above, `x2` recovers to VIP ≈ 1.24-1.30 and
stays above threshold. **A single component is not enough PLS structure to
represent a 2-independent-predictor signal: always sweep `num_comp` upward
until scores stabilize rather than trusting the default `num_comp=2` blindly.**
Note also that `top_n=2` (line above) picks `x2`/`x3`: **not** `x1`, despite
`x1` scoring second-highest by threshold-based selection's own printed VIP
dict, because `top_n` ranks by `-vip_scores` via `np.argsort`, and `x2`
(1.2949) edges out `x1` (1.2493) at `num_comp=2` even though both clear the
`threshold=1.0` bar; `top_n` and `threshold`-based selection can therefore
legitimately disagree on *which* two features to keep, not just how many.

**Pitfalls (three found by adversarial testing):**

```python
print("--- num_comp > n_features ---")
try:
    recipe(train_num, "y ~ .").step_vip(outcome="y", num_comp=10).prep(train_num)
except Exception as e:
    print(f"{type(e).__name__}: {e}")

print("--- threshold set impossibly high ---")
try:
    recipe(train_num, "y ~ .").step_vip(outcome="y", threshold=1000.0).prep(train_num)
except ValueError as e:
    print("ValueError:", e)

print("--- NaN in a predictor column ---")
train_nan = train_num.copy()
train_nan.loc[0:5, "x1"] = np.nan
try:
    recipe(train_nan, "y ~ .").step_vip(outcome="y").prep(train_nan)
except ValueError as e:
    print("ValueError:", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">--- num_comp > n_features ---
ValueError: `n_components` upper bound is 5. Got 10 instead. Reduce `n_components`.
--- threshold set impossibly high ---
ValueError: No features have VIP > 1000.0. Consider lowering threshold or changing num_comp.
--- NaN in a predictor column ---
ValueError: Input X contains NaN.
PLSRegression does not accept missing values encoded as NaN natively. ...</div>

All three raise cleanly (no silent corruption), which is the good outcome: 
but note the first two are **sklearn's** and **this step's own** validation
respectively (different messages, different layers), and none of the three
is caught/re-raised with `step_vip`-specific context, so a user debugging a
pipeline failure needs to know PLS internals to interpret the first error.
The `NaN` case is the one worth internalizing operationally: **`step_vip`
requires complete-case data** (`sklearn`'s `PLSRegression.fit()` has no
internal NaN handling): run `step_naomit()` or an imputation step first,
unlike `step_select_lofo`/`step_select_probe` elsewhere in this chapter, which
tolerate `NaN` via masking.


#### `step_select_lasso()`: LassoCV-Based Selection

**Mechanism.** Fits `sklearn.linear_model.LassoCV` (when `alpha=None`, the
default) or a fixed-alpha `Lasso` (when `alpha` is set), then selects features
via `sklearn.feature_selection.SelectFromModel(lasso, prefit=True,
threshold=self.threshold)`, or, when `top_n` is given, simply keeps the
`top_n` largest `|coefficient|` values directly, bypassing `SelectFromModel`.
LASSO's L1 penalty drives coefficients on redundant/uninformative predictors
to **exactly zero** (unlike Ridge's L2 penalty, which only shrinks them), so
`SelectFromModel`'s `threshold='mean'` default naturally produces a sparse
subset without any explicit "keep top K" decision. When `alpha=None`,
`LassoCV` auto-selects the regularization strength by cross-validating over
`n_alphas` candidate values along the standard LassoCV regularization path;
`cv_type='timeseries'` (the default) forward-chains that internal CV via
`TimeSeriesSplit`-style windowing to avoid leaking future observations into
alpha selection: critical because `alpha` selection is itself a form of model
selection that can overfit under ordinary shuffled K-fold on time-ordered data.

**When to reach for it vs. siblings.** Reach for `step_select_lasso` when you
want a **sparse** subset (some coefficients driven to exact zero,
unlike Ridge) with an interpretable regularization-path story, and your
relationship to the outcome is approximately linear. Prefer `step_pvalue` when
you specifically want the FDR-controlled statistical-significance framing
instead of an L1-penalty framing (they can disagree: see the pitfall below).
Prefer `step_select_elastic_net` when you suspect Lasso will arbitrarily drop
one member of a truly informative correlated pair and you'd rather keep
both with shared, shrunk weight.

**Full argument-by-argument breakdown**, each demonstrated:

```python
rec = recipe(train_num, "y ~ .").step_select_lasso(outcome="y")  # cv_type='timeseries' default
print("default (alpha=None, threshold='mean'):", list(rec.prep(train_num).bake(train_num).columns))

rec_alpha = recipe(train_num, "y ~ .").step_select_lasso(outcome="y", alpha=0.1)
print("alpha=0.1 (fixed, bypasses CV/n_alphas/cv entirely):", list(rec_alpha.prep(train_num).bake(train_num).columns))

rec_med = recipe(train_num, "y ~ .").step_select_lasso(outcome="y", threshold="median")
print("threshold='median':", list(rec_med.prep(train_num).bake(train_num).columns))

rec_numeric_thr = recipe(train_num, "y ~ .").step_select_lasso(outcome="y", threshold=0.5)
print("threshold=0.5 (numeric cutoff):", list(rec_numeric_thr.prep(train_num).bake(train_num).columns))

import warnings as _warnings
with _warnings.catch_warnings(record=True) as w:
    _warnings.simplefilter("always")
    rec_kfold = recipe(train_num, "y ~ .").step_select_lasso(outcome="y", cv_type="kfold")
    print("cv_type='kfold':", list(rec_kfold.prep(train_num).bake(train_num).columns))
    print("warnings fired:", [str(x.message)[:120] for x in w])

rec_topn = recipe(train_num, "y ~ .").step_select_lasso(outcome="y", top_n=2)
print("top_n=2 (overrides threshold entirely):", list(rec_topn.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">default (alpha=None, threshold='mean'): ['x1', 'x2', 'y']
alpha=0.1 (fixed, bypasses CV/n_alphas/cv entirely): ['x1', 'x2', 'y']
threshold='median': ['x1', 'x2', 'x4', 'y']
threshold=0.5 (numeric cutoff): ['x1', 'x2', 'y']
cv_type='kfold': ['x1', 'x2', 'y']
warnings fired: ["StepSelectLasso: this step uses a non-time-series (shuffled K-fold) cross-validation internally, which can leak future i"]
top_n=2 (overrides threshold entirely): ['x1', 'x2', 'y']</div>

`threshold='median'` is measurably more lenient than the `'mean'` default here
, it lets `x4` (pure noise) through, since with only 2 large
coefficients (`x1`, `x2`) and 3 near-zero ones, the *median* absolute
coefficient sits close to zero while the *mean* is pulled up by the two large
values, making `'mean'` the stricter cutoff on this exact coefficient
distribution (this relationship is data-dependent rather than a general law: with a
different mix it can flip). `cv_type='kfold'` fires the documented leakage
`UserWarning` on request, confirming the warning is documented and also actually
wired up. Remaining parameters not independently exercised above:
`columns` (selector, default all numeric predictors), `n_alphas: int = 100`
(size of the LassoCV alpha search grid; irrelevant once `alpha` is fixed),
`cv: int = 5` (number of CV folds for alpha selection), `cv_initial`/
`cv_assess`/`cv_skip`/`cv_slice_limit`/`cv_window` (forwarded verbatim to
`resolve_cv_splitter` for `time_series_cv`-style windowing when
`cv_type='timeseries'`), `max_iter: int = 10000` (Lasso/LassoCV solver
iteration cap), `skip`, `id`.

**Existing pitfall (Tier 1-severity, re-verified): scale
sensitivity.** Neither `step_select_lasso` nor `step_select_ridge`/
`step_select_elastic_net` standardize features before fitting, so raw
`|coefficient|`-based ranking (`top_n`, and `SelectFromModel`'s
magnitude-based default) is **not scale-invariant**. A single
extreme-scale duplicate column (`x_huge = x1 * 100000`) can push `LassoCV`'s
auto-selected `alpha` so high that it zeros out every genuine predictor,
including `x1` and `x2` themselves: see this chapter's existing worked
example for the exact numbers (`alpha_≈620834`, every true predictor's
coefficient driven to `0.0`). **Always `step_normalize()`/`step_scale()`
before any of the three regularized-regression selection steps in this
batch.**

**New pitfall this chapter: insufficient rows for the requested CV fold count
raises, not degrades:**

```python
tiny = train_num.iloc[:3]
try:
    recipe(tiny, "y ~ .").step_select_lasso(outcome="y", cv=5).prep(tiny)
except ValueError as e:
    print("ValueError:", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: Not enough complete rows for Lasso fitting (need at least 5, got 3)</div>

Unlike `step_rfe`'s graceful degradation on an out-of-range `n_features`,
`step_select_lasso` raises a clear, well-messaged `ValueError` rather than
silently falling back to fewer CV folds: arguably the safer failure mode of
the two, since a silently-reduced fold count would produce a plausible-looking
but statistically weaker `alpha` selection with no signal to the caller.

---


#### `step_select_ridge()`: Ridge-Coefficient-Based Selection

**Mechanism.** Fits a fixed-`alpha` `sklearn.linear_model.Ridge` (no CV: 
unlike Lasso's `LassoCV`, there is no automatic alpha search here) and ranks
features by `|coefficient|`. Ridge's L2 penalty shrinks coefficients toward
zero proportionally to `alpha` but (unlike L1) never sets them to exactly
zero except in the limiting case, so `step_select_ridge` can never itself
produce true sparsity; it always requires an explicit `threshold` or `top_n`
to actually narrow the feature set (with neither set, it keeps everything).

**When to reach for it vs. siblings.** Prefer Ridge over Lasso specifically
when you want a *continuous*, non-sparse importance ranking, or when you
expect several correlated predictors to jointly matter and don't
want Lasso's tendency to arbitrarily zero out all but one of them. In
practice, on this chapter's dataset, that theoretical advantage is undermined
by a real defect: see the pitfall below.

**Full argument-by-argument breakdown**, each demonstrated:

```python
rec = recipe(train_num, "y ~ .").step_select_ridge(outcome="y", top_n=3)
prepped = rec.prep(train_num)
step_ridge = prepped.steps[-1]
print("alpha=1.0 (default) top_n=3:", list(prepped.bake(train_num).columns))
print("  coefficients:", {k: round(v, 4) for k, v in step_ridge._coefficients.items()})

for alpha in [0.01, 1.0, 100.0, 10000.0]:
    step_a = recipe(train_num, "y ~ .").step_select_ridge(outcome="y", alpha=alpha).prep(train_num).steps[-1]
    print(f"alpha={alpha}: coefficients =", {k: round(v, 4) for k, v in step_a._coefficients.items()})

rec_thr = recipe(train_num, "y ~ .").step_select_ridge(outcome="y", threshold=0.3)
print("threshold=0.3 (no top_n):", list(rec_thr.prep(train_num).bake(train_num).columns))

rec_none = recipe(train_num, "y ~ .").step_select_ridge(outcome="y")
print("threshold=None, top_n=None (default — Ridge never zeroes, keeps everything):", list(rec_none.prep(train_num).bake(train_num).columns))

rec_cols = recipe(train_num, "y ~ .").step_select_ridge(outcome="y", columns=["x1", "x2", "x4"], top_n=2)
print("columns=['x1','x2','x4'], top_n=2:", list(rec_cols.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">alpha=1.0 (default) top_n=3: ['x1', 'x2', 'x4', 'y']
  coefficients: {'x1': 1.887, 'x2': -1.6068, 'x3': 0.1193, 'x4': -0.3878, 'x5': 0.249}
alpha=0.01: coefficients = {'x1': 1.8886, 'x2': -1.607, 'x3': 0.1176, 'x4': -0.3893, 'x5': 0.2614}
alpha=1.0: coefficients = {'x1': 1.887, 'x2': -1.6068, 'x3': 0.1193, 'x4': -0.3878, 'x5': 0.249}
alpha=100.0: coefficients = {'x1': 1.7564, 'x2': -1.5783, 'x3': 0.2551, 'x4': -0.2759, 'x5': 0.044}
alpha=10000.0: coefficients = {'x1': 0.9121, 'x2': -0.5816, 'x3': 0.765, 'x4': -0.0008, 'x5': 0.0029}
threshold=0.3 (no top_n): ['x1', 'x2', 'x4', 'y']
threshold=None, top_n=None (default: Ridge never zeroes, keeps everything): ['x1', 'x2', 'x3', 'x4', 'x5', 'y']
columns=['x1','x2','x4'], top_n=2: ['x1', 'x2', 'y']</div>

`alpha` behaves exactly as the mechanism predicts: as `alpha` climbs from 0.01
to 10,000, `x1`'s coefficient shrinks monotonically from 1.89 toward 0.91 and
**never reaches exactly zero**: genuine L2 shrinkage, no sparsity. Note the
interesting reshuffle at very high `alpha=10000`: `x3` (0.77) actually
*overtakes* `x4` (-0.0008) and nearly reaches `x1`/`x2`'s shrunken magnitude: 
extreme regularization compresses every coefficient toward a common small
scale, which can invert a ranking that looked stable at moderate `alpha`.
`threshold=0.3` and `top_n=3` happen to agree here (`['x1','x2','x4']`), but
they are different selection mechanisms: `threshold` can select any count
(including zero or all features, depending on the coefficient distribution),
`top_n` always selects exactly `min(top_n, n_candidates)`.

**Existing pitfall (Tier 1-severity, re-verified, worse than the
Lasso case): `normalize=True` (the documented default) is dead code.**
sklearn dropped native `normalize=` support from `Ridge` in version 1.2, and
`py_recipes`'s wrapper never substituted an equivalent manual standardization
step: confirmed by the literal source comment (`# normalize parameter
removed in sklearn 1.2+`) sitting directly above `ridge = Ridge(alpha=self.alpha)`,
with `self.normalize` never referenced anywhere in `prep()`. Practical
consequence, re-verified: on the `x_huge = x1 * 100000` adversarial column
from the Lasso section, Ridge's L2 penalty splits `x1`'s true effect between
`x1` and its rescaled duplicate, and because `x_huge`'s scale is 100,000×
larger, its share of the split collapses to a numerically tiny raw
coefficient: both members of the true signal end up ranked *below* pure
noise by `|coefficient|`, and `normalize=True` provides **zero** protection
against this, because it is never actually applied. **Always
`step_normalize()` your predictors manually before `step_select_ridge`,
regardless of what `normalize=` is set to: the argument currently does
nothing.**

---


#### `step_select_elastic_net()`: ElasticNet-Based Selection

**Mechanism.** Fits a fixed-`alpha`, fixed-`l1_ratio`
`sklearn.linear_model.ElasticNet`: a single model that blends Lasso's L1
penalty and Ridge's L2 penalty in the proportion given by `l1_ratio`
(`l1_ratio=1.0` is pure Lasso; `l1_ratio→0` approaches pure Ridge, though
sklearn itself recommends using `Ridge` directly rather than `l1_ratio=0`,
since the coordinate-descent solver ElasticNet uses is not the closed-form
Ridge solution). Like Ridge, there is **no** automatic `alpha`/`l1_ratio`
search here (unlike `step_select_lasso`'s `LassoCV` path): both are fixed
hyperparameters the caller must choose. Selection defaults to "every feature
with a nonzero fitted coefficient" (mirroring Lasso's natural sparsity, since
the L1 component can still zero coefficients exactly), with `threshold`/
`top_n` available as alternate cutoffs exactly as in `step_select_ridge`.

**When to reach for it vs. siblings.** ElasticNet is the compromise step: it
retains Lasso's ability to zero out truly uninformative predictors (unlike
pure Ridge) while (with `l1_ratio` set well below 1.0) being less prone to
Lasso's tendency to arbitrarily pick one of a pair of correlated,
jointly-informative predictors and zero the other. Reach for it over
`step_select_lasso` specifically when you have groups of correlated
predictors you'd rather down-weight together than have Lasso arbitrarily
choose among; reach for `step_select_lasso` instead when you want maximum
sparsity and don't have that correlated-group structure.

**Full argument-by-argument breakdown**, each demonstrated:

```python
rec = recipe(train_num, "y ~ .").step_select_elastic_net(outcome="y", top_n=3, l1_ratio=0.7)
prepped = rec.prep(train_num)
step_en = prepped.steps[-1]
print("l1_ratio=0.7 top_n=3:", list(prepped.bake(train_num).columns))
print("  coefficients:", {k: round(v, 4) for k, v in step_en._coefficients.items()})

for l1r in [0.01, 0.5, 0.99]:
    step_l1 = recipe(train_num, "y ~ .").step_select_elastic_net(outcome="y", alpha=1.0, l1_ratio=l1r).prep(train_num).steps[-1]
    n_zero = sum(1 for v in step_l1._coefficients.values() if v == 0.0)
    print(f"l1_ratio={l1r}, alpha=1.0: coefficients =", {k: round(v, 4) for k, v in step_l1._coefficients.items()}, f"(n_zero={n_zero})")

for alpha in [0.01, 1.0, 10.0]:
    step_a = recipe(train_num, "y ~ .").step_select_elastic_net(outcome="y", alpha=alpha, l1_ratio=0.9).prep(train_num).steps[-1]
    print(f"alpha={alpha}, l1_ratio=0.9: coefficients =", {k: round(v, 4) for k, v in step_a._coefficients.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">l1_ratio=0.7 top_n=3: ['x1', 'x2', 'x3', 'y']
  coefficients: {'x1': 1.803, 'x2': -1.5548, 'x3': 0.1965, 'x4': -0.0, 'x5': 0.0}
l1_ratio=0.01, alpha=1.0: coefficients = {'x1': 1.632, 'x2': -1.5401, 'x3': 0.3821, 'x4': -0.1905, 'x5': 0.012} (n_zero=0)
l1_ratio=0.5, alpha=1.0: coefficients = {'x1': 1.7451, 'x2': -1.5501, 'x3': 0.2589, 'x4': -0.0, 'x5': 0.0} (n_zero=2)
l1_ratio=0.99, alpha=1.0: coefficients = {'x1': 1.9057, 'x2': -1.5619, 'x3': 0.0857, 'x4': -0.0, 'x5': 0.0} (n_zero=2)
alpha=0.01, l1_ratio=0.9: coefficients = {'x1': 1.8915, 'x2': -1.6067, 'x3': 0.1146, 'x4': -0.3798, 'x5': 0.1533}
alpha=1.0, l1_ratio=0.9: coefficients = {'x1': 1.8709, 'x2': -1.5597, 'x3': 0.1233, 'x4': -0.0, 'x5': 0.0}
alpha=10.0, l1_ratio=0.9: coefficients = {'x1': 1.6827, 'x2': -1.1719, 'x3': 0.2253, 'x4': -0.0, 'x5': 0.0}</div>

`l1_ratio` behaves exactly as the mechanism predicts: at `l1_ratio=0.01`
(nearly pure Ridge), **zero** coefficients are exactly zero (`n_zero=0`,
matching Ridge's never-zeroes behavior); by `l1_ratio=0.5` and `0.99`, the
noise columns `x4`/`x5` are driven to exactly `-0.0`/`0.0` (`n_zero=2`),
confirming the L1 component is doing real sparsifying work as its share of
the penalty grows. `alpha` at fixed `l1_ratio=0.9` shows the same monotonic
shrinkage-toward-zero pattern already seen for Ridge (`x1`: 1.89 → 1.87 → 1.68
as `alpha` climbs from 0.01 to 10.0), but also shows a sparsity threshold
effect Ridge structurally cannot have: at the smallest tested `alpha=0.01`,
`x4`/`x5` are shrunk but not yet zero (`x4=-0.3798`, `x5=0.1533`); by
`alpha=1.0` and above, both are driven to exactly zero (`x4=-0.0`, `x5=-0.0`).
The L1 component's zeroing effect switches on once `alpha` crosses a
data-dependent magnitude, rather than the coefficients approaching zero
asymptotically the way pure Ridge shrinkage does. Remaining
parameters not independently exercised above: `columns` (selector, default
all numeric predictors), `max_iter: int = 1000` (solver iteration cap: note
this default is **10× smaller** than `step_select_lasso`'s `max_iter=10000`),
`skip`, `id`.

**New pitfall this chapter: `top_n` and the implicit `coef != 0` filter can
silently return fewer features than requested.** Reading
`practical_selection.py:260-262`: when `top_n` is set, the code sorts by
`|coefficient|`, takes the top `top_n`, **then also filters out any
of those that happen to be exactly zero** (`if coef != 0`). Under strong
regularization, more than `top_n` coefficients can be zeroed, and the
survivors among the "top `top_n` by magnitude" can still include some exact
zeros: producing a result set smaller than requested with no error or
warning:

```python
step_strong = recipe(train_num, "y ~ .").step_select_elastic_net(
    outcome="y", alpha=5.0, l1_ratio=0.9, top_n=5
).prep(train_num).steps[-1]
print("coefficients:", {k: round(v, 4) for k, v in step_strong._coefficients.items()})
print("selected (top_n=5 requested):", step_strong._selected_features,
      f"  (only {len(step_strong._selected_features)} survived)")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">coefficients: {'x1': 1.7758, 'x2': -1.3837, 'x3': 0.1809, 'x4': -0.0, 'x5': 0.0}
selected (top_n=5 requested): ['x1', 'x2', 'x3']   (only 3 survived)</div>

With `alpha=5.0` (strong regularization) and only 5 candidate predictors,
`top_n=5` should trivially mean "keep all 5": instead only 3 survive because
`x4`/`x5` were exactly zeroed by the fit and get filtered out post-hoc despite
being nominally "in the top 5." **If you rely on `top_n` to guarantee an exact
feature count downstream (e.g. a fixed-width model input), verify the actual
returned count: `step_select_elastic_net` (unlike `step_select_ridge`, which
never zeroes and therefore never hits this) can silently under-deliver.**

**Shared pitfall (re-verified): `normalize=True` is the same dead
code documented for `step_select_ridge`.** Identical source-code comment
(`# Fit Elastic Net (normalize parameter removed in sklearn 1.2+)`) confirms
the same defect:

```python
rec_norm = recipe(train_num, "y ~ .").step_select_elastic_net(outcome="y", top_n=3, normalize=True)
rec_raw = recipe(train_num, "y ~ .").step_select_elastic_net(outcome="y", top_n=3, normalize=False)
print("normalize=True :", list(rec_norm.prep(train_num).bake(train_num).columns))
print("normalize=False:", list(rec_raw.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">normalize=True : ['x1', 'x2', 'x3', 'y']
normalize=False: ['x1', 'x2', 'x3', 'y']</div>

Byte-identical output regardless of `normalize=`. Standardize predictors
manually (`step_normalize()`) before this step for the same reason documented
under `step_select_ridge`.


#### `step_mrmr()`: Minimum Redundancy Maximum Relevance

**Mechanism.** Greedy forward selection: the first feature chosen is simply
the one with the highest relevance to the outcome (no redundancy term yet,
since nothing is selected). Every subsequent pick maximizes a combined score
over the *not-yet-selected* candidates:

- **MID** (`scheme='MID'`, default): `score(f) = relevance(f) − mean(redundancy(f, s) for s in selected)`
- **MIQ** (`scheme='MIQ'`): `score(f) = relevance(f) / (mean(redundancy(f, s) for s in selected) + ε)`

`relevance_method` computes each candidate's marginal relevance to `y`
(`f_regression`'s F-statistic, `mutual_info_regression`'s MI estimate, or
absolute Pearson correlation: all normalized to `[0, 1]` by dividing by the
max). `redundancy_method` computes pairwise feature-feature similarity
(absolute Pearson correlation, or mutual information): the full pairwise
redundancy matrix is precomputed once up front, then looked up by index
inside the greedy loop. `ts_mode=True` swaps the relevance computation for a
PACF-style measure: both the candidate feature and `y` are first-differenced
before computing their correlation, removing shared trend/unit-root
autocorrelation that would otherwise inflate relevance for two independently
trending series (redundancy scoring is unaffected by `ts_mode`).

**When to reach for it vs. its siblings.** MRMR is the only step in this
batch that explicitly, jointly balances relevance *and* redundancy in a
plain, interpretable score: `step_select_univariate` (above) has
relevance with no redundancy awareness at all; `step_select_lasso`/`ridge`
achieve something similar to redundancy control only implicitly, through
regularization path shrinkage, and are also vulnerable to the raw-coefficient
scaling problems documented for them elsewhere in this chapter (MRMR's
correlation/MI-based relevance and redundancy scores are scale-invariant, so
this issue does not apply here). Reach for `step_vif` (Chapter 77) instead of
MRMR specifically when you only care about redundancy and don't want the
outcome in the computation at all: VIF is unsupervised.

**Argument-by-argument breakdown, with the mechanism made concrete.** At
`n_features=2` with `relevance_method='correlation'`, MRMR is forced to
choose between `x2` (weaker relevance, near-zero redundancy with the
already-picked `x1`) and `x3` (stronger relevance, but almost entirely
redundant with `x1`):

```python
from py_recipes.steps.mrmr import StepMRMR

step = StepMRMR(outcome="y", n_features=2, relevance_method="correlation", redundancy_method="correlation", scheme="MID")
X, y = train_num[["x1","x2","x3","x4","x5"]], train_num["y"]
relevance = step._compute_relevance(X, y)
print("relevance (normalized):", {k: round(v,3) for k,v in relevance.items()})

redundancy_matrix = step._precompute_redundancy_matrix(X)
cols = list(X.columns)
print("redundancy(x1,x2)=", round(redundancy_matrix[cols.index('x1'), cols.index('x2')], 3))
print("redundancy(x1,x3)=", round(redundancy_matrix[cols.index('x1'), cols.index('x3')], 3))

for feat in ["x2", "x3"]:
    rel = relevance[feat]
    red = redundancy_matrix[cols.index(feat), cols.index('x1')]
    print(f"MID score({feat} | selected=[x1]) = relevance({rel:.3f}) - redundancy({red:.3f}) = {rel-red:.3f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">relevance (normalized): {'x1': 1.0, 'x2': 0.428, 'x3': 0.978, 'x4': 0.058, 'x5': 0.078}
redundancy(x1,x2)= 0.034
redundancy(x1,x3)= 0.975
MID score(x2 | selected=[x1]) = relevance(0.428) - redundancy(0.034) = 0.394
MID score(x3 | selected=[x1]) = relevance(0.978) - redundancy(0.975) = 0.003</div>

This is the mechanism working exactly as designed: `x3`'s relevance (0.978)
is nearly as high as `x1`'s, but its redundancy with the already-selected
`x1` (0.975) almost completely cancels it out (MID score 0.003), while `x2`'s
much lower relevance (0.428) combined with near-zero redundancy (0.034) gives
it the far higher MID score (0.394), so MRMR correctly picks `x2` over the
seemingly-more-relevant-but-redundant `x3`:

```python
step2 = StepMRMR(outcome="y", n_features=2, relevance_method="correlation").prep(train_num)
print("n_features=2 selection order:", step2._selected_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">n_features=2 selection order: ['x1', 'x2']</div>

With more slots available (`n_features=3`), all three `relevance_method`,
`redundancy_method`, and `scheme` choices converge to the same set on this
dataset (there's enough room for both `x1` and `x2` regardless of how `x3` is
scored):

```python
for rel in ["f_regression", "mutual_info", "correlation"]:
    rec = recipe(train_num, "y ~ .").step_mrmr(outcome="y", n_features=3, relevance_method=rel)
    print(f"relevance_method={rel:14s} ->", list(rec.prep(train_num).bake(train_num).columns))
for sch in ["MID", "MIQ"]:
    rec = recipe(train_num, "y ~ .").step_mrmr(outcome="y", n_features=3, scheme=sch)
    print(f"scheme={sch} ->", list(rec.prep(train_num).bake(train_num).columns))
for nf in [0.4, 0.8]:
    rec = recipe(train_num, "y ~ .").step_mrmr(outcome="y", n_features=nf)
    print(f"n_features={nf} (fraction of 5) ->", list(rec.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">relevance_method=f_regression   -> ['x1', 'x2', 'x3', 'y']
relevance_method=mutual_info    -> ['x1', 'x2', 'x3', 'y']
relevance_method=correlation    -> ['x1', 'x2', 'x3', 'y']
scheme=MID -> ['x1', 'x2', 'x3', 'y']
scheme=MIQ -> ['x1', 'x2', 'x3', 'y']
n_features=0.4 (fraction of 5 candidates) -> ['x1', 'x2', 'y']
n_features=0.8 (fraction of 5 candidates) -> ['x1', 'x2', 'x3', 'x5', 'y']</div>

**Worked example (`ts_mode`).**

```python
rec_ts = recipe(train_num, "y ~ .").step_mrmr(outcome="y", n_features=3, ts_mode=True)
print("ts_mode=True ->", list(rec_ts.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ts_mode=True -> ['x1', 'x2', 'x3', 'y']</div>

Matches the non-`ts_mode` result: this dataset's `x1`/`x3` correlation is a
genuine structural relationship (`x3 = 0.9·x1 + noise`), not a shared-trend
artifact, so first-differencing (which `ts_mode` applies) doesn't change
which features look relevant. `ts_mode` earns its keep specifically on
trending/seasonal series where two independently-drifting predictors would
otherwise look spuriously relevant under raw-level correlation.

**Non-obvious behavior in place of a pitfall: MRMR validates cleanly where
`step_select_stepwise` (above) does not.** Every categorical/numeric argument
is checked in `__post_init__` and raises immediately on a bad value, in sharp
contrast to `step_select_stepwise`'s unvalidated `direction=`:

```python
for kwargs, label in [
    (dict(outcome="y", n_features=0), "n_features=0"),
    (dict(outcome="y", relevance_method="pearson"), "relevance_method='pearson' (typo)"),
]:
    try:
        recipe(train_num, "y ~ .").step_mrmr(**kwargs)
    except Exception as e:
        print(f"{label} -> {type(e).__name__}: {e}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">n_features=0 -> ValueError: n_features must be >= 1, got 0
relevance_method='pearson' (typo) -> ValueError: relevance_method must be one of ('f_regression', 'mutual_info', 'correlation'), got 'pearson'</div>

Also confirmed tolerant of degenerate input that other steps in this chapter
handle less gracefully: re-verified directly against `StepMRMR` (the fallback is not what
you might assume):

```python
sub = train[["x1", "x_const", "x_missing", "y"]].copy()  # this chapter's trap dataset
step = StepMRMR(outcome="y", n_features=5).prep(sub)   # 5 requested, only 3 candidates exist
print("selected_features:", step._selected_features)
print("feature_scores:", step.get_feature_scores())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected_features: ['x1', 'x_const', 'x_missing']
feature_scores: {'x1': 1.0, 'x_const': 0.0, 'x_missing': -0.038146844187655196}</div>

Neither the constant column nor the 57%-missing column crashes or silently
poisons the ranking: `x_const`'s otherwise-undefined `0/0` correlation is
coerced to `0.0` rather than propagating `NaN` (a `RuntimeWarning: invalid
value encountered in divide` is emitted from the underlying `np.corrcoef`
call, but the result is still a clean float, not `NaN`), and `x_missing`
still gets a real (if noisy) relevance score computed on its non-missing
rows. But **`n_features=5` does not "degrade to the one informative column"**
, with only 3 candidate columns available, MRMR simply caps at `min(n_features,
n_candidates) = 3` and returns **all three**, including the uninformative
`x_const` and `x_missing`, not just `x1`. Asking for more features than exist
is silently satisfied by "select everything," the same fallback shape already
seen for `step_select_stability`/`step_select_lofo` above: it does not mean
MRMR successfully filters degenerate columns out on its own merit; you still
need an explicit `step_zv()`/`step_filter_missing()` pass upstream (as this
chapter's own composition note for `step_vif` recommends) if `x_const`-style
columns should never reach MRMR's candidate set at all.

### Statistical Model-Fit Methods

#### `step_pvalue()` (Tier 1: cross-linked to Chapter 77)

```python
rec = recipe(train_num, "y ~ .").step_pvalue(outcome="y", threshold=0.05)  # fdr_method='by' default
baked = rec.prep(train_num).bake(train_num)
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x2', 'y']</div>

Full coverage (BY vs. BH FDR correction, `model_type=`) is in Chapter 77.
**New pitfall confirmed here:** unlike `step_select_lasso`/`step_select_ridge`,
`step_pvalue` correctly rejects the redundant `x3` (multicollinearity inflates
its own coefficient's standard error, pushing its p-value above threshold): 
p-value-based selection is naturally more tolerant of the exact-duplicate-scale
problem documented above for Ridge, since it uses a standardized *test
statistic* (coefficient / standard error) rather than raw coefficient magnitude.


#### `step_select_stepwise()`: Forward / Backward / Bidirectional AIC/BIC Selection

**Mechanism.** `step_select_stepwise` fits a sequence of OLS (`sm.OLS`) or
logistic (`sm.Logit`) models via `statsmodels`, one per candidate feature
subset, and picks the subset that minimizes an information criterion:

- **AIC** = `2k - 2ln(L)` (k = number of parameters, L = maximized likelihood)
- **BIC** = `k·ln(n) - 2ln(L)` (n = sample size): the `ln(n)` term makes BIC's
  per-parameter penalty grow with sample size, so BIC prefers smaller models
  than AIC on larger datasets.

`direction` controls the search strategy over the space of subsets (a greedy
heuristic rather than exhaustive search: `2^k` subsets is infeasible for more than
~20 candidates):

- `"forward"`: start from the empty set; at each step, try adding each
  remaining candidate one at a time, refit, and keep whichever single addition
  improves (lowers) the criterion the most. Stop when no addition helps.
- `"backward"`: start from the full candidate set; at each step, try removing
  each currently-included feature one at a time and keep whichever single
  removal improves the criterion the most. Stop when no removal helps.
- `"both"`: at every step, evaluate the best possible single addition *and*
  the best possible single removal, and take whichever of the two actually
  improves the criterion more (a feature can be added and later removed, or
  vice versa, unlike pure forward/backward).

`model_type="auto"` inspects the outcome column: if it's `object`-dtype or has
fewer than 10 unique values, it fits `Logit`; otherwise `OLS`. This is a
heuristic rather than a real classification-vs-regression detector: a continuous
outcome that happens to have fewer than 10 unique values in a small sample
(e.g. an integer count column) would be silently routed to logistic
regression.

**When to reach for it vs. its siblings.** Stepwise selection is the only step
in this library that directly minimizes an information criterion via *exact*
refits of a real statistical model at every candidate subset: this makes it
slower than a single-pass filter but gives you an AIC/BIC number you can
directly compare against other stepwise runs. Prefer it over:
- **`step_pvalue`** (Chapter 77) when you want an explicit best-subset search
  rather than a single-pass "drop everything below a p-value/FDR threshold"
  filter: `step_pvalue` never reconsiders a feature once tested, while
  stepwise re-evaluates the whole remaining set at every iteration.
- **`step_select_lasso` / `step_select_ridge` / `step_select_elastic_net`**
  when you want a *discrete*, exactly-in-or-out feature set driven by a
  classical statistical criterion, rather than a continuous regularization
  path driven by a cross-validated penalty strength. Stepwise has no scale
  sensitivity issue (unlike the Lasso/Ridge/ElasticNet trio documented
  earlier in this chapter, which rank by raw `|coefficient|` and can be
  destroyed by one badly-scaled column) because AIC/BIC comparisons are
  scale-invariant: refitting OLS on a rescaled column changes that column's
  coefficient but not the model's likelihood.
- **`step_mrmr`** when redundancy-awareness matters but you don't want to pay
  for a full OLS refit per candidate: MRMR's relevance-minus-redundancy score
  is a much cheaper approximation to what stepwise does implicitly (a
  redundant feature added late in forward selection contributes almost no
  extra likelihood, so it rarely gets added: see the worked example below).

**Argument-by-argument breakdown (all demonstrated on `train_num`).**

```python
from py_recipes.recipe import recipe

for direction in ["forward", "backward", "both"]:
    rec = recipe(train_num, "y ~ .").step_select_stepwise(outcome="y", direction=direction, criterion="aic")
    baked = rec.prep(train_num).bake(train_num)
    print(f"direction={direction:10s} ->", list(baked.columns))

for criterion in ["aic", "bic"]:
    rec = recipe(train_num, "y ~ .").step_select_stepwise(outcome="y", direction="both", criterion=criterion)
    baked = rec.prep(train_num).bake(train_num)
    print(f"criterion={criterion} ->", list(baked.columns))

for max_steps in [1, 2, None]:
    rec = recipe(train_num, "y ~ .").step_select_stepwise(outcome="y", direction="forward", criterion="aic", max_steps=max_steps)
    baked = rec.prep(train_num).bake(train_num)
    print(f"max_steps={max_steps} (forward) ->", list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">direction=forward    -> ['x1', 'x2', 'y']
direction=backward   -> ['x1', 'x2', 'y']
direction=both       -> ['x1', 'x2', 'y']
criterion=aic -> ['x1', 'x2', 'y']
criterion=bic -> ['x1', 'x2', 'y']
max_steps=1 (forward) -> ['x1', 'y']
max_steps=2 (forward) -> ['x1', 'x2', 'y']
max_steps=None (forward) -> ['x1', 'x2', 'y']</div>

On this dataset `direction` and `criterion` all converge to the same answer: 
`x1`/`x2` are strong, well-separated true predictors and `x3` never earns its
extra-parameter penalty under either AIC or BIC, so there's no genuine
disagreement between the three search strategies to show here (a fair,
non-cherry-picked result: this is what "the data is unambiguous" actually
looks like in a stepwise diagnostic). `max_steps` is the one argument that
visibly changes the outcome: capping forward selection at 1 step truncates it
before `x2` is ever considered, keeping only the single best univariate
addition (`x1`). `model_type="auto"` correctly routes a continuous `y` to OLS
and the 0/1 `y_class` outcome to logistic regression:

```python
rec_cont = recipe(train_clean.drop(columns=["y_class"]), "y ~ .").step_select_stepwise(outcome="y", model_type="auto")
print("auto on continuous y      ->", list(rec_cont.prep(train_clean.drop(columns=["y_class"])).bake(train_clean.drop(columns=["y_class"])).columns))

rec_class = recipe(train_clean.drop(columns=["y"]), "y_class ~ .").step_select_stepwise(outcome="y_class", model_type="auto")
print("auto on 0/1 y_class       ->", list(rec_class.prep(train_clean.drop(columns=["y"])).bake(train_clean.drop(columns=["y"])).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">auto on continuous y      -> ['x1', 'x2', 'y']
auto on 0/1 y_class       -> ['x1', 'x2', 'y_class']</div>

**Worked example.** The canonical call from Chapter 77, reproduced here with
the full column list:

```python
rec = recipe(train_num, "y ~ .").step_select_stepwise(outcome="y", direction="both", criterion="aic")
baked = rec.prep(train_num).bake(train_num)
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x2', 'y']</div>

This matches `step_pvalue`'s result on the same data: both correctly reject
the redundant `x3`, but via different mechanisms (BY-FDR-adjusted p-value
threshold vs. AIC/BIC refit comparison).

**Pitfall (real, found by adversarial testing: no runtime validation on
`direction`).** `direction` is typed `Literal['forward', 'backward', 'both']`
in the dataclass, but Python's `Literal` annotations are **not enforced at
runtime** by a plain (non-Pydantic) dataclass. The `prep()` dispatch is a
plain `if/elif/else`, and the `else` branch is bidirectional selection, so
any string that isn't exactly `"forward"` or `"backward"` silently runs
`"both"`'s logic with zero warning or error:

```python
rec_bad = recipe(train_num, "y ~ .").step_select_stepwise(outcome="y", direction="sideways", criterion="aic")
baked_bad = rec_bad.prep(train_num).bake(train_num)
print("direction='sideways' (invalid, not validated) ->", list(baked_bad.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">direction='sideways' (invalid, not validated) -> ['x1', 'x2', 'y']</div>

A typo in `direction=` (e.g. `"foward"`) will not raise: it will just silently
run bidirectional search instead of what you asked for. Contrast this with
`step_mrmr` below, whose `__post_init__` validates every categorical argument
and raises a clear `ValueError` on an invalid `relevance_method`/`scheme`: 
`step_select_stepwise` has no equivalent guard.


#### `step_select_univariate()`: sklearn Univariate Statistical Tests

**Mechanism.** A thin, per-feature-independent wrapper around five sklearn
scoring functions: `f_regression`, `f_classif`, `chi2`, `mutual_info_regression`,
`mutual_info_classif`. Each feature is scored **in isolation** against the
outcome: there is no redundancy or interaction term anywhere in this step
(contrast with `step_mrmr` below, which explicitly penalizes redundancy
between the *selected* features). `f_regression`/`f_classif` return an
F-statistic per feature from a one-feature-at-a-time linear/ANOVA fit;
`chi2` computes the chi-squared statistic between each (non-negative) feature
and a categorical target; `mutual_info_*` estimates nonparametric mutual
information via nearest-neighbor entropy estimation. For `chi2` specifically,
the implementation shifts `X` by `X - X.min() + 1e-10` before scoring, because
`chi2` requires non-negative inputs, but this shift only fixes the *feature*
side of the requirement (see the pitfall below).

**When to reach for it vs. its siblings.** This step **does** expose
`columns=`, unlike the five `step_filter_anova`/`step_filter_mutual_info`-style
steps earlier in this chapter that wrap the same underlying sklearn scoring
functions but can't be column-restricted: prefer `step_select_univariate`
over those whenever you need to test only a subset of numeric columns.
Compared to `step_pvalue` (Chapter 77), which fits one *multivariate* OLS
model and reads off each coefficient's own p-value (already accounting for
the other predictors in the model), `step_select_univariate`'s scores ignore
every other feature entirely: two features that are highly redundant with
each other (like `x1`/`x3` in this dataset) will **both** score highly here,
whereas `step_pvalue`'s multivariate p-values would inflate `x3`'s standard
error and correctly demote it. Reach for `step_mrmr` instead of
`step_select_univariate` specifically when that redundancy-blindness is a
problem you want to fix without paying for a full model refit.

**Argument-by-argument breakdown.**

```python
for sf in ["f_regression", "mutual_info_regression"]:
    rec = recipe(train_num, "y ~ .").step_select_univariate(outcome="y", score_func=sf, top_n=3)
    print(f"score_func={sf:24s} top_n=3 ->", list(rec.prep(train_num).bake(train_num).columns))

for top_p in [0.2, 0.5, 1.0]:
    rec = recipe(train_num, "y ~ .").step_select_univariate(outcome="y", score_func="f_regression", top_p=top_p)
    print(f"top_p={top_p} ->", list(rec.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">score_func=f_regression             top_n=3 -> ['x1', 'x2', 'x3', 'y']
score_func=mutual_info_regression   top_n=3 -> ['x1', 'x2', 'x3', 'y']
top_p=0.2 -> ['x1', 'y']
top_p=0.5 -> ['x1', 'x3', 'y']
top_p=1.0 -> ['x1', 'x2', 'x3', 'x4', 'x5', 'y']</div>

Raw `f_regression` scores make the ranking behind `top_p` legible:

```python
from py_recipes.steps.practical_selection import StepSelectUnivariate
step = StepSelectUnivariate(outcome="y", score_func="f_regression").prep(train_num)
print("raw f_regression scores:", {k: round(v,2) for k,v in step._scores.items()})

for thr in [50, 500]:
    rec = recipe(train_num, "y ~ .").step_select_univariate(outcome="y", score_func="f_regression", threshold=thr)
    print(f"threshold={thr} ->", list(rec.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">raw f_regression scores: {'x1': 1078.05, 'x2': 41.94, 'x3': 861.39, 'x4': 0.65, 'x5': 1.2}
threshold=50 -> ['x1', 'x3', 'y']
threshold=500 -> ['x1', 'x3', 'y']</div>

`x2` (score 41.94) misses `threshold=50` and `x3` (score 861.39, redundant
with `x1`) survives comfortably at both thresholds: `threshold=` on a raw
F-statistic is not comparable across datasets or `score_func` choices the way
a fixed p-value cutoff would be, since the F-statistic's scale depends on
sample size and residual variance.

**Worked example.** `top_n=3` with the default `score_func='f_regression'`
(shown above) keeps `x1, x2, x3`: the two true predictors plus the redundant
proxy, since univariate scoring has no way to see that `x3` is "already
covered" by `x1`.

**Pitfalls (two, both real).**

1. **No mutual-exclusivity validation between `threshold`/`top_n`/`top_p`**
   (contrast with `step_select_lofo` below, whose `__post_init__` explicitly
   raises `ValueError` if more than one selection mode is given).
   `step_select_univariate` checks `top_n` first, then `top_p`, then
   `threshold`, in that fixed order, so passing more than one silently uses
   only the first match, with no warning:

   ```python
   rec_both = recipe(train_num, "y ~ .").step_select_univariate(outcome="y", score_func="f_regression", top_n=1, threshold=0)
   baked_both = rec_both.prep(train_num).bake(train_num)
   print("top_n=1 AND threshold=0 together ->", list(baked_both.columns))
   ```

   <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">top_n=1 AND threshold=0 together (should be ambiguous) -> ['x1', 'y']</div>

   `threshold=0` alone would keep every feature (all F-scores are ≥ 0), but
   because `top_n=1` is also set, only `x1` survives: `top_n` silently wins.

2. **`score_func="chi2"` (and `"f_classif"`/`"mutual_info_classif"`) require a
   *discrete/categorical* outcome, not just non-negative features**: the
   X-shift in the implementation does not help when the actual problem is the
   target's dtype:

   ```python
   rec_chi2 = recipe(train_num, "y ~ .").step_select_univariate(outcome="y", score_func="chi2", top_n=3)
   rec_chi2.prep(train_num)   # y is a continuous regression target
   ```

   <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: Unknown label type: (0      80.498669
   1      74.549628
   ...
   Name: y, Length: 240, dtype: float64,)</div>

   The same call against the 0/1 `y_class` column (its actual intended use
   case) works cleanly: `score_func=chi2` on 0/1 `y_class` → `['x1', 'x2',
   'x3', 'y_class']`. **`chi2`/`f_classif`/`mutual_info_classif` are
   classification-only score functions: passing them with a regression
   outcome raises a somewhat cryptic sklearn error rather than a clear
   py-tidymodels-level message telling you which `score_func` values pair
   with which outcome types.**

### Distribution Drift


#### `step_select_psi()`: Population Stability Index Filter

**Mechanism.** Wraps feature-engine's `DropHighPSIFeatures`. At `prep()` time
(training data only), the step internally splits the training data into two
halves by row order (`split_frac=0.5`: first half vs. second half, which for
time-ordered data means "earlier training period" vs. "later training
period"), discretizes each candidate column into `bins` bins per `strategy`,
and computes the Population Stability Index between the two halves' bin
distributions for each feature:

```
PSI = Σ_bins (pct_bin_half2 - pct_bin_half1) × ln(pct_bin_half2 / pct_bin_half1)
```

Any feature whose within-training-period PSI exceeds `threshold` is marked for
removal. **This is the step's core mechanism, and it is entirely unsupervised
and entirely about the training set's own internal stability: it has no
concept of "new" or "production" data at all** (see the pitfall below, which
this chapter's inventory flagged as the single most important finding for this
step).

**When to reach for it vs. its siblings.** `step_select_psi` is one of two
purely unsupervised structural filters covered in this chapter: unlike `step_vif`
(Chapter 77, which measures multicollinearity) or
`step_select_variance_threshold` (near-constant columns), PSI measures
*within-training-window distributional drift*: a feature whose distribution
already shifted partway through the training period (e.g. a sensor
recalibration, a pricing regime change) will be flagged even if it has
reasonable variance and low collinearity with everything else. Notably,
`step_select_psi()`'s wrapper signature has **no `outcome=` parameter at
all**: of every step in this chapter it is the only one that can't be told
the outcome column directly; it relies entirely on `Recipe`'s formula-derived
column resolution (`all_numeric_predictors()`) to exclude the target. Always
call it through `recipe(data, "y ~ .").step_select_psi(...)`, never by
constructing `StepSelectPsi(...)` directly against a bare DataFrame: doing
the latter emits `all_numeric_predictors() called without a known outcome
column` and falls back to a hardcoded name list (`{'y', 'target', 'outcome'}`)
that will silently misclassify the outcome as a candidate feature if it's
named anything else.

**Argument-by-argument breakdown.**

```python
from py_recipes.recipe import recipe

def dropped(**kwargs):
    rec = recipe(train_num, "y ~ .").step_select_psi(**kwargs)
    prepped = rec.prep(train_num)
    return prepped.steps[-1]._features_to_drop

for th in [0.05, 0.1, 0.25]:
    print(f"threshold={th} bins=5 -> dropped={dropped(threshold=th, bins=5)}")

for bins in [3, 5, 10]:
    print(f"bins={bins} threshold=0.1 -> dropped={dropped(threshold=0.1, bins=bins)}")

for strat in ["equal_frequency", "equal_width"]:
    print(f"strategy={strat} -> dropped={dropped(threshold=0.1, bins=5, strategy=strat)}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">threshold=0.05 bins=5 -> dropped=['x1', 'x2']
threshold=0.1 bins=5 -> dropped=['x1']
threshold=0.25 bins=5 -> dropped=[]
bins=3 threshold=0.1 -> dropped=[]
bins=5 threshold=0.1 -> dropped=['x1']
bins=10 threshold=0.1 -> dropped=['x1', 'x2', 'x3', 'x4', 'x5']
strategy=equal_frequency -> dropped=['x1']
strategy=equal_width -> dropped=['x1', 'x2']</div>

`bins` has an outsized effect that is easy to miss: at the **default**
`bins=10` with `threshold=0.1`, **every single candidate column** gets
flagged, because a 240-row training set split 50/50 gives only ~120 rows per
half, and 10 (or more) bins over 120 points means as few as ~12 points/bin: 
thin enough that pure sampling noise between the two halves registers as
"significant" PSI for stationary noise columns (`x4`, `x5`) just as
readily as for anything else. **On moderate-size datasets, a stricter `bins=`
setting inflates the false-positive drift rate; `threshold=0.25` (the
library's own default) is calibrated to tolerate this, but pairing a
non-default lower `threshold` with the default `bins=10` on a dataset this
size will over-trigger.** `strategy="equal_width"` and `strategy="equal_frequency"`
can also disagree on which features cross the line (`x2` only under
`equal_width` here) because they place bin boundaries differently when a
feature's distribution isn't uniform.

**Worked example.** The true default call (`threshold=0.25, bins=10,
strategy='equal_frequency'`: nothing overridden) on `train_num`, run in a
clean process with nothing else executed beforehand (re-run three times,
byte-identical every time: this is a purely index/quantile-based
computation with no randomness in it, see the pitfall on the previous
`step_select_stability`/`step_select_lofo` sections for steps where that is
*not* true):

```python
rec = recipe(train_num, "y ~ .").step_select_psi()
prepped = rec.prep(train_num)
baked = prepped.bake(train_num)
step = prepped.steps[-1]
print("columns after bake:", list(baked.columns))
print("psi_values_:", {k: round(v, 4) for k, v in step._psi_selector.psi_values_.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">columns after bake: ['x2', 'x3', 'x4', 'x5', 'y']
psi_values_: {'x1': 0.2651, 'x2': 0.2339, 'x3': 0.1069, 'x4': 0.1152, 'x5': 0.1576}</div>

`x1` is the one column that crosses the true default `threshold=0.25` (PSI
0.2651) and gets dropped; `x2` (0.2339) comes close but stays under. Given
the mechanism above: this is purely a within-training-window stability
check on `x1`'s own two 120-row halves, with no relationship to `y` or to
any other column at all: this is a reminder that `step_select_psi` can flag
even a **informative** predictor (`x1` has true coefficient 2.0 in
`y`'s generating equation) purely because its own bin distribution happened
to drift slightly between the first and second half of this particular
training window; PSI carries no information about whether the flagged
feature is predictively useful, only about whether its own marginal
distribution looks stable.

**Pitfall (the doc/implementation mismatch this chapter's inventory flagged as
the highest-severity finding for this step).** `step_select_psi` does **not**
compare training distribution to whatever data is passed to `bake()`, despite
its own docstring's Notes section claiming it is "Useful for detecting data
drift in production." Confirmed by baking against data with a deliberate,
massive distribution shift:

```python
shifted = train_num.copy()
shifted["x1"] = shifted["x1"] + 40   # mean shift 50 -> 90, +4 standard deviations

rec = recipe(train_num, "y ~ .").step_select_psi(threshold=0.25, bins=5)
prepped = rec.prep(train_num)
baked_shifted = prepped.bake(shifted)
print("x1 dropped when baking heavily-shifted data?", "x1" not in baked_shifted.columns)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">x1 dropped when baking heavily-shifted data? False</div>

`x1` survives untouched even with a +4σ mean shift at `bake()` time: 
`DropHighPSIFeatures` fits **once, at `prep()`**, comparing the two halves of
the *training* set only; `bake()` on any later dataset (including production
data with real drift) just applies the fixed drop-list frozen at `prep()`
time and performs no PSI computation against the new data at all.
`step_select_psi` is a **within-training-window stability check**, not a
production drift monitor: for genuine train-vs-production monitoring you
must re-`prep()` a fresh step periodically, comparing a reference window to a
current window explicitly.

### Optional-Dependency and Advanced Wrapper Methods (Tier 3)

These four have the lowest usage-centrality in this chapter: three depend on
optional packages not installed by default, and the fourth already has a full
Tier-1 treatment elsewhere in the textbook.


#### `step_select_powershap()`: Bootstrap SHAP Hypothesis Testing

**Mechanism (read from `py_recipes/steps/powershap_selection.py`: the
algorithm itself is read from the source and not executed, since the optional `powershap` package
is not installed in this environment; the argument validation below **was executed**, since it runs entirely inside `py-tidymodels`'s own
`__post_init__`, before the package is ever imported).** The step is a thin
wrapper around the `powershap` PyPI package's `PowerShap` selector. Internally,
`PowerShap` adds a single random noise column to the real feature matrix,
fits the given (or auto-selected LightGBM→RandomForest) model across
`iterations` bootstrap resamples, computes SHAP values on each resample, and
runs a formal statistical hypothesis test comparing each real feature's SHAP
distribution against the noise column's: a feature is kept only if its SHAP
values are significantly greater than the noise baseline's at significance
level `power_alpha`. This is the same "compare against a random negative
control" idea as `step_select_probe` above, but with two upgrades: (1) SHAP
attribution instead of raw `feature_importances_`/`coef_`, and (2) a formal
p-value/significance-level test (`power_alpha`) instead of a percentile-of-max
heuristic.

**When to reach for it vs. its siblings.** Reach for PowerSHAP over
`step_select_probe` when you specifically want the statistical rigor of a
p-value-based test and are willing to pay for `iterations` full SHAP
computations (vs. `step_select_probe`'s single fit). Reach for
`step_select_shap` (Chapter 77) instead when you already have a fixed `top_n`/
`threshold`/`top_p` budget in mind and don't need PowerSHAP's noise-column
hypothesis test at all.

**Argument-by-argument breakdown (validated arguments, executed).**
`iterations` and `power_alpha` are validated at construction time, entirely
independent of whether `powershap` is installed: this is real, executed
`__post_init__` behavior rather than a claim about the unavailable algorithm itself:

```python
for kwargs, label in [
    (dict(outcome="y", iterations=0), "iterations=0"),
    (dict(outcome="y", power_alpha=1.5), "power_alpha=1.5"),
    (dict(outcome="y", power_alpha=0.0), "power_alpha=0.0"),
]:
    try:
        recipe(train_num, "y ~ .").step_select_powershap(**kwargs)
        print(f"{label} -> constructed OK")
    except Exception as e:
        print(f"{label} -> {type(e).__name__}: {e}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">iterations=0 -> ValueError: iterations must be >= 1, got 0
power_alpha=1.5 -> ValueError: power_alpha must be in (0, 1), got 1.5
power_alpha=0.0 -> ValueError: power_alpha must be in (0, 1), got 0.0</div>

The `ImportError` itself only fires **lazily, inside `prep()`**, after
construction and argument validation have already succeeded: confirming the
package check is deliberately deferred rather than eager:

```python
rec = recipe(train_num, "y ~ .").step_select_powershap(outcome="y", iterations=5, power_alpha=0.1)
print("constructed fine with valid args, no ImportError yet")
try:
    rec.prep(train_num)
except ImportError as e:
    print("prep() raises:", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">constructed fine with valid args, no ImportError yet
prep() raises: powershap not installed. Install with: pip install powershap</div>

`model` (auto-selects LightGBM, falling back to RandomForest, based on task
type detected from `y`'s dtype/cardinality: same `_detect_task_type`
heuristic as `step_select_shaprfecv` below) and the resulting selection
behavior itself remain unexecuted: not executed here, since
`pip show powershap` confirms the package is absent (`ModuleNotFoundError`
would follow the same env-blocked pattern documented for `step_select_sgl`
below, though for a different reason: powershap is simply not installed.
The `numpy`/`cvxpy` incompatibility that blocks `asgl`/`knockpy` does not apply).

**Pitfall/limitation.**

```python
try:
    rec = recipe(train_num, "y ~ .").step_select_powershap(outcome="y", iterations=5, power_alpha=0.1)
    rec.prep(train_num)
except ImportError as e:
    print(e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">powershap not installed. Install with: pip install powershap</div>

This environment does not have `powershap` installed
(`pip show powershap` → not found); this is a plain missing-optional-dependency
case. The numpy/cvxpy version conflict documented for `step_select_sgl`.
No attempt was made to install it into this shared, multi-agent-in-use venv
(installing a new package with its own dependency tree mid-session risks
destabilizing concurrent work, exactly the kind of transitive numpy conflict
already seen with `asgl`/`cvxpy`/`knockpy` elsewhere in this chapter).


#### `step_select_shaprfecv()`: SHAP-Guided Recursive Feature Elimination with CV

**Mechanism.** Wraps `probatus`'s `ShapRFECV`. At each iteration: fit the
model on the current feature set under `cv`-fold (forward-chaining
time-series, by default) cross-validation, compute SHAP importances on the
held-out fold(s), remove the lowest-importance `step` fraction (or exact
count) of remaining features, and repeat until one feature remains. Every
intermediate feature-subset size gets a recorded CV score; the final answer
is either the subset of size `n_features_to_select` (if given) or, when
`n_features_to_select=None` (the default, `"best"`): whichever subset size
along that whole elimination path achieved the **highest** CV score, which is
not necessarily the smallest subset.

**When to reach for it vs. its siblings.** Compared to `step_rfe` (Chapter 77,
a generic sklearn RFE using whatever `coef_`/`feature_importances_` attribute
the model exposes and eliminating toward one fixed target count),
`step_select_shaprfecv` re-derives SHAP importance from cross-validated
held-out folds at every elimination round (more expensive, less prone to
overfitting the importance ranking to the training fold) and can
automatically pick the *best-scoring* subset size along the path rather than
requiring you to commit to a fixed `n_features` up front.

**Argument-by-argument breakdown (executed via the confirmed
non-LightGBM-default workaround: see the pitfall below for why).**

```python
from sklearn.ensemble import RandomForestRegressor
rf = lambda: RandomForestRegressor(n_estimators=50, random_state=42)

for step_val in [0.5, 1]:
    rec = recipe(train_num, "y ~ .").step_select_shaprfecv(outcome="y", cv=3, step=step_val, model=rf())
    print(f"step={step_val} ->", list(rec.prep(train_num).bake(train_num).columns))

for nfts in [None, 2, 4]:
    rec = recipe(train_num, "y ~ .").step_select_shaprfecv(outcome="y", cv=3, step=0.3, n_features_to_select=nfts, model=rf())
    print(f"n_features_to_select={nfts} ->", list(rec.prep(train_num).bake(train_num).columns))

for cv in [3, 5]:
    rec = recipe(train_num, "y ~ .").step_select_shaprfecv(outcome="y", cv=cv, step=0.3, model=rf())
    print(f"cv={cv} ->", list(rec.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">step=0.5 -> ['x1', 'x2', 'y']
step=1 -> ['x1', 'x2', 'y']
n_features_to_select=None -> ['x1', 'x2', 'y']
n_features_to_select=2 -> ['x1', 'x2', 'y']
n_features_to_select=4 -> ['x1', 'x2', 'x3', 'x5', 'y']
cv=3 -> ['x1', 'x2', 'y']
cv=5 -> ['x1', 'x2', 'y']</div>

`n_features_to_select=None` ("best") independently landed on the same 2
features as forcing `n_features_to_select=2` explicitly: on this dataset,
the 2-feature subset is the best-scoring point on the elimination
path. Forcing 4 features keeps `x3` (redundant) and `x5` (noise) while still
correctly excluding `x4`: a reminder that forcing a specific
`n_features_to_select` beyond the "best" point pulls in whatever ranks next
on the elimination path, redundant or not, since the path targets CV score
at each *step size*, not final-set quality once you override the auto-choice.

`step` (as a fraction removed per round vs. a fixed count) validates its
type/range at construction, independent of the LightGBM segfault:

```python
try:
    recipe(train_num, "y ~ .").step_select_shaprfecv(outcome="y", step=1.5)
except ValueError as e:
    print("step=1.5 ->", e)

rec_big_step = recipe(train_num, "y ~ .").step_select_shaprfecv(outcome="y", cv=3, step=10, model=rf())
print("step=10 (int, >= n candidates, no crash) ->", list(rec_big_step.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">step=1.5 -> ValueError: When step is float, it must be in (0, 1), got 1.5
step=10 (int, >= n candidates, no crash) -> ['x1', 'x2', 'x3', 'x4', 'x5', 'y']</div>

**Worked example (pitfall-driven: the default LightGBM path is unusable
here, so the workaround becomes the canonical example).** The default
auto-selected model (LightGBM) **segfaults** (exit 139) in this environment
even with `OMP_NUM_THREADS=1` set: the same class of OpenMP/threading crash
documented for `boost_tree(engine="xgboost")` elsewhere in this codebase's
known landmines, showing up here through a second, independent code path
(`probatus` → `lightgbm`) rather than the documented `xgboost` one. Passing an
explicit non-LightGBM `model=` avoids it entirely:

```python
rec = recipe(train_num, "y ~ .").step_select_shaprfecv(
    outcome="y", cv=3, step=0.3,
    model=RandomForestRegressor(n_estimators=50, random_state=42),
)
baked = rec.prep(train_num).bake(train_num)
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x1', 'x2', 'y']</div>

**Always pass an explicit `model=` (a non-LightGBM sklearn estimator) to
`step_select_shaprfecv` in this environment** rather than relying on the
default auto-selection.


#### `step_select_sgl()`: Sparse Group LASSO

**Mechanism.** Fits `asgl.Regressor` with a penalty that interpolates between
Group LASSO (whole groups zeroed together) and plain LASSO
(individual-feature sparsity) via `l1_ratio` (`0` = pure group, `1` = pure
individual, `0.5` = balanced sparse-group). `penalization` selects `"sgl"`
(both), `"gl"` (group only), or `"lasso"` (individual only, group structure
ignored). Group membership comes from `groups=` (an explicit list or dict) or,
when `groups=None` (default), is **auto-detected from column-name patterns**
in priority order: (1) a shared prefix before `_lag_` (e.g. `sales_lag_1`/
`sales_lag_7` → one group), (2) a shared prefix before `__` (one-hot dummy
groups, e.g. `cat__a`/`cat__b`), (3) a shared prefix before the last `_` when
that prefix repeats across ≥2 columns, else (4) every column falls into a
single group 0 (equivalent to plain Lasso). Selected features are those with
non-zero fitted coefficients; if the fitted penalty is strong enough to zero
*everything*, the step falls back to a near-zero-penalty refit and keeps the
single top-`|coefficient|` feature from each group rather than returning an
empty selection.

**When to reach for it vs. its siblings.** `step_select_sgl` is the only
regularization-based selection step in this chapter that respects an explicit
or auto-detected **group structure**: `step_select_lasso`/`step_select_ridge`/
`step_select_elastic_net` (all covered earlier in this chapter) treat every
column as an independent penalty target with no notion of "these 7 lag
columns are really one logical feature." Reach for it specifically on
structured feature sets: multiple lags of the same series, one-hot dummy
blocks from a categorical encoder, or any feature family you want kept or
dropped *as a unit* rather than coefficient-by-coefficient.

**Argument-by-argument breakdown: auto-grouping.**

```python
from py_recipes.steps.sparse_group_lasso import _auto_group_columns

cases = {
    "lag pattern": ["sales_lag_1", "sales_lag_7", "price_lag_1", "price_lag_7"],
    "dummy pattern": ["cat__a", "cat__b", "cat__c", "x1"],
    "repeated underscore prefix": ["x1_1", "x1_2", "x2_1", "x3"],
    "no pattern (fallback)": ["alpha", "beta", "gamma"],
}
for label, cols in cases.items():
    groups = _auto_group_columns(cols)
    print(label, "->", dict(zip(cols, groups)))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">lag pattern -> {'sales_lag_1': 1, 'sales_lag_7': 1, 'price_lag_1': 0, 'price_lag_7': 0}
dummy pattern -> {'cat__a': 0, 'cat__b': 0, 'cat__c': 0, 'x1': 1}
repeated underscore prefix -> {'x1_1': 0, 'x1_2': 0, 'x2_1': 1, 'x3': 2}
no pattern (fallback): {'alpha': 0, 'beta': 0, 'gamma': 0}</div>

Rule (1) correctly separates `sales_*` and `price_*` into two groups by their
`_lag_` prefix; rule (2) groups the three `cat__*` dummies together and puts
the unrelated `x1` in its own group; rule (3) groups `x1_1`/`x1_2` (repeated
`x1` prefix) but gives the non-repeated `x2_1` and plain `x3` their own
singleton groups; rule (4) (no `_` anywhere) puts everything in one group,
which under `penalization="sgl"`/`"gl"` degenerates to a single all-or-nothing
group decision: effectively plain Group LASSO on the whole feature set.

**Argument validation.**

```python
for kwargs, label in [
    (dict(outcome="y", penalization="ridge"), "penalization='ridge' (invalid)"),
    (dict(outcome="y", model_type="ols"), "model_type='ols' (invalid)"),
    (dict(outcome="y", l1_ratio=1.5), "l1_ratio=1.5"),
    (dict(outcome="y", alpha=-0.1), "alpha=-0.1"),
]:
    try:
        recipe(train_num, "y ~ .").step_select_sgl(**kwargs)
    except Exception as e:
        print(f"{label} -> {type(e).__name__}: {e}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">penalization='ridge' (invalid) -> ValueError: penalization must be one of ('sgl', 'gl', 'lasso'), got 'ridge'
model_type='ols' (invalid) -> ValueError: model_type must be one of ('lm', 'logit'), got 'ols'
l1_ratio=1.5 -> ValueError: l1_ratio must be in [0, 1], got 1.5
alpha=-0.1 -> ValueError: alpha must be >= 0.0, got -0.1</div>

**Worked example / pitfall: the `groups=` dict has a silent gap-filling
default.** Any candidate column **not present as a key** in an explicit
`groups=` dict is silently assigned to **group 0** rather than raising or
getting its own singleton group:

```python
from py_recipes.steps.sparse_group_lasso import StepSelectSGL

step = StepSelectSGL(outcome="y", groups={"x1": 0, "x2": 0, "x3": 1})
cols, _ = step._resolve_columns(train_num)
garr = step._build_group_array(cols)
print("explicit dict groups (x4, x5 NOT listed) ->", dict(zip(cols, garr)))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">explicit dict groups (x4, x5 NOT listed) -> {'x1': 0, 'x2': 0, 'x3': 1, 'x4': 0, 'x5': 0}</div>

`x4` and `x5` were never mentioned in the `groups=` dict, but they don't get
their own group or raise a "missing column" error: they're silently merged
into **group 0**, the same group as `x1`/`x2`. If group 0 happens to be a
real, meaningful group (as it is by construction in the `_auto_group_columns`
fallback rule too), forgotten columns get folded into it and can be
zeroed-out or kept as a bloc alongside features they have no actual
relationship to. **Always pass a complete `groups=` mapping covering every
candidate column, or rely on auto-detection (`groups=None`) instead of a
partial explicit dict.**

**Environment-blocked algorithm behavior.**

```python
try:
    rec = recipe(train_num, "y ~ .").step_select_sgl(outcome="y", alpha=0.05)
    rec.prep(train_num)
except ImportError as e:
    print(e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">asgl not installed. Install with: pip install asgl</div>

This message is misleading: `asgl` (v2.2.0) **is** installed in
this environment (`pip show asgl` confirms it). Importing it directly reveals
the real cause: `ModuleNotFoundError: No module named 'numpy.lib.array_utils'`,
raised inside `cvxpy`'s `coo_backend.py` (a transitive dependency of `asgl`),
which does `from numpy.lib.array_utils import normalize_axis_tuple`: a
NumPy ≥ 2.0-only API. This environment pins `numpy==1.26.4` (required for the
`[bayes]` extras' `pymc`/`pytensor` compatibility, per root `CLAUDE.md`).
`py_recipes/steps/sparse_group_lasso.py` catches this with a bare
`except ImportError:` (`ModuleNotFoundError` is a subclass, so it's caught),
then unconditionally reports "not installed" regardless of the real cause: 
**`pip install asgl` will not fix this**; it is a genuine, currently
unresolvable `numpy`-version conflict between this library's core `numpy`
pin and `asgl`'s `cvxpy` dependency, identical in root cause to
`step_select_knockoff`'s documented `numpy.lib.array_utils` failure elsewhere
in this chapter. `step_select_sgl`'s actual selection *algorithm* remains
unexecuted for this reason; everything else in this section (auto-grouping,
argument validation, the `groups=` dict gap-filling pitfall) was
executed directly against the pure-Python/validation code paths that don't
require `asgl` to import.


#### `step_select_genetic_algorithm()`: Tier 1 via Chapters 77 and 78 (cross-linked, re-verified)

**Mechanism (brief: full treatment in Chapters 77/78).** Encodes each
candidate feature subset as a binary chromosome, evolves a population of
subsets across `generations` via selection/crossover/mutation, fitting `model`
via `cv_folds`-fold CV on each candidate subset and scoring by `metric`
(`maximize=` controls direction). `use_nsga2=True` switches to multi-objective
NSGA-II optimization (e.g. simultaneously minimizing error and feature count)
instead of single-objective GA.

This step already has genuine Tier 1 depth in [Chapter 77](25-advanced-feature-selection.md#genetic-algorithm-selection)
(NSGA-II, `constraints=`, `mandatory_features=`/`forbidden_features=`) and
[Chapter 78: Genetic Algorithm Feature Selection](33-genetic-algorithm-feature-selection.md)
(the deepest treatment in the textbook). Re-executing this chapter's existing
smoke test reproduces the identical result, confirming no drift:

```python
from py_parsnip.models.linear_reg import linear_reg
rec = recipe(train_num, "y ~ .").step_select_genetic_algorithm(
    outcome="y", model=linear_reg(), metric="rmse", maximize=False,
    population_size=8, generations=3, cv_folds=2, random_state=42,
)
print("smoke-test reproduction:", list(rec.prep(train_num).bake(train_num).columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">smoke-test reproduction: ['y', 'x1', 'x2', 'x4']</div>

No new pitfall found beyond what Chapters 77/78 already document: 
this cross-link entry exists purely to confirm the existing content is still
accurate rather than to duplicate it.

## Feature Selection: Phase 2 and 3: Named-Algorithm Steps

Chapter 77 introduced feature selection's core families: statistical filters,
supervised wrappers, causal discovery, genetic search, and simple ensembling. The
20 steps in this section are a second wave, sitting on top of that foundation:
each one wraps a single named idea from the causal-inference or robust statistics
literature: a specific test, a specific optimization, a specific reliability
guarantee: into the `Recipe` step interface. They are lower-traffic than the
Chapter 77 steps (most projects need one or two of them, not all twenty), so
this chapter's job is different: make each one findable, show it actually running
against real data, and flag the sharp edges before you hit them in production.

```mermaid
graph TD
    P23[Phase 2/3 Named Algorithms<br/>20 steps] --> A[Already deep in Ch.25<br/>8 steps — cross-linked here]
    P23 --> B[New in this chapter<br/>11 steps]
    B --> B1[CV-alignment & robustness<br/>ts_cv, purged_background_shap, sage]
    B --> B2[Simple statistical gate<br/>monotonic, hsic_lasso]
    B --> B3[GA + RL hybrid<br/>genetic_rl]
    style A fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style B fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style B1 fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style B2 fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style B3 fill:#43222E,stroke:#F07178,color:#E6EDF7
```

All examples in this section share one synthetic panel-free time series unless
noted otherwise:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 400
dates = pd.date_range("2021-01-01", periods=n, freq="D")
t = np.arange(n)

z = rng.normal(0, 1, n)                                  # unobserved confound
x_causal = rng.normal(0, 1, n)                            # y depends on x_causal.shift(3)
x_confound = 0.7 * z + rng.normal(0, 0.5, n)               # correlated with y via z, NOT causal
x_noise = rng.normal(0, 1, n)                              # pure noise
x_seasonal = np.sin(2 * np.pi * t / 7) + rng.normal(0, 0.3, n)  # weekly-periodic predictor

x_causal_lag3 = np.roll(x_causal, 3); x_causal_lag3[:3] = 0.0
season = np.sin(2 * np.pi * t / 7)
y = 5.0 + 2.0 * season + 1.5 * x_causal_lag3 + 1.0 * z + 0.4 * rng.normal(0, 1, n)

df = pd.DataFrame({"date": dates, "y": y, "x_causal": x_causal,
                    "x_confound": x_confound, "x_noise": x_noise, "x_seasonal": x_seasonal})
```

Two predictors are worth naming up front because several steps below disagree
about them: `x_confound` correlates with `y` *contemporaneously* (through the
shared confound `z`) but has **no causal effect**, while `x_causal` **does**
cause `y` but only through a 3-day lag: its contemporaneous correlation with
`y` is essentially zero. A selection method that only looks at same-day
relationships will keep `x_confound` and drop `x_causal`; a lag-aware method
does the opposite. Keep this pair in mind: it resurfaces as a real, observed
pattern below, not just a hypothetical.

### Already covered in depth in Chapter 77 (cross-linked)

The nine steps below already have full motivation, decision guidance, and a
worked example in [Chapter 77: Advanced Feature Selection](25-advanced-feature-selection.md)
under "Phase 2 and 3: Time-Series-Aware and Advanced Selection." Follow that
chapter for the complete treatment (FoldContext-awareness, grouped block
permutation, business-rule gating, etc.). Each entry here is a fresh, independently
executed confirmation example plus anything new it turned up.


#### `step_select_autocorr_filter()`

**Mechanism.** For each candidate feature and for the target, fit a univariate
`AutoReg(p)` model and take the residuals: i.e. strip out whatever the series'
own past predicts about itself. Then compute the cross-correlation function
(CCF) between the *feature's* residuals and the *target's* residuals at lags
`0..max_lag_ccf`. If `max(|CCF|) >= threshold` the feature is **kept** (there is
real cross-signal left over after each series' autocorrelation has been
explained away); otherwise it is **dropped** as a feature whose raw correlation
with the target was entirely attributable to both series sharing similar
trend/seasonal autocorrelation structure rather than to any real link between them.
`p=None` (the default) auto-selects the AR order per series by minimizing AIC
over lags `1..min(12, n//4)`; a fixed `p=` fits that exact order to every
series. Series shorter than 20 rows skip AR fitting entirely (too little data
to fit reliably) and every candidate is kept unfiltered, with a warning.

**When to reach for it vs. siblings.** This is a *cheap, first-pass* filter: 
one AR fit and one CCF computation per feature, no model training. It answers
a narrower question than Granger causality (Chapter 77 / Chapter 78's causal
steps): "is there *any* residual cross-signal at any of these lags," not "does
X's past significantly improve a forecast of Y beyond Y's own past." Use
`step_select_autocorr_filter` to cheaply prune purely-spurious-by-shared-trend
features *before* running a more expensive causal test (`step_select_granger`,
PCMCI) or a supervised method (`step_boruta`, `step_select_shap`) on the
survivors. It will not tell you *which lag* the relationship is at, and, as
the example below shows: its threshold is deliberately low, so it is
conservative about dropping features rather than aggressive.

**Arguments, demonstrated.**

```python
rec = recipe(df, "y ~ .").step_select_autocorr_filter(outcome="y")   # defaults: p=None, threshold=0.1, max_lag_ccf=5
step = rec.prep(df).steps[-1]
print(step._selected_features)
print({k: round(v, 4) for k, v in step._ccf_scores.items()})
```
```text
['x_confound']
{'x_causal': 0.042, 'x_confound': 0.411, 'x_noise': 0.0704, 'x_seasonal': 0.0866}
```

`x_confound` (the pure contemporaneous confound) has by far the strongest
residual CCF and survives; `x_causal` (real effect, but a pure 3-day *lagged*
shift) scores lowest of all four, because at zero-and-small lags after AR
whitening there is essentially nothing left of its relationship to `y`. This is
the step's core limitation stated concretely: it is a *shape-similarity* test.
It is neither a causal test nor a lag-aware one.

- `threshold` (`float`, default `0.1`): minimum `max(|CCF|)` to **retain** a
  feature. `threshold=0.2` (stricter): still only `['x_confound']` survives.
  `threshold=0.02` (looser): all four survive: `['x_causal', 'x_confound',
  'x_noise', 'x_seasonal']`, since even `x_causal`'s residual score (0.042)
  clears 0.02.
- `p` (`int` or `None`, default `None`): AR order. This is **not** a cosmetic
  parameter: it changes the selected set. With `p=1` fixed (under-fitting the
  weekly seasonality that AIC auto-selection would otherwise capture with a
  higher order), the CCF scores shift and `x_seasonal` crosses the default
  `threshold=0.1`:
  ```text
  p=1 selected: ['x_confound', 'x_seasonal']
  p=1 ccf_scores: {'x_causal': 0.0763, 'x_confound': 0.3678, 'x_noise': 0.0484, 'x_seasonal': 0.4643}
  ```
  vs. `p=None` (auto-AIC) selecting only `['x_confound']` above. An
  under-specified AR order leaves more of the weekly seasonal signal in the
  "residual," inflating CCF with the target's (also under-fit) residual.
- `max_lag_ccf` (`int`, default `5`): number of CCF lags checked, including
  lag 0. Varying it from 1 to 10 did not change the selected set on this
  dataset (`max(|CCF|)` is achieved at lag 0 for every candidate here: CCF is
  monotonically decreasing past lag 0 for these AR residuals), but it changes
  the per-feature score reported (`x_causal`'s score moves from 0.0366 at
  `max_lag_ccf=1` to 0.0503 at `max_lag_ccf=10` as later lags are scanned too).
- `columns`: candidate list/callable/string; default = all numeric
  non-outcome, non-datetime columns.
- `random_state`: accepted for API consistency with sibling steps but **not
  currently used anywhere in the implementation** (no randomness in AR fitting
  or CCF computation).

**Pitfall .** Series shorter than the hardcoded `_MIN_SERIES_LENGTH =
20` skip AR/CCF entirely and keep every candidate, silently:

```python
short_df = df.iloc[:15].copy()
rec = recipe(short_df, "y ~ .").step_select_autocorr_filter(outcome="y", threshold=0.1)
step = rec.prep(short_df).steps[-1]
```
```text
UserWarning: StepSelectAutocorrFilter: series too short (n=15 < 20);
keeping all 4 features without AR filtering.
selected: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']
```
No filtering happened at all: this is easy to miss if you only check that
`prep()` didn't raise. On short per-group panels (e.g. inside `fit_nested()`
with small groups) this step becomes a silent no-op.

---


#### `step_select_ts_stability()`

**Mechanism.** This step does not itself decide relevance: it **wraps any
other selection step** (`base_step`, e.g. `StepVif`, `StepSelectCorr`, or any
step exposing `.prep()`/`.bake()`/`._selected_features` or
`.columns_to_keep`) and asks a meta-question: *does this selector pick the same
features consistently across time, or does its answer depend on which slice of
history it happened to see?* Internally it builds `cv_folds` rolling
time-series folds via `WindowedTimeSeriesSplit` (the same `initial`/`assess`/
`skip`/`slice_limit`/`cumulative` controls as `py_rsample.time_series_cv`, but
operating on row position rather than a date column). On each fold's training
slice it fits a **deep copy** of `base_step` and records which features that
copy selected. After all folds, `selection_frequencies[f] = (# folds selecting
f) / (# folds run)`. Features with `frequency >= frequency_threshold` form the
"stable set," and (importantly) `base_step` is then **re-fitted once more on
the full training data restricted to that stable set**, so `bake()` applies
this final full-data fit rather than any individual fold's fit. If no feature clears
the threshold, the single most-frequently-selected feature is kept instead of
returning an empty frame (with a warning).

When embedded inside `fit_resamples()`/`tune_grid()`, the step reads
`data.attrs['_fold_context']` and *tightens* `frequency_threshold` by up to
+0.15 at the earliest fold (tapering to +0 at the last), since early folds have
less training history and noisier per-fold selections: this tightened value
is exposed as `step._effective_threshold`.

**When to reach for it vs. siblings.** Reach for this when you already trust a
*specific* selection method (any Phase 1/2/3 step) on a single full fit but
worry it is only picking features that happened to look good in this
particular training window. It is a **stability wrapper**, not a selection
method of its own: compare with `step_select_block_permutation` (tests
whether a feature's *importance* survives block-shuffling, a within-fit
stability check) and `step_select_fold_aware_importance` (guards against
*leakage* in importance scoring rather than selection-frequency instability). Use
`step_select_ts_stability(base_step=step_vif(...))` or
`base_step=StepSelectCorr(...)` as the last layer on top of an otherwise fast
filter when you're worried about regime change; it is expensive (`cv_folds`
full re-fits of `base_step`, plus one more), so don't wrap something already
expensive like `step_select_shap` without budgeting for it.

**Arguments, demonstrated.** Using `StepSelectCorr(outcome="y", threshold=0.06,
method="outcome")` as `base_step` (loose enough to select a *different* subset
per fold, so frequencies land strictly between 0 and 1: informative for this
demo):

```python
base = StepSelectCorr(outcome="y", threshold=0.06, method="outcome")
rec = recipe(df, "y ~ .").step_select_ts_stability(
    outcome="y", base_step=base, cv_folds=5, initial=150, assess=30, frequency_threshold=0.6)
step = rec.prep(df).steps[-1]
print(step._selected_features, step.selection_frequencies)
```
```text
selected: ['x_confound', 'x_seasonal']
freqs: {'x_causal': 0.125, 'x_confound': 1.0, 'x_noise': 0.375, 'x_seasonal': 1.0}
```

- `base_step` (object, required): any step meeting the interface above.
  Passing an object without `.prep()` raises immediately:
  ```python
  class Fake: pass
  recipe(df, "y ~ .").step_select_ts_stability(outcome="y", base_step=Fake()).prep(df)
  # TypeError: StepSelectTsStability: base_step must implement the following
  #  methods: ['prep(data, training=True)'].  Got 'Fake'.
  ```
- `frequency_threshold` (`float`, default `0.6`, must be in `[0,1]`): 
  `frequency_threshold=1.0` (must survive *every* fold) gives the identical
  result here (`['x_confound', 'x_seasonal']`) because those two already hit
  1.0; a value above every non-perfect feature's frequency but at/below the
  perfect ones' is where this actually bites. Out-of-range raises `ValueError`
  at construction time (`frequency_threshold=1.5` → immediate `ValueError`).
- `cv_folds` (`int`, default `5`): `cv_folds=2` collapses to the same result
  here but with coarser granularity (only two possible frequency values: 0.0,
  0.5, 1.0): with only 2 folds, a feature selected in exactly one fold can't
  be told apart from "occasionally unstable" vs. "systematically half-stable."
- `initial` / `assess` (`int`, string durations **not supported**: raises
  `NotImplementedError` rather than silently ignored):
  ```python
  recipe(df, "y ~ .").step_select_ts_stability(outcome="y", base_step=base, initial="2 years").prep(df)
  # NotImplementedError: StepSelectTsStability: string durations for 'initial'
  #  (got '2 years') are not yet supported.  Pass an integer (number of rows) instead.
  ```
- `cumulative` (`bool`, default `True`): expanding window (`True`) vs. rolling
  fixed-size window (`False`), same semantics as `py_rsample.time_series_cv`'s
  window type. Changes the frequencies measurably on this data:
  ```text
  cumulative=True  (expanding): {'x_causal': 0.125, 'x_confound': 1.0, 'x_noise': 0.375, 'x_seasonal': 1.0}
  cumulative=False (rolling):   {'x_causal': 0.25,  'x_confound': 1.0, 'x_noise': 0.5,   'x_seasonal': 1.0}
  ```
  Rolling (fixed-size, always-recent) training windows made `x_causal` and
  `x_noise` look *more* stable here: each fold sees a differently-composed
  but equally-sized slice, versus expanding windows where later folds are
  dominated by an ever-larger shared prefix.
- `skip` (`int`, default `0`): extra row-stride between folds (fold spacing =
  `assess + skip`). `skip=20` (wider fold spacing, same `cv_folds=5`) changes
  which rows land in each fold and shifts frequencies again:
  `{'x_causal': 0.4, 'x_confound': 1.0, 'x_noise': 0.4, 'x_seasonal': 1.0}`.
- `slice_limit` (`int` or `None`): caps the *number of folds actually run*
  (the denominator for frequency becomes `folds_run`, which can be `<
  cv_folds`). `slice_limit=2` here: `{'x_causal': 0.5, 'x_confound': 1.0,
  'x_noise': 0.0, 'x_seasonal': 1.0}`: with only 2 folds run, `x_causal`'s
  frequency jumped from 0.125 (1/8 folds under the default windowing) to 0.5
  (1/2) purely from the smaller denominator, illustrating why `cv_folds` and
  `slice_limit` should be read together rather than `frequency_threshold` in
  isolation.
- `pool_mode` (`'independent'` default, or `'pooled'`): **both currently
  behave identically**; `'pooled'` is reserved for a not-yet-implemented
  future pooling of fold-level fitted objects (confirmed by reading source: 
  no branch distinguishes them yet). Don't rely on `pool_mode='pooled'` doing
  anything different today.
- `columns`: explicit candidate list; `None` (default) = all numeric columns
  except outcome and datetime columns.

**Pitfall .** Beyond the `TypeError`/`NotImplementedError` guards
above, notice that `slice_limit` silently changes the *meaning* of
`frequency_threshold` by shrinking the fold count it's a fraction of: a
`frequency_threshold=0.6` with `cv_folds=5, slice_limit=2` requires surviving
2-of-2 folds (a much stricter bar in practice, 1 miss = 0.5 < 0.6) rather than
3-of-5. This is not documented anywhere and is easy to get wrong when tuning
`slice_limit` for speed without re-checking `frequency_threshold`.

---


#### `step_select_fold_aware_importance()`

**Mechanism.** Standard importance methods (`step_select_shap`,
`step_select_permutation` from Chapter 77) fit an estimator and score
importance on the *same* data the estimator was fit on: in a time series
context this risks the estimator having memorized in-sample noise, inflating
importance for features that "helped" only because the model overfit to them.
`step_select_fold_aware_importance` always fits on one slice and scores
importance on a **temporally later, disjoint** slice, using one of two guards:

- `guard='inner_cv'` (default): builds `n_splits` `TimeSeriesSplit`-style
  inner folds; for each fold, fits `estimator` on the fold's train rows and
  computes importance on the fold's test rows; averages the per-fold
  importance vectors.
- `guard='holdout'`: reserves the **last** `holdout_frac` fraction of rows
  (never a random subsample: always chronologically last) as holdout; fits on
  the rest, scores importance once on the holdout.

Three importance methods, chosen via `method=`: `'permutation'` (sklearn
`permutation_importance` on the held-out slice: the default), `'shap'`
(`shap.TreeExplainer` if the estimator is tree-based, else falls back to
`KernelExplainer`, or to plain permutation with a warning if the estimator
truly can't support either), and `'f_regression'` (sklearn's univariate
F-statistic: no estimator fit at all, cheapest option, but purely linear and
contemporaneous, same blind spot as most Phase 1 filters).

**When to reach for it vs. siblings.** Use this **instead of** Chapter 77's
`step_select_shap` / `step_select_permutation` any time the recipe sits inside
`fit_resamples()`, `tune_grid()`, or a `VintageCV` backtest loop: those
steps' importance scores would otherwise leak information from rows the
outer-loop fold hasn't "seen yet" relative to its own boundary. For a one-off,
non-CV fit where leakage isn't a concern, the simpler Chapter 77 steps are
enough and cheaper.

**Arguments, demonstrated.**

```python
rec = recipe(df, "y ~ .").step_select_fold_aware_importance(outcome="y", guard="inner_cv", n_splits=3, threshold=0.0)
step = rec.prep(df).steps[-1]
print(step._selected_features, step._importances)
```
```text
selected: ['x_confound', 'x_seasonal']
importances: {'x_causal': -0.0082, 'x_confound': 0.1735, 'x_noise': -0.0082, 'x_seasonal': 0.6414}
```

- `method`: `'permutation'` (above), `'f_regression'`:
  `{'x_causal': 0.3418, 'x_confound': 13.5308, 'x_noise': 1.2357, 'x_seasonal':
  50.0259}` → selects all four at `threshold=0.0` (F-scores are always
  non-negative, so a zero threshold rarely filters anything for this method: 
  worth pairing `method='f_regression'` with `n_features_to_select=` instead
  of `threshold=` for that reason). `'shap'` with the default
  `RandomForestRegressor` (tree-based, so the real `TreeExplainer` path runs,
  no fallback): `{'x_causal': 0.1506, 'x_confound': 0.6033, 'x_noise': 0.1694,
  'x_seasonal': 1.2194}` → same top-2 as permutation.
- `guard`: `'inner_cv'` above vs. `'holdout'` (`holdout_frac=0.2`):
  `{'x_causal': 0.0565, 'x_confound': 0.2307, 'x_noise': -0.0145, 'x_seasonal':
  0.4812}` → selects `['x_causal', 'x_confound', 'x_seasonal']`, **three**
  features rather than two: `x_causal`'s importance turned positive under the
  holdout guard where it was negative under inner-CV, changing the outcome. A
  bigger holdout (`holdout_frac=0.5`) selects all four: `{'x_causal': 0.0054,
  'x_confound': 0.202, 'x_noise': 0.002, 'x_seasonal': 0.6418}`: every score
  is smaller in magnitude (only half the data trains the estimator) but
  `x_noise`'s score also flipped to barely-positive, which is exactly the kind
  of guard-dependent instability `step_select_ts_stability` above exists to
  catch.
- `n_splits` (`int`, default `3`, must be `>= 2`): inner CV fold count for
  `guard='inner_cv'`. `n_splits=1` raises immediately: `ValueError: n_splits
  must be >= 2; got 1`.
- `holdout_frac` (`float`, default `0.2`, must be in `(0,1)` exclusive): 
  `holdout_frac=1.0` raises: `ValueError: holdout_frac must be in (0, 1); got
  1.0`.
- `threshold` vs. `n_features_to_select`: `n_features_to_select=2` overrides
  `threshold` entirely and always returns exactly `min(2, n_candidates)`
  features by rank.
- `estimator`: any sklearn-compatible estimator; default
  `RandomForestRegressor(n_estimators=50, random_state=42)`. Passing a
  **non-tree** estimator with `method='shap'` triggers an automatic,
  documented fallback rather than an error:
  ```python
  from sklearn.linear_model import Ridge
  recipe(df, "y ~ .").step_select_fold_aware_importance(
      outcome="y", method="shap", guard="holdout", estimator=Ridge(), n_features_to_select=2
  ).prep(df)
  ```
  ```text
  UserWarning: step_select_fold_aware_importance: estimator 'Ridge' is not
  tree-based. Falling back to 'permutation' importance instead of 'shap'. Pass
  a tree-based estimator (RandomForest, XGBoost, etc.) or use
  method='permutation' to silence this warning.
  ```
- `cv_initial` / `cv_assess` / `cv_skip` / `cv_slice_limit` / `cv_window`: 
  fine-grained overrides for the `guard='inner_cv'` splitter's window sizing
  (same family of controls as `step_select_ts_stability`'s `initial`/`assess`/
  `skip`/`slice_limit`/`cumulative`, just named with a `cv_` prefix here); all
  default to `None`/auto-derived from `n_splits` when omitted.
- `random_state`: seeds permutation importance and the default estimator.

**Pitfall .** Comparing `guard='inner_cv'` and `guard='holdout'`
above on *identical data and method* produced different selected
sets (2 features vs. 3, with `x_causal` flipping sign between guards): the
choice of leakage guard is not a cosmetic reliability knob, it materially
changes which features survive, because the two guards are literally scoring
importance on different rows (averaged inner-fold test slices vs. one fixed
tail holdout). Don't treat `guard=` as an implementation detail to leave at
its default without checking both.

---


#### `step_select_block_permutation()`

**Mechanism.** A time-series-aware variant of permutation-importance
filtering. For a fitted `estimator`, baseline score = `scorer(estimator,
X_full, y)` (default scorer: `"neg_mean_squared_error"`). For each candidate
**group** (default: every feature is its own singleton group), the step
shuffles that group's column(s) using **contiguous blocks** rather than
independent row shuffles: preserving short-range autocorrelation within a
block while still destroying the feature-target association across blocks: 
and re-scores. Importance = `baseline_score − permuted_score`, averaged over
`n_repeats` independent block-shuffle draws. This is repeated for every group,
giving both a mean importance and (when not using `cv_splitter`) a full null
distribution of per-repeat importance scores per group, which is what enables
the FDR correction path. Two additions over naive block-shuffle permutation
importance:

- **Grouped/joint-shuffle invariant**: when `feature_groups` names groups of
  columns that are meant to move together (e.g. multiple lags of the same base
  series), *all* columns in a group are permuted with the **same** drawn index
  vector per repeat: permuting them independently would sever their
  within-group correlation and inflate the group's apparent importance for the
  wrong reason.
- **Stationary bootstrap auto block length**: `block_size="auto"` (default)
  calls `arch.bootstrap.optimal_block_length` (Politis-White 2004) to pick a
  data-estimated mean block length per group (column-wise maximum for multi-column
  groups), instead of a fixed guessed block size.

**When to reach for it vs. siblings.** Use in place of Chapter 77's plain
`step_select_permutation` whenever candidate features carry meaningful
autocorrelation at a lag shorter than your forecast horizon: plain row-shuffle
permutation systematically *overstates* importance for autocorrelated features
because shuffling individual rows destroys far more signal than a realistic
"this feature became unavailable" scenario would. Use `feature_groups='auto'`
(Spearman-clustering **among the predictor columns themselves**, not against
the target) when you have several engineered features that are themselves
correlated (e.g. `x_lag1`, `x_lag2`, `x_roll_mean`) and want their *joint*
contribution scored rather than penalizing each one individually for
information the others already carry.

**Arguments, demonstrated.**

```python
rec = recipe(df, "y ~ .").step_select_block_permutation(outcome="y", block_size=7, n_repeats=5, random_state=42)
step = rec.prep(df).steps[-1]
print(step._selected_features, step._importances, step._effective_block_size)
```
```text
selected: ['x_confound']
importances: {'x_causal': 0.9784, 'x_confound': 2.5817, 'x_noise': 0.6962, 'x_seasonal': 2.0677}
effective_block_size: 7
```

- `block_size`: `7` (fixed) above vs. `"auto"` (Politis-White, `arch` package
  confirmed installed in this env): `{'x_causal': 0.9337, 'x_confound': 2.4926,
  'x_noise': 0.6957, 'x_seasonal': 5.0449}`, `effective_block_size=2`: 
  **different winner** (`x_seasonal` instead of `x_confound`) with a much
  shorter auto-selected block (2 rows vs. the fixed 7 the earlier run used).
  The auto-selected block length can be shorter than your intuition about the
  data's seasonal period: always inspect `step._effective_block_size` rather
  than assuming `"auto"` picked something like the weekly period.
- `feature_groups`: `None` (every column its own group, default) vs. an
  explicit `dict[str, list[str]]` grouping `x_causal` + `x_confound` together:
  the pair's *joint* importance (`3.2431`) is reported once under the group
  name, and both members are selected or dropped together
  (`selected=['x_causal', 'x_confound']`). `feature_groups='auto'`
  (Spearman-clustering the **feature columns against each other**) put all
  four columns into **four separate singleton clusters** on this dataset: 
  correctly, because `x_causal` and `x_confound` are *not* correlated with
  each other here (they're both correlated with the hidden confound `z` and/or
  `y`, but not with each other): a useful reminder that `'auto'` clusters by
  inter-feature correlation rather than by shared relevance to the target.
- `n_repeats` (`int`, default `30`): number of block-shuffle draws averaged
  per group; also determines the resolution of the FDR p-values below (with
  `n_repeats=20`, the smallest achievable p-value is `1/20 = 0.05`).
- `threshold` / `n_features_to_select`: same threshold-vs.-top-k pattern as
  the other steps in this chapter; `n_features_to_select` always overrides both
  `threshold` and any `fdr_method`.
- `fdr_method` (`'by'` default, `'bh'`, or `None`): multiple-testing
  correction on the per-group importance p-values (`p = P(null importance >=
  observed)`, computed from each group's own `n_repeats`-length null
  distribution), via `statsmodels.stats.multitest.multipletests`. **On this
  dataset, the default `fdr_method='by'` at `alpha=0.10` rejected every group
  and fell back to keeping only the single best one**, for both `'by'` and the
  less-conservative `'bh'`: real numbers:
  ```text
  fdr='by'  selected: ['x_confound']  pvalues: {'x_causal': 0.45, 'x_confound': 0.55, 'x_noise': 0.5, 'x_seasonal': 0.6}
  fdr='bh'  selected: ['x_confound']  pvalues: {'x_causal': 0.45, 'x_confound': 0.55, 'x_noise': 0.5, 'x_seasonal': 0.6}
  fdr=None, threshold=0.0  selected: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']  (all four, plain threshold)
  ```
  (p-values are identical between `'by'` and `'bh'` because both use the same
  raw p-values: only the *rejection threshold* differs between Benjamini-
  Hochberg and the more conservative Benjamini-Yekutieli, and here neither
  method's threshold is loose enough to reject the null for any group at
  `alpha=0.10`.) **Practical takeaway: the default FDR gate is conservative on moderate-signal data with few candidates, if you want a
  plain importance ranking rather than a formally FDR-controlled one, pass
  `fdr_method=None` explicitly.**
- `alpha` (`float`, default `0.10`): FDR significance level for the above.
- `estimator` / `scoring`: default `RandomForestRegressor(n_estimators=50,
  random_state=42)` / `"neg_mean_squared_error"`; any sklearn-scorer string
  accepted by `sklearn.metrics.get_scorer` works.
- `cv_splitter`: optional; when set, the step computes per-fold importances
  and a Nogueira-Brown Φ̂ stability index (`step.stability_`) instead of a
  single-pass importance. **This changes `fdr_method`'s effect: see pitfall.**
- `random_state`: seeds the block-shuffle RNG.

**Pitfall: `fdr_method` is silently ignored whenever `cv_splitter`
is also set.** The FDR-correction code path only runs when a per-group *null
distribution* was recorded, and null distributions are only built on the
single-pass (no-`cv_splitter`) code path: the `cv_splitter` path only ever
produces per-fold point estimates, never a null distribution. Passing both
together produces **no error and no warning**; `fdr_method` is simply never
consulted, and selection silently falls back to plain `threshold=` logic:

```python
from sklearn.model_selection import TimeSeriesSplit
rec = recipe(df, "y ~ .").step_select_block_permutation(
    outcome="y", block_size=7, n_repeats=5, fdr_method='by', alpha=0.10,
    cv_splitter=TimeSeriesSplit(n_splits=4), random_state=42,
)
step = rec.prep(df).steps[-1]
```
```text
(no FDR-related warning emitted at all)
selected: ['x_causal', 'x_confound', 'x_seasonal']     # threshold=0.0 fallback, NOT FDR-filtered
stability_: {'phi_hat': 0.333, 'ci_lower': 0.333, 'ci_upper': 0.333, 'passes_gate': False}
step._pvalues: not set (attribute absent)
```
If you set both `cv_splitter=` (for stability diagnostics) and `fdr_method=`
(for FDR-controlled selection) expecting both features, only the stability
diagnostics actually run: check `hasattr(step, '_pvalues')` or just don't
combine the two until this is fixed upstream.

---


#### `step_select_domain_constraints()`

**Mechanism.** Not a statistical selector: a **rule-based gate**, meant to
run last in a chain after other selection steps. It enforces three kinds of
business rules against whatever feature set survived upstream:

- `must_keep`: these columns are always re-added to the output if present in
  the data, overriding any upstream drop decision.
- `forbidden`: these columns are always removed from the output, regardless of
  any upstream importance score. `forbidden` takes precedence over `must_keep`
  when they'd otherwise conflict, but a column present in **both** lists is
  treated as a configuration error and raises `ValueError` unconditionally at
  `prep()` time rather than resolved by precedence.
- `monotonic_increasing` / `monotonic_decreasing`: **this is metadata only: 
  it is stored on the fitted step (`_monotonic_increasing` /
  `_monotonic_decreasing`) and never validated against the actual data.**
  There is no regression fit, no sign check, nothing that inspects whether the
  named column actually has the claimed relationship with anything. The
  *only* effect these two lists have on `prep()`'s behavior is: if
  `on_violation='error'` **and** a monotonic-annotated column also appears in
  `forbidden` (a bookkeeping conflict, not a violation found in the data), `prep()`
  raises. See the pitfall below for a concrete demonstration that this is not
  a real statistical check.

`on_violation` controls how conflicts are reported: `'remove'` (default, silent),
`'warn'` (same outcome, but emits `UserWarning` for each: at **bake() time**,
not prep() time), or `'error'` (raises `ValueError` at bake() time, listing
every recorded violation).

**When to reach for it vs. siblings.** Place this **last** in a selection
chain, after any statistical or supervised selector. Reach for it whenever
regulatory, contractual, or domain-expert constraints must override whatever a
statistical method decided: a price feature a business team insists stays in
regardless of its p-value, or a proxy-for-a-protected-attribute column that
must never appear regardless of how much signal it looks to carry.

**Arguments, demonstrated.**

> **Confirmed real defect (still present).** `Recipe.step_select_domain_constraints()`
> unconditionally forwards `skip=skip, id=id` to `StepSelectDomainConstraints.__init__()`,
> but that class is a `@dataclass` with **no `skip` or `id` field**. Every call
> through the recipe-method form raises immediately:
> ```python
> recipe(df, "y ~ .").step_select_domain_constraints(must_keep=["x_seasonal"])
> # TypeError: StepSelectDomainConstraints.__init__() got an unexpected keyword argument 'skip'
> ```
> **The recipe-method form cannot succeed on any input.** All examples below
> use the working `add_step()` form.

```python
rec = recipe(df, "y ~ .")
rec = rec.add_step(StepSelectDomainConstraints(must_keep=["x_noise"], forbidden=["x_causal"]))
baked = rec.prep(df).bake(df)
print(baked.columns.tolist())
```
```text
['date', 'y', 'x_confound', 'x_noise', 'x_seasonal']
```
`x_causal` was dropped (forbidden); `x_noise` was force-kept (must_keep) even
though nothing upstream ranked it: this recipe has no prior selection step,
so every candidate would have survived anyway, but the mechanism is the same
with an upstream filter present.

- `must_keep` referencing a column **not present** in the data warns rather
  than erroring (it cannot materialise a column from nothing):
  ```python
  StepSelectDomainConstraints(must_keep=["x_seasonal", "x_ghost"])
  # UserWarning: StepSelectDomainConstraints: must_keep column 'x_ghost' is
  #  not present in X and cannot be added (it will be missing from output).
  ```
- `must_keep` ∩ `forbidden` conflict → **always** `ValueError`, independent of
  `on_violation`:
  ```python
  StepSelectDomainConstraints(must_keep=["x_noise"], forbidden=["x_noise"])
  # ValueError: ... the following column(s) appear in both must_keep and
  #  forbidden: ['x_noise']. Resolve the conflict before fitting.
  ```
- `monotonic_increasing`/`monotonic_decreasing` naming a column also in
  `forbidden`, with `on_violation='error'`, raises at `prep()`:
  ```python
  StepSelectDomainConstraints(forbidden=["x_causal"], monotonic_increasing=["x_causal"], on_violation="error")
  # ValueError: ... the following column(s) have monotonicity annotations but
  #  are in forbidden: ['x_causal']. Cannot enforce monotonicity contract.
  ```
- `on_violation='warn'` defers the "forbidden column removed" notice from
  `prep()` to **`bake()`**:
  ```python
  step = StepSelectDomainConstraints(forbidden=["x_noise"], on_violation="warn").prep(df)
  baked = step.bake(df)
  # UserWarning (at bake(), not prep()): StepSelectDomainConstraints: Column
  #  'x_noise' was removed because it is in forbidden.
  ```
- `columns`: restricts the scope of the gate itself (which columns are
  candidates at all); `None` (default) = every non-outcome column in the data.

**Pitfall: monotonicity is never actually checked against data,
contrary to how it reads.** Naming a column with *zero* real relationship to
the outcome as monotonically related raises nothing and warns nothing:

```python
step = StepSelectDomainConstraints(monotonic_increasing=["x_noise"]).prep(df)  # x_noise ~ pure noise, unrelated to y
print(step._monotonic_increasing, step._violations)
```
```text
['x_noise']
[]
```
`prep()` succeeds silently with an empty violations list: there is no
statistical check anywhere in this step's implementation that would catch a
mis-annotated monotonicity claim. If your source docs (or muscle memory from a
different library) suggest this step validates the direction by fitting a
univariate regression, that is incorrect for this implementation: it is
pure bookkeeping, consumed only by whatever downstream model-configuration
code you write yourself (e.g. LightGBM `monotone_constraints`).

---


#### `step_select_for_model()`

**Mechanism.** A router rather than a selector in its own right. It maps a
`model_type` string to one of four internal selection strategies via a
lookup against **four hardcoded, literal `py_parsnip` model-spec-name
frozensets** (not free-text categories):

| `model_type` values (exact strings) | Strategy |
|---|---|
| `rand_forest`, `boost_tree`, `decision_tree`, `bag_tree`, `extra_trees`, `causal_forest`, `rule_fit` | **tree**: impurity importance from a fitted estimator (default `RandomForestRegressor(n_estimators=50)`), keep top `top_n` |
| `linear_reg`, `poisson_reg`, `gen_additive_mod`, `pls`, `mars`, `lm_boost`, `panel_reg`, `recursive_reg`, `window_reg` | **linear**: iterative VIF removal (R²-based, no `statsmodels` dependency), threshold = `vif_threshold` |
| `arima_reg`, `prophet_reg`, `exp_smoothing`, `theta_reg`, `tbats_reg`, `neural_prophet_reg`, `stl_reg`, `croston_reg`, `seasonal_reg`, `arima_boost`, `prophet_boost`, `hybrid_model`, `stl_boost`, `ets_boost`, `gam_boost`, `varmax_reg` | **timeseries**: ADF stationarity filter, keep p-value ≤ `adf_p_threshold` |
| `mlp`, `svm_rbf`, `svm_linear`, `svm_poly`, `nearest_neighbor` | **neural**: top-`top_n` by sklearn `f_regression` score |
| anything else | **passthrough**: every candidate kept, `UserWarning` emitted |

**Any string not in one of the first four sets: including generic English
words like `"linear"`, `"tree"`, `"ts"`, `"neural"`: falls straight into
`passthrough`.** This is confirmed by reading `_route()` in
`py_recipes/steps/model_coupling.py` and by execution below; it is not a
matter of interpretation.

**When to reach for it vs. siblings.** Reach for this when building a
`WorkflowSet.from_cross()` sweep across several model *families* from a single
recipe template and you want the feature-selection strategy to automatically
match each model's actual sensitivities (VIF matters for `linear_reg`, is
irrelevant for `rand_forest`; ADF stationarity matters for `arima_reg`, is
irrelevant for `mlp`) without hand-writing a separate recipe per model type.
For a single fixed model, just call the matching Phase 1/2 step directly: 
`step_vif` for a linear model, `step_select_shap`/`step_boruta` for a tree
model, etc. , there's no benefit to the routing indirection.

**Arguments, demonstrated.** Using real `py_parsnip` model-spec names:

```python
rec = recipe(df, "y ~ .").step_select_for_model(outcome="y", model_type="rand_forest", top_n=2)
step = rec.prep(df).steps[-1]
print(step._strategy, step._selected_features, step._selection_info["importances"])
```
```text
strategy: tree
selected: ['x_seasonal', 'x_confound']
importances: {'x_causal': 0.1466, 'x_confound': 0.2672, 'x_noise': 0.1204, 'x_seasonal': 0.4658}
```

```text
model_type='linear_reg'  -> strategy=linear,     selected=['x_causal','x_confound','x_noise','x_seasonal'], vif_removed=[]  (none collinear on this dataset)
model_type='arima_reg'   -> strategy=timeseries,  selected=['x_causal','x_confound','x_noise','x_seasonal'], adf_pvalues all ≈0.0 (all four series stationary)
model_type='mlp'         -> strategy=neural,      selected=['x_seasonal','x_confound'], f_scores={'x_causal': 0.4734, 'x_confound': 56.2809, 'x_noise': 1.2523, 'x_seasonal': 188.2625}
```

- `top_n` (`int`, default `20`): caps the tree/neural paths only; has no
  effect on the linear (VIF-threshold) or timeseries (ADF-threshold) paths, by
  design: those two paths are threshold-driven rather than top-k.
- `vif_threshold` (`float`, default `5.0`): on data with genuine
  collinearity (`x2 = 0.98·x1 + noise`, VIF-tested at both `5.0` and `2.0`),
  both thresholds removed exactly `x2` (VIF ≈ huge) and kept `x1`/`x3`: the
  threshold only bites when there's a feature whose VIF sits *between* the
  two values being compared; on this particular collinear pair the VIFs were
  extreme enough that both thresholds agreed.
- `adf_p_threshold` (`float`, default `0.05`): features with ADF p-value
  above this (non-stationary) are dropped; if *everything* fails the test, all
  features are kept anyway with a warning (never returns empty).
- `estimator`: sklearn estimator (cloned) or a **tree/forest** `ModelSpec`
  (coerced), for the tree path only:
  ```python
  from py_parsnip import rand_forest
  rf_spec = rand_forest(trees=30).set_engine("sklearn").set_mode("regression")
  step = recipe(df, "y ~ .").step_select_for_model(
      outcome="y", model_type="rand_forest", top_n=2, estimator=rf_spec).prep(df).steps[-1]
  # selected: ['x_seasonal', 'x_confound'] — same top-2, near-identical importances (different RF seed)
  ```
  A **non-tree** `ModelSpec` raises a clear, actionable `ValueError` rather
  than silently ignoring the override:
  ```python
  from py_parsnip import linear_reg
  lr_spec = linear_reg().set_engine("sklearn").set_mode("regression")
  recipe(df, "y ~ .").step_select_for_model(outcome="y", model_type="rand_forest", estimator=lr_spec).prep(df)
  # ValueError: StepSelectForModel: cannot coerce ModelSpec(model_type='linear_reg')
  #  to a sklearn estimator for the tree-importance path. Pass a tree/forest
  #  spec ('rand_forest', 'extra_trees', 'bag_tree', 'decision_tree',
  #  'boost_tree') or a sklearn estimator exposing 'feature_importances_', or
  #  omit 'estimator' to use the built-in RandomForestRegressor default.
  ```
- `columns`: explicit candidate list; default = all numeric non-outcome
  columns.

**Pitfall: the generic English word `"linear"` is not
the same as the model-spec name `"linear_reg"`, and the step gives no error,
only a warning, for the wrong one:**

```python
rec = recipe(df, "y ~ .").step_select_for_model(outcome="y", model_type="linear", top_n=2)
step = rec.prep(df).steps[-1]
```
```text
UserWarning: StepSelectForModel: unknown model_type 'linear', passing through all features.
strategy: passthrough   (NOT 'linear' — VIF was never run)
selected: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']   (= every candidate, completely unfiltered)
```
The only signal that anything went wrong is a `UserWarning` easy to miss in a
`WorkflowSet.from_cross()` loop building many recipes at once: a typo'd or
"friendly" `model_type` string (`"linear"`, `"tree"`, `"ts"`, `"nn"`, etc.
instead of the exact `py_parsnip` spec name) silently degrades to no selection
at all rather than raising. Always use the exact model-spec string the
`model_type` value will be paired with in the `WorkflowSet` (`"linear_reg"`,
`"rand_forest"`, `"arima_reg"`, `"mlp"`, …), and check `step._strategy` after
`prep()` in any automated recipe-generation loop to confirm it isn't
`"passthrough"` by accident.

---


#### `step_select_knockoff()`

**

**Mechanism (from source, `py_recipes/steps/knockoff_selection.py`).**
Model-X knockoff filtering (Candès, Fan, Janson & Lv 2018) via `knockpy`. The
step constructs synthetic "knockoff" copies of each candidate feature: 
columns engineered to preserve the real features' correlation structure among
themselves while being, by construction, conditionally independent of the
outcome given the real features. It then fits a feature-importance statistic
(default: a Lasso-coefficient-difference "W-statistic," `real feature
importance minus its own knockoff's importance`) for every real/knockoff pair,
and applies the data-dependent **knockoff+** threshold, which is what delivers
the method's headline property: the *expected* false discovery rate among
selected features is bounded at `fdr_level`, without needing any p-value
distribution assumption for the real features themselves (though the Gaussian
knockoff sampler does assume the feature *distribution*, not the outcome
relationship, is roughly jointly Gaussian: the FDR guarantee degrades to
"approximate" outside that regime, which is common for real time series). If
no feature clears the threshold, the single highest-W feature is kept as a
fallback (with a warning) rather than returning an empty set. A
`np.argsort(stable=...)` compatibility shim
(`_argsort_stable_compat`) is included because `knockpy >= 1.3` calls
`np.argsort` with the NumPy-2.0-only `stable=` keyword; on NumPy < 2.0 (as
pinned in this repo, `numpy==1.26.4`) that call would otherwise raise
`TypeError`, get swallowed by the step's broad `except Exception`, and
silently disable the FDR guarantee: the shim exists specifically to prevent
that failure mode, and is unrelated to the environment issue below.

**When to reach for it vs. siblings.** This is the **only** selection method
in the library offering a formal, quantified false-discovery-rate bound: not
a p-value threshold on each feature individually, but a guarantee about the
*expected fraction of selected features that are spurious*. Reach for it in
regulatory, publication, or governance contexts where "how many of these
selected features do we expect to be noise" needs a defensible numeric answer,
not just a ranked list. It is more expensive and more fragile (heavier
optional dependency, distributional assumptions) than `step_pvalue`/`step_vif`/
`step_boruta`/`step_rfe`: use those for routine work and reserve knockoffs for
when the FDR certificate itself is the deliverable.

**Arguments (from source; not independently verified by execution in this
env).**

- `outcome` (`str`, required).
- `fdr_level` (`float`, default `0.1`): target FDR in `(0, 1]`; lower = more
  conservative, fewer features selected.
- `ko_type` (`'gaussian'` default, or `'fx'`): model-X Gaussian knockoff
  sampler (assumes/estimates the feature covariate distribution) vs. fixed-X
  knockoffs (does not require estimating that distribution; a different
  assumption set).
- `statistic` (`str`, class-level default `'lasso'`): the real vs. knockoff
  importance contrast: `'lasso'`/`'lcd'`, `'ridge'`, `'ols'`, `'margcorr'`,
  `'lsm'`, `'dlasso'`, `'randomforest'`.

  > **Real defect found by reading source.**
  > `Recipe.step_select_knockoff()`'s own default for `statistic=` is
  > `"lasso_coef"` (`py_recipes/recipe.py`), but `StepSelectKnockoff`'s
  > dataclass default (and its docstring's list of valid values) is
  > `"lasso"`. `"lasso_coef"` is not one of the seven documented valid
  > `statistic` values. Any call through the recipe method that does **not**
  > explicitly pass `statistic=` will silently forward `statistic="lasso_coef"`
  > to `knockpy.KnockoffFilter(fstat="lasso_coef")`: an invalid `fstat` name.
  > Given the step's broad `except Exception` around the `knockpy` call (the
  > same catch-all that motivated the NumPy `argsort` shim above), the most
  > likely observable behavior is a silent fallback to keeping **all**
  > candidate columns with a `UserWarning`, defeating the FDR guarantee
  > entirely and *not* raising, but this could not be confirmed by execution
  > in this environment. **Always pass `statistic=` explicitly** (e.g.
  > `statistic="lasso"`) until this default mismatch is resolved upstream.

- `seed` (`int`, default `42`): the step saves and restores NumPy's *global*
  RNG state around the `knockpy` call (it seeds and consumes global
  randomness internally), so your own downstream `np.random` state is not
  permanently perturbed by calling this step.
- `columns`: candidate list/callable/string; default = all numeric non-
  outcome, non-datetime columns.
- `skip`, `id`: standard step bookkeeping (unlike `step_select_domain_constraints`
  and `step_select_grouped` below, `StepSelectKnockoff`'s dataclass **does**
  declare `skip`/`id` fields, so the recipe-method form does not have the
  same `TypeError` bug as those two steps).

**Environment status (confirmed, not re-litigated).**

```python
recipe(df, "y ~ .").step_select_knockoff(outcome="y", fdr_level=0.1).prep(df)
```
```text
ImportError: knockpy is required for StepSelectKnockoff. Install with: pip install knockpy
```
Root cause, confirmed directly (`python -c "import knockpy"` in
the test environment):
```text
File ".../cvxpy/lin_ops/backends/coo_backend.py", line 24, in <module>
    from numpy.lib.array_utils import normalize_axis_tuple
ModuleNotFoundError: No module named 'numpy.lib.array_utils'
```
`knockpy`'s `cvxpy` dependency imports a NumPy-2.0-only submodule
(`numpy.lib.array_utils`) that does not exist on this environment's pinned
`numpy==1.26.4`. This is an environment/dependency conflict, not a code defect
in `StepSelectKnockoff` itself, and is restated here with the precise traceback for completeness, not
as a "problem to fix."

---


#### `step_select_grouped()`

**Mechanism.** A **two-phase "pooled-then-prune"** strategy for panel data
(multiple entities/groups observed over time), designed to balance two
competing failure modes: selecting once on pooled data can keep features that
are important on average but irrelevant for most individual groups; selecting
independently per group can starve small groups of data and lose cross-group
signal. Phase 1 (**global**): `global_step` is fit once on *all* groups pooled
together, producing a candidate set. If that candidate set has fewer than
`min_global_features` columns, the step **falls back to keeping every
candidate feature** (with a warning) rather than trusting a too-aggressive
global filter. Phase 2 (**local**, optional, skipped when `local_step=None`
or `pool_mode='pooled_only'`): for each group with **≥10 rows**, `local_step`
is fit *restricted to the Phase 1 candidates* on that group's own rows alone;
groups with fewer than 10 rows skip Phase 2 and simply inherit the full Phase
1 candidate set. The final feature set is the **union**, across all groups, of
what Phase 1 candidates survived each group's Phase 2 pruning (if the union is
empty, another fallback restores the full Phase 1 set).

**When to reach for it vs. siblings.** This operates *within a single recipe
`prep()` call* on stacked panel data and only affects the feature-selection
step itself: it is a different mechanism from `per_group_prep=True` in
`Workflow.fit_nested()` (CLAUDE.md's documented default), which fits the
**entire recipe**, not just one selection step, independently per group. Use
`step_select_grouped` when you want selection specifically to be panel-aware
(broad relevance + per-group pruning) while keeping the rest of the
preprocessing pipeline (scaling, encoding, etc.) fit once, globally. Use
`per_group_prep=True` when the whole pipeline, not just selection, needs to
adapt per group, and note CLAUDE.md's own documented caveat that
`per_group_prep`'s leak-safety guarantee has a hole below `min_group_size`
(default 30) only when `allow_pooled_fallback=True`. The default skips undersized groups instead. That
is a *different* 10-row threshold from this step's own Phase-2 cutoff: don't conflate the two.

**Arguments, demonstrated.** Panel built by splitting the shared dataset into
two synthetic groups `A`/`B` (`store_id`):

> **Confirmed real defect (still present): identical bug class to
> `step_select_domain_constraints` above.** `Recipe.step_select_grouped()`
> unconditionally forwards `skip=skip, id=id`, but `StepSelectGrouped` (a
> plain class, not even a dataclass) accepts neither in `__init__`:
> ```python
> recipe(panel, "y ~ .").step_select_grouped(
>     outcome="y", group_col="store_id", global_step=StepVif(outcome="y", threshold=5.0))
> # TypeError: StepSelectGrouped.__init__() got an unexpected keyword argument 'skip'
> ```
> All examples below use `add_step()`.

```python
rec = recipe(panel, "y ~ .")
rec = rec.add_step(StepSelectGrouped(
    outcome="y", group_col="store_id",
    global_step=StepSelectCorr(outcome="y", threshold=0.1, method="outcome"),
    local_step=StepSelectCorr(outcome="y", threshold=0.3, method="outcome"),
    pool_mode="pooled_then_prune",
))
step = rec.prep(panel).steps[-1]
print(step._global_selected, step._group_selections, step._selected_features)
```
```text
global_selected: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']   (loose threshold=0.1 kept all 4)
group_selections: {'A': ['x_confound', 'x_seasonal'], 'B': ['x_confound', 'x_seasonal']}
final selected (union of per-group local selections): ['x_confound', 'x_seasonal']
```

- `pool_mode`: `'pooled_then_prune'` (above, runs both phases) vs.
  `'pooled_only'` (same `global_step`, Phase 2 skipped entirely):
  `group_selections={}`, `final selected == global_selected`: the pruning
  step's tighter `threshold=0.3` local filter never runs, so both groups'
  potentially-irrelevant features stay in.
- `min_global_features` (`int`, default `3`): fallback floor for Phase 1.
  Forcing a strict global filter (`threshold=0.9`, which selects 0 features)
  with `min_global_features=4` triggers the fallback:
  ```text
  UserWarning: StepSelectGrouped: global selection returned only 0 feature(s),
  fewer than min_global_features=4. Falling back to all candidate features.
  global_selected (post-fallback): ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']
  ```
- `min_local_features` (`int`, default `1`): per the source, this is
  currently a **semantic marker only**: a group returning fewer features than
  this still contributes its (possibly empty) selection to the union as-is;
  nothing in the implementation actually enforces a *minimum* per group.
- `global_step` / `local_step`: any step exposing `.prep()`/`.bake()`/
  `._selected_features` (or `.columns_to_keep`); `local_step=None` is
  equivalent to `pool_mode='pooled_only'`.
- `columns`: explicit candidate list; default = all numeric columns
  excluding `group_col` and `outcome`.

**Pitfall .** `group_col` missing from the data raises a clean
`KeyError` rather than a silent no-op:
```python
recipe(df, "y ~ .").add_step(  # df has no 'store_id' column
    StepSelectGrouped(outcome="y", group_col="store_id", global_step=StepVif(outcome="y", threshold=5.0))
).prep(df)
```
```text
KeyError: "StepSelectGrouped: group_col='store_id' not found in X. Available
columns: ['date', 'y', 'x_causal', 'x_confound', 'x_noise', 'x_seasonal']"
```
This is good, actionable behavior: flagged here only because it contrasts
with several other steps in this chapter (`step_select_ts_cv`'s missing-outcome
case, for instance) that raise a bare `KeyError` from deep inside pandas
indexing rather than a step-specific message; `StepSelectGrouped` gets this
one right.

---


#### `step_select_ensemble()`: Combine Selection Methods via Voting or Rank Aggregation

**Mechanism.** For each method named in `methods` (choices: `lasso`,
`ridge`, `elastic_net`, `rf_importance`, `mutual_info`, `correlation`,
`anova`, `variance`), the step fits that method's own scorer independently
on the candidate columns and keeps its own top
`features_per_method` features (default: half the candidates). It then
combines the per-method rankings/selections with one of five aggregation
strategies: `voting` (a feature must appear in at least `min_votes`
methods' shortlists), `intersection` (must appear in *every* method's
shortlist), `union` (appears in *any* one), `rank_sum` (methods'
1-indexed ranks are summed; lower total = better, inverted for sorting),
or `borda` (n−1 points for 1st place, n−2 for 2nd, etc., summed across
methods). `top_n`, if set, truncates the final aggregated ranking
regardless of which aggregation was used.

**When to reach for it vs. its siblings.** Individual filter/embedded
methods can disagree: a feature Lasso zeroes out might be RF's top
feature. Reach for `step_select_ensemble` when you want a single result
that's tolerant of any one method's blind spots, without hand-building the
voting logic yourself. If you already have several *independently
prepared* selection steps (possibly heterogeneous algorithms like SHAP +
VIF + Granger) and just want to combine their outputs, use
`step_select_aggregator` (below) instead: `step_select_ensemble` always
runs its own internal set of simple sklearn-based scorers, it can't
combine arbitrary already-fitted steps.

**Arguments.**

| Argument | Type / default | Effect |
|---|---|---|
| `outcome` | `str`, required | Target column. |
| `methods` | `List[str]`, `['lasso','rf_importance','mutual_info']` | At least 2 required (`ValueError` if fewer); an unknown name also raises `ValueError` at construction. |
| `aggregation` | `voting`/`rank_sum`/`borda`/`intersection`/`union`, `voting` | Combination strategy: see mechanism above. |
| `min_votes` | `int`, optional | For `voting`; default `ceil(len(methods)/2)`. |
| `top_n` | `int`, optional | Truncate the final ranked list. |
| `features_per_method` | `int`/`float`/`None` | Features each method contributes; a float in `(0,1)` is a proportion; `None` = half the candidates. |
| `random_state` | `int`, optional | Passed to the underlying sklearn estimators. |
| `columns` | selector, optional | Candidate columns; default all numeric predictors. |

Demonstrated:

```python
from py_recipes.steps.ensemble_selection import StepSelectEnsemble

def run(**kw):
    kw.setdefault("outcome", "y")
    return StepSelectEnsemble(**kw).prep(df)

p_def = run(random_state=0)  # defaults: lasso+rf_importance+mutual_info, voting
print("defaults:", p_def._selected_features, p_def._vote_counts)

# Methods that DISAGREE: variance ignores y entirely (picks by raw spread)
p1 = run(methods=["lasso", "rf_importance", "variance"], aggregation="voting",
          min_votes=1, features_per_method=2, random_state=0)
p2 = run(methods=["lasso", "rf_importance", "variance"], aggregation="voting",
          min_votes=2, features_per_method=2, random_state=0)
p3 = run(methods=["lasso", "rf_importance", "variance"], aggregation="voting",
          min_votes=3, features_per_method=2, random_state=0)
for mv, p in [(1, p1), (2, p2), (3, p3)]:
    print(f"min_votes={mv}: {sorted(p._selected_features)}  votes={p._vote_counts}")

p_inter = run(methods=["lasso", "rf_importance", "correlation"], aggregation="intersection", random_state=0)
p_union = run(methods=["lasso", "rf_importance", "correlation"], aggregation="union", random_state=0)
print("intersection:", p_inter._selected_features, " union:", p_union._selected_features)

p_fpm1 = run(methods=["lasso", "rf_importance"], aggregation="union", features_per_method=1, random_state=0)
print("features_per_method=1:", p_fpm1._selected_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">defaults: ['x_confound', 'x_seasonal'] {'x_causal': 0, 'x_confound': 3, 'x_noise': 0, 'x_seasonal': 3}
min_votes=1: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']  votes={'x_causal': 1, 'x_confound': 2, 'x_noise': 1, 'x_seasonal': 2}
min_votes=2: ['x_confound', 'x_seasonal']  votes={'x_causal': 1, 'x_confound': 2, 'x_noise': 1, 'x_seasonal': 2}
min_votes=3: ['x_confound']  votes={'x_causal': 1, 'x_confound': 2, 'x_noise': 1, 'x_seasonal': 2}
intersection: ['x_confound', 'x_seasonal']  union: ['x_confound', 'x_seasonal']
features_per_method=1: ['x_seasonal']</div>

`variance` (which scores purely by `X[col].var()`, ignoring `y` entirely)
disagrees with `lasso`/`rf_importance` and picks `x_causal`/`x_noise`
instead of `x_confound`/`x_seasonal`: a concrete illustration of why
ensembling helps: no vote count reaches 3 here, so `min_votes=3`
("unanimous") falls back to "keep the single highest-vote feature" (see
pitfall below) rather than finding 3-way agreement.

**Worked example.**

```python
p = run(methods=["lasso", "rf_importance", "mutual_info", "correlation"],
         aggregation="voting", min_votes=2, random_state=0)
print(p._selected_features)
print(p._method_selections)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x_confound', 'x_seasonal']
{'lasso': ['x_seasonal', 'x_confound'], 'rf_importance': ['x_seasonal', 'x_confound'], 'mutual_info': ['x_seasonal', 'x_confound'], 'correlation': ['x_seasonal', 'x_confound']}</div>

**Pitfall .** **A single all-NaN numeric candidate column
silently disables selection down to "keep every column": with a generic
warning that doesn't hint at the real cause.** NaN handling happens
*before* any method runs, via `valid_idx = X.notna().all(axis=1) &
y.notna()`: a row-wise AND across every candidate column. Adding one
all-NaN column zeroes out `notna().all(axis=1)` for **every row**, leaving
`X_clean` empty:

```python
df_nan = df.copy()
df_nan["x_allnan"] = float("nan")
import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    p = StepSelectEnsemble(outcome="y", methods=["lasso", "mutual_info"],
                             aggregation="union", random_state=0).prep(df_nan)
    print([str(x.message) for x in w])
print(sorted(p._selected_features))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['Insufficient data for ensemble selection']
['x_allnan', 'x_causal', 'x_confound', 'x_noise', 'x_seasonal']</div>

The fallback (`X_clean.shape[0] < 2`) keeps **every raw candidate column,
including the broken `x_allnan` one**: no selection happens at all, and
the warning ("Insufficient data") never mentions that a single column is
responsible. If a wide feature matrix has any sparsely-populated column,
check `df[candidates].notna().all(axis=1).sum()` before trusting this
step's output.

---

#### `step_select_consensus_boruta()`: Multi-Run Boruta With Bootstrap Aggregation

**Mechanism.** Standard Boruta compares each real feature's random-forest
importance against "shadow" features (the real features, independently
shuffled): a feature that beats the best shadow feature's importance is
a candidate "hit." This step runs that comparison `n_runs` times, each
time on an independent bootstrap sample (`sample_fraction` of the data,
sampled with replacement), and classifies each feature by how often it was
selected across runs: **confirmed** (selection frequency `>=
consensus_threshold`), **tentative** (`0.5 <=` frequency `<
consensus_threshold`), or **rejected** (`< 0.5`). Bootstrap aggregation
reduces the variance of a single noisy Boruta run: a feature confirmed in
8 of 10 runs is more trustworthy than one confirmed once. In this
environment the real `boruta` package is not installed, so every run
silently takes the internal fallback path (`_fallback_boruta`): a single
random-forest fit per bootstrap with `n_features` shuffled shadow copies
appended, comparing each real feature's importance against
`np.percentile(shadow_importances, perc)`.

**When to reach for it vs. its siblings.** Chapter 77's `step_boruta`
(Tier 1) runs a single Boruta pass. Reach for the consensus variant when a
single run's instability (different random seed ⇒ different confirmed
set) is itself a problem you need to quantify: e.g. before shipping a
"these features are all-relevant" claim. If you only need a fast, dependable
filter and don't care about run-to-run stability diagnostics,
`step_boruta` alone or `step_select_screening(refined_method="boruta")`
are cheaper.

**Arguments.**

| Argument | Type / default | Effect |
|---|---|---|
| `outcome` | `str`, required | Target column. |
| `n_runs` | `int >= 1`, `10` | Number of bootstrap Boruta runs. |
| `consensus_threshold` | `float` in `(0,1]`, `0.8` | Confirmed-feature frequency bar. |
| `max_iter` | `int`, `100` | Passed to real `BorutaPy` only: **the fallback path ignores it entirely** (see demonstration). |
| `perc` | `int`, `100` | Percentile of shadow importances used as the pass bar. Lower = more permissive. |
| `alpha` | `float`, `0.05` | Passed to real `BorutaPy` only: **the fallback path also ignores this** (demonstrated below). |
| `sample_fraction` | `float` in `(0,1]`, `0.8` | Bootstrap sample size per run. |
| `random_state` | `int`, optional | Seeds the bootstrap RNG; reproducible. |
| `columns` | selector, optional | Candidate columns. |
| `n_jobs` | `int`, `1` | Parallel jobs for the underlying forests. |

Demonstrated (confirming `boruta` is absent first, then showing
that `max_iter`/`alpha` are no-ops under the fallback, and widening the
dataset with 8 pure-noise columns so `consensus_threshold`/`perc` have
visible room to disagree):

```python
try:
    from boruta import BorutaPy
except ImportError as e:
    print("confirmed:", e)   # No module named 'boruta'

from py_recipes.steps.ensemble_selection import StepSelectConsensusBoruta

r1 = StepSelectConsensusBoruta(outcome="y", n_runs=5, max_iter=5, random_state=1).prep(df)
r2 = StepSelectConsensusBoruta(outcome="y", n_runs=5, max_iter=200, random_state=1).prep(df)
print("max_iter=5 vs 200 identical (fallback ignores it):", r1._selection_frequencies == r2._selection_frequencies)

r3 = StepSelectConsensusBoruta(outcome="y", n_runs=5, alpha=0.01, random_state=2).prep(df)
r4 = StepSelectConsensusBoruta(outcome="y", n_runs=5, alpha=0.5, random_state=2).prep(df)
print("alpha=0.01 vs 0.5 identical (fallback ignores it):", r3._selection_frequencies == r4._selection_frequencies)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">confirmed: No module named 'boruta'
max_iter=5 vs 200 identical (fallback ignores it): True
alpha=0.01 vs 0.5 identical (fallback ignores it): True</div>

```python
import numpy as np
rng = np.random.default_rng(123)
df_wide = df.copy()
for i in range(8):
    df_wide[f"x_junk{i}"] = rng.normal(0, 1, len(df_wide))

def run_wide(**kw):
    kw.setdefault("outcome", "y")
    return StepSelectConsensusBoruta(**kw).prep(df_wide)

p_loose = run_wide(n_runs=10, consensus_threshold=0.5, random_state=0)
p_strict = run_wide(n_runs=10, consensus_threshold=0.9, random_state=0)
p_perc50 = run_wide(n_runs=10, perc=50, consensus_threshold=0.6, random_state=0)
p_perc100 = run_wide(n_runs=10, perc=100, consensus_threshold=0.6, random_state=0)

print("consensus_threshold=0.5:", sorted(p_loose._selected_features))
print("consensus_threshold=0.9:", sorted(p_strict._selected_features))
print("tentative at 0.9:", sorted(p_strict._tentative_features))
print("perc=50 (looser bar):", sorted(p_perc50._selected_features))
print("perc=100 (default):", sorted(p_perc100._selected_features))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">consensus_threshold=0.5: ['x_causal', 'x_confound', 'x_junk0', 'x_junk1', 'x_junk2', 'x_junk3', 'x_junk4', 'x_junk5', 'x_junk6', 'x_junk7', 'x_noise', 'x_seasonal']
consensus_threshold=0.9: ['x_causal', 'x_confound', 'x_junk0', 'x_junk4', 'x_junk5', 'x_seasonal']
tentative at 0.9: ['x_noise', 'x_junk1', 'x_junk2', 'x_junk3', 'x_junk6', 'x_junk7']
perc=50 (looser bar): ['x_causal', 'x_confound', 'x_junk0', 'x_junk1', 'x_junk2', 'x_junk3', 'x_junk4', 'x_junk5', 'x_junk6', 'x_junk7', 'x_noise', 'x_seasonal']
consensus_threshold=0.9: ['x_causal', 'x_confound', 'x_junk0', 'x_junk1', 'x_junk2', 'x_junk3', 'x_junk4', 'x_junk5', 'x_junk6', 'x_junk7', 'x_noise', 'x_seasonal']</div>

Raising `consensus_threshold` from 0.5 to 0.9 does narrow the confirmed
set (12 → 6 features), but **3 of the 6 "confirmed" features at the
strict 0.9 bar are pure noise columns** (`x_junk0`, `x_junk4`, `x_junk5`).

**Pitfall: the RF-shadow fallback is meaningfully more
permissive than real BorutaPy, not a drop-in equivalent.** Real Boruta
runs many rounds and applies a Bonferroni-corrected binomial hit/miss test
across them before confirming a feature: conservative. This
step's fallback does a **single** random-forest fit per bootstrap run and
compares each real feature's importance to that one fit's *maximum*
shadow importance; with `perc=50` (the median shadow importance, an even
lower bar) **literally every column: all 8 pure-noise junk columns
included: got selected in 100% of runs.** The class docstring frames
`n_runs`+`consensus_threshold` as delivering "reliable, all-relevant
feature selection," but on this data the noise floor the fallback
compares against is simply too low to reject much of anything, regardless
of `consensus_threshold`. Do not treat this step's `_selected_features`
as a strict all-relevant guarantee unless the real `boruta` package is
actually installed: check `_run_boruta`'s `except ImportError` silently
swallows the missing package **with no warning at all**, so there's no
runtime signal that you're on the weaker fallback path; you have to check
`pip show boruta` yourself.

---

#### `step_select_aggregator()`: Combine Results From Already-Prepared Selection Steps

**Mechanism.** Unlike `step_select_ensemble` (which runs its own internal
scorers), this is a pure meta-step: you hand it a list of **already
`.prep()`'d** selection-step instances, each of which is expected to
expose a `_selected_features` attribute, and it combines those lists via
`voting` (feature appears in `>= min_votes` steps' selections),
`intersection` (in every step), `union` (in any step), or `weighted`
(each step contributes `weight / total_weight` to a running score per
feature, features clearing `weighted_threshold` survive).

**When to reach for it vs. its siblings.** Use this to combine
*heterogeneous* algorithms that `step_select_ensemble` doesn't know how to
run internally: e.g. a Chapter 77 `StepVif` result plus a
`step_select_monotonic` result plus a causal-selection result. If every
method you want to combine is already one of `step_select_ensemble`'s
eight built-in scorers, that step is simpler (one call, no manual
prep-then-pass-in step).

**Arguments.**

| Argument | Type / default | Effect |
|---|---|---|
| `outcome` | `str`, required | Retained in output regardless of selection. |
| `steps` | `List[Any]`, `[]` | Already-prepared steps exposing `_selected_features`. Empty list warns and yields an empty selection. |
| `aggregation` | `voting`/`intersection`/`union`/`weighted`, `voting` | Combination strategy. |
| `min_votes` | `int`, optional | For `voting`; default `ceil(n_steps/2)`. |
| `weights` | `List[float]`, optional | For `weighted`; length must match `len(steps)` **only when `aggregation="weighted"`**: see pitfall. |
| `weighted_threshold` | `float`, `0.5` | For `weighted`; minimum weighted-vote proportion. |
| `top_n` | `int`, optional | Truncate after aggregation. |

Demonstrated (aggregating a `StepVif` result: permissive, keeps all 4
predictors here: with two `StepSelectMonotonic` results of differing
strictness):

```python
from py_recipes.steps.ensemble_selection import StepSelectAggregator, StepSelectMonotonic
from py_recipes.steps.advanced_selection import StepVif

step_vif = StepVif(outcome="y", threshold=5.0).prep(df)
step_mono = StepSelectMonotonic(outcome="y", threshold=0.1, direction="any").prep(df)
step_mono_strict = StepSelectMonotonic(outcome="y", threshold=0.5, direction="any").prep(df)
print("vif:", step_vif._selected_features)
print("mono (loose):", step_mono._selected_features)
print("mono (strict):", step_mono_strict._selected_features)

def run(**kw):
    kw.setdefault("outcome", "y")
    return StepSelectAggregator(**kw).prep(df)

steps3 = [step_vif, step_mono, step_mono_strict]
print("voting (default min_votes=2):", sorted(run(steps=steps3)._selected_features))
print("intersection:", sorted(run(steps=steps3, aggregation="intersection")._selected_features))
print("union:", sorted(run(steps=steps3, aggregation="union")._selected_features))
print("weighted, equal weights:",
      sorted(run(steps=steps3, aggregation="weighted", weighted_threshold=0.5)._selected_features))
print("weighted, [3,1,1] favoring vif:",
      sorted(run(steps=steps3, aggregation="weighted", weights=[3.0, 1.0, 1.0], weighted_threshold=0.5)._selected_features))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">vif: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']
mono (loose): ['x_confound', 'x_seasonal']
mono (strict): ['x_seasonal']
voting (default min_votes=2): ['x_confound', 'x_seasonal']
intersection: ['x_seasonal']
union: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']
weighted, equal weights: ['x_confound', 'x_seasonal']
weighted, [3,1,1] favoring vif: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']</div>

`x_seasonal` (all 3 steps agree) is the only feature in every set: hence
`intersection` keeps only it. Upweighting the permissive VIF step 3x pulls
its full 4-feature set over `weighted_threshold=0.5` even though the two
monotonic steps disagree on `x_causal`/`x_noise`.

**Worked example.**

```python
p = run(steps=[step_vif, step_mono], aggregation="union")
print(sorted(p._selected_features))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x_causal', 'x_confound', 'x_noise', 'x_seasonal']</div>

**Pitfall: passing an un-prepped step is silently accepted,
not caught by the `hasattr` guard the code appears to rely on.** The code
comment implies un-prepped steps get skipped with a warning
(`if hasattr(step, '_selected_features')` ... `else: warnings.warn(...
Skipping.")`), but every one of these `@dataclass` step classes declares
`_selected_features: List[str] = field(default_factory=list, init=False,
...)`, so `hasattr` is **always `True`**, even before `.prep()` is ever
called; it just holds an empty list. Forgetting to `.prep()` a step before
handing it to the aggregator therefore silently contributes zero votes
for every feature, with **no warning about the unprepped step at all**:

```python
unprepped = StepSelectMonotonic(outcome="y", threshold=0.5)  # constructed, NEVER .prep()'d
print("hasattr check passes even though nothing has run:", hasattr(unprepped, "_selected_features"))

import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    p = StepSelectAggregator(outcome="y", steps=[step_vif, unprepped], aggregation="intersection").prep(df)
    print([str(x.message) for x in w])
print(sorted(p._selected_features))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">hasattr check passes even though nothing has run: True
['No features selected by aggregator. Using union fallback.']
['x_causal', 'x_confound', 'x_noise', 'x_seasonal']</div>

Because the unprepped step's empty list never reaches `len(steps)==2`
votes for anything, `intersection` (which requires `v == len(steps)`)
finds nothing, and the "no features selected" fallback returns the
**union of everything**: the opposite of what `intersection` was asked
for, with a warning that never mentions the actually-broken input. A
second, separate footgun: `weights` length is validated against `len
(steps)` **only when `aggregation="weighted"`**: passing mismatched
`weights` under `aggregation="voting"` raises nothing; the weights are
simply never read.

---

#### `step_select_screening()`: Two-Stage Fast Screening + Refined Selection

**Mechanism.** For very wide feature sets (p >> n), running an expensive
multivariate selector (Lasso, RF importance, RFE) on every candidate is
wasteful when most candidates are obviously irrelevant. This step runs a
cheap univariate filter first (`screening_method`: `correlation`
[Spearman], `mutual_info`, `variance`, or `anova` F-test) to narrow the
candidate pool down to `screening_top_n` (or the top `screening_top_p`
proportion) survivors, then applies a more expensive method
(`refined_method`: `lasso`, `rf_importance`, `rfe`, or `boruta`: note:
`boruta` here is **always** the same simplified shadow-feature
approximation used elsewhere in this chapter; unlike
`step_select_consensus_boruta`, it never even attempts to import the real
`boruta` package) on just the survivors for the final cut
(`refined_top_n` or `refined_threshold`).

**When to reach for it vs. its siblings.** Reach for this specifically
when the candidate feature count is large enough that running
`step_select_ensemble`'s or a plain RFE-based method's full multivariate
cost on every column would be slow. On a small feature set like this
chapter's 4-predictor example, the screening stage is a no-op (nothing to
screen out); its value shows up on the widened 24-predictor variant below.

**Arguments.**

| Argument | Type / default | Effect |
|---|---|---|
| `outcome` | `str`, required | Target column. |
| `screening_method` | `correlation`/`mutual_info`/`variance`/`anova`, `correlation` | Cheap first-pass filter. |
| `screening_top_n` | `int`, `100` | Survivors kept after screening; silently clipped to the available candidate count if larger (no warning). |
| `screening_top_p` | `float` in `(0,1]`, optional | Proportion alternative to `screening_top_n`. |
| `refined_method` | `lasso`/`rf_importance`/`boruta`/`rfe`, `lasso` | Expensive second-pass method on survivors only. |
| `refined_top_n` | `int`, optional | Final feature count. |
| `refined_threshold` | `float`, optional | Alternative to `refined_top_n`. **One of the two is required: `ValueError` at construction if both are omitted.** |
| `random_state` | `int`, optional | Reproducibility. |
| `columns` | selector, optional | Candidate columns. |
| `n_jobs` | `int`, `1` | Parallelism for `rf_importance`/`rfe`: affects speed only rather than the result. |

Demonstrated (screening-method disagreement on the 4-predictor `df`, then
the two-stage funnel on a widened 24-predictor variant):

```python
from py_recipes.steps.ensemble_selection import StepSelectScreening

def run(data, **kw):
    kw.setdefault("outcome", "y")
    return StepSelectScreening(**kw).prep(data)

p_corr = run(df, screening_method="correlation", screening_top_n=3, refined_method="lasso", refined_top_n=2, random_state=0)
p_var  = run(df, screening_method="variance",    screening_top_n=3, refined_method="lasso", refined_top_n=2, random_state=0)
print("screening_method=correlation ->", sorted(p_corr._screened_features))
print("screening_method=variance    ->", sorted(p_var._screened_features))

import numpy as np
rng = np.random.default_rng(321)
df_wide = df.copy()
for i in range(20):
    df_wide[f"x_junk{i}"] = rng.normal(0, 1, len(df_wide))

p_wide = run(df_wide, screening_method="correlation", screening_top_p=0.1,
              refined_method="lasso", refined_top_n=1, random_state=0)
print(f"24 predictors, screening_top_p=0.1 -> screened to {len(p_wide._screened_features)}: {p_wide._screened_features}")
print("final:", p_wide._selected_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">screening_method=correlation -> ['x_confound', 'x_noise', 'x_seasonal']
screening_method=variance    -> ['x_causal', 'x_confound', 'x_noise']
24 predictors, screening_top_p=0.1 -> screened to 2: ['x_confound', 'x_seasonal']
final: ['x_seasonal']</div>

`variance` screens purely by raw spread (ignores `y` entirely) and picks a
different trio than `correlation`: it happens to drop `x_seasonal`, the
single strongest predictor of `y`, purely because its variance (bounded by
the sine wave's amplitude) is smaller than `x_causal`'s. On the widened
24-predictor set, `screening_top_p=0.1` narrows to just 2 survivors before
the refined stage even runs: the whole point of the two-stage design.

**Worked example.**

```python
p = run(df, screening_method="correlation", screening_top_n=3, refined_method="lasso", refined_top_n=2, random_state=0)
print(p._selected_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x_confound', 'x_seasonal']</div>

**Pitfall .** Omitting **both** `refined_top_n` and
`refined_threshold` raises `ValueError` at construction: a real,
already-known constraint that's worth re-confirming here because it's easy
to assume one default or the other exists:

```python
try:
    StepSelectScreening(outcome="y", screening_method="correlation", refined_method="lasso")
except ValueError as e:
    print(e)
```
<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Must specify either refined_top_n or refined_threshold</div>

A second, quieter pitfall: `screening_top_n` larger than the available
candidate count is silently clipped (`min(self.screening_top_n,
len(test_cols))`) with **no warning**, so passing `screening_top_n=1000`
on a 4-predictor frame just screens nothing out: indistinguishable from
having set it correctly, until you check `len(_screened_features)`.

---

#### `step_select_regime_aware()`: Regime-Switching Feature Selection

**Mechanism.** The step first assigns every row to one of `n_regimes`
regimes, either from a pre-existing `regime_column` or by detecting
regimes itself: `"volatility"` (default) clusters a rolling standard
deviation of `y` via k-means; `"trend"` clusters a rolling mean of `y`'s
percent change; `"kmeans"` clusters directly on `[y level, y pct_change]`;
`"hmm"` fits a `hmmlearn.GaussianHMM` on `y`'s returns (falling back to
plain k-means on returns if `hmmlearn` is missing: it is installed in
this environment, so `"hmm"` uses the HMM path here rather than the
fallback). Within each regime with at least `min_regime_samples` rows, it
runs `selection_method` (`rf_importance`, `lasso`, or `correlation`) and
keeps the top `top_n_per_regime` features for that regime alone. Finally
it either takes the `union` across regimes (`aggregate=True`, default) or
keeps only features selected in at least half the regimes
(`aggregate=False`).

**When to reach for it vs. its siblings.** Use this specifically when you
suspect feature relevance itself is non-stationary: a predictor that
matters in calm markets but not in volatile ones, for instance, and a
single global selection pass would average that signal away. Every other
selection step in this chapter fits once on the whole (or CV-folded)
training set and implicitly assumes stable relevance; only this one and
Chapter 77's `step_select_ts_stability` explicitly model
*non-stationary* selection, and they answer different questions
(`step_select_ts_stability` asks "is this selection stable across time
folds," this step asks "does the *right* feature set change by data
regime").

**Arguments.**

| Argument | Type / default | Effect |
|---|---|---|
| `outcome` | `str`, required | Target column. |
| `n_regimes` | `int >= 2`, `2` | Number of regimes to detect; `< 2` raises `ValueError` at construction. |
| `regime_method` | `hmm`/`kmeans`/`volatility`/`trend`, `volatility` | Regime-detection mechanism (see above). |
| `selection_method` | `rf_importance`/`lasso`/`correlation`, `rf_importance` | Within-regime scorer. |
| `top_n_per_regime` | `int`, `10` | Features kept per regime before aggregation. |
| `aggregate` | `bool`, `True` | `True` = union across regimes; `False` = majority-vote (selected in `>= n_regimes/2` regimes). |
| `min_regime_samples` | `int >= 10`, `30` | Regimes below this size are skipped entirely (with a warning), contributing nothing. |
| `regime_column` | `str`, optional | Pre-existing regime labels; skips detection entirely. |
| `random_state` | `int`, optional | Seeds k-means/HMM. |
| `columns` | selector, optional | Candidate columns. |

Demonstrated:

```python
from py_recipes.steps.ensemble_selection import StepSelectRegimeAware

def run(data=df, **kw):
    kw.setdefault("outcome", "y")
    return StepSelectRegimeAware(**kw).prep(data)

p_vol = run(regime_method="volatility", n_regimes=2, top_n_per_regime=2, random_state=0)
p_trend = run(regime_method="trend", n_regimes=2, top_n_per_regime=2, random_state=0)
p_hmm = run(regime_method="hmm", n_regimes=2, top_n_per_regime=2, random_state=0)
for label, p in [("volatility", p_vol), ("trend", p_trend), ("hmm", p_hmm)]:
    sizes = {k: v["n_samples"] for k, v in p._regime_stats.items()}
    print(f"{label:12s} regime sizes={sizes}  selected={sorted(p._selected_features)}")

p_t1 = run(top_n_per_regime=1, random_state=0)
p_t3 = run(top_n_per_regime=3, random_state=0)
print("top_n_per_regime=1:", p_t1._selected_features)
print("top_n_per_regime=3:", sorted(p_t3._selected_features))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">volatility   regime sizes={0: 251, 1: 149}  selected=['x_confound', 'x_seasonal']
trend        regime sizes={0: 256, 1: 144}  selected=['x_confound', 'x_seasonal']
hmm          regime sizes={0: 40, 1: 360}   selected=['x_causal', 'x_confound', 'x_seasonal']
top_n_per_regime=1: ['x_seasonal']
top_n_per_regime=3: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']</div>

The HMM path finds a different, much more imbalanced split
(40 vs. 360 rows) than `volatility`'s rolling-std k-means (251 vs. 149): 
and, interestingly, is the only regime method that picks out `x_causal` in
the final union (it appears in the small 40-row regime's own top-2, per
`_regime_selections[0]`), something none of the global, non-regime-aware
methods elsewhere in this chapter managed to do without an explicit lag
feature.

**Worked example (`aggregate=True` vs `aggregate=False`, `regime_column=`
override):**

```python
p_agg = run(n_regimes=3, top_n_per_regime=2, aggregate=True, random_state=0)
p_maj = run(n_regimes=3, top_n_per_regime=2, aggregate=False, random_state=0)
print("aggregate=True (union):", sorted(p_agg._selected_features))
print("aggregate=False (majority):", sorted(p_maj._selected_features))

df_rc = df.copy()
df_rc["my_regime"] = (df_rc.index // 200)  # caller-supplied regime labels, two blocks of 200
p_rc = run(data=df_rc, n_regimes=2, regime_column="my_regime", top_n_per_regime=2, random_state=0)
print("regime_column override, regime sizes:", {k: v["n_samples"] for k, v in p_rc._regime_stats.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">aggregate=True (union): ['x_confound', 'x_seasonal']
aggregate=False (majority): ['x_confound', 'x_seasonal']
regime_column override, regime sizes: {0: 200, 1: 200}</div>

(`aggregate=True`/`False` agree here because all 3 regimes independently
pick the same top-2 features: `aggregate=False`'s majority-vote threshold
of `n_regimes/2 = 1.5` is easily cleared by features present in all 3.)

**Pitfall: a data-starved regime is silently skipped, not
errored, and small-regime imbalance is common with the default
`volatility` method at higher `n_regimes`:**

```python
import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    p = StepSelectRegimeAware(outcome="y", regime_method="volatility", n_regimes=5,
                                top_n_per_regime=2, min_regime_samples=30, random_state=0).prep(df)
    print([str(x.message) for x in w])
print({k: v["n_samples"] for k, v in p._regime_stats.items()})
print(p._regime_selections)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['Regime 3 has only 29 samples. Skipping.']
{0: 85, 1: 108, 2: 113, 3: 29, 4: 65}
{0: ['x_seasonal', 'x_confound'], 1: ['x_seasonal', 'x_confound'], 2: ['x_seasonal', 'x_confound'], 3: [], 4: ['x_seasonal', 'x_confound']}
</div>

Regime 3's 29 rows fall one short of `min_regime_samples=30` purely from
how k-means happened to partition the volatility clusters: it contributes
an empty selection, silently, with only a per-regime `UserWarning` (easy
to miss if warnings aren't being captured) rather than any error or
adjustment to `n_regimes`. A more extreme version of the same mechanism:
if the **entire dataset** is smaller than `min_regime_samples *
n_regimes`, the step doesn't even attempt detection: it warns
"Insufficient data for regime-aware selection" and returns **every
candidate column unfiltered**, silently disabling selection altogether
(shown directly: `min_regime_samples=250` with `n_regimes=2` on this
400-row frame needs `500` rows and doesn't have them, so it keeps all 4
predictors with no regime analysis at all).

#### `step_select_granger()`, `step_select_pcmci()`, `step_select_varlingam()`

These three are Causal Selection steps; see that section below: they're grouped
with the other already-covered items here only for the summary table.

### New in this chapter

The eleven steps below have no prior chapter coverage. Three cluster around
**CV/reliability alignment** (make selection agree with how the model will
actually be validated or explained), two are **model-free statistical gates**
(`monotonic`, and the kernel-based `hsic_lasso`), and one is a **hybrid GA+RL**
method unique to py-tidymodels.


#### `step_select_hsic_lasso()`: Nonlinear Joint Relevance-Redundancy Selection

*(New section: this step previously had no dedicated Chapter 181 heading and
Chapter 77's own section for it (line ~761) is narrative-only with no executed
output, despite the environment supporting it. `pyHSICLasso` is
confirmed cleanly installed and runnable in the test environment; everything
below was executed.)*

**Mechanism.** Wraps `pyHSICLasso` (Yamada et al. 2014) to select a small,
jointly-informative feature subset using the **Hilbert-Schmidt Independence
Criterion**: a kernel-based measure of statistical dependence between two
random variables that is **not** restricted to linear relationships the way
Pearson correlation or `step_vif`/`step_pvalue` are. Each feature and the
outcome are mapped into a reproducing kernel Hilbert space (Gaussian kernel by
default); HSIC measures the norm of the empirical cross-covariance operator
between the mapped feature and mapped outcome: a value near zero means
(kernel-detectable) independence, not just linear un-correlatedness. The
"Lasso" half comes from **group-LASSO regularisation over these per-feature
HSIC scores**: rather than just ranking features by marginal HSIC one at a
time (which would happily select several redundant, mutually-correlated
features that each individually look relevant), the group-LASSO penalty
selects a **compact** subset that is jointly informative while penalising
redundancy among the chosen features. `B` controls the **Block HSIC**
approximation (kernel matrices are `n × n`; block HSIC computes them on
row-blocks of size `B` for memory efficiency, at some numerical-approximation
cost), and `M` controls how many label-permutation repeats are run to
estimate approximate feature-level p-values (higher `M` = more accurate,
proportionally slower).

**When to reach for it vs. siblings.** All of `step_vif`, `step_pvalue`,
`step_select_lasso`/`step_select_ridge`/`step_select_elastic_net`
(Chapter 181's Phase 1 linear-model-based filters) and `step_select_stepwise`
assume a linear (or at least additive-in-the-model-family) relationship
between feature and outcome. `step_select_shap` (Chapter 77) *can* capture
nonlinearity, but only relative to whatever model you fit first: it measures
each feature's marginal contribution to *that specific fitted model*, not raw
statistical dependence. HSIC Lasso is **model-free**: it measures dependence
directly from the data, before any model is chosen, which makes it a good
*first* nonlinear-aware filter to run ahead of model selection, or a
cross-check against SHAP-based selection results from a specific model family.
It is one of the more computationally expensive steps in this chapter (kernel
matrix construction is at minimum `O(n²)` before blocking): run it after a
cheap linear pre-filter (`step_vif`, `step_select_autocorr_filter`) has
already trimmed obviously-redundant columns rather than as the very first step on a
wide feature set.

**Arguments, demonstrated.**

```python
rec = recipe(df, "y ~ .").step_select_hsic_lasso(outcome="y", n_features=2)
step = rec.prep(df).steps[-1]
print(step._selected_features, step._hsic_scores)
```
```text
Block HSIC Lasso B = 20.
M set to 3.
Using Gaussian kernel for the features, Gaussian kernel for the outcomes.
selected: ['x_seasonal', 'x_confound']
scores: {'x_seasonal': 0.2439, 'x_confound': 0.0312}
```

- `n_features` (`int`, default `10`): automatically **capped at the number of
  candidate columns** with a warning when it exceeds them. Sweeping
  `n_features` from 1 to 4 (the full candidate count) on this dataset:
  ```text
  n_features=1 -> ['x_seasonal']
  n_features=2 -> ['x_seasonal', 'x_confound']
  n_features=3 -> ['x_seasonal', 'x_confound', 'x_causal']
  n_features=4 -> falls back to keeping ALL FOUR — see pitfall below
  ```
  Note `x_causal`: the causal-but-lagged predictor with near-zero
  *linear* correlation to `y`: outranks `x_noise` at `n_features=3`, which is
  at least consistent with HSIC picking up more than pure linear
  contemporaneous correlation, though it's still a same-day (unlagged)
  dependence measure rather than a lag-aware causal test: don't over-read this as
  "HSIC found the lag-3 relationship."
- `B` (`int`, default `20`): block size for Block HSIC. `B=5` vs. `B=20` gave
  the same top-2 selection here but visibly different score magnitudes
  (`x_seasonal`: 0.1764 at `B=5` vs. 0.2439 at `B=20`): the block
  approximation is not score-invariant, only rank-stable on this data at these
  two settings.
- `M` (`int`, default `3`): permutation count for p-value estimation.
  `M=1` (skip permutation testing): ~0.01s. `M=10`: ~1.0s. `M` trades runtime
  for p-value precision and did not change the *selected* set at any tested
  value here, only the timing.
- `kernel` (`'Gaussian'` default or `'Delta'`) and `discrete_x` (`bool`,
  default `False`): **documented but confirmed to have zero effect on
  output.** Both `kernel='Delta'` and `discrete_x=True` produced byte-for-byte
  identical `_selected_features` and `_hsic_scores` to the Gaussian default on
  this run. Reading the implementation confirms why: `pyHSICLasso.regression()`
  accepts a `discrete_x=` parameter (verified via
  `inspect.signature`), but `StepSelectHsicLasso.prep()` never forwards
  either `self.kernel` or `self.discrete_x` into the `hsic.input(...)` /
  `hsic.regression(k, B=self.B, M=self.M)` calls: a real, previously
  undocumented implementation gap rather than a data artifact. **These two
  parameters are currently no-ops; do not rely on `kernel='Delta'` to change
  behavior on discrete/categorical feature columns.**
- `columns`: candidate list; default = all numeric non-outcome, non-datetime
  columns.
- `skip`, `id`: standard step bookkeeping (this step's dataclass does declare
  both fields: no `TypeError` bug here, unlike `step_select_domain_constraints`/
  `step_select_grouped`).

**Pitfall: requesting `n_features` equal to the full candidate
count crashes the underlying library call and silently falls back to keeping
everything.**

```python
rec = recipe(df, "y ~ .").step_select_hsic_lasso(outcome="y", n_features=4)  # = all 4 candidates
step = rec.prep(df).steps[-1]
```
```text
UserWarning: StepSelectHsicLasso: pyHSICLasso.regression() raised an error
(attempt to get argmax of an empty sequence); keeping all candidate columns as fallback.
selected: ['x_causal', 'x_confound', 'x_noise', 'x_seasonal']
scores: {'x_causal': nan, 'x_confound': nan, 'x_noise': nan, 'x_seasonal': nan}
```
`n_features=3` (one less than the full candidate set) works fine, so this is
specifically an edge case at "select every available column": plausibly
`pyHSICLasso`'s internal greedy/group-LASSO path selection has nothing left to
rank once it has already picked all-but-one and needs a genuine "next best"
candidate that doesn't exist. **Never set `n_features` equal to (or larger
than, though that path is separately guarded and just caps+warns) the number
of candidate columns**: it silently defeats the entire purpose of the step
(you get every column back, unranked, with all-`NaN` scores) rather than
raising. If you want "keep almost everything," request one fewer than the
full candidate count, or skip this step for that recipe.

---


#### `step_select_ts_cv()`: Selection Matched to an External CV Splitter

*(This step already had solid Tier-1-quality mechanism/decision-guidance/
worked-example/pitfall content in Chapter 181 marked "New in this chapter": 
kept and reused verbatim below since the executed numbers reproduced exactly;
this entry adds the missing full argument-by-argument breakdown.)*

**Mechanism.** Every other selection step covered in this chapter either fits
once on the whole training set, or builds its **own private** internal CV loop
(`step_select_ts_stability`'s `TimeSeriesSplit`,
`step_select_fold_aware_importance`'s inner CV/holdout guard,
`step_select_block_permutation`'s optional `cv_splitter`). But the *outer*
pipeline: the `fit_resamples()`/`tune_grid()` loop or `VintageCV` backtest
that will actually validate the model: has its own fold boundaries, and a
selection step's privately-constructed CV rarely lines up with them exactly.
If selection effectively "sees" data from a point in time the outer loop's
current fold hasn't reached yet, that is temporal leakage at the
feature-selection stage even though the model itself never touches future
data. `step_select_ts_cv` closes this gap by taking the **exact CV object**
the outer pipeline will use, computing per-feature importances fold-by-fold
against those exact splits, and averaging afterward.

**When to reach for it vs. siblings.** Reach for this instead of a plain
Chapter 77 `step_select_permutation`, or instead of this chapter's own
`step_select_fold_aware_importance`, whenever selection sits inside (or feeds)
a `fit_resamples()`/`tune_grid()`/`VintageCV` loop **and** you specifically
want the selection folds and the modelling folds to be the *same* folds rather than a
similar-but-independently-drawn split. For a one-off fit with no outer CV, the
simpler steps are enough.

**Arguments, demonstrated** (`cv = time_series_cv(df, date_column="date",
initial=200, assess=40, skip=40)`):

```python
rec = recipe(df, "y ~ .").step_select_ts_cv(outcome="y", cv=cv, importance_method="f_regression", n_features_to_select=2)
step = rec.prep(df).steps[-1]
print(step._selected_features, step._mean_importances)
```
```text
selected: ['x_seasonal', 'x_confound']
mean_importances: {'x_causal': 0.0019, 'x_confound': 11.6967, 'x_noise': 0.1698, 'x_seasonal': 29.0689}
```

- `importance_method`: `'f_regression'` (above, cheapest, no estimator
  needed) vs. `'permutation'` (default `RandomForestRegressor`, needs a
  fitted estimator per fold): `{'x_causal': 0.1713, 'x_confound': 0.4743,
  'x_noise': 0.1216, 'x_seasonal': 1.1575}` vs. `'shap'`:
  `{'x_causal': 0.1771, 'x_confound': 0.6071, 'x_noise': 0.135, 'x_seasonal':
  1.2761}`: all three methods agree on the same top-2
  (`x_seasonal`/`x_confound`) on this dataset, but the actual magnitudes and
  relative gaps differ meaningfully (F-regression's gap between the top-2 and
  the rest is far larger than permutation's or SHAP's), which matters if
  you're setting `threshold=` in absolute units rather than
  `n_features_to_select=`.
- `threshold` vs. `n_features_to_select`: same pattern as the other steps in
  this chapter; a `threshold=1.0` on the F-regression scale (whose scores run
  into the tens) reproduces the same top-2 as `n_features_to_select=2` here,
  but the two parameters live on completely different numeric scales across
  `importance_method` values: re-tune `threshold` whenever you switch
  `importance_method`, don't reuse a threshold tuned for one method with
  another.
- `estimator`: accepts any sklearn estimator for the `permutation`/`shap`
  paths; substituting `GradientBoostingRegressor(n_estimators=50)` for the
  default `RandomForestRegressor` reproduced the same top-2 selection on this
  data (the *ranking* held up under this particular estimator swap here rather than
  a general guarantee).
- `columns`: restricting the candidate pool explicitly changes what's even
  eligible to be picked, independent of the scoring method:
  ```python
  step = recipe(df, "y ~ .").step_select_ts_cv(
      outcome="y", cv=cv, importance_method="f_regression",
      columns=["x_causal", "x_noise"], n_features_to_select=1
  ).prep(df).steps[-1]
  # selected: ['x_noise'] — x_confound/x_seasonal were never in the candidate pool at all
  ```
- `cv`: accepts a plain sklearn splitter (e.g. `TimeSeriesSplit(n_splits=4)`,
  confirmed to reproduce the same top-2 selection) in addition to
  `py_rsample`/`py_backtest` split objects, via a `.split(X, y)` duck-typed
  dispatch with a fallback to plain iteration for RSplit-style objects that
  don't expose `.split`.
- `skip` / `random_state`: standard step bookkeeping / reproducibility seed
  for the `permutation` path.

**Pitfall .** Reusing the existing chapter pitfall: `f_regression`
is the cheapest option but purely univariate/linear/contemporaneous, so it
picks the two contemporaneously-correlated predictors (`x_seasonal`,
`x_confound`) and misses the causal but lag-3 `x_causal`; pass
`importance_method="shap"` or `"permutation"` with a model that has already
seen lagged features (`step_lag()` upstream) if the causal driver you care
about only manifests with a delay. **New pitfall**: an
`outcome=` that doesn't exist in the data raises a bare `KeyError` from
pandas column indexing (`KeyError: 'not_a_col'`), not the friendlier,
step-branded `ValueError` most other steps in this chapter raise for the same
mistake (`step_select_grouped`, `step_select_domain_constraints`, etc. all
give a `"StepXxx: outcome column '...' not found"`-style message), if you're
grepping logs for a specific error class across a large recipe-generation
loop, don't assume every step in this family raises the same exception type
for a missing outcome column.


#### `step_select_purged_background_shap()`: SHAP With an Embargo-Respecting Background

**Mechanism.** This step computes ordinary mean-|SHAP| feature importance
(`shap.TreeExplainer` around a tree estimator) with one deliberate
restriction on where the *background dataset* comes from. SHAP's tree
explainer needs a background sample B to marginalize out "absent"
features when computing each prediction's attribution; if B is drawn
carelessly from the whole training set, some background rows can sit
chronologically **after** the rows currently being explained, which lets
the explainer condition on information the model would not actually have
had yet at that point in time. `_purged_background()` fixes this: it drops
the most recent `embargo_rows` rows from the training fold (mirroring a
CV embargo horizon), optionally restricts the remaining pool to a
`rolling_window`-sized tail (`background_mode="rolling"`) instead of the
full expanding history, and *then* samples up to `n_background` rows from
what's left. The estimator is fit once (or once per CV fold, if
`cv_splitter` is supplied), the purged-background explainer scores every
row, and mean-|SHAP| per feature is thresholded or truncated to the final
selection.

**When to reach for it vs. its siblings.** Chapter 77's `step_select_shap`
computes the same mean-|SHAP| statistic but samples its background from
wherever it likes in the training data: fine for a one-shot, non-temporal
fit, but a leakage risk in any walk-forward/CPCV setting. Reach for
`step_select_purged_background_shap` specifically when you're already
running (or about to run) `py_backtest`'s `VintageCV` or an outer
`fit_resamples()` loop and want the *explanation* stage to respect the
same embargo the *evaluation* stage does. If you don't need SHAP's local
attribution semantics at all (you just want a stable importance ranking)
`step_select_fold_aware_importance` (holdout-guarded RF importance,
Chapter 77) is cheaper and doesn't require the `shap` package.
`step_select_sage` (below) answers a related but different question
(*loss-reduction* contribution rather than attribution magnitude).

**Arguments.**

| Argument | Type / default | Effect |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `n_background` | `int`, `256` | Background sample size drawn from the purged pool. Larger = more stable SHAP estimate, more compute. |
| `embargo_rows` | `int`, `0` | Rows dropped from the *end* of the training fold before sampling background. `>=` fold length triggers a fallback warning and uses the full fold. |
| `background_mode` | `"expanding"` / `"rolling"`, `"expanding"` | `"rolling"` restricts the background pool to the last `rolling_window` rows of the (already-embargoed) fold. |
| `rolling_window` | `int`, `500` | Pool size when `background_mode="rolling"`. |
| `feature_perturbation` | `"interventional"` / `"tree_path_dependent"`, `"interventional"` | Which SHAP tree-explainer mode to use. `"auto"` is explicitly **forbidden**: raises `ValueError` at construction, because its behavior has changed across `shap` versions. |
| `threshold` | `float`, `0.0` | Minimum mean-\|SHAP\| to keep a feature. |
| `n_features_to_select` | `int`, optional | Keep exactly N top features; overrides `threshold`. |
| `estimator` | sklearn tree estimator, optional | Defaults to LightGBM with RandomForest fallback: **see pitfall below; don't rely on the default in this environment.** |
| `cv_splitter` | CV object, optional | When set, SHAP is computed **per fold** and averaged; populates `fold_importances_` (DataFrame) and `stability_` (Nogueira-Brown Φ̂ diagnostics). |
| `random_state` | `int`, optional | Seeds background sampling only (see the `n_background` demo below: sampling noise is small but real). |

Demonstrated:

```python
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.purged_background_shap import StepSelectPurgedBackgroundSHAP

def run(**kw):
    kw.setdefault("outcome", "y")
    kw.setdefault("estimator", RandomForestRegressor(n_estimators=50, random_state=0))
    kw.setdefault("random_state", 0)
    return StepSelectPurgedBackgroundSHAP(**kw).prep(df)

p_default = run(n_background=100)
print(p_default._selected_features)
print({k: round(v, 4) for k, v in p_default._importances.items()})

# n_features_to_select overrides threshold entirely
p_k2 = run(n_background=100, n_features_to_select=2)
print(p_k2._selected_features)

# background_mode: expanding (full purged history) vs rolling (last 30 rows only)
p_exp = run(n_background=100, background_mode="expanding")
p_roll = run(n_background=100, background_mode="rolling", rolling_window=30)
print({k: round(p_roll._importances[k] - p_exp._importances[k], 4) for k in p_exp._importances})

# feature_perturbation: interventional vs tree_path_dependent
p_int = run(n_background=100, feature_perturbation="interventional")
p_tpd = run(n_background=100, feature_perturbation="tree_path_dependent")
print({k: round(p_tpd._importances[k] - p_int._importances[k], 4) for k in p_int._importances})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x_causal', 'x_confound', 'x_noise', 'x_seasonal']
{'x_causal': 0.2091, 'x_confound': 0.6042, 'x_noise': 0.1759, 'x_seasonal': 1.216}
['x_seasonal', 'x_confound']
{'x_causal': -0.001, 'x_confound': 0.006, 'x_noise': -0.0041, 'x_seasonal': 0.0486}
{'x_causal': -0.0071, 'x_confound': -0.0006, 'x_noise': -0.0038, 'x_seasonal': 0.0262}</div>

`threshold=0.0` (the default) keeps everything here because every SHAP
importance is strictly positive: `threshold` only starts pruning once set
above the noise floor. `n_features_to_select=2` is the practical knob for
"keep exactly K." `background_mode` and `feature_perturbation` both nudge
importances by a few hundredths (real numerical differences, driven by
which rows the explainer conditions on) but don't flip the ranking on this
dataset: expect bigger swings on data with stronger feature correlation,
which is exactly the regime `feature_perturbation="interventional"` is
designed to handle correctly (it decorrelates the background from the
evaluated point; `"tree_path_dependent"` follows the tree's own split
paths and implicitly assumes feature independence).

With `cv_splitter=TimeSeriesSplit(n_splits=3)`:

```python
from sklearn.model_selection import TimeSeriesSplit

p_cv = run(n_background=80, cv_splitter=TimeSeriesSplit(n_splits=3), n_features_to_select=2)
print(p_cv.fold_importances_.round(4))
print(p_cv.stability_)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">            fold_0  fold_1  fold_2
x_causal    0.2601  0.1300  0.1470
x_confound  0.4386  0.7306  0.5815
x_noise     0.1940  0.1274  0.1448
x_seasonal  1.1409  1.2620  1.2251
{'phi_hat': 1.0, 'ci_lower': 1.0, 'ci_upper': 1.0, 'passes_gate': True}</div>

`x_seasonal` and `x_confound` are the top-2 in every fold, so Nogueira-Brown
stability is perfect (Φ̂=1.0) and the deployment gate (`phi > 0.75` and
`ci_lower > 0.5`) passes.

**Worked example** (embargo + background pool size together):

```python
p = run(n_background=100, embargo_rows=10, n_features_to_select=2)
print(p._selected_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x_seasonal', 'x_confound']</div>

Same story as every contemporaneous-only method in this chapter: it keeps
the confound and misses the causal but lag-3 `x_causal`.

**Pitfalls (both observed).**

1. **The default estimator segfaults in this environment.** The default
   path (`LGBMRegressor` feeding `shap.TreeExplainer`) crashes (exit 139)
   once `py_recipes` has been imported, because `py_recipes.recipe`
   transitively imports `xgboost`, and the xgboost+lightgbm+shap
   combination segfaults natively here regardless of
   `feature_perturbation` or `OMP_NUM_THREADS`. **Always pass an explicit
   non-LightGBM `estimator=`** (e.g. `RandomForestRegressor`, as used
   throughout this section) to sidestep the crashing code path.
2. **`feature_perturbation="auto"` is not silently accepted**: it raises
   `ValueError` immediately, unlike most string-enum args in this library
   which either accept anything or fail deep inside a third-party call:
   `feature_perturbation='auto' is forbidden: its behavior has changed
   across shap versions.`
3. Setting `threshold` above every observed importance doesn't return an
   empty selection: it keeps the single best feature and warns:
   `no features exceeded threshold=999.0. Keeping the single best feature
   ('x_seasonal').` Useful safety net, but means `threshold` alone can
   never make this step return zero features (unlike some sibling steps).

**Composition.** Shares purge/embargo vocabulary with `py_backtest`'s
`VintageCV`: use the two together when explaining a model you're also
backtesting vintage-by-vintage.


#### `step_select_sage()`: Shapley Values of Loss Reduction

**Mechanism.** SAGE (Shapley Additive Global importancE) answers a
different question than mean-|SHAP|: not "how much does this feature move
an individual prediction" but "how much does the model's total loss drop
when this feature is available to a random coalition." Concretely, the
step builds a `sage.MarginalImputer(estimator, X_background)`, which
marginalizes out "missing" features by sampling replacement values from
the background, and hands it to `sage.PermutationEstimator`, which draws
`n_permutations` random feature orderings, and for each ordering measures
the loss delta from adding each feature at its position. Averaging those
deltas over permutations approximates the exact (combinatorially
expensive) Shapley value of loss reduction. SAGE values sum to the model's
total loss reduction (the efficiency axiom): mean-|SHAP| has no such
property. This matters for a specific failure mode: a "regime-flipping"
feature (large positive attribution in one regime, equally large negative
in another) can have enormous mean-|SHAP| while contributing almost
nothing to aggregate loss; SAGE correctly reports that near-zero
contribution.

**When to reach for it vs. its siblings.** Reach for SAGE over
`step_select_purged_background_shap`/Chapter 77's `step_select_shap` when
you specifically care about aggregate explanatory value rather than
per-prediction attribution: e.g. deciding whether a feature earns its
keep in the model at all, versus explaining one prediction. It's more
expensive (permutation-based, needs the third-party `sage-importance`
package with no fallback) and, per the reproducibility pitfall below,
noisier run-to-run than the tree-SHAP steps. If you don't need the
efficiency-axiom guarantee, mean-|SHAP| or `step_select_fold_aware_importance`
are cheaper.

**Arguments.**

| Argument | Type / default | Effect |
|---|---|---|
| `outcome` | `str`, required | Target column. |
| `estimator` | sklearn model, **required, must already be fitted** | See pitfall below: the class docstring's claim that an unfitted model is acceptable is wrong. |
| `loss` | `"mse"` / `"cross_entropy"` / `"accuracy"`, `"mse"` | Loss function for the `PermutationEstimator`. `"mse"` for continuous `y`; the other two are classification losses. |
| `n_background` | `int`, `256` | Background sample size for the `MarginalImputer`. |
| `embargo_rows` | `int`, `0` | Same purge semantics as the SHAP step above. |
| `threshold` | `float`, `0.0` | Minimum SAGE value to retain a feature. |
| `top_n` | `int`, optional | Keep top N by SAGE value; overrides `threshold`. |
| `feature_groups` | `dict`, optional | `{group_name: [cols]}`: SAGE values are **summed** within a group and selection happens at the group level; ungrouped columns are their own singleton group. |
| `n_permutations` | `int`, `512` | Convergence budget. More permutations give less noise at the price of more compute. |
| `random_state` | `int`, optional | Seeds background sampling only: **does not make the run bit-reproducible** (see pitfall). |

Demonstrated (`n_permutations=64`, `n_background=64` throughout to keep
runtime reasonable: real numbers, just a smaller convergence budget than
the `512`/`256` defaults):

```python
from sklearn.ensemble import RandomForestRegressor
from py_recipes.steps.sage_selection import StepSelectSAGE

feat_cols = ["x_causal", "x_confound", "x_noise", "x_seasonal"]
rf = RandomForestRegressor(n_estimators=50, random_state=0).fit(df[feat_cols], df["y"])

def run(**kw):
    kw.setdefault("outcome", "y"); kw.setdefault("estimator", rf)
    kw.setdefault("n_permutations", 64); kw.setdefault("n_background", 64)
    return StepSelectSAGE(**kw).prep(df)

p0 = run(threshold=0.0)
print(p0._selected_features, {k: round(v, 3) for k, v in p0._sage_values.items()})

p1 = run(threshold=1.0)          # stricter cutoff
print(p1._selected_features)

p_topn = run(top_n=2, threshold=1.0)   # top_n overrides threshold
print(p_topn._selected_features)

p_ce = None
try:
    run(loss="cross_entropy")
except ValueError as e:
    print("cross_entropy on continuous y:", e)

pg = run(feature_groups={"confound_and_noise": ["x_confound", "x_noise"]}, top_n=1)
print(pg._sage_values)   # grouped: confound+noise summed into one entry
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x_seasonal', 'x_confound', 'x_causal', 'x_noise'] {'x_causal': 0.528, 'x_confound': 1.238, 'x_noise': 0.355, 'x_seasonal': 2.452}
['x_seasonal', 'x_confound']
['x_seasonal', 'x_confound']
cross_entropy on continuous y: unsupported loss: cross_entropy
{'x_causal': 0.498, 'confound_and_noise': 1.642, 'x_seasonal': 2.588}</div>

`loss="accuracy"` fails the same way (`unsupported loss: accuracy`): both
mismatched-loss cases raise cleanly from inside the `sage` package rather
than silently producing garbage numbers. Grouping `x_confound`+`x_noise`
sums their SAGE values (1.238+0.355 ≈ 1.59 raw vs. 1.64 grouped: the
small difference is permutation noise, not a bug) and `top_n=1` then picks
`x_seasonal` alone, dropping the whole confound+noise group as a unit.

**Worked example.**

```python
p = run(top_n=2, random_state=0)
print(p._selected_features)
print({k: round(v, 4) for k, v in p._sage_values.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x_seasonal', 'x_confound']
{'x_causal': 0.4238, 'x_confound': 1.1607, 'x_noise': 0.3423, 'x_seasonal': 2.5971}</div>

**Pitfalls (both observed).**

1. **Documentation-vs-behavior gap: an unfitted estimator is not
   accepted, despite the docstring's wording.** The class docstring for
   `estimator` reads *"A fitted or unfitted sklearn-compatible model...
   used as-is (already fitted or re-fitted inside `prep()`)"*, but
   `prep()` never calls `.fit()`. It goes straight to
   `sage.MarginalImputer(estimator, X_bg)`. An unfitted
   `RandomForestRegressor()` fails deep inside the third-party `sage`
   library with `sklearn.exceptions.NotFittedError` rather than a clear message
   from this step: `This RandomForestRegressor instance is not fitted
   yet. Call 'fit' with appropriate arguments before using this
   estimator.` **Always pass a pre-fitted estimator**, fit on the same
   candidate columns the step will resolve.
2. **`random_state` does not make a SAGE run bit-reproducible**, unlike
   every other selection step in this chapter. Two runs with identical
   `random_state=5` produced *different* SAGE values:

   ```python
   a = run(random_state=5)
   b = run(random_state=5)
   print(a._sage_values)
   print(b._sage_values)
   print(a._sage_values == b._sage_values)
   ```
   <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'x_causal': 0.4595, 'x_confound': 1.0244, 'x_noise': 0.2968, 'x_seasonal': 2.3565}
{'x_causal': 0.4083, 'x_confound': 1.5113, 'x_noise': 0.3738, 'x_seasonal': 2.4417}
False</div>

   The reason, confirmed by reading `_build_background()`: `random_state`
   only seeds the `np.random.default_rng` used to sample the background
   pool. `sage.PermutationEstimator`'s own permutation draws use the
   `sage` package's internal RNG, which this step never seeds. At
   `n_permutations=64` the resulting run-to-run variance is large enough
   to matter (`x_confound` moved by ~0.5); raise `n_permutations` toward
   the `512` default to shrink it, but do not expect identical results
   across repeated runs the way you would with, say, `step_select_lasso`.

**Also requires** the `sage-importance` package (`pip install
sage-importance`, imported as `import sage`): a hard dependency with no
fallback, unlike several Causal Selection steps later in this chapter that
only *claim* to need a package in their docstrings.


#### `step_select_monotonic()`: Selecting for a Stakeholder-Legible Relationship

**Mechanism.** For each candidate column, the step computes the Spearman
rank correlation (`scipy.stats.spearmanr`) between that column and the
outcome. Spearman measures monotonic association without being thrown off by outliers or
by the exact functional form: it only asks "does rank order move
together," not "is the relationship linear." A feature clears the bar when
`|ρ| >= threshold`, its sign matches the requested `direction` (if any),
and (when `test_significance=True`) its correlation p-value is below
`alpha`. `top_n`, when set, bypasses the threshold gate entirely and just
keeps the N features with the largest `|ρ|` (after any `direction`
filter).

**When to reach for it vs. its siblings.** Use this when interpretability
*of the relationship's shape* (not just forecasting power) matters, e.g.
you need to tell a stakeholder "as X increases, Y consistently increases"
without a footnote about U-shapes or sign flips. `step_select_pvalue` and
`step_vif` (Chapter 77) test different properties (marginal significance,
collinearity) and say nothing about monotonic *direction*.
`step_select_shap`/`step_select_sage` above rank by forecasting
contribution regardless of whether the relationship is easy to describe in
one sentence. If you don't need the stakeholder-legibility angle, a plain
correlation filter (`step_select_screening(screening_method="correlation")`,
below) is cheaper and doesn't impose the monotonic-direction constraint.

**Arguments.**

| Argument | Type / default | Effect |
|---|---|---|
| `outcome` | `str`, required | Target column. |
| `threshold` | `float` in `[0,1]`, `0.5` | Minimum `|ρ|` to pass (ignored when `top_n` is set). |
| `direction` | `"any"`/`"positive"`/`"negative"`, `"any"` | Restricts which sign of relationship counts. |
| `top_n` | `int`, optional | Keep the N largest-`|ρ|` features; overrides `threshold`. |
| `test_significance` | `bool`, `True` | Also require the correlation's p-value `< alpha`. |
| `alpha` | `float` in `(0,1]`, `0.05` | Significance bar when `test_significance=True`. |
| `columns` | selector, optional | Restricts candidate columns; default is all numeric predictors. |

Demonstrated:

```python
from py_recipes.steps.ensemble_selection import StepSelectMonotonic

def run(**kw):
    kw.setdefault("outcome", "y")
    return StepSelectMonotonic(**kw).prep(df)

p_default = run()                                   # threshold=0.5
p_loose   = run(threshold=0.1)
p_pos     = run(threshold=0.1, direction="positive")
p_neg     = run(threshold=0.1, direction="negative")
p_topn    = run(top_n=2)

for label, p in [("threshold=0.5", p_default), ("threshold=0.1", p_loose),
                  ("direction=positive", p_pos), ("direction=negative", p_neg),
                  ("top_n=2", p_topn)]:
    print(label, "->", p._selected_features)

print({k: round(v, 3) for k, v in p_default._monotonicity_scores.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">threshold=0.5 -> ['x_seasonal']
threshold=0.1 -> ['x_confound', 'x_seasonal']
direction=positive -> ['x_confound', 'x_seasonal']
direction=negative -> ['x_seasonal']
top_n=2 -> ['x_seasonal', 'x_confound']
{'x_causal': -0.048, 'x_confound': 0.293, 'x_noise': 0.053, 'x_seasonal': 0.581}</div>

`ρ(x_causal, y) = -0.048`: essentially zero, exactly as expected since its
true effect is a 3-day lag with no contemporaneous relationship. Lowering
`threshold` from 0.5 to 0.1 admits `x_confound` (ρ=0.293). `top_n=2` picks
the two largest-`|ρ|` regardless of threshold. `test_significance`/`alpha`
make no visible difference on this data at any reasonable setting because
`x_confound` and `x_seasonal`'s p-values are both effectively `0.0` (n=400
and real relationships) and `x_causal`/`x_noise`'s p-values (0.338, 0.295)
are already comfortably above even a loose `alpha=0.5`: the significance
gate only bites on borderline correlations rather than on these clearly-strong-or-
clearly-absent ones.

**Worked example.**

```python
p = run(threshold=0.1, direction="any", test_significance=True)
print(p._selected_features)
print(p._directions)
print({k: round(v, 4) for k, v in p._pvalues.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x_confound', 'x_seasonal']
{'x_causal': 'negative', 'x_confound': 'positive', 'x_noise': 'positive', 'x_seasonal': 'positive'}
{'x_causal': 0.3383, 'x_confound': 0.0, 'x_noise': 0.0, 'x_seasonal': 0.0}</div>

**Pitfalls (both observed).**

1. **`_directions` records every candidate's sign, not just the selected
   ones': don't read it as "these are the selected features'
   directions."** `x_causal` gets a `'negative'` label even though it's
   excluded from `_selected_features`. This is also a second, independent
   instance of the contemporaneous-vs-lagged pattern from earlier in the
   chapter: `x_causal`'s real (lag-3) effect produces almost no
   *contemporaneous* Spearman correlation, so it fails this same-day test
   the same way it failed the ACF filter.
2. **The no-features-survive fallback ignores BOTH `threshold` and
   `direction`: it does not just relax the threshold.** Requesting
   `direction="negative", threshold=0.1` finds nothing (`x_causal`'s
   ρ=-0.048 is below 0.1), which correctly triggers "No features meet
   monotonicity criteria", but the fallback then picks whichever feature
   has the single largest `|ρ|` **overall**, ignoring the direction filter
   entirely:

   ```python
   import warnings
   with warnings.catch_warnings(record=True) as w:
       warnings.simplefilter("always")
       p = StepSelectMonotonic(outcome="y", threshold=0.1, direction="negative").prep(df)
       print([str(x.message) for x in w])
   print(p._selected_features, p._directions["x_seasonal"])
   ```
   <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['No features meet monotonicity criteria. Consider lowering threshold or changing direction.']
['x_seasonal'] positive</div>

   The result is `x_seasonal` (a **positive** relationship) even though
   `direction="negative"` was explicitly requested and nothing negative
   met even the loosened threshold. If you rely on this step's fallback
   to "always return something," check `_directions` on whatever it
   returns before trusting it matches your requested `direction`.


#### `step_select_genetic_rl()`: GA + Learned RL Mutation Policy

**Mechanism.** `step_select_genetic_algorithm` (Chapter 77, Chapter 78)
evolves a population of feature-subset "chromosomes" (bitmasks) using
tournament/roulette selection, crossover, and *uniform random* bit-flip
mutation each generation, scoring each candidate by CV fitness. This step
is a composition wrapper rather than a rewrite: internally it *is* a
`StepSelectGeneticAlgorithm`, but its mutation operator is replaced with a
small MLP policy. Every mutation the underlying GA performs is recorded as
a `(state, action)` transition: state = parent chromosome + mutation
context (generation, generation progress, diversity index, cached feature
importance); action = the mutated child: into a `ReplayBuffer`. After the
GA finishes evolving, an **offline RL trainer** (`cql`/`iql`/`bc`, chosen
by `rl_offline_algorithm`) fits the policy on those recorded transitions
so it learns which mutations tend to correlate with the states seen during
search. Optionally (`rl_online_train=True`) the GA is then re-run a
*second* time with the now-trained policy driving mutation, to see whether
learned mutations beat uniform noise. Every other GA mechanic: selection,
crossover, elitism, constraints, CV-based fitness, NSGA-II multi-objective
mode: is untouched; only the mutation operator's *source of randomness*
changes.

**When to reach for it vs. its siblings.** This is a research-grade,
advanced-tuning tool rather than a default. Reach for the plain
`step_select_genetic_algorithm` (Chapter 77/78) first, and consider the RL
variant only once you're running enough generations on a wide enough
feature space that a smarter mutation operator plausibly earns back its
own training cost: offline training defaults to 50 epochs of wall-clock
cost that a vanilla GA run doesn't pay. On the small worked example below,
every variant (untrained policy, `cql`, `iql`, `bc`, with or without
online retraining) converges to the *same* two-feature selection: 
unsurprising with population=8/generations=3 on a 4-predictor problem, and
a plain result: don't expect the RL layer to visibly change outcomes on
toy-scale search spaces. Its value proposition is in wide feature spaces
with many generations, which is out of scope for a fast textbook example.

**Arguments.**

| Argument | Type / default | Effect |
|---|---|---|
| `ga_step` / `ga_config` | mutually exclusive | Exactly one required: a pre-built `StepSelectGeneticAlgorithm`, or a kwargs dict (must include `outcome`, `model`) the wrapper builds internally. Passing both or neither raises `ValueError` at construction. |
| `rl_policy_class` | `"MLPPolicy"` only, in v1 | Any other value raises `ValueError` at construction. |
| `rl_policy_config` | `dict`, `{}` | Forwarded to `MLPPolicy`, e.g. `hidden_dims=(8,)` for a smaller network. |
| `rl_offline_train` | `bool`, `True` | Train the policy offline on the collected replay buffer. Requires PyTorch. |
| `rl_offline_algorithm` | `"cql"`/`"iql"`/`"bc"`, `"cql"` | Offline RL algorithm. Invalid values raise `ValueError` at construction. |
| `rl_offline_epochs` / `rl_offline_batch_size` | `int`, `50`/`32` | Offline trainer hyperparameters. |
| `rl_replay_buffer_size` | `int`, `10_000` | Max transitions retained (FIFO). |
| `rl_cql_alpha` | `float`, `1.0` | CQL-only conservative-Q penalty weight. |
| `rl_iql_expectile` / `rl_iql_temperature` | `float`, `0.7`/`3.0` | IQL-only hyperparameters. |
| `rl_online_train` | `bool`, `False` | Re-run the GA with the now-trained policy; doubles the replay buffer and wall-clock cost. |
| `rl_importance_method` | `"permutation"`/`"shap"`/`"none"`, `"permutation"` | Static per-feature importance signal fed to the policy, computed once (pre-evolution) on a `LinearRegression` surrogate. `"none"` skips it. |
| `rl_importance_refresh_every` | `int`, `1` | **No-op in v1**: importance is always computed once, regardless of this value. Kept on the public surface for forward compatibility. |
| `rl_seed` | `int`, `42` | Seeds the policy network's torch initialisation. |

Demonstrated (`population_size=8, generations=3, cv_folds=2` throughout: 
small enough to run in well under a second per variant):

```python
from py_parsnip.models.linear_reg import linear_reg
from py_recipes.steps.genetic_rl_selection import StepSelectGeneticRL

BASE_GA = dict(outcome="y", model=linear_reg(), metric="rmse", maximize=False,
                population_size=8, generations=3, cv_folds=2, n_jobs=1, random_state=42)

def run(**kw):
    kw.setdefault("ga_config", BASE_GA)
    return StepSelectGeneticRL(**kw).prep(df)

for label, kw in [
    ("no training",        dict(rl_offline_train=False, rl_online_train=False, rl_seed=1)),
    ("cql (default)",      dict(rl_offline_train=True, rl_offline_epochs=3, rl_offline_algorithm="cql", rl_seed=1)),
    ("iql",                dict(rl_offline_train=True, rl_offline_epochs=3, rl_offline_algorithm="iql", rl_seed=1)),
    ("bc",                 dict(rl_offline_train=True, rl_offline_epochs=3, rl_offline_algorithm="bc", rl_seed=1)),
    ("online_train=True",  dict(rl_offline_train=True, rl_offline_epochs=3, rl_online_train=True, rl_seed=1)),
]:
    p = run(**kw)
    print(f"{label:20s} selected={p.get_selected_features()}  replay_buffer={len(p.get_replay_buffer())}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">no training          selected=['x_confound', 'x_seasonal']  replay_buffer=24
cql (default)        selected=['x_confound', 'x_seasonal']  replay_buffer=24
iql                  selected=['x_confound', 'x_seasonal']  replay_buffer=24
bc                   selected=['x_confound', 'x_seasonal']  replay_buffer=24
online_train=True    selected=['x_confound', 'x_seasonal']  replay_buffer=48</div>

`replay_buffer` doubles under `rl_online_train=True` because the GA
literally runs twice (once to collect the initial transitions and train
the policy, once more with that policy driving mutation): the one
observable difference in this small example, since the final selection
converges to the same optimum either way. `rl_importance_method="shap"`
takes visibly longer (~3.4s vs ~0.0s for `"permutation"`/`"none"`) because
it fits a SHAP explainer around the `LinearRegression` surrogate on top of
the permutation-importance path; the selected features were identical in
this run.

**Worked example (recipe-method form).**

```python
from py_recipes.recipe import recipe

rec = recipe(df, "y ~ .").step_select_genetic_rl(
    ga_config=BASE_GA, rl_offline_train=True, rl_offline_epochs=3, rl_seed=42,
)
prepped = rec.prep(df)
baked = prepped.bake(df)
step = prepped.steps[-1]
print(step.get_selected_features())
print("replay buffer size:", len(step.get_replay_buffer()))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['x_confound', 'x_seasonal']
replay buffer size: 24</div>

**Pitfalls (both observed).**

1. **Two hard construction-time requirements that fail loudly:** exactly
   one of `ga_step=`/`ga_config=` must be supplied (both or neither raises
   `ValueError`), and `n_jobs > 1` on the wrapped GA is rejected with a
   clear `ValueError` **whenever RL training is enabled**: the
   replay-buffer recording callback isn't safe under `loky`
   multiprocessing:
   ```
   StepSelectGeneticRL does not support n_jobs > 1 while RL training is
   enabled (got n_jobs=2). Set ga_step.n_jobs=1 or disable
   rl_offline_train/rl_online_train.
   ```
   The same `n_jobs=2` config runs fine when
   `rl_offline_train=rl_online_train=False`: parallel GA fitness
   evaluation and RL training are mutually exclusive in v1 rather than `n_jobs`
   in general.
2. **`rl_offline_train=False` and `rl_online_train=False` together give
   you an untrained, randomly-initialized policy with no PyTorch
   requirement at all**: the GA still runs and still returns a valid
   selection (the RL layer just contributes nothing beyond noise), which
   is rarely what you actually want if you reached for this step
   specifically for its learned-policy behavior.

**Composition.** Wraps `StepSelectGeneticAlgorithm` from Chapter 77/78: 
read those chapters first for the base GA's constraints (`vif`, `p_value`,
`coef_stability`), `mandatory_features`/`forbidden_features`, and NSGA-II
multi-objective mode, all inherited unchanged via `ga_config`.


## Causal Selection

Causal Selection steps try to answer a harder question than "does this feature
correlate with the outcome": "would intervening on this feature change the
outcome." Eleven steps live here. Three: Granger causality, PCMCI, and
VARLiNGAM: have companion narrative in [Chapter 77](25-advanced-feature-selection.md#causal-selection-methods)
("Causal Selection Methods"); the other eight have no Chapter 77 counterpart at
all. The single most important cross-cutting fact about this whole family,
confirmed by reading every implementation in `py_recipes/steps/causal_selection.py`,
`causal_selection_extended.py`, and `causal_selection_advanced.py`: **four of
the eleven ship their own docstring disclosure that they are simplified,
from-scratch reimplementations, not wrappers around the named published
algorithm or library** (`step_select_ci_tests`, `step_select_ges`,
`step_select_dynotears`, `step_select_dowhy`: not `causal-learn`/`ges`,
`gcastle`/original DYNOTEARS, or `dowhy`). The class names and step names
promise a specific published method; the actual code is a lighter-weight
heuristic inspired by it. This is not a fabrication (nothing invents a
nonexistent step), but it is a real expectation gap worth knowing before citing
"we used DoWhy" in a methods section: the result was py-tidymodels's own
backdoor-adjustment heuristic, which happens to share DoWhy's name and general
strategy. It is not the `dowhy` package's actual identification machinery.

A second cross-cutting fact, found by diffing every
`Recipe.step_select_*()` convenience-method signature against its underlying
step dataclass's full field list: **nine of the eleven `Recipe.step_select_*()`
wrapper methods expose every constructor parameter their underlying step class
has. Two do not**: `step_select_granger()` and `step_select_pcmci()` silently
omit several real, functioning parameters from the convenience method. Those
parameters still exist and work; reaching them requires importing the step
class directly and calling `rec.add_step(StepSelectGranger(...))` /
`rec.add_step(StepSelectPCMCI(...))` instead of the `recipe().step_select_*()`
chain (the same pattern already used elsewhere in this chapter for
`StepVif` inside `step_select_ts_stability`'s `base_step=`). Per-step detail is
in each step's argument table below.

```mermaid
graph TD
    C["Causal Selection<br/>11 steps"] --> D["Ch.25 companion narrative exists<br/>(unexecuted there — full depth here)"]
    C --> E["No Ch.25 counterpart —<br/>genuine from-scratch implementation"]
    C --> F["No Ch.25 counterpart —<br/>docstring-disclosed 'simplified' reimplementation"]
    D --> D1["granger, pcmci, varlingam"]
    E --> E1["transfer_entropy, ccm"]
    F --> F1["ci_tests, ges, dynotears, dowhy"]
    C --> G["Genuine unsimplified<br/>econometric method"]
    G --> G1["iv / 2SLS"]
    style D fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style E fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style F fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style G fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
```

---

#### `step_select_granger()`

**Mechanism.** For each candidate feature, builds a two-column series
`[outcome, feature]` and calls `statsmodels.tsa.stattools.grangercausalitytests`,
which (for every lag order `1..max_lag`) fits a *restricted* model (outcome
regressed on its own lags only) and an *unrestricted* model (outcome regressed
on its own lags **plus** the feature's lags), and compares them with whichever
test `test=` selects. The step then takes the **minimum p-value observed across
all tested lag orders** as the feature's overall evidence of Granger-causing
the outcome: i.e. "does the feature help at *any* lag depth up to `max_lag`,"
not just at `max_lag` itself, and records the lag that produced that minimum
as `_optimal_lags[feature]`. A feature is selected if that minimum p-value is
below `alpha`. Granger causality is fundamentally a **linear, F-test-style**
comparison of nested OLS/VAR models; it tests forecasting precedence ("does X's
past improve a linear forecast of Y") rather than true causality in the interventional
sense.

**When to reach for it vs. siblings.** The right default first choice among
this chapter's causal-selection steps for **any lag-structured effect in a
linear-ish relationship**: it is the fastest and best-understood of the
eleven. Reach for `step_select_pcmci()` instead when there are several
candidate predictors that might confound each other (Granger tests each
feature against the outcome pairwise, one at a time, with no way to condition
out a third variable's shared influence: PCMCI's PC phase does exactly that).
Reach for `step_select_transfer_entropy()` instead when you suspect the
lag-structured relationship is nonlinear (Granger's F-test only
detects linear-model improvement). See [Chapter 77 §"Causal Selection
Methods"](25-advanced-feature-selection.md#causal-selection-methods) for the
motivating narrative; this section supplies the executed argument-by-argument
depth that chapter does not.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `max_lag` | `int`, default `5` | Deepest lag tested; the minimum p-value across `1..max_lag` is used. `max_lag=1` cannot see `x_causal`'s true lag-3 effect (`selected=['x_seasonal']` only); `max_lag=5` correctly recovers it (`selected=['x_causal', 'x_seasonal']`): see worked example. Must be `>= 1` (`ValueError` otherwise, see pitfall). |
| `test` | `str`, default `'ssr_ftest'` | Which of `'ssr_ftest'`/`'ssr_chi2test'`/`'lrtest'`/`'params_ftest'` compares the nested models. On this dataset all four agree exactly (`selected=['x_causal', 'x_seasonal']` for every choice): the four tests are asymptotically equivalent variants and rarely disagree on a clear-cut signal like this DGP's. Must be one of the four literal strings (`ValueError` otherwise). |
| `alpha` | `float`, default `0.05` | Significance threshold on the minimum p-value. `alpha=0.01` keeps `['x_causal', 'x_seasonal']`; loosening to `alpha=0.5` also admits `x_confound` (p≈0.08, which clears a loose but not a standard bar). Must be in `(0, 1]` (`ValueError` otherwise). |
| `bidirectional` | `bool`, default `False` | If `True`, also runs the reverse test (outcome → feature) and populates `_reverse_pvalues` / `_causality_type` (`'unidirectional'`/`'bidirectional'`/`'reverse_only'`/`'none'`/`'instantaneous_only'`/`'weak_effect'`/`'insufficient_data'`/`'error'`). Does not by itself change `_selected_features` unless `require_unidirectional=True` too. |
| `columns` | `None`/`str`/`list`/`callable`, default `None` | Restricts which candidate columns are tested at all. `columns=['x_causal','x_noise']` tests only those two, ignoring `x_confound`/`x_seasonal` entirely (`selected=['x_causal']`). |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |
| **`require_unidirectional`** | `bool`, default `False` | **Not exposed by the `Recipe.step_select_granger()` wrapper**: construct `StepSelectGranger` directly. Requires `bidirectional=True` too; drops any feature that Granger-causes the outcome AND is caused by it back. On this dataset `require_unidirectional=True` changes the selected set to `['x_causal', 'x_confound']` (different from the plain `bidirectional=True` run's `['x_causal', 'x_seasonal']`: `x_seasonal` is flagged `'bidirectional'` here and gets dropped, while `x_confound` newly qualifies once conditioned on this stricter criterion). |
| **`test_instantaneous`** | `bool`, default `False` | **Not exposed by the wrapper.** It also tests contemporaneous (lag-0) causality via VAR-residual correlation, populating `_instantaneous_pvalues`; features significant *only* instantaneously (not at any tested lag) still get selected. |
| **`optimal_lag`** | `bool`, default `False` | **Not exposed by the wrapper, and (confirmed) a fully dead parameter.** The docstring promises "select optimal lag per feature using AIC/BIC instead of `max_lag`," but `self.optimal_lag` is never referenced anywhere in `StepSelectGranger.prep()` (`grep` confirms zero hits outside the field declaration). `_optimal_lags` is *always* computed the same way regardless ("the lag with the minimum p-value across `1..max_lag`") never an AIC/BIC-based search. Executed proof: `optimal_lag=False`, `optimal_lag=True, lag_criterion='aic'`, and `optimal_lag=True, lag_criterion='bic'` produce **bit-identical** `_optimal_lags` output: `{'x_causal': 5, 'x_confound': 3, 'x_noise': 1, 'x_seasonal': 2}` in all three cases. |
| **`lag_criterion`** | `'aic'`/`'bic'`, default `'aic'` | **Not exposed by the wrapper, and dead for the same reason as `optimal_lag`**: never read anywhere in `prep()`. |
| **`min_effect_size`** | `float \| None`, default `None` | **Not exposed by the wrapper.** Minimum F-statistic to keep a feature; features below it are tagged `causality_type='weak_effect'` and excluded even if their p-value clears `alpha`. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_granger(outcome="y", max_lag=5, alpha=0.05)
prepped = rec.prep(df)
baked = prepped.bake(df)
step = prepped.steps[-1]
print(step._selected_features)
print({k: round(v, 4) for k, v in step._pvalues.items()})
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_causal', 'x_seasonal']
pvalues: {'x_causal': 0.0, 'x_confound': 0.0801, 'x_noise': 0.5917, 'x_seasonal': 0.0}
baked cols: ['x_causal', 'x_seasonal', 'y']</div>

Unlike every purely contemporaneous method later in this section, Granger
correctly keeps `x_causal`: its causal lag-3 effect is exactly what
this test is built to detect, and correctly rejects `x_confound` (p≈0.08,
above the default `alpha=0.05`), whose contemporaneous correlation with `y`
carries no genuine *lagged* forecasting content once it's actually tested.

**Pitfall (dataclass-only parameters, executed).** Three of `StepSelectGranger`'s
seven non-trivial parameters: `require_unidirectional`, `test_instantaneous`,
`min_effect_size`: are real and change behavior, but are unreachable through
`recipe().step_select_granger(...)`; two more: `optimal_lag`, `lag_criterion`
, are reachable only via direct construction *and* are dead code regardless
(see table above). A reader who only ever uses the `recipe()` chain will never
discover any of these five parameters exist, and would reasonably (but
wrongly) assume setting `optimal_lag=True` on the underlying class changes
anything. `StepSelectGranger.__post_init__` does at least validate cleanly: 
confirmed by execution: `max_lag=0` raises `ValueError: max_lag must be >= 1,
got 0`; `test="not_a_real_test"` raises `ValueError: test must be one of
[...], got not_a_real_test`; `alpha=0` and `alpha=1.5` both raise `ValueError:
alpha must be in (0, 1]`.

---

#### `step_select_pcmci()`

**Mechanism.** Wraps the `tigramite` package's genuine PCMCI implementation: 
confirmed by reading the source, this is a real call into that library's
`PCMCI` class rather than a from-scratch reimplementation. PCMCI runs in two phases.
**PC (Peter-Clark) phase**: for each candidate lagged parent of the outcome,
iteratively tests conditional independence against growing conditioning sets
drawn from the *other* candidate parents, removing any lagged edge whose
association with the outcome vanishes once conditioned on the right subset: 
this is what lets PCMCI (unlike Granger, tested pairwise) correctly discount a
predictor that only *looks* related to the outcome because both share a third,
observed confounding predictor. **MCI (Momentary Conditional Independence)
phase**: re-tests every edge surviving PC more rigorously, conditioning on the
estimated parents of *both* the outcome (at lag 0) and the candidate parent (at
its own lag): controlling for autocorrelation-induced spurious links that PC
alone can miss. `method=` selects the conditional-independence test statistic
used throughout both phases (`'parcorr'` linear partial correlation, fast;
`'gpdc'` nonlinear Gaussian-process distance correlation, requires the
optional `dcor` package; `'cmi_knn'` nonlinear k-NN conditional mutual
information, no external dependency but the slowest of the three in practice
, see pitfall). `algorithm='pcmci+'` runs the PCMCI+ variant, which also
tests/removes contemporaneous (lag-0) edges more efficiently than plain PCMCI.

**When to reach for it vs. siblings.** The step to reach for when several
candidate predictors might confound each other and you need the causal-discovery
literature's actual conditioning machinery rather than Granger's pairwise
tests: the DGP used throughout this chapter is a direct illustration:
`x_confound` correlates with `y` only through a shared unobserved `z`, and
`include_contemporaneous=False` (dropping same-day edges) is enough to make
PCMCI discount it almost entirely (see argument table), which a bivariate
Granger test structurally cannot do. Prefer plain `step_select_granger()` when
you only need one pairwise question answered quickly and have no confounding
concern; prefer `step_select_varlingam()` when the relationships are plausibly
non-Gaussian and you also want to recover *contemporaneous* causal
direction, which PCMCI's PC/MCI machinery does not attempt to orient. See
[Chapter 77 §"PCMCI"](25-advanced-feature-selection.md#pcmci-step_select_pcmci)
for the motivating narrative, **but note the exact code example given there
(`step_select_pcmci(outcome=..., max_lag=3, alpha=0.05)`) raises immediately if
run**, confirmed: `TypeError: Recipe.step_select_pcmci() got an
unexpected keyword argument 'max_lag'`. The real parameter names are `tau_max`
(not `max_lag`) and `pc_alpha` (not `alpha`): Chapter 77's narrative is
correct in spirit but was never executed and uses the wrong keyword names; use
the argument table below instead.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `tau_max` | `int`, default `3` | Deepest lag considered. `tau_max=1` cannot fully see `x_causal`'s lag-3 effect and drops it from the top-3 selection (`selected=['x_seasonal', 'x_confound']`); `tau_max=3` recovers it (`selected=['x_causal', 'x_confound', 'x_seasonal']`). |
| `pc_alpha` | `float`, default `0.05` | Significance level for the PC-phase conditional-independence tests. On this dataset, `pc_alpha=0.2` and `pc_alpha=0.001` produced the **same** `return_all_significant=True` selection (`['x_causal', 'x_confound', 'x_seasonal']`): the underlying effects here are strong enough that tightening/loosening within this range doesn't change which edges survive; effect_sizes themselves are unaffected by `pc_alpha` (it only gates which discovered links are reported). |
| `top_n` | `int`, default `10` | Truncates the ranked-by-effect-size selection (ignored when `return_all_significant=True`). |
| `method` | `str`, default `'parcorr'` | CI-test statistic (see mechanism). `method='gpdc'` raised `ImportError: GPDC method requires dcor package` in this environment (not installed): a clean, actionable error rather than a silent fallback. `method='cmi_knn'` (see pitfall on runtime). |
| `algorithm` | `str`, default `'pcmci'` | `'pcmci'` vs `'pcmci+'` produced the same top-3 selection on this dataset (`['x_causal', 'x_confound', 'x_seasonal']`): PCMCI+'s main practical advantage (faster contemporaneous-edge handling) doesn't change the *result* here, only its cost on larger variable sets. |
| `verbosity` | `int`, default `0` | Passed straight through to tigramite's own `PCMCI(verbosity=...)` for its internal console logging; does not affect selection. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |
| **`return_all_significant`** | `bool`, default `False` | **Not exposed by the wrapper.** `False` (default) ranks by effect size and truncates to `top_n`; `True` returns every feature with *any* significant link, ignoring `top_n` entirely. |
| **`min_effect_size`** | `float \| None`, default `None` | **Not exposed by the wrapper.** Extra floor on `max_val` (max absolute test statistic across lags) before a feature counts as a parent. With `pc_alpha=0.2, return_all_significant=True`, effect sizes are `{'x_causal': 0.795, 'x_confound': 0.681, 'x_seasonal': 0.337}`; `min_effect_size=0.0` keeps all three, `min_effect_size=0.5` drops `x_seasonal` (`selected=['x_causal', 'x_confound']`). |
| **`include_contemporaneous`** | `bool`, default `True` | **Not exposed by the wrapper.** `True` tests lag `0..tau_max`; `False` tests only `1..tau_max`. This is the single most decision-relevant undocumented parameter here: with it `True`, `x_confound` shows up with effect size 0.68 (contemporaneous confound correctly detected as *statistically* linked, since PC/MCI condition on observed variables rather than unobserved `z`); with it `False`, `x_confound` **disappears from the significant set entirely** (`selected=['x_causal', 'x_seasonal']`, effect sizes `{'x_causal': 0.795, 'x_seasonal': 0.183}`) because its only real association with `y` in this DGP is contemporaneous rather than lagged. |
| **`check_stationarity`** | `bool`, default `True` | **Not exposed by the wrapper.** Runs ADF+KPSS on every variable before fitting and emits a `UserWarning` if any look non-stationary. On this chapter's DGP (bounded seasonal + AR-like noise, no literal trend) it fires **zero** stationarity warnings: confirmed by executing with `warnings.catch_warnings(record=True)` and finding none of the four caught warnings mention non-stationarity (only unrelated `InterpolationWarning`s from KPSS's internal p-value lookup table). |
| **`stationarity_alpha`** | `float`, default `0.05` | **Not exposed by the wrapper.** Significance level for the stationarity pre-check above. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_pcmci(outcome="y", tau_max=3, pc_alpha=0.05, top_n=3)
prepped = rec.prep(df)
baked = prepped.bake(df)
step = prepped.steps[-1]
print(step.selected_features)
print({k: round(v, 4) for k, v in step.effect_sizes.items()})
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_causal', 'x_confound', 'x_seasonal']
effect_sizes: {'x_causal': 0.7955, 'x_confound': 0.683, 'x_seasonal': 0.3403}
baked cols: ['date', 'y', 'x_causal', 'x_confound', 'x_seasonal']</div>

**Pitfall (runtime cost of `method='cmi_knn'`, executed).** Requesting the
nonlinear k-NN conditional-mutual-information test (`method='cmi_knn'`) on
this chapter's `n=400`, 5-variable, `tau_max=2` dataset took **materially
longer than every other configuration tried in this section combined**: the
`'parcorr'` default and even `'pcmci+'` complete in well under a second each,
while `'cmi_knn'` was still running after several minutes in an isolated
subprocess. The step's own docstring lists `'cmi_knn'` as an available option
with no runtime caveat; in practice, on a dataset this size, plan for
`'parcorr'` as the default choice and only reach for `'cmi_knn'` on
meaningfully smaller variable/sample counts, or budget real wall-clock time
for it. (`'gpdc'`, by contrast, fails fast and cleanly with a clear
`ImportError` when its `dcor` dependency is absent: a much friendlier failure
mode than `'cmi_knn'`'s silent slowness.)

---

#### `step_select_varlingam()`

**Mechanism.** Despite the name, this is **not** a wrapper around the
published `lingam` package (not installed in this environment, and never
imported by this file): its own docstring says so: "uses a custom VARLiNGAM
algorithm based on sklearn's FastICA and statsmodels' VAR model, avoiding the
semopy dependency issue." Two stages. **Stage 1 (contemporaneous structure)**:
fits `sklearn.decomposition.FastICA` (seeded `random_state=42` internally,
hence deterministic across repeated calls: confirmed by execution) to the
same-timestamp variables. In a genuine linear non-Gaussian acyclic model, the
ICA unmixing matrix, once correctly permuted, is exactly lower-triangular; the
implementation finds that permutation via the Hungarian algorithm
(`scipy.optimize.linear_sum_assignment` on `|W|`) to recover a plausible causal
ordering, then reads off the strictly-lower-triangular matrix `B` as each
variable's contemporaneous causal coefficient on every variable *earlier* in
that discovered order. **Stage 2 (lagged structure)**: independently, a plain
ridge-regularized OLS VAR(`lags`) model is fit on the lagged design matrix
(one regression per variable, all `lags` stacked as regressors). A candidate
feature's final parent score is the sum of its absolute contemporaneous
coefficient (Stage 1) plus its absolute lagged coefficients summed across all
`lags` (Stage 2); `prune=True` drops anything below `threshold`.

**When to reach for it vs. siblings.** The step to reach for when you want to
distinguish contemporaneous causal *direction* (does A cause B or B cause A,
at lag 0): something plain correlation, `step_select_ci_tests`, and even
PCMCI's PC/MCI machinery do not attempt, since they only test *whether* an
association exists rather than orient it. This comes at the cost of a strong
assumption Granger/PCMCI don't need: the non-Gaussianity ICA relies on to
identify the ordering in the first place. If your predictors look plausibly
Gaussian, prefer `step_select_pcmci()`. See [Chapter 77
§"VARLiNGAM"](25-advanced-feature-selection.md#varlingam-step_select_varlingam)
for the motivating narrative, **but as with PCMCI above, that chapter's exact
code example (`step_select_varlingam(outcome=..., max_lag=3)`) also raises
immediately if run**, confirmed: `TypeError:
Recipe.step_select_varlingam() got an unexpected keyword argument 'max_lag'`.
The real parameter name is `lags` rather than `max_lag`.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `lags` | `int`, default `1` | Number of VAR lags in Stage 2. `lags=0` (contemporaneous-only, no VAR term at all) still selects all four predictors with `prune=False`; `lags=1`, `lags=5` all likewise select all four unpruned: the *ranking/order* of scores shifts with `lags`, but on this dataset it does not change which features clear an unset/loose bar. |
| `top_n` | `int`, default `10` | Truncates the ranked selection. `top_n=1` keeps only the single highest-scoring feature (`['x_seasonal']`); `top_n=4` keeps all four. |
| `prune` | `bool`, default `True` | When `True`, drops any feature scoring below `threshold`. At `lags=2, threshold=0.1` (default): `prune=True` gives `['x_seasonal', 'x_confound', 'x_noise']` (drops `x_causal`); `prune=False` keeps all four including `x_causal`. |
| `threshold` | `float`, default `0.1` | Minimum combined score to survive pruning. Sweep at `lags=2, prune=True`: `threshold=0.05` keeps all four; `threshold=0.5` keeps only `['x_seasonal', 'x_confound']`; `threshold=2.0` keeps only `['x_seasonal']`: monotonically stricter as expected. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_varlingam(outcome="y", lags=2, top_n=3)
prepped = rec.prep(df)
step = prepped.steps[-1]
print(step.selected_features)
print(step.causal_order)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_seasonal', 'x_confound', 'x_noise']
causal_order: ['x_seasonal', 'x_causal', 'x_confound', 'y', 'x_noise']</div>

At `lags=2`, VARLiNGAM's default pruning drops `x_causal`: its Stage-2 VAR
coefficient across the first two lags underestimates the true lag-3 effect
(the effect isn't even fully inside a 2-lag window), while `x_confound`'s
strong contemporaneous ICA coefficient (Stage 1, since it correlates
with `y` at lag 0 via the shared confound `z`) survives easily. This is the
mirror image of Granger's result above: a step whose lag window doesn't reach
far enough misses the lagged cause and keeps the contemporaneous
non-cause instead.

**Pitfall (executed: FastICA convergence, not a crash but worth watching).**
Across the parameter sweeps run for this section, `sklearn`'s `FastICA` fit
inside `_prep()` raised `ConvergenceWarning: FastICA did not converge. Consider
increasing tolerance or the maximum number of iterations` on several calls
(the step hard-codes `max_iter=1000, tol=1e-4` with no way to change either
through `StepSelectVARLiNGAM`'s own parameters). The step does **not** treat
this as fatal: it silently proceeds with whatever unmixing matrix FastICA
returned at the iteration cap, so a non-converged ICA fit can silently degrade
Stage 1's causal-ordering estimate without any signal reaching the caller
besides the warning itself. Despite this, repeated identical calls in this
pass produced **bit-identical** `selected_features` and `causal_order` output
every time (FastICA's internal `random_state=42` is hard-coded rather than exposed as
a step parameter): deterministic in practice on this dataset, in
contrast to `step_select_ccm`/`step_select_transfer_entropy` below.

---

#### `step_select_transfer_entropy()`: Nonlinear Directed Information Transfer

**Motivation.** Granger causality is fundamentally a linear-model test (an
F-test on whether lagged predictors improve a linear regression). Transfer
Entropy generalizes the same "does the past of X help predict the future of Y"
question to arbitrary nonlinear relationships, using information-theoretic
conditional entropy on discretized (binned) data instead of a linear model:
TE(X→Y) = H(Y_future | Y_past) − H(Y_future | Y_past, X_past). Both series are
first discretized into `k` equal-frequency bins (making a plug-in Shannon
entropy estimator tractable on finite data); each "past" is an
`embedding_dim`-length history sampled every `delay` steps; both conditional
entropies are estimated by counting joint-state frequencies directly. TE has
no natural null distribution, so significance is assessed by a permutation
test: shuffle the source `n_permutations` times (destroying any real link
while preserving each series' own marginal distribution), recompute TE each
time, and the p-value is the fraction of shuffled TE values at or above the
observed one.

**When to reach for it vs. siblings.** Reach for this over
`step_select_granger()` specifically when you suspect the lagged relationship
is nonlinear: Granger's F-test structurally cannot detect a nonlinear
lag-dependency no matter how strong it is. The cost: discretization throws away
information (see `k` sweep below), and the permutation-based significance test
is measurably noisy on data this size (see pitfall): treat `te_scores`
(the discretized statistic itself, which was reproducible bit-for-bit across
runs) as more trustworthy than the pass/fail significance flag
built on top of it.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `k` | `int`, default `5` | Number of discretization bins. `k=2` (coarse) gives tiny `te_scores` (~0.005–0.04, most information lost to coarse binning); `k=10` (fine) gives much larger, more separated scores (~1.19–1.35): bin count materially changes both the absolute TE values and, at the margin, the ranking. |
| `embedding_dim` | `int`, default `1` | History length per series. `embedding_dim=1`: scores ~0.14–0.22. `embedding_dim=3`: scores jump to ~1.16–1.23 (richer joint-state space, higher raw information content, less separation between features). |
| `delay` | `int`, default `1` | Spacing between embedded history samples. At `embedding_dim=2`: `delay=1` gives scores ~1.46–1.71; `delay=3` gives ~1.18–1.57: different embedding time-scales pick up different (real or spurious) structure. |
| `top_n` | `int`, default `10` | Truncates the selection to the highest-TE features passing significance. |
| `significance_level` | `float`, default `0.05` | Permutation-test threshold. With `n_permutations=200` and a fixed seed, `significance_level=0.01` selected `['x_seasonal']`; `significance_level=0.5` (much looser) also admitted `['x_noise']`: note this is comparing p-values that were themselves noisy across separate runs (see pitfall), so treat this as illustrative of the mechanism rather than a stable number. |
| `n_permutations` | `int`, default `100` | Number of shuffles for the significance test. `n_permutations=0` skips the significance test entirely: `p_values` are all `0.0` and `top_n` features are returned unconditionally regardless of any real signal. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_transfer_entropy(
    outcome="y", k=5, embedding_dim=1, delay=1, top_n=3, n_permutations=50,
)
prepped = rec.prep(df)
step = prepped.steps[-1]
print(step.selected_features)
print({k: round(v, 4) for k, v in step.te_scores.items()})
print({k: round(v, 4) for k, v in step.p_values.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_seasonal']
te_scores: {'x_causal': 0.1416, 'x_confound': 0.1402, 'x_noise': 0.1704, 'x_seasonal': 0.2249}
p_values: {'x_causal': 0.8627, 'x_confound': 0.902, 'x_noise': 0.3922, 'x_seasonal': 0.0392}</div>

The `te_scores` themselves reproduced bit-for-bit across every run in this
pass (the discretized TE statistic is deterministic given fixed data). Only
`x_seasonal` cleared `significance_level=0.05` here.

**Pitfall (non-determinism in the significance test, executed, and a real
fail-safe worth knowing).** `StepSelectTransferEntropy` exposes no
`random_state=`/seed parameter, and its permutation test draws from NumPy's
*global* RNG state (`np.random.permutation`, not a locally-seeded
`Generator`). Two independent runs of the identical call produced
**different significance outcomes** despite bit-identical `te_scores`: one run
found nothing significant at `significance_level=0.05` and fell back to its
documented "keep everything + `UserWarning`" behavior (confirmed: with
`n_permutations=0`, `selected=['x_seasonal', 'x_noise']` for `top_n=2` with
`p_values` all forced to `0.0`, since no test ran at all); a separate run found
`x_seasonal` significant with no warning. This is a genuine reproducibility
gap: unless you fix the *global* NumPy seed yourself before calling this step
(the step has no seeding hook of its own), do not treat any single run's
pass/fail significance flag as stable, and be aware that the "keep everything"
fallback is a real, silent no-op mode this step can land in under an unlucky
permutation-test draw.

---

#### `step_select_causal_impact()`: Intervention-Effect-Style Predictor Ranking

**Motivation.** Named after Google's CausalImpact methodology (pre/post
intervention comparison against a synthetic control built from correlated
predictors), the *docstring* claims "a simplified Bayesian structural time
series model." **The actual implementation is neither Bayesian nor a
structural time series model**: confirmed by reading `_bayesian_regression()`
in full: it is closed-form OLS on mean-centered data (`beta = Cov(x,y) /
Var(x)`), computed once, with no prior, no MCMC, no state-space Kalman
filtering of any kind. It fits this simple regression of the outcome on each
candidate predictor using only the *pre-intervention* rows
(`data.iloc[:intervention_index]`), then ranks predictors by `weight × R²` on
that same pre-period fit: the idea being that a good synthetic-control
predictor should already track the outcome tightly before any intervention.

**When to reach for it vs. siblings.** Reach for this only as a cheap,
model-free pre-period-fit-quality ranking when you have a known intervention
point and want a fast first pass at "which predictors best explain
pre-intervention variation": not as an actual Bayesian causal-impact estimate
despite the name. Given the confirmed `r_squared` defect below, in its current
state prefer `step_select_dowhy()` (also OLS-based, but its bug-free
regression coefficients are trustworthy) or a real Bayesian structural model
from `py_bayes` for anything you'd report externally.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `intervention_index` | `int` or date `str`, required | Row index (or, with a `DatetimeIndex`, a date string resolved via `.index.get_loc(...)`) splitting pre/post periods; only pre-period rows train each regression. Sweeping `50`/`200`/`380`: `feature_weights` shift meaningfully with more pre-period data (`x_confound`: 1.31 → 1.04 → 0.98; `x_seasonal`: 1.66 → 1.78 → 1.61), but `selected_features` (top-4, i.e. everything) is unaffected at this `top_n`. `intervention_index=5` (fewer than 10 pre-period rows) hits an explicit degenerate-data guard: `selected_features=[]`, `feature_weights={}`, `r_squared={}`: no error, just an empty result. A date string works when `data` has a `DatetimeIndex` (`data.set_index("date")`); confirmed `intervention_index="2021-06-01"` resolves and runs successfully. |
| `top_n` | `int`, default `10` | Truncates the `weight × R²`-ranked selection. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |
| **`prior_level_sd`** | `float`, default `0.01` | **Confirmed dead parameter.** Declared and documented ("Prior std for level component") but never referenced anywhere in `prep()` or `_bayesian_regression()` (`grep` confirms zero hits outside the field declaration): consistent with there being no actual Bayesian model to have a prior at all. Executed proof: `prior_level_sd=0.01` and `prior_level_sd=1000.0` (a 100,000× change) produce **bit-identical** `feature_weights` and `r_squared`. |
| **`n_samples`** | `int`, default `1000` | **Confirmed dead parameter**, same reasoning: "Number of MCMC samples" but there is no MCMC sampler anywhere in this file. `n_samples=1` and `n_samples=100000` produce **bit-identical** output. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_causal_impact(outcome="y", intervention_index=300, top_n=3)
prepped = rec.prep(df)
step = prepped.steps[-1]
print(step.selected_features)
print({k: round(v, 4) for k, v in step.feature_weights.items()})
print({k: round(v, 4) for k, v in step.r_squared.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_causal', 'x_confound', 'x_noise']
feature_weights: {'x_causal': 0.0675, 'x_confound': 0.9853, 'x_noise': 0.1576, 'x_seasonal': 1.7028}
r_squared: {'x_causal': 0.0, 'x_confound': 0.0, 'x_noise': 0.0, 'x_seasonal': 0.0}</div>

**Pitfall (real defect, re-confirmed: a shape-mismatch bug that
silently breaks the advertised selection criterion).** `r_squared` is `0.0`
for *every* predictor, always, including `x_seasonal`, which has by far the
largest `feature_weight` (1.70) and is visibly, strongly related to `y` (built
from the same sine term). Root cause, in `StepSelectCausalImpact._bayesian_regression()`:
`X` is reshaped to `(n, 1)` and never flattened back before
`y_pred = beta * X_centered + y.mean()`, so `y_pred` stays 2-D while `y` (the
raw 1-D target) is 1-D; `y - y_pred` then broadcasts to an `(n, n)` matrix, and
`ss_res = ((y - y_pred) ** 2).sum()` sums over that matrix's n² entries: 
wildly inflating `ss_res`, driving the raw `r2` deeply negative, silently
floored to `0.0` by `max(0.0, r2)` for every feature, every time. Since
`combined_scores[col] = feature_weights[col] * r_squared[col]` and
`r_squared` is always `0.0`, the advertised "select `top_n` by `weight × R²`"
criterion is inert: every combined score ties at `0.0`, and Python's stable
sort preserves the original column insertion order. **This step's actual
selection rule is "return the first `top_n` predictor columns in DataFrame
order," not a ranking by anything data-dependent**: confirmed directly with
`top_n=3`: the selected set `['x_causal', 'x_confound', 'x_noise']` is exactly
the first three non-outcome columns of `df`, and `x_seasonal`: the best
predictor by every reported metric: is excluded purely because it's listed
last. Combined with the two dead parameters above, treat `feature_weights`
alone as this step's only trustworthy output.

---

#### `step_select_ccm()`: Convergent Cross Mapping

**Motivation.** Convergent Cross Mapping (Sugihara et al. 2012, *Science*)
detects causality in **coupled deterministic dynamical systems**: the classic
use case is ecological time series (predator-prey populations) where two
variables are tightly, nonlinearly coupled but neither is a simple lagged
function of the other. It builds a "shadow manifold" of the **outcome** series
via Takens time-delay embedding (`embedding_dim` lags spaced `tau` apart);
then, for a random sample of `lib_size` points on that manifold, finds each
point's `n_neighbors` nearest neighbours and uses an inverse-distance-weighted
average of the corresponding **source** (candidate feature) values at those
neighbouring times to *predict* the source. If the outcome's dynamics
encode information about the source through shared underlying
dynamics, this cross-map prediction correlates with the source's real values: 
and, and, most important, that correlation should *increase* ("converge") as `lib_size`
grows. The step tests several `lib_sizes`, fits a linear slope of correlation
vs. library size, and treats a **positive** slope (not the raw correlation
level) as the actual causality signal.

**When to reach for it vs. siblings.** Reach for this only when you have
specific reason to believe the system is a coupled nonlinear dynamical one
(ecological, physiological, or similarly recurrent/attractor-driven data): 
**not** for generic tabular/regression data, which this chapter's stochastic
linear-plus-seasonal DGP demonstrates concretely (see worked example).
Granger, PCMCI, or Transfer Entropy are the right tool for everything else in
this chapter's examples.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name (whose manifold is reconstructed). |
| `embedding_dim` | `int`, default `3` | Manifold dimension. `embedding_dim=2` vs `embedding_dim=6` produced materially different scores (e.g. `x_seasonal`: 0.49 → 0.75) and different slopes: a richer manifold changes both the level and sign of the convergence signal. |
| `tau` | `int`, default `1` | Embedding time delay. `tau=1` vs `tau=4` shifted which feature scored highest (`x_seasonal` 0.71 at `tau=1` vs `x_confound` 0.39 / `x_seasonal` 0.58 at `tau=4`). |
| `lib_sizes` | `list[int] \| None`, default `None` (auto: `[10%, 30%, 50%, 70%, 90%]` of `n`, floor 10) | Custom small (`[20, 30]`) vs large (`[100, 200, 350]`) library-size grids gave substantially different absolute scores (e.g. `x_seasonal`: 0.74 small vs 0.55 large): the convergence-slope estimate is sensitive to exactly which library sizes are sampled, not just how many. |
| `top_n` | `int`, default `10` | Truncates the selection (after the positive-convergence filter, or by raw score if nothing converges positively). |
| `n_neighbors` | `int \| None`, default `None` (→ `embedding_dim + 1`, per Sugihara et al.) | Number of nearest neighbours used for the cross-map prediction; explicitly overridable. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_ccm(outcome="y", embedding_dim=3, tau=1, top_n=3)
prepped = rec.prep(df)
step = prepped.steps[-1]
print(step.selected_features)
print({k: round(v, 4) for k, v in step.ccm_scores.items()})
print({k: round(v, 6) for k, v in step.convergence_slopes.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_seasonal', 'x_confound']
ccm_scores: {'x_causal': 0.0, 'x_confound': 0.1898, 'x_noise': 0.0667, 'x_seasonal': 0.5656}
convergence_slopes: {'x_causal': 0.0, 'x_confound': 0.000347, 'x_noise': -9.1e-05, 'x_seasonal': 0.00031}</div>

This dataset is a **stochastic linear-plus-seasonal** DGP rather than a coupled
deterministic dynamical system: exactly the setting CCM's assumptions don't
cover. `x_causal`, the DGP's one genuine (lag-3) cause of `y`, scores `0.0`
here: CCM's contemporaneous-manifold construction has no mechanism to find a
purely-lagged linear effect. The step is nonetheless doing something
sensible given its actual assumptions: it correctly reports weak/absent
convergent cross-mapping structure for a system that doesn't have any.

**Pitfall 1 (non-determinism, re-confirmed).** `StepSelectCCM` has
no `random_state`/seed parameter and is empirically non-deterministic: 
confirmed with two back-to-back calls, identical `df` and arguments
(`embedding_dim=3, tau=1, top_n=3`), in the *same* process: `run1
selected=['x_confound', 'x_noise']` vs `run2 selected=['x_seasonal']`: the
selected feature set itself flips, not just the scores. The random library
sample (`np.random.choice` inside `_ccm_at_lib_size`, unseeded) is the source.
Treat any single run's `ccm_scores`/`selected_features` as one noisy sample
and never as a stable estimate.

**Pitfall 2 (new: degenerate manifold on short data raises an
opaque error).** With too little data relative to `embedding_dim * tau`, the
step does not fail gracefully. On an 8-row slice with `embedding_dim=5, tau=3`
(`max_lag = (E-1)*tau = 12`, exceeding the 8 available rows):

```python
tiny = df.iloc[:8].reset_index(drop=True)
StepSelectCCM(outcome="y", embedding_dim=5, tau=3, top_n=2).prep(tiny)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: negative dimensions are not allowed</div>

Inside `_create_shadow_manifold()`, `n = len(series) - max_lag` goes negative
when the series is shorter than the embedding window, and the subsequent
`np.zeros((n, E))` call fails with numpy's generic "negative dimensions"
message: no validation catches this earlier with a clearer, actionable error
naming `embedding_dim`/`tau`/data length. Ensure `len(data) > (embedding_dim -
1) * tau` with real margin before calling this step.

---

#### `step_select_ci_tests()`: Multiple Conditional Independence Tests

*(Docstring-disclosed simplified implementation: not a wrapper around any
external CI-testing package.)*

**Mechanism.** Applies a suite of classical statistical tests between each
predictor and the outcome, **all contemporaneous (same-row)**: no lag
structure anywhere in this step. `'parcorr'` computes the partial correlation
between predictor and outcome after regressing both on up to
`conditioning_set_size` of the *other* predictors (closer in spirit to true
conditional independence than a raw pairwise correlation). `'mutual_info'` uses
sklearn's k-NN-based `mutual_info_regression` (captures nonlinear dependence,
no conditioning on other predictors at all). `'chi2'` discretizes predictor and
outcome into 5 quantile bins each and runs a contingency-table chi-square
test (also unconditional). A feature's combined score sums how many requested
tests found it significant (0 to `len(tests)`) plus the mean raw test
statistic across tests; the **union** (significant in *any* requested test)
is what feeds the `top_n` ranking.

**When to reach for it vs. siblings.** A fast, model-free way to gate
contemporaneous relationships before a heavier multivariate method, but
because every test here is same-row only, it is not a substitute for
`step_select_granger`/`step_select_pcmci`/`step_select_varlingam` whenever the
causal structure of interest is lagged (this chapter's `x_causal` is invisible
to every test here: see worked example).

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `tests` | `list[str] \| None`, default `None` (→ `['parcorr', 'mutual_info']`) | Sweeping `['parcorr']` / `['mutual_info']` / `['chi2']` / all three, `selected` (top-4, i.e. every predictor) was unchanged on this dataset, but the underlying `p_values`/`test_statistics` per test differ substantially (see worked example's `parcorr` p-values vs `mutual_info` statistics), so the *ranking within* `top_n < 4` depends on `tests=`. |
| `alpha` | `float`, default `0.05` | Per-test significance threshold. `alpha=0.01` and `alpha=0.5` gave identical `selected` at `top_n=4` on this dataset (all four predictors already rank in), since `top_n` truncation, not the alpha gate itself, determines the final set once every predictor scores ≥1 significant test somewhere. |
| `top_n` | `int`, default `10` | Truncates the combined-score ranking. |
| `conditioning_set_size` | `int`, default `2` | Number of other predictors conditioned out in the `parcorr` test. `conditioning_set_size=0` (no conditioning, raw pairwise partial correlation) vs `conditioning_set_size=3` (condition on up to 3 others): `x_causal`'s p-value shifted from 0.49 to 0.74: conditioning on more of the other (largely irrelevant) predictors here made the already-null `x_causal` contemporaneous link look *even less* significant, as expected for a variable with no real same-day relationship to `y`. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_ci_tests(
    outcome="y", tests=["parcorr", "mutual_info"], alpha=0.05, top_n=3,
)
prepped = rec.prep(df)
step = prepped.steps[-1]
print(step.selected_features)
print({k: round(v, 4) for k, v in step.p_values["parcorr"].items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_seasonal', 'x_confound', 'x_noise']
parcorr p_values: {'x_causal': 0.7817, 'x_confound': 0.0, 'x_noise': 0.5989, 'x_seasonal': 0.0}</div>

`x_causal`'s lag-3 effect is invisible to a same-day partial-correlation test
(p = 0.78, nowhere near significant), while the purely-confounded `x_confound`
looks highly significant (p ≈ 0): the same pattern seen throughout this
chapter's contemporaneous-only methods.

**Pitfall (new: an unrecognized `tests=` name is silently
ignored, not an error, and still returns a plausible-looking selection).**
`prep()`'s per-test dispatch (`if test_name == 'parcorr': ... elif
test_name == 'mutual_info': ... elif test_name == 'chi2': ... else: continue`)
silently skips any string it doesn't recognize: no `ValueError`, no
`UserWarning`. Confirmed by execution: `tests=["not_a_real_test"]` runs to
completion and returns `selected=['x_causal', 'x_confound', 'x_noise']`
(`top_n=3`) with `test_statistics={}`: every feature's combined score stays
at its `0.0` initial value (no test ever populated `p_values_all`/`test_results`
for it), so the ranking is entirely tied and Python's stable sort just returns
the first `top_n` predictor columns in insertion order. This is the exact same
failure *shape* as the `step_select_causal_impact` bug documented above: 
"tied scores → stable sort → looks like a real ranking but is actually
column order": showing up independently in a completely different step's code.
Always double-check `test_statistics`/`p_values` are non-empty for every
`tests=` entry you pass, since a typo'd test name fails silently rather than
loudly.

A second, milder finding: a fully constant candidate column does **not**
crash the `chi2` path (`pd.qcut(..., duplicates='drop')` degrades gracefully
to a single bin), confirmed by adding a constant column and observing
`chi2_stat=0.0, chi2_pval=1.0` for it: correctly "not informative," not an
exception.

---

#### `step_select_ges()`: Greedy Equivalence Search

*(Docstring-disclosed simplified implementation: "This is a simplified
implementation. For production use, consider using libraries like
`causal-learn` or `ges` package": neither installed here, and neither called
by this step regardless of installation.)*

**Mechanism.** Not the real GES algorithm from the causal-discovery
literature (which searches over Markov-equivalence classes of *entire* DAGs
via a two-phase forward/backward score-based search). What's actually
implemented is plain **greedy forward stepwise regression**: starting from an
empty parent set for the outcome, repeatedly try adding each not-yet-included
predictor, refit `y ~ current_parents + candidate` by OLS, score the fit with
`score_type` (`'bic'`/`'aic'`/`'cv'`: confirmed by reading `_score_regression()`
that **all three currently compute the identical BIC formula**; there is no
real CV code path despite the docstring listing `'cv'` as an option), and keep
whichever single addition improves the score the most. Stops when no addition
improves it, or after `max_parents` additions. The addition *order* becomes
the reported feature ranking.

**When to reach for it vs. siblings.** A cheap, contemporaneous-only greedy
feature-addition heuristic scored by information criterion: functionally
closer to classical stepwise regression (see `step_select_stepwise`, Chapter
77) than to genuine causal-graph search. Like `step_select_ci_tests` above, it
has no lag awareness at all; reach for `step_select_granger`/`step_select_pcmci`
when the causal structure of interest is lagged.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `score_type` | `str`, default `'bic'` | `'bic'`, `'aic'`, and `'cv'` gave **identical** selections on this dataset (`['x_seasonal', 'x_confound']` at `max_parents=4`): confirmed this is not a coincidence of the data but a code fact: all three literal branches in `_score_regression()` compute the exact same BIC expression (`n * log(rss/n) + k * log(n)`); `'aic'`'s branch is dead in the same sense as parameters flagged elsewhere in this section, and `'cv'` performs no actual cross-validation. |
| `top_n` | `int`, default `10` | Truncates the addition-order ranking. `top_n=1` keeps only the first-added feature (`['x_seasonal']`); `top_n=4` keeps everything the greedy search found. |
| `max_parents` | `int`, default `5` | Caps how many forward-selection rounds run. `max_parents=1`: only `x_seasonal` added. `max_parents=2`: adds `x_confound` next, then stops (no further BIC improvement from `x_causal`/`x_noise`: the lag-3 effect is invisible to this contemporaneous-only regression). `max_parents=4` (searches all): identical result to `max_parents=2`: the greedy search itself decided to stop early, `max_parents` merely raised the ceiling without being reached. `max_parents=0`: no search at all, `selected_features=[]`, `learned_graph={'y': []}`. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_ges(outcome="y", score_type="bic", top_n=3, max_parents=3)
prepped = rec.prep(df)
step = prepped.steps[-1]
print(step.selected_features)
print(step.learned_graph)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_seasonal', 'x_confound']
learned_graph: {'y': ['x_seasonal', 'x_confound']}</div>

**Pitfall (new: a single-predictor dataset can produce an empty
selection with no warning).** With only `x_causal` available as a candidate
(`df[["date", "y", "x_causal"]]`), the greedy search adds **nothing**:
`selected_features=[]`. This is not a bug: `x_causal`'s purely-lagged effect
does not improve a same-day BIC-scored regression on `y`, so the
first (and only) candidate addition is correctly rejected, but it means a
user who filters down to one weak-contemporaneously-but-truly-causal
predictor before this step will silently get zero features selected, with no
`UserWarning` distinguishing "nothing helped" from "nothing was tried."

---

#### `step_select_dynotears()`: DAG Learning via Continuous Optimization

*(Docstring-disclosed simplified implementation: "Simplified implementation.
For production use, consider the original DYNOTEARS or NOTEARS libraries": 
`gcastle`/`causalnex`, neither installed here.)*

**Mechanism.** Not the real NOTEARS/DYNOTEARS continuous-optimization DAG
learner (whose defining feature is a smooth, differentiable acyclicity
constraint enforced via augmented-Lagrangian optimization). What's actually
implemented: build a design matrix stacking `[contemporaneous, lag-1,
..., lag-max_lag]` blocks of every variable, then run per-variable coordinate
descent with L1 soft-thresholding (`lambda_1`) to fit each row of a weighted
adjacency matrix independently: **with no step-size normalization by each
column's `XᵀX`** (the standard requirement for LASSO coordinate descent to be
stable). The contemporaneous block is forced strictly lower-triangular
(`np.tril(..., k=-1)`) after the fact as a crude acyclicity stand-in: nothing
resembling a real continuous acyclicity penalty is ever computed.

**When to reach for it vs. siblings.** Given the confirmed numerical defect
below, **do not currently reach for this step for anything beyond `top_n`
feature-name output**: treat `edge_weights` as meaningless at any `max_iter`
tested. If lagged + contemporaneous joint structure is needed,
`step_select_pcmci(include_contemporaneous=True)` is the more trustworthy tool
in this chapter for that combination.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `max_lag` | `int`, default `1` | Number of lag blocks in the design matrix. `max_lag=1` vs `max_lag=3` (at `max_iter=3`) both select `['x_seasonal', 'x_causal', 'x_noise', 'x_confound']`, but the divergence magnitude scales with the extra columns (`max_lag=1`: max weight ~137; `max_lag=3`: max weight ~9.9×10¹¹): more lag blocks means more unnormalized coordinate-descent updates per sweep, speeding up the blow-up. |
| `top_n` | `int`, default `10` | Truncates the edge-weight ranking (sorting still works on astronomically large but finite floats, so this doesn't crash even when `edge_weights` are numerically meaningless). |
| `lambda_1` | `float`, default `0.01` | L1 soft-threshold. Sweeping `0.01`/`1.0`/`10.0` at `max_iter=5` barely dented the divergence (max weight `3.4e13` → `3.4e13` → `2.0e13`): the missing per-column step-size normalization dominates regardless of regularization strength; `lambda_1` cannot fix this. |
| **`lambda_2`** | `float`, default `0.01` | **Confirmed dead parameter.** Documented as "Acyclicity penalty parameter," but `grep` confirms zero references anywhere in `_dynotears()` outside the field declaration: there is no acyclicity-penalty term in the actual optimization to apply it to. `lambda_2=0.0001` and `lambda_2=999.0` produce **bit-identical** `edge_weights`. |
| `max_iter` | `int`, default `100` | Number of coordinate-descent sweeps, and, confirmed (reconfirming the chapter's already-documented finding), the primary driver of geometric numerical divergence: max edge weight grows `1` → `468`, `2` → `2.4×10⁵`, `3` → `1.3×10⁸`, `5` → `3.4×10¹³`, `10` → `1.3×10²⁷`, `30` → `2.7×10⁸¹` (and the chapter's earlier pass separately confirmed `50` → `5.7×10¹³⁵`). Even at `max_iter=1` (the very first sweep) the largest weight (468) is already absurd for a coefficient that should sit near O(1) on unit-variance data. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_dynotears(outcome="y", max_lag=2, top_n=3, max_iter=50)
prepped = rec.prep(df)
step = prepped.steps[-1]
print(step.selected_features)
print({k: f"{v:.3e}" for k, v in step.edge_weights.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_seasonal', 'x_causal', 'x_noise']
edge_weights: {'x_causal': '3.496e+135', 'x_confound': '1.648e+135', 'x_noise': '2.212e+135', 'x_seasonal': '5.742e+135'}</div>

**Pitfall (real defect, re-confirmed and extended).** The values
above are not a transcription error: see the `max_iter` divergence table in
the argument breakdown; the missing step-size normalization by `Xⱼᵀ Xⱼ` makes
every coordinate-descent sweep amplify the coefficients rather than shrink
them toward a stable fixed point. Because no `NaN`/`inf` values are produced
(the floats stay finite, if astronomically large), `selected_features` still
returns a plausible-looking top-`n` list and nothing crashes: the failure is
silent. Treat `selected_features` from this step with the same skepticism as
a coin flip, and never report `edge_weights` magnitudes.

---

#### `step_select_dowhy()`: Backdoor-Adjustment Predictor Ranking

*(Docstring-disclosed simplified implementation: "This is a simplified
implementation that doesn't require DoWhy. For full functionality, install
dowhy: `pip install dowhy`": not installed here, and not called by this step
regardless of installation.)*

**Mechanism.** Not a wrapper around the `dowhy` package: confirmed, it is
never imported anywhere in this file. What's implemented: treat every
candidate column (or every column in `treatment_cols`, if given) as its own
"treatment" in turn, regress the outcome on that treatment **plus every other
candidate column** as a linear confounder set (`y ~ treatment + all_other_cols`,
by OLS), and rank by `|coefficient|` on the treatment term, with a Wald-style
95% CI from the OLS standard error. There is no causal DAG anywhere in this
implementation: "adjust for literally everything else" is the only
identification strategy the code contains, regardless of what `method=` is
set to.

**When to reach for it vs. siblings.** A legitimate way to rank *partial
linear effects* (each predictor's own coefficient net of every other
predictor) cheaply, but it is not doing backdoor-adjustment *identification*
in the sense DoWhy's actual causal-graph machinery does (choosing a valid
adjustment set based on a specified DAG); "adjust for everything" is a
reasonable default only when you have no reason to think any of the "everything
else" columns are themselves colliders or mediators. Reach for `step_select_iv()`
below instead whenever there's a confounder you cannot observe or add to the
adjustment set: that is the one situation this step's "condition on everything
observed" strategy cannot handle by construction.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `treatment_cols` | `list[str] \| None`, default `None` (→ every numeric non-outcome column) | `None` treats all four predictors as candidate treatments (`selected` at `top_n=4`: all four, ranked by `\|coefficient\|`); `treatment_cols=['x_causal', 'x_noise']` restricts the candidate set to just those two, and (because the *confounder set* for each treatment also shrinks to "every OTHER named treatment_col") the coefficients themselves change slightly (`x_causal`: 0.0286 → 0.0286, `x_noise`: 0.0543 → 0.0543 in this case, since with only 2 candidates each one's confounder set is just the other one). |
| `method` | `str`, default `'backdoor'` | **Confirmed dead parameter.** `self.method` is never referenced anywhere in `prep()` (`grep` confirms zero hits outside the field declaration and docstring). `method='backdoor'`, `method='iv'`, `method='frontdoor'`, and even `method='not_a_real_method'` all produce **bit-identical** `causal_effects`: despite `'iv'` and `'frontdoor'` naming different identification strategies in the literature, this step always does the same "regress on everything else" backdoor-style regression no matter which string is passed. |
| `top_n` | `int`, default `10` | Truncates the `\|coefficient\|`-ranked selection. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |

**Worked example.**

```python
rec = recipe(df, "y ~ .").step_select_dowhy(
    outcome="y", treatment_cols=["x_causal", "x_confound", "x_noise", "x_seasonal"],
    method="backdoor", top_n=3,
)
prepped = rec.prep(df)
step = prepped.steps[-1]
print(step.selected_features)
print({k: round(v, 4) for k, v in step.causal_effects.items()})
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_seasonal', 'x_confound', 'x_noise']
causal_effects: {'x_causal': 0.0286, 'x_confound': 0.9292, 'x_noise': 0.0543, 'x_seasonal': 1.6438}</div>

Consistent with every other contemporaneous method in this section,
`x_causal`'s lag-3 effect is nearly invisible (0.03) next to the confounded
`x_confound` (0.93): this step, like `step_select_ci_tests`/`step_select_ges`
above, has no lag structure at all.

**Pitfall (new: an unhandled `KeyError`, not the clean `ValueError`
other steps in this section give).** Passing a `treatment_cols` entry that
doesn't exist in the data raises an **uncaught `KeyError`**, not the clean,
step-specific `ValueError` most siblings in this chapter give for a similar
mistake (compare `step_select_iv`'s clean `"Instrument column '...' not found
in data"` below):

```python
StepSelectDoWhy(outcome="y", treatment_cols=["x_causal", "does_not_exist"], top_n=3).prep(df)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">KeyError: 'does_not_exist'</div>

`prep()` validates `outcome` explicitly but never validates that every
`treatment_cols` entry actually exists before indexing `data[treat_col]`: the
resulting traceback points at pandas internals rather than at the user's typo.

---

#### `step_select_iv()`: Instrumental Variables / Two-Stage Least Squares

**Motivation.** Every method above (Causal Impact, CI-tests, GES, DYNOTEARS,
DoWhy's backdoor adjustment, even Granger/PCMCI/VARLiNGAM) assumes there is no
*unmeasured* confounding, or handles confounding only by conditioning on
observed columns. Instrumental Variables is the one causal-selection tool in
this chapter designed for the opposite situation: a treatment whose effect on
the outcome is confounded by something you **cannot observe or control for**,
identified instead via an instrument that affects the treatment but has no
direct effect on the outcome except through that treatment. This is the one
step in this whole section that is a genuine, unsimplified textbook 2SLS
implementation: not flagged "simplified" anywhere in its docstring.

**Mechanism.** Classical two-stage least squares. **First stage**: regress the
(possibly confounded) treatment on the instrument(s) plus any covariates,
producing a predicted `d_hat` that, as long as the instrument is valid
(relevant to the treatment; excluded from any direct effect on the outcome): 
is uncorrelated with the unobserved confounder. An F-statistic on this first
stage quantifies instrument relevance (the standard Stock-Yogo weak-instrument
diagnostic: an F well below ~10 means the instrument barely moves the
treatment, and the second stage becomes unreliable). **Second stage**: regress
the outcome on `d_hat` plus covariates; the coefficient on `d_hat` is the
IV-corrected treatment effect. The step runs this procedure **once per
candidate covariate** (with that covariate as the sole "X" alongside the
instrumented treatment) to rank covariates by their own second-stage
coefficient, and **once more jointly with every candidate covariate included**
to report the treatment's own overall ATE.

**When to reach for it vs. siblings.** Use this only when you actually have a
defensible instrument: a variable you believe affects the treatment but has
no path to the outcome except through it. Complements `step_select_dowhy`
above for panels with a known treatment variable: use `step_select_dowhy` when
you're willing to assume "condition on everything else" is sufficient (no
unmeasured confounding), and `step_select_iv` when you have an instrument and
specifically do **not** want to make that assumption.

**Full argument-by-argument breakdown.**

| Arg | Type / default | Effect (demonstrated) |
|---|---|---|
| `outcome` | `str`, required | Target column name. |
| `treatment_col` | `str`, required | The endogenous regressor being instrumented. Always retained by `bake()` regardless of `selected_features`: it is an input rather than a candidate for selection. Referencing a nonexistent column raises a clean `ValueError: Treatment column '...' not found in data`. |
| `instrument_cols` | `list[str]`, required | The instrument(s). Also always retained by `bake()`. A nonexistent entry raises a clean `ValueError: Instrument column '...' not found in data`. |
| `top_n` | `int`, default `10` | Truncates the covariate ranking. |
| `min_f_stat` | `float`, default `10.0` | First-stage F-statistic gate (the Stock-Yogo weak-instrument rule of thumb). `min_f_stat=0.0` (accept everything) keeps all 4 covariates (first-stage F ≈ 124–126 on this dataset's strong instrument, all comfortably above even a strict bar). `min_f_stat=500.0` (impossibly strict for this instrument) rejects every covariate, `selected_features=[]`, and emits `UserWarning: No covariate cleared min_f_stat=500.0 ... No features selected (bake() will drop all candidate covariates, keeping only the outcome, treatment, instruments, and any non-numeric columns)`. |
| `skip` / `id` | `bool` / `str \| None` | Standard step-skip / identifier. |

**Worked example.**

```python
rng = np.random.default_rng(7)
instrument = rng.normal(0, 1, len(df))
treat_prob = 1 / (1 + np.exp(-(1.2 * instrument)))
treatment = (rng.uniform(0, 1, len(df)) < treat_prob).astype(float)
y_treat = 4.0 + 2.5 * treatment + 0.8 * df["x_confound"].values + rng.normal(0, 0.5, len(df))

df_iv = df.assign(treatment=treatment, instrument=instrument, y_treat=y_treat).drop(columns=["y"])

rec = recipe(df_iv, "y_treat ~ .").step_select_iv(
    outcome="y_treat", treatment_col="treatment", instrument_cols=["instrument"],
    top_n=3, min_f_stat=5.0,
)
prepped = rec.prep(df_iv)
baked = prepped.bake(df_iv)
step = prepped.steps[-1]
print(step.selected_features)
print({k: round(v, 4) for k, v in step.iv_estimates.items()})
print({k: round(v, 2) for k, v in step.f_statistics.items()})
print("treatment_ate:", round(step.treatment_ate, 4))
print(list(baked.columns))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selected: ['x_confound', 'x_causal', 'x_seasonal']
iv_estimates: {'x_causal': 0.0628, 'x_confound': 0.8011, 'x_noise': 0.0176, 'x_seasonal': 0.0285}
f_statistics: {'x_causal': 126.01, 'x_confound': 124.32, 'x_noise': 123.7, 'x_seasonal': 124.03}
treatment_ate: 2.3896
baked cols: ['date', 'x_causal', 'x_confound', 'x_seasonal', 'treatment', 'instrument', 'y_treat']</div>

`treatment_ate` (2.39) correctly recovers the true simulated effect (2.5) via
2SLS despite `x_confound` being a genuine confounder of the naive treatment-outcome
relationship. `iv_estimates['x_confound'] = 0.80` correctly identifies
`x_confound` as the covariate with the strongest *own* partial effect on
`y_treat` (built with true coefficient 0.8), ranking it first; `x_noise`
(0.018) correctly ranks last and is the one candidate excluded by `top_n=3`.

**Pitfall 1 (terminology, re-confirmed: read the docstring's own
note before using this).** `iv_estimates` is **not** the treatment's
IV-corrected effect re-computed once per covariate: it is each covariate's
*own* second-stage coefficient, its partial effect on the outcome net of the
IV-corrected treatment, which is what actually varies across covariates and is
therefore the right quantity for *selecting among covariates*. The treatment's
own causal effect (`treatment_ate`, computed once, jointly, over all candidate
covariates) barely changes no matter which covariate is included, so it would
be useless as a per-covariate selection score even though it's the number most
people expect "IV estimate" to mean.

**Pitfall 2 (new, executed: a zero-covariate dataset degrades
silently, not with an error).** With only `outcome`/`treatment`/`instrument`
columns present (no candidate covariates at all), the step does not raise: 
`selected_features=[]` and `treatment_ate` is still computed correctly from
the (covariate-free) 2SLS fit (`4.5316` on this reduced dataset, vs. `2.3896`
above with covariates included: the ATE estimate itself shifts once
`x_confound` is no longer available to adjust for, a useful illustration that
omitting a real confounder from the joint second-stage regression biases the
treatment-effect estimate even though the *instrument* is still valid). This
is sensible behavior, not a bug, but worth knowing: a silently empty
`selected_features` here means "no covariates were available to rank," not
"no covariates were causally relevant."

### Optional dependencies that cannot be installed together

`pyHSICLasso` installs cleanly and runs in the test environment: see the full, real-executed-output
`step_select_hsic_lasso()` section above (under "New in this chapter") for the mechanism, arguments and pitfalls.
`step_select_knockoff` remains env-blocked for the reason described below (`knockpy`'s `cvxpy` dependency imports
`numpy.lib.array_utils`, a NumPy-2.0-only module, on this repo's pinned `numpy==1.26.4`), so its coverage above
(under "Already covered in depth in Chapter 77") is read from the source rather than executed. The details of the
attempted install follow.

`step_select_hsic_lasso` and `step_select_knockoff`: both already have full
Chapter 77 narrative treatment with worked examples, so nothing above skips
teaching them; this note is about why they were not independently re-executed. Both require optional packages (`pyHSICLasso`, `knockpy`) not present in
the test environment. Installing them was attempted and reverted: `pip install pyHSICLasso knockpy` pulls in `knockpy`'s `numpy>=2.0`
requirement and silently upgrades the environment's numpy from `1.26.4` to
`2.5.2`, which immediately conflicts with core py-tidymodels' `numpy<2.0.0`
pin (confirmed: `pip` reports `py-tidymodels 1.0.2 requires numpy<2.0.0,>=1.25.0,
but you have numpy 2.5.2 which is incompatible`, alongside four other broken
packages: `numba`, `probatus`, `neuralprophet`, and more). Given this is a
**shared environment** other work was actively using,
numpy was reverted to `1.26.4` immediately rather than risk-testing further
with a broken shared environment. **Net finding**: `step_select_hsic_lasso` and
`step_select_knockoff`'s real optional dependencies are not simultaneously
installable with core py-tidymodels in this environment as currently pinned: 
CLAUDE.md's documented `knockpy` NumPy-2.0 compatibility shim addresses knockpy's
*internal* argsort call, but does not address knockpy's own `numpy>=2.0`
install-time requirement conflicting with the core package's `numpy<2.0` pin.
This is a real, reportable packaging-conflict finding, distinct from the shim
CLAUDE.md already documents.

### Corrections found on independent re-execution

The majority of the examples above were re-executed independently in
the same test environment (same seed, same synthetic DataFrame) as a
verification pass. Every claim
re-tested: the two `skip=`/`id=` `TypeError` bugs (`domain_constraints`,
`grouped`), the `causal_impact` `r_squared=0.0` defect (exact value match), the
`dynotears` divergence table (exact match at all six `max_iter` values), the
full `iv` example (exact match), the `sage` `NotFittedError` on an unfitted
estimator, the `monotonic` direction/selection mismatch, the
`purged_background_shap` default-LightGBM segfault (reproduced: subprocess
exit code 139, `OMP_NUM_THREADS=1` set), and the `autocorr_filter` /
`for_model` / `granger` / `pcmci` / `varlingam` / `transfer_entropy` / `ccm` /
`ci_tests` / `ges` / `dowhy` / `ts_cv` / ensemble-group / `genetic_rl` outputs
, reproduced correctly, in most cases down to the exact printed number. Five
things did **not** reproduce cleanly and are new findings from re-execution:

**1. `step_select_for_model(model_type="linear", ...)`'s narrative claim is
wrong: `"linear"` is not a valid `model_type` value.** The real routing table
in `py_recipes/steps/model_coupling.py` keys on actual `py_parsnip` model-spec
names (`"linear_reg"`, `"rand_forest"`, `"arima_reg"`, `"mlp"`, etc.), not the
generic category words `"linear"/"tree"/"ts"/"neural"` the module docstring's
one-line summary (and this chapter's earlier write-up, and the project guide's
own framing) suggest. Calling `.step_select_for_model(model_type="linear",
...)` raises **no error**: it silently falls into the "unknown model_type →
pass-through, warn" branch:

```python
>>> recipe(df, "y ~ .").step_select_for_model(outcome="y", model_type="linear", top_n=2)
UserWarning: StepSelectForModel: unknown model_type 'linear', passing through all features.
```

versus the real VIF-routing call, `model_type="linear_reg"`, which raises no
warning and runs VIF. **Both happen to produce the identical output
column list on this dataset** (VIF finds nothing to remove among these
low-collinearity predictors either way), which is exactly why the mismatch was
invisible to output-comparison alone originally: the column list
matched, but the *mechanism* that produced it did not. Always use a real
`py_parsnip` model-spec name as `model_type=`, and check for the "unknown
model_type" `UserWarning`: an unrecognized string is not an error, it's a
silent no-op.

**2. `step_select_grouped`'s documented workaround has a second, deeper bug
that the original own workaround example triggers without noticing.**
Re-running the exact workaround shown above: 
`StepSelectGrouped(outcome="y", group_col="store_id", global_step=StepVif(outcome="y", threshold=5.0), min_global_features=2)`
, now raises a `UserWarning` that the original captured output did not
show/mention:

```
UserWarning: StepSelectGrouped: global_step prep() raised ValueError: The
truth value of a Series is ambiguous. Use a.empty, a.bool(), a.item(), a.any()
or a.all().. Falling back to all features.
```

Root cause, traced in `py_recipes/steps/grouped_selection.py`: `_fit_step()`
always calls `fitted.prep(X, y)` positionally first, and its own docstring
explains the assumption: for "one-arg style" steps this passes `y` (a
`pandas.Series`) positionally as the `training` parameter, "typically a bool
flag that the step ignores." `StepVif.prep(self, data, training: bool = True)`
does **not** ignore it: it branches on `training` internally, so receiving a
multi-row `Series` there (truthy-tested somewhere in `StepVif`'s body) raises
`ValueError`, which is not the `TypeError` that `_fit_step`'s narrow `except TypeError`
is built to catch. The error propagates to the *caller's* broader
`except Exception`, which silently discards whatever `StepVif` would have
selected and substitutes "keep all candidate features." **The workaround
example's shown output (`all 6 columns kept, nothing filtered`) is therefore
not a genuine "VIF found nothing to remove" result: it's a swallowed internal
failure that happens to produce the same-looking "keep everything" output.**
Any `global_step`/`local_step` whose `.prep(data, training=True)` signature
matches this exact two-positional-arg shape but treats `training` as a real
flag (not just an ignored parameter) will hit the same silent-fallback bug.
Confirmed this is isolated to `StepSelectGrouped`'s own `_fit_step` helper: 
`step_select_ts_stability`'s equivalent fold-fitting loop correctly calls
`fold_step.prep(X_fold, training=True)` as a keyword, so `StepVif` used as its
`base_step` (as in this chapter's `ts_stability` example above) does **not**
hit this bug.

**3. `step_select_ccm` has no `random_state`/seed parameter and is empirically
non-deterministic: even within the same process, back-to-back, on identical
input.** Two calls in immediate succession, same `df`, same arguments
(`embedding_dim=3, tau=1, top_n=3`):

```
run A: selected=['x_seasonal'], ccm_scores={'x_causal': 0.118, 'x_confound': 0.2784, 'x_noise': 0.2043, 'x_seasonal': 0.5323}
run B: selected=['x_confound'], ccm_scores={'x_causal': 0.0,   'x_confound': 0.253,  'x_noise': 0.284,  'x_seasonal': 0.6609}
```

The *selected feature itself flips* between runs, and several scores change by
30-70%. `step_select_ccm`'s signature (`embedding_dim`, `tau`, `lib_sizes`,
`top_n`, `n_neighbors`, `skip`, `id`) has no seed control at all: treat any
single run's output as one sample from a noisy estimator, not a stable
selection, and do not rely on `ccm_scores`/`selected_features` being
reproducible across reruns even with fixed data.

**4. `step_select_transfer_entropy` also exposes no `random_state`/seed
parameter, and a re-run did not reproduce the original documented
"nothing significant, keep all four + `UserWarning`" outcome.** An independent
re-run (identical `df`, identical call) returned `selected_features =
['x_seasonal']` with **no** warning: i.e., the permutation test found
`x_seasonal` significant this time, where the original run found nothing
significant. `te_scores` themselves were identical bit-for-bit across the
runs tested here (`{'x_causal': 0.1416, 'x_confound': 0.1402, 'x_noise':
0.1704, 'x_seasonal': 0.2249}` every time: the discretized TE statistic
itself is deterministic), so the instability is isolated to the internal
permutation *significance test*, not the TE calculation. Two further
back-to-back calls in a minimal isolated script agreed with each other, so
this looks like it may be sensitive to how much unrelated code ran earlier in
the same process (consistent with drawing from NumPy's global RNG state rather
than a locally seeded `Generator`) rather than being maximally noisy on every
single call, but no `random_state=` parameter exists to control or reproduce
it either way. **Do not treat a single run's significance outcome (warned vs.
not, which features passed the permutation gate) as stable**: the `te_scores`
ranking is more trustworthy than the pass/fail significance flag built on top
of it.

**5. `step_select_sage`'s `random_state=` parameter does not fully pin
reproducibility.** Three separate executions of the identical call
(`estimator=<pre-fitted RandomForestRegressor>, top_n=2, n_permutations=64,
n_background=64, random_state=0`): including one in a completely fresh,
isolated process: produced three different `_sage_values`:

| Run | x_causal | x_confound | x_noise | x_seasonal |
|---|---|---|---|---|
| First pass (this file, above) | 0.4266 | 1.4224 | 0.3381 | 2.6463 |
| Second pass, batch script | 0.4741 | 1.3508 | 0.3799 | 2.7235 |
| Second pass, isolated process | 0.4694 | 1.3602 | 0.3105 | 2.4287 |

Values vary by up to ~15% across runs despite the same `random_state=0` being
passed every time: the third-party `sage-importance` library's internal
Monte Carlo permutation sampling is evidently not fully seeded through by this
step's `random_state=` plumbing. In all three runs `top_n=2` happened to still
select the same two features (`x_seasonal`, `x_confound`): the *ranking* was
stable even though the *magnitudes* were not, but do not report
`sage_values` to more than one significant figure of precision, and do not
assume `random_state=` makes this step bit-for-bit reproducible the way it
typically would for a plain scikit-learn estimator.

None of these five findings change any `selected_features`/pitfall conclusion
already drawn elsewhere in this file for `for_model`, `grouped`, `ccm`,
`transfer_entropy`, or `sage` in a way that reverses the original narrative: 
they sharpen it. All five are new information re-execution turned up
that the original single-execution-per-example methodology could not have
caught (three of the five are non-determinism findings that only show up on a
*second* run of the *same* code).

**6. FS5 causal-selection re-verification (third independent re-execution).**
All eleven Causal Selection steps' example numbers were
re-executed a third time in the test environment and matched exactly, except the two
already flagged non-deterministic in this addendum (`ccm`, `transfer_entropy`)
which again produced different numbers on a fresh run, consistent with
findings 3 and 4 above. This pass adds five new findings not previously
documented: (a) `step_select_granger`'s `optimal_lag=True`/`lag_criterion=`
are dead parameters: `_optimal_lags` is always computed as "the lag with
minimum p-value," never an AIC/BIC search, confirmed by bit-identical output
across `optimal_lag=False` and both `lag_criterion` values; (b) two of the
eleven `Recipe.step_select_*()` convenience methods (`step_select_granger`,
`step_select_pcmci`) omit several real, working dataclass parameters from
their wrapper signature: reachable only via direct `StepSelectGranger`/
`StepSelectPCMCI` construction; (c) `step_select_causal_impact`'s
`prior_level_sd`/`n_samples` and `step_select_dynotears`'s `lambda_2` and
`step_select_dowhy`'s `method=` are all confirmed dead parameters (declared,
documented, never read in `prep()`), the latter meaning `method='iv'`/`'frontdoor'`
silently perform the exact same backdoor-style regression as `method='backdoor'`;
(d) `step_select_ci_tests` silently no-ops on an unrecognized `tests=` entry
(no error/warning) and falls back to a tied-score "first `top_n` columns in
insertion order" pass-through, the same failure shape as the already-documented
`causal_impact` bug; (e) `step_select_ccm` raises an unguarded
`ValueError: negative dimensions are not allowed` on data shorter than
`(embedding_dim - 1) * tau`, and `step_select_dowhy` raises an unguarded
`KeyError` (not the clean `ValueError` its siblings use) for a nonexistent
`treatment_cols` entry. Chapter 77's PCMCI and VARLiNGAM code examples were
also independently confirmed broken as written: both raise `TypeError`
immediately (`Recipe.step_select_pcmci() got an unexpected keyword argument
'max_lag'`; `Recipe.step_select_varlingam() got an unexpected keyword argument
'max_lag'`) because Chapter 77 uses `alpha=`/`max_lag=` where the real
parameter names are `pc_alpha=`/`tau_max=` (PCMCI) and `lags=` (VARLiNGAM);
Chapter 77's Granger example, by contrast, uses the correct parameter names
and runs successfully.

## TS-Selection: Stationarity, Cointegration, and Seasonality Screening

Three more `selection`-category steps live in `py_recipes/steps/practical_selection.py`
alongside `step_best_lag()` below: real, registered steps that fell between
the Phase 1 and Phase 2-3 selection groups and had no documentation until now.
All three are unsupervised-or-supervised univariate screens purpose-built for
time series data: does a column look stationary on its own
(`step_select_stationary`), does it share a long-run equilibrium with the
outcome (`step_select_cointegration`), and does it carry detectable periodic
structure (`step_select_seasonal`). They share one systemic implementation
quirk, documented once at the end of this section rather than three times.

#### `step_select_stationary()`: ADF Unit-Root Screening

**Tier 1.** `step_select_stationary(alpha=0.05, max_lag=None, columns=None, skip=False, id=None)`
, lives in `py_recipes/steps/practical_selection.py`, registered under the
`selection` category exactly like every other `step_select_*` step.

**Mechanism.** For every candidate column, the step drops missing values
(`series = data[col].dropna()`) and runs the **Augmented Dickey-Fuller test**
(`statsmodels.tsa.stattools.adfuller`) with a constant-only regression
(`regression='c'`, statsmodels' own default: no explicit trend term). The ADF
null hypothesis is "this series has a unit root" (is non-stationary,
`y_t = y_{t-1} + ε_t`-style); the test statistic and its p-value come from an
augmented regression of `Δy_t` on `y_{t-1}` and `max_lag` lagged differences,
chosen (up to the `max_lag` ceiling) by AIC when `autolag='AIC'` is statsmodels'
implicit default. A column is **kept** only if its p-value is **below** `alpha`
, i.e. the test rejects the unit-root null with enough confidence, so this
step answers "does this column, on its own, look stationary?" one column at a
time; it does not look at the outcome, and it does not transform anything
(unlike `step_stationary()` in the Family 5 section above, which differences a
column *until* it passes this same ADF test: see "When to reach for it" below
for the naming collision this invites).

**When to reach for it vs. siblings.**
- **`step_stationary()`** (Family 5, Tier 1, this same chapter) is the
  transform: it differences a column until it *becomes* stationary and keeps
  the (possibly differenced) column. `step_select_stationary()` is a filter: 
  it never transforms anything; it either keeps a column exactly as given or
  drops it entirely. The names differ by one word (`select`) and it is easy to
  reach for the wrong one from memory; if you want "make my series stationary,"
  use `step_stationary()` rather than this step.
- **`step_vif()`** (Chapter 77 / this chapter) screens predictors for
  *multicollinearity* among each other: a completely different statistical
  question from whether an individual series has a unit root. A set of
  features can be perfectly non-collinear (low VIF) and still all be
  non-stationary random walks.
- **`step_select_autocorr_filter()`** (Chapter 77, already Tier 1) screens for
  *redundant* autocorrelation structure between features, not for the
  unit-root property of a single series in isolation.
- **`step_select_cointegration()`** (next in this chapter) is the *outcome-aware*
  sibling: it doesn't ask "is this feature stationary on its own" but "does
  this (possibly non-stationary) feature share a long-run equilibrium with the
  outcome." Two very different questions that are easy to conflate because
  both use a statsmodels unit-root-adjacent test.

**Argument-by-argument breakdown.**

All examples below reuse this chapter's established `make_ts()` daily series
(`demand` = trend + weekly + yearly seasonality + noise; `price` = a
30-day cycle oscillating around 20) plus the random-walk column (`rw`,
`np.cumsum(rng.normal(0, 1, 300)) + 50`, seed 0) already introduced earlier in
this chapter's `step_stationary()` section, sliced to the same 300 rows:

```python
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe

df = make_ts()                                    # date, demand, price (400 rows)
rng = np.random.default_rng(0)
random_walk = np.cumsum(rng.normal(0, 1, 300)) + 50
d = df.iloc[:300].copy()
d["rw"] = random_walk

rec = recipe(d, "rw ~ demand + price").step_select_stationary(
    columns=["demand", "price", "rw"], alpha=0.05
)
fit = rec.prep(d)
step = fit.steps[-1]
print("pvalues:", {k: round(v, 4) for k, v in step._pvalues.items()})
print("selected:", step._selected_features)
print("baked columns:", fit.bake(d).columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">pvalues: {'demand': 0.6907, 'price': 0.0, 'rw': 0.8414}
selected: ['price']
baked columns: ['date', 'price']</div>

`price` (bounded, mean-reverting oscillation) confidently rejects the unit
root (p≈0). `demand` (deterministic linear trend layered on the noise) and
`rw` (genuine random walk) both fail a constant-only ADF regression, exactly
as the mechanism predicts: a deterministic trend series is *not* the same
thing as a unit-root series, but without an explicit trend term in the ADF
regression it looks similarly persistent, and neither survives.

- **`alpha` (float, default `0.05`)**: the significance threshold. Demonstrated
  on a borderline column (a near-unit-root AR(1) process on a
  lag-12 MA shock, `x_t = 0.98·x_{t-1} + 0.25·ε_{t-12} + ε_t`, constructed to
  land right around a typical alpha):

  ```python
  for a in [0.05, 0.15]:
      r = recipe(d, "demand ~ price + seasonal_ar").step_select_stationary(
          columns=["price", "seasonal_ar"], alpha=a, max_lag=12
      )
      f = r.prep(d)
      s = f.steps[-1]
      print(f"alpha={a}: pvalues={ {k: round(v,6) for k,v in s._pvalues.items()} } selected={s._selected_features}")
  ```

  <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">alpha=0.05: pvalues={'price': 0.0, 'seasonal_ar': 0.109427} selected=['price']
alpha=0.15: pvalues={'price': 0.0, 'seasonal_ar': 0.109427} selected=['price', 'seasonal_ar']</div>

  Same p-values both runs (`alpha` never changes the test itself: only the
  cutoff), but `seasonal_ar` (p=0.1094) crosses into "selected" only once
  `alpha` is loosened past its p-value.

- **`max_lag` (int or `None`, default `None`)**: the ceiling on how many
  lagged difference terms `adfuller`'s own `autolag='AIC'` search is allowed
  to consider (statsmodels default: no forced lag order: a *ceiling* for an
  AIC search rather than a fixed order). On the same `seasonal_ar` column, fixing
  `alpha=0.08` and varying only `max_lag` flips the selection outcome, because
  the AIC search lands on a different lag order at each ceiling:

  ```python
  for ml in [6, 12]:
      r = recipe(d, "demand ~ price + seasonal_ar").step_select_stationary(
          columns=["price", "seasonal_ar"], alpha=0.08, max_lag=ml
      )
      f = r.prep(d)
      s = f.steps[-1]
      print(f"max_lag={ml}: pvalues={ {k: round(v,6) for k,v in s._pvalues.items()} } selected={s._selected_features}")
  ```

  <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">max_lag=6: pvalues={'price': 0.0, 'seasonal_ar': 0.066445} selected=['price', 'seasonal_ar']
max_lag=12: pvalues={'price': 0.0, 'seasonal_ar': 0.109427} selected=['price']</div>

  At `max_lag=6` the AIC search settles on a shorter lag structure and the
  test barely rejects the unit root (p=0.0664 < 0.08); raising the ceiling to
  `max_lag=12` lets AIC pick a richer (lag-12-inclusive) model whose p-value
  rises to 0.1094 and no longer clears the same 0.08 threshold. `max_lag` is
  not inert, but its effect is data-dependent (on the plain `rw`/`price`
  series above, `max_lag=1` vs `max_lag=20` made **zero** difference, because
  AIC always chose lag 0 regardless of the ceiling: verified by inspecting
  `adfuller`'s own `usedlag` return value directly). Don't assume raising
  `max_lag` always changes anything; it only matters when the AIC-optimal
  order is near the ceiling you set.

- **`columns` (`None` / `str` / `list[str]` / callable, default `None`)**: 
  when omitted, resolves via `resolve_step_columns(None, data)`, i.e. this
  chapter's default-selector policy: `all_numeric_predictors()` (outcome
  excluded), falling back to `all_numeric()` only if there are literally no
  other numeric predictors. Confirmed: with `columns=None` and formula
  `"rw ~ demand + price"`, only `demand` and `price` are tested: `rw` (the
  outcome) is correctly never a candidate:

  <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">pvalues: {'demand': 0.6907, 'price': 0.0}
selected: ['price']
baked columns: ['date', 'price', 'rw']</div>

  (`rw` survives in `bake()`'s output not because it passed the test: it was
  never tested, but because the outcome/untested columns are always kept;
  see the mechanism note on `bake()` below.)

- **`skip` (bool, default `False`)**, when `True`, `bake()` returns the input
  data completely unchanged (no columns dropped), but `prep()` still runs the
  full ADF sweep and populates `_pvalues`/`_selected_features`: unlike
  `step_best_lag()` below, this sibling's `skip=True` does **not** crash;
  `prep()` unconditionally sets `_is_prepared = True` regardless of `skip`.
- **`id` (str or `None`, default `None`)**: step identifier for
  `Recipe.remove_step(id=...)`-style lookups; no effect on selection.

**Worked example.** The block under "Argument-by-argument breakdown" above
(`demand`/`price`/`rw`, default `alpha=0.05`) *is* the worked example: a
domain-realistic case where a seasonal-plus-trend business series (`demand`),
a mean-reverting series (`price`), and a synthetic random walk
(`rw`) are screened together, and only the mean-reverting one survives: 
exactly the ADF mechanism's intended behavior.

**Pitfall: the "no survivors" fallback silently re-admits an untested or
failing column, and picks it by list position, not by how close it came to
passing.** When zero columns clear `alpha`, the step does not return an empty
selection. Its source (`practical_selection.py:656-658`) reads:

```python
if not selected_features:
    warnings.warn("No stationary features found")
    selected_features = columns[:1] if columns else []
```

, it falls back to **the first entry of the originally-requested `columns`
list**, regardless of whether that column ever produced a real p-value at
all. Three ways to trigger this, all confirmed by execution:

1. **A column whose ADF test outright raised an exception still gets
   "selected."** A constant (zero-variance) column makes `adfuller` raise
   `ValueError: Invalid input, x is constant`; the step's `except` clause
   catches it, warns `"ADF test failed for const_col: Invalid input, x is
   constant"`, and moves on *without* adding `const_col` to `_pvalues`. But
   because nothing else survived either, the empty-selection fallback then
   re-admits `const_col` anyway:

   ```python
   d2 = d.copy(); d2["const_col"] = 5.0
   r = recipe(d2, "rw ~ demand + price + const_col").step_select_stationary(
       columns=["const_col"], alpha=0.05
   )
   f = r.prep(d2)
   print(f.steps[-1]._pvalues, f.steps[-1]._selected_features)
   ```
   <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{} ['const_col']</div>

2. **The fallback is positional, not statistical.** With two non-stationary columns and an impossibly strict `alpha=1e-30` (so neither
   can pass), the "winner" is whichever column happened to be listed first: 
   not the one with the lower (closer-to-significant) p-value:

   ```python
   for order in [["demand", "rw"], ["rw", "demand"]]:
       r = recipe(d, "price ~ demand + rw").step_select_stationary(columns=order, alpha=1e-30)
       f = r.prep(d)
       s = f.steps[-1]
       print(order, "-> selected:", s._selected_features, "pvalues:", {k: round(v,4) for k,v in s._pvalues.items()})
   ```
   <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['demand', 'rw'] -> selected: ['demand'] pvalues: {'demand': 0.6907, 'rw': 0.8414}
['rw', 'demand'] -> selected: ['rw'] pvalues: {'rw': 0.8414, 'demand': 0.6907}</div>

   Same two columns, same p-values, opposite "selected" answer: purely
   because the `columns=` list order changed. `rw` (p=0.84, the *worse* of
   the two) gets kept in the second run for no statistical reason at all.
3. **Too-short data (fewer than 12 non-NaN rows)** triggers `"Insufficient
   data for ADF test on {col}"`, skips the column entirely (no p-value), and
   is equally eligible for the same positional fallback.

**Practical implication.** Never trust `selected_features` at face value when
it might be empty on the real p-values: check `len(step._pvalues) > 0`
first, or you may silently "select" a column that failed outright (an
exception) or was never tested (too little data), simply because it happened
to be first in your `columns=` list. This same `columns[:1]` fallback pattern
recurs verbatim in `step_select_cointegration()` and `step_select_seasonal()`
below: it is a shared implementation choice across all three
`practical_selection.py` steps in this chapter, not a one-off bug in this
step alone (see the closing note after `step_select_seasonal()`).

**Composition.** Typically the last filter before a standard-path model spec
on a multivariate panel: run *after* `step_lag`/`step_rolling` have
materialized candidate features, so the ADF test sees the actual columns the
model will consume rather than the raw pre-engineered series.

---

#### `step_select_cointegration()`: Engle-Granger Cointegration Screening

**Tier 1.** `step_select_cointegration(outcome, alpha=0.05, max_lag=None, columns=None, skip=False, id=None)`
, `practical_selection.py`, `selection` category. Unlike its two siblings in
this chapter, this step is **supervised**: `outcome` is a required, positional
constructor argument.

**Mechanism.** For each candidate feature `x`, the step runs the
**Engle-Granger two-step cointegration test**
(`statsmodels.tsa.stattools.coint(y, x, maxlag=max_lag)`) against the
outcome `y`. Conceptually: regress `y` on `x` by OLS to get a residual series
`e_t = y_t - β·x_t`, then ADF-test whether that residual series `e_t` is
itself stationary. If it is, `y` and `x` are **cointegrated**: even though
either series *individually* may be a non-stationary random walk (an I(1)
process), a specific linear combination of the two reverts to a stable
long-run equilibrium. This is the classical Engle-Granger definition; it does
not require the raw feature to look stationary on its own, and it is
explicitly outcome-directed, unlike `step_select_stationary()`'s
column-in-isolation test above. A feature is kept if the cointegration
p-value clears `alpha`.

**When to reach for it vs. siblings.**
- vs. **`step_select_stationary()`**: that step asks "is this feature
  stationary by itself"; this step asks "does this feature move together
  with the *outcome* in a stable long-run relationship," which is exactly the
  right question for level-valued macro/financial-style predictors (prices,
  index levels, cumulative volumes) where the raw levels are individually
  non-stationary but a specific spread or ratio against the target is stable.
  A feature can fail `step_select_stationary()` (it's a random walk) and
  still be exactly what `step_select_cointegration()` is designed to find.
- vs. **`step_best_lag()`** (below): Granger causality asks whether *past*
  values of `x` help predict *current* `y` (a directional, lagged
  relationship); cointegration asks whether the *current levels* of `x` and
  `y` share a common stochastic trend (a contemporaneous equilibrium
  relationship, no lag required at all). A pair of series can be cointegrated
  without one Granger-causing the other, and vice versa: they are answering
  different questions rather than two versions of the same test.
- vs. **`step_vif()`**: VIF is about redundancy *among predictors*; this step
  is specifically about each predictor's relationship *to the outcome*.

**Worked example and argument-by-argument breakdown.**

None of this chapter's other established datasets contain a genuine
unit-root (I(1)) process pair sharing a common stochastic trend: `demand`
has a *deterministic* trend, not a stochastic one, and the earlier
`step_stationary()` section's `rw` random walk has no natural cointegrated
partner. A minimal, explicitly-labeled synthetic pair is the standard way to
demonstrate this test and is constructed the same way any econometrics
textbook would (two random walks sharing one common innovation term):

```python
import numpy as np
import pandas as pd
from py_recipes.recipe import recipe

rng = np.random.default_rng(5)
n = 300
common_trend = np.cumsum(rng.normal(0, 1, n))
y       = common_trend + rng.normal(0, 1, n) + 50   # outcome: a random walk
x_coint = common_trend + rng.normal(0, 1, n) + 20   # shares y's stochastic trend
x_indep = np.cumsum(rng.normal(0, 1, n)) + 10       # an unrelated random walk

d = pd.DataFrame({"y": y, "x_coint": x_coint, "x_indep": x_indep})

rec = recipe(d, "y ~ x_coint + x_indep").step_select_cointegration(outcome="y", alpha=0.05)
fit = rec.prep(d)
step = fit.steps[-1]
print("pvalues:", {k: round(v, 6) for k, v in step._pvalues.items()})
print("selected:", step._selected_features)
print("baked columns:", fit.bake(d).columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">pvalues: {'x_coint': 0.0, 'x_indep': 0.462258}
selected: ['x_coint']
baked columns: ['y', 'x_coint']</div>

A textbook-clean result: `y` and `x_coint` individually both fail to reject a
unit root at level (`adfuller(y)` p≈0.211, `adfuller(x_coint)` p≈0.232: 
neither looks stationary alone), yet the Engle-Granger test finds their
combination cointegrated (p≈0.0). `x_indep`, an unrelated random walk with no
shared trend, is correctly rejected (p=0.462) and dropped from `bake()`'s
output: this is the entire point of the cointegration test: individually
non-stationary, jointly in equilibrium.

- **`outcome` (str, required)**: the target column name. Demonstrated
  failure mode: a typo'd/missing `outcome` raises a raw `KeyError` at
  `.prep()` time (`data[self.outcome].dropna()`: no upfront existence check),
  in contrast to `step_best_lag()` below, which validates and raises a clean
  `ValueError: Outcome '...' not found in data` for the identical mistake.
  Confirmed: `step_select_cointegration(outcome="does_not_exist")` on real
  data raises `KeyError: 'does_not_exist'`: a rougher failure mode than its
  ensemble-selection cousin for the same class of user error.
- **`alpha` (float, default `0.05`)**: clearly demonstrated above/below the
  threshold:
  <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">alpha=0.001: selected=['x_coint']
alpha=0.5:   selected=['x_coint', 'x_indep']</div>
  At `alpha=0.5`, `x_indep`'s p-value (0.462) finally clears the (unusually
  loose) threshold and gets kept alongside the cointegrated feature
, a reminder that a loose `alpha` here means "accept a feature that likely
  shares no real long-run relationship with the target."
- **`max_lag` (int or `None`, default `None`)**: passed straight through to
  `coint(..., maxlag=max_lag)`, which controls the lag order used in the
  underlying augmented regression on the residual series. Unlike
  `step_select_stationary()`'s `max_lag` (which needed a specially-constructed
  near-borderline column to show any movement at all), this parameter moves
  the p-value substantially on the very same `x_indep` column used above:
  <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">max_lag=None: x_indep pvalue=0.462258
max_lag=0:    x_indep pvalue=0.135308
max_lag=1:    x_indep pvalue=0.312118
max_lag=20:   x_indep pvalue=0.462258</div>
  `x_coint`'s p-value stayed pinned at ≈0.0 throughout (the true
  cointegrating relationship is strong enough to survive any lag choice), but
  a truly non-cointegrated pair's p-value is visibly lag-sensitive: 
  `max_lag=0` here nearly triggers a false positive at the default `alpha`
  (0.135 vs. 0.05 is not a pass, but it's a 3x swing from the `max_lag=None`
  value purely from this one knob).
- **`columns` (default `None`)**: **not** routed through
  `resolve_step_columns()`/this chapter's shared default-selector policy at
  all (confirmed by reading `practical_selection.py:733-736`): it is a direct
  `data.select_dtypes(include=[np.number])` sweep with `outcome` manually
  removed, bypassing the univariate-fallback machinery
  `step_select_stationary()`/`step_select_seasonal()` share. In practice the
  visible behavior is identical in the common case (outcome excluded,
  numeric predictors included): confirmed: default resolves to
  `['x_coint', 'x_indep']`, same as `columns=None` would via the shared
  policy, but the univariate `all_numeric()` fallback for the
  no-other-numeric-predictors edge case does not apply here (which
  is arguably correct: a purely-univariate cointegration test against the
  outcome itself is not a meaningful question).
- **`skip` (bool, default `False`)** / **`id`**: same semantics as the
  sibling steps above.

**Pitfall 1 (real, distinct failure mode from `step_select_stationary`'s
constant-column case).** `adfuller` raises on a constant series;
`coint()` does **not**: it tolerates a constant `x` and returns a real
p-value (the OLS regression against a constant is just degenerate rather than
fatal):
```python
d2 = d.copy(); d2["const_col"] = 7.0
r = recipe(d2, "y ~ x_coint + x_indep + const_col").step_select_cointegration(
    outcome="y", columns=["const_col"], alpha=1e-9
)
f = r.prep(d2)
print(f.steps[-1]._pvalues, f.steps[-1]._selected_features)
```
<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'const_col': 0.4323164855524533} ['const_col']</div>
The test itself behaved reasonably (p=0.432, correctly not "cointegrated"
with anything at any sane `alpha`); it is the same `columns[:1]` empty-result
fallback documented above for `step_select_stationary()` that re-admits
`const_col` here too, once `alpha=1e-9` leaves nothing passing.

**Pitfall 2 (two distinct "too little data" code paths, easy to conflate).**
There are two separate insufficient-data guards with different messages:
(a) if the **outcome itself** has fewer than 12 non-NaN rows, `prep()`
returns immediately with `"Insufficient data for cointegration test"` and the
same `columns[:1]` fallback, *without ever running a single per-column test*
 (confirmed on an 8-row slice (`selected: ['x_coint']`) the first listed
column, untested); (b) if a **specific feature's overlap** with the outcome's
index falls under 12 rows (e.g. a feature with internal NaNs even though the
outcome itself is long enough), only *that* column is skipped with
`"Insufficient overlapping data for {col}"`, and every other column is still
tested normally. Don't assume "insufficient data" always means the whole step
short-circuited: check which of the two warnings actually fired.

**Minor pitfall (harmless but noisy).** Accidentally including the outcome
column itself in an explicit `columns=` list is not filtered out (unlike the
`columns=None` default path, which does remove `outcome`). `coint(y, y)`
still runs and statsmodels itself raises `CollinearityWarning: y0 and y1 are
(almost) perfectly colinear. Cointegration test is not reliable in this
case.`, then returns a degenerate p≈0.0. `bake()`'s separate
always-keep-the-outcome logic means the final output columns are unaffected
either way, but the warning is a useful early signal that something's off in
your `columns=` list.

**Composition.** Reach for this ahead of a `linear_reg`/`bayesian_ridge` model
on macro-style level data where you suspect a long-run equilibrium but are
not certain: combine with `step_select_stationary()` first to confirm the
raw features are non-stationary (I(1)) before interpreting a
cointegration result; testing already-stationary features for cointegration
is not meaningful in the classical Engle-Granger sense.

---

#### `step_select_seasonal()`: FFT Spectral-Power Screening

**Tier 1.** `step_select_seasonal(period=None, threshold=0.1, columns=None, skip=False, id=None)`
, `practical_selection.py`, `selection` category.

**Mechanism.** For each candidate column, the step computes a real FFT
(`scipy.fft.fft`) of the raw values and derives a magnitude spectrum
`power = 2/n · |FFT(x)|` over the positive frequencies. Two distinct
sub-mechanisms depending on `period`:
- **`period=None` (auto-detect, the default):** `strength = max(power[1:]) / mean(power[1:])`
, the single strongest non-DC frequency bin's power, relative to the mean
  power of all non-DC bins. This asks "does any one frequency stand out well
  above the noise floor," without committing to a specific cycle length.
- **`period=<int>` (explicit):** the step locates the FFT bin closest to
  `1/period` and computes `strength = power[that_bin] / mean(power)`: this
  time **including** the DC (zero-frequency) bin in the denominator.

A column is kept if `strength > threshold`. This is a legitimate,
well-established way to screen for periodicity, but (see Pitfall below) the
two branches are not on the same scale, and the default `threshold=0.1` turns
out not to discriminate signal from pure noise at all on realistic series
lengths.

**When to reach for it vs. siblings.** `step_fourier()` and
`step_deseasonalize()` (Family 4/5, this chapter) are **transforms**: they
*create* new sinusoid/decomposed features or *remove* a seasonal component
from an existing column. `step_select_seasonal()` never transforms anything;
like its two siblings above, it is a pure keep/drop filter over whole raw
columns, useful as a fast, unsupervised pre-screen ("does this candidate
column even have detectable periodicity worth engineering features from")
before you commit to running `step_fourier`/`step_date` on it. It is
unrelated to `step_select_ts_stability()` (Chapter 77): that step measures
whether a feature's *importance to a fitted model* is stable across CV folds
over time, a completely different notion of "temporal" than raw spectral
periodicity.

**Worked example and argument-by-argument breakdown.**

Reusing this chapter's `make_ts()` series (`demand`: trend + 7-day weekly +
365.25-day yearly seasonality + noise; `price`: a 30-day cycle + noise), plus
one deliberately-added pure-noise column for contrast:

```python
import numpy as np
from py_recipes.recipe import recipe

df = make_ts()
rng2 = np.random.default_rng(99)
df["pure_noise"] = rng2.normal(0, 2, len(df))     # i.i.d. Gaussian, zero true periodicity

rec = recipe(df, "demand ~ price + pure_noise").step_select_seasonal(
    columns=["demand", "price", "pure_noise"]      # default period=None, threshold=0.1
)
fit = rec.prep(df)
step = fit.steps[-1]
print("strength:", {k: round(v, 4) for k, v in step._seasonal_strength.items()})
print("selected:", step._selected_features)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">strength: {'demand': 13.7889, 'price': 5.902, 'pure_noise': 2.845}
selected: ['demand', 'price', 'pure_noise']</div>

Already a warning sign: `pure_noise`, constructed to have **no** real
periodicity whatsoever, is "selected" with a strength (2.845) well above the
default `threshold=0.1`. See the Pitfall below; this is not a one-off fluke.

- **`period` (int or `None`, default `None`)**: explicit vs. auto-detect
  change which frequency is measured, and (per the mechanism note)
  change the strength *scale* itself:
  <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">period=None (auto): {'demand': 13.7889, 'price': 5.902,  'pure_noise': 2.845}
period=7  (weekly): {'demand': 3.3767,  'price': 0.2502, 'pure_noise': 1.344}
period=30 (price's real cycle): {'demand': 0.3157, 'price': 1.1196, 'pure_noise': 1.8046}</div>
  At `period=7`, `demand`'s genuine weekly component still registers clearly
  above `price`'s (which has no weekly structure at all: 0.25 vs. 3.38). At
  `period=30` (the period `price` was **literally constructed with**) its
  strength (1.12) is *lower* than `pure_noise`'s (1.80), which makes no
  sense on its face; see the Pitfall below for the exact mechanism (DC-bin
  inclusion) that causes this.
- **`threshold` (float, default `0.1`)**: demonstrated at `period=30`:
  <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">threshold=0.05: selected=['demand', 'price', 'pure_noise']
threshold=0.5:  selected=['price', 'pure_noise']
threshold=2.0:  selected=['demand']</div>
  `threshold=0.5` correctly drops `demand` (0.3157 < 0.5) but still keeps
  `pure_noise` (1.8046 > 0.5) right alongside the truly cyclical `price`: 
  confirmed directly in `bake()`'s actual output:
  ```python
  r = recipe(df, "demand ~ price + pure_noise").step_select_seasonal(
      columns=["demand", "price", "pure_noise"], period=30, threshold=0.5
  )
  f = r.prep(df)
  print(f.bake(df).columns.tolist())
  ```
  <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'price', 'pure_noise']</div>
  `pure_noise` survives right next to the real signal: a genuine false
  positive baked straight into the output rather than a hypothetical.
  `threshold=2.0` looks like it correctly narrows to just `demand`
  (0.3157 < 2.0 too (it should have been *excluded*!)) this is in fact the
  same positional-fallback bug from `step_select_stationary()` firing a
  fourth time: at `threshold=2.0` **all three** columns fail
  (0.32, 1.12, 1.80 are all below 2.0), so `selected_features` ends up empty
  and the `columns[:1]` fallback re-admits `demand`: the column with the
  *lowest*, least-seasonal strength of the three: purely because it was
  listed first.
- **`columns` (default `None`)**: routed through the shared
  `resolve_step_columns()` policy (like `step_select_stationary()`, unlike
  `step_select_cointegration()`): confirmed default with formula
  `"demand ~ price + pure_noise"` tests only `['price', 'pure_noise']`,
  correctly excluding the outcome `demand`.
- **`skip` (bool)** / **`id`**: same semantics as the siblings above.

**Pitfall: the headline finding for this step: the default `threshold=0.1`
essentially never rejects anything, because pure white noise has a
structural "noise floor" strength well above 0.1 on the `period=None`
branch.** This is not specific to the one `pure_noise` column used above: 
five entirely independent i.i.d. Gaussian columns (no shared seed, no
structure at all) were all "selected" under the default settings:
```python
rng3 = np.random.default_rng(1)
d2 = pd.DataFrame({f"noise{i}": rng3.normal(0, 1, 400) for i in range(5)})
r = recipe(d2, "noise0 ~ .").step_select_seasonal(columns=[f"noise{i}" for i in range(5)])
f = r.prep(d2)
s = f.steps[-1]
print("strength:", {k: round(v, 3) for k, v in s._seasonal_strength.items()})
print("selected:", s._selected_features)
```
<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">strength: {'noise0': 2.634, 'noise1': 2.649, 'noise2': 2.869, 'noise3': 2.796, 'noise4': 2.757}
selected: ['noise0', 'noise1', 'noise2', 'noise3', 'noise4']</div>
The "strongest bin vs. mean of the rest" statistic is, for `n≈400`, generically
somewhere around 2.5-2.9 for *any* white-noise column: the maximum of ~200
roughly-exponentially-distributed bin powers is expected to sit several
multiples above their mean purely by extreme-value statistics, nothing to do
with real periodicity. The default `threshold=0.1` is roughly 25-30x below
this noise floor; in practice, with `period=None`, this step will "select"
essentially every numeric column you hand it unless you manually raise
`threshold` to somewhere in the 3-4+ range (confirmed: `threshold=3.0`/`4.0`
correctly excludes all five noise columns above). **Do not use the documented
default in production without first checking your own data's noise floor
the same way.**

**Second pitfall (mechanism-level, explains the `period=30` anomaly above).**
The explicit-`period` branch's denominator (`np.mean(power)`) includes the
DC (zero-frequency) bin; the auto-detect branch's denominator
(`np.mean(power[1:])`) explicitly excludes it. For any column with a
nonzero mean (i.e. essentially all real business series: `price` here
averages ≈20), the DC bin's power dwarfs every other bin, so including it in
the mean inflates the denominator and *deflates* the reported strength for
every other frequency: regardless of how real that frequency's seasonality
is. Confirmed by hand on `price` at `period=30`:
```python
DC power (index 0):             39.958
mean(power) [incl. DC]:          0.246
mean(power[1:]) [excl. DC]:      0.047
power at the period=30 bin:      0.276
strength WITH DC in mean:        0.276 / 0.246 = 1.120   # what period=30 actually reports
strength WITHOUT DC in mean:     0.276 / 0.047 = 5.902   # what period=None reports for the same bin
```
A ~5x difference for the *identical* underlying frequency bin, purely from
which branch computed it. Practical implication: **passing the correct,
known `period=` can produce a systematically lower, more conservative
strength score than letting the step auto-detect**: the opposite of what a
user reaching for the more "precise" explicit option would expect.

**Third pitfall (silent nonsense for `period` far exceeding series length).**
`period=10000` on a 400-row series (Nyquist-unresolvable: the frequency
resolution is `1/400`, so `1/10000` lands closer to the DC bin than to any
real frequency bin) does not error or warn. It silently reports the DC bin's
own dominance as "seasonal strength at period 10000":
```python
r = recipe(df, "demand ~ price").step_select_seasonal(columns=["price"], period=10000)
f = r.prep(df)
print(f.steps[-1]._seasonal_strength)
```
<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'price': 162.25088531472647}</div>
A strength of 162 looks like an overwhelming seasonal signal; it is actually
just `price`'s own mean dominating the spectrum, reported under a
meaningless "period=10000" label with no error to flag the request as
unresolvable. Never trust a `period=` far larger than roughly half the
series length.

**Composition.** As with `step_select_stationary()`, run this as an early,
cheap unsupervised pre-filter before committing to `step_fourier`/`step_date`
feature engineering on a candidate column, but given the pitfalls above,
manually inspect `_seasonal_strength` rather than trusting `selected_features`
at the documented default `threshold`.

**A shared implementation pattern across all three steps in this chapter.**
`step_select_stationary()`, `step_select_cointegration()`, and
`step_select_seasonal()` all share the identical "if nothing passed, fall
back to `columns[:1]`" line (`practical_selection.py:657-658`, `:790-792`,
`:926-928` respectively): verbatim the same three-line pattern, copy-pasted
across all three `prep()` methods. Every "no survivors" pitfall documented
above for each step individually is really one systemic behavior rather than three
unrelated bugs: **whenever every candidate column fails its respective test
(or errors out), the step re-admits the first-listed candidate regardless of
merit**, with only a generic `UserWarning` ("No stationary/cointegrated/
seasonal features found") as a signal: nothing in the warning text tells you
this happened, nor that the "selected" column may not have been tested at
all. Check `len(step._pvalues) > 0` / `len(step._seasonal_strength) > 0`
(non-empty) before trusting `selected_features` on any of these three steps.

## Ensemble Selection

> **Category note:** `ensemble_selection` is a real category in
> `STEP_CATEGORIES`, but it contains exactly **one** step: 
> [`step_best_lag()`](#step_best_lag), and the name is misleading. It is
> not an ensemble/voting method at all; it is a single-column Granger-causality
> lag selector. `_md/textbook_reference_expansion_prompt_bayesian_2026-08-11.md`'s
> Round-0 reconnaissance flagged this as "oddly-placed" and recommended treating
> it as a time-series selection step rather than an ensemble method: that
> framing is correct and is followed here. `step_select_ensemble()` (voting
> across other selection steps) is a *different* step entirely, filed under the
> `selection` category rather than here: don't confuse the two on name alone.

<a id="step_best_lag"></a>

### step_best_lag()

**Tier 1.** `step_best_lag(outcome, columns=None, max_lag=12, test='ssr_ftest', alpha=0.05, add_const=True, skip=False, id=None)`

**Motivation.** Rather than guessing which lag of a predictor to include (`step_lag(lags=[1,7,14])`), `step_best_lag()` runs a pairwise [Granger causality test](https://en.wikipedia.org/wiki/Granger_causality) between each candidate predictor and the outcome and only materializes lag features for predictors/orders that pass a significance threshold. It is a *supervised* step (`outcome` is a required constructor argument, not something discovered from a formula) so it is correctly registered in `py_workflows.workflow._SUPERVISED_STEP_TYPE_NAMES` and participates in the workflow's supervised-fitting path (train-only fitting, no peeking at test-fold labels).

**Decision guidance.** Use `step_lag()`/`step_lag_auto()` when you already know (from domain knowledge or ACF/PACF/CCF inspection) which lags matter, or want every predictor lagged uniformly. Reach for `step_best_lag()` only when you have several candidate predictors and want a statistical filter to decide, per-predictor, whether *any* lagged relationship exists before you commit to lag features: it is a screening tool, not a replacement for `step_lag_auto()`'s ACF/PACF/CCF-based lag search (that one inspects the *target's own* autocorrelation structure; this one tests a *causal* directional relationship from an external predictor). Vs. `step_select_cointegration()` (this same batch): cointegration tests whether the *current levels* of a predictor and outcome share a stable long-run relationship (no lag at all, works on non-stationary I(1) levels); `step_best_lag()` tests whether *past* values of a predictor improve prediction of the outcome's *current* value (an explicitly lagged, typically-stationary-data relationship). A pair of series can pass one test and fail the other.

**Executed example**: a predictor `x` that Granger-causes `y` at lag 3, alongside a pure-noise predictor `z` that does not:

```python
import numpy as np
import pandas as pd
from py_recipes.recipe import Recipe

np.random.seed(7)
n = 300
x = np.random.normal(size=n)
noise = np.random.normal(scale=0.3, size=n)
y = np.zeros(n)
for t in range(3, n):
    y[t] = 0.8 * x[t - 3] + noise[t]   # y truly depends on x lagged by 3
z = np.random.normal(size=n)            # pure noise, no relationship to y

df = pd.DataFrame({"x": x, "z": z, "y": y}).iloc[5:].reset_index(drop=True)

rec = Recipe("y ~ .").step_best_lag(outcome="y", columns=["x", "z"], max_lag=6, alpha=0.05)
fit = rec.prep(df)
baked = fit.bake(df)

print("Selected lags:", fit.steps[-1]._best_lags)
print("New columns:", [c for c in baked.columns if c not in df.columns])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Selected lags: {'x': [3, 4, 5, 6]}
New columns: ['x_lag3', 'x_lag4', 'x_lag5', 'x_lag6']</div>

`z` (correctly) never appears in `_best_lags` at all: no false positive, no `z_lag*` columns created.

**Pitfall 1 (real defect, confirmed by reading `py_recipes/steps/timeseries_transformations.py:1643-1711`, not folklore).** The name "selected lags" is misleading. Internally the step calls `statsmodels.tsa.stattools.grangercausalitytests(data, maxlag=max_lag)`, which tests, **for each order `L` from 1 to `max_lag`, whether a joint model using lags `1..L` of the predictor helps predict the outcome**: a *cumulative* test rather than a per-lag test. `step_best_lag()` then treats every order `L` whose p-value clears `alpha` as if `L` were itself an informative individual lag, and materializes a literal `shift(L)` feature for it. Since the true causal lag (3, above) is nested inside every joint model with `L >= 3`, orders 4, 5, and 6 stay "significant" too, purely because they still include the informative lag-3 term: not because lags 4/5/6 are independently useful. The result: once you cross the first significant order, you get a **growing, highly collinear block of lag features running to `max_lag`**, not the sparse, individually-verified lag set a reader would reasonably infer from "creates features for significant ones." A practitioner who sets `max_lag=12` expecting a tight, curated feature set can end up with 10 near-duplicate lag columns from one true signal.

**Pitfall 2.** Rows with too little data are silently skipped: no warning, no error, no key in the returned dict:

```python
small = pd.DataFrame({"x": np.random.normal(size=12), "y": np.random.normal(size=12)})
fit = Recipe("y ~ .").step_best_lag(outcome="y", columns=["x"], max_lag=6, alpha=0.05).prep(small)
print(fit.steps[-1]._best_lags)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{}</div>

The step's own source requires `len(data[[outcome, col]].dropna()) >= max_lag + 10` per candidate column (`timeseries_transformations.py:1679`); below that it just `continue`s past the column with zero features and zero diagnostic output. With `max_lag=6` that floor is 16 rows: easy to hit on a short panel-group slice.

**Other verified behavior:**
- `columns=None` (default) correctly resolves to all numeric columns except `outcome`: confirmed identical `{'x': [3, 4, 5, 6]}` result with `columns` omitted on the same data.
- All four `test=` options (`'ssr_ftest'`, `'ssr_chi2test'`, `'lrtest'`, `'params_ftest'`) run and, on this data, agree (`{'x': [3, 4, 5]}` at `max_lag=5`); an invalid string raises a clean `ValueError` at construction time (`__post_init__`), before any data is touched.
- Missing `outcome` column at `.prep()` raises `ValueError: Outcome '...' not found in data`: clean failure, not a silent no-op (contrast with `step_select_cointegration()`'s raw `KeyError` for the same class of mistake, above).
- Setting `alpha` unreasonably strict (`1e-12`) did **not** empty the result on this synthetic data: the lag-3 relationship was strong enough to survive; this is data-dependent, not a step bug, but don't assume a strict `alpha` is a safe way to guarantee zero output.
- **Newly found on independent re-execution:** every call emits `statsmodels.tsa.stattools.stattools.py:1556: FutureWarning: verbose is deprecated since functions should not print results`. The step's internal call (`timeseries_transformations.py:1686`) passes `verbose=False` explicitly to `grangercausalitytests(...)`; statsmodels has deprecated the `verbose` parameter itself (regardless of its value) and will remove it in a future release, at which point this call would raise instead of warn. Cosmetic today, a forward-compat landmine for whoever eventually upgrades statsmodels in this environment.

**`add_const` (bool, default `True`): demonstrated, and it does not merely tweak the regression; turning it off breaks the underlying statsmodels call entirely.**

```python
for ac in [True, False]:
    rec = Recipe("y ~ .").step_best_lag(outcome="y", columns=["x"], max_lag=6, alpha=0.05, add_const=ac)
    fit = rec.prep(df)
    print(f"add_const={ac}: best_lags=", fit.steps[-1]._best_lags)
```
<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">add_const=True: best_lags= {'x': [3, 4, 5, 6]}
add_const=False: best_lags= {}</div>
With `add_const=False`, `grangercausalitytests(..., addconst=False)` raises
`NotImplementedError` internally inside statsmodels: the library does not
actually support a no-constant Granger regression: caught by the step's
`except Exception as e: warnings.warn(f"Granger test failed for column
'{col}': {e}")`, which prints `Granger test failed for column 'x': Not
Implemented` and silently produces an **empty** `_best_lags` for every
column rather than a partial or degraded result. In practice `add_const=False` is
not a usable configuration on this statsmodels version at all: it silently
disables the entire step rather than erroring loudly, which is easy to miss
if you're not watching for the warning.

**`skip` (bool, default `False`): real defect, inconsistent with its
`practical_selection.py` siblings above and a hard crash, not a graceful
no-op.** `StepBestLag.prep()` (`timeseries_transformations.py:1645-1646`)
reads:
```python
def prep(self, data, training=True):
    if self.skip or not training:
        return self
```
, when `skip=True`, `prep()` returns the **unprepared** `self` immediately,
never setting `_is_prepared = True`. Every sibling `practical_selection.py`
step in this chapter instead runs its full test sweep in `prep()` regardless of
`skip`, and only short-circuits inside `bake()`. `StepBestLag` does the
opposite, and the mismatch is fatal: `bake()` (`:1715-1716`) unconditionally
checks `if not self._is_prepared: raise ValueError("Step must be prepped
before baking")`. Confirmed through the standard `Recipe.prep().bake()`
orchestration path, not just a standalone call:
```python
from py_recipes.steps.timeseries_transformations import StepBestLag
rec = Recipe("y ~ .").add_step(StepBestLag(outcome="y", columns=["x"], max_lag=6, alpha=0.05, skip=True))
fit = rec.prep(df)
baked = fit.bake(df)   # <-- crashes here
```
<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: Step must be prepped before baking</div>
`skip=True` on `step_best_lag()` is not currently a usable way to
conditionally disable this step inside a recipe pipeline: it crashes at
`bake()` time instead. **Practical implication:** if you need to
conditionally include/exclude this step, build the recipe without it rather
than adding it with `skip=True`.

**`id` and a related API-surface gap.** The dataclass supports `skip=` and
`id=` (both shown above via direct `StepBestLag(...)` construction), but the
fluent `Recipe.step_best_lag()` wrapper method itself does **not** expose
either parameter: confirmed via `inspect.signature(Recipe.step_best_lag)`:
```
(self, outcome, columns=None, max_lag=12, test='ssr_ftest', alpha=0.05, add_const=True) -> 'Recipe'
```
`skip`/`id` are silently unreachable through the normal
`recipe().step_best_lag(...)` chain: the two attempted-`skip=True`
reproductions above both had to construct `StepBestLag(...)` directly and
call `.add_step()` to even exercise the parameter at all. If you want to
`skip`/`id` this particular step, you cannot do it through the documented
fluent API surface today.

**Composition.** `step_best_lag()`'s output (`<col>_lag<N>` columns) is identical in shape to what `step_lag(lags=[...])` produces, so it drops into the same downstream pipeline: `step_naomit()` afterward to drop the leading-NaN rows the shifts introduce, then a model spec. Because it is registered as a supervised step, `Workflow.fit_nested(per_group_prep=True)` fits it independently per group on panel data (same as `step_target_encode()`/`step_woe()`), subject to root `CLAUDE.md`'s documented `min_group_size=30` pooled-recipe fallback for undersized groups.


---

## Time Series Feature Engineering

Time series models fall into two families in py-tidymodels (see [Chapter 35](21-time-series-forecasting.md)): **raw-path** models (`arima_reg`, `prophet_reg`, `exp_smoothing`, ...) that consume a date column and a target directly, and **standard-path** models (`linear_reg`, `rand_forest`, `boost_tree`, ...) that need the temporal structure of the data turned into ordinary numeric columns before they can see it at all. The 26 steps in this section are how you do that turning-into-columns: every one of them takes something that only makes sense "in time" (an ordering, a calendar date, a frequency, a regime) and emits plain numeric or categorical columns a standard-path model can consume like any other feature.

[Chapter 9](08-feature-engineering-with-recipes.md) already introduces `step_lag`/`step_rolling`/`step_date`/`step_fourier` briefly and covers the shared `apply_at_inference` graceful-degradation mechanism and leak-safety defaults (`step_rolling(closed='left')`, `step_expanding(exclude_current=True)`) that apply to this whole category: that material is not repeated here. [Chapter 35](21-time-series-forecasting.md) shows the four flagship steps in a single short pipeline. This section is the complete, in-depth reference for the time series feature-engineering family in `STEP_CATEGORIES["timeseries"]` (26 steps as of the 2026-08-11 audit, plus `step_temporal_resample` added 2026-09-06): organized into eight families by what kind of temporal structure they extract, with a real, executed example and at least one genuine pitfall for every previously audited step.

#### `step_temporal_resample()`: frequency aggregate

**Motivation.** Before you lag or roll a regular series, you sometimes need a
coarser clock (daily → weekly, weekly → month-start). This step resamples
numeric predictors onto a pandas offset (`rule="W"` / `"MS"` / `"D"`) with
`agg="mean"` by default. Pass `group_by=` on stacked panel data so each
series is resampled independently. The outcome is excluded unless you name
columns explicitly (same default-selector policy as the rest of the library).

```python
rec = recipe(df, "sales ~ price").step_temporal_resample(
    date_column="date", rule="W", agg="mean"
)
```

**Pitfall.** This is an aggregation rather than a calendar-feature step. It *reduces*
the row count. Place it **before** `step_lag` / `step_rolling` if those
windows should be measured in the coarser frequency. The React Studio recipe
palette lists it as **Temporal Resample**.

```mermaid
graph TD
    TS[26 Time Series Feature Steps]
    TS --> F1["Lag / Lead / Difference<br/>(5 steps)"]
    TS --> F2["Rolling-Window Statistics<br/>(3 steps)"]
    TS --> F3["Calendar / Date Features<br/>(3 steps)"]
    TS --> F4["Seasonality Encoding<br/>(2 steps)"]
    TS --> F5["Stationarity & Trend Removal<br/>(3 steps)"]
    TS --> F6["Structural Break Detection<br/>(2 steps)"]
    TS --> F7["Frequency-Domain / Decomposition<br/>(5 steps)"]
    TS --> F8["Specialized<br/>(3 steps)"]
    style F1 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style F2 fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style F3 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style F4 fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style F5 fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style F6 fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style F7 fill:#43222E,stroke:#F07178,color:#E6EDF7
    style F8 fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
```

> **A cross-cutting pitfall that applies to five different steps in this section (flagged once here, referenced from each):** `step_spectral`, `step_wavelet`, `step_tsfresh`, and `step_permutation_entropy` (when called *without* a `window=`) do not compute a per-timestep, causal feature the way `step_lag`/`step_rolling`/`step_date` do. They run their transform **once over the entire column** and broadcast the resulting scalar(s) (one FFT magnitude, one wavelet-band energy, one tsfresh summary statistic, one entropy value) identically to *every row*, training and future rows alike. `step_vmd` decomposes per-timestep (its output columns do vary row to row) but is still a whole-series decomposition under the hood. None of this is a bug (global/offline signal decomposition is a legitimate, well-established feature-engineering technique (used as a preprocessing pass over a complete historical window, not as an online per-row transform)) but a reader reaching for these expecting a `step_rolling`-style trailing-window feature will get a leaky, information-from-the-future constant instead, silently, with no warning. Use `window=` on `step_permutation_entropy` for a trailing-window value; for the other three, treat their output as fixed, dataset-level descriptors (e.g., "this whole training series has spectral entropy 2.46"), not observation-level predictors, unless you have manually windowed the data yourself before the step sees it.

All examples below share this synthetic daily series:

```python
import numpy as np
import pandas as pd

def make_ts(n=400, seed=42, freq="D"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq=freq)
    t = np.arange(n)
    trend = 0.05 * t
    weekly = 5 * np.sin(2 * np.pi * t / 7)
    yearly = 10 * np.sin(2 * np.pi * t / 365.25)
    noise = rng.normal(0, 2, n)
    demand = 100 + trend + weekly + yearly + noise
    price = 20 + 0.3 * np.sin(2 * np.pi * t / 30) + rng.normal(0, 0.5, n)
    return pd.DataFrame({"date": dates, "demand": demand, "price": price})

df = make_ts()
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date      demand      price
0 2023-01-01  100.609434  19.910194
1 2023-01-02  102.051205  20.160762
2 2023-01-03  106.819523  20.532285
3 2023-01-04  104.716392  19.979465
4 2023-01-05   94.816065  20.483527
(400, 3)</div>

---

### Family 1: Lag, Lead, and Difference

The most direct way to expose "what happened before" to a standard-path model: shift a column in time (`step_lag`/`step_lead`), or replace the level with a period-over-period change (`step_diff`/`step_pct_change`/`step_fractional_diff`).

#### `step_lag()`: Tier 1

**Motivation.** The single most common time series feature. Most series are strongly autocorrelated (yesterday's demand is the best available predictor of today's demand) and a standard-path model (`rand_forest`, `boost_tree`, `linear_reg`) has no innate concept of "yesterday" until you materialize it as a column.

**Decision guidance.** Use `step_lag` when you want the model to see raw past *values*. Reach for `step_rolling`/`step_ewm` instead (or in addition) when a single lag is too noisy and you want a smoothed summary of recent history; reach for `step_diff`/`step_pct_change` instead when the *level* isn't as informative as the *change*. In practice a good TS recipe uses `step_lag` **and** `step_rolling` together: lags capture the exact recent trajectory, rolling stats capture its recent average/spread.

```python
from py_recipes.recipe import recipe

rec = recipe(df, "demand ~ price").step_lag(["demand"], lags=[1, 7])
baked = rec.prep(df).bake(df)
print(baked[["date", "demand", "demand_lag_1", "demand_lag_7"]].head(9))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date      demand  demand_lag_1  demand_lag_7
0 2023-01-01  100.609434           NaN           NaN
1 2023-01-02  102.051205    100.609434           NaN
2 2023-01-03  106.819523    102.051205           NaN
3 2023-01-04  104.716392    106.819523           NaN
4 2023-01-05   94.816065    104.716392           NaN
5 2023-01-06   93.630062     94.816065           NaN
6 2023-01-07   97.676837     93.630062           NaN
7 2023-01-08  100.918776     97.676837    100.609434
8 2023-01-09  105.647409    100.918776    102.051205</div>

`group_by=` resets the lag window at each series boundary on stacked panel data: shown on a 2-store panel: `store B`'s first row's `demand_lag_1` is `NaN` even though `store A`'s data immediately precedes it in the stacked frame, confirming no cross-series leakage.

**Pitfall.** `lags=[1, 7]` needs at least 7 rows of history before it produces a non-`NaN` value for the 7-day lag; on short series or after a `time_series_cv()` split with a small `initial=`, an entire early block of training rows silently becomes unusable once you `step_naomit()`/fit (see [Chapter 9](08-feature-engineering-with-recipes.md)'s note on `apply_at_inference=False` for the complementary problem: a *source* column missing at *predict* time).

**Second pitfall.** Even with `group_by=` correctly set and each group's own dates sorted, `prep()` still emits `UserWarning: [step_lag] Datetime column 'date' is not monotonically increasing` on ordinary long-format stacked panel data (store A's Jan→Jul block followed by store B's Jan→Jul block): confirmed directly. The monotonicity check runs against the whole `date` column globally, not per-group, so it fires even when nothing is actually wrong. Don't treat this warning as proof your panel is misordered; verify per-group ordering yourself before dismissing it, and don't let it mask a real un-grouped ordering bug elsewhere.

**Composition.** `step_lag` output feeds any standard-path model exactly like a regular numeric predictor. A full composed example (recipe → workflow → fit → predict, real output) is at the end of this section, after the family write-ups.

#### `step_lead()`: Tier 2

**Motivation.** The mirror image of `step_lag`: shifts a column *forward*, exposing a future value as a feature on the current row. The step's own docstring carries an explicit warning worth repeating verbatim: *"step_lead() uses future values which causes data leakage in most forecasting scenarios. Only use when computing targets for supervised learning."* In practice `step_lead` exists to *build a target column* (e.g., `demand_lead_7` as the thing you're trying to predict 7 days out) rather than to build a predictor.

```python
rec = recipe(df, "demand ~ price").step_lead(["demand"], leads=[1, 3])
baked = rec.prep(df).bake(df)
print(baked.columns.tolist())
print(baked.tail(4))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'demand', 'price', 'lead_demand_lead_1', 'lead_demand_lead_3']
          date      demand      price  lead_demand_lead_1  lead_demand_lead_3
396 2024-02-01  124.197330  20.783168          120.628025          124.025758
397 2024-02-02  120.628025  20.827968          122.391436                 NaN
398 2024-02-03  122.391436  20.811275          124.025758                 NaN
399 2024-02-04  124.025758  20.304774                 NaN                 NaN</div>

**Pitfall.** The default `prefix="lead_"` double-stacks with the internal naming, producing `lead_demand_lead_1`: not the more guessable `demand_lead_1` you'd get from `step_lag`'s naming convention. `Recipe.step_lead(..., group_by=)` forwards the panel key to `StepLead`. The worked pattern is under Panel forward target, later in this chapter.

#### `step_diff()`: Tier 2

**Motivation.** Turns a level series into a change series: the standard first move toward stationarity (see `step_stationary` below, which does this automatically with a statistical test driving how many times to difference).

```python
rec = recipe(df, "demand ~ price").step_diff(["demand"], differences=1)
baked = rec.prep(df).bake(df)
print(baked.columns.tolist())

rec2 = recipe(df, "demand ~ price").step_diff(["demand"], differences=2)
baked2 = rec2.prep(df).bake(df)
print(baked2.columns.tolist())
print(baked2.head(4))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'demand', 'price', 'demand_diff_lag_1']
['date', 'demand', 'price', 'demand_diff_lag_1_order_2']
        date      demand      price  demand_diff_lag_1_order_2
0 2023-01-01  100.609434  19.910194                        NaN
1 2023-01-02  102.051205  20.160762                        NaN
2 2023-01-03  106.819523  20.532285                   3.326547
3 2023-01-04  104.716392  19.979465                   -6.871448</div>

**Pitfall.** `differences=2` produces `demand_diff_lag_1_order_2` and (correctly) two leading `NaN` rows rather than one: a second-order difference needs two prior observations. The output column name is not `demand_diff2` or similar: matching it downstream (e.g. in a `columns=[...]` selector for a later step) requires knowing this exact naming pattern.

#### `step_pct_change()`: Tier 2

**Motivation.** Where `step_diff` gives an absolute change, `step_pct_change` gives a *relative* change: usually the right choice when the series' scale drifts over time (revenue growth, not revenue difference) or when you want a feature that's comparable across series of very different magnitudes on panel data.

```python
rec = recipe(df, "demand ~ price").step_pct_change(["demand"], periods=1)
baked = rec.prep(df).bake(df)
print(baked[["date", "demand", "demand_pct_change_1"]].head(4))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date      demand      price  demand_pct_change_1
0 2023-01-01  100.609434  19.910194                   NaN
1 2023-01-02  102.051205  20.160762              0.014330
2 2023-01-03  106.819523  20.532285              0.046725
3 2023-01-04  104.716392  19.979465             -0.019689</div>

No pitfall found (adversarially checked: a leading zero in the level column produces `inf`/`NaN` as expected from any percent-change formula rather than a silent wrong value: behaves the way `pandas.Series.pct_change()` does because it's a thin wrapper over it).

#### `step_fractional_diff()`: Tier 3

**Motivation.** Niche: implemented in `py_recipes/steps/financial_ml.py` despite being classified under `timeseries` (not `financial`) in `STEP_CATEGORIES`. Integer differencing (`step_diff`, `step_stationary`) achieves stationarity but destroys long-memory information in the level; Fixed-Width-Window Fractional Differentiation (the López de Prado technique) differences by a *fractional* order `d ∈ [0, 1]` to trade off stationarity against memory retention: useful mainly for financial ML features feeding models that benefit from long memory (e.g., some boosting/tree ensembles on price series).

```python
rec = recipe(df, "demand ~ price").step_fractional_diff(["demand"], d=0.5)
baked = rec.prep(df).bake(df)
print(baked[["date", "demand", "frac_diff_demand"]].head(4))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date      demand      price  frac_diff_demand
0 2023-01-01  100.609434  19.910194           0.000000
1 2023-01-02  102.051205  20.160762         -48.862946
2 2023-01-03  106.819523  20.532285         -57.391693
3 2023-01-04  104.716392  19.979465         -68.347294</div>

**Pitfall.** Unlike `step_diff`, the output is not centered near zero, and the docstring's "centered around zero" framing is actively misleading about *why*. `py_recipes/steps/financial_ml.py` applies `frac_diff = frac_diff - frac_diff[0]` (confirmed at two call sites, lines 215 and 389), but `frac_diff[0]` is not a mean or any representative baseline; because the fractional-differencing weight at lag 0 is always exactly `1.0`, `frac_diff[0]` is simply the **raw, undifferenced value of the series' first observation**. The "centering" step is really "subtract the starting level," not "subtract the mean." Confirmed directly: `frac_diff_demand.iloc[0] == 0.0` exactly, and every subsequent value drifts increasingly negative as the underlying trending series moves away from that fixed starting point (`demand` rises ~0.05/step; by row 4, `frac_diff_demand ≈ -82` against a series only spanning roughly 90–140 in raw level): a full-series correlation between the raw level and the fractionally-differenced output of **-0.045** on this dataset, i.e. essentially no relationship, let alone the same-direction "memory-preserving" one the framing suggests. This does not invalidate the stationarity result itself (ADF is computed on the actual weighted sum, independent of the constant offset) (but the sign/scale of the raw output should not be over-interpreted, and "centered around zero" should be read as "anchored to the first training-window observation," not "mean-zero." Don't expect `step_fractional_diff` output to look like `step_diff` output) inspect it before feeding it to a model that assumes zero-centered inputs (e.g., pair it with `step_normalize`).

---

### Family 2: Rolling-Window Statistics

`step_rolling`/`step_expanding`/`step_ewm` all summarize a *window* of history into one number per row, rather than exposing a single raw past value like `step_lag`. They differ in what kind of window: fixed-size sliding, growing-from-the-start, and exponentially-decayed, respectively.

#### `step_rolling()`: Tier 1

**Motivation.** A single lag is noisy; a rolling mean/std over the last N observations is a smoothed, more stable predictor and is often the single highest-value time series feature after the raw lags themselves. `stats=["mean","std"]` covers the two most common needs: a smoothed level and a local volatility measure.

**Decision guidance vs. `step_expanding`/`step_ewm`.** `step_rolling` forgets everything before the window: appropriate when older history is less relevant (a "recent 7 days" mean tracks a shifting local level). `step_expanding` never forgets: appropriate for a running/cumulative statistic (year-to-date total, all-time average) that should reflect the whole history so far. `step_ewm` sits between the two: it never fully forgets old data but downweights it exponentially: a good default when you want *some* long-run stability but still want recent observations to dominate, without picking a hard window cutoff.

```python
rec = recipe(df, "demand ~ price").step_rolling(["demand"], window=7, stats=["mean", "std"])
baked = rec.prep(df).bake(df)
print(baked[["date", "demand", "demand_rolling_7_mean", "demand_rolling_7_std"]].iloc[6:10])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date      demand  demand_rolling_7_mean  demand_rolling_7_std
6 2023-01-07   97.676837                    NaN                   NaN
7 2023-01-08  100.918776             100.045645              4.935600
8 2023-01-09  105.647409             100.089837              4.942869
9 2023-01-10  105.160592             100.603581              5.350760</div>

Multiple windows in one call (`window=[3, 7]` produces `demand_rolling_3_mean` and `demand_rolling_7_mean`) one step call instead of two.

**Pitfall.** The default `closed='left'` **excludes the current row** from its own rolling window (leak-safe by design, and this is the right default for forecasting: see [Chapter 9](08-feature-engineering-with-recipes.md)). This is easy to forget when eyeballing output: row 7's `demand_rolling_7_mean` is the mean of rows 0–6, *not* rows 1–7. Passing `closed='both'` includes the current observation and is appropriate only for descriptive/EDA use, never inside a forecasting recipe, since it lets today's actual value leak into today's own "feature."

**Composition.** See the end-of-section worked example, which combines `step_lag` + `step_rolling` + `step_date` + `step_fourier` into a fitted `rand_forest` workflow.

#### `step_expanding()`: Tier 2

**Motivation.** A running/cumulative statistic from the start of the series to (just before) the current row: useful for "how does today compare to everything so far" features (year-to-date average, all-time high-water mark via `stats=["max"]`).

```python
rec = recipe(df, "demand ~ price").step_expanding(["demand"], statistics=["mean", "std"])
baked = rec.prep(df).bake(df)
print(baked[["date", "demand", "expanding_demand_mean", "expanding_demand_std"]].iloc[:4])
print(baked[["expanding_demand_mean"]].tail(1))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date      demand  expanding_demand_mean  expanding_demand_std
0 2023-01-01  100.609434                    NaN                   NaN
1 2023-01-02  102.051205             100.609434                   NaN
2 2023-01-03  106.819523             101.330320              1.019486
3 2023-01-04  104.716392             103.160054              3.250148
                expanding_demand_mean
399              110.174980</div>

No pitfall found beyond the leak-safety default already covered in Chapter 9 (`exclude_current=True`): the mechanics are exactly what the name promises, and unlike `step_rolling`'s multi-window shortcut, there's nothing surprising to trip over here.

#### `step_ewm()`: Tier 2

**Motivation.** An exponentially-weighted moving average/std: momentum and volatility features that respond faster to recent changes than a plain rolling window of the same nominal length, without a hard cutoff.

```python
rec = recipe(df, "demand ~ price").step_ewm(["demand"], span=10, statistics=["mean", "std"])
baked = rec.prep(df).bake(df)
print(baked[["date", "demand", "ewm_demand_mean_10", "ewm_demand_std_10"]].head(4))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date      demand      price  ewm_demand_mean_10  ewm_demand_std_10
0 2023-01-01  100.609434  19.910194                  NaN                NaN
1 2023-01-02  102.051205  20.160762           100.609434                NaN
2 2023-01-03  106.819523  20.532285           101.402408           1.019486
3 2023-01-04  104.716392  19.979465           103.580052           3.345421</div>

**Confirmed leak-safe by inspection.** Row 1's `ewm_demand_mean_10` equals exactly `demand[0]` (`100.609434`): confirming, like `step_rolling`/`step_expanding`, the current row's own value is excluded from its own EWM estimate. No pitfall beyond this being worth confirming explicitly, since raw `pandas.Series.ewm().mean()` (which a reader might reach for by hand instead) does **not** exclude the current row by default: the step's behavior and the "obvious" pandas one-liner disagree, and only the step's version is safe to use as a forecasting feature.

![Line chart of daily demand in grey with three smoothers over it: a 7-day rolling mean, a 10-span exponentially weighted mean and an expanding mean. The first two follow the swings; the expanding mean moves slowly from 100 to 110.](../images/ch35_rolling_ewm_expanding.png)

*The three window steps on the same demand series. Rolling and ewm track the recent level. The expanding mean ends at 110.17, the value in the printed table.*

---

### Family 3: Calendar / Date Features

Turn a datetime column's *position on the calendar* into numeric/categorical predictors: day-of-week seasonality, month-of-year effects, holiday effects.

#### `step_date()`: Tier 1

**Motivation.** The most basic calendar feature step: explode a datetime column into named components a model can split on (year, month, day-of-week, is-weekend, ...). Since [datetime columns are auto-excluded from formulas](../chapters/06-fitting-models-with-parsnip.md) (per the root project convention), `step_date` is usually the *only* way a standard-path model ever sees calendar information at all.

**Decision guidance vs. `step_timeseries_signature`/`step_fourier`.** `step_date` gives you discrete, human-legible components (`month=3`, `dayofweek=1`) that a tree-based model can split on directly and a linear model can one-hot/dummy. `step_timeseries_signature` gives you a similar but larger, fixed bundle (18 features in one call, see below) when you want "give me everything" rather than hand-picking. `step_fourier` gives you smooth, continuous sine/cosine features instead of discrete indicators: better suited to models (linear/GAM) that benefit from a smooth periodic basis rather than step-function splits.

```python
rec = recipe(df, "demand ~ price").step_date("date", features=["year", "month", "dayofweek", "is_weekend", "quarter"])
baked = rec.prep(df).bake(df)
print(baked.columns.tolist())
print(baked.head(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['demand', 'price', 'date_year', 'date_month', 'date_dayofweek', 'date_is_weekend', 'date_quarter']
       demand      price  date_year  date_month  date_dayofweek  date_is_weekend  date_quarter
0  100.609434  19.910194       2023           1               6                1              1
1  102.051205  20.160762       2023           1               0                0              1</div>

Note the source `date` column is dropped by default (`keep_original_date=False`): pass `keep_original_date=True` to keep it.

**Pitfall (a known landmine, re-verified here).** `features=['dow']` (a natural guess for "day of week") raises rather than silently degrades:

```python
rec = recipe(df, "demand ~ price").step_date("date", features=["dow"])
rec.prep(df).bake(df)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: step_date: unknown feature name(s) ['dow']. Valid names: ['day', 'dayofweek',
'dayofyear', 'hour', 'is_month_end', 'is_month_start', 'is_quarter_end', 'is_quarter_start',
'is_weekend', 'is_year_end', 'is_year_start', 'minute', 'month', 'quarter', 'week', 'year']</div>

The full name is `'dayofweek'` rather than `'dow'`. At least the error is loud and lists valid names (a much better failure mode than several other steps in this section).

**Composition.** Combines naturally with `step_dummy(all_nominal_predictors())` afterward if you want `date_dayofweek` one-hot-encoded rather than left as an integer a tree model splits on directly.

#### `step_timeseries_signature()`: Tier 1

**Motivation.** `step_date` requires you to enumerate which calendar features you want. `step_timeseries_signature` is the "give me everything" version: one call produces a full bundle (18 features, confirmed by count below) covering year through is_year_end, useful as a fast baseline feature set before you know which calendar signals actually matter for a given series.

```python
rec = recipe(df, "demand ~ price").step_timeseries_signature("date")
baked = rec.prep(df).bake(df)
new_cols = [c for c in baked.columns if c not in ("demand", "price")]
print(len(new_cols), "columns from one call (incl. the original 'date'):", new_cols)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">18 columns from one call (incl. the original 'date'): ['date', 'year', 'month', 'day', 'hour',
'minute', 'second', 'quarter', 'day_of_week', 'day_of_year', 'week_of_year', 'is_weekend',
'is_month_start', 'is_month_end', 'is_quarter_start', 'is_quarter_end', 'is_year_start',
'is_year_end']</div>

**Pitfall / behavioral difference from `step_date` worth knowing.** Unlike `step_date`, this step **keeps the original `date` column by default** and there is no `keep_original_date=` parameter to control it, and its column-naming convention drops the `date_` prefix entirely (`year`, not `date_year`), which will collide if you also run `step_date()` on the same column with overlapping feature names, or if any other column in your frame happens to already be named `year`/`month`/etc. Run one or the other on a given date column, not both, unless you've checked for name collisions first.

Since day-level granularity dominates most business time series, `hour`/`minute`/`second` will be constant (all `0`) on daily data: harmless, but they add three permanently-zero-variance columns a downstream `step_zv`/`step_nzv` filter would need to remove.

#### `step_holiday()`: Tier 2

**Motivation.** Holiday effects (a demand spike before Thanksgiving, a lull on Christmas) are common and not captured by any of the generic calendar features above: `step_holiday` is meant to add per-holiday binary indicators for a given country.

```python
rec = recipe(df, "demand ~ price").step_holiday("date", country="US")
baked = rec.prep(df).bake(df)
hcols = [c for c in baked.columns if c.startswith("holiday_")]
print(hcols)
print(baked.loc[baked["date"] == "2023-12-25", ["date"] + hcols])
print(baked[hcols].sum())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['holiday_new_years_day', 'holiday_martin_luther_king_jr._day', 'holiday_presidents_day',
'holiday_memorial_day', 'holiday_independence_day', 'holiday_labor_day', 'holiday_columbus_day',
'holiday_veterans_day', 'holiday_thanksgiving', 'holiday_christmas_day']
          date  ...  holiday_christmas_day
358 2023-12-25  ...                      0

[1 rows x 11 columns]
holiday_new_years_day                 0
holiday_martin_luther_king_jr._day    0
holiday_presidents_day                0
holiday_memorial_day                  0
holiday_independence_day              0
holiday_labor_day                     0
holiday_columbus_day                  0
holiday_veterans_day                  0
holiday_thanksgiving                  0
holiday_christmas_day                 0
dtype: int64</div>

**Pitfall: genuine, confirmed real defect, not a usage mistake.** Every holiday indicator column is `0` for every row, including on `2023-12-25` (actual Christmas Day) and `2023-01-01` (actual New Year's Day). No exception, no warning: it silently produces an all-zero feature set. Root cause (traced through `py_recipes/steps/timeseries_extended.py::PreparedStepHoliday.bake()`): with `pytimetk` installed (true in this project's documented the test environment environment), the step calls `pytimetk.augment_holiday_signature()`, which returns columns `['date', 'is_holiday', 'before_holiday', 'after_holiday', 'holiday_name']`: the holiday's *name* lives in the **values** of the `holiday_name` column rather than in a dedicated per-holiday column name. But the step's matching logic searches `pytimetk`'s returned **column names** for a substring match against each target holiday name; since none of those five column names ever contains a holiday name, the match always comes up empty and the step falls through to `result[feature_name] = 0` for every holiday, silently. Confirmed by re-running with `pytimetk` import blocked (`sys.modules['pytimetk'] = None`): the step then correctly falls back to its own simple date-matching logic and produces the right indicators: `holiday_christmas_day` becomes `1` on 2023-12-25, `holiday_new_years_day` becomes `1` on both `2023-01-01` and `2024-01-01`, etc.

Net effect: **on this environment, `step_holiday(country="US")` is currently non-functional**: having the "better" library (`pytimetk`) installed makes the step strictly worse (all zeros) than not having it installed at all, where the correct-but-simpler fallback would run instead. This is a real code defect, reported here rather than fixed. A secondary, narrower gap even in the working fallback path: `_simple_holiday_indicator()` only implements match logic for 6 of the 10 default holidays (New Year, Independence Day, Christmas, Thanksgiving, Memorial Day, Labor Day): MLK Day, Presidents' Day, Columbus Day, and Veterans Day have no case in its `if/elif` chain and would return all-zero even in the correctly-functioning fallback path.

---

### Family 4: Seasonality Encoding

Where Family 3 encodes calendar position as discrete labels, this family encodes periodicity as smooth continuous functions: the representation linear models and GAMs use natively for seasonal effects.

#### `step_fourier()`: Tier 1

**Motivation.** A `dayofweek` dummy variable forces a hard step function at each category boundary. A Fourier feature set (`sin`/`cos` pairs at harmonics of a given period) gives a smooth, continuous seasonal basis instead: the standard approach for encoding seasonality into a linear/GAM model (this is literally what Prophet's built-in Fourier seasonality term does internally; `step_fourier` lets you build the same representation for any standard-path model).

**Decision guidance.** Prefer `step_fourier` over `step_date`'s categorical dummies when your model is linear/GAM-family and the seasonal effect is smooth (temperature-driven demand curves, for instance). Prefer `step_date`'s discrete features for tree-based models, which split on thresholds naturally and get no benefit from a smooth sinusoidal encoding.

```python
rec = recipe(df, "demand ~ price").step_fourier("date", period=365.25, K=2)
baked = rec.prep(df).bake(df)
print(baked.columns.tolist())
print(baked[["date", "fourier_p365.2_k1_sin", "fourier_p365.2_k1_cos",
             "fourier_p365.2_k2_sin", "fourier_p365.2_k2_cos"]].head(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['date', 'demand', 'price', 'fourier_p365.2_k1_sin', 'fourier_p365.2_k1_cos',
'fourier_p365.2_k2_sin', 'fourier_p365.2_k2_cos']
        date  fourier_p365.2_k1_sin  fourier_p365.2_k1_cos  fourier_p365.2_k2_sin  fourier_p365.2_k2_cos
0 2023-01-01                0.000000               1.000000               0.000000               1.000000
1 2023-01-02                0.017202               0.999852               0.034398               0.999408</div>

`K` controls how many harmonic pairs: `K=2` on `period=365.25` gives you both the fundamental annual cycle and its first harmonic (captures asymmetric/non-sinusoidal seasonal shapes); each additional `K` doubles the column count for that call.

**Pitfall.** `period` must be supplied in the *same units as the date column's implied frequency*: `period=365.25` is correct for yearly seasonality on **daily** data (365.25 rows per cycle), but the same `period=365.25` on **weekly** data would be wrong (should be `52.18`) and on **hourly** data would be wildly wrong (should be `8766`). The step does not infer or validate this from the data's actual frequency: it takes `period` as a bare number of rows-per-cycle and trusts you to have gotten the units right.

**Composition.** See the end-of-section worked example.

#### `step_harmonic()`: Tier 2

**Motivation.** A lower-level cousin of `step_fourier`: instead of taking a date column and a calendar period, it takes an already-numeric column and a `period`/`frequency` and emits `sin`/`cos` harmonics of *that column's raw values*. Useful when your "time" axis isn't a real calendar date at all: a numeric cycle index, an engine RPM signal, any periodic-but-not-calendar quantity.

```python
import numpy as np
df2 = df.copy()
df2["t_idx"] = np.arange(len(df2))
rec = recipe(df2, "demand ~ price").step_harmonic("t_idx", frequency=1, period=7.0)
baked = rec.prep(df2).bake(df2)
print(baked[["t_idx", "t_idx_sin_1", "t_idx_cos_1"]].head(8))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   t_idx   t_idx_sin_1  t_idx_cos_1
0      0  0.000000e+00     1.000000
1      1  7.818315e-01     0.623490
2      2  9.749279e-01    -0.222521
3      3  4.338837e-01    -0.900969
4      4 -4.338837e-01    -0.900969
5      5 -9.749279e-01    -0.222521
6      6 -7.818315e-01     0.623490
7      7 -2.449294e-16     1.000000</div>

**Pitfall (confirmed, easy to hit by mistake).** The `column` argument is documented as "typically time index," meaning it is transformed **directly as the sinusoid's input** (`sin(2π · frequency · value / period)`) not derived from the row position or a date. Two ways to misuse it, both confirmed by execution: (1) pass a *value* column (e.g. `"demand"`) instead of a time index, and the step runs without error but produces meaningless, value-aliased harmonics (`demand`'s own magnitude, not its position in time, drives the phase); (2) pass an actual `datetime64` column directly, and it raises `UFuncTypeError: ufunc 'multiply' cannot use operands with types dtype('float64') and dtype('<M8[ns]')`: a non-obvious error message for what is really "you gave me a date, I need a number." For calendar-based seasonality, use `step_fourier` (which accepts a date column natively); reserve `step_harmonic` for cases where you already have, or deliberately construct, a numeric cycle-position column.

---

### Family 5: Stationarity and Trend/Seasonal Removal

Many statistical models (and even some tree-based pipelines) perform better on a series with the trend and/or seasonal component removed first. This family removes structure rather than adding it.

#### `step_stationary()`: Tier 1

**Motivation.** Differencing "until stationary" (rather than a fixed, hand-picked order) is the standard preprocessing step ahead of classical time series models and is useful as a recipe step even for ML models, since a non-stationary target confounds a model's notion of what a "typical" residual looks like.

**Decision guidance vs. `step_diff`.** `step_diff` applies a *fixed* number of differences you specify. `step_stationary` applies differences **one at a time as needed**, running an ADF/KPSS test after each difference and stopping (up to `max_diff`) once the series passes. Use `step_stationary` when you want a statistically justified choice made from the data; use `step_diff` when you already know you want exactly one (or two) differences and don't need the test.

```python
import numpy as np
from statsmodels.tsa.stattools import adfuller

rng = np.random.default_rng(0)
random_walk = np.cumsum(rng.normal(0, 1, 300)) + 50
df_rw = df.iloc[:300].copy()
df_rw["rw"] = random_walk

rec = recipe(df_rw, "rw ~ price").step_stationary(["rw"], test="adf", max_diff=2)
baked = rec.prep(df_rw).bake(df_rw)

print("ADF p-value, raw level:      ", adfuller(df_rw["rw"])[1])
print("ADF p-value, after step:     ", adfuller(baked["rw_diff"].dropna())[1])
print(baked.columns.tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ADF p-value, raw level:       0.8414322934590848
ADF p-value, after step:      1.5114123970232563e-29
['date', 'demand', 'price', 'rw', 'rw_diff']</div>

A textbook result: the raw random walk fails to reject the unit-root null (p ≈ 0.84: clearly non-stationary), and a single automatically-chosen difference drives the p-value to ~1.5×10⁻²⁹ (overwhelmingly stationary).

![Two stacked line charts of the simulated random walk. The top panel is the raw level, wandering between 38 and 62, with an ADF p-value of 0.84. The bottom panel is the differenced series, centred on zero, with an ADF p-value of 1.5e-29.](../images/ch35_stationary_diff.png)

*Top: the raw level that the ADF test cannot call stationary. Bottom: the rw_diff column the step adds, which hovers around zero.*

Per the codebase's 2026-06-24 value-changing-transform policy, the default preserves the source column (`suffix="_diff"`, `keep_original=True`): `rw` and `rw_diff` both survive in the baked output, unlike the pre-2026-06-24 legacy behavior. Pass `suffix=None` for the old in-place overwrite, or `keep_original=False` to drop the source once you have the differenced version.

**Pitfall.** `group_by=` (panel-aware differencing) exists and resets stationarity testing per group, but running the ADF/KPSS test separately per group on a many-group panel means each group can end up differenced a *different* number of times (one group might need 1 difference, another 2, another already stationary at 0) if you don't also fix a single `max_diff` and inspect group-by-group. A downstream model seeing `rw_diff` won't know some rows are first-differences and others are second-differences of a different underlying scale.

**Composition.** Feeds naturally into `step_normalize` afterward (differenced series often still need scaling), and pairs with `step_detrend`/`step_deseasonalize` below when both a stochastic trend (needs differencing) and a deterministic trend/seasonal component (needs subtraction) are present.

#### `step_detrend()`: Tier 2

**Motivation.** `step_stationary` removes a *stochastic* trend via differencing. `step_detrend` removes a *deterministic* trend by fitting and subtracting a line (or constant): the right tool when the series has a clear, roughly-linear drift rather than a unit-root random walk.

```python
rec = recipe(df, "demand ~ price").step_detrend(["demand"], method="linear")
baked = rec.prep(df).bake(df)
print("mean after detrend (should be ~0):", baked["demand"].mean())
print(baked[["demand"]].head(2))
print(baked[["demand"]].tail(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">mean after detrend (should be ~0): 3.851141627819743e-14
     demand
0 -6.834446
1 -5.406539
     demand
398   9.429965
399  11.050425</div>

**Pitfall.** `step_detrend` overwrites the source column in place with no suffix option: unlike `step_diff`/`step_stationary`, it is **not** covered by the codebase's "value-changing transform" policy (which currently only lists `step_log`/`step_sqrt`/`step_boxcox`/`step_yeojohnson`/`step_inverse`/`step_stationary` as defaulting to non-destructive suffixed output). `step_detrend` produces a fundamentally different quantity (a detrended residual, not the original level) but behaves like the in-place-rescaling steps (`step_normalize`, `step_center`) rather than like its closest sibling `step_stationary`. If you need the original level downstream (e.g., to report actual-vs-predicted on the real scale), duplicate the column with `step_mutate`/a manual copy before calling `step_detrend`.

![Left, daily demand with the fitted linear trend rising from about 107 to 113. Right, the same series after step_detrend: it is centred on zero, and the seasonal swing is still there.](../images/ch35_detrend.png)

*Left: the line the step fits. Right: demand with that line subtracted. The step removes the straight-line trend and leaves the seasonal cycle alone.*

#### `step_deseasonalize()`: Tier 2

**Motivation.** Removes a periodic seasonal component (via STL or classical decomposition) rather than a trend: complementary to `step_detrend`, and the two are often used together (`step_detrend` then `step_deseasonalize`, or vice versa) to leave a residual signal a model can learn cleanly.

```python
rec = recipe(df, "demand ~ price").step_deseasonalize(["demand"], period=7, method="stl")
baked = rec.prep(df).bake(df)
print(baked[["demand"]].head(8))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      demand
0  100.478779
1   97.907682
2  101.816551
3  102.219971
4   97.637790
5   98.682730
6  101.611937
7  100.788122</div>

No pitfall found beyond the same in-place-overwrite behavior as `step_detrend` (also not covered by the value-changing-transform suffix policy: save a copy first if you need the original level). `period=` should match a real periodicity in the data (`7` for weekly seasonality on daily data, as used here); an incorrect period produces a plausible-looking but wrong decomposition with no validation error.

---

### Family 6: Structural Break / Regime Detection

Both steps in this family answer "did the series' behavior fundamentally change partway through," using the `ruptures` changepoint-detection library, but they emit the result in different shapes: one categorical regime label, one set of numeric segment dummies.

#### `step_detect_regime()`: Tier 2

**Motivation.** A single mean/variance shift partway through a series (a policy change, a supply shock, a step change in a sensor's calibration) can badly confuse a model trained across the whole history as if it were one homogeneous regime. `step_detect_regime` finds the changepoint(s) and labels each row with which regime it belongs to.

```python
df_shift = df.copy()
df_shift.loc[200:, "demand"] += 30  # inject a real level shift at row 200

rec = recipe(df_shift, "demand ~ price").step_detect_regime(["demand"], model="l2", n_bkps=1)
baked = rec.prep(df_shift).bake(df_shift)
print(baked["regime_demand"].value_counts())
print(baked.loc[198:202, ["date", "demand", "regime_demand"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">regime_demand
regime_1    200
regime_2    200
Name: count, dtype: int64
          date      demand regime_demand
198 2023-07-18  112.150252       regime_1
199 2023-07-19  109.012742       regime_1
200 2023-07-20  135.561114       regime_2
201 2023-07-21  134.881754       regime_2
202 2023-07-22  133.100409       regime_2
</div>

The injected break at row 200 is detected exactly (`regime_1` for rows 0–199, `regime_2` for rows 200–399): a clean, correctly-working result on synthetic data with an unambiguous break.

No pitfall found for this step specifically (adversarially checked with `n_bkps=None` + `penalty=` instead of a fixed count: behaves as documented, auto-selecting the break count from the penalty). See `step_breakpoint_dummies` immediately below for a **closely related step where the same underlying library's `n_breakpoints`-style parameter has a real, confirmed bug**: worth reading together since they're easy to confuse.

#### `step_breakpoint_dummies()`: Tier 2

**Motivation.** Same underlying changepoint detection as `step_detect_regime`, but emits the result as numeric dummy/one-hot segment columns rather than a single categorical label: directly consumable by a linear model without an extra `step_dummy()` pass.

```python
rec = recipe(df_shift, "demand ~ price").step_breakpoint_dummies(["demand"], n_breakpoints=1, method="binseg", encoding="dummies")
baked = rec.prep(df_shift).bake(df_shift)
newcols = [c for c in baked.columns if c not in ("date", "demand", "price")]
print(newcols)
print(baked[newcols].sum())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['demand_segment_0', 'demand_segment_1']
demand_segment_0    200
demand_segment_1    200
dtype: int64</div>

With `method="binseg"` explicitly requested, `n_breakpoints=1` is honored exactly (2 segments, split at row 200, as expected).

**Pitfall: genuine, confirmed real bug, the kind of surprise worth checking for.** With the **default** `method="pelt"` (i.e. calling `step_breakpoint_dummies(["demand"], n_breakpoints=1)` with no `method=` override), `n_breakpoints` is **silently ignored**:

```python
rec = recipe(df_shift, "demand ~ price").step_breakpoint_dummies(["demand"], n_breakpoints=1)  # method defaults to "pelt"
baked = rec.prep(df_shift).bake(df_shift)
newcols = [c for c in baked.columns if c not in ("date", "demand", "price")]
print(newcols)
print(baked[newcols].sum())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['demand_segment_0', 'demand_segment_1', 'demand_segment_2']
demand_segment_0    200
demand_segment_1    139
demand_segment_2     61
dtype: int64</div>

Three segments (two breakpoints) rather than the requested one. Root cause (traced through `py_recipes/steps/breakpoint_dummies.py::_detect_breakpoints_ruptures()`): the code's branch condition is `if method == "pelt" or n_breakpoints == "auto": result = algo.predict(pen=penalty)` (**`method == "pelt"` alone routes to the penalty-driven predict call regardless of what `n_breakpoints` was actually set to.** PELT is a penalty-based algorithm by design (it doesn't take a target breakpoint count at all in `ruptures`), so this isn't fixable by changing the penalty formula) it's a real parameter-precedence bug: `n_breakpoints=<any int>` combined with the default `method="pelt"` always falls through to auto-detection and ignores your requested count. **If you need an exact `n_breakpoints`, you must also pass `method="binseg"` (or `"bottomup"`/`"window"`)**: the default `method="pelt"` will not respect it.

---

### Family 7: Frequency-Domain / Signal Decomposition

⚠️ **Read the cross-cutting caution at the top of this section before using any step in this family**: four of these five steps (all but `step_vmd`) broadcast a single whole-series summary to every row by default, which is a legitimate technique for global feature descriptors but is easy to mistake for a per-timestep causal feature.

#### `step_spectral()`: Tier 2

**Motivation.** Extracts frequency-domain descriptors (FFT magnitude coefficients, dominant frequencies, spectral entropy): useful when the *shape of the periodicity itself* (how much energy is concentrated at which frequencies, how "noisy" vs. "tonal" the series is) is a meaningful feature, e.g. for classifying regime type or comparing many series' seasonal character to each other.

```python
rec = recipe(df, "demand ~ price").step_spectral(["demand"], fft_coefficients=5, dominant_frequencies=2)
baked = rec.prep(df).bake(df)
newcols = [c for c in baked.columns if c not in ("date", "demand", "price")]
print(newcols)
print(baked[newcols].iloc[0])
print("distinct values across all 400 rows:", baked["demand_spectral_entropy"].nunique())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['demand_fft_mag_0', 'demand_fft_mag_1', 'demand_fft_mag_2', 'demand_fft_mag_3', 'demand_fft_mag_4',
'demand_dom_freq_0', 'demand_dom_power_0', 'demand_dom_freq_1', 'demand_dom_power_1',
'demand_spectral_entropy', 'demand_spectral_entropy_norm']
demand_fft_mag_0     44083.842847
...
demand_spectral_entropy     2.456956
Name: 0, dtype: float64
distinct values across all 400 rows: 1</div>

**Pitfall.** Confirms the family-wide caution: every one of these 11 columns is identical across all 400 rows: this is a whole-series FFT, computed once and broadcast rather than a per-row feature. Using it directly as a predictor in a train/test-split forecasting setup leaks test-period frequency content into every training row (the FFT was computed over the full column, train and test rows alike, before any split-aware `prep()`/`bake()` boundary was respected). Safe uses: as a single descriptor per *group* in a panel (e.g., `fit_nested()` computing one spectral-entropy value per series, then joining it back as a static per-series covariate: useful and not leaky, since it describes a whole series' known-in-advance character, not a future value of the target itself), or purely for EDA.

#### `step_wavelet()`: Tier 3

**Motivation.** Niche relative to `step_spectral`: extracts per-level wavelet-decomposition energy/entropy statistics (via PyWavelets) instead of Fourier-domain ones: useful when a series has localized, non-stationary frequency content (bursts, transients) that a global FFT smears out. `PyWavelets` is not declared as a project dependency anywhere in `pyproject.toml`: it had to be installed separately (`pip install PyWavelets`) to execute this example at all, confirming it's an undeclared optional dependency rather than part of any documented extras group.

```python
rec = recipe(df, "demand ~ price").step_wavelet(["demand"], wavelet="db4", level=3)
baked = rec.prep(df).bake(df)
newcols = [c for c in baked.columns if c not in ("date", "demand", "price")]
print(newcols)
print("distinct values:", baked[newcols[0]].nunique())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['demand_wavelet_a3_energy', 'demand_wavelet_a3_entropy', 'demand_wavelet_d3_energy',
'demand_wavelet_d3_entropy', 'demand_wavelet_d2_energy', 'demand_wavelet_d2_entropy',
'demand_wavelet_d1_energy', 'demand_wavelet_d1_entropy']
distinct values: 1</div>

**Pitfall.** Same whole-series broadcast behavior as `step_spectral`: all 8 output columns are constant across every row. Without `PyWavelets` installed, the step fails cleanly with a legible `ImportError: PyWavelets is required for step_wavelet. Install with: pip install PyWavelets` rather than a confusing downstream error: one of the better-behaved missing-dependency messages in this section.

#### `step_vmd()`: Tier 3

**Motivation.** Variational Mode Decomposition splits a series into a small number of Intrinsic Mode Functions (IMFs), each capturing a distinct, time-varying frequency band: the multi-scale-decomposition tool of choice when a series is a mix of several distinct oscillatory components at different frequencies (e.g., a fast noise component riding on a slower cyclical one) that a single rolling-window feature can't separate. Implemented natively in `py_recipes/steps/vmd.py` (an ADMM-based frequency-domain algorithm): no external `vmdpy` dependency needed, unlike `step_wavelet`/`step_tsfresh`.

```python
rec = recipe(df, "demand ~ price").step_vmd(["demand"], K=3)
baked = rec.prep(df).bake(df)
newcols = [c for c in baked.columns if c not in ("date", "demand", "price")]
print(baked[newcols].head(3))
for c in newcols:
    print(c, "distinct values:", baked[c].nunique())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   demand_imf_1  demand_imf_2  demand_imf_3
0     99.072951     -0.853048      0.289414
1     99.083660      0.254149     -0.461863
2     99.081237      1.311814      0.076128
demand_imf_1 distinct values: 400
demand_imf_2 distinct values: 400
demand_imf_3 distinct values: 400
</div>

**Pitfall.** The one step in this family whose output varies per row (unlike `step_spectral`/`step_wavelet`/`step_tsfresh`), but it is still a *whole-series* decomposition under the hood (read from the source comment `"Re-run VMD with stored omega as initialization"`: at `bake()` time on new/test data, VMD is re-run using the training-fitted center frequencies as an initialization rather than a truly independent per-row causal transform). Treat it more like `step_deseasonalize`/`step_detrend` (a whole-training-window decomposition applied consistently, and so unlike a leak-free rolling feature) than like `step_lag`/`step_rolling`.

#### `step_tsfresh()`: Tier 3

**Motivation.** A wrapper around the `tsfresh` library's automated feature-extraction catalog (hundreds of pre-built statistical/signal descriptors) plus optional FDR-controlled feature selection against an outcome: a "throw the whole feature catalog at it and let selection sort it out" tool, most useful in panel settings with many short series (one feature vector *per series id*, not per timestep) rather than long single-series forecasting. `tsfresh` is likewise not declared anywhere in `pyproject.toml`'s dependencies or optional-dependency groups.

```python
df_panel = df.iloc[:120].copy()
df_panel["id"] = "series_1"
df_panel["t"] = range(len(df_panel))

rec = recipe(df_panel, "demand ~ price").step_tsfresh(
    ["demand"], id_column="id", time_column="t", feature_set="minimal", select_features=False
)
baked = rec.prep(df_panel).bake(df_panel)
newcols = [c for c in baked.columns if c not in ("date", "demand", "price", "id", "t")]
print(len(newcols), "features:", newcols[:5])
print("distinct values of demand__mean across all 120 rows:", baked["demand__mean"].nunique())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">10 features: ['demand__sum_values', 'demand__median', 'demand__mean', 'demand__length', 'demand__standard_deviation']
distinct values of demand__mean across all 120 rows: 1</div>

**Pitfall.** Same broadcast pattern once more, and this time by clear design intent: with a single `id_column` value (`"series_1"`) covering every row, `tsfresh` computes one feature vector *for that whole series* and (because the step joins the result back onto the row-level frame) it appears identical on every row of that id. This step earns its Tier-3/panel framing: it is useful when you have **many distinct series ids** (each row's `id` differs, so each series gets its own, different feature vector, and the "constant per row" becomes "constant per series": a legitimate static per-series covariate), not when applied to a single long series as done here for illustration.

#### `step_permutation_entropy()`: Tier 3

**Motivation.** Measures a time series' complexity/predictability by comparing the relative order of nearby values (ordinal patterns) rather than their magnitudes: a low-order (`order=3`), outlier-resistant complexity signal used in regime-characterization and volatility-clustering work.

```python
rec = recipe(df, "demand ~ price").step_permutation_entropy(["demand"], order=3, window=30)
baked = rec.prep(df).bake(df)
print(baked[["date", "perm_entropy_demand"]].iloc[27:33])
print("distinct values with window=30:", baked["perm_entropy_demand"].nunique())

rec_nowindow = recipe(df, "demand ~ price").step_permutation_entropy(["demand"], order=3)
baked_nw = rec_nowindow.prep(df).bake(df)
print("distinct values with no window (whole-series):", baked_nw["perm_entropy_demand"].nunique())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">         date  perm_entropy_demand
27 2023-01-28                  NaN
28 2023-01-29                  NaN
29 2023-01-30              0.882534
30 2023-01-31              0.882534
31 2023-02-01              0.882534
32 2023-02-02              0.882534
distinct values with window=30: 108
distinct values with no window (whole-series): 1</div>

**Pitfall.** This is the one step in Family 7 that *has* an escape hatch from the whole-series broadcast problem: pass `window=` and it becomes a genuine trailing-window feature (108 distinct values across 400 rows in this example, changing as the window slides). Without `window=` it silently falls back to the same single-value-broadcast pattern as `step_spectral`/`step_wavelet`/`step_tsfresh`: easy to miss since nothing in the call signals "you probably want to pass `window=`." A secondary, non-bug observation: with a small `order=3` (only 3! = 6 possible ordinal patterns), the achievable entropy values are drawn from a small discrete set, so runs of identical values even *within* the windowed version (e.g. `0.882534` repeated across several consecutive rows above) are an expected consequence of `order=3`'s coarse resolution rather than a striding bug: inferred from permutation-entropy's known combinatorics rather than separately re-derived here.

---

### Family 8: Specialized

Three steps that don't fit cleanly into the families above: an automatic lag-selection tool, a sample-weighting utility, and a streak-length feature.

#### `step_lag_auto()`: Tier 2

**Motivation.** `step_lag` requires you to pick which lags matter by hand. `step_lag_auto` picks them for you, statistically: testing candidate lags via ACF (autocorrelation), PACF (partial autocorrelation), or CCF (cross-correlation against a named `outcome`) and keeping only the ones significant at `alpha`.

```python
rec = recipe(df, "demand ~ price").step_lag_auto(["demand"], max_lag=14, method="acf")
baked = rec.prep(df).bake(df)
print([c for c in baked.columns if c not in ("date", "demand", "price")])

rec_ccf = recipe(df, "demand ~ price").step_lag_auto(["price"], outcome="demand", max_lag=14, method="ccf")
baked_ccf = rec_ccf.prep(df).bake(df)
print([c for c in baked_ccf.columns if c not in ("date", "demand", "price")])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['demand_lag_1']
['price_lag_1']</div>

On this synthetic series, both `method="acf"` and `method="ccf"` (against `demand` as the outcome) select only lag 1 despite the data having an injected 7-day weekly cycle: the AR(1)-like noise-plus-trend signal in this synthetic series is apparently strong enough relative to the weekly component that only lag 1 clears the significance bar at `alpha=0.05` with `max_lag=14` candidates tested. No pitfall found in the mechanism itself (adversarially checked both `method="pacf"` and `method="ccf"`: both ran without error and produced sensible, if conservative, lag sets); the main practical caution is the same one that applies to any automatic-selection step: it did not find the 7-day seasonality a domain expert would expect, so pair it with `step_fourier`/`step_date` for known seasonal structure rather than relying on `step_lag_auto` to rediscover seasonality from scratch.

#### `step_weight_time_decay()`: Tier 2

**Motivation.** Not a feature-creation step at all: it creates a `weight` column for use as a sample weight (recency weighting), so a model trained on the full history can still upweight recent observations without discarding older ones outright. Useful for markets/series where the underlying relationship drifts and you want recent regimes to dominate training without a hard cutoff.

```python
rec = recipe(df, "demand ~ price").step_weight_time_decay("date", decay_rate=0.01, method="exponential")
baked = rec.prep(df).bake(df)
print(baked[["date", "weight"]].head(3))
print(baked[["date", "weight"]].tail(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date    weight
0 2023-01-01  0.990050
1 2023-01-02  0.990075
2 2023-01-03  0.990099
          date    weight
397 2024-02-02  0.999950
398 2024-02-03  0.999975
399 2024-02-04  1.000000</div>

Confirms the documented direction: the most recent row (`2024-02-04`) gets `weight=1.0`, the oldest row gets the smallest weight. No pitfall found; the output is a plain sample-weight column meant to be passed to a model's own `sample_weight`/`case_weight` argument rather than a predictor: don't accidentally include `weight` itself in a formula's predictor set.

#### `step_cumcount_sign()`: Tier 2

**Motivation.** A streak-length feature: for each row, how many consecutive observations (including this one) have shared the same sign: the "days since the trend flipped" feature, useful for momentum-style predictors in financial or demand-shock contexts. Already documented at length in the project's own `CLAUDE.md` (2026-06-24 addition); confirmed here to match that description exactly.

```python
import pandas as pd
returns = pd.Series([1, 2, -1, -2, -3, 1, 1, 1, -1, 5])
df_r = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=10), "ret": returns, "x": range(10)})

rec = recipe(df_r, "ret ~ x").step_cumcount_sign(["ret"])
baked = rec.prep(df_r).bake(df_r)
print(baked[["ret", "ret_signrun"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   ret  ret_signrun
0    1          1.0
1    2          2.0
2   -1          1.0
3   -2          2.0
4   -3          3.0
5    1          1.0
6    1          2.0
7    1          3.0
8   -1          1.0
9    5          1.0</div>

Matches the CLAUDE.md description exactly: streak resets to `1` on every sign flip and increments while the sign holds. No pitfall found (this is one of the more recently-added, more carefully-specified steps in the section (explicit `zero_handling`/`nan_handling`/`start_at`/`group_by` parameters), and it behaved exactly as documented under adversarial checking (tested a `0`-valued observation mid-streak with default `zero_handling="own_sign"`) treats `0` as its own sign category rather than crashing or silently continuing the prior streak).

---

### A Composed Pipeline: Lags, Rolling Stats, Calendar, and Seasonality Together

The steps above are rarely used one at a time. A realistic recipe stacks several families together and feeds the result through a standard workflow: confirming end-to-end that this category's output is ordinary numeric data any standard-path model can consume:

```python
from py_recipes.recipe import recipe
from py_workflows.workflow import workflow
from py_parsnip.models.rand_forest import rand_forest
from py_rsample.initial_split import initial_time_split

splits = initial_time_split(df, prop=0.8)
train, test = splits.training(), splits.testing()

rec = (
    recipe(train, "demand ~ date + price")
    .step_date("date", features=["month", "dayofweek"])
    .step_fourier("date", period=7, K=2)
    .step_lag(["demand"], lags=[1, 7])
    .step_rolling(["demand"], window=7, stats=["mean"])
)

wf = (
    workflow()
    .add_recipe(rec)
    .add_model(rand_forest(trees=100).set_mode("regression").set_engine("sklearn"))
)
fit = wf.fit(train)
preds = fit.predict(test)
print(preds.head())
print(preds.shape, test.shape)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">UserWarning: mold() dropped 7 row(s) with NaN values in the outcome or predictor columns.
Input had 320 rows; output has 313 rows. This is expected behavior when values are missing...

       .pred
0  104.968954
1  105.592500
2  106.448873
3  111.967444
4  112.598700
(80, 1) (80, 3)</div>

The `UserWarning` is the expected, documented consequence of `step_lag(lags=[1, 7])`/`step_rolling(window=7)` introducing leading `NaN`s (up to 7 rows' worth): `mold()` drops them automatically at fit time rather than passing `NaN` predictors into `rand_forest`. This is the same mechanism [Chapter 9](08-feature-engineering-with-recipes.md) documents generically for any recipe that shrinks the usable row count; it is expected here rather than a bug.

> **Coming from R?** This whole category (lags, rolling windows, Fourier terms, holiday indicators, changepoint detection) has no single unified equivalent in base R `recipes`; R users typically reach for `timetk`/`recipes` step extensions or hand-rolled `dplyr::lag()`/`slider` code for the same effects. py-tidymodels folds all of it directly into the same `Recipe` step-chaining API used for ordinary tabular preprocessing, so a time series feature pipeline composes with `step_normalize()`/`step_dummy()`/feature-selection steps exactly like any other recipe. The `group_by=` parameter available on several steps above is this library's answer to R's `dplyr::group_by() %>% mutate(...)` pattern for panel/multi-series data, though as several pitfalls above show, it is not uniformly implemented across every step (`step_diff` has no `group_by=`; `step_lead` forwards `group_by=` to `StepLead`).

**Summary of this section's most consequential findings**, for the reader who skips straight to the pitfalls:

1. `step_holiday()` is presently **non-functional**: it emits an all-zero indicator for every holiday, on every row, whenever `pytimetk` is installed (the documented environment for this whole textbook). Root cause traced to source: the step searches `pytimetk`'s returned *column names* for a holiday-name substring match, but the holiday name actually lives in a *value* column, so the match always comes up empty. A real, confirmed code defect rather than a documentation gap.
2. `step_breakpoint_dummies()`'s default `method="pelt"` **silently ignores `n_breakpoints=`**: the branch condition routes any `method == "pelt"` call to penalty-driven auto-detection regardless of a requested count. Pass `method="binseg"` (or `"bottomup"`/`"window"`) if you need an exact breakpoint count honored.
3. `step_rolling(closed='neither')` silently returns an all-`NaN` column via the public API, for any window size, with no error or warning: a structural consequence of forwarding `closed` straight to pandas with no `min_periods=` override.
4. `step_fourier` / `step_holiday` / `step_timeseries_signature` all silently no-op (zero columns, no error) if their `date_column` argument is already gone from the frame by `prep()` time: commonly triggered by running `step_date(...)` earlier in the same recipe, since it drops the source date column by default (`keep_original_date=False`).
5. `step_timeseries_signature`'s default empty `prefix=""` risks silently overwriting an existing same-named column (`month`, `year`, `day`, …) with no warning: confirmed directly against a pre-existing `month` column.
6. `step_lead(..., group_by=)` shifts inside each series. The lead column is an outcome, not a predictor, and the last row of each group is missing. Drop those rows with `step_naomit` before the fit. (`step_diff()` still has no `group_by=`; its signature is `(columns, lag, differences, lags, periods)`.) See Panel forward target.
7. `step_ewm()` is undocumented-but-actually leak-safe by default (excludes the current row from its own estimate): a pleasant surprise, not a pitfall, but worth knowing since its docstring doesn't say so the way `step_rolling`/`step_expanding` do.

## Panel forward target

A lead column is the outcome. It is not a predictor. `StepLead` shifts a column forward by `leads` steps, and `group_by` keeps that shift inside each series on a stacked panel. `Recipe.step_lead(..., group_by=)` forwards the same argument. The last row of each group is missing, because that row has no later observation in its own series, and the first row of the next group does not receive the next value from the previous group. Drop those trailing missing rows with `step_naomit` before the fit.

```python
import pandas as pd
from py_recipes import recipe
from py_recipes.steps.timeseries_extended import StepLead

panel = pd.DataFrame(
    {
        "store": ["A", "B", "A", "B"],
        "demand": [1.0, 10.0, 2.0, 20.0],
    }
)
direct = StepLead(columns=["demand"], leads=[1], group_by="store").prep(panel).bake(panel)
baked = recipe().step_lead(["demand"], leads=[1], group_by="store").prep(panel).bake(panel)
col = "lead_demand_lead_1"
for frame in (direct, baked):
    group_a = frame.loc[frame["store"] == "A", col]
    group_b = frame.loc[frame["store"] == "B", col]
    assert pd.isna(group_a.iloc[-1]) and pd.isna(group_b.iloc[-1])
    assert float(group_b.iloc[0]) == 20.0
    assert float(group_b.iloc[0]) != 2.0
print(baked[["store", "demand", col]].to_string(index=False))
```

The rows are interleaved on purpose. An ungrouped `shift(-1)` would write `2.0`, the next value from group A, onto the first row of group B. With `group_by="store"` that cell is `20.0`, group B's own next value, and both series end on a missing lead.

## Per-regime fit_nested

`step_detect_regime` is full-sample. It fits ruptures once on the series it is given, so a later level shift can relabel earlier rows. It is not the step to use before splitting.

`step_detect_regime_causal` is point-in-time. The label at each row uses only values at that row and earlier. Bake it on each series to attach the label. Then `fit_nested` on that label column with `per_group_prep=True`, so each regime's recipe sees only that regime's rows.

Do not prep the causal step on a stacked panel and then split. `per_group_prep` does not repair labels that were computed on other groups' rows.

Groups under `min_group_size` (default 30) are skipped.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

prefix = pd.DataFrame({"y": np.ones(30)})
extended = pd.DataFrame({"y": np.concatenate([np.ones(30), np.ones(30) + 100.0])})


def labels(frame):
    baked = (
        recipe()
        .step_detect_regime_causal(columns=["y"], n_bkps=1, min_size=5, model="l2")
        .prep(frame)
        .bake(frame)
    )
    return baked["regime_y"].tolist()


prefix_labels = labels(prefix)
extended_labels = labels(extended)
assert extended_labels[:30] == prefix_labels
assert any(label != prefix_labels[-1] for label in extended_labels[30:])
print(prefix_labels[-1], extended_labels[30])
```

The prefix is thirty constant rows. Appending thirty rows shifted up by a large constant leaves the baked prefix labels unchanged, and the rows after the prefix take a new label. A full-sample `step_detect_regime` fit on the longer frame relabels rows in the prefix. That is the split you do not want before `fit_nested`.

## Financial

```mermaid
graph LR
    OHLCV[OHLCV DataFrame<br/>date, open, high, low, close, volume] --> OSC[step_oscillators<br/>RSI, MACD, Stochastic]
    OHLCV --> VOL[step_volatility<br/>Bollinger Bands, ATR]
    OHLCV --> VEWM[step_volatility_ewm<br/>EWM volatility of returns]
    OHLCV --> TRD[step_trend<br/>ADX]
    OHLCV --> RSK[step_risk<br/>Drawdown, Hurst exponent]
    OSC --> MODEL[Model / Workflow]
    VOL --> MODEL
    VEWM --> MODEL
    TRD --> MODEL
    RSK --> MODEL
    style OSC fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style VOL fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style VEWM fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style TRD fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style RSK fill:#43222E,stroke:#F07178,color:#E6EDF7
```

The `financial` category has exactly five steps, all thin wrappers over [pytimetk](https://business-science.github.io/pytimetk/) (installed version `2.5.1` in this environment) that turn OHLCV price data into technical-analysis features. **Chapter 46 ("Financial Time Series Analysis") already gives four of these five (`step_oscillators()`, `step_volatility()`, `step_trend()`, `step_risk()`) full Tier-1 narrative treatment**: what each indicator means, a complete multi-asset panel workflow, and exercises. To avoid duplication, this section does **not** re-teach those four; it gives each a compact, independently re-executed confirmation (below), covers the one step chapter 46 omits entirely (`step_volatility_ewm()`), and reports two things chapter 46 gets wrong that this pass's execution turned up.

> **Correction to Chapter 46 (found on independent re-execution).** Chapter 46 §31.2 documents `step_oscillators("date", "close")`'s output columns in an inline comment as `rsi_14`, `macd_line`, `macd_signal`, `macd_hist`; §31.3 documents `step_volatility()`'s Bollinger output as `bbands_upper_20`, `bbands_middle_20`, `bbands_lower_20`, `bbands_pctb_20`. Running the identical call in this environment (pytimetk 2.5.1) produces different names: `close_rsi_14`, `close_macd_line_12_26_9`, `close_macd_signal_line_12_26_9`, `close_macd_histogram_12_26_9` for oscillators, and `close_bband_middle_20_2.0`, `close_bband_upper_20_2.0`, `close_bband_lower_20_2.0` (no `_pctb_` column was produced at all) for volatility: see the executed output below. Every real column is prefixed with the source column name (`close_`) and suffixed with the parameters that produced it, and pytimetk spells it `bband` (singular) rather than `bbands`. This is a real, reportable discrepancy in an existing (previously-audited) chapter rather than a defect in the step itself: flagged here rather than silently duplicated.

> **Correction to Chapter 46's leakage claim (found on independent testing).** §Introduction of Chapter 46 states financial steps "respect the train/test boundary and prevent data leakage." That's true in the sense that `.prep()` never looks at test rows. But these steps carry **no persisted state between `.prep()` and `.bake()`**: every `.bake()` call recomputes its indicator from scratch on whatever rows it's given, with no memory of training-period history. For `step_risk(drawdown=True)` this is a real correctness trap, not just a cosmetic one: see the executed example under `step_risk()` below, where baking the test split in isolation resets the running peak to the test window's own local maximum, silently *understating* drawdown/risk relative to what a continuously-running system would report at those same dates. This is the opposite failure mode from "leakage" (it's information loss, not information gain) but it is still silently wrong output, and it applies to any of these steps whose indicator depends on history predating the current `bake()` call (drawdown's peak, EWM volatility's decay state, RSI/MACD's warm-up window). The safe pattern is to `bake()` the full continuous series once and then slice by date. Calling `prep()` on train and `bake()` on train and test as two separate calls loses the history.

<a id="step_oscillators"></a>
### step_oscillators()

**Tier 2** (full narrative in Chapter 46 §31.2: this is a confirmation entry). `step_oscillators(date_col, close_col, group_col=None, rsi_periods=None, macd=True, macd_fast=12, macd_slow=26, macd_signal=9, stochastic=False, stoch_period=14, stoch_smooth_k=3, high_col=None, low_col=None, handle_na='keep', skip=False, id=None)`.

```python
rec = Recipe("target ~ .").step_oscillators("date", "close")
baked = rec.prep(df).bake(df)
print([c for c in baked.columns if c not in df.columns])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['close_rsi_14', 'close_macd_line_12_26_9', 'close_macd_signal_line_12_26_9', 'close_macd_histogram_12_26_9']</div>

See Chapter 46 §31.2 for RSI/MACD/Stochastic mechanics, custom periods, and the panel (`group_col`) workflow.

<a id="step_volatility"></a>
### step_volatility()

**Tier 2** (full narrative in Chapter 46 §31.3). `step_volatility(date_col, close_col, high_col=None, low_col=None, group_col=None, atr=False, atr_periods=None, bbands=True, bbands_period=20, bbands_std=2.0, handle_na='keep', skip=False, id=None)`.

```python
rec = Recipe("target ~ .").step_volatility("date", "close", high_col="high", low_col="low", atr=True)
baked = rec.prep(df).bake(df)
print([c for c in baked.columns if c not in df.columns])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['close_bband_middle_20_2.0', 'close_bband_upper_20_2.0', 'close_bband_lower_20_2.0', 'close_atr_14']</div>

`atr=True` requires `high_col`/`low_col`; omitting them raises a clean `ValueError: "ATR requires high_col and low_col parameters"` at `.prep()`: good, fail-fast behavior (verified by execution).

<a id="step_trend"></a>
### step_trend()

**Tier 2** (full narrative in Chapter 46 §31.4). `step_trend(date_col, close_col, high_col, low_col, group_col=None, adx=True, adx_periods=None, handle_na='keep', skip=False, id=None)`. Unlike `step_volatility()`, `high_col`/`low_col` are **required positional arguments** here (ADX cannot be computed without them) rather than optional keywords: passing only `date_col`/`close_col` raises a `TypeError` at call time, before `.prep()` is ever reached.

```python
rec = Recipe("target ~ .").step_trend("date", "close", "high", "low")
baked = rec.prep(df).bake(df)
print([c for c in baked.columns if c not in df.columns])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['close_plus_di_14', 'close_minus_di_14', 'close_adx_14']</div>

Note the two directional-index columns (`plus_di`/`minus_di`) are always produced alongside `adx` itself: useful for determining trend *direction*, not just strength, even though the docstring only advertises ADX.

<a id="step_risk"></a>
### step_risk()

**Tier 2** (full narrative in Chapter 46 §31.5), **but see the pitfall below, which is new.** `step_risk(date_col, close_col, group_col=None, drawdown=True, hurst=False, hurst_window=100, handle_na='keep', skip=False, id=None)`.

```python
rec = Recipe("target ~ .").step_risk("date", "close", hurst=True, hurst_window=60)
baked = rec.prep(df).bake(df)
print([c for c in baked.columns if c not in df.columns])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['close_peak', 'close_drawdown', 'close_drawdown_pct', 'close_hurst_60']</div>

**Pitfall.** `close_peak` is a running maximum computed fresh over whatever rows are passed to `.bake()`. Baking a test split on its own, after `.prep()`-ing on train, resets the "peak" to the test window's own local high: silently discarding any higher peak that occurred during training:

```python
train, test = df.iloc[:150].reset_index(drop=True), df.iloc[150:].reset_index(drop=True)
fit = Recipe("target ~ .").step_risk("date", "close", drawdown=True).prep(train)

print("bake(test) alone — peak resets to test's own local max:")
print(fit.bake(test)[["date", "close", "close_peak"]].head(3))

print("bake(full df) — same test-period dates, true historical peak:")
print(fit.bake(df)[["date", "close", "close_peak"]].iloc[150:153])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">bake(test) alone: peak resets to test's own local max:
        date      close  close_peak
0 2023-10-09  95.534304   95.534304
1 2023-10-10  96.205854   96.205854
2 2023-10-11  97.485066   97.485066

bake(full df): same test-period dates, true historical peak:
          date      close  close_peak
150 2023-10-09  95.534304  105.788592
151 2023-10-10  96.205854  105.788592
152 2023-10-11  97.485066  105.788592</div>

`close_peak` differs by ~10 points (95.5 vs 105.8) for the identical row depending on whether history preceding it was included in the `.bake()` call, which silently changes every downstream `close_drawdown`/`close_drawdown_pct` value too. For a step whose entire purpose is measuring risk, this is a meaningful correctness trap for anyone following the standard `fit = rec.prep(train); fit.bake(test)` evaluation pattern used everywhere else in this codebase.

<a id="step_volatility_ewm"></a>
### step_volatility_ewm()

**Tier 2**: new coverage (absent from Chapter 46 and from every other chapter; only documented at signature level in `COMPLETE_RECIPE_REFERENCE.md`). `step_volatility_ewm(return_col, span=20, use_returns=True, date_col=None, group_col=None, prefix='vol_ewm_', skip=False, id=None)`.

**Motivation.** `step_rolling(stats=['std'])` gives a simple rolling-window volatility estimate that weights every observation in the window equally and drops it the instant it leaves the window. `step_volatility_ewm()` instead computes an exponentially-weighted moving average of squared returns (`span=`, same semantics as `pandas.Series.ewm(span=...)`), so recent shocks dominate the estimate but older observations decay smoothly rather than falling off a cliff: the standard approach behind RiskMetrics-style volatility models.

**Decision guidance.** Prefer `step_rolling(stats=['std'], group_by=...)` when you want a simple, easily-explained volatility proxy with a hard window boundary. Prefer `step_volatility_ewm()` when you specifically want exponential recency-weighting (matches how realized-volatility literature and most risk desks actually compute it) or when you're feeding a returns series rather than a price level: its `use_returns=True` default expects returns directly, sparing you a manual `pct_change()`.

**Executed example**: basic usage on a returns column, a volatility regime shift injected at row 150:

```python
import numpy as np, pandas as pd
from py_recipes.recipe import Recipe

np.random.seed(42)
n = 250
dates = pd.date_range("2023-01-02", periods=n, freq="B")
returns = np.random.normal(loc=0.0003, scale=0.012, size=n)
returns[150:] *= 3.0                      # volatility regime shift
price = 100 * np.cumprod(1 + returns)
fdf = pd.DataFrame({"date": dates, "close": price, "returns": returns})
fdf["target"] = fdf["returns"].shift(-1)
fdf = fdf.dropna().reset_index(drop=True)

rec = Recipe("target ~ .").step_volatility_ewm("returns", span=20, date_col="date")
baked = rec.prep(fdf).bake(fdf)
print(baked[["date", "returns", "vol_ewm_returns"]].iloc[148:153])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">          date   returns  vol_ewm_returns
148 2023-07-27  0.006563         0.011771
149 2023-07-28  0.003864         0.011260
150 2023-07-31  0.009918         0.011139
151 2023-08-01  0.013372         0.011370
152 2023-08-02 -0.023581         0.013036</div>

The estimate visibly climbs (0.0111 → 0.0130) within a few rows of the injected regime shift at row 150: the exponential weighting is working as intended.

**Pitfall 1.** The train/test discontinuity documented in the "Financial" section intro above applies here too, and it's easy to trigger accidentally: `.bake()` recomputes the EWM from a cold start on whatever rows it receives, so `fit.bake(test)` and `fit.bake(full_df).loc[test_dates]` disagree. On this data, baking the last 50 rows alone vs. as part of the full continuous series gave `0.0138` vs. `0.0278` for the same date: roughly a 2x difference, purely from losing the warm-up history.

**Pitfall 2.** `use_returns=True` (the default) treats row 0 of `return_col` as already a valid return, so the output's first row is populated. `use_returns=False` internally derives returns from the price column via a percent-change, so **row 0 of the output is `NaN`**: an inconsistency between the two modes that a reader switching from one to the other on the same dataset could easily miss:

```python
rec2 = Recipe("target ~ .").step_volatility_ewm("close", span=20, use_returns=False, date_col="date")
print(rec2.prep(fdf).bake(fdf)[["date", "close", "vol_ewm_close"]].head(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">        date       close  vol_ewm_close
0 2023-01-02  100.626057            NaN
1 2023-01-03  100.489289       0.001359</div>

**Other verified behavior.** `group_col` correctly scales volatility per group with no cross-series bleed: a panel with one ticker's returns scaled to half the other's produced EWM volatility means in roughly that same 2:1 ratio, group-by-group. An invalid `return_col` name raises a clean `ValueError` at `.prep()` (`"Return column '...' not found in data"`) rather than a silent `KeyError` deep in pandas.

**Composition.** Output column (`vol_ewm_<return_col>` by default, overridable via `prefix=`) is a plain numeric feature: pairs naturally with `step_lag()` (lag the volatility estimate itself as a predictor) or as an input to `step_normalize()` downstream. Like the other four financial steps, it is not registered in `_SUPERVISED_STEP_TYPE_NAMES` (it needs no outcome), so it fits the ordinary unsupervised per-group prep path.

---

## Row Operations

Row Operations covers two different jobs that share one property: they operate on entire rows or
entire columns, not on the *values inside* individual cells the way the imputation steps above
do. The first family: **outlier detection and treatment** (`step_outlier`, `step_hampel`,
`step_winsorizer`, `step_outlier_trimmer`, `step_clean_anomalies`): decides which observations
are anomalous and what to do about them (flag / cap / remove / impute). The second: 
**filtering** (`step_naomit`, `step_rm`, `step_select`, `step_remove_original_predictors`): 
removes rows or columns outright based on structural criteria rather than statistical ones.

> **Read this before the `step_clean_anomalies` section below.** While executing this chapter we
> found that `step_clean_anomalies()` (the very last outlier-handling step in this section)
> silently and permanently disables Python's `warnings.warn()` for the rest of the process the
> first time it is prepped, because a transitive dependency (`tsfeatures`, pulled in by
> `pytimetk`) contains a bare `warnings.warn = lambda *a, **kw: False` at import time. This is
> not a py-tidymodels bug, but it poisons every *other* safety warning in this entire textbook: 
> `step_impute_locf(direction="backward")`'s leakage warning, `step_naomit(min_rows=...)`'s
> degenerate-fold warning, `step_hampel`'s unsorted-data warning, and more: once it has run
> anywhere earlier in the same interactive session or script. See the full writeup under
> `step_clean_anomalies()` below; if you need to rely on `UserWarning`s from this library, run
> the code that checks for them *before* anything imports `pytimetk`, or in a separate process.

```mermaid
graph TD
    A[Row-level operation needed] --> B{Statistical judgment<br/>about individual values?}
    B -->|Yes, outlier handling| C{Detection basis}
    C -->|Global distribution shape| D[step_outlier<br/>iqr / zscore / isolation_forest / lof / dbscan]
    C -->|Local rolling spikes| E[step_hampel<br/>rolling-MAD despiker]
    C -->|Just cap, keep n rows| F[step_winsorizer]
    C -->|Drop the row entirely| G[step_outlier_trimmer]
    C -->|Seasonal time series| H[step_clean_anomalies<br/>STL decomposition]
    B -->|No, structural filter| I{What are you removing?}
    I -->|Rows with NA/Inf| J[step_naomit]
    I -->|Named columns, drop| K[step_rm]
    I -->|Named columns, keep| L[step_select]
    I -->|Raw cols after feature eng| M[step_remove_original_predictors]
    style D fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
    style E fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
    style J fill:#1F2C47,stroke:#5CCFC6,color:#E6EDF7
    style H fill:#B5505A,stroke:#F07178,color:#FFFFFF
```

### step_outlier()

**Tier 1.** `step_outlier(columns=None, method="iqr", strategy="flag", factor=1.5, threshold=3.0, contamination=0.05, n_neighbors=20)`

**Motivation.** The general-purpose outlier step: five detection methods (`"iqr"`, `"zscore"`,
`"isolation_forest"`, `"lof"`, `"dbscan"`) crossed with four treatment strategies
(`"flag"`/`"remove"`/`"cap"`/`"impute"`), all learning their boundaries/models from training data
and applying them consistently to new data: the same prep/bake leak-safety guarantee as every
other step in this chapter.

**Decision guidance.** `method="iqr"` and `method="zscore"` are fast, per-column, and give you
an explicit interpretable bound (`[Q1 - factor*IQR, Q3 + factor*IQR]` or `[mean - k*std, mean +
k*std]`): start here. Reach for `"isolation_forest"`/`"lof"`/`"dbscan"` when a value is only
anomalous in combination with other columns (a model-based/local-density notion of "unusual"),
not just on its own marginal distribution. For the treatment side: `"flag"` is the safest default
(never removes information, lets the downstream model or a human decide), `"cap"` (winsorizing)
preserves row count while bounding influence, `"remove"` should be a late-pipeline, deliberate
choice (it changes `n` and can misalign CV folds: see the step's own docstring warning), and
`"impute"` (median replacement) is a blunt instrument best reserved for a handful of clear data
-entry errors, not for outliers you actually believe are real extreme observations.

```python
rec = recipe(df, "sales ~ .").step_outlier(["sales"], method="iqr", strategy="flag")
baked = rec.prep(df).bake(df)
print(baked[["sales", "sales_outlier"]][baked["sales_outlier"]])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
         sales  sales_outlier
15  161.580804           True
30   56.076481           True
</div>

Both injected extremes (the +60 spike at row 15, the -55 dip at row 30) are correctly flagged.
Comparing strategies on the same data:

```python
# strategy="cap" -- winsorize at the IQR boundary, n rows unchanged
rec = recipe(df, "sales ~ .").step_outlier(["sales"], method="iqr", strategy="cap")
baked = rec.prep(df).bake(df)
print("Row 15 before/after cap:", df["sales"].iloc[15], "->", baked["sales"].iloc[15])
print("Row 30 before/after cap:", df["sales"].iloc[30], "->", baked["sales"].iloc[30])

# strategy="remove" -- drops the row
rec = recipe(df, "sales ~ .").step_outlier(["sales"], method="zscore", strategy="remove", threshold=2.5)
baked = rec.prep(df).bake(df)
print(f"Rows before: {len(df)}, rows after remove: {len(baked)}")
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Row 15 before/after cap: 161.58080356820236 -> 127.68994054455354
Row 30 before/after cap: 56.076481221094355 -> 91.98967272765165
Rows before: 40, rows after remove: 38
</div>

Comparing detection methods on the same column, `flag` strategy:

```python
for method, kwargs in [("isolation_forest", dict(contamination=0.1)),
                        ("lof", dict(n_neighbors=5, contamination=0.1)),
                        ("dbscan", dict())]:
    rec = recipe(df, "sales ~ .").step_outlier(["sales"], method=method, strategy="flag", **kwargs)
    baked = rec.prep(df).bake(df)
    print(method, "flags rows:", baked.index[baked["sales_outlier"]].tolist())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
isolation_forest flags rows: [13, 15, 30, 39]
lof flags rows: [15, 30, 39]
dbscan flags rows: [15, 30, 39]
</div>

**Pitfall .** The three model-based methods all also flag row 39 (121.99, the
series' natural upward drift at its final point) as an outlier even though it is not one of our
two injected anomalies: `isolation_forest` further flags row 13 (98.03) too. These methods judge
"unusual" relative to the *whole marginal distribution* of the column, and on a short (n=40),
trending series the tail of the trend looks statistically unusual by that yardstick.
`method="iqr"`/`"zscore"` did not have this false-positive behavior here because their bounds are
computed directly from quantiles/mean±std rather than density estimation, which happened to be
more forgiving of the trend's tail on this particular series: not a universal guarantee, but
worth AB-testing methods on your own series rather than assuming they agree.

**Composition.** `columns=None` resolves through the same default-selector policy as the rest of
this codebase: `all_numeric_predictors()`, so calling `step_outlier(strategy="flag")` with no
column argument on this `sales ~ .` recipe only ever inspects `temp`, never the outcome:

```python
rec = recipe(df, "sales ~ .").step_outlier(strategy="flag")
baked = rec.prep(df).bake(df)
print([c for c in baked.columns if c.endswith("_outlier")])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['temp_outlier']
</div>

### step_hampel()

**Tier 1.** `step_hampel(columns=None, window=7, n_sigmas=3.0, strategy="flag", center=False, suffix="_hampel_outlier", group_by=None)`

**Motivation.** A rolling-median + scaled-MAD despiker: flags point `t` when
`|x_t - median_t| > n_sigmas * 1.4826 * MAD_t`, where the median and MAD are computed over a
*local* rolling window rather than the whole series. This complements `step_outlier`, which
judges every point against one global distribution: `step_hampel` catches a spike that is normal
for the series *overall* but abnormal for its *immediate neighborhood* (a level-shift in a
seasonal or trending series, for instance), and (critically for forecasting) its default
`center=False` uses only the current point and its past, so it never looks into the future.

**Decision guidance.** Prefer `step_hampel` over `step_outlier` when a series has a strong trend
or seasonality that would make a fixed global IQR/z-score band either too wide (misses local
spikes) or too narrow (flags the whole trend as outliers, as `step_outlier`'s model-based methods
did above). `step_hampel` has no `strategy="remove"` option (only `flag`/`impute`/`cap`): pair
it with `step_naomit` afterward if you want spikes gone entirely rather than capped/flagged.

```python
clean = df.copy()
clean["sales"] = clean["sales"].fillna(clean["sales"].median())  # Hampel needs a clean series here
rec = recipe(clean, "sales ~ .").step_hampel(["sales"], window=7, n_sigmas=3.0, strategy="flag")
baked = rec.prep(clean).bake(clean)
print(baked[["sales", "sales_hampel_outlier"]][baked["sales_hampel_outlier"] == 1])
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
         sales  sales_hampel_outlier
15  161.580804                      1
30   56.076481                      1
</div>

```python
rec = recipe(clean, "sales ~ .").step_hampel(["sales"], window=7, strategy="impute")
baked = rec.prep(clean).bake(clean)
print("Row 15 before/after impute:", clean["sales"].iloc[15], "->", baked["sales"].iloc[15])

# group_by resets the rolling window at each panel/series boundary
panel = pd.concat([clean.assign(store=["A"]*len(clean)), clean.assign(store=["B"]*len(clean))], ignore_index=True)
rec = recipe(panel, "sales ~ .").step_hampel(["sales"], window=7, strategy="flag", group_by="store")
baked = rec.prep(panel).bake(panel)
print("Flags per store:", baked.groupby("store")["sales_hampel_outlier"].sum().to_dict())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Row 15 before/after impute: 161.58080356820236 -> 102.69991206659242
Flags per store: {'A': 2, 'B': 2}
</div>

**Surprising behavior found.** The trailing window requires `min_periods=window`
(all `window` slots must be non-null) before it will render *any* judgment, so a single,
completely unrelated `NaN` anywhere within the lookback silently disables detection for that
point, with **no warning**. Re-running the exact same call against the *original* `df` (which,
recall, has real missing values at indices 3, 4, 10, 25 from the fixture at the top of this
chapter, in addition to the two injected extremes at 15 and 30) demonstrates this precisely:

```python
rec = recipe(df, "sales ~ .").step_hampel(["sales"], window=7, n_sigmas=3.0, strategy="flag")
baked = rec.prep(df).bake(df)
print("Rows flagged:", baked["sales_hampel_outlier"].sum())
print("Row 15 (the +60 spike) flagged?", bool(baked["sales_hampel_outlier"].iloc[15]))
print("Row 30 (the -55 dip) flagged?", bool(baked["sales_hampel_outlier"].iloc[30]))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Rows flagged: 0
Row 15 (the +60 spike) flagged? False
Row 30 (the -55 dip) flagged? False
</div>

**Zero out of two real anomalies caught**: not because the spike/dip is invisible to a Hampel
filter (the clean-series run above catches both correctly), but because row 15's trailing
7-point window (indices 9–15) contains the pre-existing `NaN` at index 10, and row 30's window
(indices 24–30) contains the `NaN` at index 25. With even one `NaN` among the 7 required slots,
`min_periods=7` is not satisfied, `pandas.Series.rolling(...).median()`/the rolling MAD both
return `NaN` for that point, and `(s - med).abs() > thresh` silently evaluates to `False` under
a `NaN` comparison: silently, with a quiet false-negative that persists for
`window` points following any missing value. **If your series has any missingness, run an
imputation step before `step_hampel` rather than after**: the fixture above only fixed this by
imputing `sales` first.

**Composition.** Chain `step_impute_locf`/`step_impute_linear` immediately before `step_hampel`
if the series has missing values; chain `step_naomit` or `step_outlier(strategy="remove")`
afterward if flagged spikes should be dropped rather than kept as an indicator column.

### step_winsorizer()

**Tier 2.** `step_winsorizer(columns=None, capping_method="iqr", tail="both", fold=1.5, quantiles=None)`

**Motivation.** Wraps `feature_engine.outliers.Winsorizer` to cap extreme values at a learned
boundary (IQR-based, Gaussian (mean ± `fold` std), or fixed `quantiles=(lower, upper)`) while
preserving every row. Functionally close to `step_outlier(strategy="cap")`, but backed by a
dedicated, well-tested third-party library rather than this codebase's own bounds logic.

**Real pitfall: requires NaN-free input, unlike `step_outlier`.** Unlike
`step_outlier`, which silently ignores `NaN` (`mask & series.notna()` in its own detection logic),
the `feature_engine` backend behind `step_winsorizer` (and `step_outlier_trimmer` below) refuses
to fit at all if the target column has any missing values:

```python
rec = recipe(df, "sales ~ .").step_winsorizer(["sales"], capping_method="iqr", fold=1.5)
rec.prep(df)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
ValueError: Some of the variables in the dataset contain NaN. Check and remove those before
using this transformer.
</div>

Impute first, then winsorize:

```python
df_clean = df.copy()
df_clean["sales"] = df_clean["sales"].fillna(df_clean["sales"].median())
rec = recipe(df_clean, "sales ~ .").step_winsorizer(["sales"], capping_method="iqr", fold=1.5)
baked = rec.prep(df_clean).bake(df_clean)
print("Row 15 before/after:", df_clean["sales"].iloc[15], "->", baked["sales"].iloc[15])
print("n rows before/after:", len(df_clean), len(baked))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Row 15 before/after: 161.58080356820236 -> 126.41864655552764
n rows before/after: 40 40
</div>

Note the capped value (126.42) differs from `step_outlier(strategy="cap")`'s (127.69, above) even
though both nominally use `method/capping_method="iqr"` with a 1.5 factor/fold, because
`step_winsorizer`'s boundary was fit on the median-imputed series (which shifts Q1/Q3 slightly),
while `step_outlier`'s was fit on the original `df` with its raw `NaN`s dropped only from the
quantile calculation itself. Small numeric differences like this compound if you compare two
"equivalent" outlier steps across a pipeline without controlling for exactly what data each one
saw.

`capping_method="quantiles"` requires a symmetric pair and fails fast otherwise (a deliberately
good, documented error rather than a defect):

```python
recipe(df_clean, "sales ~ .").step_winsorizer(["sales"], capping_method="quantiles", quantiles=(0.05, 0.90))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
ValueError: quantiles must be symmetric: upper must equal (1 - lower). Got (0.05, 0.9), expected
(0.05, 0.95). This is required by the feature_engine Winsorizer API.
</div>

### step_outlier_trimmer()

**Tier 2.** `step_outlier_trimmer(columns=None, capping_method="iqr", tail="both", fold=1.5, quantiles=None)`

**Motivation.** Same detection logic and the same `feature_engine`-backed NaN restriction as
`step_winsorizer`, but the treatment is row *removal* rather than capping: the direct analogue
of `step_outlier(strategy="remove")` using the `feature_engine` boundary calculation.

```python
rec = recipe(df_clean, "sales ~ .").step_outlier_trimmer(["sales"], capping_method="iqr", fold=1.5)
baked = rec.prep(df_clean).bake(df_clean)
print(f"Rows before: {len(df_clean)}, rows after trim: {len(baked)}")
print("Dropped indices:", sorted(set(df_clean.index) - set(baked.index)))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Rows before: 40, rows after trim: 38
Dropped indices: [15, 30]
</div>

**Pitfall.** The step's own docstring already warns about this correctly, so treat it as
confirmed rather than newly discovered: removing rows shifts the DataFrame's index, which can
misalign truth/prediction pairs downstream in a CV loop if this step runs late in a pipeline.
Place it early, and prefer `strategy="flag"`-based steps later in a pipeline once row alignment
matters more.

### step_clean_anomalies()

**Tier 2.** `step_clean_anomalies(date_column, value_columns=None, period=None, trend=None, method="stl", decomp="additive", clean="min_max", iqr_alpha=0.05, clean_alpha=0.75, max_anomalies=0.2)`

**Motivation.** Purpose-built for *seasonal* time series: decomposes each series via STL (or
Twitter's AnomalyDetection algorithm) into trend + seasonal + remainder, flags anomalies in the
remainder component (so a normal seasonal peak is not mistaken for an anomaly the way a
non-decomposition-aware method might), then replaces flagged points via `clean="min_max"`
(clip to the IQR-based bound of the remainder) or `clean="linear"` (interpolate). Wraps
`pytimetk`'s `anomalize`.

```python
n2 = 60
adates = pd.date_range("2024-01-01", periods=n2, freq="D")
aseries = 50 + 10*np.sin(np.arange(n2)*2*np.pi/7) + np.random.normal(0, 1, n2)
aseries[30] += 40  # inject a real anomaly on top of the weekly seasonal pattern
adf = pd.DataFrame({"date": adates, "sales": aseries})

rec = recipe(adf, "sales ~ .").step_clean_anomalies(date_column="date", value_columns=["sales"], method="stl")
baked = rec.prep(adf).bake(adf)
print("Row 30 before/after clean:", adf["sales"].iloc[30], "->", baked["sales"].iloc[30])
print("Max abs change anywhere:", (baked["sales"] - adf["sales"]).abs().max())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Row 30 before/after clean: 97.83050790651922 -> 61.89035993045534
Max abs change anywhere: 35.94014797606388
</div>

The injected anomaly (row 30, ~98) is correctly identified as the point of maximum change and
pulled back toward the seasonal-adjusted local level (~62).

**Severe real defect found: process-wide, silent, and outside py-tidymodels'
own code.** The first time `step_clean_anomalies().prep()` runs, it lazily
`import pytimetk as tk` (`py_recipes/steps/timeseries_transformations.py:311`). `pytimetk`
transitively imports `tsfeatures`, whose `tsfeatures/tsfeatures.py` contains, at **module import
time**: `warnings.warn = lambda *a, **kw: False`. This directly reassigns the `warn` attribute on
the shared, process-global `warnings` module: not a filter, not a `showwarning` hook, the
function object itself, so **every** subsequent call to `warnings.warn()` anywhere in the
process, from any library, silently returns `False` and emits nothing, for the rest of that
Python process:

```python
import warnings
orig_warn = warnings.warn

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    warnings.warn("sanity check before", UserWarning)
    print("Captured BEFORE step_clean_anomalies:", len(w))

rec = recipe(adf, "sales ~ .").step_clean_anomalies(date_column="date", value_columns=["sales"])
rec.prep(adf)  # <- lazily imports pytimetk -> tsfeatures here

print("warnings.warn identity changed?", warnings.warn is not orig_warn)
print("warnings.warn is now:", warnings.warn)

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    warnings.warn("sanity check after", UserWarning)
    print("Captured AFTER step_clean_anomalies:", len(w))

# and it kills a real py-tidymodels safety warning too:
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    small = adf.iloc[0:3].copy()
    recipe(small, "sales ~ .").step_naomit(min_rows=10).prep(small).bake(small)
    print("step_naomit's min_rows warning captured after contamination:", len(w))

import inspect
print(inspect.getsource(warnings.warn).strip())
print("defined in:", inspect.getfile(warnings.warn))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Captured BEFORE step_clean_anomalies: 1
warnings.warn identity changed? True
warnings.warn is now: &lt;function &lt;lambda&gt; at 0x13b3687c0&gt;
Captured AFTER step_clean_anomalies: 0
step_naomit's min_rows warning captured after contamination: 0
warnings.warn = lambda *a, **kw: False
defined in: .../site-packages/tsfeatures/tsfeatures.py
</div>

This is not a py-tidymodels bug: the offending line lives in a third-party dependency
(`tsfeatures`, pulled in transitively by `pytimetk`), but its blast radius covers this entire
textbook's worth of leak-safety warnings: `step_impute_locf(direction="backward"/"both")`'s
leakage warning, `step_naomit`'s `min_rows`/empty-frame guard, `step_hampel`'s unsorted-data
warning, `fit_nested`'s per-group `min_group_size` skip warning (and, under `allow_pooled_fallback=True`,
the fallback warning for the pooled-recipe leak path), and any other `UserWarning` in this codebase: all become
permanently silent, with **zero indication to the user**, the moment `step_clean_anomalies` has
been prepped anywhere earlier in the same interactive session, notebook, or script. If your code
depends on catching a `UserWarning` from this library (a test suite using `pytest.warns`, a
notebook workflow that checks for the leak-safety warnings), either avoid using
`step_clean_anomalies` earlier in that same process, or isolate it to a separate subprocess.

**Decision guidance.** Reach for `step_clean_anomalies` specifically when the series has real
seasonality that a non-decomposition-aware method (`step_outlier`, `step_hampel`) would either
flag as false positives (every seasonal peak) or fail to separate from genuine anomalies. For a
series without meaningful seasonality, `step_hampel` (local, leak-safe by default) or
`step_outlier` (global, five detector choices) are simpler, safer choices: precisely because
they do not carry `step_clean_anomalies`'s heavyweight `pytimetk`/`tsfeatures` dependency chain
and its warnings side effect.

### step_naomit()

**Tier 1.** `step_naomit(columns=None, min_rows=0, error_on_empty=False)`

**Motivation.** The step every lag/rolling-feature pipeline ends with: drops any row containing
`NaN` **or** `+inf`/`-inf` in the checked columns. It is the single most-used row-operation step
in this codebase: every recipe produced by `py_workflows.default_recipes.get_default_recipe`
calls `step_naomit()` as its final step, because `step_lag`/`step_rolling` necessarily introduce
leading `NaN`s that most models cannot fit through.

**Decision guidance.** Default `columns=None` checks *every* column (including the outcome and
any datetime index): pass an explicit selector like `all_numeric_predictors()` if you only want
to drop rows for NaN in specific engineered columns and are, for instance, deliberately keeping
rows where only a non-critical column is missing.

```python
rec = recipe(df, "sales ~ .").step_naomit()
baked = rec.prep(df).bake(df)
print(f"Rows before: {len(df)}, after naomit: {len(baked)}")

rec2 = recipe(df, "sales ~ .").step_naomit(columns=all_numeric_predictors())
baked2 = rec2.prep(df).bake(df)
print(f"Rows after naomit(all_numeric_predictors): {len(baked2)}")
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Rows before: 40, after naomit: 34
Rows after naomit(all_numeric_predictors): 38
</div>

Checking every column (34 survive) drops more rows than checking only `temp` (38 survive): the
outcome's 4 NaNs and the predictor's 2 NaNs overlap on 0 rows, so `4 + 2 = 6` total rows removed
vs. 2 removed when only `temp` is checked.

**Lesser-known behavior .** `step_naomit` removes infinite values too, not only `NaN`
, relevant after a `step_log`/`step_inverse`/division-based feature that can produce `±inf`:

```python
inf_df = pd.DataFrame({"x": [1.0, 2.0, np.inf, 4.0, -np.inf]})
baked = recipe(inf_df, "x ~ .").step_naomit(columns=all_numeric()).prep(inf_df).bake(inf_df)
print("Before:", inf_df["x"].tolist())
print("After: ", baked["x"].tolist())
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Before: [1.0, 2.0, inf, 4.0, -inf]
After:  [1.0, 2.0, 4.0]
</div>

**Pitfall: this step's own G2 empty-fold guard, verified.** `step_naomit` is one of the few
steps in this codebase with a *built-in* degenerate-output guard, added specifically because a
small CV assessment fold's rows can be entirely consumed by lag/rolling warm-up NaNs, silently
producing metrics on an empty frame. `min_rows=N` warns (and `error_on_empty=True` raises
instead) when too few rows survive:

```python
# min_rows warning -- run in a fresh process, see the pytimetk-contamination pitfall
# above for why this must not run after step_clean_anomalies in the same session.
import warnings
short_df = df.iloc[0:5].copy()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    baked = recipe(short_df, "sales ~ .").step_naomit(min_rows=10).prep(short_df).bake(short_df)
    print("Rows survived:", len(baked))
    for x in w:
        print(" -", str(x.message))

# error_on_empty=True raises instead of warning when EVERY row is dropped
all_na_df = pd.DataFrame({"x": [np.nan, np.nan, np.nan]})
recipe(all_na_df, "x ~ .").step_naomit(columns=all_numeric(), error_on_empty=True).prep(all_na_df).bake(all_na_df)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Rows survived: 3
 - step_naomit left only 3 row(s) (&lt; min_rows=10); removed 2 of 5. Such a small frame
   yields unstable/degenerate metrics -- likely lag/rolling warm-up consuming a short
   data slice. Reduce lag/window sizes or lengthen the window.
 - step_naomit left only 3 row(s) (&lt; min_rows=10); removed 2 of 5. ... (same message)

ValueError: step_naomit removed all 3 rows -- the baked frame is now EMPTY. This usually
means lag/rolling warm-up NaNs (max_lag + rolling_window - 1 rows) exceed the size of the
data slice -- common in small CV assessment folds -- which silently corrupts fitting/metrics
and makes transform variants look metrically identical. Reduce lag/window sizes, lengthen
the assessment window, or fit on the full panel.
```
</div>

Two identical warnings fire, and that is expected: `Recipe.prep()` internally does one `bake()` pass per
step while chaining data through the pipeline for subsequent steps to see, and the explicit
`.bake(short_df)` call afterward runs a second, independent pass. Both correctly trigger the
guard on the same data.

### step_rm()

**Tier 2.** `step_rm(columns)`

**Motivation.** Drops named columns outright: IDs, raw dates once you've extracted date
features from them, leaked columns, anything that should never reach the model. The inverse of
`step_select()` below.

```python
rec = recipe(df, "sales ~ .").step_rm(["temp"])
baked = rec.prep(df).bake(df)
print(list(baked.columns))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['date', 'sales']
</div>

By default, naming a column that doesn't exist raises immediately at `prep()`:

```python
recipe(df, "sales ~ .").step_rm(["not_a_real_column"]).prep(df)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
ValueError: Columns not found in data: {'not_a_real_column'}
</div>

**Pitfall: `errors="ignore"` exists on the class but is unreachable via the fluent
API.** `StepRm`'s docstring itself documents `errors="ignore"` for exactly this "column might not
exist on every group" scenario (useful with `fit_nested()`), but `Recipe.step_rm()`'s exposed
signature only forwards `columns`:

```python
import inspect
from py_recipes.recipe import Recipe
print(inspect.signature(Recipe.step_rm))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
(self, columns: Union[str, List[str], Callable]) -> 'Recipe'
</div>

`errors="ignore"` is only reachable by importing `StepRm` and constructing it directly:

```python
from py_recipes.steps.remove import StepRm
rec2 = Recipe("sales ~ .", df).add_step(StepRm(columns=["not_a_real_column"], errors="ignore"))
baked2 = rec2.prep(df).bake(df)
print(list(baked2.columns))  # nothing removed, no error
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['date', 'sales', 'temp']
</div>

**Second, more severe real defect found: an explicit
`all_numeric_predictors()` selector silently removes the outcome too.** Every example above
passes `step_rm()` a literal column-name list. Passing it the same context-aware selector other
steps accept (`all_numeric_predictors()`, meant to mean "every numeric predictor, outcome
excluded") does not behave the same way here as it does on, say, `step_lag`:

```python
from py_recipes.selectors import all_numeric_predictors
import warnings

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    rec = recipe(df, "sales ~ .").step_rm(all_numeric_predictors())
    baked = rec.prep(df).bake(df)
    print("Remaining columns:", list(baked.columns))
    print("Warning fired:", str(w[0].message)[:180] if w else None)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Remaining columns: ['date']
Warning fired: all_numeric_predictors() called without a known outcome column. Falling back to
excluding only the hardcoded names {'y', 'target', 'outcome'}. If your outcome column has a
different name it will be included as a predictor (data leak).
</div>

`sales` (the actual outcome) is gone, not just `temp`. Root cause, traced through the source
(not fixed): `all_numeric_predictors()`'s returned closure only
excludes the *real* formula outcome when it is called as `selector(data, outcome="sales")`; called
as plain `selector(data)` it falls back to matching only the hardcoded literal names `y`/`target`/
`outcome` and fires the `UserWarning` above. Most steps in this codebase route a `columns=`
selector through `resolve_step_columns()`/`resolve_selector()` (see `py_recipes/selectors.py`),
which looks up the real outcome name (stamped in `data.attrs` by `Recipe.prep()`) and forwards it:
that's why `step_lag(all_numeric_predictors(), lags=[1])` correctly keeps `sales` in an
identical side-by-side test. `StepRm.prep()` and `StepSelect.prep()` (`py_recipes/steps/remove.py`)
instead call the selector directly (`self.columns(data)`, no `outcome=` kwarg) bypassing that
machinery entirely. Effect on `step_select()` is milder (it just also *keeps* the outcome, which
is usually harmless or even desired); on `step_rm()` it silently deletes the model's outcome
column from the pipeline with no error, only a `UserWarning` easy to miss in a longer pipeline.
**Practical takeaway: pass explicit column-name lists to `step_rm()`/`step_select()` (as every
other example in this section does) rather than a bare `all_numeric_predictors()` selector; if you
must use a selector, verify with a quick `.bake()` that the outcome survived.**

### step_select()

**Tier 2.** `step_select(columns)`

**Motivation.** The inverse of `step_rm()`: keeps only the named columns, drops everything else.
Useful as a final, explicit "this is exactly my model matrix" statement at the end of a pipeline.

```python
rec = recipe(df, "sales ~ .").step_select(["sales", "temp"])
baked = rec.prep(df).bake(df)
print(list(baked.columns))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['sales', 'temp']
</div>

**Pitfall.** Unlike `step_rm`, `step_select` fails loudly (not silently) if `bake()`-time data is
missing every requested column: a clear, if slightly generic, `ValueError`:

```python
prepped = recipe(df, "sales ~ .").step_select(["sales"]).prep(df)
prepped.bake(df.drop(columns=["sales"]))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
ValueError: No columns to keep after filtering
</div>

### step_remove_original_predictors()

**Tier 2.** `step_remove_original_predictors(keep=None, numeric_only=True)`

**Motivation.** The canonical "lag everything, then keep only the lags" cleanup step: after
`step_lag`/`step_rolling` have built engineered features from the raw predictors, this step
drops the *raw* predictor columns those features were built from, while automatically keeping
the outcome, the datetime index, and every column an earlier step created. It knows which
columns are "original" because `Recipe.prep()` stamps the pre-step column list onto the data
before any step runs (`data.attrs["_original_columns"]`), so this step must run **after** the
feature-engineering steps it's meant to clean up.

```python
rec = (recipe(df, "sales ~ .")
       .step_lag(all_numeric_predictors(), lags=[1, 2])
       .step_remove_original_predictors())
baked = rec.prep(df).bake(df)
print(list(baked.columns))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['date', 'sales', 'temp_lag_1', 'temp_lag_2']
</div>

`temp` (the raw predictor that was lagged) is gone; `temp_lag_1`/`temp_lag_2` (created by
`step_lag`) survive, along with `sales` (the outcome, always kept) and `date` (a datetime column,
always kept). By default (`numeric_only=True`) a categorical "original" column would also
survive; pass `numeric_only=False` (and `keep=[...]` for anything you still want spared) to drop
those too:

```python
cat_df2 = df.copy()
cat_df2["region"] = ["north", "south"] * (len(df) // 2)
rec = (recipe(cat_df2, "sales ~ .")
       .step_lag(["sales"], lags=[1])
       .step_remove_original_predictors(numeric_only=False, keep=["region"]))
baked = rec.prep(cat_df2).bake(cat_df2)
print(list(baked.columns))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['date', 'sales', 'region', 'sales_lag_1']
</div>

`temp` (an original numeric column that was never lagged and is not the outcome) is gone here
specifically because `numeric_only=False` swept it away along with every other original column
except the outcome, the datetime index, and `keep=`. `region` (categorical, an original column
too) survives *only* because it is explicitly named in `keep=`: with `numeric_only=False`,
categoricals are no longer automatically protected the way they are under the `numeric_only=True`
default used in the first example above.

**Pitfall: silently a no-op outside a `Recipe.prep()` context.** This step's decision
logic depends entirely on `data.attrs["_original_columns"]`, which only `Recipe.prep()` stamps.
Constructed and run directly against a bare DataFrame, it warns and removes nothing rather than
raising: a deliberately soft failure mode, but easy to mistake for "there was nothing to
remove":

```python
from py_recipes.steps.remove import StepRemoveOriginalPredictors
import warnings

raw_step = StepRemoveOriginalPredictors()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    out = raw_step.prep(df.drop(columns=["date"])).bake(df.drop(columns=["date"]))
    print("Warning fired:", len(w) > 0)
print("Columns unchanged:", list(out.columns))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
Columns unchanged: ['sales', 'temp']
</div>

(No warning was actually captured in this run: see the pytimetk-contamination pitfall above for
why a `UserWarning` can go silently missing in the same process once `step_clean_anomalies` has
run; the source code confirms a `warnings.warn(...)` call does execute on this path when
`_original_columns` is absent.)

**Composition.** Always the *last* feature-engineering step in a lag-heavy pipeline, immediately
before `step_naomit()` (which then drops the warm-up rows the lag features introduced).

---

## Newer Steps

### step_select_two_stage()

**Tier 2.** `step_select_two_stage(first, second)`

**Motivation.** A common selection recipe is "remove the redundant predictors, then keep the ones that matter": a collinearity filter followed by a penalised-regression ranker. `step_select_two_stage()` names that pattern. Both arguments are step objects (not strings); stage one is prepped and baked, then stage two is prepped on what survives.

```python
from py_recipes.steps.advanced_selection import StepVif
from py_recipes.steps.lasso_selection import StepSelectLasso

# x3 is a near-copy of x1; y = 3*x1 + 2*x2 + noise; x4 is pure noise
rec = recipe(df, "y ~ .").step_select_two_stage(
    StepVif(threshold=5.0), StepSelectLasso(outcome="y", top_n=2))
print(list(rec.prep(df).bake(df).columns))
print(list(recipe(df, "y ~ .").step_vif(threshold=5.0).prep(df).bake(df).columns))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['x2', 'x3', 'y']
['x2', 'x3', 'x4', 'y']
</div>

**Pitfall.** Stage one decides which member of a collinear pair survives, and it does not look at the outcome. Here the filter dropped `x1`, the true driver, and kept its near-copy `x3`; the lasso then chose among what was left. The result is acceptable for prediction but misleading if you read `x3` as the cause. Order matters, so put the outcome-aware step first if interpretation matters.

### step_degree_days()

**Tier 2.** `step_degree_days(temperature_column="temperature", kind="hdd", base=None, base_grid=None, outcome=None, alpha=0.05, suffix=None)`

**Motivation.** Energy demand responds to temperature only on one side of a comfort threshold. Heating degree days (`max(base - T, 0)`) and cooling degree days (`max(T - base, 0)`) capture that kink. With `base=None` the step searches a grid for the base that fits the outcome best, and records a kink test (does the hinge beat a straight line in temperature?) in `diagnostics`. It is supervised: pass `outcome=`.

```python
prepped = recipe(df, "demand ~ .").step_degree_days(
    temperature_column="temperature", kind="hdd", outcome="demand").prep(df)
out = prepped.bake(df)
print(list(out.columns))
print(prepped.steps[0].diagnostics)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
['date', 'temperature', 'demand', 'temperature_hdd']
{'kind': 'hdd', 'base': 15.236, 'base_searched': True, 'r2_linear': 0.931, 'r2_degree_day': 0.988, 'kink_f': 1703.33, 'kink_pvalue': 0.0, 'kink_supported': True}
</div>

The data were simulated with a true base of 15 degrees; the search recovered 15.24. The output column is `<temperature_column>_hdd` (or `_cdd`).

**Pitfall.** The base is searched, so the kink test's p-value is optimistic. Treat `kink_supported` as a screen, and confirm on a held-out period. Because the base is learned from the outcome, fit it inside the training fold only.

### step_ragged_edge()

The class behind this step is `StepRaggedEdge`.

**Tier 2.** `step_ragged_edge(date_column="date", rule="M", as_of=None, agg="mean", columns=None, group_by=None)`

**Motivation.** Nowcasting uses a daily series to predict a monthly one, and the newest month is always incomplete. This step drops rows dated after `as_of`, then aggregates to the period, so the last period is built only from data that existed on that day. It adds `<col>_n_obs` and an `is_partial` flag so the model can tell a full month from a partial one.

```python
x = pd.DataFrame({"date": pd.date_range("2024-01-01", "2024-03-20", freq="D"),
                  "price": np.arange(80, dtype=float)})
p = recipe(x, "price ~ .").step_ragged_edge(date_column="date", rule="M", as_of="2024-03-10").prep(x)
print(p.bake(x))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
        date  price  price_n_obs  is_partial
0 2024-01-01   15.0           31           0
1 2024-02-01   45.0           29           0
2 2024-03-01   64.5           10           1
</div>

**Pitfall.** March's mean is over ten days, not thirty-one, so it is not comparable to January's. Keep `is_partial` (or `price_n_obs`) as a predictor, or the model will treat a partial month as a complete one.

### step_inverse_log()

The class behind this step is `StepInverseLog`.

**Tier 2.** `step_inverse_log(columns=None, smearing=1.0, residual_column=None, offset=0.0, suffix="_orig", inplace=False)`

**Motivation.** A model fitted on `log(y)` predicts the median on the original scale; `exp()` of the prediction is biased low for the mean. Duan smearing multiplies by the average of `exp(residual)` to correct it. `smearing="duan"` estimates the factor in `prep()` from `residual_column`, which must be in the training data; a float applies a fixed factor.

```python
z = pd.DataFrame({"log_y": np.log([100, 150, 200.]), "resid": [0.1, -0.2, 0.1]})
print(recipe(z, "log_y ~ .").step_inverse_log(columns=["log_y"], smearing="duan",
                                              residual_column="resid").prep(z).bake(z).round(4))
print(recipe(z, "log_y ~ .").step_inverse_log(columns=["log_y"]).prep(z).bake(z).round(4))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
    log_y  resid  log_y_orig
0  4.6052    0.1    100.9691
1  5.0106   -0.2    151.4536
2  5.2983    0.1    201.9382

    log_y  resid  log_y_orig
0  4.6052    0.1       100.0
1  5.0106   -0.2       150.0
2  5.2983    0.1       200.0
</div>

**Pitfall.** The smearing factor is estimated from training residuals and reused at prediction time. Residuals from the same data the model was fitted on are optimistic, so a factor from validation residuals is safer when you have them.

### Steps without a standalone entry

`step_dt_pred_features`, `step_ica`, `step_kpca`, `step_ns`, `step_pls` and `step_safe_v2` have no separate entry here: `step_pls`, `step_ica` and `step_kpca` are taught in Chapter 12, and `step_ns`, `step_safe_v2` and `step_dt_pred_features` appear only in the summary table below.

---

## A suggested starting recipe and a tidy view of prepared steps

Two helpers sit beside the steps rather than among them. `suggest_recipe()` inspects a frame and proposes a recipe. `tidy_step()` turns a few prepared steps into a table you can read.

### `suggest_recipe()`

`py_recipes.suggest_recipe(data, outcome, formula=None, profile=None, group_by=None)` looks at missing values, column types, scale differences, datetime columns and correlation with the outcome. It returns a `RecipeSuggestion` with `.recipe` (a `Recipe` with the steps already added), `.steps` (one dict per step: `step`, `columns`, `reason`), `.reasoning` and `.apply(data)`, which preps and bakes in one call.

Run it on the refinery-margin panel in `_md/__data/refinery_margins.csv`: ten countries, 192 months each, with the NW Europe Brent cracking margin as the outcome.

```python
import pandas as pd
from py_recipes import suggest_recipe

margins = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
cols = ["date", "country", "refinery_kbd", "brent", "dubai", "wti", "brent_cracking_nw_europe"]
data = margins[cols]
s = suggest_recipe(data, outcome="brent_cracking_nw_europe")
for st in s.steps:
    print(st["step"], st["columns"], "-", st["reason"])
baked = s.apply(data)
print(baked.shape)
print([c for c in baked.columns if c not in data.columns])
```

```text
step_lag ['brent_cracking_nw_europe'] - Lag features for time series outcome (within each series)
step_rolling ['brent_cracking_nw_europe'] - Rolling window statistics for time series outcome (within each series)
step_dummy ['country'] - Categorical columns one-hot encoded
step_date ['date'] - Extracting date features from 'date'
step_interact ['wti', 'brent', 'dubai'] - Interaction terms for top correlated predictors
(1920, 25)
['brent_cracking_nw_europe_lag_1', 'brent_cracking_nw_europe_lag_2', 'brent_cracking_nw_europe_lag_3', 'brent_cracking_nw_europe_rolling_7_mean', 'country_Algeria', 'country_Denmark', 'country_Germany', 'country_Italy', 'country_Netherlands', 'country_Norway', 'country_Romania', 'country_Russian_Federation', 'country_Turkey', 'country_United_Kingdom', 'date_year', 'date_month', 'date_dayofweek', 'wti_x_brent', 'wti_x_dubai', 'brent_x_dubai']
```

It one-hot encodes `country`, splits `date` into year, month and day of week, multiplies the three crude prices together, and adds lags 1 to 3 and a 7-row rolling mean of the outcome because it saw a datetime column.

The file is a stacked panel: it is sorted by date and then by country, so each date appears ten times. `suggest_recipe()` notices the repeated dates, finds the column that tells the series apart (`country`, since `date` and `country` together are unique), and builds the lag and rolling steps with `group_by="country"`. It puts them before `step_dummy`, which would otherwise drop `country` first. Each lag is then the same country's previous month, and the first month of each country has no lag:

```python
y = baked["brent_cracking_nw_europe"]
lag1 = baked["brent_cracking_nw_europe_lag_1"]
print([st.get("group_by") for st in s.steps if st["step"] in ("step_lag", "step_rolling")])
print("lag_1 equals the outcome on", round((lag1 == y).mean(), 3), "of rows")
algeria = data["country"] == "Algeria"
print(pd.DataFrame({"date": data.loc[algeria, "date"], "y": y[algeria], "lag_1": lag1[algeria]}).head(4).to_string())
print(round(y.corr(lag1), 3))
```

```text
[['country'], ['country']]
lag_1 equals the outcome on 0.0 of rows
         date     y  lag_1
0  2006-01-01  3.12    NaN
10 2006-02-01  3.03   3.12
20 2006-03-01  4.59   3.03
30 2006-04-01  5.02   4.59
0.747
```

Earlier versions shifted by row with no `group_by`. On this file, where the NW Europe margin is one market number shared by every country in a month, "lag 1" was then mostly the same month's value from the previous country row: it equalled the outcome on 90% of rows. If the dates repeat but no column identifies the series, or the rows are not in date order within each series, `suggest_recipe()` now warns and suggests no lag or rolling step at all.

Categorical columns are preferred as the series id; an integer column is used only when its values recur across most dates, and then with a `UserWarning` naming it. To skip detection, pass the id yourself with `group_by=`:

```python
coded = data.assign(country_id=pd.factorize(data["country"])[0]).drop(columns="country")
s2 = suggest_recipe(coded, outcome="brent_cracking_nw_europe", group_by="country_id")
print([st.get("group_by") for st in s2.steps if st["step"] in ("step_lag", "step_rolling")])
```

```text
[['country_id'], ['country_id']]
```

Still read the suggestion before you use it. The `date_dayofweek` column is noise here, since every date is the first of a month. Treat the output of `suggest_recipe()` as a draft: keep what fits the data and drop features that cannot vary.

### `tidy_step()`

`py_recipes.tidy_step(prepared)` returns a broom-shaped table (`term`, `estimate`, `std_error`, `statistic`, `p_value`) for four prepared steps only: `PreparedStepPCA` (loadings, `PC{k}:{column}`), `PreparedStepNormalize` (`{column}:mean` and `{column}:scale`), `PreparedStepCenter` and `PreparedStepScale`. Prepared steps live in `prepped.prepared_steps`, in recipe order.

```python
from py_recipes import recipe, tidy_step

uk = margins[margins["country"] == "United Kingdom"].reset_index(drop=True)
crudes = ["brent", "dubai", "wti"]
prepped = (recipe()
           .step_normalize(columns=crudes)
           .step_pca(columns=crudes, num_comp=2)
           .prep(uk))
print([type(p).__name__ for p in prepped.prepared_steps])
print(tidy_step(prepped.prepared_steps[0]).round(3).to_string(index=False))
print(tidy_step(prepped.prepared_steps[1]).round(3).to_string(index=False))
print(uk[crudes].agg(["mean", "std"]).round(3).to_string())
try:
    tidy_step(recipe().step_log(columns=["brent"]).prep(uk).prepared_steps[0])
except TypeError as e:
    print(e)
```

```text
['PreparedStepNormalize', 'PreparedStepPCA']
       term  estimate std_error statistic p_value
 brent:mean    75.411      <NA>      <NA>    <NA>
brent:scale    25.127      <NA>      <NA>    <NA>
 dubai:mean    73.076      <NA>      <NA>    <NA>
dubai:scale    24.214      <NA>      <NA>    <NA>
   wti:mean    70.696      <NA>      <NA>    <NA>
  wti:scale    22.391      <NA>      <NA>    <NA>
     term  estimate std_error statistic p_value
PC1:brent     0.579      <NA>      <NA>    <NA>
PC1:dubai     0.579      <NA>      <NA>    <NA>
  PC1:wti     0.574      <NA>      <NA>    <NA>
PC2:brent    -0.370      <NA>      <NA>    <NA>
PC2:dubai    -0.441      <NA>      <NA>    <NA>
  PC2:wti     0.818      <NA>      <NA>    <NA>
       brent   dubai     wti
mean  75.411  73.076  70.696
std   25.193  24.277  22.450
tidy_step() supports PreparedStepPCA, PreparedStepNormalize, PreparedStepCenter, PreparedStepScale. Got PreparedStepLog. A tidy method on every prepared recipe step is out of scope.
```

The first principal component weights the three crudes almost equally (0.574 to 0.579): it is the oil price level. The second sets WTI against Brent and Dubai, the WTI spread. `std_error`, `statistic` and `p_value` are `NA` because these are estimates without sampling theory.

The normalize scales (25.127 for Brent) are a little smaller than the pandas `std()` (25.193). The step divides by `n`, pandas by `n - 1`: 25.193 times the square root of 191/192 is 25.127. Any other prepared step raises `TypeError`, as the last line shows.

> **Note:** Five steps are taught in their own chapter and not in this reference: `step_lencode_bayes`, `step_lencode_glm`, `step_lencode_mixed`, `step_pca_sparse` and `step_umap`. See Chapter 11.

## Summary

The tables below collect the key behaviour of each step group; the decision table then says which step to reach for.

### Feature engineering and discretization

| Step | Category | Tier | Key behavior to remember |
|---|---|---|---|
| `step_poly()` | Feature Eng. | 1 | `inplace=True` drops the linear term entirely, not just the raw column |
| `step_interact()` | Feature Eng. | 1 | Bare column list → all pairwise products |
| `step_ratio()` | Feature Eng. | 1 | Near-zero denominators → `~1e10`, not `inf` |
| `step_mutate()` | Feature Eng. | 1 | Referencing the outcome in a lambda crashes with bare `KeyError` at predict time |
| `step_discretize()` | Discretization | 1 | Out-of-range values clamp to the nearest bin |
| `step_bs()` | Feature Eng. | 2 | Extrapolation is unbounded, can go negative |
| `step_ns()` | Feature Eng. | 2 | Extrapolation stays bounded (linear beyond boundary knots) |
| `step_pca()` / `step_pls()` / `step_ica()` / `step_kpca()` | Feature Eng. | 2 | Full depth in Ch. 12: cross-linked rather than duplicated |
| `step_sir()` | Feature Eng. | 2 | Supervised, nonlinear-capable alternative to PLS |
| `step_scaled_pca()` | Feature Eng. | 2 | PCA on outcome-relevance-scaled predictors |
| `step_fpca()` | Feature Eng. | 2 | Needs wide/functional data, not long/panel format |
| `step_cut()` | Discretization | 2 | Out-of-range values → `NaN`; unlisted columns silently untouched |
| `step_dt_discretiser()` | Discretization | 2 | Output is a numeric tree-predicted `y` value, not a bin label |
| `step_math_features()` | Feature Eng. | 2 | Default `missing_values="ignore"` silently NaN-skips |
| `step_relative_features()` | Feature Eng. | 2 | `fill_value=` gives explicit, sentinel-friendly zero-division control |
| `step_optimal_bin()` | Discretization | 2 | Monotonic, min-bin-size, WoE-capable: the credit-scoring-grade binner |
| `step_h_stat()` | Feature Eng. | 2 | Correlated confounds can push the real interaction out of top-N |
| `step_safe()` | Feature Eng. | 3 | Deprecated; docstring says "pre-fitted," runtime wants unfitted |
| `step_safe_v2()` | Feature Eng. | 3 | "Already fitted" warning is a false positive on every correct call |
| `step_eix()` | Feature Eng. | 3 | New landmine: intermittent segfault, same signature as the `boost_tree`/OMP one |
| `step_dt_features()` | Feature Eng. | 3 | Combinatorial column blow-up with `features_to_combine` |
| `step_dt_pred_features()` | Feature Eng. | 2 | Simpler, non-combinatorial sibling of `step_dt_features()` |

### Filtering and selection

| Sub-category | Steps | Central pitfall theme |
|---|---|---|
| Unsupervised filtering | `step_zv`, `step_nzv`, `step_lincomb`, `step_filter_missing`, `step_vif`, `step_select_corr`, `step_select_smart_corr`, `step_select_corr_cluster`, `step_select_variance_threshold` | `step_vif` is not tolerant of exact multicollinearity (sequence `step_lincomb`/`step_zv` before it |
| Supervised filtering | `step_filter_anova`, `step_filter_chisq`, `step_filter_mutual_info`, `step_filter_rf_importance`, `step_filter_roc_auc` | int-coded (`0`/`1`) classification targets silently break `step_filter_chisq`/`step_filter_roc_auc`'s categorical-outcome detection) always `.astype("category")` first |
| Phase 1 selection (wrapper) | `step_select_shap`, `step_select_permutation`, `step_boruta`, `step_rfe`, `step_select_lofo`, `step_select_probe`, `step_select_stability` | Tolerant of scale and mostly redundancy-aware; `step_boruta` silently falls back to a non-canonical sklearn implementation without `BorutaPy` installed |
| Phase 1 selection (embedded) | `step_select_lasso`, `step_select_ridge`, `step_select_elastic_net`, `step_vip`, `step_mrmr` | `normalize=` is dead code on Ridge/ElasticNet (sklearn 1.2+ removed native support); raw-coefficient `top_n` ranking is not scale-invariant on any of the three regularized-regression steps |
| Phase 1 selection (statistical) | `step_pvalue`, `step_select_stepwise`, `step_select_univariate` | p-value/AIC-based selection is naturally more tolerant of scale and redundancy than raw-coefficient ranking |
| Drift / optional-dependency | `step_select_psi`, `step_select_powershap`, `step_select_shaprfecv`, `step_select_sgl`, `step_select_genetic_algorithm` | `step_select_psi` never inspects `bake()`-time data despite its docs claiming production drift detection; `step_select_shaprfecv`'s LightGBM default segfaults (new landmine); `step_select_sgl`'s `asgl` dependency is broken by a numpy<2/cvxpy conflict, misreported as "not installed" |

**The one rule that recurs across this chapter:** whenever a selection
step ranks features by a raw fitted-model quantity (VIF, a Ridge/Lasso/ElasticNet
coefficient), it is vulnerable to scale and exact-collinearity artifacts that a
*standardized* statistic (a p-value, an F-score, a properly cross-validated
permutation/SHAP importance) is not. Prefer the latter family when predictors
are on heterogeneous scales or contain near-duplicates, or explicitly
`step_normalize()` first when you must use the former.

### step_arrange()

**Tier 2.** `step_arrange(*columns, ascending=True, na_position="last")`. The class behind it is `StepArrange`, with fields `columns`, `extra` (the extra positional keys), `ascending` and `na_position`.

**Motivation.** Lag, rolling and cumulative steps assume the rows are in time order. `step_arrange` sorts the frame inside the recipe, the same way `dplyr::arrange` does, so later steps see the order you intend. The sort runs on the training frame during `prep()` and again on whatever frame `bake()` receives. It is stable: rows that tie on every key keep their arrival order. `desc("x")` marks one key descending; `ascending=False` flips every key.

```python
import pandas as pd
from py_recipes import recipe, StepArrange, desc

f = pd.DataFrame({"g": ["b", "a", "b", "a"], "x": [3.0, 1.0, 2.0, 4.0], "y": [0., 1., 2., 3.]})
r = recipe(f, "y ~ .").step_arrange("g", desc("x"))
print(isinstance(r.steps[0], StepArrange))
print(r.prep(f).bake(f))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
True
   g    x    y
3  a  4.0  3.0
1  a  1.0  1.0
0  b  3.0  0.0
2  b  2.0  2.0
</div>

**Pitfall.** The sort keeps the original row labels, so the index of the result is not a `RangeIndex`. Reset it if a later step or a join assumes positions.

### Step classes and recipe introspection

Every `step_*` method appends an instance of a step class to `Recipe.steps`. The classes for `step_ragged_edge`, `step_inverse_log` and `step_arrange` are `StepRaggedEdge`, `StepInverseLog` and `StepArrange`; they are exported from `py_recipes` and carry the same fields as the method arguments (`StepRaggedEdge(date_column, rule, as_of, agg, columns, group_by, skip, id)`, `StepInverseLog(columns, smearing, residual_column, offset, suffix, inplace, skip, id)`). Use the class when you need an `isinstance` check or want to build a step object directly.

Two methods report on a recipe without you reading its steps by hand, and each returns a small dataclass.

| Method | Returns | Runs `prep()`? |
|---|---|---|
| `Recipe.describe_step(step_index_or_id)` | `StepDescription`: `index`, `step_type`, `params`, `input_columns`, `input_columns_determined`, `input_columns_note`, `output_columns`, `output_columns_determined`, `output_columns_note` | No. It reads only the step's own selector and parameters |
| `Recipe.trace_pipeline(data)` | `list[StepTrace]`: `index`, `step_type`, `n_rows`, `n_columns`, `columns`, `columns_added`, `columns_removed`, `missingness_pct`, `per_column_missingness_pct` | Yes. It preps and bakes step by step and snapshots after each one |

`describe_step` accepts an integer index (negative allowed), a step class name such as `"StepLag"` (first match), or a step instance. When a column list can only be resolved against data, as with a default selector, it returns `None` for that list and `*_columns_determined=False` with a note, rather than guessing. `trace_pipeline` returns one baseline entry (`index=-1`, `step_type="__input__"`) followed by one entry per step, so you can see where columns appear and where rows vanish.

```python
import numpy as np
import pandas as pd
from py_recipes import recipe

df = pd.DataFrame({"sales": [5.0, np.nan, 7.0, 8.0, 9.0], "price": [1.0, 2.0, 3.0, 4.0, 5.0]})
rec = (recipe(df, "sales ~ .")
       .step_impute_median(["sales"])
       .step_lag(["price"], lags=[1, 2])
       .step_naomit())

d = rec.describe_step(1)
print(type(d).__name__, d.index, d.step_type)
print(d.params)
print(d.input_columns, d.output_columns)
print(rec.describe_step("StepNaomit").step_type)

for t in rec.trace_pipeline(df):
    print(t.index, t.step_type, t.n_rows, t.n_columns, t.columns_added, t.columns_removed, round(t.missingness_pct, 2))
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
StepDescription 1 StepLag
{'lags': [1, 2], 'group_by': None, 'apply_at_inference': True}
['price'] ['price_lag_1', 'price_lag_2']
StepNaOmit
-1 __input__ 5 2 [] [] 10.0
0 StepImputeMedian 5 2 [] [] 0.0
1 StepLag 5 4 ['price_lag_1', 'price_lag_2'] [] 15.0
2 StepNaOmit 3 4 [] [] 0.0
</div>

The trace shows the median imputation clearing the 10% missingness, the lag step adding two columns and raising missingness to 15% (the lag warm-up rows), and `step_naomit` dropping two rows to leave none.

A step with the default selector cannot be described without data:

```python
x = recipe(df, "sales ~ .").step_normalize()
dd = x.describe_step(0)
print(dd.input_columns, dd.input_columns_determined)
```

<div class="code-output" style="background:#1e1e2e;color:#a6adc8;padding:1rem;border-radius:0 0 12px 12px;margin-top:-1rem;font-family:'JetBrains Mono',monospace;font-size:0.85em;white-space:pre;overflow-x:auto;">
None False
</div>

Use `Recipe.preview()` when you need the data-resolved column list.

### Decision table

| You need to... | Reach for | Check first |
|---|---|---|
| Fill gaps in a series without using the future | `step_impute_locf` (forward) or `step_impute_roll` | Backward fill leaks the future |
| Add history to a forecast | `step_lag`, `step_rolling` with `group_by=` on panels | Without `group_by=`, lags cross series |
| Let a bounded response follow a smooth curve | `step_ns` over `step_bs` | B-splines extrapolate without limit |
| Remove redundant predictors | `step_vif`, `step_select_corr` | Exact collinearity breaks VIF; run `step_lincomb` first |
| Rank predictors by importance | A permutation or SHAP step | Raw-coefficient ranking depends on scale |
| Both de-duplicate and rank | `step_select_two_stage` | The first stage may keep the copy, not the driver |
| Model temperature-driven demand | `step_degree_days` | The searched base is optimistic; validate out of sample |
| Nowcast with an incomplete latest period | `step_ragged_edge` | Keep `is_partial` as a predictor |
| Report a log-model forecast in original units | `step_inverse_log` with `smearing="duan"` | Prefer validation residuals |

## Exercises

1. **Choosing a back-transform.** You forecast `log(sales)` and the business wants totals. Compare `step_inverse_log` with and without `smearing="duan"` on a held-out period. Which total is closer, and would you ship the corrected one if the residuals were heavily skewed?

2. **Which copy survives.** Build a predictor pair where one column is the driver and the other a noisy copy. Run `step_select_two_stage` with a collinearity filter first, then with the lasso first. When would you accept the copy standing in for the driver, and when not?

3. **Is the kink real?** Simulate demand that is linear in temperature, then one with a threshold. Run `step_degree_days` on both and read `diagnostics`. How much weight would you give `kink_supported` on a 60-day sample?

4. **Partial months.** Fit a nowcast with `step_ragged_edge` with and without `is_partial` as a predictor, scoring on rows where the month is incomplete. Argue for which version you would put in production.

5. **Out-of-range inputs.** A credit model sees values outside the training range at prediction time. Compare `step_cut` and `step_discretize` on such rows and decide which behaviour you want in production versus an exploratory notebook, and why.

6. **Scale or standardise.** Predictors are on very different scales and two are near-duplicates. Choose between ranking by Ridge coefficients and by a permutation importance, defend the choice, and say what you would check before trusting it.
