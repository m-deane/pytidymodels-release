# Chapter 11: Likelihood encodings, sparse PCA and UMAP

Chapter 10 taught how to turn a categorical column into numbers with dummy and integer encoding, and Chapter 181 documents `step_target_encode`. Chapter 12 taught `step_pca` and its relatives. This chapter adds five recipe steps that none of them covers. Three are likelihood encodings: `step_lencode_bayes`, `step_lencode_glm` and `step_lencode_mixed` replace each level of a categorical column with a shrunken mean of the outcome. Two are embeddings of numeric columns: `step_pca_sparse` gives components with zero loadings, and `step_umap` gives a nonlinear projection.

The likelihood encodings are useful when a column has many levels and some of them are rare, so that one dummy column per level is wasteful and a raw level mean is unreliable. Sparse PCA is useful when you want components you can name. UMAP is useful when the structure in the predictors is not linear, and it costs far more than the others.

Every code block below was run against the library, and its output is printed underneath. The blocks share one session, so later blocks reuse earlier names.

## Learning Objectives

- Encode a categorical column with `step_lencode_bayes`, `step_lencode_glm` and `step_lencode_mixed`, and read the fitted map
- Explain how each encoding treats a rare level and a frequent one, and which argument controls the shrinkage
- Know what happens to unseen and missing levels at bake time, and how that differs from `step_target_encode`
- Keep the encodings leak-free by fitting them inside a workflow on training rows only
- Compare the loadings of `step_pca_sparse` with those of `step_pca`
- Use `step_umap` with a seed, and know its cost and its optional dependency

## The data: one frequent level, one rare level

The examples use a synthetic frame with a categorical column `region`. The level `north` has many rows and `island` has very few. The last 60 rows are held out as a test set.

```python
import warnings
import numpy as np
import pandas as pd
from py_recipes import recipe

warnings.simplefilter("ignore")
rng = np.random.default_rng(98)
sizes = {"north": 120, "south": 80, "east": 40, "west": 12, "island": 3}
effect = {"north": 2.0, "south": -1.0, "east": 0.5, "west": 4.0, "island": -6.0}
region = rng.permutation([name for name, n in sizes.items() for _ in range(n)])
x = rng.normal(size=len(region))
y = 10 + np.array([effect[r] for r in region]) + 1.5 * x + rng.normal(scale=3, size=len(region))
df = pd.DataFrame({"region": region, "x": x, "y": y})
train, test = df.iloc[:195].copy(), df.iloc[195:].copy()
levels = train.groupby("region")["y"].agg(n="count", raw_mean="mean")
grand = train["y"].mean()
print("rows", len(train), len(test), "| training grand mean", round(grand, 4))
```

```text
rows 195 60 | training grand mean 11.0395
```

## Three encodings side by side

The three steps have the same shape. `columns` names the categorical columns and `outcome` names a numeric outcome column. `outcome` has the default `""`, but it is required: `prep` raises without it. The signatures are `step_lencode_bayes(columns=None, outcome="", prior_count=5.0)`, `step_lencode_glm(columns=None, outcome="", alpha=1.0)` and `step_lencode_mixed(columns=None, outcome="")`.

When `columns` is omitted, every object, string or categorical column except the outcome is encoded. Each step overwrites the column in place with a float; it adds no new columns.

After `prep`, the fitted step is a `PreparedStepLencode` with a `mappings` dictionary (column, then level, then encoded value) and a `global_mean`. The block below fits all three, and `step_target_encode` from Chapter 181, on the training rows and puts the maps next to the row count and raw mean of each level.

```python
def lencode_map(rec, data, column="region"):
    step = rec.prep(data).prepared_steps[0]
    return pd.Series(step.mappings[column])

table = levels.copy()
table["bayes"] = lencode_map(recipe().step_lencode_bayes(["region"], outcome="y"), train)
table["glm"] = lencode_map(recipe().step_lencode_glm(["region"], outcome="y"), train)
table["mixed"] = lencode_map(recipe().step_lencode_mixed(["region"], outcome="y"), train)
encoder = recipe().step_target_encode(["region"], outcome="y").prep(train).prepared_steps[0].encoder
table["target"] = pd.Series(encoder.encodings_[0], index=encoder.categories_[0])

weights = table[["bayes", "glm", "mixed", "target"]].sub(grand).div(table["raw_mean"] - grand, axis=0)
weights.insert(0, "n", table["n"])
print(table.sort_values("n", ascending=False).round(4))
print(weights.sort_values("n", ascending=False).round(3))
```

```text
         n  raw_mean    bayes      glm    mixed   target
region                                                  
north   89   12.3535  12.2836  12.3266  12.3190  12.3445
south   61    8.8685   9.0329   8.8857   8.9505   8.8990
east    32   11.3548  11.3122  11.3118  11.3328  11.3479
west    11   13.3169  12.6052  13.0352  12.9096  13.1283
island   2    1.2172   8.2332   4.1237   6.5702   3.9887
         n  bayes    glm  mixed  target
region                                 
north   89  0.947  0.980  0.974   0.993
south   61  0.924  0.992  0.962   0.986
east    32  0.865  0.864  0.930   0.978
west    11  0.688  0.876  0.821   0.917
island   2  0.286  0.704  0.455   0.718
```

The raw mean of `island` rests on two rows. Used as a feature it would carry mostly noise, and each encoding pulls it toward the grand mean by a different rule. The second table converts each encoded value into the weight it puts on the raw level mean, `(encoded - grand) / (raw_mean - grand)`. A weight of 1 means the raw mean is used unchanged. A weight of 0 means the level is replaced by the grand mean. Read the table by row. For the frequent levels all four weights are close to 1, so the encodings barely differ. For the rare level they differ a lot. That is the choice you are making when you pick a step.

![Dot chart with one row per region, ordered from north (n=89) to island (n=2). A cross marks the raw level mean and four markers show the value from step_lencode_bayes, step_lencode_glm, step_lencode_mixed and step_target_encode, with a dashed line at the grand mean of 11.04. The markers sit on the cross for north, south and east. For island the raw mean is 1.22 and the encoded values run from 3.99 (target) and 4.12 (glm) to 6.57 (mixed) and 8.23 (bayes).](../images/ch98_encoder_shrinkage.png)

Figure: the first table above, one row per level. The fewer rows a level has, the further each encoder moves it from its raw mean toward the grand mean, and the encoders disagree most on `island`.

### `step_lencode_bayes`: a fixed prior count

The weight is `n / (n + prior_count)`. `prior_count` is the number of pseudo-observations at the grand mean that are added to each level. The default of 5 means a level with 5 rows is pulled halfway. The rule does not look at how noisy the outcome is. The first lines of the next code block check the formula and vary `prior_count`.

### `step_lencode_glm`: a ridge on one-hot levels

This step fits scikit-learn's `Ridge(alpha=alpha)` of the outcome on a one-hot of the column, then stores the fitted value for each level. Larger `alpha` shrinks more. The outcome must be numeric, and a 0/1 outcome is treated as a number: the encoded values are shrunken proportions. They are not log-odds. The name comes from R's embed package, but this is not a binomial GLM.

```python
check = levels["n"] / (levels["n"] + 5.0)
print("weights match n / (n + 5):", np.allclose(check, weights["bayes"]))
for prior_count in [0.5, 5.0, 50.0]:
    enc = lencode_map(recipe().step_lencode_bayes(["region"], outcome="y", prior_count=prior_count), train)
    print(prior_count, "island", round(enc["island"], 4), "north", round(enc["north"], 4))

binary = train.assign(high=(train["y"] > grand).astype(int))
enc = lencode_map(recipe().step_lencode_glm(["region"], outcome="high"), binary)
print("island share of high rows", binary.loc[binary["region"] == "island", "high"].mean(), "encoded", round(enc["island"], 4))

for label, rows in [("first 195 rows", train), ("first 200 rows", df.iloc[:200])]:
    for alpha in [0.0, 0.001]:
        enc = lencode_map(recipe().step_lencode_glm(["region"], outcome="y", alpha=alpha), rows)
        gap = (enc - rows.groupby("region")["y"].mean()).abs().max()
        print(label, "alpha", alpha, "largest gap to raw level mean", round(gap, 4))
```

```text
weights match n / (n + 5): True
0.5 island 3.1817 north 12.3461
5.0 island 8.2332 north 12.2836
50.0 island 10.6618 north 11.8808
island share of high rows 0.0 encoded 0.1591
first 195 rows alpha 0.0 largest gap to raw level mean 0.0
first 195 rows alpha 0.001 largest gap to raw level mean 0.0041
first 200 rows alpha 0.0 largest gap to raw level mean 0.0
first 200 rows alpha 0.001 largest gap to raw level mean 0.0041
```

> **Warning:** `alpha=0` is accepted but is not reliable. The one-hot columns and the ridge intercept are collinear, so the unpenalised solve is ill-conditioned. Whether the unpenalised solve lands on the raw level means depends on the linear-algebra build: this run returns them on both row sets, and an earlier run of the same code returned values 4.3 units away on the 200-row set. Keep `alpha` above zero.

### `step_lencode_mixed`: shrinkage estimated from the data

This step has no tuning argument. It estimates the within-level variance and the between-level variance by the method of moments, and uses the weight `n / (n + within_var / tau2)`, where `tau2` is the moment estimate of the variance between level means. When levels differ a lot compared with the noise, the weights are close to 1. When `tau2` is estimated as zero, every level gets the grand mean. It is a moment estimate. It does not fit a mixed model with statsmodels `MixedLM` or lme4, and it gives no standard errors. The leakage section below shows the zero-variance case on a column that has no relation to the outcome.

## Unseen and missing levels at bake time

A level that was not in the training rows bakes to the training grand mean in all three steps. A missing value stays missing. `step_target_encode` differs on the second point: it fills a missing value with the grand mean.

```python
new_rows = pd.DataFrame({"region": ["north", "atlantis", None], "x": [0.0, 0.0, 0.0]})
lencode = recipe().step_lencode_bayes(["region"], outcome="y").prep(train)
target = recipe().step_target_encode(["region"], outcome="y").prep(train)
print(pd.DataFrame({
    "region": new_rows["region"],
    "lencode_bayes": lencode.bake(new_rows)["region"].round(4),
    "target_encode": target.bake(new_rows)["region"].round(4),
}))
```

```text
     region  lencode_bayes  target_encode
0     north        12.2836        12.3445
1  atlantis        11.0395        11.0395
2      None            NaN        11.0395
```

> **Note:** Baking needs only the encoded column: `new_rows` has no outcome column. If the column can be missing at prediction time, impute it before a `step_lencode_*` step, or the model will receive `NaN`.

## How they differ from `step_target_encode`

`step_target_encode(columns, outcome, smooth="auto")` wraps scikit-learn's `TargetEncoder`. It also smooths level means toward the global mean, and with `smooth="auto"` scikit-learn chooses the amount. The likelihood encodings are separate implementations and do not replace it. The table sums up what the runs above showed.

| | Shrinkage rule | Knob | Unseen level | Missing value |
|---|---|---|---|---|
| `step_lencode_bayes` | `n / (n + prior_count)` | `prior_count` | grand mean | stays `NaN` |
| `step_lencode_glm` | ridge on one-hot levels | `alpha` | grand mean | stays `NaN` |
| `step_lencode_mixed` | moment estimate of variances | none | grand mean | stays `NaN` |
| `step_target_encode` | scikit-learn `TargetEncoder` | `smooth` | grand mean | grand mean |

- Use `step_lencode_bayes` when you want a rule you can state in one sentence and tune, for example "a level needs 20 rows before I trust it".
- Use `step_lencode_mixed` when you do not want to tune, and when you want a column with no signal to collapse to a constant.
- Use `step_lencode_glm` when you already think in ridge penalties. Keep `alpha` above zero.
- Use `step_target_encode` when you want scikit-learn's behaviour, including the fill for missing values.
- With a handful of well-populated levels, none of these is needed. Use `step_dummy` (Chapter 10).

```mermaid
flowchart TD
    A["Nominal predictor"] --> B{"Few, well-populated levels?"}
    B -->|yes| C["step_dummy()"]
    B -->|no| D{"Want a knob to tune?"}
    D -->|"prior_count"| E["step_lencode_bayes()"]
    D -->|"alpha"| F["step_lencode_glm()"]
    D -->|"none"| G["step_lencode_mixed()"]
    D -->|"sklearn smoothing, fills NaN"| H["step_target_encode()"]
    E --> I["Prep inside a workflow, on training rows only"]
    F --> I
    G --> I
    H --> I
```

## Leakage: fit the encoding on training rows only

These steps read the outcome. If they are prepped on all rows, each test row's outcome goes into the number that replaces its own level, and the test score is too good. Put the step in a recipe inside a workflow. The workflow preps the recipe on the rows passed to `fit` and only bakes the rows passed to `predict`.

```python
from py_parsnip import linear_reg
from py_workflows import workflow
from py_yardstick import rmse
from py_workflows.supervised_steps import _step_is_supervised

rec = recipe("y ~ region + x").step_lencode_mixed(["region"], outcome="y")
fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
fitted_step = fit.extract_preprocessor().prepared_steps[0]
print("map fitted on train only:", np.allclose(pd.Series(fitted_step.mappings["region"]).reindex(table.index), table["mixed"]))
pred = fit.predict(test)
print("test rows", len(pred), "columns", pred.columns.tolist())
print("test rmse", round(float(rmse(test["y"], pred[".pred"])["value"].iloc[0]), 4))

leaky = lencode_map(recipe().step_lencode_mixed(["region"], outcome="y"), df)
encoders = ["step_lencode_bayes", "step_lencode_glm", "step_lencode_mixed", "step_target_encode"]
print({name: _step_is_supervised(getattr(recipe(), name)(["region"], outcome="y").steps[0]) for name in encoders})
print({name: _step_is_supervised(getattr(recipe(), name)().steps[0]) for name in ["step_pca_sparse", "step_umap"]})
print("island, train only", round(table.loc["island", "mixed"], 4), "| prepped on all rows", round(leaky["island"], 4))
```

```text
map fitted on train only: True
test rows 60 columns ['.pred']
test rmse 2.7137
{'step_lencode_bayes': True, 'step_lencode_glm': True, 'step_lencode_mixed': True, 'step_target_encode': True}
{'step_pca_sparse': False, 'step_umap': False}
island, train only 6.5702 | prepped on all rows 6.0735
```

The two dictionaries show how workflows classify the steps. The three likelihood encodings and `step_target_encode` are supervised: they declare that they need the outcome during `prep`. The two embeddings are not. (`_step_is_supervised` is a private helper, used here only to make the classification visible.) The last line shows the leak for the rare level. Prepping on all rows moves its encoding, because the one `island` row in the test set now contributes.

Fitting on training rows only removes the leak from the test score. It does not make the training fit honest. The training rows are baked with a map that was built from their own outcomes, so the model sees an encoded column that already knows part of the answer. The next block builds a column `shop` with 80 levels that carries nothing. The true model is `y ~ x`.

```python
noise_rng = np.random.default_rng(5)
noise = pd.DataFrame({
    "shop": noise_rng.choice([f"s{i:02d}" for i in range(80)], size=400),
    "x": noise_rng.normal(size=400),
})
noise["y"] = 5 + noise["x"] + noise_rng.normal(size=400)
noise_train, noise_test = noise.iloc[:300], noise.iloc[300:]

def train_test_rmse(rec):
    wf_fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(noise_train)
    scores = [float(rmse(part["y"], wf_fit.predict(part)[".pred"])["value"].iloc[0]) for part in (noise_train, noise_test)]
    encoded = rec.prep(noise_train).bake(noise_train)["shop"] if rec.steps else pd.Series([np.nan])
    return [round(v, 4) for v in scores + [float(encoded.std(ddof=0))]]

rows = {
    "x only": train_test_rmse(recipe("y ~ x")),
    "lencode_bayes": train_test_rmse(recipe("y ~ shop + x").step_lencode_bayes(["shop"], outcome="y")),
    "lencode_glm": train_test_rmse(recipe("y ~ shop + x").step_lencode_glm(["shop"], outcome="y")),
    "lencode_mixed": train_test_rmse(recipe("y ~ shop + x").step_lencode_mixed(["shop"], outcome="y")),
    "target_encode": train_test_rmse(recipe("y ~ shop + x").step_target_encode(["shop"], outcome="y")),
}
print(pd.DataFrame(rows, index=["train_rmse", "test_rmse", "std_of_encoded_shop"]).T)
```

```text
               train_rmse  test_rmse  std_of_encoded_shop
x only             1.0318     0.9720                  NaN
lencode_bayes      0.9731     1.0598               0.2604
lencode_glm        0.9684     1.0759               0.4771
lencode_mixed      1.0318     0.9720               0.0000
target_encode      0.9672     1.1103               0.5237
```

The encodings that kept a noisy spread across levels lower the training error and raise the test error. The mixed encoding estimated a between-level variance of zero and returned a constant, so it matches the model without `shop`. Judge an encoded column by resampled or test metrics (Chapter 18), never by the training fit.

> **Tip:** `fit_resamples` and the tuning functions prep the recipe again inside every fold, so a likelihood encoding in a workflow is refitted on each analysis set without extra code.

## Sparse PCA with `step_pca_sparse`

`step_pca_sparse(columns=None, num_comp=None, alpha=1.0)` fits scikit-learn's `SparsePCA` with a fixed `random_state=42`. `alpha` is the L1 penalty on the loadings. The selected columns are replaced by `SPC1`, `SPC2` and so on. When `columns` is omitted the step takes the numeric columns except the recipe's outcome, and when `num_comp` is omitted it keeps `min(2, number of columns)`.

The test frame has two blocks of three columns. Columns `a1` to `a3` follow one hidden factor and `b1` to `b3` follow another.

```python
block_rng = np.random.default_rng(7)
n = 300
f1, f2 = block_rng.normal(size=n), block_rng.normal(size=n)
blocks = pd.DataFrame(
    {f"a{i}": f1 + 0.3 * block_rng.normal(size=n) for i in range(1, 4)}
    | {f"b{i}": f2 + 0.3 * block_rng.normal(size=n) for i in range(1, 4)}
)
blocks["y"] = 2 * f1 - f2 + block_rng.normal(scale=0.5, size=n)
cols = ["a1", "a2", "a3", "b1", "b2", "b3"]

sparse_prep = recipe("y ~ .").step_pca_sparse(num_comp=2).prep(blocks)
dense_prep = recipe("y ~ .").step_pca(num_comp=2).prep(blocks)
sparse_step, dense_step = sparse_prep.prepared_steps[0], dense_prep.prepared_steps[0]
loadings = pd.DataFrame(
    np.vstack([sparse_step.pca.components_, dense_step.pca.components_]).T,
    index=sparse_step.columns,
    columns=["SPC1", "SPC2", "PC1", "PC2"],
)
print(loadings.round(3))
sparse_scores, dense_scores = sparse_prep.bake(blocks), dense_prep.bake(blocks)
print(sparse_scores.columns.tolist())
print("corr(SPC1, SPC2)", round(sparse_scores["SPC1"].corr(sparse_scores["SPC2"]), 4))
print("corr(PC1, PC2)  ", round(abs(dense_scores["PC1"].corr(dense_scores["PC2"])), 4))
```

```text
     SPC1   SPC2    PC1    PC2
a1  0.553  0.000  0.412  0.371
a2  0.596  0.000  0.430  0.411
a3  0.582  0.000  0.432  0.389
b1  0.000  0.578 -0.403  0.415
b2  0.000  0.561 -0.380  0.415
b3  0.000  0.592 -0.389  0.445
['y', 'SPC1', 'SPC2']
corr(SPC1, SPC2) -0.0136
corr(PC1, PC2)   0.0
```

![Heat map of loadings for six columns on SPC1, SPC2, PC1 and PC2. The sparse components have exact zeros outside their own block; the PCA components load on every column.](../images/ch98_sparse_vs_dense_loadings.png)

*Loadings from `step_pca_sparse` and `step_pca` on the two-block frame above (seed 7, 300 rows).*

Ordinary PCA (Chapter 12) gives every column a non-zero loading on every component: `PC1` is a contrast of the two blocks and `PC2` is their sum. Sparse PCA gives each component one block and exact zeros elsewhere. `SPC1` is "the a columns" and `SPC2` is "the b columns", which you can say to a stakeholder. There is a price. Sparse components are not constrained to be orthogonal, so the scores can be correlated, and the step has no `threshold=` argument for explained variance.

### Choosing `alpha`, and scaling first

`alpha=0` gives no zeros. Too large an `alpha` sets every loading to zero, and the step then returns constant columns without an error or a warning. The penalty also acts on raw units, so a column on a large scale takes a component to itself. Normalise first, as with `step_pca`.

```python
for alpha in [0.0, 1.0, 5.0, 50.0]:
    comp = recipe("y ~ .").step_pca_sparse(num_comp=2, alpha=alpha).prep(blocks).prepared_steps[0].pca.components_
    print(alpha, "zero loadings:", int((comp == 0).sum()), "of", comp.size)

scaled = blocks.copy()
scaled["b1"] = scaled["b1"] * 100
raw = recipe("y ~ .").step_pca_sparse(num_comp=2).prep(scaled).prepared_steps[0]
print("no normalise  SPC1:", dict(zip(raw.columns, raw.pca.components_[0].round(3).tolist())))
normed = recipe("y ~ .").step_normalize(cols).step_pca_sparse(num_comp=2).prep(scaled).prepared_steps[1]
print("normalise     SPC1:", dict(zip(normed.columns, normed.pca.components_[0].round(3).tolist())))
```

```text
0.0 zero loadings: 0 of 12
1.0 zero loadings: 6 of 12
5.0 zero loadings: 6 of 12
50.0 zero loadings: 12 of 12
no normalise  SPC1: {'a1': 0.0, 'a2': 0.0, 'a3': 0.0, 'b1': 1.0, 'b2': 0.008, 'b3': 0.009}
normalise     SPC1: {'a1': 0.0, 'a2': 0.0, 'a3': 0.0, 'b1': 0.577, 'b2': 0.576, 'b3': 0.579}
```

## UMAP with `step_umap`

`step_umap(columns=None, n_neighbors=15, n_components=2, min_dist=0.1, metric="euclidean", random_state=42)` fits a `umap.UMAP` reducer on the selected numeric columns and replaces them with `UMAP1`, `UMAP2` and so on. The arguments are passed to umap-learn. Two are adjusted for you: `n_neighbors` is clamped to the number of rows minus one, and `n_components` is clamped to the number of columns. UMAP is an optional dependency, installed with the `umap` extra. Building the recipe works without it, and `prep` raises `ImportError` when it is missing. The message is shown in the errors section below.

### Determinism and the seed

The step always passes a seed, `random_state=42` by default. With the same seed and the same rows, a second `prep` gives the same embedding, and baking new rows twice gives the same values. A different seed gives a different embedding.

> **Note:** This was checked on one machine with umap-learn 0.5.12. Other versions were not tested, so do not hard-code thresholds on `UMAP1`. The step exposes no loadings for the axes, so the columns cannot be named the way `SPC1` can.

The same block then asks whether the embedding helps a model. The `blocks` data is linear by construction, so this is a case where it should not.

```python
umap_train, umap_test = blocks.iloc[:240], blocks.iloc[240:]
emb = ["UMAP1", "UMAP2"]
prepped_a = recipe("y ~ .").step_umap().prep(umap_train)
prepped_b = recipe("y ~ .").step_umap().prep(umap_train)
prepped_c = recipe("y ~ .").step_umap(random_state=1).prep(umap_train)
baked_a = prepped_a.bake(umap_test)
print("columns:", baked_a.columns.tolist())
print("same seed, refit, new rows equal:", np.allclose(baked_a[emb], prepped_b.bake(umap_test)[emb]))
print("same fit, baked twice equal:     ", np.allclose(baked_a[emb], prepped_a.bake(umap_test)[emb]))
print("different seed equal:            ", np.allclose(baked_a[emb], prepped_c.bake(umap_test)[emb]))
clamped = recipe("y ~ .").step_umap(n_neighbors=500).prep(blocks.iloc[:50]).prepared_steps[0]
print("n_neighbors=500 on 50 rows becomes", clamped.reducer.n_neighbors)

results = {}
for name, rec in [
    ("all six columns", recipe("y ~ .")),
    ("step_pca", recipe("y ~ .").step_pca(num_comp=2)),
    ("step_pca_sparse", recipe("y ~ .").step_pca_sparse(num_comp=2)),
    ("step_umap", recipe("y ~ .").step_umap()),
]:
    wf_fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(umap_train)
    score = float(rmse(umap_test["y"], wf_fit.predict(umap_test)[".pred"])["value"].iloc[0])
    results[name] = {"test_rmse": round(score, 4), "terms": ", ".join(wf_fit.extract_outputs()[1]["variable"])}
print(pd.DataFrame(results).T.to_string())
```

```text
columns: ['y', 'UMAP1', 'UMAP2']
same seed, refit, new rows equal: True
same fit, baked twice equal:      True
different seed equal:             False
n_neighbors=500 on 50 rows becomes 49
                test_rmse                              terms
all six columns    0.6029  Intercept, a1, a2, a3, b1, b2, b3
step_pca           0.6038                Intercept, PC1, PC2
step_pca_sparse    0.6034              Intercept, SPC1, SPC2
step_umap          0.8768            Intercept, UMAP1, UMAP2
```

Two components from either PCA match the six raw columns, and the UMAP embedding is worse. Reach for `step_umap` after a linear reduction has failed, and compare them on resamples before you keep it.

**Cost.** UMAP builds a neighbour graph and then optimises a layout, and umap-learn reports that setting a seed disables its parallelism. In the session that produced this chapter, `prep` on these 300 rows took about 0.3 seconds against about 0.005 seconds for `step_pca`, and `prep` on 3,000 rows took about 14 seconds. Inside resampling the step is refitted in every fold, so the cost multiplies by the number of folds and by the number of tuning candidates.

## Errors the steps raise

Adding a step to a recipe checks nothing. Every error below is raised by `prep`, except the last, which is raised by `bake`.

```python
import sys
import umap

def prep_without_umap():
    saved, sys.modules["umap"] = sys.modules["umap"], None  # simulate a machine without umap-learn
    try:
        recipe("y ~ .").step_umap().prep(blocks)
    finally:
        sys.modules["umap"] = saved

bad_calls = {
    "umap-learn missing": prep_without_umap,
    "no outcome": lambda: recipe().step_lencode_bayes(["region"]).prep(train),
    "text outcome": lambda: recipe().step_lencode_glm(["x"], outcome="region").prep(train),
    "prior_count=0": lambda: recipe().step_lencode_bayes(["region"], outcome="y", prior_count=0).prep(train),
    "num_comp=0": lambda: recipe().step_pca_sparse(num_comp=0).prep(blocks),
    "n_neighbors=1": lambda: recipe().step_umap(n_neighbors=1).prep(blocks),
    "column missing at bake": lambda: recipe().step_umap(["a1", "a2"]).prep(blocks).bake(blocks.drop(columns="a1")),
}
for label, call in bad_calls.items():
    try:
        call()
        print(label, "-> no error")
    except Exception as exc:
        print(f"{label} -> {type(exc).__name__}: {exc}")
```

```text
umap-learn missing -> ImportError: step_umap requires umap-learn. Install with: pip install 'py-tidymodels[umap]'
no outcome -> ValueError: step_lencode_bayes requires outcome=
text outcome -> ValueError: step_lencode_glm outcome 'region' must be numeric
prior_count=0 -> ValueError: step_lencode_bayes prior_count must be > 0, got 0
num_comp=0 -> ValueError: step_pca_sparse num_comp must be >= 1, got 0
n_neighbors=1 -> ValueError: step_umap n_neighbors must be >= 2, got 1
column missing at bake -> ValueError: step_umap bake is missing columns: ['a1']
```

## Common mistakes

| Mistake | What happens | Do this instead |
|---|---|---|
| `step_lencode_bayes(["region"])` with no `outcome` | `ValueError: step_lencode_bayes requires outcome=` at `prep` | Pass `outcome="y"` |
| Prepping an encoding on all rows, then splitting | The rare level's value moves because test outcomes are in it; test metrics are optimistic | Put the step in a workflow and `fit` on the training rows |
| Reading the training fit to judge an encoded column | A noise column lowers training RMSE and raises test RMSE | Compare on test or resampled metrics |
| `step_lencode_glm(..., alpha=0)` to get raw level means | On some data the values are far from the raw means | Use a small positive `alpha`, or `groupby().mean()` if you want raw means |
| Expecting log-odds from `step_lencode_glm` on a 0/1 outcome | You get shrunken proportions; a level with no positive rows encodes above 0 | Treat the result as a proportion |
| Large `alpha` in `step_pca_sparse` | All loadings are zero and the components are constant, with no warning | Check `prepared_steps[i].pca.components_` after `prep` |
| `step_pca_sparse` on unscaled columns | The largest-scale column takes a component alone | Add `step_normalize` first |
| `step_umap` without the `umap` extra | `ImportError` at `prep`, not when the recipe is built | `pip install 'py-tidymodels[umap]'` |

## Summary

- `step_lencode_bayes`, `step_lencode_glm` and `step_lencode_mixed` replace a categorical column with a shrunken outcome mean per level. Frequent levels stay close to their raw mean, and rare levels move toward the grand mean.
- The shrinkage comes from `prior_count` (bayes), a ridge `alpha` (glm), or variances estimated from the data (mixed). The mixed encoding returns a constant when it finds no level effect.
- Unseen levels bake to the training grand mean. Missing values stay missing, unlike `step_target_encode`.
- The three encodings are supervised. Fit them inside a workflow on training rows, and judge them on held-out data.
- `step_pca_sparse` gives components with exact zero loadings that are easier to name than `step_pca` components. It needs scaled inputs and a checked `alpha`.
- `step_umap` is seeded and reproducible on one setup, needs the `umap` extra, has no loadings and costs much more than PCA.

## Exercises

1. Add a sixth level with a single training row to the `region` data. Report its encoded value under each of the three likelihood encodings and under `step_target_encode`, and explain the order of the four values.
2. On the `noise` data, vary `prior_count` over 1, 5, 20 and 100 in `step_lencode_bayes`. Tabulate training and test RMSE. At which value does the test RMSE come closest to the model without `shop`?
3. Build a frame where `region` is missing in some test rows. Fit a workflow with `step_lencode_mixed` and show what `predict` returns for those rows. Then add an imputation step from Chapter 9 before the encoding and compare.
4. Make a data set where the outcome depends on the distance of two predictors from the origin. Compare `step_pca`, `step_kpca` (Chapter 12) and `step_umap` in front of `linear_reg()` on a test split. Report the test RMSE of each.
