"""
Generates examples/28_sensitivity_demo.ipynb.

This is a one-shot builder used to emit the source notebook; it is not
part of the library. Run once to produce the .ipynb, then execute the
notebook via `jupyter nbconvert --execute` to fill in cell outputs.
"""

from pathlib import Path
import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = []

# ---------------------------------------------------------------- Intro
cells.append(md("""# 28 · End-to-end sensitivity analysis with `py_sensitivity`

This notebook demonstrates the `py_sensitivity` package — a perturbation-based sensitivity API attached to every fitted object in py-tidymodels (`ModelFit`, `WorkflowFit`, `NestedWorkflowFit`, `WorkflowSet`).

**What it covers**

1. Basic PFI on a formula-only linear regression
2. Recipe-aware rollup: `step_lag` descendants collapsed into user-facing names
3. ALE curves — correlation-safe, weighted-centered
4. PDP vs ICE (mean-of-ICE = PDP)
5. Tornado + elasticity on a tree model
6. Time-series raw path (`arima_reg`)
7. `WorkflowSet.sensitivity` with cached fits + opt-in partial aggregation
8. `NestedWorkflowFit.sensitivity` per group
9. `py_story.analyze_importance` shim returning user-facing names

**Methods available** via `fit.sensitivity(data, method=...)`: `pfi`, `pdp`, `ice`, `ale`, `oat`, `tornado`, `elasticity`, `morris`.

**Expected runtime**: ~1–2 minutes on a laptop. Sections 6 (tree) and 7 (ARIMA) take the longest."""))

# ---------------------------------------------------------------- 1. Setup
cells.append(md("""## 1. Setup + synthetic dataset

A daily time-series with a clear data-generating process:

- `y[t] = 0.3·y[t-1] + 0.4·sales[t-1] + 1.2·price[t] + 3.0·promo[t] + ε`
- `temperature` and `x_noise` are red herrings (no effect on `y`)

Importance rankings should place `sales`, `price`, `promo` at the top with `temperature`, `x_noise` near zero."""))

cells.append(code("""import sys, os, warnings
from pathlib import Path

# When the notebook is run from examples/, py_tidymodels lives one level up.
# This keeps the demo runnable whether or not the package was installed via
# `pip install -e .`.
_repo_root = Path.cwd()
if _repo_root.name == "examples":
    _repo_root = _repo_root.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import numpy as np
import pandas as pd

# Quiet a few benign deprecation warnings from dependencies during demo output.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

np.random.seed(7)

n = 500
dates = pd.date_range("2023-01-01", periods=n, freq="D")
sales = np.random.standard_normal(n).cumsum() + 200
price = np.random.standard_normal(n) * 5 + 20
promo = (np.random.random(n) < 0.2).astype(int)
temperature = np.random.standard_normal(n) * 10 + 15
x_noise = np.random.standard_normal(n)

y = np.zeros(n)
noise = np.random.standard_normal(n)
for t in range(1, n):
    y[t] = (
        0.3 * y[t - 1]
        + 0.4 * sales[t - 1]
        + 1.2 * price[t]
        + 3.0 * promo[t]
        + noise[t] * 2.0
    )

df = pd.DataFrame({
    "date": dates,
    "y": y,
    "sales": sales,
    "price": price,
    "promo": promo,
    "temperature": temperature,
    "x_noise": x_noise,
})

# Train/test split (time-ordered)
split_at = int(n * 0.75)
train_df = df.iloc[:split_at].reset_index(drop=True)
test_df = df.iloc[split_at:].reset_index(drop=True)

print(f"train={len(train_df)}, test={len(test_df)}")
df.head()"""))

# ---------------------------------------------------------------- 2. Basic PFI
cells.append(md("""## 2. Basic PFI on a formula-only `linear_reg`

The simplest case: `sensitivity(method='pfi')` on a fit with no recipe. The `scores` frame is tidy with `feature / importance / importance_std / rank / importance_category` and is sorted by importance.

Grouped permutation reduces to standard sklearn per-column permutation when every binding has one descendant, so this runs fast."""))

cells.append(code("""from py_parsnip import linear_reg
from py_workflows import workflow

spec = linear_reg().set_engine("sklearn")
wf = workflow().add_formula(
    "y ~ sales + price + promo + temperature + x_noise"
).add_model(spec)
wf_fit = wf.fit(train_df)

result = wf_fit.sensitivity(test_df, method="pfi", n_repeats=5, random_state=0)
result.scores[
    ["rank", "feature", "importance", "importance_std", "importance_category"]
]"""))

cells.append(code("""# Render as a Plotly bar chart via the result's .plot() helper.
fig = result.plot()
fig.update_layout(height=350, title="PFI on simple linear workflow")
fig"""))

# ---------------------------------------------------------------- 3. Recipe rollup
cells.append(md("""## 3. Recipe + rollup demo

Now a workflow with a recipe that creates `sales_lag_1`, `sales_lag_7`, `sales_lag_14` and drops the leading rows via `step_naomit()`.

Passing `variables=["sales"]` is the key point: `py_sensitivity` walks the prepared-recipe ancestry, resolves `sales` to its three lag descendants, permutes them **jointly** with a single row permutation (preserves within-group correlation), and reports a single row. The `baked_feature` column shows the descendants that were collectively permuted."""))

cells.append(code("""from py_recipes import recipe

rec = (
    recipe("y ~ .", train_df)
    .step_lag(["sales"], lags=[1, 7, 14])
    .step_naomit()
)
wf_rec = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
wf_rec_fit = wf_rec.fit(train_df)

result_rec = wf_rec_fit.sensitivity(
    test_df,
    method="pfi",
    variables=["sales", "price", "promo", "temperature", "x_noise"],
    n_repeats=5,
    random_state=0,
)
result_rec.scores[
    ["rank", "feature", "baked_feature", "importance", "importance_category"]
]"""))

# ---------------------------------------------------------------- 4. ALE
cells.append(md("""## 4. ALE curves

Accumulated Local Effects: partition the feature range into quantile bins; for each bin measure the average prediction change as the feature crosses the bin boundary. Accumulate and sample-weight-center.

The centered curve satisfies `E_X[ALE(X)] ≈ 0` when weighted by bin occupancy — we check that property on `price`."""))

cells.append(code("""ale = wf_rec_fit.sensitivity(
    test_df,
    method="ale",
    variables=["price"],
    n_bins=15,
)

price_curve = ale.curves[ale.curves["feature"] == "price"]
weights = price_curve["n_samples"].astype(float).to_numpy()
weighted_mean = float(np.average(price_curve["effect"].to_numpy(), weights=weights))
print(f"weighted mean of centered ALE: {weighted_mean:.3e} (should be ≈0)")

fig = ale.plot()
fig.update_layout(height=350, title="ALE curve: price")
fig"""))

# ---------------------------------------------------------------- 5. PDP vs ICE
cells.append(md("""## 5. PDP vs ICE

Partial dependence (PDP) is the mean prediction while one feature is swept across its range and others are held at observed values. ICE is the same sweep computed **per observation**. PDP equals the mean of ICE — we verify that numerically."""))

cells.append(code("""pdp = wf_fit.sensitivity(
    test_df, method="pdp", variables=["price"], grid_resolution=10
)
# Use the full test frame for ICE so its grid matches PDP's quantiles exactly.
ice = wf_fit.sensitivity(
    test_df,
    method="ice",
    variables=["price"],
    grid_resolution=10,
    sample_size=len(test_df),
)

pdp_curve = pdp.curves[pdp.curves["feature"] == "price"].sort_values("feature_value")
ice_curves = ice.curves[ice.curves["feature"] == "price"]

# PDP = mean of ICE (by construction). Verify numerically on the shared grid.
ice_mean = (
    ice_curves.groupby("feature_value")["effect"]
    .mean()
    .reindex(pdp_curve["feature_value"].to_numpy())
)
max_diff = float(np.max(np.abs(pdp_curve["effect"].to_numpy() - ice_mean.to_numpy())))
print(f"max abs diff PDP vs mean(ICE): {max_diff:.6f}")

import plotly.graph_objects as go
fig = go.Figure()
for oid, sub in ice_curves.groupby("observation_id"):
    fig.add_trace(go.Scatter(
        x=sub["feature_value"], y=sub["effect"],
        mode="lines", line=dict(color="lightblue", width=1),
        showlegend=False, hoverinfo="skip",
    ))
fig.add_trace(go.Scatter(
    x=pdp_curve["feature_value"], y=pdp_curve["effect"],
    mode="lines+markers", line=dict(color="crimson", width=3),
    name="PDP (mean)",
))
fig.update_layout(height=350, title="ICE curves (blue) vs PDP (red): price",
                  xaxis_title="price", yaxis_title="centered effect")
fig"""))

# ---------------------------------------------------------------- 6. Tree + tornado
cells.append(md("""## 6. Business scenarios on a tree model

A `rand_forest` fit and two scenario methods:

- **Tornado**: symmetric ±10% shock per feature, reports the forecast gap. Classic stakeholder chart.
- **Elasticity**: unit-free `%Δoutput / %Δinput`. Comparable across features with different scales.

The `_apply_shock` helper falls back to an additive std-scaled shock for near-zero baselines (e.g. the `promo` indicator), so those features don't artificially look trivial."""))

cells.append(code("""from py_parsnip import rand_forest

rf_spec = rand_forest(trees=100).set_engine("sklearn").set_mode("regression")
rf_wf = workflow().add_formula(
    "y ~ sales + price + promo + temperature + x_noise"
).add_model(rf_spec)
rf_fit = rf_wf.fit(train_df)

tornado = rf_fit.sensitivity(test_df, method="tornado", shock_pct=0.10)
elasticity = rf_fit.sensitivity(test_df, method="elasticity", shock_pct=0.05)

print("Tornado:")
print(tornado.scores[["rank", "feature", "importance", "direction", "sign_elasticity"]])
print()
print("Elasticity:")
print(elasticity.scores[["rank", "feature", "importance", "sign_elasticity"]])"""))

cells.append(code("""fig = tornado.plot()
fig.update_layout(height=380, title="Tornado chart: random forest")
fig"""))

# ---------------------------------------------------------------- 7. ARIMA
cells.append(md("""## 7. Time-series raw path (`arima_reg`)

`arima_reg` uses the raw-path (`fit_raw` / `predict_raw`) engine protocol rather than sklearn-style `mold`/`forge`. `predict_from_fit` detects history-dependent recipes and routes through `bake_with_history` so the perturbed slice doesn't lose rows to lag NaNs.

We fit ARIMA(1,0,0) with `x1 = price` as an exogenous regressor, then run raw-mode PFI. `x1` is a real driver, so its importance should be clearly positive and non-NaN (the NaN-target filter is what makes raw mode reliable)."""))

cells.append(code("""from py_parsnip import arima_reg

arima_spec = arima_reg(
    non_seasonal_ar=1,
    non_seasonal_differences=0,
    non_seasonal_ma=0,
)
arima_wf = workflow().add_formula("y ~ date + price").add_model(arima_spec)
arima_fit = arima_wf.fit(train_df)

arima_pfi = arima_fit.sensitivity(
    test_df, method="pfi", perturb="raw",
    variables=["price"], n_repeats=3, random_state=0,
)
arima_pfi.scores[["feature", "importance", "importance_std", "rank"]]"""))

# ---------------------------------------------------------------- 8. WorkflowSet
cells.append(md("""## 8. `WorkflowSet.sensitivity` with cached fits + opt-in partial aggregate

Three workflows compared on the same target. We pass a pre-fitted `fits=` dict so every call doesn't refit (the `fits=` override is the cheap path for iterative analysis).

One of the workflows uses a `log(x1)` formula to deliberately break feature-name alignment. With the default `allow_partial_aggregate=False`, features that don't appear in every fit are excluded from the `__aggregate__` row and a UserWarning lists them. Flip to `True` to include them with an `n_fits_included` count."""))

cells.append(code("""linear_fit = workflow().add_formula("y ~ sales + price + promo").add_model(
    linear_reg().set_engine("sklearn")
).fit(train_df)

rf_fit_small = workflow().add_formula("y ~ sales + price + promo").add_model(
    rand_forest(trees=60).set_engine("sklearn").set_mode("regression")
).fit(train_df)

# Deliberately mismatched preprocessor — 'price' becomes 'log_price' via I() transform.
import numpy as np
train_with_log = train_df.assign(log_price=np.log(train_df["price"].clip(lower=0.1)))
test_with_log = test_df.assign(log_price=np.log(test_df["price"].clip(lower=0.1)))
log_fit = workflow().add_formula("y ~ sales + log_price + promo").add_model(
    linear_reg().set_engine("sklearn")
).fit(train_with_log)

from py_sensitivity import compare_sensitivity

# Default (strict) aggregate — drops features absent from any fit, warns.
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    strict = compare_sensitivity(
        fits={"linear": linear_fit, "rf": rf_fit_small, "log_linear": log_fit},
        data=test_with_log,
        method="pfi",
        label="model_id",
        n_repeats=3,
        random_state=0,
    )
    dropped_warning = [str(x.message) for x in w if "aggregate" in str(x.message).lower()]

print("Features dropped from strict aggregate:",
      strict.metadata["aggregate_partial_coverage_dropped"])
print()
strict.scores[strict.scores["model_id"] == "__aggregate__"][
    ["feature", "importance", "importance_std"]
]"""))

cells.append(code("""# Opt-in partial aggregate — includes every feature, tags with n_fits_included.
permissive = compare_sensitivity(
    fits={"linear": linear_fit, "rf": rf_fit_small, "log_linear": log_fit},
    data=test_with_log,
    method="pfi",
    label="model_id",
    allow_partial_aggregate=True,
    n_repeats=3,
    random_state=0,
)
permissive.scores[permissive.scores["model_id"] == "__aggregate__"][
    ["feature", "importance", "n_fits_included"]
]"""))

# ---------------------------------------------------------------- 9. Nested
cells.append(md("""## 9. `NestedWorkflowFit.sensitivity` per group

Fit one workflow per group, run sensitivity on each, and report per-group + cross-group aggregate rows.

We fabricate a `region` column with three levels so `fit_nested` has something to partition on."""))

cells.append(code("""train_nested = train_df.assign(
    region=np.random.choice(["north", "south", "east"], size=len(train_df))
)
test_nested = test_df.assign(
    region=np.random.choice(["north", "south", "east"], size=len(test_df))
)

nested_wf = workflow().add_formula("y ~ sales + price + promo").add_model(
    linear_reg().set_engine("sklearn")
)
nested_fit = nested_wf.fit_nested(train_nested, group_col="region")

nested_result = nested_fit.sensitivity(
    test_nested, method="pfi", n_repeats=3, random_state=0,
)
nested_result.scores[["feature", "importance", "group", "importance_category"]]"""))

# ---------------------------------------------------------------- 10. py_story shim
cells.append(md("""## 10. `py_story.analyze_importance` shim

The legacy `py_story.analysis` module now delegates to `py_sensitivity`. On a recipe workflow the shim returns user-facing names (e.g. `sales`) rather than baked descendants (`sales_lag_7`) — that's the migration's behavior contract."""))

cells.append(code("""from py_story.analysis import analyze_importance

story_result = analyze_importance(
    wf_rec_fit, test_df, target_col="y", method="permutation"
)
story_result[["feature", "permutation_importance", "importance_category", "rank"]]"""))

# ---------------------------------------------------------------- Gotchas
cells.append(md("""## Gotchas

- **`SensitivityResult.from_pickle` is unsafe on untrusted files.** `pickle.load` executes arbitrary code before the `isinstance` guard runs. For cross-process transport prefer `result.scores.to_parquet(...)` or `.to_json(...)`.
- **Raw PFI is slow on large lag windows.** Each permutation re-bakes with `bake_with_history`. Use `perturb='baked'` (default for PFI) unless the workflow has history-dependent steps whose coherence matters, or sample data via `sample_size=...`.
- **Morris requires `pip install SALib`.** It's not a hard dependency.
- **`compare_sensitivity` across mismatched preprocessors** defaults to a strict aggregate that drops features not present in every fit. Pass `allow_partial_aggregate=True` to include partial coverage (with an `n_fits_included` column).
- **Deterministic features** (calendar-derived: Fourier, holiday, date features) are excluded from sweeps by default. Pass `exclude_deterministic=False` to include them.

## References

- `py_sensitivity.SUPPORTED_METHODS` — the canonical method list
- `py_sensitivity.compare_sensitivity` — manual cross-fit comparison
- `py_sensitivity.plots` — `plot_sensitivity`, `importance_bar`, `curve_line`, `tornado_chart`, `morris_ee_scatter`"""))


nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {
    "name": "python",
    "mimetype": "text/x-python",
    "file_extension": ".py",
}

out_path = Path("examples/28_sensitivity_demo.ipynb")
out_path.parent.mkdir(exist_ok=True, parents=True)
nbf.write(nb, out_path)
print(f"Wrote {out_path} with {len(cells)} cells.")
