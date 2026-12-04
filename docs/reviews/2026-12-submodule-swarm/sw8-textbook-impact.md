# SW8 textbook impact

No public name was added, changed, or deprecated. The signatures below were read from the modules on this branch and then called.

`py_visualize.themes.apply_theme(fig, theme="emerald_dark", custom_colors=None)` returns the same figure. `py_story.visualizations.themes.apply_theme` is that function. `py_visualize.dash.components.plots.apply_theme(fig, theme="emerald_dark")` accepts `"emerald_dark"` or `"light"` in its annotation and rejects `custom_colors`.

`py_backtest.vintage_utils.validate_vintage_data(data, as_of_col, date_column=None, *, date_col=None)` raises `ValueError` when an as-of timestamp is earlier than the observation timestamp. `py_signals.utils.validation._validate_vintage_integrity(df, observation_date_col, vintage_col, raise_on_violation=True, context="DataFrame")` raises `VintageIntegrityError` when the vintage's calendar day is after the observation day. `py_skills_ai.hooks.pit_leak.check(event)` returns `{"allow": bool, "reason": str}`.

`py_interpret.partial_effects._brute_partial_dependence(model, X_train, feat_name, grid_resolution)` and `py_sensitivity.engines.pdp._pdp_curve_for_column(estimator, X, baked_col, grid_resolution, use_sklearn_pd)` both return a grid and a curve. The first grid runs from the 5th percentile to the 95th. The second runs from the minimum to the maximum and is centered.

`py_interpret.fact_sheet.shap_fact_sheet(shap_df, top_n=10)` returns a dict with `features`. `py_visualize.fact_sheet.chart_fact_sheet(plot_type, outputs, split="train")` returns residual moments and `alt_text`.

## Chapters, quickstarts and API pages

`textbook/textbook/chapters/30-interactive-visualizations-and-dashboards.md` shows this call, and the callout under it says the theming system in `py_visualize/themes.py` is "the canonical location for all Plotly figure styling across the ecosystem."

The snippet was run:

```python
import plotly.graph_objects as go
from py_visualize.themes import apply_theme

fig = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[4, 5, 6])])
fig = apply_theme(fig, "corporate")
print(fig.layout.paper_bgcolor, fig.layout.plot_bgcolor)
fig = apply_theme(fig, "corporate", custom_colors={"primary": "#e74c3c"})
print(fig.layout.paper_bgcolor)
```

Corporate paper is `#f8f9fa`, plot background `#ffffff`. The custom primary override returns and leaves the paper color at `#f8f9fa`. That matches the import the chapter uses.

The same chapter's theme table lists `"dark"` as a `py_visualize` theme. `apply_theme(fig, "dark")` from `py_visualize.themes` sets paper `#34495e` and plot `#2c3e50`. `py_visualize.dash.components.plots.apply_theme(fig, "dark")` sets both to `#1e293b`. The chapter doesn't mention the dash function, so a reader who finds that name in the dashboard code will think the table describes it.

`textbook/textbook/chapters/18-explaining-models-and-predictions.md` describes `shap_fact_sheet` as the dict behind `explain_with_shap`: rank, mean absolute SHAP, share, direction, additivity. A four-row frame with variables `a` and `b` returned keys `additivity`, `base_value`, `features`, `n_features`, `n_observations`, and mean absolute SHAP `1.0` for `a`. The chapter's gas-demand forest was not refit here. The small frame matches the dict the chapter names.

`textbook/textbook/chapters/63-sensitivity-effect-curves.md` says `chart_fact_sheet` turns an `outputs` frame into a few statistics and one sentence of alt text, with no plotting library. On three training residuals `1, -1, 0` the result was `n` 3, `mean` 0, `acf_lag1` -0.5, `durbin_watson` 2.5. That matches the fields the chapter prints (`n`, `std`, `acf_lag1`, `durbin_watson`, `alt_text`).

`textbook/textbook/quickstart/MCP_SERVER_GUIDE.md` already gives each fact sheet its own sentence: chart facts from `py_visualize.chart_fact_sheet`, SHAP facts from `py_interpret.shap_fact_sheet`. Those sentences match the two functions.

`textbook/textbook/chapters/93-point-in-time-backtests.md` builds vintages with `as_of_date = date + k * revision_lag`. The first release sits on the observation date. Later releases sit after it, and `validate_vintage_data` accepts them. The same rows raise `VintageIntegrityError` from `_validate_vintage_integrity`, because the vintage day is after the observation day. The three-check section below belongs beside chapter 93.

`textbook/textbook/sphinx/api/tidysignals.md` describes `DivergenceExplainer` as a model fitted on feature columns that explains divergence for a period. The class fits a Ridge or gradient-boosting surrogate on rows with `observation_date` on or before the as-of date. It does not call `ShapEngine`. The page is accurate. It never says the two explainers share a grid or a sign convention, and this run did not execute shap, so there is no numeric correction to add.

## New sections worth writing

**Two functions named apply_theme.** One paragraph. `py_visualize.themes.apply_theme` is the function chapter 30 imports, and `py_story` re-exports it. The dash helper in `py_visualize.dash.components.plots` only distinguishes `"light"` from every other string, and it has no `custom_colors` argument. Show both on one three-point scatter.

The run:

```python
from py_visualize.themes import apply_theme
from py_visualize.dash.components.plots import apply_theme as dash_apply
import plotly.graph_objects as go

fig = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[4, 5, 6])])
print(apply_theme(fig, "corporate").layout.paper_bgcolor)  # #f8f9fa
print(dash_apply(go.Figure(), "corporate").layout.paper_bgcolor)  # #1e293b
```

`dash_apply(go.Figure(), "corporate", custom_colors={"paper": "#010203"})` raises `TypeError: apply_theme() got an unexpected keyword argument 'custom_colors'`.

**Three point-in-time checks.** One paragraph. Backtest requires the as-of timestamp to be on or after the observation. Signals compares calendar days and rejects a vintage that falls on a later day. The skills hook refuses a predictor revision dated after the as-of, and its blanking helper synthesises revisions before it blanks them.

The run, observation `2024-01-10`:

| as-of | `validate_vintage_data` | `_validate_vintage_integrity` |
|---|---|---|
| `2024-01-15` | accepts | `VintageIntegrityError` |
| `2024-01-05` | `ValueError` | accepts |
| `2024-01-10 09:00` against observation `15:00` | `ValueError` | accepts |

`check({"role": "predictor", "as_of": "2024-01-10", "revision_date": "2024-01-15"})` returns `allow` false and the reason "a revision dated after the as-of date cannot be a predictor". `blank_after_as_of` on two rows dated 1 Jan and 2 Jan, values 1 and 2, as-of 1 Jan, returns 4 rows, 3 missing `y` values, and a kept `y` of `1.017279`.

A third short section can say that partial dependence in `partial_effects` and in `py_sensitivity` uses different grids, and that chapter 63's sensitivity curves are the centered ones. The 50-row linear fit in the consolidation report is the example: interpret grid `-1.139579` to `8.297753`, sensitivity grid `-2.325031` to `8.392052`, and only the sensitivity curve averages to 0.

## Figures

A two-panel scatter of `x = [1, 2, 3]`, `y = [4, 5, 6]`, one panel with paper `#f8f9fa` and one with paper `#1e293b`, captioned with the function that painted each.

A three-row table, the one above, for the vintage checks. Color is optional. The words accept and the exception name are the point.

A small line chart of the two PDP grids on the same axes, one uncentered and one centered, so the level shift is visible next to the wider sensitivity range.
