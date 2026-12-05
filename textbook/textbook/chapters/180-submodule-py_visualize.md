# Chapter 168: py_visualize

## Learning Objectives

- Place `py_visualize` in the stack and say what it returns (Plotly figures) and what it needs (a fit, not raw arrays, for most plots)
- Enumerate the public surface with `inspect`, grouped by purpose
- Draw forecast, residual, prediction and influence plots from one fitted workflow and read the figure objects
- Plot tuning results, resampling folds and a model comparison
- Apply, list and create themes, and write a figure to a standalone HTML file
- Know where the dashboard uses `py_visualize` and where it does not

`py_visualize` draws the library's standard charts as Plotly figures with a shared theme. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md). The figures are interactive, so the examples below inspect the figure objects (traces, titles, theme colours) and write one to HTML; they do not show pictures.

## Purpose and layer

`py_visualize` is an advanced package that sits beside the model layers. It reads fitted objects (`WorkflowFit`, `TuneResults`, rsample splits) or plain frames and returns `plotly.graph_objects.Figure`. Nothing draws until you call `.show()` or write the figure to a file. The default theme is `emerald_dark`, the palette the React dashboard also uses. The Dash "Model Health Check" app (`create_dashboard`, `run_dashboard`) lives in `py_visualize/dash/` and needs the `[dashboard]` extra.

## Public API tour

```python
import inspect, py_visualize as v
from py_visualize import themes

names = v.__all__
print("names in __all__:", len(names))
groups = {
    "forecast": ["plot_forecast", "plot_forecast_multi", "plot_forecast_components", "plot_decomposition"],
    "residuals": ["plot_residuals", "plot_acf", "plot_pacf", "plot_residual_lag1", "plot_residual_boxplot",
                  "plot_residual_density", "plot_ecdf_residuals", "plot_halfnormal", "plot_influence",
                  "plot_prediction"],
    "model selection": ["plot_model_comparison", "plot_tune_results", "plot_cv_splits"],
    "classification / error curves": ["plot_pr", "plot_gain", "plot_lift", "plot_rec", "plot_rroc",
                                      "plot_calibration"],
    "data": ["plot_correlation", "plot_correlation_pairs", "plot_panel_eda", "plot_panel_acf",
             "plot_series_with_events", "plot_lag_coverage", "plot_quantile_scatter"],
    "dashboard app": ["create_dashboard", "run_dashboard"],
    "text summary": ["chart_fact_sheet"],
}
covered = {n for g in groups.values() for n in g}
for label, members in groups.items():
    missing = [m for m in members if m not in names]
    print(f"{label:30} {len(members)} names", "(missing from __all__: %s)" % missing if missing else "")
print("in __all__ but not grouped:", sorted(set(names) - covered))
print("theme functions:", [n for n in dir(themes) if not n.startswith("_") and callable(getattr(themes, n))
                           and getattr(getattr(themes, n), "__module__", "") == themes.__name__])
print("themes:", themes.list_themes())
print("plot_forecast signature:", inspect.signature(v.plot_forecast))
```

```text
names in __all__: 33
forecast                       4 names 
residuals                      10 names 
model selection                3 names 
classification / error curves  6 names 
data                           7 names 
dashboard app                  2 names 
text summary                   1 names 
in __all__ but not grouped: []
theme functions: ['apply_theme', 'create_custom_theme', 'get_theme_colors', 'list_themes']
themes: {'corporate': 'Professional business reports', 'academic': 'Publication-ready styling', 'minimal': 'Clean, distraction-free design', 'dark': 'Dark background for presentations', 'emerald_dark': 'Dark emerald theme for dashboards', 'light': 'Dashboard light preset (slate paper, emerald accent)', 'bp': 'Neutral placeholder pending confirmation. Derived from the light preset. Not a brand palette.'}
plot_forecast signature: (fit, prediction_intervals: bool = True, title: Optional[str] = None, height: int = 500, width: Optional[int] = None, show_legend: bool = True, theme: str = 'emerald_dark') -> plotly.graph_objs._figure.Figure
```

Every `plot_*` function takes `theme=` (default `"emerald_dark"`), `height` and usually `title`; most also take `width`.


```mermaid
flowchart TD
    I["what do you want to see?"] --> F["forecast vs actuals: plot_forecast"]
    I --> RS["residual behaviour: plot_residuals, plot_acf, plot_influence"]
    I --> TU["tuning results: plot_tune_results"]
    I --> CV["fold layout: plot_cv_splits"]
    I --> MC["model comparison: plot_model_comparison"]
    I --> PR["predicted vs observed: plot_prediction"]
```

## Example 1: one fit, four diagnostic figures

The data are **synthetic** (seeded): `y` depends on two predictors plus noise, 150 training rows and 50 test rows. `plot_forecast` takes a fit that has been `evaluate`d; `plot_residuals(split="test")` needs that `evaluate()` call too. The block prints each figure's traces so you can see what would be drawn, and `chart_fact_sheet` gives the text summary of the same chart that the dashboard and story code use for alt text.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_visualize import plot_forecast, plot_residuals, plot_prediction, plot_influence, chart_fact_sheet

rng = np.random.default_rng(180)
n = 200
df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D"),
                   "x1": rng.normal(size=n), "x2": rng.normal(size=n)})
df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(0, 0.7, n)
train, test = df.iloc[:150], df.iloc[150:]

fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn")).fit(train).evaluate(test)

def describe(label, fig):
    kinds = [(t.type, t.name) for t in fig.data]
    print(f"{label:34} traces={len(fig.data)} title={fig.layout.title.text!r}")
    return kinds

print(describe("plot_forecast", plot_forecast(fit)))
print(describe("plot_residuals (all, test)", plot_residuals(fit, split="test")))
print(describe("plot_residuals (qq only)", plot_residuals(fit, plot_type="qq")))
print(describe("plot_prediction (test)", plot_prediction(fit, split="test")))
print(describe("plot_influence", plot_influence(fit)))

outputs, coefs, stats = fit.extract_outputs()
sheet = chart_fact_sheet("forecast", outputs, split="test")
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in sheet.items() if k != "alt_text"})
print("alt_text:", sheet["alt_text"][:140], "...")
```

```text
plot_forecast                      traces=3 title='Forecast Plot'
[('scatter', 'Actuals'), ('scatter', 'Fitted (Train)'), ('scatter', 'Fitted (Test)')]
plot_residuals (all, test)         traces=7 title='Residual Diagnostics'
[('scatter', None), ('scatter', None), ('scatter', None), ('scatter', None), ('scatter', None), ('histogram', None), ('scatter', None)]
plot_residuals (qq only)           traces=2 title='Normal Q-Q Plot'
[('scatter', 'Standardized Quantiles'), ('scatter', 'Normal Line')]
plot_prediction (test)             traces=2 title='Predicted vs observed (test)'
[('scatter', 'Predictions'), ('scatter', 'y = x')]
plot_influence                     traces=2 title="Influence plot (bubble area ~ Cook's distance)"
[('scatter', 'Observations'), ('scatter', "Flagged (Cook's D / |resid|)")]
{'plot_type': 'forecast', 'n_forecast': 200, 'forecast_min': -5.721, 'forecast_max': 6.198, 'forecast_last': 1.628, 'n_actual': 200, 'actual_last': 1.628}
alt_text: Forecast of 200 points ranging -5.72 to 6.2, ending at 1.63. ...
```

`plot_forecast` draws one line for the actuals and one each for the training and test fits. A raw-path time-series fit that has also been `forecast`ed adds a forecast line and an interval band. `plot_residuals(plot_type="all")` is a 2 by 2 grid (fitted, Q-Q, time, histogram, 7 traces here); each single-panel type returns just that panel.

## Example 2: tuning, folds and model comparison

`plot_tune_results` takes a `TuneResults` and picks a chart from the grid: `plot_type="auto"` draws a heatmap for two tuned parameters. `plot_cv_splits` takes the splits of a time-series resample set and draws train and assessment windows per fold. `plot_model_comparison` takes the `stats` frames from `extract_outputs()`.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_rsample import vfold_cv, time_series_cv
from py_tune import tune, tune_grid, grid_regular
from py_yardstick import metric_set, rmse
from py_visualize import plot_tune_results, plot_cv_splits, plot_model_comparison

rng = np.random.default_rng(180)
n = 200
df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D"),
                   "x1": rng.normal(size=n), "x2": rng.normal(size=n)})
df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(0, 0.7, n)

wf = workflow().add_formula("y ~ x1 + x2").add_model(
    linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}
res = tune_grid(wf, vfold_cv(df, v=3, seed=1), grid=grid_regular(pi, levels=3),
                metrics=metric_set(rmse), param_info=pi)
for kind in ["auto", "line", "scatter", "heatmap"]:
    fig = plot_tune_results(res, metric="rmse", plot_type=kind, show_best=1)
    print(f"plot_tune_results plot_type={kind:8}", [t.type for t in fig.data])

cv = time_series_cv(df, date_column="date", initial=100, assess=20, skip=0, cumulative=True, slice_limit=3)
fig = plot_cv_splits(cv, target_col="y", date_col="date")
print("plot_cv_splits: folds =", len(cv), "| traces =", len(fig.data))

stats = []
for spec in (linear_reg().set_engine("sklearn"), rand_forest(trees=30, min_n=5).set_engine("sklearn").set_mode("regression")):
    f = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(df.iloc[:150]).evaluate(df.iloc[150:])
    stats.append(f.extract_outputs()[2])
fig = plot_model_comparison(stats, model_names=["linear_reg", "rand_forest"], metrics=["rmse", "mae"], split="test")
print("plot_model_comparison traces:", [(t.name, [round(float(y), 3) for y in t.y]) for t in fig.data])
```

```text
plot_tune_results plot_type=auto     ['heatmap', 'scatter']
plot_tune_results plot_type=line     ['scatter', 'scatter', 'scatter', 'scatter']
plot_tune_results plot_type=scatter  ['histogram', 'scatter', 'scatter', 'histogram']
plot_tune_results plot_type=heatmap  ['heatmap', 'scatter']
plot_cv_splits: folds = 3 | traces = 6
plot_model_comparison traces: [('linear_reg', [0.805, 0.604]), ('rand_forest', [0.884, 0.688])]
```

The last line prints the bar heights that would be drawn, so you can read the comparison without a browser: one trace per model, one bar per metric.

## Example 3: themes and standalone HTML

`apply_theme` restyles any Plotly figure, including ones you built yourself. `create_custom_theme` registers a new palette; it requires the colour keys `primary`, `secondary`, `critical`, `moderate`, `minor`, `background`, `paper`, `text` and `grid`. A figure can be written to one HTML file with Plotly's own `write_html`.

```python
import warnings; warnings.filterwarnings("ignore")
import os, tempfile
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_visualize import plot_forecast
from py_visualize.themes import apply_theme, create_custom_theme, get_theme_colors, list_themes

rng = np.random.default_rng(180)
n = 200
df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D"),
                   "x1": rng.normal(size=n), "x2": rng.normal(size=n)})
df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(0, 0.7, n)
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn")).fit(df.iloc[:150]).evaluate(df.iloc[150:])

for name in ("emerald_dark", "corporate"):
    fig = plot_forecast(fit, theme=name)
    print(f"{name:13} paper={fig.layout.paper_bgcolor} font={fig.layout.font.family!r}")

colors = dict(get_theme_colors("corporate"), primary="#aa3377")
create_custom_theme("brand", colors=colors)
print("registered:", "brand" in list_themes())
branded = apply_theme(plot_forecast(fit), "brand")
print("brand paper:", branded.layout.paper_bgcolor)

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "forecast.html")
    branded.write_html(path, include_plotlyjs="cdn")
    print("html bytes written:", os.path.getsize(path) > 10_000)

from py_visualize import create_dashboard
try:
    create_dashboard()
except ImportError as err:
    print("create_dashboard ->", err)
```

```text
emerald_dark  paper=#0f172a font='Inter, -apple-system, system-ui, sans-serif'
corporate     paper=#f8f9fa font='Arial, sans-serif'
registered: True
brand paper: #f8f9fa
html bytes written: True
create_dashboard -> create_dashboard requires the [dashboard] extra: pip install py-tidymodels[dashboard]
```

## Gotchas (verified here)

- **Figures are lazy.** Nothing is displayed until `.show()` or a file write; in a script the call returns silently.
- **`split="test"` needs `evaluate()`.** `plot_residuals(fit, split="test")` and `plot_prediction(fit, split="test")` read test rows that only exist after `fit.evaluate(test)`. The default is `split="train"`.
- **`create_dashboard()` raises `ImportError` without the `[dashboard]` extra** (Example 3).
- **`plot_tune_results(plot_type="auto")` chooses by the number of tuned parameters**; with two it drew a heatmap plus a best-point marker. Pass `plot_type=` to force a line, scatter or heatmap.
- **The dashboard does not render these figures.** See below.
- **No image export is configured here.** `kaleido` is not installed in this environment, so `fig.write_image` is unverified; HTML export is what Example 3 uses.

## Dashboard

The React dashboard does not embed `py_visualize` figures. Its charts are drawn in the browser, and its palette mirrors `py_visualize.themes.THEMES["emerald_dark"]` (the backend export route notes the mirroring in `api/routes/export.py`). A few backend routes import helpers from the package: `api/routes/results.py` uses `py_visualize.partial_residuals`, and `api/routes/data.py` uses the statistical tests in `py_visualize.dash.utils`. The pages whose charts correspond to `plot_forecast`, `plot_residuals`, `plot_influence` and `plot_prediction` are Model Details (Forecast vs Actuals, Residuals, QQ Plot, Actual vs Fitted, Influence). The captures below come from the dashboard, not from this package.

![Model Details, Forecast vs Actuals: metric tiles, residual diagnostics and the forecast-versus-actuals plot with a train/test split line](../images/dash/dash_details_forecast_vs_actuals.png)

![Model Details, Residuals: the four-panel residual plot](../images/dash/dash_details_residuals.png)

![Model Details, Influence: studentised residual against leverage with Cook's distance thresholds](../images/dash/dash_details_influence.png)

## When to use it, pros and cons

Use it for notebook and script work where you want a consistent, interactive chart from a fit in one call, and for HTML you can send to someone.

| Pros | Cons |
|---|---|
| One call from a fitted workflow to a themed Plotly figure | Output is a figure object; you inspect it by displaying it |
| Shared theme registry with custom themes | Several plots need `evaluate()` first |
| `chart_fact_sheet` gives text and alt text for a chart | The dashboard does not reuse these figures |
| Covers diagnostics, tuning, resampling and curve plots | Static image export needs an extra package not installed here |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 82: Interactive visualizations and dashboards](30-interactive-visualizations-and-dashboards.md)
- [Chapter 100: Signals plots and plot config](77-signals-plots-and-plot-config.md)
- [Chapter 15: Diagnostic plots and residual tests](85-diagnostic-plots-and-residual-tests.md)
- [Chapter 166: py_tune](178-submodule-py_tune.md), the results `plot_tune_results` draws
