# SW4 textbook impact: py_visualize

Three public behaviours changed. The dashboard id helper is internal, so it does not belong in a chapter.

## What changed

`plot_quantile_scatter` still returns a Plotly figure. The live signature is:

```text
(data, x_col: str, y_col: str, n_quantiles: int = 4, group_col: str | None = None, theme: str = 'emerald_dark', title: str | None = None) -> Figure
```

`group_col=None` is the old one-panel chart. Pass a column and each observed value gets its own panel. Quantile cuts use the rows that remain. A missing group value is dropped. An unknown column raises `ValueError`.

`plot_pacf(residuals, max_lags=20, ...)` keeps that signature. If `max_lags` is past what the sample can support (statsmodels stops below half the length), the function warns and draws the shorter series. On 36 observations the warning is `max_lags=20 does not fit 36 observations (partial correlations stop at 17). Showing 17.` and the bar trace has 18 values (lag 0 plus 17 correlations).

`plot_calibration` was already in `py_visualize.calibration`. It is now in `py_visualize.__all__`:

```text
plot_calibration(truth, quantile_preds, alphas=None, plot_type='reliability', bins=10, title=None, theme='emerald_dark', height=450) -> Figure
```

`plot_type` is `"reliability"` or `"pit"`. A reliability figure has a trace named `perfect` (the line from (0, 0) to (1, 1)) and a trace named `observed`.

`py_visualize.themes.apply_theme` is unchanged:

```text
(fig, theme: str = 'emerald_dark', custom_colors: Optional[Dict[str, str]] = None) -> Figure
```

## Chapters, quickstarts and API pages that are now wrong or incomplete

Chapter 30, `textbook/textbook/chapters/30-interactive-visualizations-and-dashboards.md`, section 30.4. This paragraph is the old bug, written up as advice:

> A second, more consequential pitfall: `group_col` is accepted but silently does nothing.

The next sentence says the body never reads `group_col`, and the printed output says `group_col='does_not_exist' raised no error`. That output is stale. The closing instruction is stale too:

> Do not rely on `group_col` for faceting or filtering.

A call with `group_col="region"` now opens one panel per region. `group_col="does_not_exist"` raises `ValueError: group_col 'does_not_exist' not found in data`.

The same chapter's parameter list (still in 30.4) omits `group_col`. The one-panel examples above that pitfall, including `plot_quantile_scatter(outputs, x_col="fitted", y_col="residuals", n_quantiles=4)`, are still right.

`textbook/textbook/sphinx/api/visualize.md` line 290 still prints `group_col: str = None`. The live parameter is `group_col: str | None = None`. That page also leaves out `plot_calibration`. That page is generated from `docs/api/visualize.rst`, which autofunctions `plot_acf` and `plot_pacf` and never mentions `plot_calibration` or the lag cap. The user guide list in `textbook/textbook/sphinx/user_guide/visualization.md` (the `plot_pacf` bullet near the top) also skips both.

`textbook/textbook/quickstart/MLFLOW_INTEGRATION_QUICK_START.md` imports `plot_acf` and `plot_pacf` from `statsmodels.graphics.tsaplots`. That is a different function. Leave it.

Chapter 85 redraws `plot_prediction`, `plot_residual_lag1`, `plot_residual_boxplot` and `plot_residual_density` in matplotlib because those helpers return Plotly figures. Those calls are still valid. The heteroscedasticity bars and the Cook's-distance stem in `textbook/scripts/generate_ch85_diagnostics_figures.py` are one-off teaching charts. They show up in that chapter only.

Scale-location plots stay in `py_story.visualizations.residual_plots.plot_scale_location`. The storytelling chapters that call it are still pointed at the right function.

## New sections worth writing

**Quantile scatter, one panel per group.** After the one-panel example in 30.4, show two regions on one figure. Quantiles are cut on the rows you keep, so a north point and a south point can share a colour when they sit in the same slice of `sales`. I ran this:

```python
import pandas as pd
from py_visualize import plot_quantile_scatter

df = pd.DataFrame({
    "temperature": [15, 16, 18, 19, 21, 22, 25, 27],
    "sales": [10, 12, 11, 14, 30, 33, 31, 36],
    "region": ["north", "north", "north", "north", "south", "south", "south", "south"],
})
panel = plot_quantile_scatter(
    df, x_col="temperature", y_col="sales", n_quantiles=2, group_col="region"
)
print([a.text for a in panel.layout.annotations][:2])
```

Printed: `['north', 'south']`. North's x values were 15, 16, 18, 19. South's were 21, 22, 25, 27. The same call with `group_col` omitted still returns 4 traces and no `xaxis2`.

**Short residual series and `plot_pacf`.** One paragraph next to the PACF example in 30.3. The default `max_lags=20` used to raise inside statsmodels once the series was shorter than 42 rows. It now warns and stops at `n // 2 - 1`. On `np.arange(36)` that is 17 lags, 18 bars including lag 0.

**Reliability diagram.** Put this under diagnostics. `py_signals` has its own `plot_calibration_curve` for signal reports. `plot_calibration` is the quantile-forecast figure:

```python
import numpy as np
import pandas as pd
from py_visualize import plot_calibration

truth = np.arange(1, 9, dtype=float)
preds = pd.DataFrame({
    ".pred_q10": truth - 1,
    ".pred_q50": truth,
    ".pred_q90": truth + 1,
})
fig = plot_calibration(truth, preds, plot_type="reliability")
print([t.name for t in fig.data])
```

Printed: `['perfect', 'observed']`. The perfect trace is the line through (0, 0) and (1, 1).

## Figures that would help

A two-panel quantile scatter, north beside south, with the quantile legend drawn once. That figure replaces the chapter 30 box that says the grouped call matches the ungrouped call.

A PACF bar chart of 36 residuals with the warning in the caption, so a reader can see 18 bars rather than a traceback.

A reliability diagram with the dashed diagonal and the observed curve, labelled as `plot_calibration`, so it is not confused with the signals calibration curve.
