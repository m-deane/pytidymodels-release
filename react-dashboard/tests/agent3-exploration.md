# Agent 3: Data Exploration

Tested via Playwright against http://localhost:5173 (frontend) + http://localhost:8000 (backend).
Initial dataset auto-loaded: `refinery_margins.csv` (1,920 rows × 20 cols, 10 country groups,
date range 2006-01 to 2021-12, outcome `refinery_kbd`, group `country`, date `date`).

## Results

| # | Test | Status | Notes |
|---|------|--------|-------|
| 1 | Navigate to Data Exploration via header nav | PARTIAL | Nav button works only after `pointerdown/mousedown/pointerup/mouseup/click` event sequence; a simple Playwright `click()` is intermittently swallowed because an empty `div.fixed.inset-0.z-50.bg-black/60.backdrop-blur-sm` modal backdrop is left in the DOM after the welcome wizard closes (see fail-1.png). After the backdrop is removed, clicks still toggled between Workflow Builder and Dashboard rather than landing on Data Exploration roughly half the time. |
| 2 | Page renders (not spinner/error) | PASS | Header reads `Exploring: refinery_margins.csv  1,920 rows  20 columns  10 groups`. No error or loading text. |
| 3 | Column / dataset selector visible | PASS | Multiple column selectors present: Distribution column (`refinery_kbd (float64)` ... 17 numeric columns), Q-Q plot column, Time Series Decomposition Date+Value+Group, Scatter X/Y/Color/Trendline, Aggregated Bar Chart group + value + agg, plus toolbar `Group by: country` filter. |
| 4 | Distribution / Histogram chart present | PASS | Plotly bar/histogram (`g.trace.bars`, ~250 path elements), x-axis title = selected column name. By-Group toggle visible. |
| 5 | Data Summary statistics table present | PASS | "Column Statistics" table, 21 rows × 9 cols, headers: `Column / Type / Non-Null / Missing / Unique / Mean / Std / Min / Max`. Sample row: `refinery_kbd  float64  1920  0  1718  1273.16  1492.96  0.00  6145.82`. |
| 6 | Time Series plot rendered with data points | FAIL | "Time Series (refinery_kbd)" panel shows the placeholder text `Set date and outcome columns in Workflow Builder` even though `date` and `refinery_kbd` are already configured. No chart rendered. (See "Blank/Empty Panels" below.) |
| 7 | Correlation Matrix / heatmap present | PASS | Plotly heatmap rendered (18×18, Pearson by default). Method/Aggregation/Top-N selectors work. "Top Correlations" companion list also rendered (e.g. brent↔dubai = 1.00, x30_70_wcs_bakken↔bakken_coking = 0.99). |
| 8 | Change selected column updates charts | PASS | Distribution column selector changed from `refinery_kbd` → `brent`; chart x-axis title updated to "brent" and bar-path count changed (250 → 254). |
| 9 | Change group updates time series | NOT VERIFIED | The toolbar `Group by: country / All groups (select to filter)` control is a custom button-based dropdown (no `<select>`), not exercisable via the same `Object.getOwnPropertyDescriptor` set/dispatch trick. Each programmatic interaction in the section also tended to flip the top-level nav back to Workflow Builder/Dashboard, preventing reliable verification. The Time Series panel is empty regardless (test 6). |
| 10 | Blank/empty panels | FAIL | See list below — three panels render placeholder text instead of content. |
| 11 | Browser console errors | FAIL | 3 Plotly errors captured: `TypeError: Cannot read properties of undefined (reading '_plots')` from `axes.drawOne` → `updateSubplot` → `doFrame` in `react-plotly.js`. |

## Blank/Empty Panels Found

1. **Time Series (refinery_kbd)** — placeholder "Set date and outcome columns in Workflow Builder" even though both columns are already mapped (date=`date`, outcome=`refinery_kbd`, group=`country`). The panel is showing on the Data Exploration page that *displays* the dataset summary so the date column is clearly known to the page.
2. **Time Series Decomposition** — placeholder "Select columns and click Decompose to view trend, seasonal, and residual components". Acceptable initial state (action-gated), but worth noting that pre-filling the configured date/value/group from the workflow store would remove a manual step.
3. **Data Quality** — placeholder "Click 'Analyse Data Quality' to check for issues". Same action-gated pattern; acceptable but pre-running for the active group would reduce friction.
4. **DATE RANGE KPI** — top-row KPI card reads `No date column` despite the dataset having a `date` column with min `2006-01-01` and max `2021-12-01` (visible in the Column Statistics table directly below). Bug: the KPI card is not consuming the same date metadata as the column-stats table. (Earlier visit it showed `2006-01 to 2021-12`, but on the second clean reload after clearing onboarding state it regressed to `No date column` — non-deterministic.)

## Console Errors

```
TypeError: Cannot read properties of undefined (reading '_plots')
    at axes.drawOne (react-plotly__js.js:29032:45)
    at updateSubplot (react-plotly__js.js:52200:22)
    at doFrame (react-plotly__js.js:52263:19)
```
Repeated 3 times during navigation between Data Exploration / Dashboard / Workflow Builder
(re-mounting Plotly while a previous frame is still scheduled). No application-level errors,
but indicates a use-after-unmount race in the Plotly wrapper.

## Other Bugs / Observations

- **Stale modal backdrop.** After the welcome wizard ("Welcome to py-tidymodels") is closed, an empty
  `div.fixed.inset-0.z-50 bg-black/60 backdrop-blur-sm` (no children, `pointerEvents: auto`,
  `opacity: 1`) is left in the DOM and intercepts every click. Playwright reported this directly as
  "subtree intercepts pointer events". Removing the node manually is the only way to unblock clicks.
- **Nav button toggle inconsistency.** Even after the backdrop is removed, clicking the "Data
  Exploration" pill in the header sometimes lands on Dashboard (Model Details) or Workflow Builder
  instead. Dispatching the full `pointerdown→mousedown→pointerup→mouseup→click` MouseEvent chain via
  `dispatchEvent` lands correctly, suggesting an interaction with React's event delegation /
  the onboarding store (the body shows a `20%` tour-progress indicator throughout).
- **Mixed UI controls.** Most filters are native `<select>` (good for testing/a11y), but the toolbar
  `Group by: country / All groups (select to filter)` and the per-card `Toolbar` button are
  button/portal-based custom dropdowns — inconsistent pattern within the same page.
- **Welcome tour state.** `localStorage["onboarding-storage"]` records `hasSeenWizard: true` and
  several dismissed tooltips, yet the wizard continues to appear after a hard refresh in some cases.

## Summary

5/11 PASS, 1 PARTIAL, 1 NOT VERIFIED, 4 FAIL.

Pass: data-load summary, column selectors visible, distribution chart, column-stats table,
correlation heatmap, column-change updates chart.

Fail: Time Series panel is permanently empty despite columns being configured; DATE RANGE KPI
card reads "No date column" while the Column Statistics table shows the same `date` column with
a valid min/max; an empty modal backdrop element blocks clicks after the welcome wizard closes;
3 Plotly `_plots` TypeError errors in the console during view transitions.

Screenshots: `screenshots/agent3-state1.png` (initial dimmed Workflow Builder Data tab),
`screenshots/agent3-state2.png` (Data Exploration rendered correctly),
`screenshots/agent3-state3.png` (Dashboard incorrectly opened from Data Exploration click),
`screenshots/agent3-state4.png` (welcome wizard modal),
`screenshots/agent3-fail-1.png` (Dashboard + Export menu opened by Data Exploration click),
`screenshots/agent3-fail-2.png` (after reload, click landed on Workflow Builder again),
`screenshots/agent3-console.txt` (captured Plotly errors).
