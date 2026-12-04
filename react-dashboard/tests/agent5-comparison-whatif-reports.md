# Agent 5: Dashboard — Model Comparison, What-If, Reports

## Test Setup

- Frontend: http://localhost:5173 (running)
- Backend: http://localhost:8000 (running, API prefix `/api`)
- Test data: localStorage workflowHistory was empty on the test browser, so testing required injecting a job ID (`d8cd8722-e204-40c2-80db-2bc7b37e6e26`) into `workflow-storage` to trigger `hydrateFromHistory()`. After hydration, the dashboard loaded "Test Job" with 126 models across 18 model variants (linear_reg, lm_boost, null_model, naive_reg, arima_reg, window_reg, rule_fit) over 3 recipes.

## Results

| #  | Test                                                         | Status | Notes |
|----|--------------------------------------------------------------|--------|-------|
| 1  | Navigate Dashboard → Model Comparison                        | PASS   | Tab list shows Model Details / Model Comparison / Tuning / What-If / Reports; Comparison sub-tab is active by default after click. |
| 2  | Leaderboard / summary table renders with rows + metric cols  | PASS   | Table has columns `# / Model / Workflow / Formula / Score / Tr RMSE / Tr MAE / Tr SMAPE / Tr R² / Tr MDA / Test RMSE / Test MAE / Test SMAPE / Test MAPE / Test R² / Test MDA / D-W / LB p / SW p / Adj R² / RSE / Max P / Max VIF / Params`. 18 model rows visible, top rows for naive_reg / window_reg with numeric metrics populated. |
| 3  | Top-3 ranked model cards (1ST, 2ND, 3RD) appear with scores  | PASS   | "1ST naive_reg / Recipe 2_Naive Model / lowest SMAPE / 0.637 SCORE", "2ND naive_reg / Recipe 3_Naive Model / 0.637 SCORE", "3RD naive_reg / Basic Recipe_Naive Model / 0.637 SCORE". |
| 4  | "Model Comparison (Time Series)" chart renders with data     | PASS   | Heading present along with "Model Comparison: Fitted vs Actual" axis labels. Granularity toggles (Raw / Daily / Weekly / Monthly / Quarterly / Yearly), `Show Residuals`, `Export Data`. X-axis years 2006–2022, y-axis 0–7000. Series legend lists Actual + linear_reg, lm_boost, null_model, naive_reg, arima_reg, window_reg, rule_fit (3 recipes × 7 model types = 21 series). |
| 5  | "Summary Statistics" expandable section is present           | PASS   | Section visible with `Table / Heatmap / Export` controls and `Train / Formula / Diagnostics / CV` filter chips, plus `Best / 1-SE Rule / Select All / Clear All / Top 10`. |
| 6  | Backtest sub-tab Vintage Backtesting config panel renders    | PASS   | Heading "Vintage Backtesting — Evaluate model stability across data vintages". Configuration fields: `N Vintages (1-20)`, `Horizon (1-52)`, `Gap (0-12)`, `Metric` with options `RMSE / MAE / MAPE / SMAPE`. |
| 7  | "Run Backtest" button is present on Backtest tab             | PASS   | Button "Run Backtest" present in header. Body text: `Configure parameters and click "Run Backtest" to evaluate model stability across data vintages.` |
| 8  | Comparison sub-tab Export button present                     | PASS   | After clicking back to Comparison, three Export-prefixed buttons present: top-level `Export`, `Export Data` (chart), and Summary Statistics `Export`. |
| 9  | Click What-If tab                                            | PASS   | Tab activates and renders What-If page. |
| 10 | "What-If Analysis" heading + model badge                     | PASS   | Heading `What-If Analysis` present. Model selector dropdown lists all 21 models per group, with `[time series]` badges on TS models and `(best)` marker on `Recipe 3_RuleFit`. |
| 11 | Predictor sliders render for numeric features                | PASS   | 17 `<input type="range">` sliders rendered (one per numeric predictor) plus a country categorical select. Each slider shows current value and min/max (e.g. `brent 74.70 / 30.8 / 133.9`). |
| 12 | "Prediction" card shows a numeric value                      | PASS   | After moving a slider, `PREDICTED REFINERY_KBD: 2,117.53`, `95% CI: [1,761.18, 2,445.78]`, `VS BASELINE: 2,083.02 (+34.510)`. Initial state shows `--` until a slider is moved. |
| 13 | Move a slider → prediction value changes                     | PASS   | Moved `brent` from 75.12 → 85.43; prediction updated to 2,117.53 and baseline-delta `+34.510` rendered. Feature Contribution Breakdown shows "1 feature changed". |
| 14 | "Feature Contribution Breakdown" section below sliders       | PASS   | Section heading present; before slider move: "Adjust features above to see contribution breakdown"; after: "Computing contributions...". |
| 15 | Click Reports tab                                            | PASS   | Tab activates. Heading `Reports — Build custom reports with configurable tiles`, `Hide Templates / Print / Export` toolbar. |
| 16 | Template gallery renders with at least 6 template cards      | PASS   | 9 templates rendered: `Blank Report (EMPTY)`, `Executive Summary (5 TILES)`, `Model Comparison (3 TILES)`, `Forecast Report (5 TILES)`, `Technical Report (6 TILES)`, `Quick Summary (4 TILES)`, `Data Quality Report (6 TILES)`, `Full Analysis (7 TILES)`, `Interactive Report (8 TILES)`. All 6 required templates present. |
| 17 | Click Executive Summary → tiles added to canvas              | PASS   | After click: `5 tiles configured · executive summary template`. Tiles: `Best Model: linear_reg`, `Test RMSE: 102.1577`, `Test R-squared: 0.4886`, `Top Model Summary` (model details with TRAIN RMSE 161.38, TEST R-SQ 0.4886, TEST MAPE 6.33, etc.), `Data Overview`. |
| 18 | "Print" button is present                                    | PASS   | Print button visible in Reports toolbar. |
| 19 | "Export" dropdown button is present                          | PASS   | Export button visible in Reports toolbar (alongside top-level dashboard Export). |
| 20 | Browser console errors                                       | FAIL   | Recurring Plotly error: `TypeError: Cannot read properties of undefined (reading '_plots') at axes.drawOne (react-plotly__js.js:29032) → updateSubplot (52200) → doFrame (52263)`. Error fires on chart re-render across multiple navigations (logged at 4349ms, 14554ms, 87537ms in the same session). Does not break the page (charts continue to render) but indicates an unhandled state-mutation race in Plotly. |

## Console Errors

- **Recurring** `TypeError: Cannot read properties of undefined (reading '_plots')` in `react-plotly__js.js` (`axes.drawOne` → `updateSubplot` → `doFrame`). Triggered during chart re-render when navigating between Dashboard tabs that share Plotly instances (Model Comparison time-series chart, Reports preview tiles).
- Hydration log fired twice on each page load (`Hydrated 1 results from workflow history`) — consistent with React StrictMode double-invocation; not an error but worth noting because it can cause brief mid-render UI flicker.

## Other Observations

- **Hydration UX**: After hydrating from history, the dashboard shows a dismissible banner "Restored results from 1 previous session." — good UX feedback.
- **Active model auto-selection**: What-If automatically selects the best model (`Recipe 3_RuleFit (best)`) which is highlighted in the dropdown, but the predictor sliders that render correspond to the selected model's feature schema (18 features for the chosen Recipe 2_Linear Regression), not the best model. Worth verifying intended behavior.
- **Initial Prediction state**: The Prediction card shows `--` until a slider value is changed. May be confusing — expected UX is to show baseline prediction immediately on tab load.
- **Tab navigation flicker**: Repeated rapid clicks between tabs (especially Backtest → Comparison) occasionally caused the dashboard view to revert to the Workflow Builder root, suggesting either state racing in `navigationStore` or React StrictMode side-effect. Mitigated in the test run by adding 2–4 s waits between clicks.

## Summary

**19/20 passed**. The only failure is the recurring Plotly `_plots` console error on chart re-render, which does not impact end-user functionality but should be tracked. All Model Comparison, What-If, and Reports surface elements are present, interactive, and produce expected output (rankings, time-series chart, leaderboard table, Backtest config, predictor sliders with live prediction updates, all 9 Reports templates with working tile-instantiation).
