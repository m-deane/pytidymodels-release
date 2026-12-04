# explore-g0-2: shared scatter explorer, whole-file rows, as-of panels

Branch `evo/evo-notes-2026-11-w2/explore/explore-g0-2`, from `evo/evo-notes-2026-11-w2/base` (7e411cd).
Run on 2026-11-15 in the worktree, Python 3.12 venv, Chromium through Playwright.

## What was built

| Item | Change | Where |
|---|---|---|
| E1 | The seven chart cards no longer carry the `240px + 1fr` grid class, so each chart takes the card width. | `DataExplorationTab.tsx` |
| E2, E6, M3 | One `ScatterExplorer` for Explore and Model Details > Actual vs Fitted: X Axis, Y Axis, Plot Type, Color By, Trendline, Facet By. Controls a plot type cannot use are disabled and keep their value. | `ScatterExplorer.tsx`, `scatterExplorerData.ts`, `ModelDetailsTab.tsx` |
| E2 | Rows with a missing x or y are left out; month and year categories sort by value; LOWESS is a tricube local linear fit (span 2/3). | `scatterExplorerData.ts`, `cellValues.ts` |
| E4 | `/api/data/explore` returns every row; missing cells are removed from rows on entry; dates are plotted as stored; new Pair Plot card. | `data.py`, `DataExplorationTab.tsx`, `PairPlotChart.tsx` |
| E5 | `GET /api/data/explore/{file_id}/as-of-panels` returns snapshots on evenly spaced vintage days; Facet By offers them as "As-of date (column)"; the as-of card hands the date role to the observation-date column. | `data.py`, `AsOfCard.tsx`, `asOf.ts` |

## Review finding: guards for the lifted row cap

The finding was real. Read in `explorationStats.ts` before the change: `kendallCorr` was a double loop over rows, called for every ordered column pair.

What changed, in place of a row limit on Kendall:

- `kendallCorr` counts concordant and discordant pairs in O(n log n) (sort by a then b, merge-sort inversion count, tied pairs subtracted). It returns the same value as the pairwise loop; the unit test compares the two on six inputs with and without ties, in both argument orders.
- `computePooledCorrelations` reads each column once into a typed array and computes each pair once (i < j), mirrored.
- Kendall therefore stays available at any row count. The planned "disabled above 20,000 rows" option was not added.
- `e2e/explore-large-file.spec.ts` is the gating check: it loads the 135,295-row file and fails if the budgets below are missed or the page logs an error.

Measured on `_md/__data/all_commodities_futures_collection.csv` (135,295 rows, 9 columns, 5 numeric), Chromium at 1366x768, six runs while the machine ran another agent's work:

| Step | Measured (ms) | Budget in the spec (ms) |
|---|---|---|
| Explore opened to first chart, whole file loaded | 11,290 to 13,662 | 60,000 |
| Explore opened to scatter explorer drawn | 11,631 to 14,102 | 90,000 |
| Correlation method switched to Kendall (10 pairs) | 4,316 to 5,373 | 30,000 |
| Trendline switched to LOWESS (500 evaluation points) | 900 to 1,086 | 30,000 |

The scatter drew 135,295 points as one `scattergl` trace. No `RangeError` and no page error in any run. Console errors for font files the worktree dev server refuses (403) are ignored by the spec; nothing else was logged.

Unit timing: `kendallCorr` on one 135,295-row pair runs inside the 226 ms the whole `correlationAggregation.test.ts` file takes.

Other changes for large files: `minMax` replaces `Math.min(...values)` in the column statistics and in the Box and Violin facet ranges; the time series groups rows in one pass and sorts on the stored date text.

## Beyond the plan

- Model Details offers a Group split when the outputs hold more than one group.
- Facet panels: titles sit just above their panel and the row gap is wider, so a title no longer overlaps the tick labels of the row above. A chart title (Model Details) gets extra top margin above the panel titles.
- Narrow explorer (under 560px): panels stack one per row, and the legend is listed under the plot in category order instead of beside it. Between 560 and 900px two panels a row.
- Pair Plot hides the diagonal cells (a column against itself); `PairPlotChart` keeps them by default, so its stored snapshot is unchanged.
- The legend lists colour categories in category order when the first panel lacks some of them.

## Commands and results

```
cd react-dashboard/frontend
npx vitest run src/utils/__tests__/cellValues.test.ts src/components/charts/__tests__/scatterExplorerData.test.ts \
  src/components/charts/__tests__/ScatterExplorer.test.tsx src/features/workflow/__tests__/asOfCard.test.tsx \
  src/services/__tests__/asOf.test.ts src/features/dashboard/__tests__/correlationAggregation.test.ts \
  src/features/dashboard/__tests__/groupExploration.test.ts src/features/dashboard/__tests__/forecastView.test.ts \
  src/__tests__/review_2026_04_19/snapshots/charts.snapshot.test.tsx src/__tests__/review_2026_04_19/a11y.test.ts
```
10 files, all passing; stored chart snapshots unchanged.

```
cd react-dashboard
python -m pytest tests/test_explore_rows_and_as_of_panels.py tests/test_as_of.py -q -p no:cacheprovider
```
28 passed.

```
cd react-dashboard/frontend
E2E_BACKEND_PORT=8141 E2E_FRONTEND_PORT=5241 npx playwright test \
  e2e/acceptance-evo-notes-2026-11-w2/explore e2e/explore-large-file.spec.ts e2e/variable-report.spec.ts --trace off
```
14 passed: the 12 acceptance checks, the large-file check and the variable report spec.

Acceptance output lines from the last run:

```
[e1] 1366px distribution/time-series/correlation/scatter: card 1114px, chart 1080px
[e1] 1920px distribution/time-series/correlation/scatter: card 1504px, chart 1470px
[e2-controls] unavailable under Hexbin: {"trendline":true,"colorBy":true,"facet":true}
[e2-lowess] largest gap between the drawn line and a 10% moving average: 49.45206416333622
[e2-missing] scatter points 252 (months reported by both: 252), at x = 0: 29 (real zeros: 29)
[e2-missing] histogram values 252
[e2-months] legend order: Jan, Feb, Mar, Apr, May, Jun, Jul, Aug, Sep, Oct, Nov, Dec
[e4-rows] header: Exploring: jodi_crude_production.csv 13,121 rows 8 columns Toolbar
[e4-rows] time series runs 2002-01 to 2024-06 (file ends 2024-06)
[e4-timezone] plotted 2006-01-01 to 2021-12-01; file 2006-01-01 to 2021-12-01
[e5] panels: As of 2020-09-30 (8), As of 2021-05-01 (16), As of 2022-01-31 (24), As of 2022-09-30 (32), As of 2023-05-01 (40), As of 2024-01-31 (48)
[e5] Date Column after upload: "date"
[e6] panels: Algeria (192) ... United Kingdom (192), ten panels
[m3] chart: 192 points, traces 2006 ... 2021, Perfect Fit
```

LOWESS reference (statsmodels `lowess(refinery_kbd, brent, frac=2/3, it=0, delta=0.0)` on `refinery_margins.csv`): Algeria y[0]=571.702736, y[1]=557.46761, y[2]=557.050292, y[96]=497.154982, y[191]=460.247961; all rows y[0]=1209.494771, y[960]=1278.554176, y[1919]=1263.931417. The unit test holds the TypeScript fit to these within 1e-6.

## Screenshots

All under `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore/`. Horizontal page overflow was 0px at 1366, 1920 and 390.

- `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore/explore-1366.png`, `explore-1920.png`, `explore-390.png` in the same folder: full Explore page on refinery_margins.csv.
- `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore/explore-1366-pair-plot.png`: Pair Plot card.
- `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore/explore-1366-scatter-as-of-panels.png`: six as-of panels on the GDIST vintage table.
- `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore/explore-1366-scatter-facet-country-year-lowess.png`: Facet By country, Color By Year, LOWESS (taken before the panel-title spacing fix).
- `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore/model-details-actual-vs-fitted.png`: Model Details > Actual vs Fitted, default view.
- `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore/model-details-actual-vs-fitted-facet-split-ols.png`: the same, Facet By Split with OLS.
- `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore/model-details-actual-vs-fitted-390.png`: the same at 390px (taken before the legend-order fix).

## Follow-up: phone width and the facet panel limit

Two defects found in review at 8b08799, both fixed on `evo/evo-notes-2026-11-w2/explore/explore-g0-2-r1`.

**Explore scrolled sideways at 390x844, and three charts were squashed.** Measured on refinery_margins.csv:

| | before | after |
|---|---|---|
| `#main-content` scrollWidth (clientWidth 390) | 633 | 390 |
| Distribution header controls outside the card | 5 | 0 |
| Distribution drawing area, of a 358px card | 75px (0.21) | 236px (0.66) |
| Time Series drawing area | 75px | 236px (0.66) |
| Correlation Matrix drawing area | 64px | 223px (0.62) |
| Correlation cell labels drawn (18 variables) | 324, overlapping | 0 |

Below 640px the Distribution, Time Series and Correlation Matrix headers wrap, the group legend is listed under the plot, and the heatmap shortens its axis labels to nine characters, puts the colour bar above the grid and keeps cell values in the hover when there are more than six variables. Two other rows also widened the page and now wrap: the "Exploring:" banner and the Top Correlations rows. Windows 640px and wider are unchanged (E1 acceptance: 1080px of 1114px at 1366, 1470px of 1504px at 1920).

**Facet By on more than 20 values drew one plot with no message.** On jodi_crude_production.csv (23 years) Facet By = Year now shows "Year has 23 values. Facet By draws up to 20 panels, so one plot is shown." above the chart. Month (12 panels) and Quarter (4) show no note. The component is shared, so Model Details > Actual vs Fitted gets the same note.

Tests: `e2e/explore-phone-width.spec.ts`, `e2e/explore-facet-limit.spec.ts`, and one new case in `src/components/charts/__tests__/ScatterExplorer.test.tsx`. Each failed on 8b08799 and passes now. All 12 Explore acceptance specs, `explore-large-file.spec.ts` and `variable-report.spec.ts` pass (17 passed, ports 8162/5262); `npx tsc -b` and eslint on the changed files exit 0; 25 related vitest files, 288 tests pass.

Screenshots: `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore-r1/distribution-390.png`, `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore-r1/time-series-390.png`, `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore-r1/correlation-390.png`.

Not covered: the Box, Violin, Density and Strip distribution views and the faceted Time Series view were not measured at 390px. On the phone heatmap, two long names with the same start and end get the same short label (`urals…med`); the hover gives the full names.

## Not done, and known limits

- LOWESS has no robustness iterations, so outliers pull it more than R's default line.
- A Facet By variable with more than 20 values is drawn as one plot, with a note saying so; it is not paged into more panels.
- As-of panels use independent axes and a fixed count of six; with Selection = Exact vintage a panel holds only rows published on that day.
- Each as-of panel request runs `apply_as_of` once per panel (a frame copy and date parse each); cost on a large vintage table was not measured.
- First render of the 135,295-row file takes about 12 s on this machine, most of it before the first chart. It was not profiled further.
- Other tabs still shift dates through `toISOString()` (`ModelDetailsTab.tsx` aggregation helpers); not touched.
- `autoDetectColumnRoles` in `DataUploadSection.tsx` still gives the date role to a vintage-named column first; the as-of card corrects it.
