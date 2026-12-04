# Explore tab: decisions still open

Date: 2026-11-14. Repo state: HEAD `e28a3b6` on `evo/evo-notes-2026-11-w2/base`.

Paths are relative to the repo root. Line numbers refer to that commit, before the scheduled Explore fixes change the file.

Two short names are used throughout. `DataExplorationTab.tsx` is `react-dashboard/frontend/src/features/dashboard/DataExplorationTab.tsx`. A chart component named without a folder lives in `react-dashboard/frontend/src/components/charts/`.

This note covers the Explore items that need your call before anyone writes code:

| Id | Topic |
|---|---|
| E1b | Page content stops at 1536px on wide monitors |
| E2a | Faceting falls back to one plot above 20 values, with no message |
| E2b | Hover text names only x and y |
| E2c | The trend line is pooled in one mode and per group in another |
| E2d | Uncoloured scatter points use a fixed colour |
| E3 | Trelliscope |
| E4a | Click from a correlation to the scatter explorer |
| E4b | A lagged view of a relationship |
| E4c | `CorrelationPairsChart` has no page |
| E5c | A summary of a relationship across as-of dates |

The fixes already scheduled are taken as done wherever a recommendation depends on them: charts filling their cards (E1), the scatter explorer defects (E2), whole-file rows and the Pair Plot card (E4), as-of panels (E5), the Facet By select (E6) and the shared explorer in Model Details (M3). Each section says when it does.

## Measurements used below

I ran 2 scratch scripts on repo data for this note. I didn't open a browser. Where a browser figure appears, it comes from the earlier review of this tab at the same commit, and the text says so.

- `react-dashboard/backend/sample_data/refinery_margins.csv`: 1,920 rows, 10 countries, 192 months each (2006 to 2021). It is byte-identical to `_md/__data/refinery_margins.csv`.
- `react-dashboard/backend/sample_data/jodi_crude_production.csv`: 13,121 rows, 49 countries, 23 years. Its first 5,000 rows, which is what Explore loads today, hold 49 countries and 9 years.
- A vintage table built from `_md/__data/generate_gdist_fvm_synthetic.py` the way the acceptance check builds it (`gdistAsOf` in `react-dashboard/frontend/e2e/acceptance-evo-notes-2026-11-w2/explore/exploreSetup.ts`): plant `GOE_NW`, 48 months, 2 vintages each, 96 rows, 80 distinct as-of dates from 2020-02-01 to 2024-01-31. Snapshots were taken with `apply_as_of` from `react-dashboard/backend/services/as_of.py`.

The scripts are `measure.py` and `asof_summary.py` in `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/explore-proposal/`. That folder is temporary, so each section states what was computed.

---

## E1b: page content stops at 1536px

**What exists today**

Every tab renders inside one wrapper, `react-dashboard/frontend/src/App.tsx` line 469: `mx-auto w-full max-w-screen-2xl px-[var(--space-4)]`. It caps the content at 1536px and centres it. `react-dashboard/frontend/tailwind.config.js` and the stylesheets set no other breakpoint, and `--space-4` is 16px (`react-dashboard/frontend/src/index.css` line 228), so a card is at most 1504px wide.

The sidebar is 220px open and 64px collapsed (`react-dashboard/frontend/src/components/layout/Sidebar.tsx` line 176). From those numbers:

| Window | Sidebar | Main area | Card width | Unused |
|---|---|---|---|---|
| 1366 | open | 1146 | 1114 | 0 |
| 1920 | open | 1700 | 1504 | 164 |
| 1920 | collapsed | 1856 | 1504 | 320 |
| 2560 | open | 2340 | 1504 | 804 |
| 2560 | collapsed | 2496 | 1504 | 960 |

The earlier review measured the same card widths in Chromium: 1114px at 1366, and 1504px at both 1920 and 2560. With the sidebar open the cap starts to bite at a 1756px window.

Three details matter for any change:

- The wrapper already varies by tab. Lines 470 to 472 switch its top padding for Build & Execute. The page title row sits inside it too (line 480).
- Chart heights are fixed. The scatter is 420px tall (`DataExplorationTab.tsx` line 2945) and the facet grid has at most 3 columns (line 2783). In a 2308px card a single scatter would be 5.5 times wider than tall.
- No test names the class. A search of `src` and `e2e` for `max-w-screen-2xl` finds only `App.tsx`. The Data tab layout check (`react-dashboard/frontend/e2e/acceptance-evo-notes-2026-11-w2/global/data-tab-layout.spec.ts`) measures the preview table at 1366, 1536 and 1920, so a shell-wide change moves its 1920 figure.

**Options**

1. **Keep 1536px everywhere.** After the E1 fix a chart fills its 1504px card at 1920 and at 2560. Forms and tables keep a readable width. A 2560px window leaves a third of the main area empty.
2. **Lift the cap on Explore only.** It's one condition on a wrapper that already switches by tab, and time series and faceted grids gain the most. It has 2 costs: a single scatter gets very flat unless its height grows with the width, and the page title row jumps sideways when you move between Explore and a capped tab.
3. **Lift or raise the cap on every tab.** One rule for the whole shell. The Data and Build tabs stretch too, while the Data tab layout is being reworked, and wide tables of numbers get harder to scan.

**Recommendation:** It depends on your monitor. At 1920 the cap costs 164px, so option 1. At 2560 or wider, option 2 after the E1 fix lands, paired with a facet grid that adds columns as the card widens.

**Your decision:** Which window widths do you work at: 1920, or 2560 and wider? Should the cap stay, go on Explore only, or go everywhere?

---

## E2a: faceting falls back to one plot above 20 values

**What exists today**

`DataExplorationTab.tsx` line 2781 draws panels only when the split variable has 20 values or fewer: `scatterFaceted && useColor && categories.length <= 20`. Above 20 the code falls through to the single combined plot (line 2878 onwards) and says nothing about why. The tick box stays ticked.

The combined plot has its own limit. The colour list holds 20 entries: 8 theme series (`SERIES_COUNT` in `plotlyTheme.ts` line 49) plus 12 fixed colours (`DataExplorationTab.tsx` lines 113 to 127). Line 2889 wraps around that list, so the 21st value shares a colour with the 1st.

Panels are laid out 3 across at 250px per row (lines 2783 to 2785). 20 values make 7 rows, 1,750px tall.

The refinery sample stays under the limit (10 countries, 16 years). The JODI sample is over it by country (49 values) and, once Explore loads the whole file, by year (23).

The scheduled E6 fix replaces the tick box with a Facet By select. Its check (`react-dashboard/frontend/e2e/acceptance-evo-notes-2026-11-w2/explore/e6-facet-by.spec.ts`) covers 10 panels, so the behaviour above the limit is still open after E6.

**Options**

1. **Keep the limit and say so.** A line above the plot: "country has 49 values. Panels are drawn for 20 or fewer, so this is one combined plot." Smallest change. The 49-country case still has no per-country view.
2. **Stop the choice before it's made.** Show over-limit variables in Facet By as unavailable, with their count. You never land in the silent state. You also can't facet JODI by country at all.
3. **Page the panels.** Draw 12 at a time with previous and next, plus a "sort panels by" choice (name, row count, correlation). This handles any number of values, and it is the Trelliscope idea in small form (see E3). It needs paging state, a per-panel statistic and a rule for shared axes.

**Recommendation:** Option 1, inside the E6 work. Option 3 only if your answer to E3 is "I want this inside the dashboard".

**Your decision:** Message, unavailable entries, or paging? Is 20 the right limit?

---

## E2b: hover text names only x and y

**What exists today**

- The scatter keeps 3 things per point: x, y and the colour value (`DataExplorationTab.tsx` lines 2722 to 2728). The row's date and group are dropped before plotting.
- The hover templates are at lines 2804, 2891 and 2902. Uncoloured points show x and y. Coloured points add the colour value.
- Every value is printed with 3 decimals (`%{x:.3f}`), so 450 reads as 450.000.
- For Month, Quarter, Year and Group the colour label is built from the control's internal key (`__month__`, `__quarter__`, `__year__`, `__group__`, lines 2569 to 2574). By my reading of the template, the hover says `__year__: 2014`. I haven't checked that in a browser.
- The other plot types carry their own templates: `RegressionPlotChart.tsx` lines 93 and 172, `JointPlotChart.tsx` lines 63 and 79, `HexbinPlotChart.tsx` line 42 and `ContourPlotChart.tsx` line 44.
- Actual vs Fitted in Model Details sets no template at all (`react-dashboard/frontend/src/features/dashboard/ModelDetailsTab.tsx` lines 1828 to 1835), so Plotly shows x, y and the trace name.

**Options**

1. **Add the date and the group to every point's hover** when the file has those roles, and print a readable label ("Year: 2014"). Fixed content, no new control.
2. **Option 1 plus a "Hover fields" picker** for extra columns. You choose what a point tells you. It adds another control to a row that already has 6.
3. **Click a point to pin its full row under the chart.** This works on an iPad, where hover is awkward. It's more UI, and a second place to look.

**Recommendation:** Option 1, built into the shared explorer that M3 extracts, so Actual vs Fitted gains the date as well.

**Your decision:** Are date and group enough, or do you want to pick the hover fields yourself?

---

## E2c: the trend line is pooled in one mode and per group in another

**What exists today**

The explorer fits its line 3 different ways and labels none of them:

- Scatter with Color By, single plot: one line through all points, whatever their colour (`DataExplorationTab.tsx` lines 2906 to 2933). The legend says "OLS (R²=…)".
- Scatter with facets: one line per panel (lines 2807 to 2837). The R² shows only on hover (line 2819).
- Plot Type = Regression with Color By on a column or the group: one line and band per colour (`RegressionPlotChart.tsx` lines 60 to 114). With Month, Quarter or Year the colour is dropped for this plot type (`DataExplorationTab.tsx` lines 2635 to 2637), so the fit is pooled again.

The difference is large on repo data. `refinery_kbd` against `brent` in the refinery sample, by least squares:

| Fit | Slope | r |
|---|---|---|
| All 1,920 rows | 0.040 | 0.001 |
| Turkey only | -2.004 | -0.445 |
| United Kingdom only | 3.686 | 0.392 |

Across the 10 countries, 6 slopes are negative and 4 are positive. The pooled line is flat while the per-country correlations run from -0.445 to 0.392.

**Options**

1. **A "Fit" choice next to Trendline,** shown when Color By or Facet By is set: "All points" or "Each group". The legend and the panel titles name which one is drawn. One more control.
2. **A fixed rule: fit per group whenever a split is active.** No new control, and it matches the Regression plot type. Colouring by year puts 16 lines on one plot, and the overall line is gone.
3. **Keep the behaviour and fix the labels.** "OLS, all points (R²=…)" in the legend, R² in each panel title. Cheapest. Per-group lines on a single plot stay reachable only through Plot Type = Regression.

**Recommendation:** Option 1. Default to "All points" on a single plot and "Each group" in panels. That is today's behaviour, made visible and switchable.

**Your decision:** A Fit choice, a fixed per-group rule, or labels only? If a choice, which default?

---

## E2d: uncoloured scatter points use a fixed colour

**What exists today**

With Color By = None the points are `#10b981` (`DataExplorationTab.tsx` line 2900). Everything around them follows the theme:

- Coloured points use the theme's series list (line 2889).
- Plot Type = Regression and Joint draw their points in series 1 (`RegressionPlotChart.tsx` line 38, `JointPlotChart.tsx` line 36).
- The Distribution histogram uses series 2 (lines 1166 and 1237). The Time Series line uses series 1 (lines 1167 and 1323).

Series 1 is `#0072b2` in `react-dashboard/frontend/src/index.css` line 67 and `#5b9fe6` in one of the themes in `react-dashboard/frontend/src/preview-orbital/theme/themes.css` (line 112). So switching Plot Type from Scatter to Regression turns the points from green to blue, and switching theme recolours every Explore chart except this one.

The Decomposition card has the same habit. Its trend, seasonal and residual lines are fixed hexes (lines 2426 and 2427).

**Options**

1. **Series 1.** Same as Regression, Joint and the Time Series line. Changing plot type keeps the point colour.
2. **Series 2.** Same as the histogram bars on this page. Scatter and Regression would still differ.
3. **Keep green on purpose,** read from the theme's accent token so it follows the theme. The scatter stays visually distinct from the other plot types.

**Recommendation:** Option 1. It's one line, and it belongs in the M3 extraction.

**Your decision:** Series 1, series 2 or the accent? Should the 3 Decomposition colours follow the theme in the same change?

---

## E3: Trelliscope

Your note reads "pytrelliscope integration -> separate". I read that as "keep it out of the dashboard". If you meant "give it its own page in the dashboard", tell me, because that flips the recommendation.

**What exists today**

- One notebook, `_md/07-trelliscope_visualization_gallery.ipynb`: 31 cells, 22 of them code. It fits models on `__data/refinery_margins.csv` and writes 4 displays of fitted results (forecasts, residuals, comparisons, CV results) with `trelliscope.Display`. Its last 2 cells start a viewer with `create_dash_app` on ports 8070 and 8051.
- The package is third-party. `_md/README.md` line 22 and the comment in `pyproject.toml` lines 269 to 270 say it's outside the repo extras and that the interactive cells are excluded from CI. `tests/test_architecture/test_notebook_corpus.py` line 79 only checks that the README mentions it.
- It's absent from the project venv: `pip list` shows no trelliscope entry. `pip index versions` finds no distribution named `py-trelliscope2`, `trelliscope` or `py-trelliscope` on the configured index, while `plotly` resolved in the same session. So it can't be declared as an ordinary extra today.
- Where it installs from is unverified. The README says "Install separately" and names no source.
- Nothing under `react-dashboard/` or `py_visualize/` mentions it (`git grep -i trelliscope`).
- `.gitignore` lines 154 to 155 ignore `**/trelliscope_output/`, but the notebook writes to `output/trelliscope` (cell 2), which that rule doesn't match. Running it from `_md/` leaves untracked files.
- The dashboard's own small multiples are the Time Series "Facet" button (`DataExplorationTab.tsx` line 1823) and the scatter facets, 20 panels at most (see E2a). An earlier gap review recorded the missing piece as "Sortable high-cardinality panel review" (`.claude_plans/notebook_ultrareview_roadmap_2026-08-22/WG_gaps.md` line 64).

**Options**

1. **Keep it a notebook.** Tie up 2 loose ends: name the install source in `_md/README.md`, and make the ignore rule match the folder the notebook writes. Nothing changes in the dashboard.
2. **A library helper, still outside the dashboard:** for example, a `py_visualize` function that turns a nested fit's outputs and stats into a panel table with per-panel metrics and hands it to py-trelliscope2. Without the package it raises `ImportError`, the way `py_recipes/steps/umap_step.py` treats its extra. The notebook's 22 code cells shrink to a few lines, at the price of a stable install source and a test that skips without the package.
3. **An export from the dashboard.** A button in Explore or Model Details writes a display folder for download. The package would have to ship in the backend image (`react-dashboard/deploy/Dockerfile`) from a source that's off the package index. That's the opposite of "separate".

The dashboard-native route to the same goal is E2a option 3: paged, sortable facet panels. It uses no extra package.

**Recommendation:** Option 1 now. Option 2 once py-trelliscope2 installs with pip from a source you name. I'd skip option 3.

**Your decision:** Does "separate" mean outside the dashboard? Where should py-trelliscope2 be installed from? Do you want the library helper?

---

## E4a: click from a correlation to the scatter explorer

**What exists today**

- The scatter's X and Y change in 3 places only: the default (`DataExplorationTab.tsx` lines 1046 and 1047) and the 2 selects (lines 2534 and 2542).
- Top Correlations is a list of 6 plain rows (lines 1975 to 2019, built at lines 912 to 924). The rows have no click handler.
- The Correlation Matrix card (lines 1894 to 1973) renders `CorrelationHeatmap` from `FeatureCharts.tsx` (line 203). Its props are data, title, theme, height and `topN` (lines 189 to 208), with no click prop. The same component is used by `react-dashboard/frontend/src/components/reports/ReportTile.tsx` and `react-dashboard/frontend/src/features/featureSelection/EdaPanel.tsx`.
- The plumbing for a click exists. `SafePlot.tsx` passes extra props through to Plotly (lines 102 and 135 to 136), and 2 Explore charts already handle Plotly clicks: `DrillDownChart.tsx` line 135 and `TreemapChart.tsx` line 285.
- The matrix sits near the top of the page and the explorer is the last card (line 2518). A click has to scroll, or the result is off screen.
- The matrix has settings the scatter lacks: a method (Pearson, Spearman or Kendall, lines 1905 to 1914) and, on grouped data, "Mean across group" (lines 1915 to 1932). A cell showing the mean of per-country correlations would open a pooled scatter, which can tell a different story (see E2c).

**Options**

1. **Make the 6 Top Correlations rows buttons.** A click sets X and Y and scrolls to the explorer. Keyboard users get it for free. Only the top 6 pairs are reachable.
2. **Option 1 plus heatmap cells.** An optional click prop on `CorrelationHeatmap`, used by Explore only, so the report tile and the Feature Selection panel stay as they are. Any pair is one click away. Heatmap cells can't be reached by keyboard, and the card needs a hint line because a heatmap doesn't look clickable.
3. **Show the clicked pair in a small scatter under the matrix,** with an "open in explorer" link. You keep your place on the page. It's a second scatter to maintain beside the explorer.

**Recommendation:** Option 2. When the matrix is on "Mean across group", carry the group filter into the explorer or label the scatter as pooled.

**Your decision:** Rows only, rows plus cells, or a preview under the matrix? Should the click scroll to the explorer?

---

## E4b: a lagged view of a relationship

**What exists today**

- The explorer plots Y against X from the same row. It has no lag control: a search of `DataExplorationTab.tsx` for "lag" finds nothing.
- The Statistical Tests card (`StatisticalTestsPanel.tsx`, Relationship category at line 78) can run a Granger test through `POST /api/data/statistical-tests` (`react-dashboard/backend/api/routes/data.py` line 1692). The helper tests up to 4 lags and reports the smallest p-value and its lag (`py_visualize/dash/utils/statistical_tests.py` lines 756 and 1191 to 1193). There's no chart of the relationship at each lag.
- Cross-correlation exists in the library only as private helpers inside recipe steps: `_select_lags_ccf` (`py_recipes/steps/timeseries_auto.py` line 239, behind `step_lag_auto`) and `_max_abs_ccf` (`py_recipes/steps/autocorr_filter.py` line 93, behind `step_select_autocorr_filter`). No dashboard route calls them for display.

Here is what a lag view would show on the refinery sample. The figures are the correlation of `refinery_kbd` in month t with `brent_cracking_nw_europe` k months earlier, one country at a time (192 months each):

| Country | k = 0 | k = 1 | k = 3 | k = 6 | k = 12 |
|---|---|---|---|---|---|
| Denmark | 0.134 | 0.208 | 0.271 | 0.200 | -0.050 |
| Algeria | -0.322 | -0.191 | -0.127 | -0.055 | 0.002 |

Denmark's link doubles by month 3. Algeria's is strongest in the same month and gone within a year. The same-month scatter shows neither pattern.

Two cautions apply to any design:

- Lags have to be taken within a series. Shifting the rows of a stacked panel mixes countries, which is why `step_lag` has `group_by` (`py_recipes/front_door/timeseries.py` line 29).
- Correlations between the levels of trending series are inflated. `step_select_autocorr_filter` exists for that reason: its catalog text (`react-dashboard/frontend/src/data/recipeSteps.ts` line 2835) says it compares residuals after an AR fit. A lag view should let you switch from levels to changes.

**Options**

1. **An "X lag" control in the explorer:** shift X by k periods within each group, 0 to 12, so the scatter, its trend line and the facets show Y at t against X at t minus k. It's small, it runs in the browser, and Model Details gets it too through the shared component. You see one lag at a time, and a row shift equals k periods only when the dates are evenly spaced.
2. **A cross-correlation card.** Bars of r at k = 0 to K for a chosen X and Y, per group, with a significance band and a levels-or-changes switch. It answers "which lag" in one look. It needs a backend route (statsmodels `ccf`, which `step_lag_auto` already uses) and decisions on the defaults.
3. **Both, linked.** Click a bar in the card to set the explorer's lag.

**Recommendation:** Option 1 first. It's the smaller piece and it reuses everything the explorer already draws. Add option 2 once you've used the lag control on real data and know which defaults you want.

**Your decision:** Lag control, cross-correlation card, or both? What maximum lag (12 suits monthly data)? Levels or changes by default?

---

## E4c: `CorrelationPairsChart` has no page

**What exists today**

- `CorrelationPairsChart.tsx` (150 lines) draws a grid of small scatters for the most correlated column pairs, 6 by default and 3 across (lines 37 and 85).
- No page renders it. Its only importer is a snapshot test, `react-dashboard/frontend/src/__tests__/review_2026_04_19/snapshots/charts.snapshot.test.tsx` (lines 43 and 170 to 173), with a stored snapshot in `__snapshots__/charts.snapshot.test.tsx.snap` beside it (line 716).
- It computes its own Pearson correlations on all rows (lines 17 to 32 and 64 to 75). Explore's Top Correlations list comes from `computeCorrelationMatrix` in `react-dashboard/frontend/src/features/dashboard/explorationStats.ts`, which follows the matrix card's method and aggregation settings. Side by side, the 2 could rank pairs differently.
- It turns values into numbers the same way the scatter does (line 61), so an empty cell becomes 0. That's the missing-value defect the E2 fix removes from the explorer.
- Its sibling `PairPlotChart.tsx` is being wired into Explore as the Pair Plot card (E4).

**Options**

1. **Delete it,** along with its snapshot case and stored snapshot. The Pair Plot card and the click-through in E4a cover the same ground.
2. **Wire it in under Top Correlations** as "Top pairs". It needs 2 repairs first: take the pairs from the list above it, and skip missing values. Explore would then have 3 relationship views: this grid, the pair plot and the explorer.
3. **Leave it.** Unused code that a snapshot test keeps alive.

**Recommendation:** Option 1 if you approve E4a. One click on a Top Correlations row then opens the same pair in the explorer, with every control the grid lacks. Without E4a, option 2.

**Your decision:** Delete it, or give it a card?

---

## E5c: a summary of a relationship across as-of dates

**What exists today**

- With an as-of date chosen on the Data tab, Explore requests one snapshot. `appendAsOfParams` (`react-dashboard/frontend/src/services/asOf.ts` line 64) adds the vintage column and the date to `GET /api/data/explore/{file_id}` (`react-dashboard/backend/api/routes/data.py` lines 736 to 797), which calls `apply_as_of` (`react-dashboard/backend/services/as_of.py` line 40).
- The scheduled E5 fix adds as-of panels to the explorer, one scatter per as-of date. Its check asks for at least 2 panels (`react-dashboard/frontend/e2e/acceptance-evo-notes-2026-11-w2/explore/e5-as-of-dimension.spec.ts` line 60).
- Nothing computes a statistic per as-of date.

The test table has 80 as-of dates. Panels can show a handful of them. A summary can show all 80.

Measured on that table, `target_gasoil_spread_m2m3` against `diesel_crack`, one snapshot per as-of date:

| As-of date | Rows in snapshot | Slope | r |
|---|---|---|---|
| 2020-04-01 | 3 | 1.818 | 0.403 |
| 2021-01-31 | 12 | -0.314 | -0.043 |
| 2022-01-31 | 24 | 1.717 | 0.244 |
| 2023-01-31 | 36 | 1.721 | 0.229 |
| 2024-01-31 | 48 | 2.426 | 0.297 |

The full run adds 3 facts:

- 18 of the 80 dates have fewer than 12 rows, and 3 have fewer than 3. The line needs a minimum row count, or its left end is noise.
- Over the 62 dates with 12 rows or more, r runs from -0.087 to 0.346 and the slope from -0.651 to 2.773.
- Hold the months fixed and the picture changes: for the first 24 months, at the 42 as-of dates where all 24 are published, r stays between 0.240 and 0.244. On this table nearly all the movement comes from new months arriving. (The generator's revisions are small: the median change in `diesel_crack` from first to last vintage is 1%.)

Taking the 80 snapshots through `apply_as_of` took 0.25 seconds for this 96-row table. Each call copies the frame and re-parses both date columns (`as_of.py` lines 62 to 64), so a large table with hundreds of as-of dates will cost more. I didn't measure one.

**Options**

1. **Panels only.** The scheduled as-of facets, read by eye. No new code. You compare a handful of dates and guess at the rest.
2. **A summary line under the panels:** r, the slope, or both, against as-of date, computed on the server with the same `apply_as_of` rule so the browser never re-implements vintage selection. Dates below the minimum row count are left out, and a switch chooses "all months published so far" or "same months throughout" to separate new data from revisions. It needs a new route, and a cap on the number of dates for large tables.
3. **An as-of slider on the single scatter,** with a readout of r, slope and n. You watch individual points move as you drag. There's no at-a-glance trend, and every step is a request unless the snapshots are fetched up front.

**Recommendation:** Option 2, with correlation as the default statistic, a 12-row minimum and "all months published so far" as the default window.

**Your decision:** Do you want the summary line, and with which statistic: correlation, slope or both? Which window by default? How many as-of panels should the facets show, given the check only requires 2?
