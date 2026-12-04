# Dashboard tabs — iPad 12.9 Safari redesign

Scope for Agent C. Findings against the Apple fluid-interface bar, then a redesign spec for every dashboard route and the shared chart, table, form, filter, and export panels. Docs only. Shell, design tokens, workflow, exploration, and feature selection belong to other owners. This file lists P0 / P1 / P2 only for the surfaces below.

Device: iPad 12.9-inch Safari. Design viewports are **1024×1366 portrait** and **1366×1024 landscape**. Both light and dark (`data-theme` / `data-orbital-theme`). Browser chrome and the home indicator eat the edges; sheets and sticky bars use `env(safe-area-inset-*)`.

Later implementation must pass, from `react-dashboard/frontend`:

```bash
npm run lint
npm run build
```

No Hugging Face Space redeploy in this package.

## How to read the current layout

Dashboard routes are `navigation/routes.ts` → `/dashboard/{tab}`, labels in `DASHBOARD_TAB_LABELS`, store list `DASHBOARD_TABS` in `store/navigationStore.ts`, rendered by `renderDashboardContent()` in `App.tsx`. The sidebar lists the same nine items (`components/layout/Sidebar.tsx`).

Tailwind breakpoints are viewport width: `md` 768, `lg` 1024, `xl` 1280, `2xl` 1536. Portrait width is exactly `lg`. Landscape is `xl` and stops short of `2xl` (`max-w-screen-2xl` never binds). The labeled rail is `lg:w-[220px]` (`Sidebar.tsx`). The content column is therefore about **760px in portrait** and about **1100px in landscape**, while `lg:` rules still fire as if the column were a laptop. That mismatch is the layout bug on every dense tab.

Dashboard layout switches on a container, not on `lg`:

| Container name | Width | When it applies |
| --- | --- | --- |
| `portrait-stack` | content `< 900px` | 12.9 portrait with the labeled rail |
| `landscape-bleed` | content `≥ 900px` | 12.9 landscape with the labeled rail |

Name the query `@container dashboard` on `#main-content`’s inner wrapper (the `max-w-screen-2xl` div in `App.tsx`). All rules in this spec use `@900px` / `@container` unless a control is truly viewport-sized (a sheet).

Shell motion, glass, and type are consumed, not redefined here. Interactive dashboard chrome uses a critically damped spring (`damping ≈ 0.8`, response ≈ `0.3s` — framer `type: "spring"`). Bounce only after a flick. Fixed `duration` + easing is reserved for opacity cross-fades under reduced motion. Chart series do not animate for style.

## Inventory

Every row has a finding and a spec section below. Shared panels are specified once and applied inside each tab.

| Surface | Route or mount | Primary files | Priority |
| --- | --- | --- | --- |
| Model Details | `/dashboard/details` | `features/dashboard/ModelDetailsTab.tsx` | P0 |
| Model Comparison | `/dashboard/comparison` | `features/dashboard/ModelComparisonTabNew.tsx`, `model-comparison/*` | P0 |
| Leaderboard | `/dashboard/leaderboard` | `features/leaderboard/ModelLeaderboard.tsx` | P0 |
| Tuning | `/dashboard/tuning` | `features/tuning/components/TuningExplorer.tsx` | P1 |
| Forecast | `/dashboard/forecast` | `features/dashboard/ForecastTab.tsx`, `components/workflow/ForecastPanel.tsx` | P1 |
| What-If | `/dashboard/whatif` | `features/dashboard/WhatIfTab.tsx`, `components/dashboard/whatif/*` | P1 |
| Reconcile | `/dashboard/reconcile` | `features/dashboard/ReconcileTab.tsx`, `components/dashboard/reconcile/ReconcilePanel.tsx` | P1 |
| Reports | `/dashboard/reports` | `features/dashboard/ReportsTab.tsx`, `components/reports/*` | P1 |
| Signals | `/dashboard/signals` | `features/dashboard/SignalsTab.tsx`, `SignalsCharts.tsx` | P1 |
| Page actions | Dashboard header cluster in `App.tsx` | Filters, Import, Export, Clear All | P0 |
| Global filters | `GlobalFilterToggle` / `GlobalFilterDrawer` | `components/dashboard/GlobalFilterBar.tsx` | P0 |
| Export | `ExportButton`, `ExportDialog` | `components/dashboard/ExportButton.tsx`, `ExportDialog.tsx` | P1 |
| Import | `openResultImportPicker` | `App.tsx` `handleImportResults`, `utils/resultBundleImport.ts` | P1 |
| Plotly | `SafePlot`, `ChartFigure`, focus | `components/charts/SafePlot.tsx`, `ChartFigure.tsx`, `ChartFocusModal.tsx`, `plotlyTheme.ts` | P0 |
| Tables | `DataTable`, summary, signals, reconcile | `components/ui/DataTable.tsx`, `model-comparison/ModelSummaryTable.tsx` | P0 |
| Forms | Selects, sliders, file inputs inside tabs | per tab | P1 |
| Empty / loading / error | per tab, plus `EmptyState`, `ChartEmptyState`, `SectionSkeleton` | `components/common/*`, `components/charts/ChartEmptyState.tsx` | P1 |

Suspense fallback for a lazy tab is `SectionSkeleton` (`App.tsx`). Leaderboard, forecast, reconcile, and signals share the generic skeleton label `"Loading..."` because `sectionSkeleton.ts` returns the tab id and the label switch has no arm for those four. Spec: one labeled skeleton per tab (already worded for details, comparison, tuning, forecast, what-if, reports, signals — add leaderboard and reconcile to the same switch).

## Shared contracts

These contracts apply inside every tab. Per-tab sections only record exceptions.

### Plotly (`SafePlot`, `ChartFigure`)

Finding. `SafePlot` is the right funnel: it purges the graph div on unmount (tab switches were crashing in `doFrame`) and deep-merges `plotlyTheme.ts` under the caller layout so paper, font, grid, and the `--series-*` colourway follow the active palette. Many plots then override that with explicit `paper_bgcolor`, `font.size: 10`, and hex series (`#10b981`, `#ef4444`) — caller layout wins, so light/dark tokens lose. `config.displayModeBar` is often `false`, which removes the only touch affordance for zoom. Legends default to Plotly’s top-right and collide with the series on a 760px column (called out for comparison in the existing design review). `ChartFigure` adds a bezel, a status LED, and an off-screen summary; the bezel competes with the data. `SignalsCharts.tsx` imports `react-plotly.js` directly, so it skips purge and theme. `ChartFocusModal` fades and scales from `0.95` over a fixed `0.15s` (`ChartFocusModal.tsx`); comparison uses a separate `FullscreenModal` in `ModelComparisonTabNew.tsx`. Reduced motion is honoured for framer chrome via `MotionConfig`, not for Plotly’s own redraw.

Redesign.

- Every dashboard figure is `ChartFigure` + `SafePlot`. Retire the raw `Plot` import in `SignalsCharts.tsx`.
- Do not set `paper_bgcolor`, `plot_bgcolor`, `font.color`, or `gridcolor` in chart code. Let `plotlyTheme` supply them. Series colours come from `--series-*` (and dash/marker from `plotTheme.ts`), including actual vs fitted vs residual. Semantic red/green for pass/fail stays on `--destructive` / `--success`, read at runtime the same way `plotlyTheme` reads other tokens.
- Portrait (`portrait-stack`): one chart per card, stacked. Height `min(42dvh, 360px)` for a primary series, `240px` for a diagnostic small-multiple. Legend `orientation: "h"`, `y: -0.2`, wrapped. Margins `{ t: 16, r: 12, b: 48, l: 44 }`. Hover label is a pinned callout on tap, not a hover-only tooltip. Mode bar stays off; a 44×44 **Focus** control sits on the card, top trailing.
- Landscape (`landscape-bleed`): the primary chart breaks out to the content padding (full width of the column, 16px inset). Height `min(62dvh, 560px)`. Legend may sit to the right when the container is ≥ 1100px. Secondary charts stay in a two-column card grid.
- Focus: one component, `ChartFocusModal`, used by comparison, details, tuning, forecast, reports tiles, and signals. On iPad it is a sheet inset by the safe area, not a scaled dialog. Open/close is a critically damped spring. Drag down dismisses, with release velocity deciding whether it completes. Reduced motion: opacity only, no drag travel. Dim the page behind it (it is modal). Do not dim non-modal cards.
- Redraw advisory (not a failure if unmet): when `prefers-reduced-motion: reduce`, set Plotly `transition.duration` to `0` on restyle, and do not run the calibration sweep across the plot. Theme changes still re-key via `themeKey` so colours update; they just do not tween.
- `ChartFigure` on iPad drops the corner bezel and the LED. Keep `role="group"`, `aria-label`, and the `.sr-only` summary.

### Tables

Finding. `DataTable` wraps the table in `overflow-auto` and sets header cells `whitespace-nowrap`, with no sticky first column (`DataTable.tsx`). Leaderboard columns (rank, model, group, RMSE, MAE, MAPE, SMAPE, R², MDA, CV sparkline, desirability, action) scroll sideways with no frozen identity column. `ModelSummaryTable` has `overflow-auto` and a sticky header (`rank-table`) and the same sideways problem; the design review already shows metric columns clipped at a narrow width. Signals and reconcile render raw `<table className="w-full text-sm">` with no scroll container. Numbers use `.num` / `tabular-nums` in some cells and `font-mono` in others.

Redesign.

- Portrait: a **record card** list. Each card is one model or one series. The title is the model id (full id in a tap-to-copy row, never only an ellipsis). The primary metric is the largest number, tabular. Secondary metrics are a two-column definition list. Sort and filter stay in a sticky bar above the list. Row tap still calls the existing handler (`navigateToModelDetails` on the leaderboard).
- Landscape: keep the table. First column `position: sticky; left: 0` with an opaque surface (not a second glass layer). Header sticky. Horizontal scroll is allowed for the metric tail and is announced (`aria` on the scroller: “more columns”). Minimum hit on sort headers is 44pt.
- Both: `font-variant-numeric: tabular-nums` on every metric. Empty filter result keeps the toolbar and says “No models match the current filters.” (leaderboard already does).

### Forms

Finding. Native `<input>`, `<select>`, and `<input type="range">` sit beside the design-system `Select`. Several are `text-sm` / `text-xs` on a 14px root. File inputs in Signals are `text-xs`. The What-If slider is a real range input (direct manipulation — keep it) with a small reset icon. Grouped controls use `flex-wrap` in some headers and a non-wrapping `flex` in others (`TuningExplorer` header is `justify-between` without wrap).

Redesign.

- One control height, 44pt, on every dashboard select, segmented control, and primary button. Labels stay above the control, 13px minimum, `--on-surface-muted`.
- Inputs are at least 16px on a coarse pointer so Safari does not zoom the page.
- Segmented controls (tuning Chart / Parallel / Table, comparison Table / Heatmap, details split All / Train / Test) wrap or become a menu when they do not fit. Selected segment uses a spring thumb, interruptible if the user taps another segment mid-flight.
- Press: highlight on pointer-down, commit on pointer-up, cancel if the finger drags off. Use `transform` only, about 100–160ms, scale about 0.97. No `transition: all`.

### Empty, loading, error

Finding. Honest copy is already the strength. Details, comparison, leaderboard, forecast, and what-if use `EmptyState` with a single next step (“Go to Workflow Builder”). Reconcile and chart holes use `ChartEmptyState` and explain *why* (imported vs flat vs no hierarchy). Tuning’s empty state is a centred icon and two paragraphs with **no** button. Reports allows layout editing with a warning banner when there is no result. Signals uses `ChartEmptyState` (“No signals yet”) plus a `role="alert"` error line. Loading is inconsistent: comparison uses `SectionSkeleton` while hydrating and a spinner for backtest/stacking; details uses a hand-rolled spinner; tuning uses a spinner card; what-if uses a spinner card. `EmptyState` animates `y: 10` over 300ms. Two empty components disagree with each other; both answer “what is there” and “what next,” which is the right content.

Redesign.

- One dashboard empty plate: instrument card, left-aligned, icon at 24px inline with the title (not a hero icon). Title, one sentence naming the missing prerequisite, one button. Keep the existing sentences; do not genericise them. Reconcile keeps its three-way reason (no results / imported / flat).
- Loading: `SectionSkeleton` shaped like the tab (chart block + card stack in portrait, chart + table in landscape). No second spinner vocabulary inside the tab except for a button’s own pending state (`Loader2` on Export, Run, Reconcile).
- Error: inline plate, `--destructive` on a tinted surface, the server sentence, and Retry when a retry function exists (what-if, tuning fetch, signals). Toasts stay for export completion. Do not use raw `text-red-500` (`SignalsTab.tsx`).
- Reduced motion: empty entrance is opacity only.

### Global filters

Finding. `GlobalFilterToggle` is a small outline button in the page header, hidden when there is no active result (`GlobalFilterBar.tsx`). The drawer is `fixed` `w-80` (320px) from the right, spring `{ damping: 25, stiffness: 300 }`, click-outside and Escape to close (`useDialogA11y`). It does not pad the safe area. It is not grabbable: no pointer tracking, no release velocity, no rubber-band. Header is an opaque `--bg-secondary` strip. Fields: model multi-select, date range, metric, group. 320px is a reasonable phone sheet and a narrow iPad sheet; the problem is the hard width and the lack of drag, not the field set.

Redesign.

- Portrait: bottom sheet, height `min(70dvh, 640px)`, full content width, grabber, safe-area bottom. Drag follows the finger 1:1; release velocity projects open or closed; rubber-band past the top. Spring from the current offset if the user grabs mid-animation.
- Landscape: trailing sheet, width `min(420px, 36vw)`, top/bottom safe area, same drag-to-dismiss on the X axis.
- Scrim dims (the drawer is modal). Do not stack glass on the page header; the sheet surface is one step heavier than the page (`--surface` solid, or the heavier glass token if Agent A defines a pair — never light glass on light glass).
- Active count badge stays on the toggle. Reset stays in the sheet header, 44pt.
- Applying a filter does not animate the chart series (reduced-motion advisory even when motion is allowed: cross-fade the card, do not tween the line).

### Export, import, and the page-action cluster

Finding. On every dashboard tab, `App.tsx` renders Filters, Import, Export, and (when runs exist) Clear All in the same row as the `h1`. Portrait wraps them under a `clamp`’d title and pushes the first chart down. `ExportButton` returns `null` with no result, opens a `mousedown` dropdown, and disables HTML snapshot, CSV, and HTML report when `serverBacked` is false, with a warning and toasts (`ExportButton.tsx`). `ExportDialog` is a second step for the snapshot. Reports has a **second** export menu (PDF via `window.print`, HTML server-side). Import calls `openResultImportPicker` (`resultBundleImport.ts`): JSON or a CSV bundle (outputs / coefficients / stats). Success toasts and navigates to `/dashboard/comparison`. The picker is the system file sheet, which is correct on iPad. Clear All is a confirm modal (destructive — confirm stays).

Redesign.

- Extract the cluster into `components/dashboard/DashboardPageActions.tsx` so shell layout and dashboard actions do not share an edit. Portrait: one 44pt **Actions** button (shows the filter count). Its menu originates at the button and lists Filters, Import, Export, Clear All. Landscape: the four controls inline, each ≥ 44pt, labels visible.
- Export menu items are 44pt rows. Outside dismiss listens to pointerdown, not only mousedown. Imported-result warning stays the first row, not a toast-only failure.
- `ExportDialog` is the same sheet pattern as filters (portrait bottom, landscape trailing). Chart checkboxes are 44pt rows.
- Import stays a system file picker. After success, land on comparison as today. If the file is unreadable, the existing toast is the error; add one sentence in the toast detail that names the expected shape (JSON result, or CSV outputs/coefficients/stats). Do not invent a second importer UI.
- Reports export stays on the reports toolbar (it exports the tile layout, not the whole dashboard). The page-level Export stays the job snapshot. Label them so they do not look like the same control: page cluster **Export run**, reports toolbar **Export report**.

## Per-tab specs

### `/dashboard/details` — Model Details

Files: `features/dashboard/ModelDetailsTab.tsx`. Child plots: `ForecastActualsChart`, `PredictionIntervalBands`, `ACFPACFPlot`, `CoefficientForestPlot`, `Shap*`, `PDPPlot` / `ICEPlot` / `ALEPlot`, `StoryTab` (lazy).

Finding. The populated page is a source banner, a feature-badge row, a collapsible Filters card (`md:grid-cols-2 lg:grid-cols-4` — four columns at viewport `lg`, so four cramped selects in the portrait content column), a model `Select` plus Save / Export All / Export PDF, then `grid-cols-12` with `lg:col-span-4` info cards and `lg:col-span-8` analysis (`ModelDetailsTab.tsx` around the main return). At 1024px viewport those `lg:` spans apply inside ~760px: the chart column is about 500px and the info column about 250px, with a 500px-tall forecast. Residuals are `grid-cols-1 md:grid-cols-2` at height 250, so portrait shows a 2×2 of tiny plots (`font.size: 10`, mode bar off). Analysis views are already grouped (Forecast, Diagnostics, Attribution) and `flex-wrap`, with `aria-current`. Empty and hydration states are honest. CV folds, SHAP, and relationship plots explain imported-result limits via `ImportedFeatureNotice`. PDF export captures Plotly via `Plotly.toImage`. Several plots hardcode paper colours and `#10b981` / `#ef4444`.

Redesign.

- Portrait: single column. Order: model picker (sticky under the page title), primary metric strip (RMSE, MAE, R² — three numbers, not the whole info card), then the active chart full width, then Diagnostics / Attribution as a segmented control that swaps the chart (one group visible). Filters collapse behind the model picker as “More”. Info card (workflow, engine, formula) sits below the chart. Residual diagnostics are one plot at a time, not a 2×2; a thumbnail strip switches among residual-vs-fitted, residual-over-time, histogram, Q-Q.
- Landscape: two columns, but only inside `@container landscape-bleed`. Info and metric strip in a 320px rail. Chart takes the rest, full-bleed height. Diagnostics may show two plots side by side, never four.
- Light and dark: chart chrome from `plotlyTheme` only. Traffic-light p-values use `--success` / `--warning` / `--destructive`, not hex.
- Focus on the forecast chart reuses `ChartFocusModal`.
- Loading skeleton matches this stack. Empty plate keeps “No Models Available” and the builder action.
- a11y advisory: analysis buttons ≥ 44pt; forecast checkbox row ≥ 44pt; `ChartFigure` summary names the model id and the split.

### `/dashboard/comparison` — Model Comparison

Files: `ModelComparisonTabNew.tsx`; `model-comparison/FilterBar.tsx`, `ModelSummaryTable.tsx`, `MetricsByAggregationSection.tsx`, `ModelAnalysisSection.tsx`, `BestNPanel.tsx`, `CollapsiblePanel.tsx`; `MetricsRankingPanel`, `QuickPresets`, `CustomViewManager`, `WinnerBanner`; lazy `BacktestTab`, `StackingPanel`.

Finding. Sub-tabs Comparison / Backtest / Stacking are a text underline bar (`border-b-2`), `transition-colors`, no press scale. The comparison sub-tab stacks, in order: drill-down breadcrumb, `WinnerBanner`, a `CollapsiblePanel` whose badge is the entire control row (aggregation `Select`, Export Data, residuals `Switch`, grid toggle, chart-type selector, focus), the time-series `Plot` or a `sm:grid-cols-2 lg:grid-cols-3` small-multiple grid (`staticPlot: true`, 120px tall, tick font 8px, fitted line `#10b981`), summary table/heatmap with search and four switches, `FilterBar`, presets, `MetricsRankingPanel` (metric chips, weights, constraints), variable filters, metrics-by-aggregation (closed), per-group error (closed). The first screen is a form. The chart is below it. That is the wrong altitude for an instrument: the common path is “who won, and does the series look right.” Table columns run off a narrow width. Focus exists only for the time-series panel, as a local modal. Backtest and stacking fall back to a centred spinner.

Redesign.

- Portrait stack, top to bottom: sub-tab bar as a 44pt segmented control (Comparison, Backtest, Stacking — Stacking still hidden when `VITE_ENABLE_STACKING` is off). Winner strip: rank 1 with its primary metric, ranks 2–3 as a single tappable row. Primary chart card immediately, full column width, reduced chrome (aggregation and residuals inside the card footer; chart type, grid, and export inside a “Display” menu). Focus control on the card. Summary as record cards (see Tables). Ranking weights, constraints, variable filters, and aggregation stay closed sections below, one open at a time. Small-multiples: one column, 180px, `staticPlot` kept (no decorative motion). Tap still drills into the group.
- Landscape bleed: winner strip and chart share the first row (chart ~70% width). Summary table on the next row with a sticky model column. Control chrome can stay inline because the column is ~1100px; if it wraps, overflow goes into Display rather than a second row of 24px buttons.
- Light/dark: mini-multiple fitted colour from `--series-2` (or the palette’s fitted token), actuals from `--muted` only if contrast holds; otherwise `--on-surface`. Grid badge colours already use `color-mix` on `--success` / `--warning` / `--destructive` — keep that.
- Backtest and stacking inherit the same chart and table contracts. Their suspense fallback is a skeleton, not a spinner.
- a11y advisory: sub-tab `aria-current` stays; chart summary names the aggregation and the selected model count.

### `/dashboard/leaderboard` — Leaderboard

Files: `features/leaderboard/ModelLeaderboard.tsx`, `leaderboardTypes.ts`. Table via `DataTable`.

Finding. Empty state is correct (“No Models to Rank”, action to the data tab). Populated: a one-line honesty note, then a card header that puts the title and a wrapping cluster of metric `Select`, group `Select`, search, Pareto, and Desirability on one row. The table is wide, headers do not wrap, and there is no sticky model column. Row click and the arrow button both open details. A warning banner appears when scores are train-split rather than test (keep it — it is status, not decoration). Pareto and desirability are server-backed only (`showScoringControls`). CV cells say “pending” rather than inventing a sparkline.

Redesign.

- Portrait: sticky tool row — metric select and search. Group, Pareto, and Desirability move into a “Rank” menu (44pt). Body is record cards sorted by the primary metric. The honesty line stays above the list, one line, with the details popover. Train-split warning stays a full-width status row, not a toast.
- Landscape: the current table, sticky model column, 44pt header hits. Sparkline column keeps its real series or the pending badge.
- Do not add motion to sort. Reorder is instant. Press feedback is on the card / row only.
- Empty and “no rows match” stay. Skeleton label becomes “Loading Leaderboard...”.

### `/dashboard/tuning` — Tuning

Files: `features/tuning/components/TuningExplorer.tsx` (scatter, parallel coordinates, `ConfigTable`, local CSV export).

Finding. Three states are centred and button-less: spinner (“Loading tuning results...”), a one-line error (“Could not load tuning results: …”), and empty (“No Tuning Results Available” plus a sentence about grid or Bayesian). Populated header is a non-wrapping row: title, badges, then Chart / Parallel / Table, then CSV. Parallel coordinates is the wrong default drawing on a 760px column (axes become unreadable). Metric and group selects are `w-48` in their own bordered bands. Model filter is a wrap of small colour chips. Plots use `SafePlot` (good) with local `plotBg` / `gridColor` variables. CSV download is client-side and works for imported landscapes — keep that; it is not the server export.

Redesign.

- Empty plate gains the builder action, same sentence. Error plate gains Retry (re-fetch the landscape). Loading uses the tuning skeleton.
- Portrait default view is **Table** (record cards of configurations: params as a definition list, metric large). Chart is opt-in and full width. Parallel is hidden until `landscape-bleed`, then offered in the segment. If the user chose Parallel and rotates to portrait, fall back to Table and remember the choice for landscape.
- Landscape: Chart as the primary full-bleed plot (best point marked with `--success`), Parallel as the second segment, Table as the third. Segment is 44pt with a spring thumb.
- Model chips become 44pt filters. Colour chip is a swatch, not the only label.
- Light/dark through `SafePlot` only; delete the local hex `bestColor = '#10b981'` in favour of `--success`.
- CSV stays a 44pt button. No chart redraw animation on metric change (advisory).

### `/dashboard/forecast` — Forecast

Files: `ForecastTab.tsx` (gate), `components/workflow/ForecastPanel.tsx` (horizon, coverage, method, frequency, model/group, Plotly forecast).

Finding. No `jobId` → `EmptyState` distinguishes imported (“Forecasting needs a live run”) from no runs, with a builder action. With a job, `ForecastPanel` is a card whose first row is a wrapping cluster of text/select controls (`w-36` horizon, coverage, method, frequency) and then the plot. Horizon accepts an integer or a phrase (“1 year”) and shows a step preview plus `role="alert"` for a bad preview. The plot is the decision; the controls are the common path and should stay visible — unlike comparison, they are few.

Redesign.

- Portrait: controls in a two-column form (horizon + coverage, then frequency full width; method only when coverage is set — already conditional). Primary button **Forecast** is full width, 44pt, directly under the form. Chart below, portrait contract. Interval band uses the palette’s interval fill, not a hardcoded rgba.
- Landscape: controls in a 280px rail, chart full-bleed beside them. The rail sticks while the chart scrolls only if the chart is taller than the viewport.
- Empty plate unchanged in copy. Skeleton label already exists (“Loading Forecast...”).
- a11y advisory: horizon input 16px; alert stays next to the field.

### `/dashboard/whatif` — What-If

Files: `WhatIfTab.tsx` re-exports `WhatIfPanel`. Also `FeatureSlider.tsx`, `SensitivityPanel.tsx`, `OptimisePanel.tsx`, `WaterfallChart.tsx`.

Finding. Gates are specific: no job, imported result, metadata loading, all models time-series, missing fitted artefact, generic error with Retry. The live layout is a header card (model `Select`, group, reset) and `grid-cols-1 lg:grid-cols-3` — sliders `lg:col-span-2` with `max-h-[500px]`, prediction in the third column (`WhatIfPanel.tsx`). Viewport `lg` fires in portrait, so the prediction column is squeezed beside a scrolling slider list inside ~760px. Sliders are native ranges (keep: 1:1). Reset is a small icon. Waterfall and sensitivity charts follow the same Plotly issues when they render. TS models get an inline warning and a “switch to {id}” action rather than a dead control.

Redesign.

- Portrait: prediction summary pinned under the model picker (point, delta vs baseline, changed-count). Sliders are the scrolling body, one per row, track height ≥ 44pt, value in a 44pt stepper as well as the range (the range stays the direct manipulation). Reset All stays in the header. Sensitivity and optimise open as sheets, not a third column.
- Landscape (`landscape-bleed` only): two columns — sliders ~60%, prediction and waterfall ~40%. The prediction card sticks.
- Do not split columns at viewport `lg`.
- Loading and empty plates stay, with the skeleton in place of the centred spinner. Error and baseline-mismatch banners stay inline.
- Light/dark: waterfall uses `--series-*` and `--destructive` / `--success` for down/up. No emerald button.
- a11y advisory: each slider has a visible name and value; the range remains keyboard-operable.

### `/dashboard/reconcile` — Reconcile

Files: `ReconcileTab.tsx`, `ReconcilePanel.tsx`.

Finding. The tab refuses to mount the form unless some result is server-backed and has ≥ 2 groups. The empty `ChartEmptyState` explains no results, imported-only, or flat series. Good. The panel’s own empty state (“No workflow results”) is then redundant for the flat case and still possible if the picker list is empty. Config is `grid-cols-1 sm:grid-cols-3` (three fields by 640px — cramped in portrait). View chips (Check Coherence, Reconcile, Compare Methods) are `flex-wrap` `py-1.5` text buttons. Method `<select>` and Run share the row. Results use `grid-cols-3` stat tiles and a raw series table. Error is an inline destructive plate. Run shows `Loader2` on the button (correct) and no page skeleton.

Redesign.

- Keep the tab-level empty plate and its three reasons. Do not show the config form behind it.
- Portrait: config fields stacked (workflow, group columns, total name), then a 44pt segmented control for the three views, then a full-width Run. Stat tiles stack or sit in a 2+1. Series list is record cards (series name, adjustment, coherent flag), not a clipped table.
- Landscape: config in one row, results as a table with a sticky series column, stats in a three-up only here.
- View change is a spring thumb, no chart animation. Compare-methods result stays a stack of method cards; the coherent set is the first line (already).
- a11y advisory: native selects in this panel move to the design-system `Select` so focus rings match; labels stay visible.

### `/dashboard/reports` — Reports

Files: `ReportsTab.tsx`, `components/reports/TileGrid.tsx`, `ReportTile.tsx`, `TemplateGallery.tsx`, `TileEditModal.tsx`, `chartRegistry.ts`.

Finding. The tab is a builder: header (gallery toggle, Print, Export), optional group `<select class="max-w-[180px]">`, warning when there is no active result, template gallery, a count summary, then `TileGrid`. The grid comment says 1 / 2 / 3 columns by breakpoint and uses HTML5 drag-and-drop. HTML5 DnD does not track a finger 1:1 and does not rubber-band; on iPad the reorder gesture is the main interaction and it fails the direct-manipulation bar. Export overlaps the page-level Export (see the cluster spec). Print sets `printMode` and calls `window.print()`. Tiles can be metric, chart, table, text, model summary. Charts inside tiles must follow the Plotly contract. The no-result warning correctly lets the user keep laying out tiles.

Redesign.

- Portrait: one column of tiles. Drag handle is a 44pt grip; reorder uses Pointer Events, 1:1, spring on drop. No HTML5 drag. Template gallery is a horizontal snap row of cards, not a wrap that pushes tiles below the fold. Toolbar is Actions-style: Templates, Print, Export report.
- Landscape: two columns of tiles (three only if a tile is `small` and the container is ≥ 1100px). Same pointer reorder.
- `TileEditModal` is the filter/export sheet (portrait bottom, landscape centred modal is acceptable — it is a modal, dim the page, spring, no scale-from-zero).
- Chart tiles: portrait height follows the portrait chart contract; focus opens `ChartFocusModal`.
- Light/dark: tile surface is one material step above the page. Do not put glass tiles on the glass header.
- Empty-of-tiles: a single “Add a metric card” plate, not a dead grid. The no-result banner stays above it.
- a11y advisory: keyboard reorder can stay as move-up/move-down buttons on the tile; pointer drag is the touch path.

### `/dashboard/signals` — Signals

Files: `SignalsTab.tsx`, `SignalsCharts.tsx`, `AsofWorkflowPanel.tsx`.

Finding. A consumer-tier tool, not a fit result. Banner (`SIGNAL_LABEL`, amber utilities), `AsofWorkflowPanel`, then a form: three CSV file inputs in `md:grid-cols-3`, target / drivers / product / model / dates in `md:grid-cols-4`, forecast-date multi-select plus folds in another four-column grid, then Run / Backtest / Copy as Python. Busy is a status line. Error is `text-red-500`. Empty chart state explains the next step. Results: a `md:grid-cols-4` definition list, a metrics `<table>`, findings, warnings, then `SignalsCharts` (four server figures: divergence heatmap, timeseries, distribution, coverage heatmap) via raw `Plot`, then an optional backtest table. File inputs and the emerald Run button (`bg-emerald-600`) ignore the token set, so light and dark do not restyle them. `md:` columns mean the portrait content column shows three or four fields per row.

Redesign.

- Portrait: one field per row. Files as three stacked drop targets, 44pt, file name under the control. Run is full width and uses `Button` primary, not `bg-emerald-600`. Backtest and Copy as Python are secondary, full width, stacked. Summary definition list is two columns. Each signal figure is its own card, portrait chart contract, through `SafePlot`. Metrics and backtest tables become record cards.
- Landscape: form in a 360px rail (scrolls independently), results and charts in the bleed column. Summary can be four-up here.
- Multi-select of forecast dates stays a list, height ≥ 8 rows, not a 96px box (`h-24`).
- Error uses the shared destructive plate. Amber banner uses `--warning` tokens, not `amber-500` / `amber-600`, so dark mode keeps contrast.
- Copy-python fallback textarea stays; it is the right degradation when the clipboard is denied. Make it full width in both orientations.
- a11y advisory: file inputs keep their labels; charts get `ChartFigure` summaries from the figure title the server already returns.

## Priority (these surfaces only)

### P0 — first implementation wave

1. Container queries on the dashboard content column. Stop using viewport `lg` to split details, comparison, and what-if.
2. Plotly contract: `SafePlot` everywhere (including signals), token chrome, portrait stack, landscape bleed, one focus sheet.
3. Comparison: chart before the ranking form; portrait record cards for the summary table.
4. Leaderboard: portrait record cards; landscape sticky model column.
5. Details: portrait single column; residuals one-at-a-time.
6. Page-action cluster collapses to one menu in portrait. Filter sheet gains drag, velocity, and safe area.

### P1 — second wave

1. Tuning: table default in portrait; parallel only in landscape; retry on error; builder action on empty.
2. What-if: pin the prediction; 44pt sliders; no `lg` split in portrait.
3. Forecast: form then chart in portrait; rail plus bleed chart in landscape.
4. Reconcile: stacked config and record cards in portrait.
5. Reports: pointer-event reorder; one-column tiles in portrait; disambiguate Export report vs Export run.
6. Signals: one-column form in portrait; token colours; `SafePlot`.
7. Shared empty / loading / error plates, including skeleton labels for leaderboard and reconcile.
8. Export dialog as a sheet; 44pt menu rows.

### P2 — craft

1. Drop `ChartFigure` bezel and LED on iPad.
2. Spring thumbs on segmented controls (comparison sub-tabs, tuning views, reconcile views, details split).
3. Unify number typography on `tabular-nums`.
4. Reports print stylesheet that uses the portrait stack and hides toolbars.
5. Ask the shell owner to keep the calibration sweep off the first chart (reduced-motion advisory).

## Implementation targets

New files:

- `react-dashboard/frontend/src/components/dashboard/DashboardPageActions.tsx`
- `react-dashboard/frontend/src/components/dashboard/DashboardRecordCard.tsx` (shared portrait row for leaderboard, summary, tuning, reconcile, signals)
- `react-dashboard/frontend/src/components/charts/useChartMotion.ts` (reads `prefers-reduced-motion`, returns Plotly transition duration 0 or the default)

Edits, when implementation is allowed:

- `react-dashboard/frontend/src/App.tsx` — render `DashboardPageActions`; add `@container dashboard` on the content wrapper; skeleton labels for leaderboard and reconcile.
- `react-dashboard/frontend/src/components/dashboard/GlobalFilterBar.tsx`
- `react-dashboard/frontend/src/components/dashboard/ExportButton.tsx`
- `react-dashboard/frontend/src/components/dashboard/ExportDialog.tsx`
- `react-dashboard/frontend/src/components/charts/ChartFocusModal.tsx`
- `react-dashboard/frontend/src/components/charts/ChartFigure.tsx`
- `react-dashboard/frontend/src/components/charts/SafePlot.tsx` (optional motion flag only)
- `react-dashboard/frontend/src/components/ui/DataTable.tsx`
- `react-dashboard/frontend/src/features/dashboard/ModelDetailsTab.tsx`
- `react-dashboard/frontend/src/features/dashboard/ModelComparisonTabNew.tsx`
- `react-dashboard/frontend/src/features/dashboard/model-comparison/ModelSummaryTable.tsx`
- `react-dashboard/frontend/src/features/leaderboard/ModelLeaderboard.tsx`
- `react-dashboard/frontend/src/features/tuning/components/TuningExplorer.tsx`
- `react-dashboard/frontend/src/components/workflow/ForecastPanel.tsx`
- `react-dashboard/frontend/src/components/dashboard/whatif/WhatIfPanel.tsx`
- `react-dashboard/frontend/src/components/dashboard/whatif/FeatureSlider.tsx`
- `react-dashboard/frontend/src/components/dashboard/reconcile/ReconcilePanel.tsx`
- `react-dashboard/frontend/src/features/dashboard/ReportsTab.tsx`
- `react-dashboard/frontend/src/components/reports/TileGrid.tsx`
- `react-dashboard/frontend/src/features/dashboard/SignalsTab.tsx`
- `react-dashboard/frontend/src/features/dashboard/SignalsCharts.tsx`
- `react-dashboard/frontend/src/components/common/EmptyState.tsx` (dashboard usage only; do not restyle workflow empties in this wave unless the component change is opt-in via a prop)

Do not edit `py_*`. Do not run `deploy/deploy_to_hf.py`.

## Acceptance checks

1. At 1024×1366 and 1366×1024, light and dark, each of the nine routes renders without a horizontal page scroll. Tables may scroll inside their own region in landscape.
2. Comparison and details show the primary chart before any ranking or filter form in portrait.
3. Leaderboard portrait shows one model per card; landscape keeps a table whose first column stays put while metrics scroll.
4. Toggling dark mode recolours SafePlot paper and series, including signals figures, with no leftover `#10b981` / `#ef4444` / `emerald-600` on those surfaces.
5. Filter sheet and chart focus sheet track a drag and finish on a spring; with reduced motion they cross-fade and do not travel.
6. `npm run lint` and `npm run build` in `react-dashboard/frontend` pass.
