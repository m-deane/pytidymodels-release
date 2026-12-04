# Dashboard tabs — iPad wireframes

Narrative mocks for the redesign in `03-dashboard-tabs.md`. Each route is drawn at the iPad 12.9 Safari viewports: portrait 1024×1366 and landscape 1366×1024. Light and dark are separate frames. Geometry is the same across appearance; colour is not. The labeled navigation rail is assumed present (shell spec): about 220px, so the content column is about 760px portrait and about 1100px landscape. Safe area is drawn as an inset, not as extra chrome.

Shared legend used in every frame:

- **Title row** is the existing page `h1` (Model Details, Model Comparison, and so on). It is not repeated inside the tab.
- **Actions** in portrait is one button. In landscape it is Filters, Import, Export run, and Clear All when runs exist.
- Chart cards have a 44pt Focus control at the top trailing corner. No Plotly mode bar. No corner bezel.

## Appearance (applies to every frame)

**Light.** Page background is the light canvas token. Cards are a solid raised surface, one step above the page, with a hairline border. Text is near-black on the card and muted slate for labels. The primary button is the accent fill with light label text. Scrims are black at about 30% for a sheet and about 80% for chart focus. Chart paper matches the card, not a second grey. Series use the light `--series-*` colourway. Success, warning, and destructive stay the semantic tokens (a green pass, an amber warning plate, a red error plate) on tinted surfaces, never raw Tailwind red or emerald.

**Dark.** Page background is the dark canvas. Cards are one step lighter than the page so they read as material, not as another glass pane over the header. Text is off-white; muted labels stay above 4.5:1 on the card (advisory). Chart paper matches the dark card. Grid lines are the dark border token. The same semantic plates invert their tint (amber-on-dark, red-on-dark) via tokens, so the signals banner and the train-split warning do not stay “light amber on a dark page” by accident. Focus scrim is black at about 70% so the chart sheet still separates. No light translucent card sitting on a light translucent header.

## Shared chrome inside the content column

### Portrait, both appearances

```
[ safe area ]
Title                          [ Actions ]
[ hydration note, if any, full width, dismiss ]
---------------- content scrolls under the title ----------------
```

Actions opens upward from the button: Filters (with count), Import, Export run, Clear All. The menu is as wide as the button’s anchor plus label, origin at the button, spring. Destructive row is last and uses the destructive label colour.

### Landscape, both appearances

```
Title                     [ Filters 2 ] [ Import ] [ Export run ] [ Clear All ]
```

Each control is 44pt tall. Filters uses the accent fill only when a filter is on. The others are outline. They do not wrap under the title.

### Filter sheet

Portrait: a bottom sheet covering about 70% of the height, grabber centred, safe-area padding at the bottom. Title “Filters”, count, Reset, Close. Fields stacked: Models, Date start, Date end, Metric, Group. Apply is unnecessary — changes commit as the controls change, matching the store today.

Landscape: a trailing sheet about 420px wide, full height, grabber on the leading edge, same fields. The page behind is dimmed in both orientations.

Light sheet surface is the light raised card. Dark sheet surface is the dark raised card. The scrim is the only thing that darkens the charts behind it.

### Chart focus sheet

A near-full-bleed sheet, 16px plus safe area inset. Title of the chart, Close at the trailing top. The plot fills the rest. Drag down (portrait) or toward the trailing edge (landscape) dismisses. Light: chart paper is the light card against a dark scrim. Dark: chart paper is the dark card against a darker scrim. Reduced motion: the sheet appears by opacity only, already at its resting position.

### Record card (portrait tables)

```
[ rank or swatch ]  model id                         metric
                    workflow · group                 RMSE 12.4
                    MAE 9.1    R² 0.86    MDA 0.71
```

The metric named in the header is the largest number. Tap opens the same destination as today’s row click. Light card on light page; dark card on dark page. The selected card uses a 2px accent leading bar, not a filled wash that would hide the numbers.

## `/dashboard/details`

### Portrait light

```
Title Model Details                         [ Actions ]
[ Showing results from: weekly sales          6 models ]
[ model picker, full width, 44pt ]
RMSE 12.4          MAE 9.1          R² 0.86
[ Forecast vs Actuals                    Focus ]
[ one series chart, ~42% of the column height ]
[ Forecast | Diagnostics | Attribution ]  (one group)
[ Model information — workflow, engine, formula ]
```

Diagnostics swaps the chart for a single residual plot. A thumbnail row under the chart lists residual-vs-fitted, over time, histogram, Q-Q. Attribution swaps in coefficients or SHAP, still one plot. Filters live inside Actions → Filters and inside a “More” disclosure under the picker, not as four columns. Empty: a left-aligned plate, “No Models Available”, one button “Go to Workflow Builder”. Loading: a grey chart block and three metric bars in the same stack, label “Loading Model Details...”.

### Portrait dark

Same stack. The source banner is an accent tint on the dark card, not a light blue strip. Metric numbers are off-white tabular. The chart’s zero line and grid come from the dark border token. The empty plate’s icon is muted, not a large faint glyph in the centre.

### Landscape light

```
Title Model Details          [ Filters ] [ Import ] [ Export run ]
[ picker .................................................. ]
| Model info     |  Forecast vs Actuals              Focus |
| workflow       |  [ chart, ~62% viewport height ]        |
| engine         |  [ Forecast | Diagnostics | Attribution]|
| formula        |  if Diagnostics: two plots side by side|
| RMSE MAE R²    |                                         |
```

The info rail is 320px, solid light card. The chart bleeds to the content padding. Residual view shows two plots, not four.

### Landscape dark

Same split. The rail is the dark raised surface. The chart paper matches it. The segment thumb is the accent on a dark track.

## `/dashboard/comparison`

### Portrait light

```
Title Model Comparison                      [ Actions ]
[ Comparison | Backtest | Stacking ]
1  linear_reg          RMSE 11.2
   random_forest 12.8 · prophet 13.1        (tap opens details)
[ Model comparison                    Focus ]
[ time series, legend under the plot ]
aggregation · residuals · Display
[ summary cards, one model each ]
[ Ranking — closed ]
[ Variable filters — closed ]
[ Metrics by aggregation — closed ]
```

The chart is the first instrument, under the winner. Display holds chart type, group grid, and export. Small-multiples, when the grid is on, are a single column of 180px previews with the group name and RMSE. Backtest and stacking replace the body and keep the segment. Empty: “No Workflow Results Available” and the builder button. Loading: skeleton of the segment, a chart block, and three cards. Label “Loading Model Comparison...”.

### Portrait dark

Same order. Winner rank 1 uses the dark card with an accent bar. The chart does not sit on a lighter inset. Closed sections are hairline-separated rows, not nested glass.

### Landscape light

```
Title …                         [ Filters ] [ Import ] [ Export run ]
[ Comparison | Backtest | Stacking ]
| 1 linear_reg  11.2 |  [ chart, full bleed, legend at right ] Focus |
| 2 forest     12.8  |                                              |
| 3 prophet    13.1  |  aggregation   residuals    Display          |
[ summary table: model column stuck, metrics scroll ]
[ ranking panel open as a single row of chips, weights below ]
```

The table is the landscape summary, not cards. Heatmap remains the alternate segment inside the summary header.

### Landscape dark

Same geometry. Sticky model cells are an opaque dark surface so scrolling metrics do not show through. Heatmap cells use the dark-safe sequential scale from the palette, not a light-only green.

## `/dashboard/leaderboard`

### Portrait light

```
Title Leaderboard                           [ Actions ]
Rows and metrics are real or marked pending.
[ metric select ] [ search ]
[ Rank ▾ ]   group, Pareto, Desirability
1  boost_tree · xgboost                 RMSE 10.4
   test · all groups
   MAE 8.2   R² 0.91   CV pending
```

Train-split warning, when present, is a full-width amber plate under the honesty line, before the cards. Empty: “No Models to Rank”, button to the data tab. No-match: the tool row stays, the list says “No models match the current filters.”

### Portrait dark

The honesty line is muted off-white. The pending badge is a neutral outline, not a grey that disappears on the dark card. The warning plate uses the dark warning tint.

### Landscape light

```
Title Leaderboard              [ Filters ] [ Import ] [ Export run ]
[ metric ] [ group ] [ search ] [ Pareto ] [ Desirability ]
| model (sticky) | RMSE | MAE | R² | MDA | CV |    |
| boost_tree     | 10.4 | 8.2 | .91| .74 | ~~~~ | >  |
```

Header stays while the body scrolls. The sparkline is the real fold series or the word pending.

### Landscape dark

Same table. Header background is the opaque dark card. Sort chevron is accent when active. Row hover is a slight lift of the surface, and on touch the row highlights on press and commits on release.

## `/dashboard/tuning`

### Portrait light

```
Title Tuning                                [ Actions ]
Hyperparameter Tuning Results     48 configurations
[ Table | Chart ]          Chart is available; Parallel is not
[ metric ] [ group ]
[ csv ]
| trees 400 · depth 6                         RMSE 9.8  best |
| trees 200 · depth 4                         RMSE 11.1      |
```

Empty plate: the current sentence plus “Go to Workflow Builder”. Error plate: the server sentence plus Retry. Loading skeleton: three cards. Label “Loading Tuning Explorer...”.

### Portrait dark

Best row keeps a success leading bar that is still readable on the dark card. Parameter text is the body colour; the metric is tabular off-white.

### Landscape light

```
Title Tuning                   [ Filters ] [ Import ] [ Export run ]
[ Chart | Parallel | Table ]                              [ CSV ]
| [ full-bleed scatter or parallel axes ]           Focus |
| best point in the success colour                        |
```

Parallel coordinates only exist in this orientation. Axes labels sit at 13px minimum, horizontal, not rotated into the plot.

### Landscape dark

Parallel axes and the scatter grid use the dark border token. The best marker stays the success token so it does not turn into a bright green hex that glows against the dark paper.

## `/dashboard/forecast`

### Portrait light

```
Title Forecast                               [ Actions ]
Horizon          Interval coverage
[ 12        ]    [ 95% ▾ ]
Frequency
[ Monthly ▾ ]
[ Forecast ]
[ chart: history, origin line, future band ]   Focus
12 steps
```

A bad horizon shows the alert under the field in the destructive colour, not a toast. Empty, no job: “No Completed Runs” or “Forecasting needs a live run”, builder button. The imported sentence stays specific.

### Portrait dark

The interval band is a translucent series colour on the dark paper, light enough to see the line, dark enough not to wash the card. The origin line is a dotted border token.

### Landscape light

```
Title Forecast                [ Filters ] [ Import ] [ Export run ]
| Horizon        |  [ chart bleeds, origin marked ]     Focus |
| Coverage       |                                          |
| Method         |                                          |
| Frequency      |                                          |
| [ Forecast ]   |                                          |
```

The rail sticks. The chart does not sit under a second copy of the controls.

### Landscape dark

Rail and chart share the dark surface family. The primary Forecast button is the accent fill; it does not become an emerald rectangle.

## `/dashboard/whatif`

### Portrait light

```
Title What-If                                [ Actions ]
[ model select                         best ]
Prediction  142.6     vs baseline  +3.1
2 changed                          [ Reset All ]
price        [========o----]  12.4     reset
promo        [ off | on ]
[ Sensitivity ]
[ Optimise ]
```

Time-series model: the picker stays, and an amber plate offers “Switch to {id}”. Imported or missing artefact: the empty plate with the existing sentence, no sliders. Loading: skeleton of the prediction bar and four slider rows.

### Portrait dark

The delta uses success or destructive text on the dark prediction card. The slider track is the dark border; the filled portion is the accent. The thumb is a 28pt solid knob inside the 44pt hit row.

### Landscape light

```
Title What-If                 [ Filters ] [ Import ] [ Export run ]
| price  [ range ] 12.4     |  Prediction                 |
| promo  [ off | on ]       |  142.6                      |
| ...                       |  vs baseline +3.1           |
|                           |  [ waterfall ]        Focus |
```

The prediction card sticks. Sensitivity opens beneath the waterfall, not over the sliders.

### Landscape dark

The waterfall’s up and down bars are success and destructive tokens on the dark paper. The sticky card does not turn translucent over the scrolling sliders.

## `/dashboard/reconcile`

### Portrait light

```
Title Reconcile                              [ Actions ]
Workflow result
[ nested weekly ▾ ]
Group columns
[ region, store ]
Total series name
[ Total ]
[ Check coherence | Reconcile | Compare ]
[ Check ]
Series            12
Bottom-level       9
Coherence        98%
region=east      adjustment 1.2     coherent
```

When the tab gate fails, this form is absent. The plate is full width, about 360px tall, title “Reconciliation needs a hierarchical forecast”, and the matching reason (no run, imported file, or flat series). No button that pretends reconcile can run.

### Portrait dark

The coherent badge is a success tint; the violation row is a destructive tint. Both sit on the dark card. The empty plate uses a dashed dark border, not a light grey dash that vanishes.

### Landscape light

```
Title Reconcile               [ Filters ] [ Import ] [ Export run ]
[ workflow ▾ ] [ region, store ] [ Total ]  [ Check | Reconcile | Compare ] [ Check ]
| series (sticky) | adjustment | coherent |
| east            | 1.2        | yes      |
stats in a row of three above the table
```

Compare methods lists one card per method, the coherent set called out in the first line.

### Landscape dark

Sticky series cells are opaque dark. The method select, if reconcile is the active view, is the same 44pt select as the rest of the rail.

## `/dashboard/reports`

### Portrait light

```
Title Reports                                [ Actions ]
[ Templates ] [ Print ] [ Export report ]
Run a workflow to populate tiles…   (only if no result)
[ template snap row: executive · diagnostics · blank ]
12 tiles · diagnostics template
[ metric card ]
[ chart tile                          Focus ]
[ table tile as record cards ]
[ grip ] drag to reorder
```

One column. The grip is 44pt. While the finger is down the tile follows it; on release it springs into the gap. Add tile is a trailing plus that opens a menu at the button: Metric card, Chart, Table, Text note, Model summary. Edit opens a bottom sheet.

### Portrait dark

Tiles are dark raised cards on the dark page. The template snap row’s selected card has an accent bar. The no-result warning is the dark warning tint and does not block editing.

### Landscape light

```
Title Reports                 [ Filters ] [ Import ] [ Export run ]
[ Templates ] [ Print ] [ Export report ]     [ group ▾ if grouped ]
| metric | metric | chart          Focus |
| chart           | table                |
| text            | model summary        |
```

Two columns. A third column only for small metric cards when the column is wide enough. Drag still tracks the finger across columns.

### Landscape dark

The print preview, if opened, uses the light paper only inside the print stylesheet. On-screen dark tiles do not flip to white until print. Toolbars hide in print.

## `/dashboard/signals`

### Portrait light

```
Title Signals                                [ Actions ]
[ warning banner: signal label, full width ]
[ as-of panel ]
Prices CSV          [ Choose file ]  prices.csv
Fundamentals CSV    [ Choose file ]
Macro CSV           [ Choose file ]
Target
Drivers
Product type
Fair-value model
Forecast dates
[ date list, eight rows ]
Folds
[ Run signals ]
[ Backtest by fold ]
[ Copy as Python ]
No signals yet — choose the three tables…
```

After a run, the empty plate is replaced by a two-column summary (direction, strength, confidence, divergence), then one chart card per figure (heatmap, timeseries, distribution, coverage), then findings, then the backtest as cards. Error replaces the status line with a destructive plate. Busy is a status line under Run (“Fitting…”), not a second layout.

### Portrait dark

The banner uses the dark warning tint. Run is the accent button, not a bright emerald block. File rows are dark cards. Chart paper matches. The error plate is not `red-500` on black.

### Landscape light

```
Title Signals                 [ Filters ] [ Import ] [ Export run ]
| Prices file        |  summary four-up                          |
| Fundamentals file  |  [ divergence heatmap              Focus ]|
| Macro file         |  [ divergence over time            Focus ]|
| target, drivers    |  findings                                 |
| model, dates, folds|  backtest table, series column sticky    |
| [ Run signals ]    |                                           |
```

The rail scrolls on its own. Charts stay in the bleed column and do not resize the form.

### Landscape dark

The rail and the chart column are the same dark material family, separated by a hairline, not by a glass stack. Heatmap colours come from the dark sequential scale. The copy-python fallback, if the clipboard fails, is a full-width mono block under the buttons in the rail.

## State frames (every route)

These four states are part of the mock, not extras.

**Empty.** One left-aligned plate in the content column. Portrait and landscape use the same plate; landscape does not stretch it into a hero. Light: dashed border on the light surface. Dark: dashed border on the dark surface. One next action, except reconcile’s gate and tuning’s error, which explain why the action is absent or is Retry.

**Loading.** A skeleton in the same geometry as the populated frame: chart block where the chart will be, card rows where cards will be. No centred spinner. The accessible name is the route label (“Loading Leaderboard...”, “Loading Reconcile...”, and the labels that already exist for the other tabs).

**Error.** Inline plate at the top of the body. The sentence is the server’s. Retry sits on the plate when a refetch exists. Light and dark use the destructive tint token. Export failures stay toasts, because they are completion feedback for a button that remains on screen.

**Reduced motion.** Sheets and segments do not travel. Charts do not tween when a filter, theme, or metric changes. Colour still updates. The skeleton does not shimmer.
