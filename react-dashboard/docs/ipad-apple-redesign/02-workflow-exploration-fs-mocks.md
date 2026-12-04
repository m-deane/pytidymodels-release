# Narrative mocks — workflow, exploration, feature selection

Wireframe descriptions for iPad 12.9 Safari. Each frame is something an implementer can build without another interview. Geometry is in CSS pixels. Portrait is 1024 × 1366. Landscape is 1366 × 1024. The shell (status bar, sidebar, app header, contour backdrop, toasts) is described only where it touches these pages. Shell anatomy itself belongs to the shell spec.

Materials named here are the roles in `02-workflow-exploration-fs.md`: chrome glass, data glass (strong), solid primary, series inks. Light and dark swap token values, not structure.

Shared bezel, every frame:

- Sidebar is the labeled 220px rail in both orientations (shell direction). Content column is about 760px in portrait and about 1100px in landscape, after page padding.
- Page `h1` is the shell title (Data, Build & Execute, Data Exploration, Feature Selection). These mocks do not add a second title.
- Reduced motion: underlines, sheets, and discloses appear in place. The frames below describe the resting state, which is the same.

---

## `/workflow/data`

Dataset on the bench: `weekly_sales.csv`, 1,248 rows, 14 columns. Outcome `sales`, date `week`, group `store`. One validation warning. Library contains two saved files.

### Portrait, light

The page is one column on a pale contour field.

Under the shell title “Data”, a chrome-glass strip sticks to the top of the scroller. Left side, three stacked facts in system type: `weekly_sales.csv` in primary ink, `1,248 × 14` in tabular numerals, `Target sales` in vermillion (`--series-6`). Right side, a solid primary button, white label “Continue”, 44pt tall. The strip’s bottom edge fades 12px into the page; there is no heavy black rule.

Below, a data-glass dropzone, full width, about 160pt, dashed bezel. A spreadsheet glyph, the sentence “Drop files here or click to upload”, “Supports CSV files”, “Maximum file size: 100 MB (CSV)”, and a 44pt outline button “Browse files”.

A 44pt disclosure row reads “Dataset library” with a small info badge “2 saved”. It is closed. Under it, a data-glass card “Uploaded files (1)”: one row, filename, size, “1,248 rows · 14 cols”, a completed badge that includes the word “completed”, and a 44pt remove button.

The preview card is next, not last. Header: “Data preview”, tabular “Showing 100 of 1,248”, a 44pt “Fill view” button. The table header (week, store, sales, …) is sticky inside a 360px-tall scrollport. Numeric columns are right-aligned tabular. A 16px fade on the right edge shows that more columns exist. The `sales` column header carries a vermillion tick.

Under the table, “Column roles”. A one-line legend: vermillion square “Target”, orange “Date”, yellow “Group”, accent “Predictor”. Then one 44pt row per column: name, dtype in its series colour, role control. `sales` is Target, `week` is Date, `store` is Group. A 2px accent tick sits under the sales row.

Further down, full-width cards: “Data validation” with a warning glyph and the word “Warning”, the date-range banner, as-of, date window, group categories, filtered dataset, insights, and the NaN card (only if the target has missing values). Each card is strong data glass, not a card nested in a washed-out card. A second “Continue” sits at the end, same primary button, for someone who decided on the NaN strategy.

Light specifics: glass bands are white at about 65% (chrome) and 94% (data). Primary button is the brand fill with `--on-primary` text. The contour lines are barely visible through chrome and invisible through data glass. Warning text is the theme’s warning ink on a warning-tinted fill, plus the word Warning.

### Portrait, dark

Same stack, same order, same control names. Chrome glass is the dark slate at about 55% opacity; data glass is the stronger dark slate so the preview numerals stay light-on-dark. Series colours are the dark-theme series tokens: vermillion still means target and does not shift to amber. The primary Continue button stays solid, not a translucent pill. The dropzone dash is the dark border token and brightens to primary on press. Table gridlines are the dark border, header fill matches data glass so rows sliding under it do not show the contour. The validation card’s warning ink is the dark warning token, still paired with the word Warning. No grey hex, no `#3b82f6`.

### Landscape, light

Two panes.

Left, 280px, sticky: compact dropzone (about 88pt, same copy, button full width), the library disclosure (open in this frame, because the mock shows saved files), then saved rows. Each saved row is 44pt: name, “rows · cols · size · relative time”, the word Load as a trailing text button, a 44pt trash button with the accessible name “Remove …”. Bulk delete is stacked: label “Bulk-delete by prefix”, field, full-width destructive “Bulk delete”. Example datasets follow, difficulty badges in info / series-orange / series-purple with the words beginner, intermediate, advanced. The rail scrolls on its own if the list is long; the stage does not move with it.

Right: the same sticky summary strip (filename, counts, target, Continue). Under it the preview uses the full stage width, table taller (about 480px) because landscape height is the scarce axis and the grid is the instrument. Role assignment is a horizontal wrapping chip row, not a long vertical form: each chip is 44pt, selected role filled with the role colour at low mix and the role word in ink. Secondary decision cards (validation, NaN) are full stage width. Banners and insights sit two-up only when each card’s text fits; otherwise they stack. The light materials match the portrait light frame.

### Landscape, dark

The landscape split, painted with the dark tokens from the portrait dark frame. The rail is chrome glass, slightly heavier than the stage’s data glass, so the eye reads “controls on the left, measurements on the right” the way a heavier sidebar reads against a header. Continue remains solid primary. Selected file row has a 2px primary leading tick plus a 10% primary mix, visible on the dark rail. Scroll-edge fade on the preview uses a dark scrim, not a white one.

### Data states worth building beside the happy path

**Empty, both orientations, both themes.** No strip of facts. Dropzone first, library disclosure open. Saved card shows the empty sentence “No saved datasets yet” with a 24px drive icon at full muted ink (not 40% opacity). Preview card is the shared empty: “Nothing to preview yet”, flush left, no giant faded icon, no button (the dropzone is the action). Roles card is absent. Continue is absent, not a disabled ghost, until a file exists. Light and dark differ only by glass and ink.

**Uploading.** The new file row shows a spinner and the word “uploading”. The dropzone stays usable. No full-page takeover.

**Parse failed.** The file row shows the failed badge with the word “failed”. An `InstrumentError` under the dropzone repeats the toast sentence (“Failed to parse …”) with “Try again”.

**Preview sheet.** From “Fill view”. Portrait: the sheet covers the content column, drag handle centred on the top bezel, title “Data preview”, 44pt Close, table fills the sheet, header sticky. A slow drag rubber-bands and settles shut only past the threshold; otherwise it returns. Landscape: the sheet covers the stage and leaves the rail visible. Dark sheet uses modal glass, light sheet uses the light modal glass, both opaque enough to read.

---

## `/workflow/build`

State used in the happy frames: outcome is set, one recipe with a formula, one enabled model, split is the default time split, tuning is off, required 3/3, depth Guided, code hidden, run idle. “Will do” sentence and the compact run ledger are visible. Execute is not gated.

### Portrait, light

Shell title “Build & Execute”. Immediately under it, a two-row chrome-glass stepper, sticky.

Row 1, six equal pills, each at least 44pt: Data, Recipe, Model, Split, Tuning, Execute. Each has its vernier glyph (check, check, check, check, empty ring, check) and the label in system type. The active pill is Data, accent ink, with a 2px underline that is the width of the pill. No initials, no hidden labels.

Row 2: “Required 3/3” with a check glyph, then a segmented control whose thumb sits on the full word Guided, with Standard and Expert spelled beside it. If the words cannot fit at the user’s text size, this mock’s fallback is a single 44pt button reading “Guided” that opens a sheet — the frame for default text size shows the three words. Trailing: 44pt icon buttons Code, AI, More, each with an accessibility name. A 12px fade under the band.

The Data section card is strong data glass. Its header repeats the check and “Data”, and the decision line “Target: sales”. Guided depth shows the headline row of the few controls that matter, plus “Customise”.

Recipe, Model, Split, Tuning, and Execute follow as the same kind of card, collapsed to a sentence. Recipe’s sentence names the step count. Model’s sentence names the one model and engine. Split’s sentence names the percent and “time split”. Tuning’s sentence says tuning is off. Execute’s badge reads the ready summary with the fit count in tabular numerals.

The run dock is chrome glass stuck to the bottom of the scroller, above the home indicator (safe-area padding). First line is the “Will do” sentence. Second line is the compact ledger (fits, time). Third line is a full-width solid primary “Start”. The dock’s top fades so the Execute card scrolls under it.

Light: white chrome glass, dark ink, primary Start, accent underline. Cards are near-opaque white. The contour shows only in the gaps between cards.

### Portrait, dark

Same two-row stepper and the same card order. Glass is dark slate; ink is light. The active underline is the dark-theme accent. Glyphs stay the same shapes (ring, dot, check, lock) and do not rely on a green that disappears on slate. Start is solid primary, light label. The ledger numerals are tabular and light. The fade under the stepper is a dark mask. Section cards use strong dark data glass so the decision sentences stay high contrast when they slide under the stepper.

### Landscape, light

One sticky stepper row, chrome glass: “Required 3/3”, then the six labelled pills (no summary subtitles; those sentences are in the accessibility name and the section cards), then Guided / Standard / Expert as full words, then buttons whose visible labels are “Code” and “AI”, then More. All of this fits at 1366px because the content width is about 1100px and the labels are short. Pills are 44pt. Underline springs along the row; the resting frame shows it under Data.

Body is a single column of the same section cards, full stage width, because code is off. The run dock is full width of that column, safe-area aware, Start at the trailing edge rather than stretched, “Will do” and the ledger on the leading side. Light materials match portrait light.

**Code on, landscape light (second frame).** The stage splits. Builder column about 58%, code column about 42%, data glass, a hairline glass border between them. The code column sticks to the visible scroller, height matching that visible area, not the whole screen including Safari chrome. The stepper and the run dock span only the builder column. The code header shows the active section name. Turning code on does not squeeze the stepper labels into initials.

### Landscape, dark

The one-row stepper and the dock, in dark chrome glass. If code is on, the code pane is strong dark data glass so the monospace remains the brightest surface in that column, heavier than the stepper. Start stays solid. The divider is the dark glass border, not a heavy 2px black rule.

### Build states

**Portrait, missing target.** Execute pill shows the lock glyph and is not selectable. Its accessibility name includes “Select an Outcome (target) column first”. Required reads “2/3” or whatever the store has, with the ring glyph rather than a check. Start is disabled, and the first blocking sentence sits above it in warning ink with the word that names the block. The rest of the page is unchanged.

**Guided recipe, customise open.** The Recipe card grows. The extra controls (shortlist, recipe studio toolbar, formula strip, pipeline) fade and expand with a critically damped spring. In portrait the pipeline is full width and the inspector, if a step is selected, is a sheet over the card, not a 22rem column. In landscape the inspector is the trailing 22rem column inside the card. Dark and light use data glass for the inspector so it is heavier than the stepper and lighter than a modal.

**Running.** The config cards sit under a dim scrim. The Execute progress block and the dock stay at full contrast. The dock reads “Training in progress” (or the current workflow name), elapsed, ETA, a progress track whose fill has settled on the latest percent, and a 44pt “Cancel”. Portrait dock stacks the sentence above Cancel. Landscape dock keeps them on one row. No bounce on the progress fill.

**Failed.** Dock status word “Failed”, the error from the run, “Start” available again as a retry. Scrim clears. Inline `InstrumentError` at the top of the Execute card repeats the message so a dock that has scrolled away is not the only copy.

**Clear all.** A sheet, not a small centred box lost on a 12.9 screen. Title “Clear all configuration?”. Body states that uploaded data and column roles remain. Buttons “Cancel” and “Clear all”, 44pt, destructive on the second. Portrait sheet hugs the bottom. Landscape sheet is a centred column about 480px wide, same spring. Dark uses modal glass.

**Save template.** A short inline band under the stepper: label “Workflow template name”, field, the sentence that counts recipes and models, Save and Cancel. It is data glass, not a second sticky bar.

---

## `/exploration`

Happy path: the same `weekly_sales.csv` is loaded, group `store` with several stores, global dashboard filter empty, distribution on `sales`, correlation top 10, no decomposition result yet.

### Portrait, light

Shell title “Data Exploration”. A chrome-glass source banner sticks under it: database glyph, “Exploring: weekly_sales.csv”, badges “1,248 rows”, “14 columns”, “8 groups”, and a trailing 44pt “Tools” toggle (off). The banner is one wrapping block, not a tiny green strip. Leading edge is a 2px accent tick; the fill is chrome glass, not a solid green wash.

Group card, data glass: “Group by: store”, multi-select full width, “Show all” if a subset is selected.

Drill-down card, full width, title “Drill-down by group”, plot 280px tall, legend under the plot if more than one series. Treemap card directly underneath, same height. They are not side by side.

Overview is a 2×2 of readout tiles: Rows, Columns, Missing, Date range. Labels are small uppercase vernier type. Values are large tabular. Missing uses warning ink only because the percent is above zero, and the label still says “Missing values”.

Column statistics card: title, 44pt Expand, 44pt “Export”. Table in a 300px scrollport, header sticky inside it, right-edge fade.

Distribution card anatomy, repeated by every chart card:

- Title row: “Distribution”, badge “By group” if more than one store is drawn.
- Instrument strip, wrapping: a horizontal scroller of 44pt type segments (bar, line, area, box, violin, density, strip) with edge fades; a full-width column select; HTML and PDF as labelled 44pt buttons; facet select when the type needs it.
- Plot, 280px, legend in a row under the plot (store names, series tokens, not a rainbow of raw blues).
- No mode bar unless Tools is on.

Time series card: same anatomy. Type segments, “Lin Y” / “Log Y” as a 44pt toggle, “Facet” as a 44pt toggle. One plot, not a grid of 160px sparklines, unless Facet is on — then a single column of 200px plots, one store each, ticks at least 11px.

Correlation card: method, aggregation, and top-N selects stacked full width. The heatmap is capped near 70% of the screen height. Default top N in this portrait frame is 10. Top-correlations card below is a list of pairs, a meter, and a tabular coefficient. Positive meters are success, negative are destructive, and the number is always printed.

Missing-values card stacks its three summaries.

Data quality card: group select, 44pt “Analyse data quality”, and the resting sentence “Click Analyse data quality to check for issues” as a short empty, not a 256px blank.

Q-Q, aggregated bar, and scatter follow. Scatter’s five fields are a two-column form (X, Y, plot type, colour, trendline) plus Faceted, then a 280px plot. The plot type control is a select, not eight radio buttons.

Light: paper of the plots matches the light plotly theme. Gridlines are faint. Glass cards are near-white. Series colours are distinguishable on white and are not the old fixed hex list.

### Portrait, dark

The same stack. Source banner is dark chrome glass with light ink; the accent tick remains. Badges use the dark badge styles already in the app. Plot paper and grid come from the dark theme merge; trace colours are the dark series tokens, still in the same order, so a store that was series-1 in light is series-1 in dark. Legend chips under the plot use dark data glass and light ink, never a transparent legend sitting on the series. Warning missing-value figure uses the dark warning token. Heatmap colours are the theme’s heatmap, readable on dark paper. The Tools toggle’s on-state is a primary mix, not a neon outline.

### Landscape, light

Source banner is a single non-wrapping row: name truncates, badges stay, Tools at the trailing edge.

Overview is four tiles in one row.

Drill-down and treemap share one row, equal columns, 420px plots, legends in a gutter to the right of each plot rather than underneath.

Distribution and time series are full-bleed: the card’s plot runs to the page padding edge. The instrument strip is one horizontal row, 44pt, scrolling sideways if the segments do not fit, title staying on its own line above the strip. Plot height 420px. Legend in a 160px right gutter.

Correlation uses the bleed, top N still user-controlled, cap 70vh. Scatter’s form is one row of fields, plot bleeding, legend in the gutter.

Missing-values can be three-up. Decomposition, if a result existed, would be a 2×2 of components; in this frame it is still the empty prompt plus the controls on one row (period, model segments Additive / Multiplicative, Decompose button).

Light materials match the portrait light frame. Bleed does not paint the plot under the sidebar or the home indicator; it only cancels the card’s inner padding.

### Landscape, dark

The landscape geometry with the dark plot theme, dark glass cards, and dark series. Full-bleed plots meet dark data glass, not the raw page background, so the contour backdrop does not stripe through the chart. The legend gutter is dark data glass with a hairline, heavier than the plot paper so labels stay readable. Heatmap and Q-Q use the same dark paper as the time series, because `SafePlot` owns the paper colour.

### Exploration states

**No dataset, any orientation, either theme.** One data-glass card. Flush-left empty: search glyph, “No data available”, the sentence about uploading in the workflow, button “Go to workflow builder”. No chart ghosts. Light and dark are ink and glass only.

**Grouped results only (fit outputs, no CSV).** Portrait: banner “Grouped results”, a statistics table, then the actual-vs-fitted chart with a group select. Landscape: table on the left half, chart on the right, select in the chart header. Both themes use series tokens for actual vs fitted (two series, not two hex colours).

**Backend group load.** The time-series title shows a spinner and the word “Loading”. The previous plot remains until the new one arrives, so the card does not collapse. Reduced motion: spinner may rotate; the plot does not tween.

**Not enough numeric columns.** The correlation card’s body is the short empty “Not enough numeric columns” with the count. The 400px blank frame is gone.

**Global group filter set.** Under the group card, one sentence: “Also limited by the dashboard group filter: store A, store B.” A 44pt “Clear local filter” clears only the exploration selection. The dashboard drawer is not opened from here.

**Quality failure.** `InstrumentError` inside the quality card: “Failed”, the server message, “Try again”. The analyse button stays.

---

## `/feature-selection`

Happy path: a dataset is loaded, EDA has returned, three methods are selected, none have been run, parallel workers and stability folds are the defaults, the catalogue loaded, under the 25-method cap.

### Portrait, light

Shell title “Feature Selection”. No second heading. One muted lede: catalogue steps run on every row of a dataset, each in its own process.

Dataset card, strong data glass, full width. “1. Dataset”. A 44pt button “Upload CSV or Parquet”. Under it, label “Or a saved dataset” and a 44pt select. Filename reads under the button once chosen. Then outcome, date, and group, each a label plus a 44pt select, full width. This card is not sticky in portrait; the run dock is.

EDA card. Stat line: rows, columns, numeric count, tabular. Warnings, if any, in a warning-bordered list that includes the word warning. Column table shows name, role, missing percent, and mean, with a right-edge fade and a one-time hint “Swipe sideways for more columns”. Role “datetime” is series bluish-green, not amber. Missingness chart full width, short. Histogram 280px for the selected numeric column, a 44pt column select above it. Correlation and VIF follow; a wide correlation scrolls inside the card.

Methods card. Search field 44pt, labelled “Search methods”. A chip strip of the three selected step names, each chip removable. The catalogue is a scroll area about 60% of the screen tall. Rows are 44pt: checkbox, mono step name, muted group. Selected rows have a 2px primary tick. A group heading separates catalogue groups. Param disclosure for one method is open: one column of fields, “Reset to defaults” at 44pt.

The run dock sticks to the bottom, chrome glass, safe-area padding. Two fields, “Parallel workers” and “Stability folds (0 = off)”, each 44pt. The sentence “14 candidate columns · max 25 methods”. A full-width primary button “Run 3 methods”. No error line in this frame.

Results card shows the dashed empty “No method results yet” as the shared flush-left empty, with a “Run methods” action that focuses the dock. Consensus is absent.

Light: white data glass on the cards, white-65 chrome on the dock, solid primary Run, dark ink, series role colours on the EDA table.

### Portrait, dark

Same column. Dataset and EDA and methods are strong dark glass. The dock is dark chrome glass, heavier in appearance than the cards (less transparent, clearer edge). Run is solid primary with light text. The empty results sentence is muted light ink, not a grey that fails on slate. Chips are a dark mix of primary with light text. The table header fill matches the card so it does not turn into a light stripe. Correlation paper is the dark plotly theme.

### Landscape, light

Two columns.

Left rail, 320px, chrome glass, sticky: the dataset block (upload, saved, three role selects), the selected-method chips, and the run dock (parallel workers, stability folds, candidate count, “Run 3 methods” at intrinsic width, not a stretched bar). The rail is visually heavier than the stage.

Right stage, data glass cards stacked: the lede, EDA (table with as many of the nine columns as fit; the rest behind the edge fade), missingness and histogram side by side, correlation full width of the stage. Then the methods catalogue (search + grouped rows), which is the scrolling part of the stage. Results empty sits under the catalogue. There is no second Run button on the stage.

Light rail glass is readable over the contour; if the role labels drop contrast, the rail uses strong data glass instead and the stage cards stay one step quieter. Default this frame to strong data glass on the rail only if chrome glass fails that check; otherwise chrome glass, as specified.

### Landscape, dark

The same split in dark tokens. Rail dark chrome (or strong dark glass if contrast demands it). Stage cards strong dark glass. Run button solid. Histogram and correlation use dark paper and dark series. The chip strip on the dark rail uses a primary mix that is still darker than the button, so Run remains the loudest control.

### Feature-selection states

**No dataset, portrait or landscape, either theme.** Lede. Dataset card with the upload button and a disabled saved select “No saved datasets”. EDA card is the empty “Profile appears after a dataset is chosen”. Methods can still list (they do not need a file). Run is disabled. The dock or the rail shows the blocking sentence from validation in warning ink, starting with the reason, not a muted footnote. Results empty stays. Consensus hidden.

**Uploading.** The upload row becomes “Uploading…” with a spinner. The button is `aria-busy`. Dark and light use the same pending row.

**Upload failed.** `InstrumentError` under the button: “Failed”, the message, “Try again”.

**EDA failed.** The EDA card is `InstrumentError` with “Try again”, which refetches the profile. The dataset card stays so the person can switch files.

**Catalogue failed.** Methods card: “Failed” / “Could not load methods” / “Try again”. Search is hidden until the list exists.

**Running, portrait.** Dock button reads a busy state, `aria-busy`, and an elapsed tabular timer (“0:12”). Results card lists the chosen methods with the word “Queued” and the honest sentence that says how many methods run at a time on the server. It does not pretend to know which method is current. Dark and light: queued rows are data glass, not a pulsing bar.

**Results in, landscape dark (and the same structure in light).** Stage shows a results card: tabular “rows used”, candidate count, “3 ok”, “0 error”, “0 skipped”. Export buttons “Download CSV” and “Copy recipe code”, 44pt. Table of methods with 11px status words. One row expanded: Kept, Dropped, and Scores stacked in portrait, three columns in landscape. Consensus card: “Kept by at least” select, “12 of 40 columns”, bar chart of votes. Portrait: chart in a 50vh scrollport, highest votes at the top, table below. Landscape: chart on the left 45%, table on the right 55%. An ok-less run replaces the chart with the empty sentence “No method finished with status ok, so there is no consensus to show.”

**At the method cap.** Unselected rows remain visible. Their checkboxes are disabled. A status line “Maximum 25 methods” sits with the chips. Run is still available if validation passes.

**Param invalid.** The field’s border is destructive and the caption is “Invalid” plus the coerce message. Reset remains.

**Export feedback.** A one-line status under the buttons: “CSV downloaded.” in success ink, or the clipboard error in destructive ink. It does not use a toast as the only confirmation, because the hand is still on the button.

---

## Cross-route motion beats (resting frames plus one gesture)

These are the gestures an implementer should be able to demo on any theme. Resting frames above are the end state.

| Gesture | Portrait | Landscape | Reduced motion |
|---|---|---|---|
| Press a primary button (Continue, Start, Run) | Scales to 0.98, returns with a critically damped spring | Same | Colour change only |
| Open preview or clear-all sheet | Rises from the bottom in about 0.3s, slight settle only if the open was a flick | Fades and scales from 0.98 at the centre, no bounce on a tap | Opacity, no travel |
| Drag the sheet slowly and release early | Rubber-bands and returns | Same | Drag does not track; Close is the only dismiss |
| Flick the sheet down | Dismisses, carrying release velocity | Same | Close button |
| Tap a second stepper pill while the underline is moving | Underline retargets | Same | Underline appears under the new pill immediately |
| Change a column role | 2px tick slides under the new row and settles, no bounce | Chip selection fills, tick settles | Tick appears in place |
| Toggle Facet or chart type | Next plot replaces the previous in one frame | Same | Same |
| Open method parameters | Panel height settles, no overshoot | Same | Instant |

Decorative calibration sweep stays in the shell tab panel. These pages do not add a second looping line, particle field, or chart-draw animation. In dark and light the sweep, if visible in the gap above the first card, must not cross the sticky strip; the strip is the top bezel.
