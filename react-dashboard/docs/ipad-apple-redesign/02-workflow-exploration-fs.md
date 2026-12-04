# Workflow, exploration, and feature selection — iPad 12.9 Safari

Implementer spec for four routes in the Tidymodels Studio React dashboard. This document scores the current UI against the apple-design bar (interruptible motion, direct manipulation, materials and depth, optical type, spatial consistency, agency, craft) and specifies the replacement look for Apple iPad 12.9 Safari.

It does not redefine the app shell, the dashboard tabs, or the master change list. Those belong to the sibling design-system, dashboard, and priority documents. Priorities at the end of this file cover only the surfaces named here, so they can be merged later.

Device: iPad 12.9 inch, Safari. Logical viewports used throughout:

| Orientation | Logical size | What the layout must do |
|---|---|---|
| Portrait | about 1024 × 1366 CSS px | One reading column. Charts are stacked cards. Controls sit above the plot, never beside a 400px-tall chart in a header row that overflows. |
| Landscape | about 1366 × 1024 CSS px | Two-pane work where the route already has a rail and a stage. Charts bleed toward the pane edge. The sticky stepper is a single instrument row. |

Both light and dark (`data-theme` on `<html>`, `themeStore`) are in scope. Safe area, 44pt targets, reduced motion, and contrast are advisory: the spec recommends them and names the controls that miss them today. A later implementation is not failed solely for missing one of them, but the recommendations are part of the design.

Later implementation, not this document, must pass:

```bash
cd react-dashboard/frontend && npm run lint
cd react-dashboard/frontend && npm run build
```

No `py_*` library change. No Hugging Face Space upload in the docs pass. Redeploy stays a supervised later step (`react-dashboard/deploy/deploy_to_hf.py` after the frontend build).

## What this spec consumes from the design system

The shell owner sets token values. These routes bind to roles, not to new hex colours.

| Role | Bind to | Use on these routes |
|---|---|---|
| Chrome glass | existing `.glass-chrome` / `--glass-chrome-bg` + `--glass-blur-chrome` | Sticky builder stepper, feature-selection picker when it pins, run dock |
| Data glass | `--glass-data-bg-strong` (fallback `--glass-data-bg`) | Cards that hold numbers, tables, and forms. Heavier than chrome so type stays legible. Never stack a light glass card on another light glass card. |
| Modal glass | `--glass-modal-bg` | Preview sheet, clear-all confirm, recipe preview, wizard (wizard chrome itself is shared; only the open/close motion contract below applies) |
| Ink | `--text-primary`, `--text-secondary`, `--text-muted`, `--on-surface` | All copy. No raw grey hex. |
| Series | `--series-1` … `--series-8` | Dtype swatches, role swatches, Plotly traces, group lines. The disjoint dtype/role split already in `DataUploadSection` stays: dtype uses series 1/3/4/5/8, roles use 2/6/7 plus `--primary`. Amber (`--warning`) means a warning and nothing else. |
| Status | `--success`, `--warning`, `--destructive`, `--info` | Validation, NaN, run state, method status. Pair every hue with a word or glyph. |
| Type, chrome | `system-ui` on labels, section titles, stepper, buttons | Dynamic Type and optical size on iPad Safari. Page `h1` stays owned by `App.tsx`. |
| Type, data | existing `.num` / tabular numerals | Row counts, fit counts, correlations, votes, timings. |
| Display face | leave `--font-display` on the shell `h1` only | Do not set Space Grotesk or Inter on cards inside these routes. |

Motion, for anything a finger can grab or retarget on these routes:

| Kind | Spring | When |
|---|---|---|
| Sheet, preview, inspector, overflow menu | framer `type: "spring"`, perceptual `duration: 0.3`, `bounce: 0.15` (damping fraction about 0.8) | Open, close, and drag-dismiss. If the release velocity is under a flick (about 800 px/s), use `bounce: 0` so the sheet settles without a bounce. |
| Non-momentum UI | same spring with `bounce: 0` (critically damped) | Stepper underline, section disclose, depth change, button release, drop-target settle |
| Flick only | `bounce: 0.15` plus the pointer’s release velocity | Drawer-like inspector and the data-preview sheet after a fast swipe |
| Reduced motion | already honoured by `MotionConfig reducedMotion="user"` in `App.tsx` | Travel distance becomes 0. Opacity may fade. Plotly `transition` duration is 0. No calibration sweep competing with the first card (sweep is shell-owned; these pages must not add a second decorative loop). |

Fixed `--motion-fast` / `--motion-base` / `--motion-slow` and the builder underline’s CSS `transition` stay acceptable only as the reduced-motion fallback and for colour changes that are not gestures. Do not add new locked-duration gesture animations on these routes. Page-tab `usePageTransition` (0.36s in, 0.18s out, ease `[0.2, 0, 0, 1]`) is shell-owned; these specs do not retune it.

Pointer-down: interactive rows, pills, and primary buttons scale to 0.98 on press and spring back. The visual can be small; the hit box is the advisory 44pt.

Craft target: a measuring instrument. Section status is a vernier mark (empty ring, partial dot, check, lock) plus a word. Numbers sit on a baseline. Glass is a bezel, not a blur stacked three deep.

## The orientation contract

Tailwind `md` (768px), `lg` (1024px), `xl` (1280px), and `2xl` (1536px) are the wrong switches for this device.

Measured against the current shell (`Sidebar.tsx`: icon rail `w-16` below `lg`, labeled rail `lg:w-[220px]`):

- Portrait width is the `lg` boundary. With Safari chrome or a safe-area inset the viewport often drops under 1024px, so a layout flips between “three columns” and “one column” as the browser chrome shows and hides. When `lg` does match, the content column is about 1024 − 220 − horizontal padding ≈ 760px, and a 3-column grid or a 320px side picker is too narrow to be a landscape layout.
- Landscape width is 1366px, which is `xl` but not `2xl`. Rules hidden until `xl` or `2xl` never appear on this iPad: builder “Required N/3”, pill micro-summaries (`2xl`), “Code” and “Setup with AI” text, depth words other than Guided (`hidden xl:inline`).

Replace those switches inside the four routes with two utilities. Agent A may host the tokens; the class contracts are:

```css
/* Portrait instrument: one column, cards inset by --space-4. */
@media (orientation: portrait) and (min-width: 744px) {
  .ipad-portrait-stack { display: flex; flex-direction: column; gap: var(--space-4); }
  .ipad-chart-stage { min-height: 280px; }
}

/* Landscape instrument: rail + stage, chart bleeds to the pane padding. */
@media (orientation: landscape) and (min-width: 1024px) {
  .ipad-land-split { display: grid; grid-template-columns: 280px minmax(0, 1fr); gap: var(--space-4); align-items: start; }
  .ipad-land-split-wide { display: grid; grid-template-columns: 320px minmax(0, 1fr); gap: var(--space-4); align-items: start; }
  .ipad-chart-bleed { margin-inline: calc(-1 * var(--space-4)); }
  .ipad-chart-stage { min-height: 420px; }
}
```

744px is the smaller iPad portrait width so a future 11-inch portrait still stacks. 12.9 portrait (1024) matches the portrait query, not the landscape query, even though it is wider than `lg`. Do not key these routes on `lg:` for column count again.

Sticky chrome accounts for the shell header height (owned by A) plus safe-area insets. The builder stepper uses `top: 0` inside `#main-content` (the scroller in `App.tsx`), which is correct relative to that scroller. Add `padding-bottom: env(safe-area-inset-bottom)` on the run dock. Add `scroll-padding-top` on `#main-content` equal to the stepper’s measured height so `scrollMainToSection` (today a hard-coded 72px in the click path and 120px default in `sections.tsx`) matches the real band. The click path and the helper must use one offset.

---

## Shared empty, loading, error, forms, tables, and Plotly

These patterns are specified once and applied on every route below.

### Findings

| Pattern | Where it shows today | Against the bar |
|---|---|---|
| Route suspense | `App.tsx` `Suspense` + `sectionSkeletonVariant` | Data and build have shaped skeletons (`data`, `build`). Exploration uses the chart skeleton. Feature selection returns `'generic'` (`sectionSkeleton.ts`), a three-line text block that does not resemble the picker + cards, so the swap-in jumps. Skeletons do not follow orientation. |
| Section error | `SectionErrorBoundary` around each route | Acceptable containment. The fallback is shared chrome; do not restyle it here beyond using data-glass and a retry that springs in. |
| Empty, exploration | `EmptyState` in `DataExplorationTab` when no parsed data and no grouped outputs: title, description, “Go to Workflow Builder”, `FileSearch` icon, `role="status"` | Structurally right (flush-left, one action). The icon is 20px (`h-5 w-5`) and the action button size is whatever `Button` defaults to. Portrait and landscape are identical, which is correct for this state. |
| Empty, feature selection | Dashed boxes: “Load a dataset to see its profile.” / “Run the selected methods…” (`EdaPanel`, `ResultsTable`) | A second empty language. No action. Centre-aligned, unlike `EmptyState`. |
| Empty, data upload | Saved-datasets card: icon at 40% opacity, two muted lines. Preview card: “Upload a file or select a sample dataset to preview”. Upload dropzone is the real empty state and is easy to miss under the dataset library when no file is selected (`details open={!selectedFile}`). | Three different empties on one page. Dropzone is a dashed box with a 12px-padding click target; “Browse Files” is `px-3 py-1.5 text-xs`. |
| Loading | `Spinner` on saved datasets, file rows, validation. Exploration `Loader2` spin on the time-series title while `/preview` fetches. Feature selection: “Uploading...”, “Profiling dataset...”, and a static “pending” list while methods run (`ResultsTable`). | Spinners are fine as status, not as the only structure. The feature-selection run list does not show which method is active or elapsed time, so a long catalogue feels frozen. Indeterminate CSS spin is not a spring; leave it, and do not add a second looping ornament. |
| Error | Toasts (`toast.error`) on upload, save, delete. Inline destructive text on feature-selection upload, EDA, method catalogue, param coerce, and run failure. Exploration decomposition and quality use local error strings. Validation warnings are a card. | Toasts are shell-owned (top-right). Inline errors are easy to miss at `text-xs` and several have no retry. Colour-only destructive borders fail the “not colour alone” rule when the word “failed” is absent (some upload rows use only `StatusBadge`). |
| Forms | Native `<input>`, `<select>`, `Select`, `MultiSelect`, checkboxes. Feature-selection inputs use `py-1` / `py-1.5` and `text-xs`. Builder depth radios are `h-7`. | Advisory: visual height can stay compact if the hit box is at least 44×44pt via padding on the control or its label row. Placeholder-only labels are already avoided on the saved-dataset search (visible `<label>`s). Keep that. Do not introduce placeholder-only fields. |
| Tables | `DataTable` on the data preview and the exploration column-statistics card (`stickyHeader`, `maxHeight` 300px until expanded). Feature selection and the exploration quality panel use raw `<table class="min-w-full text-xs">` inside `overflow-x-auto`. | Horizontal scroll is the right escape for wide tables. Today the scroll is invisible: no edge fade, no “swipe for more columns” hint, and sticky header on the quality table is `sticky top-0` against a card that is not the scroll container, so it sticks to the page and slides under the shell. Preview fullscreen is a `Modal` `size="fullscreen"` with no drag-to-dismiss. |
| Plotly | `SafePlot` merges `usePlotlyThemeLayout()` under the caller layout and keys on theme, so light/dark paper colours mostly follow tokens. Exploration still passes its own `colors` from `useThemeStore` and a hardcoded `GROUP_COLORS` hex list (`#3b82f6` …). Legends are `bgcolor: 'rgba(0,0,0,0)'` anchored `x: 1`, which collides with the plot on a narrow portrait stage. Mode bar is opt-in via a small “Toolbar” button (`Eye` / `EyeOff`, `text-xs`). Feature-selection plots set `displayModeBar: false` always. Heights are fixed (240, 300, 400, 450) regardless of orientation. | Dense charts in portrait overflow or shrink ticks to 9–11px. Landscape does not use the extra width (no bleed). Hex series ignore dark-mode series tokens. A chart redraw should not animate under reduced motion. |

Global filter, Import, and Export in the `App.tsx` header render only when `mainSection === 'dashboard'`. Exploration still reads `useDashboardFilterStore` (`groupFilter`) and intersects it with the local group multi-select, but the person on `/exploration` cannot open that drawer. Do not add the dashboard export/import buttons to these routes. Do surface the intersection: if a global group filter is set, the exploration group card states “Also limited by the dashboard group filter” with the selected names, and offers “Clear local filter”. Changing the dashboard drawer stays on the dashboard.

The workflow header action is `ConfigurationButton` → `ConfigurationPanel` (import/export of workflow configuration). It belongs on both `/workflow/data` and `/workflow/build`. Keep it in the shell header (A owns placement). On iPad the panel is a sheet with the spring above, not a new pattern invented here. Its form fields follow the form rules in this section.

Hydration banner (`App.tsx`) shows on exploration when restored results exist. It uses `--warning` and a dismiss control. Treat it as an instrument notice: full width of the content column, icon + sentence + dismiss hit box 44pt, no slide-in animation beyond the reduced-motion-safe opacity fade already present (`animate-in`).

### Redesign

**One empty component for these routes.** Use `EmptyState` (flush-left, `role="status"`, one sentence, one verb). Variants:

| Variant | Title | Action |
|---|---|---|
| `need-dataset` | No dataset on the bench | “Choose data” → `/workflow/data` |
| `need-preview` | Nothing to preview yet | none; the dropzone above is the action |
| `need-profile` | Profile appears after a dataset is chosen | none |
| `need-run` | No method results yet | “Run methods” scrolls to the run bar and is disabled with the same reason string the run button uses |
| `need-columns` | Not enough numeric columns | none; body names the count |

Portrait and landscape share this block. It does not grow into an illustration. Icon size 24px, colour `--text-muted`, never opacity 0.4 (that fails contrast advisory).

**One loading component.** `InstrumentPending`: a data-glass row, a 16px spinner, and a sentence with a count (“Profiling 42 columns”, “Running method 2 of 6 — step_vif”). No skeleton shimmer inside an already-settled page. Route-level suspense keeps a shaped skeleton:

- Add variant `featureSelection` to `SectionSkeletonVariant`: portrait = stacked blocks (header, 120px picker, three cards); landscape = 320px rail skeleton + card stack. Wire it from `sectionSkeleton.ts` instead of `'generic'`.
- Data and build skeletons already approximate the panes. Teach them the same orientation classes so the portrait skeleton is one column and the landscape skeleton is the split. Matching the swap-in is the point of `SectionSkeleton`.

**One error component.** `InstrumentError`: destructive border, the word “Failed” or “Warning” as text, the server message, and a “Try again” button when a retry function exists. Toasts remain for transient confirmations (saved, deleted, preset stored). A failure that blocks the next step is inline, not toast-only. Upload file rows keep `StatusBadge` and add the visible word the badge already has (“failed” / “completed”) so colour is redundant.

**Forms.** Every labelled control’s row is at least 44pt tall. Compact type (`text-xs` for the value) is allowed inside that row. Segmented controls (depth, additive/multiplicative, log/linear) are a single radiogroup with a spring thumb (`bounce: 0`), not a colour swap alone. Destructive actions (bulk delete, remove file, clear all) keep a confirm sheet. Bulk delete stays a typed prefix; do not turn it into a swipe-to-delete.

**Tables.** One table treatment:

- Numeric columns: `.num`, right-aligned.
- Header: sticky inside the table’s own scrollport (`max-height` + `overflow: auto`), background `--glass-data-bg-strong`, so it does not pin to the window.
- Wide tables: horizontal scroll with a 16px scroll-edge fade on the right (and on the left after scroll). Portrait shows a one-line hint the first time (“Swipe sideways for more columns”), stored like other first-visit hints.
- Row press: 0.98 scale only when the row is a button (saved dataset, sample dataset). Plain data rows do not scale.
- Feature-selection EDA, results, and consensus tables adopt this treatment. They may stay semantic `<table>` elements; they do not need to become `DataTable` if sorting is not required. Results keep expandable detail rows.
- Data preview keeps `DataTable`. Fullscreen becomes a sheet (spec under the data route).

**Plotly.**

- Traces use `var(--series-*)` read at render time (the same list `SafePlot` already resolves for theme). Delete the `GROUP_COLORS` hex array in `DataExplorationTab.tsx`.
- Caller layouts stop setting `paper_bgcolor` / `font.color` when `SafePlot` already merges the theme. Pass margins, titles, and barmode only. This keeps light and dark on one path.
- Portrait: legend below the plot (`orientation: 'h'`, `y: -0.2`) or hidden behind a “Legend” disclosure if there are more than six groups. Landscape: legend in a 160px right gutter inside the bleed, not over the data.
- Mode bar: default off. The existing Toolbar control remains, as a 44pt tool in the chart’s instrument strip, labelled “Tools”.
- `config.responsive: true` stays. Heights: portrait 280, landscape 420, correlation heatmap `max(320, columns * 36)` in portrait and `max(420, columns * 44)` in landscape, capped at 70vh so the page can still scroll.
- `displayModeBar: false` on feature-selection diagnostic plots stays (they are readouts, not exploratory tools). Consensus bars stay horizontal; in portrait the chart lives under the vote filter, full width of the card, and the table below is the accessible readout.
- Reduced motion: do not set Plotly animation attributes. Facet and chart-type changes swap in one frame.

---

## `/workflow/data` — `DataUploadSection`

Route: `/workflow/data`. Component: `react-dashboard/frontend/src/features/workflow/DataUploadSection.tsx`. Wrapped by `SectionErrorBoundary`. Suspense variant `data`. Shell title “Data” (breadcrumb Workflow › Data).

### What the page does (keep all of it)

- CSV drop, browse, 100 MB cap copy, client parse, server upload, per-file status.
- Dataset library (`<details>`, open when nothing is selected): saved datasets (search, bulk delete by prefix, load, delete, save current) and example datasets with difficulty and grouped badges.
- Uploaded-file list, single selection.
- Column role assignment (outcome, date, group, predictor, vintage, id, exclude), presets, dtype colours.
- Server validation warnings, date-range banner, as-of card, date-window card, group banner, filtered-dataset card, insights, NaN-target strategy, preview table, fullscreen preview, “Continue to Build & Execute”.

### Findings

1. **Portrait is a cramped 3-column or a sudden 1-column.** Root is `grid grid-cols-1 lg:grid-cols-3`. At 1024px the preview spans two of three columns beside a rail of upload + library + files. Role assignment, a wide preset popover (`w-72`), and the preview fight the 760px content width. Under 1024px everything stacks, which is the better portrait, but it depends on browser chrome.
2. **The dropzone is not an instrument.** Dashed border, `transition-colors` only, icon 48px, “Browse Files” under 44pt. Drag-over changes border colour and a 10% primary wash. No press feedback, no spring on drop. The file input is correctly off-screen (`tabIndex={-1}`) with a separate button; keep that.
3. **Library disclosure is a native `<details>`.** The chevron is `transition-transform`. On iPad, opening it jumps. The summary is `text-xs uppercase` with `py-1`, a small hit target, and it duplicates the “N saved” badge that is also inside the card.
4. **Saved-row actions are tiny.** Load is `px-2 py-1 text-xs`. Delete is `p-1` around a 14px trash icon. Bulk delete sits beside a `w-44` prefix field that overflows a portrait rail.
5. **Role card is the most important control and is easy to scroll past.** It renders only when `preview` exists, at the top of the right column, followed by validation, banners, NaN, then the preview table at the bottom (`CardHeader` “Data preview” around line 2082). The reading order is backwards for a bench: you assign roles before you can see the grid, and the grid is the thing that makes roles obvious.
6. **Preset menu is an absolute popover** (`right-0 top-full`, `z-[var(--z-dropdown)]`) on a 28px icon button. On a narrow rail it clips. It is not a sheet and not dismissible by a drag.
7. **Preview modal is a fullscreen dialog** without velocity dismiss. Expanding is a 16px icon button (`Maximize2`) labelled only by `aria-label`.
8. **Continue is a text button at the end of the right column**, easy to miss under the table. There is no persistent next step.
9. **Materials.** Cards are opaque `--bg-*` with 1px borders. The page does not use glass, so it does not scroll under the shell header as a floating layer; the shell owns that. Inside the page, nested cards (insights inside the right column) read as equal weight. Warning amber is used for NaN and for validation; that matches the “amber is warnings” rule. Difficulty badges use success / warning / error for beginner / intermediate / advanced, which overloads warning and error. Advisory: map difficulty to neutral, info, and series tokens, and keep `--warning` / `--destructive` for actual risk.
10. **Motion.** No spring anywhere in this file. Hover colour transitions only.

### Layout

**Portrait (1024 × 1366).** Single column, this order:

1. Instrument strip (sticky under the shell title, inside the scroller): dataset name or “No dataset”, row × column counts, outcome name or “Pick a target”, and a primary “Continue” that is disabled until an outcome exists. The disabled reason is the button’s accessible description (“Choose a target column first”). Strip uses chrome glass, 56pt tall including padding, safe-area aware. Continue is the only filled primary on the page.
2. Dropzone, full width, 160pt minimum, dashed bezel on data glass. “Browse files” is a 44pt button. The 100 MB sentence stays visible.
3. Dataset library, collapsed by default once a file is ready; open when none is. Custom disclosure button (not a shrinking summary), 44pt, chevron spring `bounce: 0`.
4. Uploaded files, if any.
5. Data grid (the preview), with a “Fill view” tool that opens the preview sheet.
6. Column roles, directly under the grid so the highlighted column and the role control are one gesture apart. Role legend (vermillion outcome, orange date, yellow group, accent predictor) stays.
7. Validation, insights, as-of, date window, filtered dataset, NaN strategy. Each is a data-glass card. NaN strategy options stay radio rows with the recommended one marked by the word “Recommended”, not colour alone.

**Landscape (1366 × 1024).** `ipad-land-split`:

- Left rail 280px, sticky (`top` of the scroller): dropzone compact (88pt), library disclosure, file list. The rail scrolls independently if the library is long (`max-height` so the preview remains on screen).
- Right stage: the same sticky instrument strip (name, counts, roles summary, Continue), then the preview filling the stage (`ipad-chart-bleed` is not used here — tables stay inset so the last column is not under the home indicator), then role assignment as a horizontal chip row, then the secondary cards in a 2-column mosaic that collapses to one column if a card’s min-content exceeds half the stage (validation and NaN are always full width of the stage; they are decisions).

Light and dark use the same geometry. Dark rail glass is the dark `--glass-chrome-bg`. Light rail glass is the light token. Text uses the theme ink tokens. The dropzone wash on drag is `color-mix` of `--primary` at 10%, which already exists.

### Components

| Piece | Spec |
|---|---|
| Dropzone | `onDragOver` / `onDrop` stay. Add pointer-down spring on the zone (`scale: 0.99`, `bounce: 0`). On drop, settle; do not bounce. Reject non-CSV with the existing toast plus an inline `InstrumentError` on the zone. Parquet message stays (“Client-side parquet parsing is not yet implemented”). |
| Library rows | Whole row is the load affordance (44pt). Delete is a separate 44pt icon button with the existing `aria-label`. Load spinner replaces the label and sets `aria-busy`. |
| Bulk delete | Portrait: prefix field full width, delete button on the next row, full width, destructive. Landscape rail: stacked the same way; do not sit the button beside a 176px field. Confirm sheet names the count that will be removed. |
| Roles | Each column is a row: name, dtype in series colour, role `<select>` or segmented control at 44pt. Changing a role springs a 2px vernier tick under the row (`bounce: 0`) so the change is visible without a toast. Presets open as a sheet from the bottom in portrait and as a trailing popover in landscape, spring 0.3 / bounce 0.15, drag-to-dismiss in portrait. |
| Preview sheet | Replaces `Modal size="fullscreen"`. Portrait: full screen sheet. Landscape: sheet over the stage only (rail stays). Drag down to dismiss with velocity handoff; a slow drag rubber-bands and returns (`bounce: 0`). Title “Data preview”, close control 44pt. Table header sticky inside the sheet. |
| Continue | In the strip, not only at the bottom. Bottom of the page repeats it once for people who scroll the NaN card and decide there. Both call `setWorkflowTab('build')`. |
| First-visit tooltip | `ContextualTooltip` on the upload card stays. Placement `bottom` in portrait (right overflows). One tip, not a tour. |

### Tokens specific to this route

- Dropzone border: `--border-secondary`, drag border `--primary`. Already correct.
- Role and dtype colours: keep `ROLE_COLORS`, `ROLE_SWATCH`, `DTYPE_COLORS`. Do not reintroduce amber as a role.
- Difficulty: beginner `--info`, intermediate `--series-2`, advanced `--series-4`. Stop using `--warning` and `--destructive` for difficulty.
- File-selected row: `color-mix` primary 10% fill plus a 2px leading tick in `--primary`, not only a tinted border.

---

## `/workflow/build` — `UnifiedWorkflowBuilder` and the sticky stepper

Route: `/workflow/build`. Composition root: `UnifiedWorkflowBuilder.tsx`. Sticky band: `builder/BuilderHeader.tsx` (`data-testid="builder-header"`). Run dock: `builder/StickyRunBar.tsx` (`.run-bar`). Sections from `WORKFLOW_SECTIONS`: Data, Recipe, Model, Split, Tuning, Execute. Depth 1/2/3 is Guided / Standard / Expert. Code pane is optional. Wizard, command palette, and clear-all modal stay.

`App.tsx` already tightens top padding on this route (`pt-[var(--space-4)]`, title `mb-[var(--space-3)]`) so the stepper sits under the title. Keep that relationship. Do not add a second page title inside the builder.

### Findings

1. **The stepper is one overflowing row.** `BuilderHeader` is `sticky top-0 z-20` with `bg-[var(--bg-primary)]/95 backdrop-blur-sm` and a hard `border-b`. That is close to chrome glass but it is a flat 95% paint, not `--glass-chrome-bg`, and the 1px border is the only edge. Content does not fade under it; it clips.
2. **Labels disappear on this iPad.** “Required N/3” is `hidden xl:inline-flex` (needs 1280px). Portrait is 1024. Landscape is 1366, so landscape shows it and portrait does not. Pill summaries are `hidden 2xl`, so they never show on 12.9. Depth “Standard” and “Expert” collapse to “S” and “E” below `xl` (`hidden xl:inline`). “Code” text is `hidden xl:inline`. “Setup with AI” is `hidden 2xl:inline`. Portrait therefore shows six short pills plus G/S/E, a code icon, a wand icon, and “…”. That fails the “labelled nav in both orientations” direction.
3. **Hit targets.** Pills are `px-2 py-1` at `text-xs`. Depth buttons are `h-7`. Tool buttons are `h-8` (32px). Advisory miss against 44pt. The overflow menu items are `py-2 text-xs`, closer but still short.
4. **Underline motion is not a spring.** `.builder-stepper-underline` animates `transform` and `width` over `--motion-base` with `--ease-standard`. A second tap while it travels does not retarget a spring; it restarts a fixed transition. Reduced motion already strips the transform (`index.css`). Good fallback. The moving state should be a critically damped spring.
5. **Scroll math is split.** IntersectionObserver `rootMargin: '-80px 0px -55% 0px'`. Click uses `scrollMainToSection(id, 72)`. Helper default is 120. If the portrait stepper grows to two rows, all three numbers are wrong and the active pill will not match the section under the band.
6. **Run dock is an opaque slab.** `.run-bar` uses `--surface`, a 1px top border, and a drop shadow (stronger in dark). It is sticky at the bottom of the config column, not of the viewport, so with a tall recipe studio you scroll to find Start. `padding` does not include `safe-area-inset-bottom`. Progress updates jump; there is no spring on the bar’s appearance when a run starts. The dim scrim (`.run-config-dimmed`) is appropriate: config recedes, `.run-action-anchor` stays at full contrast. Keep that.
7. **Code pane uses `lg`.** `showCode` splits `lg:flex-row` / `lg:w-1/2` / `lg:sticky lg:h-[calc(100vh-4rem)]`. Portrait at 1024px becomes a half-width code pane beside a half-width builder, which is not usable. The 4rem height guess ignores the shell header and the stepper.
8. **Recipe studio inspector uses `lg`.** Selected step opens a 22rem drawer beside the canvas at `lg+` and stacks under it below `lg`. Portrait 12.9 hits the side-by-side drawer and leaves the canvas near 760 − 352px. Landscape should keep the drawer. Portrait should stack it as a sheet.
9. **Section cards are equal opaque panels.** Guided depth already collapses each section to a sentence plus a headline row (`TieredSection`). That is the right information hierarchy. The visual weight does not yet say “bezel”: borders are `--border-primary` on `--bg-primary`.
10. **Clear-all is a centred `Modal`.** Copy is correct (“uploaded data and column roles will be preserved”). On iPad it should be the same sheet spring as other confirms, not a new dialog style. Command palette stays global.
11. **Wizard** is a lazy overlay. Motion of the wizard shell is shared UI; this spec only requires it use the sheet spring when it is opened from this route, and that portrait presents it full screen while landscape presents it at `min(880px, 90vw)` centred. Do not redesign wizard steps here.

### Layout

**Portrait.**

- Stepper becomes two rows inside one sticky chrome-glass band:
  - Row 1: six section pills, equal flex, labels always visible (Data, Recipe, Model, Split, Tuning, Execute), status glyph + word in `aria-label` (already implemented). No micro-summary under the label (not enough width). Active pill: accent ink + spring underline.
  - Row 2: “Required 2/3” as text (always), depth segmented control with full words Guided / Standard / Expert, then Code, AI, and More as 44pt icon buttons with `aria-label` (the visible words live in the accessibility name and in a tooltip; the row must not overflow). If the three depth words do not fit, the control becomes a single 44pt menu button that shows the current word (“Guided”) and opens a sheet. Never reduce them to initials.
- Sections stack full width, as they do now. `TieredSection` headline controls wrap. “Customise” remains the hatch; it does not navigate away.
- Code, when on, is a sheet over the page (not a 50% column), spring dismiss, so the builder underneath is unchanged. Closing returns scroll position.
- Run dock is `position: sticky; bottom: 0` on the scroller, full content width, chrome glass heavier than section cards (`--glass-data-bg-strong` if chrome glass fails contrast on the Start button — Start itself is solid `--primary` on `--on-primary`). Safe-area padding. One Start. The “Will do” sentence stays above the button at idle. Running state: progress, elapsed, ETA, Cancel, all in the dock. Completed state: the existing actions to model details and comparison stay.

**Landscape.**

- One stepper row. Order: Required N/3, six pills with labels, and on the right the depth words, “Code”, “AI”, More. Pill summaries still hidden (1366 is not 2xl; do not depend on 2xl). Each pill’s `title` / `aria-label` keeps the summary sentence, which is already the case.
- Optional code pane: trailing 42% column, sticky for the viewport of the scroller, data glass, left border `--glass-chrome-border`. Builder keeps the other 58%. This replaces `lg:w-1/2` and `100vh - 4rem`. Height is `100%` of the scroller’s visible area, not `100vh`.
- Recipe inspector: trailing 22rem column, same as today’s `lg` rule, but gated on landscape orientation so portrait never uses it.
- Run dock spans the builder column only, not the code pane, so Start stays next to the config it runs.

### Components

| Piece | Spec |
|---|---|
| Pills | `role="tablist"` and roving tabindex stay. Minimum 44pt height. `scrollIntoView` the active pill inside the row if a large Dynamic Type size overflows; the row may scroll horizontally, with scroll-edge fades. Disabled Execute keeps the lock glyph and the gate sentence. |
| Underline | Framer spring on `x` and `width`, `bounce: 0`, so a rapid series of taps retargets. Reduced motion: no travel, active pill uses a 2px underline that appears in place. |
| Depth | `role="radiogroup"` stays. Thumb springs between options (`bounce: 0`). |
| Overflow menu | Portrait: sheet. Landscape: popover. Contains “Save workflow as template” and “Clear all” in that order, destructive last. 44pt rows. |
| Save template inline form | Stays under the header when opened. Fields follow the form rule. |
| Tiered sections | Data glass. Status glyph in the header matches the stepper (one vernier language). Disclosing controls: height animates with a critically damped spring; reduced motion toggles instantly. |
| Recipe studio | Toolbar wraps to two lines in portrait rather than overflowing. Step library palette is a sheet in portrait and an anchored dialog in landscape (it already owns its scroll). Inspector as above. |
| Run progress | Width of the bar eases with a critically damped spring so polling ticks do not stutter. Cancel is 44pt, always visible while running. The config scrim stays. |
| Clear all | Sheet, title and body unchanged, Cancel + Clear all. |

### Tokens specific to this route

- Stepper background: `--glass-chrome-bg` and `--glass-blur-chrome`, plus a 12px mask fade on the bottom edge so sections dissolve under the band instead of hitting a hard rule. A 1px `--glass-chrome-border` may remain as the bezel; it is not the only separation.
- Run dock: same chrome glass, top fade 12px, shadow kept but softened to the existing light-theme shadow when `data-theme=light`. Dark keeps the current deeper shadow.
- Active pill ink: `--accent-text`. Do not paint the whole pill in solid primary (that fights the vernier underline).
- Start button: solid `--primary`, not glass.

---

## `/exploration` — `DataExplorationTab`

Route: `/exploration`. Component: `react-dashboard/frontend/src/features/dashboard/DataExplorationTab.tsx`. No sub-tabs (`routes.ts`). Suspense variant `exploration`. Hydration banner can appear above the page.

The page is a long instrument bench. Every block below stays. The redesign changes density, legend placement, and orientation. It does not delete a chart type.

### Blocks to preserve, in order

1. Empty state, or grouped-results fallback (`GroupedResultsExploration`: per-group statistics table + actual-vs-fitted plot) when raw CSV is gone but a nested fit’s outputs remain.
2. Source banner (file name, rows, columns, group count, Toolbar toggle) or the warning banner when the banner branch thinks data is missing.
3. Group multi-select (`MultiSelect`, “Show all”).
4. Drill-down bar + treemap, side by side at `lg`.
5. Four overview numbers: rows, columns, missing, date range. Grid `md:grid-cols-4`.
6. Column statistics `DataTable`, expand, CSV export.
7. Distribution (chart-type selector: bar, line, area, box, violin, density, strip; column; variable report HTML/PDF; facet).
8. Time series (type, log/linear, facet, backend loading spinner).
9. Correlation matrix (Pearson / Spearman / Kendall, pooled vs mean-per-group, top N) and top-correlations list.
10. Missing-values analysis (`md:grid-cols-3`).
11. Data quality (group select, “Analyse data quality”, per-column table, issue list).
12. Statistical tests panel (only when a file id and numeric columns exist).
13. Q-Q plot.
14. Time-series decomposition (period, additive/multiplicative, optional group, Decompose).
15. Aggregated bar.
16. Scatter explorer (scatter, joint, regression, contour, hexbin, quantile scatter; colour, trendline, facet).

`VariableReportActions` stays on the distribution card.

### Findings

1. **Everything is a full-width card with a packed header.** Distribution, time series, correlation, Q-Q, aggregated bar, and scatter put selectors in `CardHeader` beside the title (`flex` + `gap-2`). On portrait those headers wrap into a broken toolbar or overflow. Scatter is the worst: five labelled selects with `min-w-[160px]` plus a facet checkbox, in one wrapping row, then a 400–450px plot. That matches the “dense chart, portrait must stack” example.
2. **`md:grid-cols-4` overview** at 768px puts four cards on a ~760px content width (~180px each). The missing-value figure is a long string (`12 (3.4%)`) at `text-2xl`, which wraps badly. Date range at `text-lg` is the same.
3. **Drill-down and treemap go two-up at `lg`**, so portrait 12.9 shows two 300px charts side by side with unreadable axis labels.
4. **Correlation height is `max(400, columns * 50)`** with no cap. A 30-column matrix is a 1500px square inside a page that also has fifteen other cards. Top-N exists and defaults need to be the portrait-friendly choice (10), with “All” still available.
5. **`GROUP_COLORS` hex** bypasses the theme. Dark mode still draws `#3b82f6` on a dark paper. `SafePlot`’s theme merge cannot fix traces that pass their own colours.
6. **Legends overlay the top-right of the plot** (`x: 1`, transparent background). Portrait + many groups hides the series.
7. **Time-series facets** use `height: 160` and `font size 9` in a CSS grid. Portrait should be one column of facets at 200px, not a dense grid of 9px type. Landscape can be two columns at 180px.
8. **Quality table** uses a raw sticky `thead` (see shared findings).
9. **Toolbar toggle** is a small text button in the source banner, far from the chart it affects. There is one flag for every plot (`showModeBar`). Keep a single flag; move the control into each chart strip as a repeated tool only if the banner control is hard to reach — prefer one control in the source banner, grown to 44pt, because one mode bar state is easier to understand.
10. **Empty chart copy** (“Select a numeric column…”, “Need at least 2 numeric columns…”) is muted text centred in a 256–400px hole. Use the shared empty variant `need-columns` inside the card so the hole is short (one sentence, no fake chart frame).
11. **Grouped-results fallback** is a useful second entry and must keep its own layout rules: portrait stacks the statistics table above the actual-vs-fitted chart; landscape puts the chart on the right at 50% with the table scrolling on the left. The group `<select>` stays with the chart.
12. **Global filter intersection** is invisible (shared section).
13. **Motion.** Chart type changes remount Plotly with no gesture. Card headers do not move. The only loop is `Loader2 animate-spin` and the shell calibration sweep. Do not add chart-draw animations.

### Layout

**Portrait.** One column of cards. Each chart card anatomy:

1. Title row: icon, name, status badge (Filtered, By group, loading).
2. Instrument strip: every select and toggle for that card, wrapping, each control ≥44pt tall, full width when it is the only control on its line. Chart-type selector is a horizontal scroller of 44pt segments with edge fades, not a wrap of tiny chips.
3. Plot stage, `min-height: 280px`, inset 12px, legend below.
4. One-line readout when relevant (column name, aggregation, “N groups”).

Overview numbers: 2×2 grid, not 4-across. Missing and date range can use two lines; the big figure stays `.num`.

Drill-down above treemap, full width, height 280.

Correlation: default Top N = 10 in portrait (store the user’s explicit “All” if they choose it). Heatmap capped at 70vh with the table of top pairs immediately under it as the readable fallback.

Decomposition result: four small multiples stacked (observed, trend, seasonal, residual), each 160px, not a 2×2 of unreadable sparklines.

Scatter controls: a 2-column form (X, Y, type, colour, trendline, facet) above the plot. Quantile-N segments are 44pt.

**Landscape.** Overview stays 4-across (the content width can hold it). Drill-down and treemap are two columns. Distribution and time series are full-bleed stages (`ipad-chart-bleed`) with the instrument strip as a single 44pt row above the plot; if the strip overflows, it scrolls horizontally and does not wrap over the title. Correlation and scatter use the bleed and the side legend. Missing-values three-up can stay. Decomposition small multiples: 2×2.

The source banner is sticky under the shell title in both orientations (chrome glass, one line, name truncates, counts do not wrap off). Toolbar control lives at the trailing edge, 44pt.

### Components

| Piece | Spec |
|---|---|
| Source banner | Chrome glass. Success tint only as a 2px leading tick, not a full green wash, so it does not compete with warning banners. The no-data warning keeps `--warning` and the sentence that points at Workflow. |
| Group card | Data glass, one row in landscape, stacked label + `MultiSelect` in portrait. “Show all” is 44pt text button. If `dashboardFilterStore.groupFilter` is non-empty, a second sentence lists those groups. |
| Overview | Four readout tiles, data glass, label in uppercase 11px tracking 0.04em (vernier), value `.num`. |
| Statistics table | Shared table rules. Expand and Export stay. Export is 44pt. |
| Chart cards | Data glass. Plotly rules above. Variable-report buttons stay secondary, 44pt, labelled HTML and PDF (icons may accompany, not replace, the words). |
| Quality / decompose actions | “Analyse data quality” and “Decompose” are primary buttons inside their cards, 44pt, with `InstrumentPending` while the request runs and `InstrumentError` on failure. The current inline error strings move into that component. |
| Statistical tests | The panel is shared with other chart code. On this route it is full width in portrait and full width in landscape (it is a form plus a readout, not a side chart). Do not restyle its internals beyond the form and table rules. |

### Tokens specific to this route

- Trace colours: `--series-1` through `--series-8`, repeating. Positive correlation bar `--success`, negative `--destructive` (the top-correlations meter). Those already encode meaning.
- Overview missing figure: `--warning` only when `missing_percentage > 0`; otherwise `--text-primary`. Zero missing is not a warning.
- Heatmap scale stays inside `CorrelationHeatmap` / theme. Do not add a second colour invention.

---

## `/feature-selection` — `FeatureSelectionPage`

Route: `/feature-selection`. Page: `features/featureSelection/FeatureSelectionPage.tsx`. Children: `DatasetPicker`, `EdaPanel`, `MethodPicker`, `ExportBar`, `ResultsTable`, `ConsensusPanel`. Store: `featureSelectionStore`. This route does not use the workflow store’s uploaded file; it uploads or loads a saved dataset on its own (`uploadFeatureSelectionFile`, `listSavedDatasets`). Keep that independence.

Suspense today: generic skeleton. Change to a shaped `featureSelection` variant (shared section).

### What the page does (keep all of it)

- Upload CSV or Parquet, or pick a saved dataset. Column roles: outcome, date, group. EDA profile (rows, columns, numeric count, warnings, column table, missingness bars, histogram, correlation, VIF).
- Method catalogue from `GET /steps`, search, groups, 25-method cap (`MAX_METHODS`), per-method params, reset to defaults.
- Parallel workers and stability folds, Run, validation errors from `validateRunInput`. A run uses every row and has no per-method timeout.
- Results: status counts, warnings, per-method kept/dropped/scores/errors. Export CSV and copy recipe code.
- Consensus: vote threshold (display filter only), horizontal bar chart, table.

### Findings

1. **The page has its own `h2` “Feature selection”** under the shell `h1`. Two titles. Remove the inner `h2` and keep the one-sentence description as a lede under the shell title (or as the first card’s intro). Do not change `App.tsx` title wiring.
2. **`lg:grid-cols-[320px_minmax(0,1fr)]` plus `lg:sticky lg:top-4`.** Portrait 12.9 activates this and leaves roughly 440px for EDA tables and heatmaps beside a 320px form. That is the same cliff as the data page. The picker is `h-fit`, so a long method list does not shorten it; the sticky picker can cover a tall phone-like column of roles.
3. **Cards are a local constant** `CARD_CLASS` (`rounded-xl border bg --bg-secondary p-5 shadow-sm`), separate from `Card`. Equal weight, opaque, no glass hierarchy. The picker and the results card look the same even though one is chrome and one is a readout.
4. **Upload is a native file input**, not the data-page dropzone. Parquet is accepted here and rejected on the data page. Do not “unify” the parsers in this visual spec. Do make the control a 44pt row: “Upload CSV or Parquet” as a button that triggers the input, with the filename beside it. Drag-and-drop may mirror the data dropzone visually; the request still goes to `uploadFeatureSelectionFile`.
5. **EDA table is nine columns at `text-xs`.** Guaranteed horizontal overflow in portrait. Missingness and correlation plots use `SafePlot` with fixed margins and `displayModeBar: false`. Correlation of many columns grows `height` with the matrix and will dominate the card. Histogram is 240px.
6. **Method rows** are a dense catalogue. Checkboxes are default browser size. Param editors are `text-xs` inputs. The cap is easy to miss until Run is disabled. Search is a small input.
7. **Run cluster** wraps: two number inputs (`w-28`), a primary button (`py-2`), a muted candidate count, then errors as `text-xs text-muted` even though they block the run. Blocking errors should use the warning/destructive ink and the word that says they block.
8. **Running state** lists every selected method as “pending” with no current index. A five-minute VIF run looks identical at second 1 and second 200.
9. **Results and consensus tables** overflow without a scroll hint. Status badges are 10px uppercase colour pills (`ok` / `error` / `skipped`). The words are present, which is good; the size is not. Export buttons are `text-xs` and disable with opacity only.
10. **Consensus chart** can be very tall (`min(560, rows * 22 + 80)`). In portrait a 40-column vote chart pushes the table off the first screen. The table is the record; the chart is the glance.
11. **Errors** are inline and mostly without retry, except the method list can be re-fetched by remounting. Add “Try again” on catalogue load failure and on EDA failure (re-call the same effect).
12. **Motion.** None. Param panels pop open. Consensus filter repaints the chart in one frame, which is correct.

### Layout

**Portrait.** Single column:

1. Lede sentence (shell owns the title).
2. Dataset card (data glass): upload, saved select, filename, outcome / date / group at full width, 44pt each.
3. EDA card.
4. Methods card. Selected methods pin as a horizontal chip strip under the search (so the cap is visible). Catalogue scrolls inside `max-height: 60vh` so Run stays reachable.
5. Run bar, sticky to the bottom of the scroller, chrome glass, same dock language as the workflow run bar but simpler: parallel workers, stability folds, “Run N methods”, candidate count. Validation messages expand above the button inside the dock. Safe-area padding.
6. Results card.
7. Consensus card, only after a run, as today.

**Landscape.** `ipad-land-split-wide`:

- Left 320px, sticky: dataset roles + the run dock (so Run is always visible) + selected-method chips. The catalogue itself lives in the right column so the rail does not become an infinite scrolling list beside another infinite list.
- Right: lede, EDA, methods catalogue, results, consensus.

If that split makes the catalogue feel detached from Run, the run dock still spans the bottom of the whole page in a second option — use the rail-resident dock, not a second dock. One Run control.

**EDA internal, portrait:** stat line (rows, columns, numeric), warnings, then a column table showing four columns (name, role, missing %, mean) with horizontal scroll for the rest and the edge fade. Missingness chart full width, height `min(360, 24px * missingColumns + 80)`. Histogram 280px. Correlation heatmap capped at 70vh with Top-N not applicable (the API returns the matrix it returns); if more than 12 columns, show a note “Wide matrix — scroll the chart” and let the plot scroll inside the card rather than stretching the page. VIF table uses the shared table rules.

**EDA internal, landscape:** table full width of the stage (all nine columns if they fit at 12px tabular; otherwise scroll). Missingness and histogram side by side. Correlation full bleed under them.

**Consensus, portrait:** vote `<select>` and the “N of M columns” sentence, then the bar chart capped at 50vh inside a scrollport (the highest votes at the top, which the reversed array already does), then the table. Landscape: chart and table side by side, chart 45%, table 55%, chart capped at the stage height.

### Components

| Piece | Spec |
|---|---|
| Upload row | 44pt button “Upload CSV or Parquet”, filename, `InstrumentError` on failure, “Uploading…” as `InstrumentPending`. Saved `<select>` full width, 44pt. Empty saved state keeps the disabled select and the sentence “No saved datasets”. |
| Role selects | Visible labels stay (`LABEL_CLASS`). Increase the control to 44pt. Disabled until columns are ready; the waiting state is “Profiling dataset…” in the EDA card, not a blank select. |
| Method row | 44pt, checkbox hit box 44pt (the glyph can be 20px), step name in mono at 13px, group name muted. Selected row: 2px leading tick `--primary`. At cap, unselected rows stay readable and the control is `aria-disabled` with “Maximum 25 methods”. |
| Params | Disclosure springs open (`bounce: 0`). Grid stays one column in portrait, two in landscape. “Reset to defaults” is a 44pt text button. Coercion errors stay under the field in `--destructive` with the word “Invalid”. |
| Run dock | Primary button full width in portrait, intrinsic width in landscape, disabled opacity plus the first `runErrors` string in `--warning` ink. `aria-busy` while running. |
| Running list | Replace the all-pending list with the same rows showing “Queued”, and the page-level pending sentence “Running N methods.” followed by how many run at a time (from the worker count the run was sent with) Do not fake a current-method index the API does not stream. If the client only knows the batch, say that honestly. Elapsed time since `startRun` is honest and useful; show it in the dock. |
| Results | Status pills grow to 11px with horizontal padding 8px, still the word. Expandable detail stays a 3-column grid at `md` and one column in portrait (the page width in portrait is the whole screen, but the detail is easier as a stack of Kept / Dropped / Scores). Error `<pre>` wraps, data glass, not a raw dark box. |
| Export | “Download CSV” and “Copy recipe code” as 44pt buttons. Feedback sentence uses `--success` or `--destructive` plus the words already returned (“CSV downloaded.”, clipboard errors). |
| Consensus empty | “No method finished with status ok…” stays, as `EmptyState` variant without an action. |

### Tokens specific to this route

- Picker rail in landscape: chrome glass. Stage cards: data glass. Run dock: chrome glass, solid primary button.
- Role colours in the EDA table: keep `ROLE_STYLE` (numeric `--accent-text`, categorical `--info`, datetime `--warning`, other muted). Datetime as warning is a stretch; change datetime to `--series-3` so amber stays warnings-only. That is a one-line token swap in `EdaPanel.tsx`.
- Method status: ok `--success`, error `--destructive`, skipped neutral border. Text on the filled pills must be `--on-primary` or a token that stays AA on that fill in both themes. Verify both themes when implementing; do not invent a new green.

---

## Light and dark, both orientations

Geometry does not change between themes. The following must be checked on each route after implementation:

| Check | Light | Dark |
|---|---|---|
| Chrome glass over scrolling cards | Header/stepper/dock text stays `--text-primary` on `--glass-chrome-bg` (light is `rgba(255,255,255,0.65)`). If a white card scrolling under a white glass band drops contrast, use `--glass-data-bg-strong` on the band. | Dark glass is `rgba(30,41,59,0.55)`. Same test. |
| Data cards | `--glass-data-bg-strong` light `rgba(255,255,255,0.94)` so the contour backdrop does not show through numbers. | Dark strong glass `rgba(30,41,59,0.92)`. |
| Series traces | Theme’s series tokens, not `#3b82f6`. | Same tokens, darker paper from `SafePlot`. |
| Warning / danger | NaN, validation, blocking run errors. | Same roles. |
| Run dock shadow | Existing light shadow. | Existing dark shadow. |
| Reduced transparency | `prefers-reduced-transparency` already flattens glass in `index.css`. These routes must not set a raw `backdrop-filter` that skips that media query. Use the shared classes. | Same. |

Portrait versus landscape is independent of theme. A dark portrait frame is the portrait stack painted with dark tokens, not a different information order.

## Priorities for these surfaces only

For the master list to merge. Nothing here is a dashboard-tab or shell-nav item.

| ID | Pri | Change | Owns |
|---|---|---|---|
| B-P0-1 | P0 | Orientation layouts for the four routes. Stop using `lg` / `xl` / `2xl` as the iPad switch. Portrait stacks. Landscape splits data, build+code, feature selection. | `DataUploadSection.tsx`, `UnifiedWorkflowBuilder.tsx`, `RecipeStudio.tsx`, `FeatureSelectionPage.tsx`, `DataExplorationTab.tsx`, orientation utilities (coordinate token host with the design-system owner) |
| B-P0-2 | P0 | Builder stepper readable in both orientations: full section labels, full depth words, Required N/3 always, 44pt advisory hits, chrome glass, spring underline, one scroll offset. | `BuilderHeader.tsx`, `builder/sections.tsx`, `.builder-stepper-underline` |
| B-P0-3 | P0 | Exploration chart cards: controls in an instrument strip, portrait stack, landscape bleed, legend not painted on the data, heatmap capped, `GROUP_COLORS` removed. | `DataExplorationTab.tsx` |
| B-P0-4 | P0 | Feature-selection portrait stack and landscape rail, plus a shaped suspense skeleton. | `FeatureSelectionPage.tsx`, `SectionSkeleton.tsx`, `sectionSkeleton.ts` |
| B-P1-1 | P1 | Data page instrument order: sticky summary + Continue, preview before roles, preview sheet with drag-dismiss, 44pt library and browse controls, difficulty colours stop using warning/danger. | `DataUploadSection.tsx` |
| B-P1-2 | P1 | Shared empty, pending, and error components used by all four routes. Blocking errors are inline and named. | `EmptyState.tsx` (coordinate: also used on dashboard), new small components under `components/common/`, call sites on the four routes |
| B-P1-3 | P1 | Tables: sticky header inside the scrollport, scroll-edge fade, numeric alignment. Feature-selection tables included. | `DataTable.tsx` (coordinate: shared), `EdaPanel.tsx`, `ResultsTable.tsx`, `ConsensusPanel.tsx`, quality table in `DataExplorationTab.tsx` |
| B-P1-4 | P1 | Run docks: workflow `.run-bar` and feature-selection run cluster become chrome-glass docks with safe-area padding and a critically damped progress spring. Code pane and recipe inspector follow orientation. | `StickyRunBar.tsx`, `index.css` `.run-bar`, `FeatureSelectionPage.tsx`, `RecipeStudio.tsx` |
| B-P1-5 | P1 | Plotly: traces from series tokens, caller layouts stop overriding theme paper, reduced-motion redraws are instant, portrait legend below. | `DataExplorationTab.tsx`, `EdaPanel.tsx`, `ConsensusPanel.tsx` |
| B-P2-1 | P2 | Vernier tick on role change and on section status. Dropzone press spring. No bounce except sheet flicks. | Data upload, `TieredSection.tsx` |
| B-P2-2 | P2 | Feature-selection datetime role colour moves off `--warning`. Consensus chart scrollport. Elapsed time on the run dock. | `EdaPanel.tsx`, `ConsensusPanel.tsx`, `FeatureSelectionPage.tsx` |
| B-P2-3 | P2 | Exploration global-filter sentence when `dashboardFilterStore.groupFilter` is set. Decomposition and facet small-multiples follow orientation. | `DataExplorationTab.tsx` |

## Later implementation files

These paths exist on `main` unless marked new. This docs pass does not edit them.

| Path | Change |
|---|---|
| `react-dashboard/frontend/src/features/workflow/DataUploadSection.tsx` | Orientation layout, strip, sheet, control sizes, difficulty tokens |
| `react-dashboard/frontend/src/features/workflow/UnifiedWorkflowBuilder.tsx` | Code-pane orientation, scroll offset |
| `react-dashboard/frontend/src/features/workflow/builder/BuilderHeader.tsx` | Two-row portrait stepper, labels, glass, springs |
| `react-dashboard/frontend/src/features/workflow/builder/sections.tsx` | Single scroll offset |
| `react-dashboard/frontend/src/features/workflow/builder/StickyRunBar.tsx` | Dock material, safe area, progress spring |
| `react-dashboard/frontend/src/features/workflow/builder/TieredSection.tsx` | Disclose spring, data glass |
| `react-dashboard/frontend/src/features/workflow/recipe/RecipeStudio.tsx` | Inspector and palette by orientation |
| `react-dashboard/frontend/src/features/dashboard/DataExplorationTab.tsx` | Chart strips, legends, series colours, orientation grids |
| `react-dashboard/frontend/src/features/featureSelection/FeatureSelectionPage.tsx` | Split, dock, lede, run errors |
| `react-dashboard/frontend/src/features/featureSelection/DatasetPicker.tsx` | 44pt upload and selects |
| `react-dashboard/frontend/src/features/featureSelection/EdaPanel.tsx` | Table, plots, datetime token |
| `react-dashboard/frontend/src/features/featureSelection/MethodPicker.tsx` | Row hit area, param disclose |
| `react-dashboard/frontend/src/features/featureSelection/ResultsTable.tsx` | Shared empty/error, table, status size |
| `react-dashboard/frontend/src/features/featureSelection/ConsensusPanel.tsx` | Chart cap, side-by-side landscape |
| `react-dashboard/frontend/src/features/featureSelection/ExportBar.tsx` | 44pt actions |
| `react-dashboard/frontend/src/sectionSkeleton.ts` | `featureSelection` variant |
| `react-dashboard/frontend/src/components/common/SectionSkeleton.tsx` | Shaped feature-selection skeleton; orientation on data/build/exploration skeletons |
| `react-dashboard/frontend/src/components/common/EmptyState.tsx` | Shared by dashboard. Only adjust if the empty contract needs a size or alignment prop. Coordinate before editing. |
| `react-dashboard/frontend/src/components/ui/DataTable.tsx` | Shared. Scroll-edge and sticky scrollport. Coordinate before editing. |
| `react-dashboard/frontend/src/index.css` | Orientation utilities, stepper spring fallback, run-dock safe area. Coordinate token values with the design-system owner. |
| `react-dashboard/frontend/src/components/common/InstrumentPending.tsx` | **New.** |
| `react-dashboard/frontend/src/components/common/InstrumentError.tsx` | **New.** |

`App.tsx` is not in this list. Shell title, hydration banner placement, configuration button, and page transition stay with the shell owner. `navigation/routes.ts` does not change.

## Acceptance for a later implementation

1. At 1024×1366 and 1366×1024, light and dark, each route matches the layout in this file and the frames in `02-workflow-exploration-fs-mocks.md`.
2. No route uses a `lg:` or `xl:` column split that changes structure between portrait 1024 and a slightly narrower Safari viewport. Orientation queries decide structure.
3. Builder section labels and depth words are fully spelled in both orientations.
4. A second tap on a stepper pill retargets the underline instead of waiting out a fixed duration. Reduced-motion shows no travel.
5. Preview sheet and clear-all sheet can be dragged down; a fast flick dismisses; a slow drag returns.
6. Exploration correlation and scatter do not paint a legend over the data in portrait, and do not overflow the page width.
7. Feature selection suspense skeleton resembles the page. Catalogue failure and EDA failure offer Try again.
8. `npm run lint` and `npm run build` in `react-dashboard/frontend` pass.
9. No `py_*` diff. No call to `deploy_to_hf.py` until a human confirms that later step.

## Verification already done for this document

Read against the source named in the checkpoint: route table in `navigation/routes.ts` (`/workflow/data`, `/workflow/build`, `/exploration`, `/feature-selection`), the `App.tsx` switch and the header actions that are absent on these routes, and the components that render each block. Breakpoint findings cite the Tailwind widths those class names compile to and the sidebar width in `Sidebar.tsx` (`w-16`, `lg:w-[220px]`). Glass and run-bar findings cite `index.css` (`.glass-chrome`, `--glass-*`, `.run-bar`, `.builder-stepper-underline`). Motion findings cite `usePageTransition.ts` (0.36 / 0.18, ease `[0.2, 0, 0, 1]`) and the fixed `--motion-*` tokens. This pass did not run `npm run lint` or `npm run build` because it does not change the frontend.
