# Prioritized change list — iPad 12.9 Safari

One list for the whole react-dashboard. P0 is the shell behavior that makes the app feel locked to a timer instead of a finger, or that hides labels and glass on a 12.9 iPad. P1 is per-route layout, type, and shared data surfaces. P2 is craft that must not compete with the work.

Do the P0 items before route-by-route visual work. Route layouts assume the shell breakpoints, springs, and materials already exist.

Working visual direction, until Agent A's `00-design-system.md` is merged: calm instrument, system type for chrome, heavier sidebar glass, lighter header glass, springs on anything a finger can grab. Accessibility notes (safe area, 44pt targets, reduced motion) are recommendations. They do not block the package.

## P0

### P0-1 — Interruptible springs and drag on drawers and sheets

The nav drawer is a fixed 0.25s ease (`App.tsx`, `transition={{ duration: 0.25, ease: [0.2, 0, 0, 1] }}`). The scrim is 0.2s. `Modal` is 0.2s. The filter drawer panel already springs (`damping: 25`, `stiffness: 300` in `GlobalFilterBar.tsx`) but that spring is under-damped, the scrim is still a fixed duration, and nothing tracks the finger.

Change:

- Add one spring module. Sheet presentation without a flick is critically damped (damping ratio about 1, response about 0.3s). A flick may overshoot slightly, then settle.
- Nav drawer, filter drawer, configuration panel, getting-started wizard, keyboard-shortcuts panel, and the clear-all modal share that module.
- Nav drawer and filter drawer accept a horizontal drag. Release velocity is handed to the spring. Dragging past the closed edge rubber-bands. A tap on the scrim still dismisses.
- The vernier needle spring in `Sidebar.tsx` (`stiffness: 480`, `damping: 40`, `layoutId`) stays. It is already interruptible. Do not retune it to a duration.
- `MotionConfig reducedMotion="user"` stays. Under reduced motion, drawers move with opacity or jump to the end state. They do not play a long slide.

Surfaces: mobile nav drawer, global filter drawer, ConfigurationPanel, GettingStartedWizard, KeyboardShortcutsPanel, Clear-all Modal.

### P0-2 — 44×44pt targets on coarse pointers

The menu button is `p-2` plus a 20px icon (`Header.tsx`). The drawer close button matches it. The filter close control is `p-1` with a 12px icon. The persistent rail below `lg` is 64px wide (`w-16`) with `h-5` icons and no guaranteed 44pt row height. Header actions use `Button` `size="sm"`.

Change:

- Under `@media (pointer: coarse)`, interactive controls in the shell have a minimum 44×44pt hit area. Padding can grow the hit slop without growing the glyph.
- Applies to the menu button, drawer close, sidebar rows (collapsed rail and expanded labels), sidebar collapse toggle, header Import / Export / Clear / configuration, filter toggle, filter close and reset, modal footer buttons, and icon-only chart toolbar buttons.
- Desktop fine pointers keep the current density. Do not enlarge every `sm` button on a mouse.

Surfaces: Header, Sidebar collapsed, Sidebar expanded, mobile nav drawer, global filter drawer, Clear-all Modal, ExportButton, Import, GlobalFilterToggle, Plotly modebar (see P1-15 for chart chrome).

### P0-3 — Orientation layouts for iPad 12.9

The shell comment says the sidebar is an icon rail from 768px and labeled from 1024px (`App.tsx`, `hidden md:flex`; `Sidebar.tsx` `lg:w-[220px] w-16`, labels `lg:inline hidden`). iPad 12.9 portrait is about 1024 CSS pixels wide. Safari chrome or a 1px shortfall drops the layout under `lg`, so the rail loses words. At exactly 1024px, `lg` also turns on the Build split (`lg:w-1/2` in `UnifiedWorkflowBuilder.tsx`), which is two cramped columns in portrait.

Change:

- From the width where the sidebar is visible (`md`, 768px) upward, on a coarse pointer, show labels in both portrait and landscape. The user-collapsed rail may stay icons, still with P0-2 hit areas.
- `@media (orientation: portrait)` stacks the Build workspace and dashboard chart-plus-table pairs even when width is ≥1024px. `@media (orientation: landscape)` keeps a side-by-side chart and a full-bleed plot.
- Portrait dashboard cards use a tighter gap and a single reading column. Landscape charts bleed to the main padding edge.
- Group eyebrows in the sidebar (`hidden lg:block`) follow the same labeled-rail rule.
- Header crumbs that are `hidden lg:flex` become visible whenever the rail is labeled.

Surfaces: Header, Sidebar collapsed, Sidebar expanded, and every route in the checklist (layout rule). The route rows below name the extra layout each page needs.

### P0-4 — Glass weight and scroll-under header

Header and sidebar both use `.glass-chrome` (`--glass-chrome-bg` at 0.55 dark / 0.65 light, `index.css`). The filter drawer is opaque `--bg-primary`. The page column does not scroll under the header: `Header` is a sibling above `<main class="overflow-y-auto">`, so the bar is a solid strip, not floating chrome.

Change:

- New tokens in `index.css` (both `:root` and `[data-theme='light']`): a heavier rail (`--glass-rail-bg`, less transparency, slightly stronger border) and a lighter header (`--glass-header-bg`). Sidebar uses the rail. Header chips and the tab strip stay on the lighter header token. Do not stack two equal light glasses.
- Restructure the shell scrollport so main content travels under the sticky header. Add a scroll-edge mask (fade, not only a 1px border) where content meets the glass.
- Filter drawer, configuration panel, and modals use the existing modal glass (`--glass-modal-bg`) instead of a flat fill, with the reduced-transparency fallback that already forces `--surface`.
- `ContourBackdrop` stays behind the shell (`z-0`). It must not show through data cards. Data surfaces keep `.glass-data` or an opaque surface.

Surfaces: Header, Sidebar collapsed, Sidebar expanded, ContourBackdrop, global filter drawer, ConfigurationPanel, Clear-all Modal.

## P1

### P1-1 — Tab panel springs

`usePageTransition` animates y/opacity over 0.36s in and 0.18s out with a fixed cubic bezier. Hammering tabs cannot retarget mid-flight in a spring sense. Keep the short exit so the outgoing page gets out of the way, but drive enter/exit with the critically damped spring from P0-1 so a new tab retargets. `AnimatePresence mode="wait"` may stay if the exit is short. Reduced motion keeps opacity only.

Surfaces: every route (shared `motion.div` in `App.tsx`), page title / PlateEyebrow (its own 0.25s fade should use the same spring).

### P1-2 — System type for chrome

`--font-sans` leads with Inter. `--font-display` leads with Space Grotesk (`index.css`). On iPad Safari, body chrome and the page `h1` should lead with `system-ui, -apple-system` so Dynamic Type and optical size work. Keep Space Grotesk on the wordmark only. Tighten display tracking. Body tracking stays at 0. PlateEyebrow's `tracking-[0.18em]` is too wide for a section kicker on a 12.9 screen; bring it near 0.04–0.08em.

`PlateEyebrow` `KICKERS` has 11 keys and returns `null` otherwise. `contentKey` `forecast` and `featureSelection` draw no kicker, so `/dashboard/forecast` and `/feature-selection` lack the section line the other 11 routes have. Add both labels.

Surfaces: Header, page title / PlateEyebrow, and every route's headings.

### P1-3 — `/workflow/data`

Portrait: one column. Upload, preview, and column profile stack. Landscape: preview beside the profile. Coarse-pointer file and column controls use P0-2. Forms follow P1-17. Empty, loading, and error states follow P1-18. Do not restyle the upload logic.

### P1-4 — `/workflow/build`

The sticky spine is `BuilderHeader` plus `StickyRunBar` (`.run-bar`). After P0-4, the spine must pin below the floating header, not under a double pad (`App.tsx` already tightens `pt` on this route). Portrait: single column, stepper as a horizontal scroller with 44pt pills, run bar docked to the safe-area bottom. Landscape: keep the builder / ledger split, full height under the header. Section jump (`scrollMainToSection`) must account for the new header overlap.

### P1-5 — `/exploration`

`DataExplorationTab` is a dense Plotly workspace. Portrait: chart, then controls, then table, each full width. Landscape: controls in a rail, chart full-bleed. Legends that overflow move below the chart. Reduced motion: skip animated chart redraws when the tab springs are disabled. Shared chart rules are P1-15.

### P1-6 — `/feature-selection`

Method picker and results (`FeatureSelectionPage`, `ResultsTable`) need 44pt method rows and a portrait card list instead of a wide table. Landscape may keep the table. The missing eyebrow is P1-2.

### P1-7 — `/dashboard/details`

Portrait stacks coefficient forest, diagnostics, and the metric strip. Landscape gives the forest the full bleed. PDF/chart capture in `ModelDetailsTab` must still find the Plotly nodes after any wrapper change in `ChartFigure` / `SafePlot`.

### P1-8 — `/dashboard/comparison`

Portrait stacks comparison charts (`ModelComparisonTabNew`) with legends under the plot. Landscape is full-bleed. `ModelSummaryTable` already has a phone card path at `max-width: 767px` (`.rank-cards`). Extend that card layout to portrait iPad, not only sub-768 widths, so a 1024px portrait does not keep the wide table.

### P1-9 — `/dashboard/leaderboard`

`ModelLeaderboard`: portrait uses the same rank cards as comparison. Landscape keeps the table with sticky header and 44pt sort hits. Do not invent a second rank-card pattern.

### P1-10 — `/dashboard/tuning`

`TuningExplorer` parallel-coordinates and slice charts follow P1-15. Portrait stacks the chart above the trial table. Sticky `thead` must sit below the floating header (P0-4), not under it with a clipped first row.

### P1-11 — `/dashboard/forecast`

`ForecastTab` and forecast chart components: portrait shows the horizon chart full width with the interval legend underneath. Landscape is full-bleed. Add the missing eyebrow (P1-2). Actuals vs forecast must stay readable in both themes (use `useChartTheme` / `plotlyTheme.ts`, not a new palette).

### P1-12 — `/dashboard/whatif`

Sliders (`FeatureSlider`) need 44pt tracks on coarse pointers. Portrait stacks the waterfall under the sliders. Landscape places sliders in a rail and the chart full-bleed. `OptimisePanel` and `SensitivityPanel` stay in the same stack order.

### P1-13 — `/dashboard/reconcile`

`ReconcileTab` / `ReconcilePanel`: portrait is a single column of hierarchy then reconciled series. Landscape splits them. Tables follow P1-16.

### P1-14 — `/dashboard/reports` and `/dashboard/signals`

Reports: portrait reads as a document column; charts inside the report use P1-15 and must not overflow the column. Signals (`SignalsTab`, `SignalsCharts`): portrait stacks server-rendered figures; landscape full-bleed. Both keep empty and error states (P1-18) when no job is loaded.

### P1-15 — Plotly charts (shared)

Shared wrappers: `components/charts/SafePlot.tsx`, `ChartFigure.tsx`, `plotlyTheme.ts`, `hooks/useChartTheme.ts`. Portrait: `automargin`, legend below, no horizontal page scroll. Landscape: full-bleed inside the main padding, modebar tucked to the safe top-right. Modebar buttons need a 44pt hit slop on coarse pointers (the CSS override in `index.css` `.js-plotly-plot .plotly .modebar` is the shared hook). Chart redraws respect reduced motion. Theme tokens must track light and dark; do not hard-code a single paper color in a tab.

### P1-16 — Tables (shared)

`components/ui/DataTable.tsx` plus route tables (comparison summary, tuning trials, feature-selection results, recipe preview). Portrait iPad uses the card/stack pattern when the table has more than about four columns. Landscape keeps the table with a sticky header that clears the floating header. Sort and row actions use P0-2.

### P1-17 — Forms (shared)

`Input`, `Select`, `MultiSelect`, `Switch`, and workflow recipe fields. The coarse-pointer rule that forces 16px on inputs (`index.css`) stays, so iOS does not zoom. Labels sit above fields in portrait. Primary actions in a form footer are full width in portrait and at least 44pt tall.

### P1-18 — Empty, loading, and error (shared)

`EmptyState`, `GuidedEmptyState`, `SectionSkeleton`, `LoadingSkeleton`, `Skeleton`, `Spinner`, `ErrorBoundary`, `SectionErrorBoundary`. Each route's suspense fallback already passes a label through `SectionSkeleton`. Match the new materials (no glass-on-glass). Reduced motion: skeletons pulse opacity only, or stay static. Errors stay in the tab panel, not a second chrome style. The hydration banner in `App.tsx` uses the same surface token and a 44pt dismiss.

### P1-19 — Export, import, filter toggle

`ExportButton`, `openResultImportPicker` (`utils/resultBundleImport.ts`), and `GlobalFilterToggle` sit in the page header on dashboard routes only (`App.tsx`). On a 1024px portrait they wrap onto a second row and crowd the title. Portrait: move them into a single "Results" menu that still shows the count on Clear. Landscape: keep them inline. The menu items use P0-2. Import still lands on comparison. Filter toggle still opens the P0-1 drawer.

### P1-20 — GSAP stays off gesture chrome

`motion/constants.ts` documents the split: GSAP for reveals and count-ups, framer for presence. Implementation must not put GSAP on the drawer, tab panel, or modal. `CalibrationSweep` is already framer-owned inside the tab panel and collapses its transform under `reducedMotion="user"`. Leave that ownership. Do not add a second sweep.

## P2

### P2-1 — Decorative motion stays quiet

`ContourBackdrop` is a static SVG. Keep it. Confirm `CalibrationSweep` does not leave a 2px rule over content after the opacity fade (it is designed to fade). If a reduced-motion user still sees a resting line, remove the resting paint. `PlateEyebrow` must not become an engraved instrument plate again.

### P2-2 — Overlay craft

Getting-started wizard, keyboard shortcuts, and configuration panel: iPad max width about 560–640pt, safe-area padding, and the P0-1 spring. Shortcuts are secondary on a tablet; the panel must still be reachable and dismissible. No new features.

### P2-3 — Toast and skip link

`ToastContainer` is `top-right`. Inset it by the safe area so it does not sit under the status bar or the home indicator. Dismiss hits follow P0-2. The skip link (`.skip-link`) stays first in the tab order. When focused, its target size is at least 44pt. The live region `#live-announcements` stays.

### P2-4 — `pathToLocation` duplicate branch

`routes.ts` checks `section === 'feature-selection'` twice (the second block is unreachable). Delete the duplicate when a navigation file is already open. This does not add or remove a route.

### P2-5 — Out of the route map

`features/story/StoryTab.tsx` and `features/backtest/BacktestTab.tsx` are not mounted by `App.tsx` and are not in `routes.ts`. Do not restyle them in this redesign.

## Route inventory checklist

Counts from the tree this list was written against:

- `WORKFLOW_TABS` = 2 (`data`, `build`)
- `DASHBOARD_TABS` = 9 (`details`, `comparison`, `leaderboard`, `tuning`, `forecast`, `whatif`, `reconcile`, `reports`, `signals`)
- `locationToPath` cases = 4 (`workflow`, `exploration`, `featureSelection`, `dashboard`)
- `App.tsx` `case '` count = 11 (2 workflow + 9 dashboard)
- Canonical routes = 2 + 1 + 1 + 9 = **13**

`/exploration` and `/feature-selection` are `renderExplorationContent` / `renderFeatureSelectionContent` in `App.tsx`. They are not `switch` cases. They are routes.

| # | Route | App mount | Priority | Change |
|---|---|---|---|---|
| 1 | `/workflow/data` | `switch (workflowTab)` `case 'data'` → `DataUploadSection` | P0-3, P1-3 | Portrait stack; landscape preview beside profile; 44pt controls. |
| 2 | `/workflow/build` | `case 'build'` → `UnifiedWorkflowBuilder` | P0-3, P1-4 | Portrait single column even at 1024px; landscape split; stepper clears the floating header. |
| 3 | `/exploration` | `renderExplorationContent` → `DataExplorationTab` | P0-3, P1-5 | Portrait chart then table; landscape full-bleed chart. |
| 4 | `/feature-selection` | `renderFeatureSelectionContent` → `FeatureSelectionPage` | P1-2, P1-6 | Add eyebrow; portrait result cards; 44pt method rows. |
| 5 | `/dashboard/details` | `switch (dashboardTab)` `case 'details'` → `ModelDetailsTab` | P0-3, P1-7 | Portrait stack; landscape full-bleed forest; keep chart capture. |
| 6 | `/dashboard/comparison` | `case 'comparison'` → `ModelComparisonTab` in `ModelComparisonTabNew.tsx` | P0-3, P1-8 | Portrait stacked charts and rank cards; landscape full-bleed. |
| 7 | `/dashboard/leaderboard` | `case 'leaderboard'` → `ModelLeaderboard` | P0-3, P1-9 | Portrait rank cards; landscape table. |
| 8 | `/dashboard/tuning` | `case 'tuning'` → `TuningExplorer` | P0-3, P1-10 | Portrait chart above trials; sticky header clears the shell header. |
| 9 | `/dashboard/forecast` | `case 'forecast'` → `ForecastTab` | P1-2, P0-3, P1-11 | Add eyebrow; portrait legend under chart; landscape full-bleed. |
| 10 | `/dashboard/whatif` | `case 'whatif'` → `WhatIfTab` | P0-2, P0-3, P1-12 | 44pt sliders; portrait stack; landscape rail plus chart. |
| 11 | `/dashboard/reconcile` | `case 'reconcile'` → `ReconcileTab` | P0-3, P1-13 | Portrait single column; landscape split. |
| 12 | `/dashboard/reports` | `case 'reports'` → `ReportsTab` | P0-3, P1-14 | Document column in portrait; charts follow P1-15. |
| 13 | `/dashboard/signals` | `case 'signals'` → `SignalsTab` | P0-3, P1-14 | Portrait stacked figures; landscape full-bleed. |

Route rows: **13**. This matches `CANONICAL_ROUTE_COUNT 13` and the 11 `App.tsx` cases plus the two non-switch sections.

## Chrome inventory (not separate URLs)

| # | Surface | Where it mounts | Priority |
|---|---|---|---|
| C1 | Header | `App.tsx` → `components/layout/Header.tsx` | P0-2, P0-3, P0-4, P1-2, P1-19 |
| C2 | Sidebar collapsed | `Sidebar.tsx` when `collapsed` (icons, `w-16`) | P0-2, P0-3, P0-4 |
| C3 | Sidebar expanded | `Sidebar.tsx` labels; today only at `lg` unless `drawer` | P0-2, P0-3, P0-4 |
| C4 | Mobile nav drawer | `App.tsx` `#mobile-nav-drawer`, `md:hidden` | P0-1, P0-2 |
| C5 | Skip link | `App.tsx` `a.skip-link` | P2-3 |
| C6 | Toast region | `ToastContainer` | P2-3 |
| C7 | ContourBackdrop | `components/ContourBackdrop.tsx` | P0-4, P2-1 |
| C8 | Page title / PlateEyebrow | `App.tsx` `#page-title`, `motion/PlateEyebrow.tsx` | P1-1, P1-2, P2-1 |
| C9 | Global filter drawer | `GlobalFilterBar.tsx` `GlobalFilterDrawer` | P0-1, P0-2, P0-4 |
| C10 | ConfigurationPanel | `components/ui/ConfigurationPanel.tsx` | P0-1, P0-4, P2-2 |
| C11 | GettingStartedWizard | `components/ui/GettingStartedWizard.tsx` | P0-1, P2-2 |
| C12 | KeyboardShortcutsPanel | `components/ui/KeyboardShortcutsPanel.tsx` | P0-1, P2-2 |
| C13 | Clear-all Modal | `App.tsx` + `components/ui/Modal.tsx` | P0-1, P0-2, P0-4 |
| C14 | SectionSkeleton | `components/common/SectionSkeleton.tsx`, `sectionSkeleton.ts` | P1-18 |

Chrome rows: **14**.

## Shared panel inventory

| # | Surface | Where it mounts | Priority |
|---|---|---|---|
| S1 | ExportButton | `components/dashboard/ExportButton.tsx`, dashboard header | P0-2, P1-19 |
| S2 | Import flow | `App.tsx` `handleImportResults`, `utils/resultBundleImport.ts` | P0-2, P1-19 |
| S3 | GlobalFilterToggle | `GlobalFilterBar.tsx` (drawer body is C9) | P0-2, P1-19 |
| S4 | Plotly charts | `components/charts/*`, `hooks/useChartTheme.ts` | P1-15 |
| S5 | Tables | `components/ui/DataTable.tsx` and route tables | P1-16 |
| S6 | Forms | `components/ui/Input.tsx`, `Select.tsx`, `Switch.tsx`, recipe fields | P1-17 |
| S7 | Empty / loading / error | `EmptyState`, skeletons, `ErrorBoundary`, per-tab suspense | P1-18 |

Shared rows: **7**.

Every prompt surface is in the route table, the chrome table, or the shared table. P0-3's orientation rule applies to all 13 routes even when the row also cites a P1 item.
