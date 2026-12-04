# PR-ready file change plan

Later implementation pull requests edit these paths. This document does not apply the edits.

Acceptance for every implementation pull request, from `react-dashboard/frontend`:

```bash
npm run lint
npm run build
```

`npm run lint` is `eslint .`. `npm run build` is `tsc -b && vite build`. Both must pass. Docs-only commits are not held to those commands.

Mark **confirm** means stop and get a person's yes before that step. Opening a branch is not **confirm**. Merging an implementation pull request is **confirm**.

Suggested slices are independent enough to review. Land them in order: slice 1, then 2, then 3. Slices 4–6 can follow slice 3 in any order. Do not merge a slice until the person reviewing it confirms.

Align token names with `00-design-system.md` when that file is merged. Until then use the names in this plan.

## Slice 1 — Springs and drag (P0-1, P1-1)

| Path | Status | Edit |
|---|---|---|
| `react-dashboard/frontend/src/motion/springs.ts` | **new** | Export `sheetSpring` (critically damped) and `flickSpring` (used only when release velocity exceeds a small threshold). |
| `react-dashboard/frontend/src/motion/useEdgeDrawer.ts` | **new** | Pointer Events drag, rubber-band, velocity handoff. `edge: 'left' \| 'right'`. No-op under reduced motion. |
| `react-dashboard/frontend/src/motion/index.ts` | existing | Re-export the two modules. |
| `react-dashboard/frontend/src/motion/constants.ts` | existing | Point gesture chrome at the spring module. Leave GSAP durations for non-gesture reveals. |
| `react-dashboard/frontend/src/motion/usePageTransition.ts` | existing | Replace fixed 0.36s / 0.18s beziers with `sheetSpring`. Keep the asymmetric distance (enter from +8, exit to −6). |
| `react-dashboard/frontend/src/motion/__tests__/motion.test.ts` | existing | Update expected transition shapes if the test asserts durations. |
| `react-dashboard/frontend/src/App.tsx` | existing | Nav drawer: replace `duration: 0.25` / `0.2` with the hook. Scrim stays click-to-dismiss. |
| `react-dashboard/frontend/src/components/dashboard/GlobalFilterBar.tsx` | existing | Replace `damping: 25, stiffness: 300` and the 0.2s scrim with the shared spring plus right-edge drag. |
| `react-dashboard/frontend/src/components/ui/Modal.tsx` | existing | Replace `duration: 0.2` with `sheetSpring`. No drag required on the clear-all dialog. |
| `react-dashboard/frontend/src/components/ui/ConfigurationPanel.tsx` | existing | Same spring. |
| `react-dashboard/frontend/src/components/ui/GettingStartedWizard.tsx` | existing | Same spring. |
| `react-dashboard/frontend/src/components/ui/KeyboardShortcutsPanel.tsx` | existing | Same spring. |
| `react-dashboard/frontend/src/components/ui/__tests__/overlayDialogA11y.test.tsx` | existing | Keep focus trap, Escape, and restore. Drag must not break them. |

Sidebar needle (`Sidebar.tsx` `NEEDLE_SPRING`) is not in this slice.

**confirm** before merging the slice 1 pull request.

## Slice 2 — Hit targets and iPad orientation (P0-2, P0-3)

| Path | Status | Edit |
|---|---|---|
| `react-dashboard/frontend/src/theme/ipad.css` | **new** | `(pointer: coarse)` min 44×44 hits. `(min-width: 768px) and (pointer: coarse)` labeled rail. `(orientation: portrait)` stack helpers. `(orientation: landscape)` full-bleed chart helper. Import from `index.css`. |
| `react-dashboard/frontend/src/index.css` | existing | `@import` the new file. Do not duplicate the 768 / 1024 blocks; point the old comments at `ipad.css`. |
| `react-dashboard/frontend/src/components/layout/Sidebar.tsx` | existing | Labeled width and `lg:inline` labels follow the coarse-pointer rail, not only `lg`. Collapsed rail stays `w-16` with 44pt rows. |
| `react-dashboard/frontend/src/components/layout/Header.tsx` | existing | Menu button and `hidden lg:*` crumbs follow the same rail rule. Menu hit slop 44pt on coarse pointers. |
| `react-dashboard/frontend/src/components/layout/PaletteMenu.tsx` | existing | Trigger and rows meet 44pt on coarse pointers. |
| `react-dashboard/frontend/src/components/layout/TabNav.tsx` | existing | Tab pills meet 44pt height on coarse pointers. |
| `react-dashboard/frontend/src/components/ui/Button.tsx` | existing | Coarse-pointer min height on `sm` inside shell toolbars. Do not change the default mouse size. |
| `react-dashboard/frontend/src/components/layout/__tests__/Sidebar.test.tsx` | existing | Update assertions if they require icons-only between 768 and 1023. |
| `react-dashboard/frontend/src/components/layout/__tests__/Header.asOf.test.tsx` | existing | Keep as-of behavior. Adjust class assertions only if the menu class string changes. |

**confirm** before merging the slice 2 pull request.

## Slice 3 — Materials, type, scroll-under header (P0-4, P1-2, P2-3)

| Path | Status | Edit |
|---|---|---|
| `react-dashboard/frontend/src/index.css` | existing | Add `--glass-rail-bg` and `--glass-header-bg` for `:root` and `[data-theme='light']`. Sidebar utility uses the rail. Header uses the lighter token. Keep `prefers-reduced-transparency` forcing `--surface`. |
| `react-dashboard/frontend/src/theme/presets.css` | existing | If a preset redefines `--glass-chrome-bg`, also set the two new tokens so light/dark palettes do not fall through to the wrong weight. |
| `react-dashboard/frontend/src/App.tsx` | existing | One scrollport under a sticky header. Scroll-edge fade. Safe-area on the toast offset. Skip-link focus size. |
| `react-dashboard/frontend/src/components/layout/Header.tsx` | existing | Drop the hard-edge-only treatment. Class uses the header glass token. |
| `react-dashboard/frontend/src/components/layout/Sidebar.tsx` | existing | Class uses the rail token so it reads heavier than the header. |
| `react-dashboard/frontend/src/components/ContourBackdrop.tsx` | existing | Stay at `z-0`. No new motion. |
| `react-dashboard/frontend/src/motion/PlateEyebrow.tsx` | existing | Add `forecast` and `featureSelection` kickers. Reduce tracking. Spring from slice 1. |
| `react-dashboard/frontend/src/components/ui/Toast.tsx` | existing | Safe-area inset. 44pt dismiss on coarse pointers. |
| `react-dashboard/frontend/package.json` | existing | No new dependency. `@fontsource/inter` and `@fontsource/space-grotesk` may stay installed. Chrome `font-family` in CSS leads with `system-ui`. |

Wordmark-only Space Grotesk stays on the existing aurora wordmark rules in `index.css`. Do not remove the font files in this slice.

**confirm** before merging the slice 3 pull request.

## Slice 4 — Workflow, exploration, feature selection (P1-3, P1-4, P1-5, P1-6)

| Path | Status | Edit |
|---|---|---|
| `react-dashboard/frontend/src/features/workflow/DataUploadSection.tsx` | existing | Portrait stack / landscape split via `ipad.css` helpers. |
| `react-dashboard/frontend/src/features/workflow/UnifiedWorkflowBuilder.tsx` | existing | Portrait single column. Landscape keeps `lg` split only in landscape, not in portrait at 1024px. |
| `react-dashboard/frontend/src/features/workflow/builder/BuilderHeader.tsx` | existing | Sticky offset equals floating header height. 44pt stepper pills on coarse pointers. |
| `react-dashboard/frontend/src/features/workflow/builder/StickyRunBar.tsx` | existing | Dock above safe-area inset. |
| `react-dashboard/frontend/src/features/workflow/builder/sections.tsx` | existing | `scrollMainToSection` header offset includes the floating header. |
| `react-dashboard/frontend/src/index.css` | existing | `.run-bar` already pins to the pane. Adjust only if the new scrollport double-sticks it. |
| `react-dashboard/frontend/src/features/dashboard/DataExplorationTab.tsx` | existing | Portrait stack, landscape full-bleed. Legend below the chart in portrait. |
| `react-dashboard/frontend/src/features/featureSelection/FeatureSelectionPage.tsx` | existing | Method rows 44pt. |
| `react-dashboard/frontend/src/features/featureSelection/ResultsTable.tsx` | existing | Portrait cards, landscape table. |

Companion tests, existing, update only if queries break:

- `react-dashboard/frontend/src/features/workflow/__tests__/builderHeader.test.tsx`
- `react-dashboard/frontend/src/features/featureSelection/__tests__/FeatureSelectionPage.header.test.tsx`
- `react-dashboard/frontend/src/features/featureSelection/__tests__/ResultsTable.test.tsx`

**confirm** before merging the slice 4 pull request.

## Slice 5 — Dashboard routes (P1-7 through P1-14)

| Path | Status | Route |
|---|---|---|
| `react-dashboard/frontend/src/features/dashboard/ModelDetailsTab.tsx` | existing | `/dashboard/details` |
| `react-dashboard/frontend/src/features/dashboard/ModelComparisonTabNew.tsx` | existing | `/dashboard/comparison` |
| `react-dashboard/frontend/src/features/dashboard/model-comparison/ModelSummaryTable.tsx` | existing | Rank cards in portrait, not only under 768px. |
| `react-dashboard/frontend/src/features/leaderboard/ModelLeaderboard.tsx` | existing | `/dashboard/leaderboard` |
| `react-dashboard/frontend/src/features/tuning/components/TuningExplorer.tsx` | existing | `/dashboard/tuning` |
| `react-dashboard/frontend/src/features/dashboard/ForecastTab.tsx` | existing | `/dashboard/forecast` |
| `react-dashboard/frontend/src/components/charts/ForecastActualsChart.tsx` | existing | Forecast portrait legend. |
| `react-dashboard/frontend/src/components/charts/ForecastComponentsChart.tsx` | existing | Same. |
| `react-dashboard/frontend/src/features/dashboard/WhatIfTab.tsx` | existing | `/dashboard/whatif` |
| `react-dashboard/frontend/src/components/dashboard/whatif/FeatureSlider.tsx` | existing | 44pt track. |
| `react-dashboard/frontend/src/components/dashboard/whatif/WhatIfPanel.tsx` | existing | Portrait stack. |
| `react-dashboard/frontend/src/components/dashboard/whatif/WaterfallChart.tsx` | existing | Full-bleed in landscape. |
| `react-dashboard/frontend/src/components/dashboard/whatif/OptimisePanel.tsx` | existing | Stay in stack order. |
| `react-dashboard/frontend/src/components/dashboard/whatif/SensitivityPanel.tsx` | existing | Stay in stack order. |
| `react-dashboard/frontend/src/features/dashboard/ReconcileTab.tsx` | existing | `/dashboard/reconcile` |
| `react-dashboard/frontend/src/components/dashboard/reconcile/ReconcilePanel.tsx` | existing | Portrait column, landscape split. |
| `react-dashboard/frontend/src/features/dashboard/ReportsTab.tsx` | existing | `/dashboard/reports` |
| `react-dashboard/frontend/src/features/dashboard/SignalsTab.tsx` | existing | `/dashboard/signals` |
| `react-dashboard/frontend/src/features/dashboard/SignalsCharts.tsx` | existing | Portrait stack, landscape full-bleed. |

Do not add `features/story/StoryTab.tsx` or `features/backtest/BacktestTab.tsx`. They are not routed.

**confirm** before merging the slice 5 pull request.

## Slice 6 — Shared charts, tables, forms, status (P1-15 through P1-20, P2-1, P2-4)

| Path | Status | Edit |
|---|---|---|
| `react-dashboard/frontend/src/components/charts/SafePlot.tsx` | existing | Reduced-motion redraw. Pass legend / margin defaults for portrait. |
| `react-dashboard/frontend/src/components/charts/ChartFigure.tsx` | existing | Full-bleed landscape class. Portrait legend slot. |
| `react-dashboard/frontend/src/components/charts/plotlyTheme.ts` | existing | Light and dark paper/legend colors only. |
| `react-dashboard/frontend/src/hooks/useChartTheme.ts` | existing | Consume the theme tokens. No new palette. |
| `react-dashboard/frontend/src/index.css` | existing | `.modebar-btn` hit slop under coarse pointer. |
| `react-dashboard/frontend/src/components/ui/DataTable.tsx` | existing | Portrait card mode at iPad portrait, sticky header offset. |
| `react-dashboard/frontend/src/components/ui/Input.tsx` | existing | Keep 16px coarse-pointer floor. |
| `react-dashboard/frontend/src/components/ui/Select.tsx` | existing | 44pt control on coarse pointers. |
| `react-dashboard/frontend/src/components/ui/MultiSelect.tsx` | existing | Same. |
| `react-dashboard/frontend/src/components/ui/Switch.tsx` | existing | 44pt hit on coarse pointers. |
| `react-dashboard/frontend/src/components/common/EmptyState.tsx` | existing | Match rail/header materials. |
| `react-dashboard/frontend/src/components/ui/GuidedEmptyState.tsx` | existing | Same. |
| `react-dashboard/frontend/src/components/common/SectionSkeleton.tsx` | existing | Opacity-only pulse under reduced motion. |
| `react-dashboard/frontend/src/components/common/LoadingSkeleton.tsx` | existing | Same. |
| `react-dashboard/frontend/src/components/ui/Skeleton.tsx` | existing | Same. |
| `react-dashboard/frontend/src/components/ui/Spinner.tsx` | existing | Static treatment under reduced motion. |
| `react-dashboard/frontend/src/components/ErrorBoundary.tsx` | existing | No visual fork beyond the shared surface. |
| `react-dashboard/frontend/src/sectionSkeleton.ts` | existing | Keep variant mapping. Add a label only if a route falls through to "Loading...". |
| `react-dashboard/frontend/src/components/dashboard/ExportButton.tsx` | existing | Participate in the portrait Results menu. |
| `react-dashboard/frontend/src/utils/resultBundleImport.ts` | existing | No behavior change. The header button moves; the picker stays. |
| `react-dashboard/frontend/src/App.tsx` | existing | Portrait Results menu wrapping Import, Export, Clear. |
| `react-dashboard/frontend/src/motion/CalibrationSweep.tsx` | existing | Confirm the hairline does not rest on screen. No GSAP. |
| `react-dashboard/frontend/src/navigation/routes.ts` | existing | P2-4: delete the second `feature-selection` branch. Do not change the URL scheme. |

**confirm** before merging the slice 6 pull request.

## Deploy files — no edit in the implementation slices

| Path | Status | Note |
|---|---|---|
| `react-dashboard/deploy/deploy_to_hf.py` | existing | Do not change for this redesign. Upload allow-list already includes `react-dashboard/frontend/**`. |
| `react-dashboard/deploy/Dockerfile` | existing | Do not add a `COPY` line. No new `py_*` package. |
| `react-dashboard/deploy/README.md` | existing | Already documents build-then-upload. Follow `06-hf-redeploy-checklist.md`. |
| `react-dashboard/frontend/package.json` | existing | `lint` and `build` scripts stay as they are. |

`react-dashboard/docs/ipad-apple-redesign/` is git documentation. It is not uploaded by `deploy_to_hf.py`.

## Irreversible steps

| Step | Gate |
|---|---|
| Merge slice 1, 2, 3, 4, 5, or 6 pull request | **confirm** |
| `cd react-dashboard/frontend && npm run build` | Required gate, local only. Not a deploy. |
| `python react-dashboard/deploy/deploy_to_hf.py --dry-run` | Preview. No upload. Still do not run it until a person asks. |
| `python react-dashboard/deploy/deploy_to_hf.py` | **confirm**. Uploads to Space `main`. |
| `python react-dashboard/deploy/deploy_to_hf.py --prune` | **confirm**. Deletes remote files that are no longer in the upload set. |
| Any git push from CI to the Space | Do not do this. There is no CI deploy path. |

## Existence check

Every path marked existing in the tables above is on `main` (verified by file presence while writing this plan). The only **new** paths are:

- `react-dashboard/frontend/src/motion/springs.ts`
- `react-dashboard/frontend/src/motion/useEdgeDrawer.ts`
- `react-dashboard/frontend/src/theme/ipad.css`
