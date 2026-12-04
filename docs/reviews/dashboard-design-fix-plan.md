# Dashboard design fix plan

Source review: [dashboard-design-review.md](dashboard-design-review.md). Ordered by that review’s expected value. Behaviour and API contracts stay as they are, except the shared column-role state the fifth finding requires. `prefers-reduced-motion` keeps a short opacity change and drops transforms.

Screenshots already in `docs/reviews/img/` are the before frames. After frames go in `docs/reviews/img/after/` at 1440×900 and 390×844, same routes, same fixture (`react-dashboard/frontend/e2e/fixtures/mini_ts.csv` plus `react-dashboard/test_results.json` with synthetic dates and a test split, as the review did).

## 1. Mobile platform floor — EV 3.6

**Finding.** No `viewport-fit=cover`, no `theme-color`, shell is `100vh` / `h-screen`, inputs sit under 16px, no tap-highlight removal, no `touch-action: manipulation`, no `overscroll-behavior`. Do not set `user-scalable=no`.

**Fix.**

- Viewport `viewport-fit=cover`. Two `theme-color` metas (dark `#0f172a`, light `#f8fafc`). The theme effect writes the active colour into both so the in-app theme wins after hydration.
- `html` / `body` / `#root`: `100dvh` with a `100vh` fallback. Safe-area padding on `#root`. The app shell becomes `h-full min-h-0 flex-1` so it does not overflow that padding. The fixed mobile drawer gets its own safe-area padding.
- `overscroll-behavior: none` on `html` and `body`. `contain` on `#main-content`, the sidebar scroller, and `[role=dialog]`.
- `button` and `[role=button]`: transparent tap highlight, `touch-action: manipulation`, `user-select: none`. The same touch-action and tap-highlight on links and form controls. Never `user-select: none` on `body` or on text fields.
- Under `(pointer: coarse)`, `input` (except checkbox, radio, range, button, submit, hidden), `select`, and `textarea` use `font-size: max(16px, 1rem)`.

**Files.** `react-dashboard/frontend/index.html`, `src/index.css`, `src/App.tsx`, `src/components/layout/Sidebar.tsx`.

**Verify.** Unit assertion that the CSS contains `viewport` companions is visual: after screenshots of the 390 drawer and a focused input. Build CSS includes `100dvh`, `safe-area-inset`, `touch-action: manipulation`, and the coarse-pointer rule. No `user-scalable`.

## 2. Type size and contrast — EV 2.6

**Finding.** `html { font-size: 14px }` locks the root. `text-[10px]` meta labels. `--muted` on `--surface-2` is 4.04:1 in dark (comment) and about 4.34:1 in light (measured), under 4.5:1.

**Fix.**

- Delete the 14px root lock. Retune `--text-*` so a 16px default root yields 24 / 20 / 18 / 16 / 14 / 12. `--text-xs` is `0.75rem` (12px, and it still scales if the user changes the root).
- Replace `text-[10px]`, `text-[9px]`, and `text-[11px]` with `text-xs` across `frontend/src` TSX.
- Dark `--muted` `#b8c5d6` (about 5.9:1 on `#334155`). Light `--muted` `#546274` (about 5.7:1 on `#f1f5f9`). Both stay below the secondary text colour so the hierarchy holds.
- `--ease-standard` becomes `cubic-bezier(0.23, 1, 0.32, 1)` (easing finding, EV ~0.4, same token file).

**Files.** `src/index.css`. Every `text-[10px]` / `text-[9px]` / `text-[11px]` under `frontend/src`. `src/components/__tests__/designTokens.test.tsx`.

**Verify.** The token test locks the new hexes and computes WCAG contrast of `--muted` on `--background`, `--surface`, and `--surface-2` at ≥ 4.5:1 for both themes. It also asserts the root font-size lock is gone and `--text-xs` is `0.75rem`.

## 3. Button press — EV 2.6

**Finding.** `Button` uses `transition-all` and has no `:active` scale. Raw buttons copy `transition-all`.

**Fix.** Unlayered CSS on `button` / `[role=button]`: transition transform, opacity, background, color, and border over 160ms `cubic-bezier(0.23, 1, 0.32, 1)`, and `:active` scale 0.97 only under `prefers-reduced-motion: no-preference`. Reduced motion uses opacity, not scale. Remove `transition-all` from `Button` and from raw buttons. Width bars that used `transition-all` become `transition-[width]` so they keep their width change. No hover scale is added. Colour hover that explains state stays; Tailwind v4’s `hover:` variant is checked in the built CSS.

**Files.** `src/index.css`, `src/components/ui/Button.tsx`, and the raw-button copies named in the review (`DataUploadSection.tsx`, `TuningExplorer.tsx`, `ModelDetailsTab.tsx`, `ReportsTab.tsx`) plus the other `transition-all` buttons found in the same pass.

**Verify.** `designTokens` still sees the primary button’s fill, on-primary, and focus ring. Built CSS contains `scale(0.97)` inside `prefers-reduced-motion: no-preference` and does not leave `transition-all` on `Button`. Grep of `frontend/src` has no `transition-all`.

## 4. Phone comparison at 390px — EV 2.2

**Finding.** The rank table’s metric columns clip. The control row does not wrap. The chart sits under a long form.

**Fix.**

- Below 768px, `ModelSummaryTable` renders one card per model (rank, name, workflow id with `title` for the full id, RMSE, MAE, R²). The wide table stays in the DOM on wider viewports. Visibility is a max-width media query (`.rank-cards` / `.rank-table`), not Tailwind `hidden`, so Testing Library still finds the sort headers in jsdom.
- Reorder the comparison stack: breadcrumb, winner, time-series panel, summary (the rank), then the slicers (filters, presets, metrics ranking, variable filter), then the rest.
- Comparison panel headers wrap. Filter controls go to one column under `sm`.

**Files.** `src/features/dashboard/model-comparison/ModelSummaryTable.tsx`, `src/features/dashboard/model-comparison/CollapsiblePanel.tsx`, `src/features/dashboard/model-comparison/FilterBar.tsx`, `src/features/dashboard/ModelComparisonTabNew.tsx`, `src/index.css`.

**Verify.** Existing virtualization tests still find “Sort by Test RMSE”. After screenshot `compare-390.png` shows cards and the chart above the slicers, with no clipped metric columns.

## 5. One column-role editor — EV 2.0

**Finding.** After the same CSV load, Data reads `columnRoles` (date = date, outcome = y) and Explore reads `dateColumn` / `outcomeColumn` plus a second pair of decomposition selects. The screens disagree.

**Fix.** `reconcileColumnRoles` makes one story: exclusive date / outcome / group, `columnRoles` win when both sides are set, a scalar with no role is added as a role, and the scalars are rewritten from the roles. The store subscribes and heals every `dataConfig` write. `setColumnRole` demotes the previous holder of an exclusive role and derives the scalars from the role list, keeping the recipe-LHS and walk-forward side effects. Explore reads the same resolver. When both roles are set, the decomposition date and value selects are hidden and replaced with one line (“Using the Data page roles”) and an Edit roles action back to Data. Period, model, and group controls stay. Decompose uses the shared roles when the selects are hidden.

**Files.** `src/store/columnRoles.ts` (new), `src/store/workflowStore.ts`, `src/store/__tests__/columnRoles.test.ts` (new), `src/features/workflow/DataUploadSection.tsx`, `src/features/dashboard/DataExplorationTab.tsx`.

**Verify.** Unit tests: roles win over a disagreeing scalar, a scalar with an empty role list is promoted, a second exclusive role is demoted, a second reconcile returns null, and `setDataConfig` / `setColumnRole` on the live store come back consistent.

## 6. Command palette motion — EV 1.6

**Finding.** The palette scales and slides in. Keyboard-invoked UI gets no animation.

**Fix.** Scrim and panel are plain elements. No enter or exit motion. The shortcut still opens and closes them.

**Files.** `src/components/ui/CommandPalette.tsx`.

**Verify.** The file no longer imports `motion`. Opening still renders `role="dialog"`.

## 7. Model gallery default — EV 1.4

**Finding.** The gallery lists the whole catalog. At 390px the sticky Run bar covers the last cards.

**Fix.** Default filter is a recommended set of four: with a date role, `naive_reg`, `exp_smoothing`, `arima_reg`, `prophet_reg`; otherwise `naive_reg`, `linear_reg`, `rand_forest`, `boost_tree`. “All categories” remains the way to see the catalog. Search applies inside the current filter. The grid gets bottom padding so the last card clears the Run bar on a phone.

**Files.** `src/features/workflow/builder/recommendedModels.ts` (new), `src/features/workflow/builder/__tests__/recommendedModels.test.ts` (new), `src/features/workflow/builder/ModelManager.tsx`.

**Verify.** Unit test of `recommendedModelTypes`. After screenshot of the model gallery at 1440 and 390 shows four cards and a clear last card.

## 8. Hydration skeleton and sample-dataset recovery — EV 1.2

**Finding.** Hydration waits on a centred spinner. The sample-dataset error toast names the HTTP status and does not offer a next step.

**Fix.** The not-yet-hydrated comparison view uses `SectionSkeleton` variant `comparison`. `toast.error` gains an optional `{ label, onClick }` action. The sample-dataset HTTP failure says to upload a CSV and the action opens the file picker.

**Files.** `src/features/dashboard/ModelComparisonTabNew.tsx`, `src/components/ui/Toast.tsx`, `src/features/workflow/DataUploadSection.tsx`.

**Verify.** Existing toast a11y test still calls `toast.error` with one argument. After screenshot of the sample error shows an Upload action. The loading frame shows the skeleton.

## 9. Reduced motion keeps an opacity fade — EV 1.1

**Finding.** `prefers-reduced-motion` sets `animation-duration` and `transition-duration` to 0.01ms on `*`, which removes the opacity feedback the rubric keeps.

**Fix.** Animations stay effectively instant (movement). Transitions become 180ms and only opacity, color, background, border, outline, and shadow. `:active` scale is forced off and opacity drops to 0.85. The run-bar / stepper block no longer sets `transition: none` on the scrim.

**Files.** `src/index.css`.

**Verify.** The reduced-motion block no longer contains `transition-duration: 0.01ms`. A unit read of the CSS asserts `transition-duration: 180ms` inside that query.

## 10. Chart above the slicers, legend outside the plot — EV 0.7–1.4

**Finding.** The time-series panel is the third block, under the form. The legend sits on the lines.

**Fix.** Item 4’s reorder puts the panel above the slicers. `ForecastActualsChart` uses the existing `bottom-horizontal` legend convention and a larger bottom margin so the legend sits under the plot box.

**Files.** `src/features/dashboard/ModelComparisonTabNew.tsx`, `src/components/charts/ForecastActualsChart.tsx`.

**Verify.** Chart tests still see `legendrank: -1` on Actual. After screenshot `compare-plot-1440.png` shows the legend below the lines.

## Also in this pass

**Empty states (EV ~0.6).** `EmptyState` becomes flush-left, a small icon, no y-entrance. Title, description, and the action button props stay so `EmptyState.test.tsx` still passes.

**Reduced transparency (EV ~0.5).** `@media (prefers-reduced-transparency: reduce)` sets `.glass-chrome`, `.glass-data`, and `.glass-modal` to an opaque `--surface` and drops `backdrop-filter`.

**Files.** `src/components/common/EmptyState.tsx`, `src/index.css`.

## Deferred, and why

| Finding | Status | Why |
| --- | --- | --- |
| Gesture physics (Apple §2–6, §9) | Deferred | No drawer drag, swipe-to-dismiss, or slider rubber-band was recorded. The prior stays 0.30. Adding physics without a recorded gesture would invent a behaviour the review did not measure. |
| Worst-case strings (`break-ui` toggle) | Deferred | The skill’s toggle was not run and there is no worst-case fixture. The visible phone clip is the rank table, fixed by the cards. Cards truncate long ids and expose the full id on `title`. |
| Craft / spacing ruler audit | Deferred | The review’s own note is that alignment looks deliberate and there is no concrete spacing defect. |
| Real hardware proof of the mobile floor | Partially fixed | The code gaps are fixed. Chromium emulation cannot prove sticky hover, the 300ms tap delay, rubber-banding, or the software keyboard. |
| A real multi-minute fit | Deferred | The review’s backend was down. Standing up a fit is outside this design pass, and the execute idle state must not be presented as a running fit. |
| Forecast chart scoring | Deferred | `test_results.json` has no forecast rows. The empty forecast state stays honest. |
| Hover gating | Fixed if the built CSS says so | Tailwind v4.1 gates `hover:` with `(hover: hover)`. Confirmed against the production stylesheet after `vite build`, not by rewriting every `hover:` utility. Colour hovers that explain state stay. |

## Verification run

From `react-dashboard/frontend`: `npm ci`, `npm run build`, `npm test`, `npm run test:e2e` (Playwright, its own backend on 8010 and Vite on 5174). Backend pytest only if a backend file changes. This plan does not change the backend.

After frames: `docs/reviews/capture_after.mjs`, Playwright Chromium, 1440×900 and 390×844, written to `docs/reviews/img/after/`.
