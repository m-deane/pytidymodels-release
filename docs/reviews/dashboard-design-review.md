# Dashboard design review

Review of the React dashboard in `react-dashboard/frontend`, against the design skills in [emilkowalski/skills](https://github.com/emilkowalski/skills) (cloned read-only to `/tmp/emilkowalski-skills`, not into this repo). The Apple design skill is the primary rubric. No application code was changed. Nothing was deployed, and the Hugging Face Space was not touched.

Probabilities below are calibrated judgement, not measurements. A posterior of 0.70 means "I would bet 7:3 that a careful reviewer would call this a meet," not that 70% of pixels comply. Credible ranges are wide on purpose where a screenshot or a code read cannot settle the question.

**Expected value of a fix** = `(1 − posterior) × user impact (1–5) / effort`, with effort scored S = 1, M = 2, L = 4. Impact is how often a real analyst hits the problem and how badly it blocks the next decision.

The production build (`npm ci`, then `npm run build` = `tsc -b && vite build`) succeeded. Screenshots were taken from the Vite dev server at `http://127.0.0.1:5173` with Playwright Chromium, viewports 1440×900 and 390×844. The FastAPI backend was not running. CSV upload still parses in the browser. Sample-dataset clicks hit the Vite proxy and return HTTP 500, which is the error state below. Comparison, details, and the time-series plot were hydrated from `react-dashboard/test_results.json` (linear regression and random forest). So the plot had an axis, the last 20% of each series was labelled `test` and each row was given a synthetic monthly date starting 2016-01. Those two fields are not in the source file. Forecast stays empty because that file has no forecast rows.

## Principles used, and only these

Each line is a check that the skill actually states. `write-swift` is not a design skill and was not used. `animate-expo` is React Native; only the shared frequency gate is applied, and only where it restates `animate`. `pick-ui-library`, `prototype`, `ask-sonner`, and `animation-vocabulary` are lookup or construction skills; they are cited only where they state a checkable bar (Sonner defaults, "no animation on a command palette").

### Apple design (`skills/apple-design/SKILL.md`) — primary

1. **Response.** Feedback on pointer-down, not on release. Audit anything on the input path that adds lag. Feedback during a gesture is continuous. (§1)
2. **Direct manipulation.** A drag stays 1:1 with the pointer, including grab offset. (§2)
3. **Interruptibility.** Never lock input during a transition. Animate from the on-screen value. Gesture-driven motion uses springs, not a CSS transition that cannot be grabbed. (§3, §4)
4. **Velocity and momentum.** A release continues at the finger's velocity and projects the landing point. (§5, §6)
5. **Spatial consistency.** Enter and exit on the same path. Menus and popovers originate at the trigger. (§7)
6. **Soft boundaries.** Rubber-band at an edge; do not hard-stop. (§9)
7. **Materials.** Translucent chrome with content scrolling under it. Do not stack a light translucent surface on another. Heavier material for structure, lighter for controls. Dim to focus a modal; do not dim a non-blocking panel. Honour `prefers-reduced-transparency`. (§12, §14)
8. **Reduced motion.** Replace slides and springs with a short opacity cross-fade. Keep colour and opacity that explain state. Do not use a near-zero duration that deletes feedback. (§14)
9. **Type.** Tracking is size-specific (tighten large text, body near 0). Leading is tighter on headings than on body. Hierarchy is weight + size + leading together. Layout scales with the user's text size (`rem`/`em`, not a fixed root). Prefer the system font unless there is a reason. (§15)
10. **Purpose, agency, familiarity, simplicity, craft, delight.** Show the common path first and put advanced options one level down. Things that look the same behave the same. Confirm only destructive actions. Feedback has four kinds: status, completion, warning, error, and validation is inline. Every screen answers where am I, where can I go, what is there, and how do I get out. Proximity implies relationship. Labels name the contents. (§16)
11. **Press details.** Highlight on touch-down, commit on touch-up, about 10px of hit slop, cancel by dragging away. (§10)

### Emil design engineering, animate, review-animations, animation-performance, improve-animations, find-animation-opportunities

These six skills share one bar. The checks used here:

12. **Should it animate.** 100+ times a day, or any keyboard-initiated action (command palette included): no animation. Tens per day: near-imperceptible or nothing. Occasional (modal, toast): standard. Rare: delight is allowed. (`emil-design-eng` "Should this animate at all?"; `animate` §1; `find-animation-opportunities` Gate 1; `animate-expo` §1 restates the same gate for tabs.)
13. **Purpose.** Motion needs a named purpose: feedback, spatial consistency, state indication, preventing a jarring change, explanation, or delight at the rare tier only. (`animate` §2)
14. **Easing and duration.** Enter and exit use ease-out, never ease-in. UI motion stays under 300ms. Press feedback is 100–160ms. Built-in CSS easings are too weak; the skill's curve is `cubic-bezier(0.23, 1, 0.32, 1)`. (`emil-design-eng` "What easing" and "How fast"; `animate` §5; `review-animations` standards 3 and 4)
15. **Press and physical entry.** `:active { transform: scale(0.97) }` on pressable elements. Do not enter from `scale(0)`. Popovers scale from the trigger; modals stay centred. (`emil-design-eng` "Buttons must feel responsive", "Never animate from scale(0)", "Make popovers origin-aware")
16. **Interruptibility and properties.** Rapidly triggered UI uses CSS transitions, not keyframes. Animate `transform` and `opacity` only. `transition: all` is a block. (`review-animations` standards 6 and 7; `animation-performance` hard rules 1 and 4)
17. **Reduced motion and hover.** Reduced motion keeps opacity and colour and drops movement. Hover styles sit behind `@media (hover: hover) and (pointer: fine)`. (`emil-design-eng` Accessibility; `animate` §7; `review-animations` standard 8)
18. **Cohesion.** A professional dashboard stays crisp. Bounce is for drag-to-dismiss and play, not for everyday chrome. (`emil-design-eng` "Cohesion matters"; `review-animations` standard 10)
19. **Do not decorate data.** A chart the user is reading should not move for style. (`find-animation-opportunities` Gate 4; `emil-design-eng` "Spring-based mouse interactions")

### Mobile native (`skills/mobile-native/SKILL.md`)

20. **Platform floor**, shipped together (`Baseline` and `Never Ship`): kill `-webkit-tap-highlight-color` and replace it with `:active`; `100dvh` for the app shell, not `100vh`; inputs at least 16px on a coarse pointer; never `user-scalable=no`; `touch-action: manipulation` on controls; `overscroll-behavior: none` on the root and `contain` on inner scrollers; `viewport-fit=cover` plus `env(safe-area-inset-*)`; `user-select: none` on controls only; a `theme-color` per colour scheme; hover gated by capability, not by width. Emulation does not prove these. The skill says to say which checks are code-only.

### Break UI (`skills/break-ui/SKILL.md`)

21. **Worst-case text and numbers**, from the failure-signature table: `min-width: 0` so text can shrink, `flex-shrink: 0` on trailing actions, `overflow-wrap: anywhere` on emails and URLs, `font-variant-numeric: tabular-nums` on numbers that update, no orphaned placeholder line, empty and single-item states exist. This review did **not** run the skill's worst-case toggle. Findings here are only what the captured frames already show.

`prototype` and `pick-ui-library` were not used to generate variants or to swap libraries. `ask-sonner` applies only as the existing toast behaviour (one toaster, success and error are distinct). The dashboard's toaster is a local `Toast` component, not Sonner; that is noted, not scored as a defect, because the skill is a setup guide for Sonner rather than a requirement to adopt it.

## Executive summary — five highest-EV fixes

1. **Ship the mobile platform floor in two files.** `index.html` has `width=device-width, initial-scale=1.0` and no `viewport-fit=cover`, no per-scheme `theme-color`. `index.css` sets the shell to `min-height: 100vh` (lines 298–302) and `App.tsx` uses `h-screen` (line 311). A repo-wide search finds no `tap-highlight`, `touch-action`, `overscroll-behavior`, `safe-area`, or 16px input rule. Inputs use `text-sm` (`Input.tsx` line 32) on a 14px root, about 13px, which is the iOS zoom trigger in mobile-native §4. **EV ≈ 3.6.** Impact 4, effort S, posterior 0.10 that the floor is already met.
2. **Stop locking type below the user's default, and retire 10px meta text.** `html { font-size: 14px }` (`index.css` line 286) overrides the browser's text-size preference, which Apple §15 forbids unless the layout then scales in `rem` from the user root. It does not: the root is a fixed 14px, and `DataUploadSection.tsx` uses absolute `text-[10px]` for difficulty, row counts, and the saved-dataset filter label (around lines 1221, 1341, 1351). The project's own comment records `--muted` at 4.04:1 on `--surface-2` (`index.css` line 28). That is under the 4.5:1 bar for text this small. I did not recompute contrast with a checker. **EV ≈ 2.6.**
3. **Give every `Button` a press state, and stop using `transition: all`.** `Button.tsx` line 29 sets `transition-all` for 200ms and has no `:active` scale. The same `transition-all` pattern is copied onto raw `<button>`s in the upload, tuning, details, and reports screens. Apple §1 and the emil button rule both require a scale of about 0.97 on press, 100–160ms, on `transform` only. **EV ≈ 2.6.** One component fixes the shared control; the copies are the same edit.
4. **On a phone, the comparison result has to be readable without sideways hunting.** At 390×844 the rank table's metric columns run off the right edge, the control row does not wrap, and the chart sits past a long panel (`compare-390.png`). `MetricsRankingPanel` and the summary table are built as a wide desktop grid. **EV ≈ 2.2.** Impact 5, effort M, posterior 0.12.
5. **One place to set the date and the outcome.** After `mini_ts.csv` loads, the Data page's role summary says date = `date` and outcome = `y` (`data-loaded-1440.png`). The Explore page, same session, shows both as "not set" and offers a second pair of selectors (`exploration-1440.png`). Apple §16.4: things that look the same must behave the same. Two editors that disagree will fit the wrong series. **EV ≈ 2.0.**

The next items, just outside the five, are the model gallery (56 models in one inline grid, `ModelManager.tsx` lines 226–258), the comparison control stack that pushes the chart below the fold (`compare-1440.png` versus `compare-plot-1440.png`), and the command palette animating on a keyboard shortcut (`CommandPalette.tsx` lines 513–516).

## What already meets the bar

These are here so the posteriors below are not a list of complaints.

- The shell answers wayfinding on a desktop: wordmark, `Workflow › Data` breadcrumb, a persistent sidebar with one active treatment (3px accent bar, `aria-current`), and a drawer on a phone (`nav-drawer-390.png`). Labels are specific ("Build & Execute", "Model Comparison"), which is Apple §16's "direct labels" rule.
- Tokens are real and named: spacing, radius, type, z-index, motion, and an Okabe-Ito series palette (`index.css` lines 19–265). Light and dark both exist (`compare-light-1440.png`). Focus rings use `--ring`.
- The build path shows the common path first. Guided rows carry the decision (formula, model chip, walk-forward, Run) and hide the rest behind "Customise" (`build-overview-1440.png`, `build-execute-1440.png`). That is Apple §16.6.
- The recipe library is a search plus a category index plus a one-line status ("Click a step to add it"), and it stays open so adding several steps does not require re-opening (`StepLibraryPalette.tsx` lines 101–118, `recipe-builder-1440.png`).
- Empty dashboard tabs say what is missing and name the next action ("Go to Build & Execute", "Open the workflow builder"). That is Apple's error/status feedback, even though the layout fights the project's own `GuidedEmptyState` contract (see below).
- `MotionConfig reducedMotion="user"` is on the tree (`App.tsx` lines 301–310), and `index.css` lines 523–531 collapse animation under `prefers-reduced-motion`. The collapse is harsher than the skill wants; the preference is not ignored.
- Metric cells have a `.num` tabular-nums hook (`index.css` lines 268–275). Break-ui's numeric-jitter rule is at least anticipated.
- Run is not a surprise. The execute section states the split in a sentence and keeps Run in view (`build-execute-1440.png`). Clear-all is a separate destructive control, which matches agency (confirm only the destructive action). I did not open the confirm dialog.

## Principle table

Prior is the confidence I had **before the screenshot pass**, from the token comments and component contracts (they claim AA contrast, a guided empty state, and reduced-motion support). Where I had already read the implementing lines, the prior is marked *code*. Posterior is after the frames below. Likelihood is how hard those frames and lines separate "meets" from "violates": high means a meet and a violation would not look like this; low means they could.

| Principle | Screen | Prior | Posterior | 90% range | Likelihood | EV | Why the range is this wide |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 13 Mobile floor | Phone, all routes | 0.25 *code* | 0.10 | 0.05–0.20 | High (absence in CSS/HTML) | 3.6 | Hardware still untested; the code gap does not depend on it |
| 9 Type size and tracking | Data, Explore, shell | 0.55 *code* | 0.35 | 0.25–0.50 | High for the 14px root and 10px labels; low for contrast | 2.6 | Contrast figure is the file's own comment, not a recomputed check |
| 1 + 15 Press feedback | All buttons | 0.40 *code* | 0.15 | 0.08–0.25 | High | 2.6 | Did not record a press. The missing `:active` rule is sufficient |
| 20 Phone layout of results | Compare at 390 | 0.35 | 0.12 | 0.05–0.25 | High | 2.2 | Emulation, not a phone. Clipping is already visible |
| 8 One behaviour for one control | Data vs Explore roles | 0.60 | 0.20 | 0.10–0.35 | High | 2.0 | Did not click through a fit to see which value the run uses |
| 5 Simplicity, common path | Model gallery | 0.50 | 0.28 | 0.15–0.40 | Medium | 1.4 | Search and categories exist, so it is a partial meet |
| 5 Simplicity | Compare + plot | 0.45 | 0.30 | 0.18–0.45 | Medium | 0.7 if the fix is a reorder (L); 1.4 if the first screen hides the slicers (M) | Chart does render once scrolled (`compare-plot-1440.png`) |
| 6 Feedback: empty | Dashboard tabs | 0.65 | 0.62 | 0.45–0.75 | Medium | 0.6 | Copy is good; the centred-icon layout violates the local empty-state contract, not Apple |
| 6 Feedback: error | Data, sample load | 0.50 | 0.45 | 0.30–0.60 | Medium | 0.8 | Toast names HTTP 500 and the dataset; it does not say "upload a CSV instead" |
| 6 Feedback: loading | Compare | 0.55 *code* | 0.40 | 0.25–0.55 | Medium | 1.2 | Spinner is honest. Route skeleton exists and this state does not use it |
| 7 Wayfinding | Shell, desktop | 0.70 | 0.78 | 0.65–0.88 | High | — (already a meet) | Phone drawer was opened; deep links were not walked |
| 7 Wayfinding | Compare at 390 | 0.55 | 0.35 | 0.20–0.50 | Medium | (counted in row 4) | Breadcrumb works; the result itself is not reachable |
| 10 Craft, spacing | Build, Data | 0.60 | 0.58 | 0.40–0.72 | Low | 0.4 | Alignment looks deliberate. No spacing audit with a ruler |
| 7 Materials | Header | 0.50 *code* | 0.55 | 0.35–0.70 | Low | 0.5 | Glass tokens exist. No reduced-transparency capture |
| 8 Reduced motion | Global CSS | 0.60 *code* | 0.45 | 0.30–0.60 | Medium | 1.1 | Preference is honoured by deleting motion, which §14 says not to do |
| 12 Keyboard motion | Command palette | 0.40 *code* | 0.20 | 0.10–0.35 | High on the code; low on feel | 1.6 | Did not open the palette in the browser |
| 16 `transition: all` | Button and copies | 0.35 *code* | 0.15 | 0.08–0.25 | High | (counted in row 3) | Same fix as press feedback |
| 14 Easing | Tokens | 0.55 *code* | 0.60 | 0.40–0.75 | Low | 0.4 | `--ease-standard` is a strong ease-out-like curve. Feel was not watched in slow motion |
| 19 Charts stay still | Compare plot, Explore | 0.70 | 0.75 | 0.60–0.85 | Medium | — | No decorative motion on the series. Legend overlap is layout, not motion |
| 5 + 10 Recipe library | Recipe | 0.55 | 0.72 | 0.58–0.84 | Medium | — | Search, categories, and status line are the common path |
| 11 Direct manipulation, springs, rubber-band | Whole app | 0.30 | 0.30 | 0.15–0.50 | **Too thin to move** | — | No drag-to-dismiss was exercised. See gaps |
| 21 Worst-case strings | Tables, names | 0.45 *code* | 0.45 | 0.25–0.65 | **Too thin to move** | — | No long-name fixture. Ellipsis on workflow ids was visible and fine |

## Findings by screen

### Shell and navigation

Desktop 1440, dark, first screen:

![Data upload, empty, 1440](img/data-empty-1440.png)

The header is a translucent bar (`glass-chrome`, `index.css` lines 739–745) over a topographic backdrop, with the section breadcrumb in the middle. That matches Apple §12's "chrome is a material, content scrolls under it" more closely than an opaque green bar would. I did not test `prefers-reduced-transparency`, and there is no such media query in `index.css`. Posterior that materials fully meet §12 and §14 stays 0.55.

Sidebar groups are numbered 01 / 02 / 03 and the active item has one treatment. On a 390px phone the sidebar is a drawer opened from "Open navigation menu", and it lists the same destinations with section labels:

![Phone navigation drawer](img/nav-drawer-390.png)

Wayfinding on the shell is a meet (posterior 0.78). The drawer does not show a safe-area inset, which is expected: `index.html` has no `viewport-fit=cover`, so `env(safe-area-inset-*)` would be 0 even if it were used (mobile-native §7).

### Data upload

Empty state is a real upload target plus an example list (Air Passengers, Walmart, energy, and others) with difficulty and a one-line use case. That is a good empty state: the next action is on the page, not behind a dead end.

Loaded `mini_ts.csv` (40 rows). The role summary is specific: date, outcome `y`, one predictor.

![Data loaded, 1440](img/data-loaded-1440.png)

The same screen at 390px stacks the preview under the upload card. The preview table is usable. The 10px meta line under each example ("144 rows", "beginner") is the type failure from principle 9.

![Data loaded, 390](img/data-loaded-390.png)

### Recipe builder

"+ Add step" opens an inline library (a non-modal dialog, `StepLibraryPalette.tsx` line 102) with search, category counts, and a status line. The pipeline stays on the page. This is the common path Apple §16.6 asks for, and it is better than the model gallery.

![Recipe library, 1440](img/recipe-builder-1440.png)

On a phone the same library is a single column. I did not confirm that the category rail and the step list both remain reachable without a horizontal scroll. That pair (recipe × phone density) did not move much: posterior 0.55, range 0.35–0.70. A 390px shot is `img/recipe-builder-390.png`.

### Model picker

"+ Add model" opens a gallery badge that counts every model and lays them out in a three-column grid (`ModelManager.tsx` lines 226–258). Search and a category select are there. There is no short list for "this file is a monthly univariate series." The analyst scrolls ARIMA, Prophet, boosting, and Bayesian models as peers. Apple §16.6: advanced options belong one level down. The guided build row above the gallery (one model chip, an on/off switch) is the right shape; the gallery throws it away.

![Model gallery, 1440](img/model-picker-1440.png)

At 390px the gallery becomes one column and the Run bar covers the bottom of the list (`img/model-picker-390.png`). Search still works. Posterior 0.28 that this meets simplicity.

**Fix:** in `ModelManager.tsx`, default the gallery to three or four models that match the detected shape (date + one numeric outcome → a small forecasting set), and keep "All models" as the existing category filter. Effort M.

### Workflow / fit

The guided build page is the strongest screen in the app. Formula, model, walk-forward, and Run are visible, with plain sentences ("Walk-forward validation on"). Customise is explicit.

![Build overview, 1440](img/build-overview-1440.png)

![Execute, 1440](img/build-execute-1440.png)

Posterior that this screen meets simplicity and agency: 0.74, range 0.60–0.85. The gap is the duplicate role editor on Explore, not this page.

Phone build (`img/build-390.png`) stacks the same rows. Run remains in a sticky bar. I did not complete a fit; the backend was down, so a running-progress screenshot was not captured. That is an evidence gap for "status feedback during a multi-minute fit."

### Tuning

With no tuned run, the dashboard Tuning tab explains itself and points at the builder:

![Tuning empty, 1440](img/tuning-empty-1440.png)

Inside the builder, the tuning section states "No tuning" and "1 model fit" and hides the method list behind Customise (`img/build-tuning-1440.png`). That is the common path. Posterior 0.70 for the builder tuning section, range 0.55–0.82. The populated tuning explorer (`img/tuning-1440.png`, `img/tuning-390.png`) was captured after hydration; this fixture's history entry has `tuningMethod: 'none'`, so those frames are mostly the empty or near-empty explorer. Do not read them as a tuned-grid review.

### Results / compare

Empty:

![Compare empty, 1440](img/compare-empty-1440.png)

The copy tells the truth and offers one button. The component is `EmptyState` (`components/common/EmptyState.tsx` lines 36–61): a centred icon tile, a heading, a paragraph, and a button, animated with `y: 10` over 300ms. `GuidedEmptyState.tsx` lines 1–6 say an empty state must not be a centred icon, heading, and paragraph. Two empty-state components disagree. Apple would accept the centred one (it answers "what is there" and "how do I proceed"). The defect is familiarity inside the codebase, plus a 300ms entrance on a screen people see often. Impact is low. EV of unifying them is about 0.6 unless it is folded into the loading/error pass below.

Loading, while the results request was held open:

![Compare loading, 1440](img/compare-loading-1440.png)

`ModelComparisonTabNew.tsx` lines 571–585 render a centred spinner and "Loading previous results...". The route-level `SectionSkeleton` (`components/common/SectionSkeleton.tsx`) is a layout-shaped placeholder and is not what this wait uses. Apple §16 wants status feedback; a spinner is status. Emil's perceived-performance note prefers a fast spinner to a blank page. The miss is consistency with the skeleton, not silence. Posterior 0.40.

Populated, first screen, before any scrolling:

![Compare populated, first screen, 1440](img/compare-1440.png)

The first viewport is a form: sub-tabs, nine toggles, six metric chips, a weight slider, a constraint builder, and a variable filter. The rank table and the chart are below. Apple §16.6 again. The table itself is clear: rank, workflow id, RMSE, MAE, R², and the best row marked. Workflow ids truncate with an ellipsis, which is the right break-ui choice for a long id, provided the full id exists somewhere (the tooltip was not checked — thin).

Light palette, same data:

![Compare, light palette, 1440](img/compare-light-1440.png)

Light mode keeps the same structure. I did not measure contrast. Muted slate on white is the risk, and the token comment says `--muted` on white is 4.55:1 (`index.css` line 128), just over 4.5. Posterior that light mode meets contrast: 0.50, range 0.30–0.70. Too close to call without a computed check.

Phone, same result:

![Compare, 390](img/compare-390.png)

The RMSE column is clipped. The chart is not on this screen. This is the highest-impact single frame in the set.

### Plots

Scrolling to "Model Comparison (Time Series)" shows a real Plotly chart. Both series, a legend, a mode bar, export, a residual switch, a chart-type control, and a focus button share one header, and the legend sits on top of the lines.

![Comparison time series, 1440](img/compare-plot-1440.png)

The chart is allowed to be still (principle 19, meet). The failure is hierarchy and craft: the plot is the reason this tab exists, and it is the third panel, under a header that wraps into a toolbar. Legend-over-line is a Plotly default until the layout sets `legend` outside the plot. I did not confirm the Plotly config, so the overlap posterior is 0.70 that it is the default, range 0.45–0.85.

Explore draws a histogram and a line chart under the role form. Same pattern: the plot is not first, and the role form above it disagrees with Data.

![Explore, 1440](img/exploration-1440.png)

Forecast with this fixture:

![Forecast empty, 1440](img/forecast-empty-1440.png)

Honest empty copy. No fabricated forecast. Posterior 0.70 that the empty forecast state meets feedback. A fixture with forecast rows would be required before scoring the forecast chart.

### Error

Clicking Air Passengers while the backend is down:

![Sample dataset error toast, 1440](img/data-sample-error-1440.png)

The toast is specific: title, dataset name, HTTP 500. It does not say what to do next, but the upload control is still on screen, so the user is not trapped (Apple wayfinding). A bad file type produces a second toast (`img/data-badfile-error-1440.png`). Two error styles, both toasts, both specific. Posterior 0.45. The gap is a recovery action on the toast, which `ask-sonner` supports via `action` but this local toaster may not. I did not read the toast action API. Thin on "can the toast host a button."

### Phone, cross-cutting

Code checks for the mobile-native floor, all absent unless noted:

| Check | Skill | Where I looked | Result |
| --- | --- | --- | --- |
| Tap highlight removed, `:active` added | mobile-native §2 and §5 | `index.css`, `Button.tsx` | No tap-highlight rule. No button `:active` except a slider thumb (`index.css` line 937) |
| App shell `100dvh` | §3 | `index.css` 298, `App.tsx` 311 | `100vh` / `h-screen`. The wizard dialog does use `100dvh` (`GettingStartedWizard.tsx` line 210), so the unit is known |
| Inputs ≥ 16px on coarse pointers | §4 | `Input.tsx` line 32, `html` font-size 14px | About 13px. No `maximum-scale=1`, which is correct |
| `touch-action: manipulation` | §5 | repo `*.css` / `*.tsx` | Not set |
| `overscroll-behavior` | §6 | same | Not set |
| Safe area | §7 | `index.html` | No `viewport-fit=cover` |
| `user-select: none` on controls only | §8 | not searched exhaustively | Not confirmed. Do not add it to `body` |
| `theme-color` per scheme | §10 | `index.html` | Missing |
| Hover gated | §1 | many `hover:` utilities | Tailwind v4 gates `hover:` when configured; I did not verify the generated CSS. **Thin** |

Emulation cannot prove sticky hover, the 300ms tap delay, rubber-banding, or the keyboard (mobile-native §11). Those stay open.

## Prioritised fix plan

Ranked by EV. Each fix is a file, not a redesign programme.

| # | EV | Fix | Where |
| --- | --- | --- | --- |
| 1 | 3.6 | Add the mobile-native baseline: `viewport-fit=cover`, two `theme-color` metas, `100dvh` on the shell, `overscroll-behavior`, transparent tap highlight, `touch-action: manipulation` and `user-select: none` on `button` / `[role=button]`, and 16px inputs under `(pointer: coarse)`. Do not set `user-scalable=no`. | `react-dashboard/frontend/index.html`, `src/index.css`, `src/App.tsx` (`h-screen`), `src/components/ui/Input.tsx` |
| 2 | 2.6 | Let the root font size follow the user (drop `html { font-size: 14px }`, or set it only as a floor the user can override). Replace `text-[10px]` meta with `--text-xs` (12px at a 16px root, still small, but not 10px). Recompute `--muted` on `--surface-2`; the comment's 4.04:1 fails AA for small text. | `src/index.css` lines 28 and 286; `src/features/workflow/DataUploadSection.tsx` (the `text-[10px]` labels) |
| 3 | 2.6 | On `Button`, replace `transition-all` with `transition: transform 160ms cubic-bezier(0.23, 1, 0.32, 1)` and add `:active { transform: scale(0.97) }`. Gate any hover scale behind `(hover: hover) and (pointer: fine)`. Then remove the copied `transition-all` strings on raw buttons. Keep reduced motion as an opacity change, not a scale. | `src/components/ui/Button.tsx` line 29; copies in `DataUploadSection.tsx` line 1162, `TuningExplorer.tsx`, `ModelDetailsTab.tsx`, `ReportsTab.tsx` |
| 4 | 2.2 | At widths below 768px, stack the rank table as one card per model (name, then RMSE, MAE, R²) instead of a wide grid, and put the time-series panel above the slicer form. | `src/components/dashboard/MetricsRankingPanel.tsx`; `src/features/dashboard/ModelComparisonTabNew.tsx` around the `MetricsRankingPanel` (line 727) and the time-series `CollapsiblePanel` (line 759) |
| 5 | 2.0 | Delete the second column-role editor, or make Explore read and write the same `dataConfig` fields the Data page shows, and hide the selectors when roles are already set. | `src/features/workflow/DataUploadSection.tsx` and `src/features/dashboard/DataExplorationTab.tsx` |
| 6 | 1.6 | Remove the open/close motion on the command palette. Keyboard-invoked UI gets no animation (`animate` §1, `find-animation-opportunities` Gate 1). Keep the scrim if it is opacity-only and under 150ms, or drop it too. | `src/components/ui/CommandPalette.tsx` lines 507–516 |
| 7 | 1.4 | Default the model gallery to a short recommended set; leave "All categories" as the way to see the full catalog. | `src/features/workflow/builder/ModelManager.tsx` lines 226–258 |
| 8 | 1.2 | Use `SectionSkeleton` (or the comparison section's real header) for the hydration wait, instead of a second centred spinner. Point the sample-dataset error toast at Upload. | `ModelComparisonTabNew.tsx` lines 571–585; `DataUploadSection.tsx` `handleSampleDataset` error toast around line 681 |
| 9 | 1.1 | Under `prefers-reduced-motion`, keep a 150–200ms opacity cross-fade and drop transforms. The current rule sets `animation-duration` and `transition-duration` to 0.01ms on `*` (`index.css` lines 523–531), which removes the feedback §14 says to keep. | `src/index.css` |
| 10 | 0.7–1.4 | Move the time-series panel above the metric slicers, and set the Plotly legend outside the plot box. | `ModelComparisonTabNew.tsx` line 759; the chart component it renders (`ForecastActualsChart`) |

Items 1–3 are small, global, and do not require a visual redesign. Items 4 and 5 are the ones a user on a phone, or a user who trusts the Explore selectors, will actually hit.

## Open questions and evidence gaps

These pairs were not updated, or were updated only partway. The extra evidence that would settle each one:

- **Gesture physics (Apple §2–6, §9).** No drawer drag, no swipe-to-dismiss, no slider rubber-band was recorded. A slow-motion capture of the mobile drawer and of a range input would settle interruptibility and rubber-banding. Until then the prior stands at 0.30.
- **Hover gating in the built CSS.** Tailwind v4 may already emit `(hover: hover)`. Inspect the built stylesheet for an ungated `:hover` that changes transform. I did not.
- **Contrast, computed.** The 4.04:1 and 4.55:1 figures are comments in `index.css`, not a measurement on the screenshots. An axe run, or a contrast check of `--muted` on `--surface-2` and of emerald text on the glass header, would move the type posterior out of the 0.25–0.50 band.
- **Real hardware.** Sticky hover, tap highlight, input zoom, safe areas, and the software keyboard do not reproduce in this Chromium emulation (mobile-native §11). The code gaps above do not need a phone. Calling the floor "fixed" would.
- **Reduced motion and reduced transparency, live.** Flip `prefers-reduced-motion` and `prefers-reduced-transparency` and re-shot the drawer, the page transition, and the glass header.
- **Worst-case data (break-ui).** No long workflow name, no 1,000-row preview, no missing optional field, no non-Latin text. The skill's toggle was not built (this review does not change the app). A `?data=worst` pass would settle truncation, pluralisation, and tabular numbers.
- **A real fit.** Progress, failure, and cancel during `Run` were not captured. The execute section's idle state is not the running state. A backend plus one short fit would settle status feedback (Apple's four kinds) for the run itself.
- **Forecast and tuning charts.** This fixture has no forecast rows and `tuningMethod: 'none'`. `img/forecast-1440.png` and `img/tuning-1440.png` are empty-state evidence only.
- **Command palette, visually.** The no-animation finding is from source. I did not press the shortcut.
- **Legend overlap.** Confirm whether `ForecastActualsChart` sets `legend.y` or leaves Plotly's default. One layout object settles it.
- **Which role value a run would use** when Data and Explore disagree. I did not click Run.
- **Hugging Face Space.** Not opened, on purpose. If the Space is behind this commit, the frames above are the source tree, not production.

## Screenshot index

Viewport frames cited above live in `docs/reviews/img/`. Full-page companions (`*-full.png`) are in the same folder for the long Data, Build, recipe, model, Explore, and Compare pages. Other route frames, not all cited: details, leaderboard, what-if, reconcile, and reports, empty and hydrated, at 1440 and (for details, forecast, tuning, compare) at 390.

Fixture note, repeated so a later reader does not treat the chart as a production run: outputs, coefficients, and stats are from `react-dashboard/test_results.json`; dates and the test split were added for the review.
