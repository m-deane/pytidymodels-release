# Shell and chrome — findings and redesign

Target: Apple iPad 12.9 Safari, portrait (~1024×1366) and landscape (~1366×1024), light (`data-theme="light"`) and dark (`data-theme` absent). Tokens, springs, and breakpoints are defined in `00-design-system.md`. This file is the per-surface inventory.

Bar: apple-design (WWDC fluid interfaces). Gaps called out on every gesture surface: fixed duration, no drag, no velocity handoff, icon-rail hit targets, `md`/`lg` not orientation-aware.

Accessibility (safe area, 44px targets, reduced motion, contrast) is specified as the recommended behaviour. It does not gate this package.

## Inventory

| Surface | Source | Finding (short) | Priority |
| --- | --- | --- | --- |
| Header | `components/layout/Header.tsx` | Sticky glass strip, not floating scroll-under chrome; hamburger under 44px; `lg` shows portrait-crowding tools | P0 |
| Sidebar expanded | `components/layout/Sidebar.tsx` | Same glass as the header; labels tied to `lg` (1024px cliff); rows shorter than 44px | P0 |
| Sidebar collapsed | same | 64px rail is the `md` default and the `lg` collapse; icon-only targets | P0 |
| Mobile nav drawer | `App.tsx` `AnimatePresence` block | Fixed 0.25s ease, no drag, no velocity, no rubber-band; close control `p-2` | P0 |
| Skip link | `App.tsx` + `.skip-link` in `index.css` | Works; animates `top` (layout); solid primary is correct for focus | P2 |
| Toast region | `components/ui/Toast.tsx`, mounted top-right in `App.tsx` | 10% tint on blur, fixed 0.2s, no swipe, collides with header actions in portrait | P1 |
| ContourBackdrop | `components/ContourBackdrop.tsx` | Static, token-driven, reduced-motion safe. Keep. Do not add motion. | P2 |
| PlateEyebrow | `motion/PlateEyebrow.tsx` | Tracking 0.18em; `forecast` and `featureSelection` render nothing | P1 |
| Page title | `App.tsx` `#page-title` | Space Grotesk display face; band is fine; actions wrap late | P0 |
| Global filter drawer | `components/dashboard/GlobalFilterBar.tsx` | Spring without drag or velocity; scrim on a parallel tool; close `p-1`; opaque panel | P0 |
| ConfigurationPanel | `components/ui/ConfigurationPanel.tsx` | Opaque centered dialog, no spring, no origin, legacy aliases | P1 |
| GettingStartedWizard | `components/ui/GettingStartedWizard.tsx` | Fixed 0.3s scale/y; 500ms open delay; step slides on `x` | P1 |
| KeyboardShortcutsPanel | `components/ui/KeyboardShortcutsPanel.tsx` | Same scripted scale/y; no spring; opaque | P1 |
| Clear-all modal | `App.tsx` + `components/ui/Modal.tsx` | Destructive confirm is correct; motion is 0.2s scale; origin is center | P1 |
| SectionSkeleton | `components/common/SectionSkeleton.tsx` | Shimmer loop; fixed `min-h-[400px]`; shapes ignore orientation | P2 |

`TabNav.tsx` is not a shell surface. It consumes `.glass-chrome`. Leave its layout to the tab specs. When `.glass-chrome` becomes an alias of `.material-chrome`, those pills stay legible.

## Header

**Now.** `header.sticky.top-0.z-sticky.glass-chrome.bezel`, height `h-14` (56px), horizontal padding `--space-4`. Leading: hamburger `md:hidden`, `p-2`, Menu icon `h-5 w-5` (hit box about 36×36). Wordmark tile 32px with a hexagon, then `StaggeredHeading` “Tidymodels Studio” (`hidden sm:inline`, `.aurora-text`). Center: breadcrumb `Section › Tab` from `locationToBreadcrumb`, muted section + semibold current. Trailing cluster: as-of pill `hidden sm`, progress pill `hidden lg` (spinner, 96px bar, percent; opacity 0.2s), onboarding meter `hidden lg` `w-32`, Spatial Hub link `hidden sm` with label `hidden lg`, `HelpButton`, `PaletteMenu`. Press feedback exists globally (`button:active` scale 0.97). Focus rings use `--ring`.

**Vs apple-design.** The bar does not float: `<main>` scrolls beside it, so contour and content never pass underneath. Separation is a 1px glass border plus `.bezel`, not a scroll-edge mask. Glass weight matches the sidebar. Several targets are under 44px. At portrait 1024 the `lg` tools (progress track, onboarding meter, “Spatial Hub” label) compete with the breadcrumb. Breadcrumb repeats the page title. That repetition is allowed if the bar stays a wayfinding strip and the title stays the display line. Aurora on the wordmark is the one sanctioned gradient.

**Redesign.**

- Class `.material-chrome`, height `var(--chrome-header)` (52px), padding inline `--space-4`, safe-area aware if the bar is `fixed`.
- Remove border-bottom and `.bezel`. Add `.scroll-edge` driven by main scroll (design system §3).
- Hamburger: `min-width` and `min-height` `var(--hit-min)`, icon `--icon-md`, visible only in `ipad-compact`. `aria-*` wiring stays (`aria-haspopup="dialog"`, `aria-expanded`, `aria-controls="mobile-nav-drawer"`).
- Wordmark: keep Space Grotesk, aurora, and the GSAP stagger. Hide the words under 600px width; the 32px mark remains. Do not run the stagger on every theme toggle.
- Breadcrumb: `--font-sans`, `--text-sm`, `--vibrancy-secondary` for the section, `--vibrancy-primary` weight 600 for the current crumb. Truncate the current crumb, never the section.
- Portrait: trailing cluster is Palette, Help, and icon-only Spatial Hub. Progress is a 44px status chip (percent only) while a run is active. Onboarding meter hidden. As-of pill moves into the title row’s second line if it does not fit.
- Landscape: full cluster on one row, progress track included, onboarding meter included, Spatial Hub labeled.
- Progress width animation may stay a transform/width tween (it is status, not a gesture). Opacity uses `spring.snappy` or a 180ms fade. Reduced motion: no spinner rotation beyond the existing CSS collapse; show the percent.
- Chips (as-of, progress track) are `.material-chip` (solid `--surface-2`), never another blur layer.
- Theme: `PaletteMenu` unchanged in behaviour. Dark and light materials come from the tokens.

**Light / dark.** Same layout. Dark chrome mix and light chrome mix from `--material-chrome-bg`. Wordmark stops already switch in `index.css`. Do not paint `--header-bg`.

## Sidebar — expanded

**Now.** `nav` with `.glass-chrome.vernier-rail`. Width `lg:w-[220px]` when labels show, otherwise `w-16`. Group eyebrows `hidden lg:block`, `.engraved`, serial `01 — Workflow` … `04 — Feature Selection`. Rows: `py-[var(--space-2)]`, icon `h-5 w-5`, label `lg:inline hidden` plus a duplicate `.sr-only`. Active: `--surface-2` fill, `--accent-text`, 3px `--primary` bar, and a framer needle `layoutId="nav-needle"` with `{ stiffness: 480, damping: 40 }`. Collapse control is `hidden lg:block` with a top border.

**Vs apple-design.** Needle spring and spatial travel are the part that already matches. Material does not: the rail is the same thin glass as the header, so hierarchy collapses. Labels depend on a width breakpoint, so portrait is one pixel from an icon rail. Row height is about 36px. Group rules when collapsed are extra 1px borders. `.engraved` catch-light is costume; the group name itself is useful wayfinding and stays.

**Redesign.**

- `.material-sidebar` (thicker than the header). Keep `.vernier-rail` at the trailing edge.
- Portrait width `var(--chrome-rail-portrait)` (200px). Landscape `var(--chrome-rail-landscape)` (240px). Labels always visible in both, including group eyebrows. Remove `hidden lg:block` / `lg:inline hidden` from this component.
- Each row: `min-height: var(--hit-min)`, padding inline `--space-3`, radius `--radius-control`, label `--font-sans` `--text-sm` weight 500. Gap between rows `--space-1`.
- Active treatment stays one signal: fill `--surface-2` + accent text + 3px bar + needle. Needle keeps `spring.snappy` (the current 480/40 is close; snap it to the named preset so there is a single table). `layoutId` stays `nav-needle` on the rail and `nav-needle-drawer` in the drawer so the two trees do not share one layout id (already the case).
- Collapse control: landscape only, hit box 44px, label “Collapse” when expanded. Portrait has no collapse; the 200px rail is the compact labeled form.
- Hover and press: existing colour transition plus global `:active` scale. Do not add a bounce.

Fourteen destinations stay in the four groups already in `NAV_GROUPS` (Data, Build & Execute, Explore, nine dashboard tabs, Feature Selection). Do not rename them here.

## Sidebar — collapsed

**Now.** `collapsed` state is honoured only as width `w-16` when `showLabels` is false. Below `lg`, the rail is icon-only even when `collapsed` is false, because labels are `hidden` until `lg`. Tooltips use the native `title`. `.sr-only` repeats the name. The collapse button centers its icon.

**Vs apple-design.** A 64px rail with a 20px glyph and ~8px vertical padding fails the 44px recommendation and is the wrong default for a 12.9 portrait canvas that has room for words. Icon-only is a density choice for a pointer, not for a finger on the primary map of the product.

**Redesign.** Collapsed means landscape + explicit toggle only.

- Width `var(--chrome-rail-compact)` (72px).
- Every row is a 44×44 hit box, centered, radius `--radius-control`. The extra 28px is padding, not a wider glyph.
- No visible label. `aria-label` is the item name (replace the `title` + visually hidden duplicate with one accessible name).
- Needle and 3px bar remain.
- Expanding uses `spring.ui` on width. Interruptible: grabbing is not required; a second tap retargets the width spring from the current width.
- Portrait never enters this state. `ipad-compact` uses the drawer instead of a persistent icon rail.

## Mobile nav drawer

**Now.** Rendered when `drawerOpen`, `md:hidden`. Scrim `bg-black/40`, opacity 0.2s. Panel `x: -100% → 0`, `duration: 0.25`, `ease: [0.2, 0, 0, 1]`, exits to `-100%` (spatial path — keep). `role="dialog"` `aria-modal="true"`, focus trap via `useDialogA11y`. Close button `absolute right-2 top-2`, `p-2`, X `h-5`. Inner `Sidebar` with `drawer`, `collapsed={false}`, `onNavigated` closes. Width class on the sidebar is `w-[260px]`. Safe-area padding on the panel (`pt` / `pb` / `pl`). No pointer drag.

**Vs apple-design.** Spatial consistency is good. Interruptibility, 1:1 tracking, velocity handoff, projection, and rubber-band are absent. The ease is the shared `MOTION.ease.framer` curve, so a second tap during the 250ms cannot grab the sheet. Close control is under 44px. Group labels inside the drawer are `hidden lg:block`, so the open drawer is a flat list.

**Redesign.**

- Width `var(--chrome-drawer)`. Material `.material-sheet`. Scrim `--scrim-drawer` (modal).
- Tap on the hamburger: animate with `spring.sheetSettle` (critically damped). No bounce.
- Drag from the leading edge or on the sheet: 1:1, rubber-band past 0 and past the open width, release velocity into `spring.sheet`, project to open or closed (design system §4).
- Mid-flight grab reads the current `x`.
- Close control: 44×44, trailing top, inside the safe area.
- Show group eyebrows. Navigating still calls `onNavigated`.
- Reduced motion: fade the scrim and show the panel in place (no `x`).
- Full-screen 12.9 does not mount this. `ipad-compact` does.

## Skip link

**Now.** First focusable in the shell. `.skip-link` is offscreen (`top: -100%`) and slides `top` to 0 on `:focus` over `--motion-base`. Background `--primary`, text `--on-primary`, padding `--space-3` `--space-6`, radius bottom `--radius-lg`, `z-index: var(--z-tooltip)`. Target `#main-content`.

**Vs apple-design.** A solid, obvious focus chip is the right call (vibrancy on blur would be weaker for a skip link). Animating `top` is a layout property; it is not a gesture. Safe area is inherited from `#root` padding, which is correct today.

**Redesign.** Keep the solid primary chip and the destination. Drive the reveal with `transform: translateY` instead of `top`, or show it instantly on focus. Pin `top: env(safe-area-inset-top)` when focused so a future removal of root padding cannot tuck it under the status bar. Hit padding already clears 44px of height. No spring. Light and dark both use `--primary` / `--on-primary` (those pairs already switch).

## Toast region

**Now.** `ToastContainer position="top-right"` in `App.tsx`. Fixed, `z-index: var(--z-toast)` (above modals), `max-w-sm`, `top-4 right-4`, no safe-area inset of its own. Each item: `duration: 0.2`, `y: -20`, `scale: 0.95`. Background is `color-mix` of the status colour at 10% plus a 30% border and `backdrop-blur-sm`. Dismiss is `p-1` and an `h-4` icon. Hover/focus pauses the timer. Errors are `role="alert"`.

**Vs apple-design.** The 10% wash is a light translucent layer. On the contour field, and whenever it overlaps the glass header, type contrast and material weight both fail. Motion is scripted. There is no swipe. Portrait top-right covers Import / Export / Clear all. Stacking above modals is intentional and stays (a toast during clear-all must be visible).

**Redesign.**

- Surface `.material-toast`. Status colour lives on the icon and a 3px leading bar on a solid mix (`color-mix(in srgb, var(--success) 18%, var(--material-toast-bg))`), not as the whole background.
- Portrait: top-center, `top: calc(var(--chrome-header) + env(safe-area-inset-top) + var(--space-3))`. Landscape: top-trailing, `right: calc(env(safe-area-inset-right) + var(--space-4))`, same top offset, so the bar does not clip it.
- Enter/exit: `spring.ui` on `y` and opacity. Under reduced motion, opacity only.
- Swipe up to dismiss (P1): 1:1 drag, velocity into the exit spring, rubber-band a few pixels downward. Dismiss control grows to 44×44.
- Pause-on-focus behaviour stays. Sticky errors stay.
- Do not dim the page.

## ContourBackdrop

**Now.** Fixed, `z-index: 0`, `pointer-events: none`, `aria-hidden`. Static SVG contours from a deterministic field, masked radially. Colours are `--contour-line`, `--contour-major`, `--contour-opacity`, `--contour-major-opacity`, `--scene-glow`, `--bench-bg-from`, `--bench-bg-to`. Dark “Gunmetal” and light “Laboratory Bone” are already separate. No animation. `App.tsx` comment states the shell is transparent so the field shows in gaps.

**Vs apple-design.** Purpose and Delight: decoration must not compete with content. A static, low-opacity field meets that. Reduced motion is satisfied because nothing moves. It is not a substitute for scroll-under chrome. Do not put a second animated scene behind glass.

**Redesign.** No new motion, no WebGL, no sweep on this layer. Keep both theme token blocks. When `.material-sidebar` and `.material-chrome` are stronger, the field remains visible only in the gaps and through the header blur, which is the intended depth. Modal scrims dim it. Implementation check: contrast of `--on-surface` on the header blur over the brightest contour cluster still holds in both themes; if the light header (0.72 white) goes gray-on-mint, raise light `--material-chrome-bg` alpha toward 0.80 before lowering the field. Do not lower the field below the current opacities as the first fix.

`CalibrationSweep` is a sibling behaviour on the tab panel, not this backdrop. It already keys off `contentKey`, runs 0.36s, and relies on `MotionConfig` to skip the transform under reduced motion, ending at `opacity: 0`. Keep it out of the backdrop. If a reduced-motion snap leaves the gradient visible, add an explicit `@media (prefers-reduced-motion: reduce)` rule that sets the sweep to `opacity: 0`. It must never compete with the title or a chart.

## PlateEyebrow and page title

**Now.** Title row in `App.tsx`: `PlateEyebrow` then `h1#page-title`. The h1 is Space Grotesk (`--font-display`), weight 700, `tracking-tight`, `clamp(1.625rem … 2rem)`, `leading-[1.05]`, colour `--on-surface`. The eyebrow is `aria-hidden`, `--text-xs`, weight 600, `uppercase`, `tracking-[0.18em]`, colour `--muted`, opacity 0→1 in 0.25s. Kickers exist for data, build, exploration, details, comparison, leaderboard, tuning, whatif, reconcile, reports, signals. **`forecast` and `featureSelection` are missing**, so those routes render no kicker while the h1 still shows the breadcrumb label (`Forecast`, `Feature Selection`). Actions sit in the same flex row: on dashboard, Filters, Import, Export, and conditional Clear All Runs; on workflow, `ConfigurationButton`.

**Vs apple-design.** Display tracking should tighten slightly, not use a custom face, and the eyebrow’s 0.18em tracking is too open for `--text-xs`. `--muted` on a page that will scroll under a blur header is the wrong vibrancy step. The title is the wayfinding answer “where am I”; the eyebrow is a quiet area label. Duplicating the breadcrumb is acceptable. The action cluster is the shell’s page toolbar and must not cover the title in portrait.

**Redesign.**

- Eyebrow: `letter-spacing: var(--track-eyebrow)` (0.06em), colour `--vibrancy-secondary`, `--font-sans`. Opacity fade may stay (reduced motion already allows opacity). Add kickers:
  - `forecast: 'DASHBOARD / FORECAST'`
  - `featureSelection: 'FEATURE SELECTION'`
- Title: `--font-sans`, weight 600, `--track-display`, `--leading-display`, colour `--on-surface`. Portrait max `1.875rem`. Landscape max `2.125rem`. Drop the `#page-title` display-font override in `index.css`.
- Layout, portrait: title block on the first line, full width; actions on a second line, horizontal scroll if needed, each button min height 44px. Landscape: one row, title truncates, actions do not wrap.
- `mb` stays `--space-3` so the band does not open a gap above the first sticky stepper on Build.
- Do not put a bezel or a plate number back on the eyebrow.

## Global filter drawer

**Now.** `GlobalFilterToggle` is a small button (Filters + optional count badge) in the dashboard title row, hidden when there is no active result. `GlobalFilterDrawer`: scrim `bg-black/30` 0.2s; panel from the right, `spring damping: 25, stiffness: 300`, `w-80`, full height, opaque `--bg-primary`, 1px leading border, header `--bg-secondary` with a 1px rule. Close is `p-1`. Body is models, date range, metric, group. `useDialogA11y` traps focus. `aria-modal="true"`.

**Vs apple-design.** Calling a filter tray a modal (scrim + `aria-modal`) blocks the chart the filters describe. Apple’s parallel panels stay translucent and offset without a scrim. The spring is not wired to a finger: no drag, no release velocity, ratio about 0.72 so it bounces even on a tap. Close target is the smallest in the shell. Material is an opaque slab, heavier than a sheet and visually disconnected from `.material-sidebar`. `w-80` (320px) on a 1024px portrait covers a third of the chart if it stays a side drawer.

**Redesign.**

- Landscape: trailing sheet, width `var(--chrome-filter)` capped at 360px, `.material-sheet`, **no scrim**. The chart remains visible and scrollable. `aria-modal="false"`. Escape, the close control, a second tap on Filters, and a drag past the dismiss threshold all close. Focus moves to the sheet but is not trapped so hard that the chart’s primary controls die; keep Escape and restore-focus from `useDialogA11y`, and allow the main landmark to stay readable.
- Portrait: bottom sheet, height `min(70dvh, 640px)`, top radius `--radius-sheet`, same material, a drag handle 44px tall. The chart stays above the sheet. This avoids a side drawer eating the only column.
- Tap open: `spring.sheetSettle`. Drag release: `spring.sheet` + velocity + projection to open or closed. Rubber-band past the open offset.
- Close control 44×44. Header title “Filters”, `--font-sans` weight 600. Reset stays a text button with a 44px hit box.
- Chips and fields inside the sheet use solid `--surface` on the sheet, not a second glass (no light-on-light stack).
- Badge count on the toggle stays.

## ConfigurationPanel

**Now.** Opened from `ConfigurationButton` on workflow routes. Centered `max-w-2xl` dialog, opaque `--bg-secondary`, `border-primary`, `shadow-2xl`, `rounded-xl`. Scrim `bg-black/60 backdrop-blur-sm` at `--z-modal`. Tabs Export / Import / Templates are a 1px-underline row (`px-4 py-3`). No framer transition on the panel (it appears). Close is `p-2` with `w-5` icon. Copy uses legacy `--text-*` / `--bg-*` aliases, which is fine functionally.

**Vs apple-design.** A configuration import is a modal task: scrim is correct. Missing pieces are material (use `.material-modal`, not a flat slab), origin (it should grow from the Config control), and an interruptible settle (`spring.ui`, no bounce — there is no flick). The tab row is a control, not the page-tab transition; it still should not be a fixed-duration slide if steps animate. Close target is about 36px.

**Redesign.**

- Scrim `--scrim`. Panel `.material-modal`, radius `--radius-sheet`, `max-width: 640px`, max height `calc(100dvh - env(safe-area-inset-top) - env(safe-area-inset-bottom) - 48px)`, internal scroll.
- Present from the Config button: `transform-origin` at the button’s center, scale `0.96 → 1` and blur `0 → 24px` with `spring.ui`. Reduced motion: opacity only.
- No drag-to-dismiss. This dialog edits or replaces a workflow file; dismiss is Close, scrim click, or Escape (existing).
- Tab strip: min height 44px, labels always visible (portrait included). Active tab uses `--accent-text` and a 2px underline. Switching tabs cross-fades the pane (opacity, `spring.snappy`); no horizontal slide.
- Primary actions full width on portrait, inline on landscape.
- Light and dark: material tokens only. Do not introduce a new accent for the settings glyph; `--info` on a solid `--surface-2` tile is enough, or switch that tile to `--surface-2` and the icon to `--accent-text` so the shell does not grow a second brand colour. Prefer `--accent-text`.

## GettingStartedWizard

**Now.** First visit: `App.tsx` waits 500ms, then `openWizard()`. Centered `max-w-2xl`, `max-h: calc(100dvh - 2rem)`, opaque `--bg-secondary`. Scrim `bg-black/60` with blur. Panel motion `opacity, scale 0.95, y: 20` over `duration: 0.3`. Progress bar width `duration: 0.3`. Step body `opacity, x: 20` over `0.2s`. Close `p-2`.

**Vs apple-design.** The 500ms delay is artificial latency on the first thing a new user sees. Step motion is a scripted slide, not interruptible, and a horizontal `x` on a paged flow fights the “same path in and out” rule if Back does not mirror it. Scale-from-center is not anchored to Help. A first-run wizard is a modal task, so a scrim is right. Bounce is wrong.

**Redesign.**

- Open on the first frame after the shell has painted. Delete the 500ms `setTimeout` unless a measurement shows a layout jump; if it does, wait on `requestAnimationFrame` twice, not a fixed half-second.
- Same `.material-modal` + `--scrim` treatment as Configuration. Origin is the Help control when reopened; on the automatic first run, origin is center and `spring.ui` (still no bounce).
- Steps: opacity cross-fade only. Forward and Back use the same fade. Progress meter may tween width; reduced motion snaps the width.
- Portrait: the card is `width: min(560px, 100% - 32px)` and the footer actions are a column of 44px buttons. Landscape: footer is a row.
- Drag-to-dismiss is off. Skip and close stay explicit (agency: the user can leave; the product does not flick the tutorial away).

## KeyboardShortcutsPanel

**Now.** Toggled by `?` outside fields. Scrim `bg-black/60 backdrop-blur-sm`. Panel `max-w-md`, `scale 0.95`, `y: 20`, no explicit duration (framer default). Opaque `--bg-secondary`. Rows are `--bg-tertiary` with a mono `kbd`. Footer hints `?`. Close `p-2`. `useDialogA11y` provides Escape, trap, restore.

**Vs apple-design.** Help is a modal task. Motion is still a scripted pop, not a spring from the current value, and it is not anchored. `kbd` on `--font-mono` is the right instrument choice. The list is short enough for one column in both orientations.

**Redesign.**

- `.material-modal`, `--scrim`, radius `--radius-sheet`, `spring.ui`, origin center (the shortcut has no on-screen button). Reduced motion: opacity.
- Close control 44×44.
- Category labels use `--track-eyebrow` and `--vibrancy-secondary`. Shortcut rows are solid `--surface-2` (the panel is already a thick material; do not glass the rows).
- `kbd` keeps `--font-mono` and gains a minimum height of 28px inside a row whose hit height is at least 44px if the row is ever a control. Today rows are not buttons; leave them as text.
- Portrait and landscape share one column, `max-width: 420px`. No drag-to-dismiss, so a downward flick does not close a reference the user just opened. Scrim click still closes.

## Clear-all modal

**Now.** Dashboard title button “Clear All Runs (n)” opens `Modal` `size="sm"`. `Modal` scrim is `bg-black/60` with blur; panel `scale 0.95` over `0.2s`, opaque `--bg-secondary`, `rounded-lg`, header and footer 1px rules. Title “Clear All Runs”. Body states the result and history counts. Footer: Cancel (outline) and Clear All (danger). Confirm calls `clearResults`, `clearWorkflowHistory`, closes, and toasts success. There is a second clear-all inside the workflow builder; that one is a builder-surface concern and is not respecified here. The shell modal is the dashboard one in `App.tsx`.

**Vs apple-design.** A confirmation for an irreversible delete is the correct use of a dialog (agency / forgiveness). It should not bounce, and it should not be the easiest thing to flick away. The motion is a generic scale. The danger button is the right emphasis. Origin is the center of the viewport rather than the Clear button.

**Redesign.**

- Keep the copy and the two actions. Destructive remains the trailing (landscape) or bottom (portrait) button, label “Clear All”, variant danger, using `--destructive` / `--on-destructive`.
- `.material-modal`, `--scrim`, `spring.ui`, `transform-origin` at the Clear All Runs button. Reduced motion: opacity.
- No drag-to-dismiss. Cancel, scrim, and Escape abort. Only the danger button commits.
- Portrait: stack the buttons full width, 44px tall, danger last. Landscape: inline, danger trailing, both at least 44px tall.
- After commit, the existing success toast uses the new toast spec so it is readable above the closing scrim (`--z-toast` stays above `--z-modal`).

## SectionSkeleton

**Now.** One Suspense fallback for every lazy route. Variants: data (3-column library), build (6-step strip + 3 cards), metrics-and-table (details, comparison, leaderboard, reconcile), chart block at `h-[300px]` (exploration, tuning, forecast, whatif, signals), generic text (reports). Feature selection falls through `sectionSkeletonVariant` — confirm at implementation time and use `generic` if it has no variant. Wrapper `role="status"` `aria-busy` `min-h-[400px]`. Blocks come from `LoadingSkeleton`, which uses `.animate-shimmer` (2s linear infinite). The global reduced-motion rule collapses that animation to 0.01ms.

**Vs apple-design.** A shimmer loop is decorative motion on a loading state and competes with the calm bench. Purpose: the skeleton’s job is to hold geometry so the page does not collapse. `min-h-[400px]` forces leftover scroll on a short landscape window under the new floating header. Shapes are `lg:` grids, so portrait 12.9 (exactly `lg`) gets the desktop three-column data skeleton and a six-across stepper that will crush.

**Redesign.**

- Replace shimmer with a static `--surface-2` block at 0.85 opacity. No infinite animation. Reduced motion and full motion look the same.
- `min-height: 0`. The scrollport already fills the screen. Let the skeleton be as tall as its blocks.
- Portrait: data skeleton is one column (library, then table). Build stepper wraps to two rows of 44px chips. Chart block height `min(240px, 36dvh)`.
- Landscape: current coarse structures are fine; chart block `min(360px, 46dvh)`.
- Radius `--radius-card`. Borders stay `--border`. Do not put glass on skeleton blocks (they sit on the page, not on chrome).
- The `aria-label` strings in `App.tsx` stay.

## Shell layout contract (both themes)

```
portrait 1024
┌──────────────────────────────────────┐
│ material-chrome  (52px, scroll edge) │
├────────┬─────────────────────────────┤
│ rail   │ title                       │
│ 200px  │ actions                     │
│ labels │ content scrolls under header│
│        │ toasts: top center          │
└────────┴─────────────────────────────┘

landscape 1366
┌──────────────────────────────────────┐
│ material-chrome, tools on one row    │
├──────────┬───────────────────────────┤
│ rail     │ title ··········· actions │
│ 240px    │ content                   │
│ labels   │ toasts: top trailing      │
└──────────┴───────────────────────────┘
```

Dark uses the dark material alphas and `#0f172a` field. Light uses the light alphas and the bone field. Structure does not change between themes.

## Later checks

From `react-dashboard/frontend`: `npm run lint` and `npm run build`. Then look at 1024×1366 and 1366×1024 in both themes: drag the nav drawer (compact width) and the filter sheet, retarget a page switch mid-transition, and confirm the header scroll-edge appears only after the main scroller moves.
