# Shell wireframes — iPad 12.9 Safari

Narrative mocks for the chrome in `01-shell-chrome.md`. Tokens and springs are in `00-design-system.md`. These describe what an implementer builds. They are not a second spec.

Canvas: portrait 1024×1366 CSS pixels, landscape 1366×1024. Safe area is drawn as an inset, not as a painted bar. Dark is `data-theme` absent. Light is `data-theme="light"`.

Shared structure in every frame:

- The contour field is the only texture behind the shell. It does not move.
- The header is a floating `.material-chrome` layer. Content moves underneath it. A 12px scroll-edge fade appears only after the main scroller leaves the top.
- The rail is `.material-sidebar`, visibly thicker (more opaque, more blur) than the header.
- The wordmark is the only Space Grotesk / aurora element. Titles, nav, and sheets use the system face.
- Hit targets on chrome controls are at least 44×44 points. Icons stay 20px.

## 1. Portrait, dark — rest

The status bar sits in the top safe inset. Under it, a 52px bar spans the width. Its fill is a 62% navy blur, saturate 180%, with a 1px white edge at 14% along the top and a soft `--shadow-glass`. No hairline under the bar. At scroll 0 the scroll-edge mask is invisible, so the contour shows through the blur and then continues into the page.

Leading cluster: a 32px rounded tile, `--surface-2`, hairline `--border`, emerald hexagon. Beside it, “Tidymodels Studio” in the aurora gradient, two words, no animation once the load stagger has finished. The hamburger is absent.

Center, truncating before the trailing icons: “Dashboard” in `--on-surface-muted`, a 16px chevron, “Model Details” in `--on-surface` semibold.

Trailing, three 44px targets: Spatial Hub as an orbit icon only, Help, Palette. No progress track, no onboarding meter, no “Spatial Hub” words. If a run is in progress, a solid `--surface-2` chip with the percent replaces the empty space ahead of the icons. It does not use a 96px bar.

Below the bar, a 200px rail and a content column. The rail’s trailing edge carries the vernier ticks (low-contrast, 6px wide). Group lines read “01 — WORKFLOW”, “02 — EXPLORATION”, “03 — DASHBOARD”, “04 — FEATURE SELECTION” in `--text-xs`, tracking 0.06em, emerald `--accent-text`, no engraved shadow. Rows are 44px tall. “Model Details” is filled `--surface-2`, label `--accent-text`, a 3px emerald bar on the leading edge, and the needle (14px hairline + 2×6 cap) on the trailing edge in `--signal` `#34d399`. Other rows are `--on-surface-muted`. There is no Collapse control.

The content column’s first paint, under a 16px gutter: eyebrow “DASHBOARD / MODEL DETAILS” in muted vibrancy, then the title “Model Details” at 1.875rem, weight 600, tracking −0.022em, system face, `--on-surface`. The next line is the action row: Filters, Import, Export, and, when runs exist, Clear All Runs. Each is at least 44px tall. They do not sit beside the title. The page background is the contour field; cards (out of scope) sit on top of it.

Toasts, if any, are centered under the bar, 16px below it, max 384px wide, `.material-toast` (94% slate, not a 10% green wash). A success toast has a green icon and a 3px green leading bar. The dismiss glyph sits in a 44px box.

## 2. Portrait, dark — scrolled, filter sheet open

The same frame after the user has scrolled the model table. The header blur now has a 12px fade along its bottom edge so the table’s top rule dissolves instead of hitting a border. The title band has scrolled away under the bar; the breadcrumb still says “Dashboard › Model Details”.

Filters was pressed. A bottom sheet rises from the bottom safe area. It is `.material-sheet` (90% navy, blur 30px), top corners 20px, height about 70% of the viewport. A 44px drag handle is the only ornament on the top edge. Title “Filters”, a count badge if any filter is on, Reset as a text button, close in a 44px box. The chart and table remain visible in the band between the header and the sheet. There is no dimming scrim. The sheet does not cover the rail; it spans the content column and may run under the rail’s width only if the implementer keeps one full-bleed sheet — preferred is content-column width so the rail stays tappable.

Drag: the sheet follows the finger 1:1. Pulling past the open height rubber-bands. A fast downward flick projects to closed and springs with damping 0.8, response 0.3s, carrying the release velocity. A slow drop settles critically damped to whichever of open or closed the projection picks. A grab while it is still moving retargets from the current height. A tap on Filters, with no drag, uses the critically damped settle and does not bounce.

## 3. Portrait, light — rest

Identical geometry to frame 1. The field is laboratory bone: background `#f8fafc`, bench gradient from `#eef6f2`, contour ink `#0f766e` / `#047857` at the light opacities, a faint green glow at the top right. The header is 72% white, blur 20px, saturate 180%, top edge 70% white, light `--shadow-glass`. The rail is 90% white, clearly milkier than the header. Needle and active label use `#047857`. The wordmark uses the light aurora stops (`#047857` toward `#115e59`). Title ink is `#1e293b`. Chips are solid `#f1f5f9`. Focus rings are `#059669`. Nothing in the layout swaps places because the theme changed.

## 4. Landscape, dark — rest

A short safe inset on the left and right (home indicator at the bottom). The header is one row, still 52px, same dark material. Leading: mark + full wordmark + breadcrumb “Workflow › Build & Execute”. Trailing, all on the row: as-of pill if a vintage is set (solid chip, “As of” plus the date), progress track (spinner, 96px bar, percent) only while a run is active, the onboarding meter (about 128px), Spatial Hub with icon and the words “Spatial Hub”, Help, Palette. If that cluster collides with the breadcrumb, the breadcrumb truncates first. The bar still has no bottom rule until scroll, then the same 12px edge.

The rail is 240px, labels on, eyebrows on, Collapse at the bottom in a 44px row (“Collapse” plus the panel icon). Active needle behaves as in portrait. Content gutter is 24px. The title “Build & Execute” (system face, up to 2.125rem) sits on the **same** row as the workflow Config button, trailing. Eyebrow “WORKFLOW / BUILD & EXECUTE” is above the title, tracking 0.06em. The build stepper (not specified here) starts immediately under that band.

Toasts dock at the top trailing, inset from the safe area and below the header, so they do not cover Config. They are the same thick toast material as portrait.

## 5. Landscape, dark — collapsed rail and clear-all

The user has tapped Collapse. The rail springs to 72px (critically damped, response 0.4s). A second tap during the spring retargets the width from whatever it is now. Each destination is a centered 44×44 button. The active one keeps the 3px bar and the needle. Names are accessible names, not a second line of text. Group eyebrows hide. The vernier ticks remain.

Clear All Runs is pressed on a dashboard landscape frame (same chrome, title row is one line). A scrim (`rgba(2, 6, 23, 0.48)`) covers the page, and the page scales to 0.98. A dialog grows from the Clear button: `.material-modal`, 20px radius, width about 420px. Title “Clear All Runs”. Body: “Clear all results? This cannot be undone.” plus the counts. Buttons on one row, 44px tall: Cancel, then Clear All in `--destructive`. No bounce. No drag-to-dismiss. Escape and scrim return focus to the button. Committing shows the thick success toast at the top trailing, above the scrim’s z-index, while the dialog springs shut.

## 6. Landscape, light — shortcuts and wizard

Same landscape geometry as frame 4, bone field and light materials.

`?` opens Keyboard Shortcuts. Scrim is the light value (`rgba(15, 23, 42, 0.36)`). The dialog is a 97% white modal material, 420px, origin center, `spring.ui`. Categories “Navigation”, “Actions”, “Help” use the eyebrow tracking. Rows are solid `#f1f5f9` with JetBrains Mono `kbd` chips. Close is 44×44. No drag-to-dismiss.

Help opens Getting Started from the Help button: the dialog’s transform origin is that button, scale from 0.96 with blur ramping to 24px, same light modal material. Portrait would stack the footer; landscape keeps Back / Next on one row. The progress meter is a 4px track in `--primary`, width tween only. Step changes cross-fade. The first automatic open does not wait 500ms.

Config, from the workflow landscape frame, uses the same light modal, origin on the Config button, three tabs at 44px, pane cross-fade. The panel scrolls inside `100dvh` minus safe areas.

## 7. Compact width, either theme — nav drawer

This is Split View or Slide Over under 980px, not the full-screen 12.9 frames above. The rail is gone. The header gains a 44×44 menu button on the leading edge.

Tap: a `--scrim-drawer` fades in and a 320px (or 86vw) `.material-sheet` enters from the left, critically damped. The sheet shows the full labeled sidebar, including group eyebrows, plus a 44px close control. Exit returns to the left.

Drag from the left edge: the sheet tracks the finger, rubber-bands past fully open, and on release projects to open or closed with `spring.sheet` and the finger’s velocity. Grabbing it while it is closing reverses it without a jump. Theme (light or dark) only swaps the material alphas and the scrim. The motion is the same.

## 8. Loading and reduced preferences

**Section skeleton, portrait dark.** After a tab tap, the title and eyebrow stay put (they are outside the Suspense boundary). The body is quiet `--surface-2` blocks: one column, no shimmer, no 400px empty well. Forecast’s chart block is about 36dvh. Landscape uses a wider chart block and the existing multi-column coarse shapes. Light uses the same blocks on bone, border `#e2e8f0`.

**Reduced motion.** Drawer, filter sheet, and dialogs appear by opacity. No `x`, no rubber-band, no scale on press, no calibration sweep. The needle jumps. The contour field is already still.

**Reduced transparency.** Header, rail, sheets, modals, and toasts drop the blur and use solid `--surface` (rail and header then separate by the rail’s stronger shadow and the 200/240px structure, not by two different blurs). Scroll-edge remains a short gradient of that solid colour.

**Reduced contrast.** Materials go solid and gain a 2px `--border-strong`. Focus rings thicken. Layout is unchanged.
