# iPad 12.9 design system — Tidymodels Studio shell

Scope: visual system for the React dashboard shell on Apple iPad 12.9 Safari. Portrait and landscape. Light and dark. This document does not restyle workflow or dashboard tab interiors. Those stay with the other redesign notes. Priority rows at the end cover design-system and shell chrome only.

Normative bar: Apple’s *Designing Fluid Interfaces* (WWDC 2018) and the web translation in the apple-design skill (response, direct manipulation, interruptibility, springs, velocity handoff, momentum projection, spatial consistency, rubber-banding, materials, optical type, reduced motion). That skill is not vendored in this repository. The rules below follow that public skill plus the iPad brief checked against the current frontend.

Emotion: calm, precise, instrument-like. The vernier needle may stay. Costume engraving, aurora outside the wordmark, and decorative motion that competes with data do not.

Grounded in:

- `react-dashboard/frontend/src/index.css` (`:root` dark, `[data-theme='light']` light, glass block near line 786, vernier block near line 1058)
- `react-dashboard/frontend/src/theme/presets.ts` and `theme/presets.css` (named palettes; colour still resolves through CSS variables)
- `react-dashboard/frontend/src/motion/constants.ts` and `usePageTransition.ts`
- `react-dashboard/frontend/src/App.tsx` shell

Later implementation quality gates, run from `react-dashboard/frontend`:

```bash
npm run lint
npm run build
```

This package does not run those commands. An implementer must. Do not redeploy the Hugging Face Space from this document.

## 1. Typography

### Decision

Chrome and page titles use the platform face. On iPad Safari that is San Francisco via `system-ui` / `-apple-system`, which carries optical sizing and the system tracking tables. Inter remains a fallback after the system stack for non-Apple browsers. Space Grotesk stays on one surface: the masthead wordmark (`.aurora-text` in `Header.tsx`). JetBrains Mono stays on metrics, shortcut `kbd`, and dial readouts (`.dial-readout`, `.num`). A custom display face on `#page-title` fights Dynamic Type and is retired from the title.

### Token changes (`index.css`)

| Token | Current | Redesign |
| --- | --- | --- |
| `--font-sans` | `'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif` | `system-ui, -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif` |
| `--font-display` | `'Space Grotesk', 'Inter', system-ui, sans-serif` | Same stack, **wordmark only**. `#page-title` and `.engraved` stop referencing it. |
| `--font-mono` | `'JetBrains Mono', ui-monospace, 'Fira Code', monospace` | Unchanged. Product reason: tabular instrument figures. |
| `--track-display` | none (h1 uses Tailwind `tracking-tight`) | `-0.022em` |
| `--track-title` | none | `-0.015em` |
| `--track-body` | none (body is 0 by inheritance) | `0` |
| `--track-caption` | none | `0.01em` |
| `--track-eyebrow` | PlateEyebrow hard-codes `tracking-[0.18em]` | `0.06em` (small caps stay positive; 0.18em is poster tracking) |
| `--leading-display` | h1 inline `leading-[1.05]` | `1.05` |
| `--leading-title` | `--leading-tight: 1.2` | `1.12` for sheet titles |
| `--leading-body` | `--leading-normal: 1.5` | keep `1.5` |
| `--text-display` | h1 is `clamp(1.625rem, 1.2rem + 1.2vw, 2rem)` | `clamp(1.75rem, 1.35rem + 1.1vw, 2.125rem)` in landscape; portrait cap `1.875rem` so the title band stays one line beside the action cluster |
| `--text-2xl` … `--text-xs` | rem scale, 16px root | Keep the rem scale. Do not add a parallel px scale. |

Apply tracking by size, never one `letter-spacing` for every role:

- Display / `#page-title`: `font-family: var(--font-sans); font-weight: 600; letter-spacing: var(--track-display); line-height: var(--leading-display); font-optical-sizing: auto;`
- Sheet and modal titles (`.text-lg` today): weight 600, `--track-title`, `--leading-title`.
- Body and nav labels: `--font-sans`, weight 500 for nav, 400 for body, `--track-body`, `--leading-body`.
- Eyebrow: `--text-xs`, weight 600, `--track-eyebrow`, colour `--on-surface-muted` (not `--muted` when the kicker sits on glass; see vibrancy).
- Wordmark: keep `StaggeredHeading` + `.aurora-text` + `--font-display`. That is the only Space Grotesk and the only aurora gradient (already the F-19 contract in `index.css`).

`#page-title` rules near the bottom of `index.css` currently force `--font-display` and a dark-mode brightening override. Point that rule at `--font-sans` and `--on-surface`. Drop the display-face brightening hack once the system face is in use; re-check contrast on `--background` and on the scroll-edge blur (section 3).

Advisory: root font size stays the user default. Spacing that must grow with Dynamic Type uses `rem`, not a second px copy of `--space-*`.

## 2. Color

One ink, one accent, status roles unchanged. The accent stays emerald so the dashboard matches `py_visualize` and the existing AA pairs. It does not become Apple blue.

Dark is the default: `data-theme` **absent**, `html.dark` present (`App.tsx`). Light is `data-theme="light"`. Do not invent `[data-theme='dark']`. `theme/presets.ts` `dark` and `light` already mirror these hexes. The `bp` preset is a pending placeholder; it inherits materials from whichever `data-theme` mode it applies. Do not design a third material ramp for `bp`.

### Keep (both modes)

| Role | Dark `:root` | Light `[data-theme='light']` |
| --- | --- | --- |
| `--background` | `#0f172a` | `#f8fafc` |
| `--surface` | `#1e293b` | `#ffffff` |
| `--surface-2` | `#334155` | `#f1f5f9` |
| `--on-surface` | `#e2e8f0` | `#1e293b` |
| `--on-surface-muted` | `#cbd5e1` | `#475569` |
| `--muted` | `#b8c5d6` | `#546274` |
| `--text-faint` | `#64748b` decorative only | `#94a3b8` decorative only |
| `--border` / `--border-strong` | `#334155` / `#475569` | `#e2e8f0` / `#cbd5e1` |
| `--primary` / `--on-primary` | `#10b981` / `#0f172a` | `#059669` / `#0f172a` |
| `--accent-text` | `#34d399` | `#047857` |
| `--signal` | `#34d399` (vernier block) | `#047857` |
| Status `--destructive` `--success` `--warning` `--info` | unchanged | unchanged |
| `--series-1` … `--series-8` | Okabe–Ito, unchanged | unchanged |

`--header-bg: #047857` and `--header-text: #ffffff` are legacy emerald-bar tokens. The live header is neutral glass, not that fill. New chrome must not read `--header-bg`. Leave the variables in place so old aliases do not break; do not paint the iPad bar with them.

### Add

| Token | Dark | Light | Use |
| --- | --- | --- | --- |
| `--scrim` | `rgba(2, 6, 23, 0.48)` | `rgba(15, 23, 42, 0.36)` | Modal tasks only (wizard, shortcuts, config, clear-all) |
| `--scrim-drawer` | `rgba(2, 6, 23, 0.32)` | `rgba(15, 23, 42, 0.22)` | Nav drawer only |
| `--separator` | `color-mix(in srgb, var(--on-surface) 12%, transparent)` | same mix | Hairline **inside** a sheet, not under the sticky header |
| `--vibrancy-primary` | `var(--on-surface)` | `var(--on-surface)` | Text on any blur surface. Weight 560–600. |
| `--vibrancy-secondary` | `var(--on-surface-muted)` | `var(--on-surface-muted)` | Secondary labels on blur. Weight 500. `letter-spacing: var(--track-caption)`. |

Never put `--text-faint` on glass. Never put a saturated status fill on a translucent foreground; tint a **solid** `--surface` chip, then set the icon with the status token.

`meta[name="theme-color"]` in `App.tsx` is `#0f172a` / `#f8fafc`. Keep those equal to `--background`.

Palette presets continue to set `data-theme-preset` and the mode attribute. New material tokens live in `index.css` under `:root` and `[data-theme='light']`, not as hex fields on `ThemeTokens`, so every preset picks them up.

## 3. Materials and depth

Current glass is one weight for every chrome surface.

| Class | Dark bg | Light bg | Blur | Notes |
| --- | --- | --- | --- | --- |
| `.glass-chrome` | `rgba(30, 41, 59, 0.55)` | `rgba(255, 255, 255, 0.65)` | `blur(16px) saturate(140%)` | Header **and** sidebar share it |
| `.glass-data` | `0.78`, strong override `0.92` | `0.88` / strong `0.94` | `blur(12px)` | Data cards. Out of shell scope except: do not stack a chrome chip on it |
| `.glass-modal` | `0.97` | `0.98` | `blur(24px)` | Defined, barely used. Dialogs use opaque `--bg-secondary` |

Header and sidebar are the same material, so the rail does not read as structure and the bar does not read as a floating tool. Both also ship a 1px `--glass-chrome-border` plus, on the header, `.bezel` inset lines. Content scrolls in `<main class="scroll-region">`, a sibling under the header, so nothing passes **under** the bar. The header is an opaque-feeling strip (`h-14`) even though the pixels are translucent.

### Hierarchy to add

Bigger structural surfaces are thicker. Interactive chips are lighter and **solid** when they sit on chrome. Never stack a light translucent surface on another light translucent surface.

| Token / class | Role | Dark background | Light background | Blur | Shadow |
| --- | --- | --- | --- | --- | --- |
| `--material-chrome-bg` / `.material-chrome` | Floating header | `rgba(15, 23, 42, 0.62)` | `rgba(255, 255, 255, 0.72)` | `blur(20px) saturate(180%)` | `--shadow-glass` |
| `--material-sidebar-bg` / `.material-sidebar` | Nav rail, heavier than the header | `rgba(15, 23, 42, 0.86)` | `rgba(255, 255, 255, 0.90)` | `blur(28px) saturate(160%)` | `--shadow-glass-lg` |
| `--material-sheet-bg` / `.material-sheet` | Nav drawer, filter drawer | `rgba(15, 23, 42, 0.90)` | `rgba(255, 255, 255, 0.94)` | `blur(30px) saturate(160%)` | `--elevation-4` |
| `--material-modal-bg` / `.material-modal` | Wizard, shortcuts, config, clear-all | `rgba(30, 41, 59, 0.96)` | `rgba(255, 255, 255, 0.97)` | `blur(24px) saturate(140%)` | `--elevation-4` |
| `--material-toast-bg` / `.material-toast` | Toasts | `rgba(30, 41, 59, 0.94)` | `rgba(255, 255, 255, 0.96)` | `blur(16px) saturate(140%)` | `--elevation-4` |
| `.material-chip` | As-of badge, progress track, header icon buttons | **solid** `var(--surface-2)` | **solid** `var(--surface-2)` | none | none |

Shadows, new, next to the existing `--shadow-sm` … `--shadow-xl` scale:

- `--shadow-glass` dark: `0 8px 24px rgba(2, 6, 23, 0.28)`. Light: `0 8px 24px rgba(15, 23, 42, 0.08)`.
- `--shadow-glass-lg` dark: `0 16px 40px rgba(2, 6, 23, 0.40)`. Light: `0 12px 32px rgba(15, 23, 42, 0.10)`.

Map old classes forward so existing call sites keep compiling:

- `.glass-chrome` on the header becomes `.material-chrome`. On the sidebar it becomes `.material-sidebar`. Keep `.glass-chrome` as an alias of `.material-chrome` for one release so `TabNav` pills do not break; in-page tabs are outside this shell spec.
- `.glass-modal` becomes an alias of `.material-modal`.

Bright top edge (light catching the material), 1px, inside the layer:

- Dark: `inset 0 1px 0 rgba(255, 255, 255, 0.14)`
- Light: `inset 0 1px 0 rgba(255, 255, 255, 0.70)`

Store as `--material-edge`. This replaces `.bezel` on the header. `.bezel` may remain for data cards.

### Scroll-under chrome

The header is `position: sticky` over the document, but the scrollport is `<main>`, not the document. Redesign:

1. Shell column is one scrollport: `<main>` extends under the header.
2. Header is `position: sticky; top: 0` **inside** that scrollport, or `fixed` with main `padding-top: calc(var(--chrome-header) + env(safe-area-inset-top))`.
3. Header background is `.material-chrome`, border-bottom **removed**.
4. `.scroll-edge` is a 12px mask at the header’s bottom edge, opacity 0 at scroll offset 0 and 1 after 8px:

```css
.scroll-edge {
  height: 12px;
  pointer-events: none;
  background: linear-gradient(to bottom, var(--material-chrome-bg), transparent);
  opacity: 0;
}
.scroll-edge.is-scrolled { opacity: 1; }
```

Toggle `.is-scrolled` from the main scroll listener. Do not use a 1px `--border` as the only separation.

Sidebar does not scroll under the header. It is full height beside the scrollport, `.material-sidebar`, no shared glass with the bar. The vernier tick image (`.vernier-rail`) stays on the rail’s trailing edge at low contrast (`--tick`). It is texture, not a second navigation signal.

### When to dim

| Surface | Scrim | Why |
| --- | --- | --- |
| Nav drawer | `--scrim-drawer` | Modal (`aria-modal`, focus trap). Enter and exit on the leading edge. |
| Filter drawer | none | Parallel tool. Chart stays visible. Dismiss by control, Escape, or drag. |
| Wizard, shortcuts, config, clear-all | `--scrim` | Modal task. Background scales to `0.98` and dims. |
| Toast | none | Non-blocking. Must not use a 10% status wash as its only background (current `color-mix(... 10%)` fails on the contour field and on the header). |

### Materialize

Sheets and modals enter by animating blur and scale together from the presentation value, not opacity alone. Reduced transparency (already in `index.css` near the glass block) sets background to `--surface` and `backdrop-filter: none` for every new `.material-*` class. `@supports not (backdrop-filter: blur(1px))` does the same. `prefers-contrast: more` uses a solid `--surface` plus a 2px `--border-strong` (the file already thickens controls).

Contour field (`--contour-line`, `--contour-major`, opacities, `--scene-glow`, `--bench-bg-from`, `--bench-bg-to`) stays the only backdrop texture. It is static. Do not animate it. When a modal scrim is up, the field is dimmed by the scrim, not by a second animation.

## 4. Motion

`MotionConfig reducedMotion="user"` in `App.tsx` stays. It is the right app-level hook because framer runs on the main thread and the CSS `prefers-reduced-motion` block cannot cancel it.

### Two stacks, one rule

`motion/constants.ts` already splits GSAP and framer. Keep that contract:

- **Framer springs** own anything a finger can grab: nav drawer, filter drawer, modal/sheet present, toast swipe, sidebar needle, page-tab retarget.
- **GSAP** owns non-gesture reveals only: wordmark stagger (`StaggeredHeading`), count-ups, scroll-linked pieces. GSAP must not drive the drawer, the filter sheet, or the tab panel.

Fixed durations that fail the bar today:

| Site | Current | Problem |
| --- | --- | --- |
| Nav drawer `App.tsx` | `duration: 0.25, ease: [0.2, 0, 0, 1]` | Not interruptible. No pointer tracking. No release velocity. |
| Drawer scrim | `duration: 0.2` | Coupled to a scripted slide. |
| `usePageTransition` | enter `0.36`, exit `0.18`, ease `MOTION.ease.framer`, `AnimatePresence mode="wait"` | Scripted y/opacity. `mode="wait"` locks the next tab until the exit finishes, so hammering tabs cannot retarget. |
| `PlateEyebrow` | `duration: 0.25` | Fine as a cross-fade if reduced motion keeps opacity. Not a gesture. |
| `CalibrationSweep` | `MOTION.dur.ui` (0.36) translate | Decorative. Framer reduced-motion skips the transform and the end state is `opacity: 0`. Keep that. Do not let the hairline rest on the panel. |
| Filter drawer | `spring damping: 25, stiffness: 300` | A spring, but ratio ≈ 0.72 and there is still no drag or velocity handoff. |
| Wizard / shortcuts / `Modal` | `duration: 0.2`–`0.3`, scale 0.95 | Scripted. Not interruptible. |
| Toast item | `duration: 0.2` | Scripted. No swipe. |
| CSS `--motion-fast/base/slow` | 120 / 200 / 300ms | Fine for hover colour. Forbidden as the driver of drawer, sheet, or tab travel. |
| `button:active` scale `0.97` | 160ms, already pointer-down | Keep. This matches response-on-press. |

Sidebar needle `{ stiffness: 480, damping: 40 }` is already an interruptible shared-element spring (`layoutId`). Keep it. It is the reference feel.

### Spring presets

Apple parameters are damping ratio and response (seconds). Response is not a CSS duration. Map into framer’s physics spring (the form the needle already uses):

```
ω = 2π / response
stiffness = ω²
damping = 2 × dampingRatio × ω
```

| Preset | Damping ratio | Response | Stiffness | Damping coeff | Use |
| --- | --- | --- | --- | --- | --- |
| `spring.ui` | 1.0 | 0.40 | 247 | 31 | Reposition, modal settle, eyebrow is **not** this (opacity only) |
| `spring.snappy` | 1.0 | 0.30 | 439 | 42 | Needle, small controls, tab cross-fade position |
| `spring.sheet` | 0.8 | 0.30 | 439 | 34 | Drawer and filter sheet **after a flick or drag release** |
| `spring.sheetSettle` | 1.0 | 0.30 | 439 | 42 | Drawer open from a tap (no momentum — no bounce) |

Bounce (ratio 0.8) only when the gesture carried velocity. A tap on the hamburger uses `spring.sheetSettle`. A flick uses `spring.sheet` plus the release velocity.

Add these objects to `MOTION` in `motion/constants.ts`. Do not delete `MOTION.ease.framer` or `MOTION.dur` in the same change; point gesture call sites at the springs first. GSAP eases stay.

Framer call shape:

```ts
transition={{
  type: 'spring',
  stiffness: 439,
  damping: 34,
  velocity: releaseVelocityPxPerSec,
}}
```

Pass absolute px/s. Do not divide by remaining distance unless a future API asks for a unitless velocity.

### Drag, projection, rubber-band

Nav drawer (leading edge) and filter drawer (trailing edge):

1. Pointer Events on the sheet, `setPointerCapture`, grab offset preserved.
2. Move 1:1 with the finger after ~10px of axis hysteresis.
3. Past the closed or open edge, apply `rubberband(overshoot, dimension, 0.55)` — no hard stop.
4. On release, project `current + (v/1000) * 0.998 / (1 - 0.998)` and pick the nearer of closed vs open **from the projected point**, then spring with that release velocity.
5. A grab mid-flight reads the live transform and retargets. Never finish the close, then open.
6. Enter and exit use the same edge. The nav drawer already enters and exits on the left. Keep that. The filter drawer already uses the right. Keep that.
7. Sheets grow from the control that opened them (`transform-origin` toward the hamburger or the Filters button) when opened by tap. A drag from the screen edge uses the edge, not the button.

Page tabs: remove `mode="wait"`. Retarget opacity and a ≤8px `y` with `spring.snappy` from the current values. If the user hits another tab mid-flight, the panel springs to the new target without waiting out 0.18s. Asymmetric travel (enter from +8, exit toward −6) may stay for reduced distraction **only** while the motion remains interruptible. Under reduced motion, cross-fade opacity in about 180ms and set `y` to 0.

`CalibrationSweep` stays aria-hidden, pointer-events none, and fully gone under reduced motion. It must not run during a drag and must not sit on top of chart ink. If a reduced-motion jump leaves a visible line, force `opacity: 0` in that media state in CSS as well.

Reduced motion, all gesture chrome: opacity and colour only. No slide, no rubber-band, no sweep, no scale on `:active` (the global CSS block already drops the scale). Reduced transparency: solid `--surface` materials. Theme changes do not flash; they cross-fade `background-color` and `color` over `--motion-base`.

## 5. Spacing, radius, hit size

Keep the 4px scale. Add the iPad aliases next to it in the theme-independent `:root` block.

| Token | Value | Use |
| --- | --- | --- |
| `--space-1` … `--space-12` | 4, 8, 12, 16, 20, 24, 32, 40, 48 px | Unchanged |
| `--hit-min` | `44px` | Minimum control box on coarse pointers. Advisory for WCAG; required by this redesign for chrome. |
| `--chrome-header` | `52px` | Floating bar content height, excluding safe area |
| `--chrome-rail-portrait` | `200px` | Labeled rail, portrait 12.9 |
| `--chrome-rail-landscape` | `240px` | Labeled rail, landscape 12.9 |
| `--chrome-rail-compact` | `72px` | Icon rail **only** when the user collapses it, with 44px hit boxes inside |
| `--chrome-drawer` | `min(320px, 86vw)` | Nav drawer width |
| `--chrome-filter` | `min(360px, 100vw)` | Filter sheet. Portrait: full width as a bottom sheet if the trailing drawer would cover the chart (see shell spec). |
| `--radius-sm` | `4px` | Unchanged, dense ticks |
| `--radius-md` | `8px` | Nav rows may use this |
| `--radius-control` | `10px` | Header icon buttons, chips |
| `--radius-card` | `16px` | Skeleton blocks, grouped shortcut rows |
| `--radius-sheet` | `20px` | Drawers and modals (replace `rounded-lg` / `rounded-xl` on those surfaces) |
| `--radius-pill` | `9999px` | Unchanged. Primary pills, as-of badge. |

Page gutters stay `--space-4` (16px) on portrait and move to `--space-6` (24px) on landscape, still inside `max-w-screen-2xl`. The build route’s tighter `pt-[var(--space-4)]` remains a content concern; the shell only guarantees the title band does not open a hole under the floating header (`mb` stays `--space-3`).

Icon sizes stay `--icon-sm: 16px`, `--icon-md: 20px`, `--icon-lg: 24px`, stroke `--icon-stroke: 1.75`. The **hit box** is `--hit-min`, not the icon box. Current misses: hamburger `p-2` + `h-5` ≈ 36px (`Header.tsx`); drawer close the same (`App.tsx`); filter close `p-1` (`GlobalFilterBar.tsx`); toast dismiss `p-1`. Collapsed rail is `w-16` (64px) with `py-[var(--space-2)]` rows, so the icon is not a 44px target. Expanded rows have the same vertical padding.

Z-index scale stays: `--z-base 0`, `--z-dropdown 20`, `--z-sticky 30`, `--z-drawer 40`, `--z-modal 50`, `--z-toast 60`, `--z-tooltip 70`. Skip link keeps `--z-tooltip` so it covers the bar while focused. Toasts stay above modals.

Safe area: `#root` already pads `env(safe-area-inset-*)`. Drawers add their own top/left/bottom insets. New fixed layers (header if it becomes `fixed`, toasts, sheets) must inset with the same `env()` values and must not double-pad when they are inside `#root`. Advisory, still part of the spec.

## 6. iPad 12.9 breakpoints

Tailwind defaults in this app: `md` 768px, `lg` 1024px, `xl` 1280px. iPad 12.9 Safari layout is about **1024×1366 portrait** and **1366×1024 landscape**. `lg` starts at 1024, so a full-screen portrait sits on the labeled rail (`lg:w-[220px]`, labels `lg:inline`) and a single CSS pixel under that width — Safari chrome, Split View, or a vertical scrollbar — drops to the **64px icon rail** (`w-16`, labels `hidden`). Landscape 1366 is `lg` and `xl`, so the header progress pill (`hidden lg:flex`) and the onboarding meter (`hidden lg:block`) appear in both full-screen orientations and crowd the portrait bar.

The hamburger is `md:hidden`. Full-screen 12.9 never shows the drawer. The drawer still matters for Split View and Slide Over under 768px, and the spec covers it.

### Orientation layouts (replace md/lg for chrome)

| Name | Query | Chrome |
| --- | --- | --- |
| `ipad-portrait` | `(min-width: 980px) and (max-width: 1180px) and (orientation: portrait)` | Labeled rail `--chrome-rail-portrait` (200px). Header actions wrap under the title. Progress pill icon + percent only (hide the 96px track). Hide the onboarding meter. Toasts top-center under the bar. |
| `ipad-landscape` | `(min-width: 1180px) and (orientation: landscape)` | Labeled rail `--chrome-rail-landscape` (240px). Single header row. Progress pill and Spatial Hub label visible. Onboarding meter visible. Toasts top-trailing, inset from the rail and the safe area. |
| `ipad-compact` | `(max-width: 979px)` | No persistent rail. Hamburger + leading drawer. This is Split View / Slide Over, not full-screen 12.9. |
| User collapse | explicit, landscape only | `--chrome-rail-compact` 72px, labels in a tooltip **and** a 44px hit box. Portrait does not offer icon-only; 200px labels stay. |

Do not key these off `md:` / `lg:` alone. A `min-[1024px]` rule without `orientation` is what makes portrait fragile.

Both full-screen orientations show **labels**. Group eyebrows (`01 — Workflow`, and the rest) show whenever labels show, including the drawer. Today the eyebrow row is `hidden lg:block`, so the drawer never shows group names.

`Sidebar` width classes to retire for the iPad shell: `w-16`, `lg:w-[220px]`, and the label utilities `lg:inline hidden` / `hidden lg:block`.

## 7. Light and dark, side by side

| | Dark (default) | Light |
| --- | --- | --- |
| Page | `--background #0f172a`, contour ink `--contour-line #34d399` at opacity `0.10` / major `0.18`, glow `rgba(16,185,129,0.10)` | `--background #f8fafc`, contour `#0f766e` / `#047857` at `0.085` / `0.14`, glow `rgba(4,120,87,0.07)`, bench from `#eef6f2` |
| Header | `.material-chrome` dark mix, edge highlight 14% white | Light mix, edge highlight 70% white, `--shadow-glass` light |
| Rail | `.material-sidebar` 0.86 navy, ticks `--tick` white-alpha | 0.90 white, ticks slate-alpha, `.engraved` shadow already stripped in light — keep it stripped |
| Signal needle | `--signal #34d399` | `--signal #047857` |
| Wordmark | aurora stops `#34d399 → #0d9488` | stops `#047857 → #115e59` |
| Modal scrim | `--scrim` dark | `--scrim` light |
| Focus | `--ring #34d399` | `--ring #059669` |
| Theme control | `PaletteMenu` (not a binary toggle). Light palette sets `data-theme=light`. Others clear it. | Same control |

Theme colour changes animate only colour and background, 200ms, and respect reduced motion by cutting to the new values.

## 8. Shell and design-system priority

For the merge into the master list. Workflow and dashboard tabs are absent on purpose.

| ID | Pri | Item |
| --- | --- | --- |
| DS-1 | P0 | Add spring presets to `motion/constants.ts`. Point the nav drawer, filter drawer, `Modal`, wizard, and shortcuts panel at them. Tap = critically damped; flick = `spring.sheet` + velocity. |
| DS-2 | P0 | Nav drawer: Pointer Events, 1:1 drag, projection, rubber-band, interrupt mid-flight. Same for the filter drawer. |
| DS-3 | P0 | Orientation layouts in section 6. Labeled rail in both full-screen orientations. 44px hit boxes on hamburger, rail rows, drawer close, filter close, toast dismiss. |
| DS-4 | P0 | Material hierarchy: `.material-chrome` header, `.material-sidebar` rail, `.material-sheet` drawers, `.material-modal` dialogs, solid `.material-chip` on the bar. Scroll-under header + `.scroll-edge`. |
| DS-5 | P0 | System font for chrome and `#page-title`. Space Grotesk + aurora only on the wordmark. Size-specific tracking tokens. |
| DS-6 | P1 | Page transition: drop `AnimatePresence mode="wait"`. Retarget with `spring.snappy`. Keep `CalibrationSweep` decorative and invisible under reduced motion. |
| DS-7 | P1 | Filter drawer loses its scrim (parallel tool). Modals keep `--scrim` and materialize (blur + scale) from the trigger. |
| DS-8 | P1 | Toast: `.material-toast` solid-enough surface, safe-area inset, portrait top-center / landscape top-trailing, swipe-to-dismiss with velocity. |
| DS-9 | P1 | `PlateEyebrow` tracking token; add missing `forecast` and `featureSelection` kickers. |
| DS-10 | P2 | Convert chrome padding that tracks text to `rem`. Collapse control stays landscape-only. First-run wizard drops the fixed 500ms open delay once the shell has painted. |
| DS-11 | P2 | Section skeletons: no shimmer loop; orientation-shaped blocks; `min-height` from the scrollport, not a fixed `400px`. |

Later files (not edited here): `frontend/src/index.css`, `frontend/src/motion/constants.ts`, `frontend/src/motion/usePageTransition.ts`, `frontend/src/motion/PlateEyebrow.tsx`, `frontend/src/App.tsx`, `frontend/src/components/layout/Header.tsx`, `frontend/src/components/layout/Sidebar.tsx`, `frontend/src/components/dashboard/GlobalFilterBar.tsx`, `frontend/src/components/ui/Modal.tsx`, `frontend/src/components/ui/Toast.tsx`, `frontend/src/components/ui/GettingStartedWizard.tsx`, `frontend/src/components/ui/KeyboardShortcutsPanel.tsx`, `frontend/src/components/ui/ConfigurationPanel.tsx`, `frontend/src/components/common/SectionSkeleton.tsx`, `frontend/src/components/ContourBackdrop.tsx`.

Acceptance for that later change: `cd react-dashboard/frontend && npm run lint` and `npm run build`. Visual check on 1024×1366 and 1366×1024, `data-theme` absent and `data-theme="light"`, with `prefers-reduced-motion` and `prefers-reduced-transparency` as advisory passes.
