import { StrictMode, Suspense, lazy } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
// Self-hosted webfonts (woff2 via @fontsource, font-display: swap). The token
// system (index.css) tunes the type scale around three families, so all three
// must actually load or the UI silently falls back to system fonts (F-04):
//   --font-sans    -> Inter          (body, labels, controls)        400/500/600
//   --font-mono    -> JetBrains Mono (code preview, .dial-readout)   400/500
//   --font-display -> Space Grotesk  (display headings, KPIs)        500/700
import '@fontsource/inter/400.css'
import '@fontsource/inter/500.css'
import '@fontsource/inter/600.css'
import '@fontsource/jetbrains-mono/400.css'
import '@fontsource/jetbrains-mono/500.css'
import '@fontsource/space-grotesk/500.css'
import '@fontsource/space-grotesk/700.css'
import './index.css'
// The shared colour-palette system (the 4 palettes). themes.css scopes every
// rule to `[data-orbital-theme='…']`, so importing it globally is inert until
// that attribute is set — the Spatial Hub sets it on its root, and the classic
// app sets it on <html> (via useAppPalette) so BOTH share the same palettes.
import './preview-orbital/theme/themes.css'
// After the orbital sheet so html[data-theme-preset] wins the cascade.
import './theme/presets.css'
import './i18n' // Initialize i18n
import App from './App.tsx'
// Pure data module (no side effects, no React) — safe to import into this
// pre-paint entry point. ORBITAL_THEMES is the single source of truth for the
// live palette ids + their swatch colours (see preview-orbital/theme/types.ts);
// the anti-flash guard below derives its id allowlist and fallback colour from
// it instead of hand-maintaining a separate literal copy.
import { ORBITAL_THEMES, type OrbitalThemeId } from './preview-orbital/theme/types'

// The Spatial Hub (Orbital 3D design applied to the REAL dashboard — reimagined
// nav + the real feature tabs) is now the PRIMARY experience: it is the default
// shell for `/` and any path that is not an explicit classic route. It is a
// standalone shell mounted alongside — not inside — App, so its WebGL chunks load
// only on this path, never on the classic path.
const OrbitalPreviewApp = lazy(() => import('./preview-orbital/OrbitalPreviewApp'))
const path = typeof window !== 'undefined' ? window.location.pathname : ''
// Classic mode is opt-in: the classic App owns its own routes (and the `/classic`
// alias). Everything else — including `/` and the `/orbital-app` alias — renders
// the Spatial Hub. The guard is a one-time path check at module load (it is NOT
// reactive to react-router navigation), so switching shells uses a full-page <a>.
const isClassic =
  path.startsWith('/classic') ||
  path.startsWith('/workflow') ||
  path.startsWith('/dashboard') ||
  path.startsWith('/exploration') ||
  path.startsWith('/feature-selection') ||
  path.startsWith('/recipes')

// Live palette ids, derived from ORBITAL_THEMES (types.ts) rather than a
// separately hand-maintained literal array, so this can never drift from the
// canonical list when a palette is added/removed/renamed.
const VALID_ORBITAL_THEMES = ORBITAL_THEMES.map((t) => t.id) as string[]
const DEFAULT_ORBITAL_THEME: OrbitalThemeId = 'ayuemerald'

// Resolved synchronously below so both the pre-paint <html> attribute AND the
// Suspense fallback (which needs to know the colour BEFORE it renders) agree.
let resolvedThemeId: OrbitalThemeId = DEFAULT_ORBITAL_THEME

// Anti-flash: synchronously apply the persisted Orbital palette to <html> BEFORE
// the first paint, so there is no slate→navy flash while React + the Zustand
// store hydrate. Reads the persisted state from localStorage('orbital-theme')
// (zustand persist shape: { state: { theme } }), validates it is one of the
// live palette ids, and falls back to 'ayuemerald' for any removed/unknown id.
if (typeof window !== 'undefined') {
  try {
    const raw = window.localStorage.getItem('orbital-theme')
    const persisted = raw
      ? (JSON.parse(raw) as { state?: { theme?: unknown; goldHighlights?: unknown } })
      : null
    const stored = persisted?.state?.theme
    // Retired Night Owl comparison variants (nightowl-teal/cobalt/azure/steel)
    // fold into the canonical 'nightowl' (now Cobalt), so a comparison-time pick
    // is honoured rather than reset to the default palette.
    const normalised =
      typeof stored === 'string' && stored.startsWith('nightowl-') ? 'nightowl' : stored

    if (raw === null) {
      // True first visit: nothing persisted at all (this is distinct from the
      // legacy light/dark -> palette migration useAppPalette performs once the
      // store hydrates, which only runs when a *different*, older preference
      // exists). With no preference of any kind to go on, defer to the OS-level
      // light/dark preference instead of a hardcoded default.
      const prefersDark =
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-color-scheme: dark)').matches
      resolvedThemeId = prefersDark ? 'ayuowl' : 'light'
    } else if (typeof normalised === 'string' && VALID_ORBITAL_THEMES.includes(normalised)) {
      resolvedThemeId = normalised as OrbitalThemeId
    }

    document.documentElement.setAttribute('data-orbital-theme', resolvedThemeId)
    // Mirror the gold-highlights overlay pre-paint too (CSS scopes it to the
    // dark non-gold palettes, so reflecting the flag here is always safe).
    if (persisted?.state?.goldHighlights === true) {
      document.documentElement.setAttribute('data-gold-highlights', '')
    }
  } catch {
    resolvedThemeId = DEFAULT_ORBITAL_THEME
    document.documentElement.setAttribute('data-orbital-theme', resolvedThemeId)
  }
}

// The fallback shown while OrbitalPreviewApp's chunk loads must match the
// palette just applied above — otherwise a light-family (or OS-dark, true
// first-visit) user sees a hardcoded dark-navy flash before the real app
// paints. Reuses each palette's own swatch background (ORBITAL_THEMES in
// types.ts, the single source of truth for swatch colours) instead of a
// separate hardcoded guess.
const fallbackBackground =
  ORBITAL_THEMES.find((t) => t.id === resolvedThemeId)?.swatch.bg ?? '#011627'
const previewFallback = <div style={{ minHeight: '100dvh', background: fallbackBackground }} />

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      {isClassic ? (
        <App />
      ) : (
        <Suspense fallback={previewFallback}>
          <OrbitalPreviewApp />
        </Suspense>
      )}
    </BrowserRouter>
  </StrictMode>,
)
