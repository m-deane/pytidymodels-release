/**
 * semanticTokens — palette-aware reads for the few colours that carry MEANING
 * rather than series identity.
 *
 * The central `plotlyTheme` bridge owns chrome (bg / font / axis / colorway) and
 * the neutral `--series-*` colourway. But some chart marks are semantic: a
 * residual's sign (positive vs negative), a "good ↔ bad" diverging heatmap, a
 * train/test split rule. Those must keep a fixed meaning across palettes while
 * still reading correctly on every surface — light included.
 *
 * themes.css defines `--success`, `--error`, `--warning` per palette with audited
 * contrast ratios (e.g. light uses green-700 / amber-800 so they read on white),
 * so reading them live keeps semantics legible on every palette. This module is
 * the single place my charts resolve those tokens, mirroring the bridge's
 * `readToken` so an undefined token degrades to a sensible fallback instead of an
 * empty string.
 */

/** Named semantic roles backed by per-palette CSS tokens in themes.css. */
export type SemanticRole = 'success' | 'error' | 'warning' | 'info' | 'text' | 'textMuted' | 'border';

const TOKEN_BY_ROLE: Record<SemanticRole, string> = {
  success: '--success',
  error: '--error',
  warning: '--warning',
  info: '--info',
  text: '--on-surface',
  textMuted: '--on-surface-muted',
  border: '--border',
};

/** Dark-palette fallbacks used when `document`/the token is unavailable (SSR). */
const FALLBACK_BY_ROLE: Record<SemanticRole, string> = {
  success: '#5ccb8e',
  error: '#ff5555',
  warning: '#e6b450',
  info: '#5cb8f0',
  text: '#d7e2ec',
  textMuted: '#8298b4',
  border: '#243b57',
};

/**
 * Read a semantic colour token off the document root for the active palette.
 * Returns the role's dark fallback when the token is empty or the DOM is absent.
 */
export function readSemanticToken(role: SemanticRole): string {
  const fallback = FALLBACK_BY_ROLE[role];
  if (typeof document === 'undefined' || typeof getComputedStyle === 'undefined') {
    return fallback;
  }
  const value = getComputedStyle(document.documentElement)
    .getPropertyValue(TOKEN_BY_ROLE[role])
    .trim();
  return value.length > 0 ? value : fallback;
}
