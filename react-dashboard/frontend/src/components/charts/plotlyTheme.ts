/**
 * plotlyTheme — the CENTRAL BRIDGE between the active Orbital palette and Plotly.
 *
 * THE PROBLEM
 * react-plotly.js charts set their layout colours in JS, so they never see the
 * CSS-variable palette (`data-orbital-theme` + themes.css design tokens). In the
 * light / mono / ayuowl / nightowl palettes the charts therefore render with the
 * wrong chrome — dark backgrounds on a bright surface, white text on light, fixed
 * series colours that clash with the palette.
 *
 * THE FIX
 * `getPlotlyThemeLayout()` reads the LIVE design tokens straight off the document
 * root via `getComputedStyle(document.documentElement)` — the same element that
 * `useAppPalette` stamps `data-orbital-theme` onto and that themes.css scopes its
 * token overrides to. It returns a `Partial<Plotly.Layout>` carrying paper/plot
 * background, font colour, axis grid/zero/line/tick colours, legend font, and the
 * 8-entry `--series-*` colourway. Because the values come from `var(--…)` tokens,
 * the layout is correct for EVERY palette automatically, with no per-palette code.
 *
 * `usePlotlyThemeLayout()` is the React entry point: it observes the
 * `data-orbital-theme` DOM attribute directly (via a `MutationObserver`, see
 * `useDomThemeAttribute` below) rather than merely the `useOrbitalTheme` store
 * value, so it recomputes exactly when the attribute — and the CSS tokens
 * `getPlotlyThemeLayout` reads — actually change, not one render/commit before
 * (the store value updates synchronously on switch, but `useAppPalette` writes
 * the attribute in a passive `useEffect` that commits after that render). It
 * returns `{ layout, themeKey }`; `themeKey` is meant to be spread into the
 * chart's React `key` (or the wrapper's) so Plotly fully re-renders against the
 * new tokens rather than diffing stale colours.
 *
 * WIRING
 * The themed layout is deep-merged UNDER each chart's own layout by the shared
 * `SafePlot` wrapper (`deepMergeLayout(themed, chartLayout)`): a chart's explicit
 * layout keys always win, but anything it does NOT set — bg, font, grid, colorway —
 * falls back to the palette. Charts that bypass SafePlot can spread the hook's
 * `layout` into their own `layout` object directly to opt in.
 *
 * This complements (does not replace) `plotTheme.ts`: that module owns the
 * colour-blind-safe series ENCODINGS (colour + dash + marker) and legend
 * conventions; this module owns the palette-driven CHROME read from live tokens.
 */
import { useMemo, useSyncExternalStore } from 'react';

// ---------------------------------------------------------------------------
// Token reading
// ---------------------------------------------------------------------------

/** Number of `--series-N` tokens defined per palette in themes.css. */
const SERIES_COUNT = 8;

/**
 * Read a single CSS custom property off the supplied computed style, trimmed.
 * Returns `fallback` when the token is undefined/empty (e.g. SSR, or a palette
 * that omits the token) so the returned layout never carries an empty string.
 */
function readToken(style: CSSStyleDeclaration, name: string, fallback: string): string {
  const value = style.getPropertyValue(name).trim();
  return value.length > 0 ? value : fallback;
}

/** The resolved palette colours used to build the Plotly layout. */
export interface PlotlyThemeTokens {
  /** Card/paper background. Transparent by default so the surface shows through. */
  paper: string;
  /** Plot-area background. Transparent so gridlines sit on the card surface. */
  plot: string;
  /** Primary text / tick / on-surface colour. */
  text: string;
  /** Muted text — axis titles, secondary labels. */
  textMuted: string;
  /** Axis line colour. */
  axisLine: string;
  /** Gridline colour (graticule). */
  grid: string;
  /** Zeroline colour — slightly stronger than the grid. */
  zeroline: string;
  /** Accent text colour (e.g. highlighted axis titles). */
  accent: string;
  /** The 8 series colours, in order. */
  colorway: string[];
}

/**
 * Read the live palette tokens off the document root. Paper and legend use
 * `--surface`, which is a different colour in light and dark. The plot area
 * stays transparent so it shows that paper. SSR-safe: returns the dark
 * surface when `document`/`getComputedStyle` is unavailable.
 */
export function getPlotlyThemeTokens(): PlotlyThemeTokens {
  if (typeof document === 'undefined' || typeof getComputedStyle === 'undefined') {
    return {
      paper: '#1e293b',
      plot: 'transparent',
      text: '#d7e2ec',
      textMuted: '#8298b4',
      axisLine: '#243b57',
      grid: '#16314a',
      zeroline: '#355074',
      accent: '#34d399',
      colorway: ['#5b9fe6', '#f0a830', '#34c79a', '#e58cc0', '#6cc6f0', '#ff8650', '#ece063', '#aab2cf'],
    };
  }

  const style = getComputedStyle(document.documentElement);

  // Fallbacks mirror the ayuemerald default palette so a missing token degrades
  // to a sensible dark value rather than an empty string.
  const text = readToken(style, '--on-surface', '#d7e2ec');
  const textMuted = readToken(style, '--on-surface-muted', '#b9c6d6');
  const grid = readToken(style, '--graticule', readToken(style, '--border', '#16314a'));
  const axisLine = readToken(style, '--border', '#243b57');
  const zeroline = readToken(style, '--border-strong', '#355074');
  const accent = readToken(style, '--accent-text', text);

  const colorway: string[] = [];
  for (let i = 1; i <= SERIES_COUNT; i += 1) {
    colorway.push(readToken(style, `--series-${i}`, text));
  }

  // Paper and legend follow the live surface so light and dark do not share
  // one hardcoded fill. The plot area stays transparent and shows that paper.
  const paper = readToken(style, '--surface', '#1e293b');

  return {
    paper,
    plot: 'transparent',
    text,
    textMuted,
    axisLine,
    grid,
    zeroline,
    accent,
    colorway,
  };
}

/**
 * Semantic role colours read live off the active palette. Used for DATA marks
 * whose meaning is tied to sign/status (residual sign, positive/negative SHAP,
 * pass/warn/fail) rather than series identity. Every palette — light included —
 * defines AA-safe `--success` / `--destructive` / `--warning`, so these read
 * correctly on bright surfaces too.
 */
export interface PlotlySemanticColors {
  /** Positive / "increase" / pass role. */
  positive: string;
  /** Negative / "decrease" / fail role. */
  negative: string;
  /** Mixed / caution / warn role. */
  warning: string;
  /** Neutral connector / muted mark colour. */
  neutral: string;
}

/**
 * Read the live semantic role tokens off the document root. Fallbacks mirror the
 * ayuemerald palette (lifted red/green/amber that read on both dark and light).
 */
export function getPlotlySemanticColors(): PlotlySemanticColors {
  if (typeof document === 'undefined' || typeof getComputedStyle === 'undefined') {
    return {
      positive: '#5ccb8e',
      negative: '#ff7a85',
      warning: '#e6b450',
      neutral: '#8298b4',
    };
  }
  const style = getComputedStyle(document.documentElement);
  return {
    positive: readToken(style, '--success', '#5ccb8e'),
    negative: readToken(style, '--destructive', '#ff7a85'),
    warning: readToken(style, '--warning', '#e6b450'),
    neutral: readToken(style, '--on-surface-muted', '#8298b4'),
  };
}

/**
 * The resolved `--series-1..8` colourway off the active palette. Convenience for
 * DATA marks (single-colour points/lines/bars) that should follow the palette's
 * primary series colour instead of a hardcoded hex. Index with `% colorway.length`.
 */
export function getPlotlySeriesColors(): string[] {
  return getPlotlyThemeTokens().colorway;
}

// ---------------------------------------------------------------------------
// Layout construction
// ---------------------------------------------------------------------------

/**
 * Build the themed `Partial<Plotly.Layout>` from the live palette tokens. This is
 * the fragment deep-merged UNDER each chart's own layout: it sets only the chrome
 * (bg, font, axis colours, colorway, legend/hover font) so a chart's data-specific
 * layout keys (titles, ranges, shapes, axis ranges) always win.
 *
 * Axis colours are applied to BOTH `xaxis` and `yaxis`; the deep-merge in SafePlot
 * preserves any per-axis keys the chart sets (titles, type, range, tickformat).
 */
export function getPlotlyThemeLayout(): Partial<Plotly.Layout> {
  const t = getPlotlyThemeTokens();

  const axisCommon: Partial<Plotly.LayoutAxis> = {
    gridcolor: t.grid,
    linecolor: t.axisLine,
    zerolinecolor: t.zeroline,
    tickfont: { color: t.textMuted },
    title: { font: { color: t.textMuted } },
  };

  return {
    paper_bgcolor: t.paper,
    plot_bgcolor: t.plot,
    font: { color: t.text, family: "'Inter', system-ui, sans-serif" },
    colorway: t.colorway,
    xaxis: { ...axisCommon },
    yaxis: { ...axisCommon },
    legend: {
      font: { color: t.text },
      bgcolor: t.paper,
      bordercolor: t.axisLine,
      borderwidth: 0,
    },
    hoverlabel: { font: { color: t.text }, bgcolor: t.paper },
  };
}

/**
 * Portrait and reduced-motion chrome applied after a chart's own layout.
 * Portrait forces the legend under the plot and turns automargin on so a
 * right-side legend cannot widen the page. Reduced motion zeros Plotly's
 * redraw transition. Legend colours already on `layout` are kept.
 */
export function applySharedChartChrome(
  layout: Partial<Plotly.Layout>,
  opts: { portrait: boolean; reducedMotion: boolean },
): Partial<Plotly.Layout> {
  const next: Partial<Plotly.Layout> = { ...layout };
  if (opts.reducedMotion) {
    next.transition = { duration: 0, easing: 'linear' };
  }
  if (!opts.portrait) return next;

  const margin: Partial<Plotly.Margin> = { ...(layout.margin ?? {}) };
  const bottom = typeof margin.b === 'number' ? margin.b : 44;
  margin.b = Math.max(bottom, 72);
  const right = typeof margin.r === 'number' ? margin.r : 16;
  margin.r = Math.min(right, 16);
  next.margin = margin;

  const legend = {
    ...(layout.legend ?? {}),
    orientation: 'h' as const,
    // y is a paper fraction here; a caller's container-referenced legend
    // would otherwise be placed below the chart.
    yref: 'paper' as const,
    yanchor: 'top' as const,
    y: -0.22,
    x: 0,
    xanchor: 'left' as const,
  };
  next.legend = legend;
  next.xaxis = { ...(layout.xaxis ?? {}), automargin: true };
  next.yaxis = { ...(layout.yaxis ?? {}), automargin: true };
  return next;
}

// ---------------------------------------------------------------------------
// Deep merge — themed layout UNDER the chart's own layout
// ---------------------------------------------------------------------------

/** Plain-object guard for the recursive merge (rejects arrays / null). */
function isPlainObject(value: unknown): value is Record<string, unknown> {
  return (
    typeof value === 'object' &&
    value !== null &&
    !Array.isArray(value) &&
    Object.prototype.toString.call(value) === '[object Object]'
  );
}

/**
 * Deep-merge two layout fragments with `over` winning over `under`. Nested plain
 * objects (e.g. `xaxis`, `font`, `legend`) merge recursively so a chart that sets
 * `xaxis.title` keeps the themed `xaxis.gridcolor`; arrays and primitives in `over`
 * replace those in `under` wholesale. Neither input is mutated.
 */
export function deepMergeLayout(
  under: Partial<Plotly.Layout>,
  over: Partial<Plotly.Layout> | undefined,
): Partial<Plotly.Layout> {
  if (!over) return { ...under };

  const merge = (
    base: Record<string, unknown>,
    overrides: Record<string, unknown>,
  ): Record<string, unknown> => {
    const out: Record<string, unknown> = { ...base };
    for (const [key, overValue] of Object.entries(overrides)) {
      const baseValue = out[key];
      if (isPlainObject(baseValue) && isPlainObject(overValue)) {
        out[key] = merge(baseValue, overValue);
      } else {
        out[key] = overValue;
      }
    }
    return out;
  };

  return merge(
    under as Record<string, unknown>,
    over as Record<string, unknown>,
  ) as Partial<Plotly.Layout>;
}

// ---------------------------------------------------------------------------
// React hook
// ---------------------------------------------------------------------------

/** What `usePlotlyThemeLayout` returns. */
export interface PlotlyThemeResult {
  /** The themed layout partial to deep-merge under (or spread into) a chart layout. */
  layout: Partial<Plotly.Layout>;
  /**
   * A key that changes with the active palette. Spread into the chart's (or
   * wrapper's) React `key` so Plotly fully re-renders against the new tokens on a
   * palette switch instead of diffing stale colours.
   */
  themeKey: string;
}

/**
 * Track the LIVE value of a DOM attribute on `document.documentElement` via a
 * `MutationObserver`, instead of a store value that merely *predicts* it.
 *
 * WHY THIS EXISTS: `data-orbital-theme` is written by `useAppPalette`'s passive
 * `useEffect`, which commits AFTER the render that already reflects the new
 * `useOrbitalTheme` store value (React runs passive effects after paint, across
 * every component). A memo keyed on the store value alone recomputes ONE
 * render/commit before the attribute — and therefore the CSS custom properties
 * `getComputedStyle` reads — actually change, so it captures the OUTGOING
 * palette's colours under the NEW palette's key. Subscribing to the attribute
 * mutation itself (rather than the store value that precedes it) invalidates
 * the memo at the same time the attribute — and the tokens — actually change,
 * eliminating the race without needing `useAppPalette` to change how/when it
 * writes the attribute.
 *
 * SSR-safe: returns `fallback` when `document`/`MutationObserver` are
 * unavailable. `fallback` is also used as the initial value so the very first
 * render (before any observer has fired) still has a sensible key.
 */
const THEME_ATTRS = ['data-theme', 'data-theme-preset', 'data-orbital-theme'] as const;

function readDocumentThemeKey(): string {
  if (typeof document === 'undefined') return 'ssr';
  const el = document.documentElement;
  return THEME_ATTRS.map((name) => el.getAttribute(name) ?? '').join('|');
}

/**
 * Subscribe to dashboard light/dark (`data-theme`), preset, and orbital
 * palette attributes. Paper and legend colours are read from those tokens,
 * so the key must change when any of them change — not only the orbital one.
 */
function useDocumentThemeKey(): string {
  return useSyncExternalStore(
    (onStoreChange) => {
      if (typeof document === 'undefined' || typeof MutationObserver === 'undefined') {
        return () => undefined;
      }
      const observer = new MutationObserver(onStoreChange);
      observer.observe(document.documentElement, {
        attributes: true,
        attributeFilter: [...THEME_ATTRS],
      });
      return () => observer.disconnect();
    },
    readDocumentThemeKey,
    () => 'ssr',
  );
}

/**
 * Subscribe to the active palette and return the themed Plotly layout.
 * Recomputes when `data-theme`, `data-theme-preset`, or `data-orbital-theme`
 * changes on the document root, which is when the CSS variables
 * `getPlotlyThemeLayout` reads actually update.
 */
export function usePlotlyThemeLayout(): PlotlyThemeResult {
  const domTheme = useDocumentThemeKey();

  return useMemo(
    () => ({ layout: getPlotlyThemeLayout(), themeKey: `plotly-theme-${domTheme}` }),
    [domTheme],
  );
}

export default usePlotlyThemeLayout;
