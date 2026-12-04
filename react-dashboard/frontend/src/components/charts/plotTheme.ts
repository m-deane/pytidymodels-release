/**
 * plotTheme — the single source of truth for Plotly chart styling (roadmap
 * Phase 3, doc 03 §4.1 / CD-1/CD-4/CD-5/CD-6).
 *
 * Every chart in the dashboard spreads `plotTheme(isDark)` into its Plotly
 * `layout` so paper/plot backgrounds, fonts, gridlines, zeroline, legend and
 * margins are declared exactly once. Series colours come from `SERIES_PALETTE`
 * — an Okabe-Ito colour-blind-safe set where each series carries a distinct
 * (colour + dash + marker-symbol) triple, so series are distinguishable
 * without relying on colour alone (intentionally fixed across palettes for
 * accessibility — see `plotlyTheme.ts`'s module doc).
 *
 * This replaces the ~30 inline Plotly layouts and the colour-only
 * `MODEL_COLORS` lists that previously drifted per component.
 *
 * PALETTE AWARENESS (fixed 2026-07-07)
 * `getPlotThemeColors` / `plotTheme()` used to hardcode a literal `isDark ?
 * slateA : slateB` colour table, so a chart that spread `plotTheme(isDark)`
 * into its own layout before handing it to `SafePlot` would permanently
 * override `SafePlot`'s palette-aware `usePlotlyThemeLayout()` chrome with
 * flat slate values — the chart never actually reflected the active named
 * Orbital palette (Ayu Owl / Ayu Emerald / Mono / Night Owl / light), only a
 * light/dark binary. `getPlotThemeColors` now delegates its chrome colours
 * (background, text, grid, zeroline, status roles, …) to the SAME live
 * `--on-surface` / `--graticule` / `--success` / … CSS custom properties that
 * `getPlotlyThemeLayout` (`plotlyTheme.ts`) reads off `document.documentElement`,
 * so existing callers become palette-aware automatically with no call-site
 * changes. `isDark` is kept (both as the function's signature, for backward
 * compatibility, and for the two translucent overlay values — legend scrim,
 * actual-line glow — that only vary on a light/dark axis and have no
 * dedicated palette token).
 */
import { getPlotlySemanticColors, getPlotlyThemeTokens } from './plotlyTheme';

// ---------------------------------------------------------------------------
// Series encoding — colour + dash + marker (CD-1, doc 04 #14)
// ---------------------------------------------------------------------------

/** A fully-specified series encoding: a colour-blind-safe colour plus a
 *  line dash and marker symbol so the series is identifiable without colour. */
export interface SeriesEncoding {
  /** Okabe-Ito colour (dark + light variants where they differ for AA). */
  color: string;
  colorLight: string;
  /** Plotly line dash pattern. */
  dash: 'solid' | 'dot' | 'dash' | 'longdash' | 'dashdot' | 'longdashdot';
  /** Plotly marker symbol. */
  marker: string;
}

/**
 * Eight Okabe-Ito series, each with a unique dash + marker. Index this from 0;
 * callers cycle with `seriesEncoding(i)` for any number of series.
 *
 * Yellow (#f0e442) and grey (#999999) are darkened in light mode for AA on a
 * white plot background — mirroring `--series-7/8` in index.css.
 */
export const SERIES_PALETTE: readonly SeriesEncoding[] = [
  { color: '#0072b2', colorLight: '#0072b2', dash: 'solid', marker: 'circle' }, // blue
  { color: '#e69f00', colorLight: '#e69f00', dash: 'dash', marker: 'square' }, // orange
  { color: '#009e73', colorLight: '#009e73', dash: 'dot', marker: 'diamond' }, // bluish green
  { color: '#cc79a7', colorLight: '#cc79a7', dash: 'dashdot', marker: 'triangle-up' }, // reddish purple
  { color: '#56b4e9', colorLight: '#56b4e9', dash: 'longdash', marker: 'cross' }, // sky blue
  { color: '#d55e00', colorLight: '#d55e00', dash: 'longdashdot', marker: 'x' }, // vermillion
  { color: '#f0e442', colorLight: '#b8a700', dash: 'dash', marker: 'star' }, // yellow
  { color: '#999999', colorLight: '#777777', dash: 'dot', marker: 'hexagon' }, // grey
] as const;

/** Pure colour list (cycled) for places that only need a colourway. */
export const SERIES_COLORWAY: readonly string[] = SERIES_PALETTE.map((s) => s.color);
export const SERIES_COLORWAY_LIGHT: readonly string[] = SERIES_PALETTE.map((s) => s.colorLight);

/** Resolve the full encoding for series index `i` (wraps the 8-entry palette). */
export function seriesEncoding(i: number): SeriesEncoding {
  const n = SERIES_PALETTE.length;
  const idx = ((i % n) + n) % n;
  return SERIES_PALETTE[idx];
}

/** Theme-aware colour for series index `i`. */
export function seriesColor(i: number, isDark: boolean): string {
  const e = seriesEncoding(i);
  return isDark ? e.color : e.colorLight;
}

/** The active colourway for the theme (used for Plotly `layout.colorway`). */
export function seriesColorway(isDark: boolean): readonly string[] {
  return isDark ? SERIES_COLORWAY : SERIES_COLORWAY_LIGHT;
}

// ---------------------------------------------------------------------------
// Semantic chart colours
// ---------------------------------------------------------------------------

export interface PlotThemeColors {
  /** Plot area background (transparent so the card surface shows through). */
  background: string;
  /** Paper / surrounding area background. */
  paper: string;
  /** Primary text / axis colour. */
  text: string;
  /** Muted text (axis titles, secondary labels). */
  textMuted: string;
  /** Subtle gridline colour. */
  grid: string;
  /** Zeroline colour (slightly stronger than grid). */
  zeroline: string;
  /** Legend panel background. */
  legendBg: string;
  /** Bold "actual" series colour (on-surface). */
  actual: string;
  /** Glow/shadow colour beneath the actual line. */
  actualShadow: string;
  /** Status roles. */
  pass: string;
  warn: string;
  fail: string;
  /** Train/test split-line colour. */
  splitLine: string;
}

export function getPlotThemeColors(isDark: boolean): PlotThemeColors {
  // Palette-aware: read the SAME live `--on-surface` / `--graticule` /
  // `--success` / … CSS custom properties off `document.documentElement` that
  // `getPlotlyThemeLayout` (`plotlyTheme.ts`) reads, instead of a hardcoded
  // isDark-only slate literal table. `data-orbital-theme` (the attribute these
  // tokens key off) is kept slaved to `isDark` by `useAppPalette`, so this is
  // strictly more specific than the old binary, not a divergent source of truth.
  const t = getPlotlyThemeTokens();
  const semantic = getPlotlySemanticColors();

  return {
    background: t.plot,
    paper: t.paper,
    text: t.text,
    textMuted: t.textMuted,
    grid: t.grid,
    zeroline: t.zeroline,
    // Translucent overlays: no dedicated palette token, still light/dark-keyed.
    legendBg: isDark ? 'rgba(15, 23, 42, 0.85)' : 'rgba(255, 255, 255, 0.9)',
    actual: t.text,
    actualShadow: isDark ? 'rgba(226, 232, 240, 0.18)' : 'rgba(30, 41, 59, 0.12)',
    pass: semantic.positive,
    warn: semantic.warning,
    fail: semantic.negative,
    splitLine: t.textMuted,
  };
}

/** Status-role colour ('pass'|'warn'|'fail') for the active theme. */
export function statusColor(role: 'pass' | 'warn' | 'fail', isDark: boolean): string {
  const c = getPlotThemeColors(isDark);
  return role === 'pass' ? c.pass : role === 'warn' ? c.warn : c.fail;
}

// ---------------------------------------------------------------------------
// Legend conventions (CD-6)
// ---------------------------------------------------------------------------

export type LegendConvention = 'right-vertical' | 'bottom-horizontal' | 'none';

function legendFor(
  convention: LegendConvention,
  c: PlotThemeColors
): { showlegend: boolean; legend?: Partial<Plotly.Legend> } {
  if (convention === 'none') return { showlegend: false };
  if (convention === 'bottom-horizontal') {
    return {
      showlegend: true,
      legend: {
        orientation: 'h',
        x: 0.5,
        xanchor: 'center',
        y: -0.18,
        font: { color: c.text, size: 12 },
        bgcolor: 'transparent',
      },
    };
  }
  // right-vertical (default for multi-series time series)
  return {
    showlegend: true,
    legend: {
      orientation: 'v',
      x: 1.02,
      xanchor: 'left',
      y: 1,
      font: { color: c.text, size: 12 },
      bgcolor: c.legendBg,
      bordercolor: c.grid,
      borderwidth: 0,
    },
  };
}

// ---------------------------------------------------------------------------
// The shared theme — spread into every chart's layout
// ---------------------------------------------------------------------------

export interface PlotThemeOptions {
  /** Legend convention; multi-series time-series use right-vertical, ≤3-series
   *  diagnostics use bottom-horizontal. Default: right-vertical. */
  legend?: LegendConvention;
  /** Honour `prefers-reduced-motion`: when true, disable Plotly transitions
   *  (CD-10 / roadmap §2.7). Callers pass the resolved reduced-motion flag. */
  reducedMotion?: boolean;
  /** Override the default margins. */
  margin?: Partial<Plotly.Margin>;
  /** Hover mode (default 'closest'; time series often want 'x unified'). */
  hovermode?: Plotly.Layout['hovermode'];
}

/**
 * The canonical Plotly layout fragment. Every chart does:
 *   `layout={{ ...plotTheme(isDark, opts), title, xaxis: {...plotTheme(isDark).xaxis, title} }}`
 * Only data + title (+ axis titles) differ between charts.
 */
export function plotTheme(
  isDark: boolean,
  opts: PlotThemeOptions = {}
): Partial<Plotly.Layout> {
  const c = getPlotThemeColors(isDark);
  const legend = legendFor(opts.legend ?? 'right-vertical', c);

  const axisCommon: Partial<Plotly.LayoutAxis> = {
    gridcolor: c.grid,
    linecolor: c.grid,
    zerolinecolor: c.zeroline,
    zeroline: false, // single-zeroline policy: charts that need it opt in
    automargin: true,
    title: { font: { color: c.textMuted, size: 12 } },
  };

  return {
    paper_bgcolor: c.paper,
    plot_bgcolor: c.background,
    font: { color: c.text, size: 12, family: "'Inter', system-ui, sans-serif" },
    colorway: seriesColorway(isDark) as string[],
    xaxis: { ...axisCommon },
    yaxis: { ...axisCommon },
    margin: opts.margin ?? { l: 60, r: 24, t: 32, b: 44 },
    autosize: true,
    hovermode: opts.hovermode ?? 'closest',
    ...legend,
    // Reduced motion: zero the transition so filter changes don't animate.
    transition: opts.reducedMotion
      ? { duration: 0 }
      : { duration: 200, easing: 'cubic-in-out' },
  };
}

// ---------------------------------------------------------------------------
// Title row below the modebar
// ---------------------------------------------------------------------------

/**
 * Plotly pins the modebar (zoom / pan / reset) to the figure's top-right
 * corner, inside the top margin, where a default title also sits. A chart with
 * the modebar on reserves two rows in its top margin: the modebar row, then
 * the title row. This is the smallest top margin that keeps them apart.
 */
export const MODEBAR_TITLE_MARGIN_TOP = 64;

/** Top margin of an untitled chart with the modebar on: the modebar row alone. */
export const MODEBAR_MARGIN_TOP = 36;

/**
 * Modebar for charts inside a card: box/lasso select do nothing on these
 * charts, and dropping them keeps the zoom / pan / reset row on one line at
 * phone width.
 */
export function cardPlotConfig(
  overrides: Partial<Plotly.Config> = {},
): Partial<Plotly.Config> {
  return plotConfig({
    modeBarButtonsToRemove: ['lasso2d', 'select2d'],
    ...overrides,
  } as Partial<Plotly.Config>);
}

/**
 * Break a long category label (a predictor name such as
 * `brent_cracking_nw_europe` or `country[T.Denmark]`) into lines of at most
 * `maxChars` for a Plotly tick label, after `_` or a space and before
 * `[` where possible, so a narrow chart keeps its plot area instead of
 * clipping the label.
 */
export function wrapAxisLabel(label: string, maxChars = 16): string {
  if (label.length <= maxChars) return label;
  const parts = label.split(/(?<=[_ ])|(?=\[)/);
  const lines: string[] = [];
  let line = '';
  for (const part of parts) {
    if (line && (line + part).length > maxChars) {
      lines.push(line);
      line = '';
    }
    let rest = part;
    while (rest.length > maxChars) {
      lines.push(rest.slice(0, maxChars));
      rest = rest.slice(maxChars);
    }
    line += rest;
  }
  if (line) lines.push(line);
  return lines.join('<br>');
}

/** Smallest text size for chart ticks, legends and annotations. */
export const CHART_TEXT_SIZE = 12;

/**
 * A chart title in its own row directly above the plot area, below the
 * modebar row. Use with a top margin of at least `MODEBAR_TITLE_MARGIN_TOP`.
 */
export function titleBelowModebar(
  text: string,
  font?: Partial<Plotly.Font>,
): Partial<Plotly.TitleOptions> {
  return {
    text,
    ...(font ? { font } : {}),
    x: 0.5,
    xref: 'container',
    xanchor: 'center',
    y: 1,
    yref: 'paper',
    yanchor: 'bottom',
    pad: { b: 10 },
  };
}

/** Default Plotly `config` shared by SafePlot charts. */
export function plotConfig(
  overrides: Partial<Plotly.Config> = {}
): Partial<Plotly.Config> {
  return {
    displayModeBar: true,
    displaylogo: false,
    responsive: true,
    ...overrides,
  };
}
