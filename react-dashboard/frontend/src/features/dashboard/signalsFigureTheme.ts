/**
 * Fit a server-drawn signals figure to the dashboard: the active palette's
 * colours instead of the server template's, and a layout that suits a chart
 * drawn at the width of its card. Kept out of the component module so that
 * file only exports components.
 */
type LooseRecord = Record<string, unknown>;

const AXIS_COLOUR_KEYS = ['gridcolor', 'zerolinecolor', 'linecolor', 'tickcolor'] as const;

/** Legend keys that place it; the docked legend sets its own. */
const LEGEND_POSITION_KEYS = ['x', 'y', 'xanchor', 'yanchor', 'xref', 'yref', 'orientation'] as const;

/** Trace types whose single line or marker colour is a series colour. */
const SERIES_TRACE_TYPES = new Set(['scatter', 'scattergl', 'bar', 'histogram']);

const DEFAULT_MARGIN = { l: 50, r: 20, t: 50, b: 40 } as const;

/** Top margin of a plot drawn without its title: room for Plotly's mode bar only. */
const TITLELESS_TOP_MARGIN = 36;

/** A period written as its first and last day, e.g. a week: `2021-06-28/2021-07-04`. */
const DATE_RANGE = /^(\d{4}-\d{2}-\d{2})\/\d{4}-\d{2}-\d{2}$/;

/** Most tick labels drawn on an axis of date ranges; they are rotated, so each needs about a line of height in width. */
const MAX_RANGE_TICKS = 8;

function isRecord(value: unknown): value is LooseRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Copy of `value` without `font.color` (also applied to nested `tickfont`/`title.font`). */
function withoutFontColour(value: unknown): unknown {
  if (!isRecord(value)) return value;
  const next: LooseRecord = { ...value };
  if (isRecord(next.font)) {
    const { color: _c, ...font } = next.font as LooseRecord;
    void _c;
    next.font = font;
  }
  if (isRecord(next.tickfont)) {
    const { color: _c, ...tickfont } = next.tickfont as LooseRecord;
    void _c;
    next.tickfont = tickfont;
  }
  if (isRecord(next.title)) next.title = withoutFontColour(next.title);
  return next;
}

/**
 * H-P1-71: the server draws the figure with its own template, so its font and
 * grid colours do not follow the active palette. Drop those colour keys (keep
 * everything else: titles, ranges, shapes) so SafePlot's themed base layout
 * supplies them and a light/dark switch recolours the chart.
 *
 * The server's fixed pixel `width` is dropped too: the chart sizes to its card
 * (autosize plus the resize handler) instead of overflowing it. At card width a
 * legend placed inside the plot would cover the lines, so the legend docks
 * along the bottom of the figure, and each x axis reserves room for its tick
 * labels and title so neither is clipped nor drawn over the other.
 *
 * `lineColour` replaces the fixed colour of reference lines (shapes), which
 * the server draws in black and which would vanish on a dark plot.
 */
export function themeServerLayout(layout: unknown, lineColour?: string): LooseRecord {
  const src = isRecord(layout) ? layout : {};
  const {
    template: _template,
    paper_bgcolor: _paper,
    plot_bgcolor: _plot,
    colorway: _colorway,
    width: _width,
    ...rest
  } = src;
  void _template;
  void _paper;
  void _plot;
  void _colorway;
  void _width;
  const next: LooseRecord = { ...rest };
  if (isRecord(src.font)) {
    const { color: _fontColour, ...font } = src.font;
    void _fontColour;
    next.font = font;
  }
  const legend: LooseRecord = isRecord(src.legend) ? { ...(withoutFontColour(src.legend) as LooseRecord) } : {};
  for (const key of LEGEND_POSITION_KEYS) delete legend[key];
  next.legend = { ...legend, orientation: 'h', yref: 'container', y: 0, yanchor: 'bottom', x: 0, xanchor: 'left' };
  next.title = withoutFontColour(src.title);
  for (const key of Object.keys(src)) {
    if (/^(x|y)axis\d*$/.test(key) && isRecord(src[key])) {
      const axis: LooseRecord = withoutFontColour(src[key]) as LooseRecord;
      for (const k of AXIS_COLOUR_KEYS) delete axis[k];
      if (isRecord(axis.title)) axis.title = withoutFontColour(axis.title);
      if (key.startsWith('x')) axis.automargin = true;
      next[key] = axis;
    }
  }
  if (!isRecord(next.xaxis)) next.xaxis = { automargin: true };
  // Plotly's default margins (100px above, 80px either side) leave little of a card-sized chart for the plot.
  if (!isRecord(src.margin)) next.margin = { ...DEFAULT_MARGIN };
  if (isRecord(next.yaxis)) next.yaxis = { ...next.yaxis, automargin: true };
  if (Array.isArray(src.shapes)) {
    next.shapes = src.shapes.map((shape: unknown) => {
      if (!isRecord(shape) || !isRecord(shape.line) || shape.line.color === undefined) return shape;
      const { color: _c, ...line } = shape.line;
      void _c;
      return { ...shape, line: lineColour ? { ...line, color: lineColour } : line };
    });
  }
  for (const key of Object.keys(next)) if (next[key] === undefined) delete next[key];
  return next;
}

/**
 * The server gives each line or bar series one fixed colour chosen for a white
 * page; on a dark plot the darkest of them cannot be seen. Drop those single
 * colours so the active palette's series colours apply. Colour scales and
 * per-point colour arrays (heatmaps, coloured markers) are data and stay.
 */
export function themeServerTraces(data: readonly unknown[]): unknown[] {
  return data.map((trace) => {
    if (!isRecord(trace)) return trace;
    const type = typeof trace.type === 'string' ? trace.type : 'scatter';
    if (!SERIES_TRACE_TYPES.has(type)) return trace;
    const next: LooseRecord = { ...trace };
    for (const key of ['line', 'marker'] as const) {
      const part = next[key];
      if (isRecord(part) && typeof part.color === 'string') {
        const { color: _c, ...others } = part;
        void _c;
        next[key] = others;
      }
    }
    return next;
  });
}

/**
 * Tick settings for x axes whose categories are date ranges. Written out in
 * full (21 characters, rotated) the labels take more height than the plot at
 * card size, so each tick shows the first day only and at most
 * `MAX_RANGE_TICKS` are drawn. The data, and so the hover text, keep the range.
 */
function dateRangeTicks(data: readonly unknown[]): Record<string, { tickvals: string[]; ticktext: string[] }> {
  const out: Record<string, { tickvals: string[]; ticktext: string[] }> = {};
  for (const trace of data) {
    if (!isRecord(trace) || !Array.isArray(trace.x) || trace.x.length === 0) continue;
    const values = Array.from(new Set(trace.x as unknown[]));
    if (!values.every((v): v is string => typeof v === 'string' && DATE_RANGE.test(v))) continue;
    const step = Math.ceil(values.length / MAX_RANGE_TICKS);
    const shown = values.filter((_, i) => i % step === 0);
    const axis = typeof trace.xaxis === 'string' ? trace.xaxis.replace(/^x/, 'xaxis') : 'xaxis';
    out[axis] = { tickvals: shown, ticktext: shown.map((v) => v.replace(DATE_RANGE, '$1')) };
  }
  return out;
}

/** A server figure ready for SafePlot: themed traces and a layout fitted to the card. */
export function themeServerFigure(
  figure: { data: readonly unknown[]; layout?: unknown },
  lineColour?: string,
): { data: unknown[]; layout: LooseRecord; title: string | null } {
  const layout = themeServerLayout(figure.layout, lineColour);
  // Plotly cannot wrap a figure title, so a long one is cut off in a narrow card.
  // It is handed back for the card's caption, which wraps, and left off the plot.
  const served = layout.title;
  const text = typeof served === 'string' ? served : isRecord(served) ? served.text : null;
  const title = typeof text === 'string' && text.trim() ? text.trim() : null;
  delete layout.title;
  if (isRecord(layout.margin) && typeof layout.margin.t === 'number') {
    layout.margin = { ...layout.margin, t: Math.min(layout.margin.t, TITLELESS_TOP_MARGIN) };
  }
  for (const [axis, ticks] of Object.entries(dateRangeTicks(figure.data))) {
    layout[axis] = { ...(isRecord(layout[axis]) ? layout[axis] : { automargin: true }), ...ticks };
  }
  return { data: themeServerTraces(figure.data), layout, title };
}
