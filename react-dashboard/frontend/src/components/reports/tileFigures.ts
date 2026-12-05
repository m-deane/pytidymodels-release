/**
 * Plotly figures for the report tiles that have no shared chart component.
 *
 * Each builder is a pure function of the rows a tile shows. It returns the
 * traces, the layout, a plain-text summary for screen readers and, when rows
 * were left out, a note that says how many. `null` means there is nothing to
 * plot. A missing value is `null` in a trace, never 0 and never NaN.
 *
 * Forecast, coefficient forest, Q-Q, ACF and the correlation heatmap are not
 * here: those tiles render the chart components the dashboard tabs use.
 */
import type { CoefficientRow, ModelStats, OutputRow } from '../../types/modelResults';
import { isUngroupedLabel } from '../../features/dashboard/modelDetailsHelpers';
import { shortenLabels } from '../../features/featureSelection/helpers';
import type { DatasetProfile, ProfileColumn, ProfileCorrelation } from './datasetProfile';
import {
  MAX_CHART_GROUPS,
  MAX_CHART_MODELS,
  MAX_GROUPED_COMPARISON_FITS,
  MAX_HEATMAP_FITS,
  POOLED_GROUP_LABEL,
  cutNote,
  fitLabel,
  type ReportScope,
} from './reportScope';
import { outputTimestamp } from '../../utils/outputDates';
import { minMax } from '../../utils/cellValues';
import { formatMda, isMdaMetric } from '../../utils/metricCalculations';
import { metricTitle } from '../../utils/metricLabels';

export interface TileFigure {
  data: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
  /** What the chart shows, in words. */
  summary: string;
  /** Rows left out of the chart, when any were. */
  note?: string;
}

type Labeller = (modelId: string) => string;

/**
 * A horizontal legend in its own row between the modebar and the plot. The
 * modebar is pinned to the top-right corner, so the top margin holds two rows.
 */
const legendAbovePlot: Partial<Plotly.Layout> = {
  legend: { orientation: 'h', x: 0, xanchor: 'left', y: 1, yanchor: 'bottom' },
  margin: { t: 68 },
};

const ACCENT = '#10b981';
const SECONDARY = '#3b82f6';
const NEGATIVE = '#ef4444';
const MUTED = '#94a3b8';
const SERIES = ['#10b981', '#3b82f6', '#a855f7', '#f59e0b', '#ef4444', '#14b8a6', '#6366f1', '#ec4899'];

/** Test metrics the heatmap can show, in column order. */
export const HEATMAP_METRICS = ['test_rmse', 'test_mae', 'test_mape', 'test_smape', 'test_rsq', 'test_mda'];
const HIGHER_IS_BETTER = new Set(['test_rsq', 'test_mda', 'train_rsq', 'train_mda', 'cv_rsq', 'cv_mda']);

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);

function metricOf(row: ModelStats, field: string): number | null {
  const value = (row as unknown as Record<string, unknown>)[field];
  return finite(value) ? value : null;
}

/** "test_rmse" -> "Test RMSE" (the shared names in utils/metricLabels). */
export function metricLabel(field: string): string {
  return metricTitle(field);
}

function shortMetric(field: string): string {
  const name = field.replace(/^(test|train|cv)_/, '');
  return name === 'rsq' ? 'R2' : name.toUpperCase();
}

function fmt(value: number | null, digits = 4): string {
  return value === null ? '--' : value.toFixed(digits);
}

/** A metric value as shown: an MDA through the shared formatter, the rest as plain numbers. */
function fmtMetric(field: string, value: number | null, digits = 4): string {
  if (value === null) return '--';
  return isMdaMetric(field) ? formatMda(value) : value.toFixed(digits);
}

const joinNotes = (...notes: Array<string | null | undefined>): string | undefined => {
  const kept = notes.filter((n): n is string => !!n);
  return kept.length > 0 ? `${kept.join('. ')}.` : undefined;
};

function timeOf(date: OutputRow['date']): number | null {
  if (!date) return null;
  const time = new Date(date).getTime();
  return Number.isNaN(time) ? null : time;
}

/** Rows in date order; rows without a usable date keep their place at the start. */
export function sortByDate<Row extends { date?: string | Date }>(rows: Row[]): Row[] {
  return rows
    .map((row, index) => ({ row, index, time: timeOf(row.date) }))
    .sort((a, b) => (a.time ?? -Infinity) - (b.time ?? -Infinity) || a.index - b.index)
    .map((entry) => entry.row);
}

/** Finite residuals of the rows, in row order. */
export function finiteResiduals(rows: OutputRow[]): number[] {
  return rows.map((row) => row.residuals).filter(finite);
}

// ---------------------------------------------------------------------------
// One fit
// ---------------------------------------------------------------------------

export function residualHistogramFigure(rows: OutputRow[]): TileFigure | null {
  const residuals = finiteResiduals(rows);
  if (residuals.length === 0) return null;
  return {
    data: [
      {
        x: residuals,
        type: 'histogram',
        nbinsx: 20,
        marker: { color: ACCENT, opacity: 0.75 },
        name: 'Residuals',
        hovertemplate: 'Residual %{x}<br>%{y} rows<extra></extra>',
      } as Plotly.Data,
    ],
    layout: {
      xaxis: { title: { text: 'Residual' } },
      yaxis: { title: { text: 'Rows' } },
      showlegend: false,
      bargap: 0.05,
    },
    summary: `Histogram of ${residuals.length} residuals, from ${fmt(minMax(residuals)?.min ?? NaN, 2)} to ${fmt(minMax(residuals)?.max ?? NaN, 2)}.`,
  };
}

export function actualVsFittedFigure(rows: OutputRow[]): TileFigure | null {
  const points = rows.filter((row) => finite(row.actuals) && finite(row.fitted));
  if (points.length === 0) return null;
  const all = points.flatMap((row) => [row.actuals, row.fitted]);
  const { min: lo, max: hi } = minMax(all) ?? { min: 0, max: 0 };
  return {
    data: [
      {
        x: points.map((row) => row.actuals),
        y: points.map((row) => row.fitted),
        type: 'scatter',
        mode: 'markers',
        marker: { color: ACCENT, size: 5, opacity: 0.6 },
        name: 'Rows',
        hovertemplate: 'Actual %{x:.4f}<br>Fitted %{y:.4f}<extra></extra>',
      },
      {
        x: [lo, hi],
        y: [lo, hi],
        type: 'scatter',
        mode: 'lines',
        line: { color: MUTED, width: 1, dash: 'dash' },
        name: 'Fitted = actual',
        hoverinfo: 'skip',
      },
    ],
    layout: {
      xaxis: { title: { text: 'Actual' } },
      yaxis: { title: { text: 'Fitted' } },
      showlegend: false,
    },
    summary: `Fitted against actual for ${points.length} rows, with the line where fitted equals actual.`,
  };
}

export function residualsVsFittedFigure(rows: OutputRow[]): TileFigure | null {
  const points = rows.filter((row) => finite(row.fitted) && finite(row.residuals));
  if (points.length === 0) return null;
  const fitted = points.map((row) => row.fitted);
  return {
    data: [
      {
        x: fitted,
        y: points.map((row) => row.residuals),
        type: 'scatter',
        mode: 'markers',
        marker: { color: ACCENT, size: 5, opacity: 0.6 },
        name: 'Rows',
        hovertemplate: 'Fitted %{x:.4f}<br>Residual %{y:.4f}<extra></extra>',
      },
      {
        x: [minMax(fitted)?.min ?? 0, minMax(fitted)?.max ?? 0],
        y: [0, 0],
        type: 'scatter',
        mode: 'lines',
        line: { color: MUTED, width: 1, dash: 'dash' },
        name: 'Zero',
        hoverinfo: 'skip',
      },
    ],
    layout: {
      xaxis: { title: { text: 'Fitted' } },
      yaxis: { title: { text: 'Residual' } },
      showlegend: false,
    },
    summary: `Residuals against fitted values for ${points.length} rows, with the zero line.`,
  };
}

export function timeSeriesFigure(rows: OutputRow[]): TileFigure | null {
  const ordered = sortByDate(rows).filter((row) => finite(row.actuals));
  if (ordered.length === 0) return null;
  const dated = ordered.every((row) => timeOf(row.date) !== null);
  const x = dated ? ordered.map((row) => outputTimestamp(row.date) ?? '') : ordered.map((_, i) => i + 1);
  const y = ordered.map((row) => row.actuals);
  return {
    data: [
      {
        x,
        y,
        type: 'scatter',
        mode: 'lines',
        line: { color: ACCENT, width: 2 },
        fill: 'tozeroy',
        fillcolor: 'rgba(16, 185, 129, 0.12)',
        name: 'Actual',
        hovertemplate: '%{x}<br>%{y:.4f}<extra></extra>',
      },
    ],
    layout: {
      xaxis: { title: { text: dated ? 'Date' : 'Observation' } },
      yaxis: { title: { text: 'Actual' }, rangemode: 'normal' },
      showlegend: false,
    },
    summary: `Actual values over ${ordered.length} rows, from ${fmt(minMax(y)?.min ?? NaN, 2)} to ${fmt(minMax(y)?.max ?? NaN, 2)}.`,
  };
}

const isIntercept = (variable: string) => /^(intercept|\(intercept\)|const|_cons)$/i.test(variable.trim());

/** The ten largest drivers of one fit, by absolute coefficient or importance. */
export function featureImportanceRows(rows: CoefficientRow[]): Array<{ variable: string; value: number }> {
  const byVariable = new Map<string, number>();
  for (const row of rows) {
    if (!row.variable || isIntercept(row.variable) || !finite(row.coefficient)) continue;
    const value = Math.abs(row.coefficient);
    if (value > (byVariable.get(row.variable) ?? -1)) byVariable.set(row.variable, value);
  }
  return [...byVariable.entries()]
    .map(([variable, value]) => ({ variable, value }))
    .sort((a, b) => b.value - a.value);
}

export function featureImportanceFigure(rows: CoefficientRow[], isImportance: boolean): TileFigure | null {
  const all = featureImportanceRows(rows);
  if (all.length === 0) return null;
  const top = all.slice(0, 10);
  const axis = isImportance ? 'Importance' : '|Coefficient|';
  return {
    data: [
      {
        y: top.map((d) => d.variable).reverse(),
        x: top.map((d) => d.value).reverse(),
        type: 'bar',
        orientation: 'h',
        marker: { color: ACCENT, opacity: 0.85 },
        hovertemplate: `%{y}<br>${axis} %{x:.4f}<extra></extra>`,
      },
    ],
    layout: {
      xaxis: { title: { text: axis } },
      yaxis: { automargin: true },
      showlegend: false,
    },
    summary: `${axis} of ${top.map((d) => `${d.variable} ${fmt(d.value)}`).join(', ')}.`,
    note: joinNotes(cutNote(top.length, all.length, 'variables')),
  };
}

// ---------------------------------------------------------------------------
// Several fits
// ---------------------------------------------------------------------------

interface FitRow {
  row: ModelStats;
  modelLabel: string;
  group: string | null;
}

function fitRows(stats: ModelStats[], label: Labeller): FitRow[] {
  const seen = new Set<string>();
  const out: FitRow[] = [];
  for (const row of stats) {
    if (!row.model_id) continue;
    const group = isUngroupedLabel(row.group) ? null : String(row.group);
    const key = `${row.model_id}\u0000${group ?? ''}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({ row, modelLabel: label(row.model_id), group });
  }
  return out;
}

/** How many different groups the fits belong to; pooled fits count as one. */
function distinctGroups(fits: FitRow[]): number {
  return new Set(fits.map((fit) => fit.group)).size;
}

/** One bar per model, one series per group. */
export function modelBarFigure(
  stats: ModelStats[],
  field: string,
  scope: ReportScope,
  label: Labeller,
): TileFigure | null {
  const fits = fitRows(stats, label);
  if (!fits.some((fit) => metricOf(fit.row, field) !== null)) return null;

  const allModels = [...new Set(fits.map((fit) => fit.modelLabel))];
  const models = allModels.slice(0, MAX_CHART_MODELS);
  const hasPooled = fits.some((fit) => fit.group === null);
  const allSeries: Array<string | null> = scope.grouped
    ? [...scope.groups, ...(hasPooled ? [null] : [])]
    : [null];
  const series = allSeries.slice(0, MAX_CHART_GROUPS);

  const named = scope.grouped;
  const title = metricLabel(field);
  const parts: string[] = [];
  const data: Plotly.Data[] = series.map((group, index) => {
    const byModel = new Map<string, number | null>();
    for (const fit of fits) {
      if (fit.group !== group || byModel.has(fit.modelLabel)) continue;
      byModel.set(fit.modelLabel, metricOf(fit.row, field));
    }
    const x = models.filter((model) => byModel.has(model));
    const y = x.map((model) => byModel.get(model) ?? null);
    const name = named ? group ?? POOLED_GROUP_LABEL : '';
    for (let i = 0; i < x.length; i += 1) {
      if (y[i] !== null) parts.push(`${x[i]}${named ? ` (${name})` : ''} ${fmtMetric(field, y[i])}`);
    }
    return {
      x,
      y,
      customdata: y.map((value) => fmtMetric(field, value)),
      type: 'bar',
      name,
      marker: { color: SERIES[index % SERIES.length] },
      hovertemplate: `%{x}${named ? `<br>${name}` : ''}<br>${title} %{customdata}<extra></extra>`,
    } as Plotly.Data;
  });

  return {
    data,
    layout: {
      barmode: 'group',
      xaxis: { tickangle: models.length > 4 ? -35 : 0, automargin: true },
      yaxis: { title: { text: title } },
      showlegend: named && data.length > 1,
      ...(named && data.length > 1 ? legendAbovePlot : {}),
    },
    summary: `${title} by model: ${parts.join(', ')}.`,
    note: joinNotes(
      cutNote(models.length, allModels.length, 'models'),
      cutNote(series.length, allSeries.length, 'groups'),
    ),
  };
}

/** Rows are fits, columns are test metrics; colour ranks a fit inside its group. */
export function metricHeatmapFigure(
  stats: ModelStats[],
  scope: ReportScope,
  label: Labeller,
  options: { cellText?: boolean } = {},
): TileFigure | null {
  const cellText = options.cellText ?? true;
  const allFits = fitRows(stats, label);
  const metrics = HEATMAP_METRICS.filter((metric) => allFits.some((fit) => metricOf(fit.row, metric) !== null));
  if (allFits.length === 0 || metrics.length === 0) return null;
  const fits = allFits.slice(0, MAX_HEATMAP_FITS);
  const showGroup = distinctGroups(fits) > 1;

  const z: Array<Array<number | null>> = [];
  const text: string[][] = [];
  for (const fit of fits) {
    const peers = fits.filter((other) => other.group === fit.group);
    const zRow: Array<number | null> = [];
    const textRow: string[] = [];
    for (const metric of metrics) {
      const value = metricOf(fit.row, metric);
      if (value === null) {
        zRow.push(null);
        textRow.push('');
        continue;
      }
      const values = peers.map((peer) => metricOf(peer.row, metric)).filter(finite);
      const lo = Math.min(...values);
      const hi = Math.max(...values);
      let goodness = 0.5;
      if (hi > lo) {
        goodness = HIGHER_IS_BETTER.has(metric) ? (value - lo) / (hi - lo) : (hi - value) / (hi - lo);
      }
      zRow.push(goodness);
      textRow.push(fmtMetric(metric, value, 3));
    }
    z.push(zRow);
    text.push(textRow);
  }

  const y = fits.map((fit) => fitLabel(fit.modelLabel, fit.group, showGroup));
  return {
    data: [
      {
        z,
        x: metrics.map(shortMetric),
        y,
        type: 'heatmap',
        zmin: 0,
        zmax: 1,
        colorscale: [
          [0, '#fee2e2'],
          [0.5, '#fef9c3'],
          [1, '#6ee7b7'],
        ],
        text: text as unknown as string[],
        // A narrow tile has no room for the numbers; they stay on hover.
        ...(cellText ? { texttemplate: '%{text}', textfont: { color: '#1e293b', size: 11 } } : {}),
        hovertemplate: '%{y}<br>%{x}: %{text}<extra></extra>',
        hoverongaps: false,
        xgap: 2,
        ygap: 2,
        showscale: false,
      } as Plotly.Data,
    ],
    layout: {
      xaxis: { automargin: true },
      yaxis: { autorange: 'reversed', automargin: true } as never,
      showlegend: false,
    },
    summary: `Test metrics per fit, greener is better${scope.groups.length > 1 ? ' within its group' : ''}: ${fits
      .map((_, i) => `${y[i]} ${metrics.map((m, j) => `${shortMetric(m)} ${text[i][j] || 'missing'}`).join(' ')}`)
      .join('; ')}.`,
    note: joinNotes(
      cutNote(fits.length, allFits.length, 'fits'),
      cellText ? null : 'Hover or tap a cell for its value',
    ),
  };
}

/** One bar cluster per fit, one bar per metric, each metric scaled to its largest value. */
export function groupedComparisonFigure(
  stats: ModelStats[],
  metrics: string[],
  label: Labeller,
): TileFigure | null {
  const allFits = fitRows(stats, label);
  const usable = metrics.filter((metric) => allFits.some((fit) => metricOf(fit.row, metric) !== null));
  if (allFits.length === 0 || usable.length === 0) return null;
  const fits = allFits.slice(0, MAX_GROUPED_COMPARISON_FITS);
  const showGroup = distinctGroups(fits) > 1;
  const x = fits.map((fit) => fitLabel(fit.modelLabel, fit.group, showGroup));

  const data: Plotly.Data[] = usable.map((metric, index) => {
    const values = fits.map((fit) => metricOf(fit.row, metric));
    const scale = Math.max(...values.filter(finite).map(Math.abs));
    return {
      x,
      y: values.map((value) => (value === null ? null : scale > 0 ? value / scale : 0)),
      customdata: values.map((value) => fmtMetric(metric, value)),
      type: 'bar',
      name: shortMetric(metric),
      marker: { color: SERIES[index % SERIES.length] },
      hovertemplate: `%{x}<br>${metricLabel(metric)} %{customdata}<extra></extra>`,
    } as Plotly.Data;
  });

  return {
    data,
    layout: {
      barmode: 'group',
      xaxis: { tickangle: fits.length > 3 ? -35 : 0, automargin: true },
      yaxis: { title: { text: 'Share of largest value' }, zeroline: true },
      showlegend: true,
      ...legendAbovePlot,
    },
    summary: `Metrics per fit: ${fits
      .map((fit, i) => `${x[i]} ${usable.map((m) => `${shortMetric(m)} ${fmtMetric(m, metricOf(fit.row, m))}`).join(' ')}`)
      .join('; ')}.`,
    note: joinNotes(cutNote(fits.length, allFits.length, 'fits')),
  };
}

/** The three lowest test RMSE fits of one group, drawn 2nd, 1st, 3rd. */
export function podiumFigure(stats: ModelStats[], label: Labeller): TileFigure | null {
  const fits = fitRows(stats, label);
  if (fits.length === 0) return null;
  const ranked = [...fits]
    .sort((a, b) => (metricOf(a.row, 'test_rmse') ?? Infinity) - (metricOf(b.row, 'test_rmse') ?? Infinity))
    .slice(0, 3);
  const places = ['1st', '2nd', '3rd'];
  const heights = [3, 2, 1];
  const colors = ['#f5c518', '#b8c0cc', '#cd7f32'];
  const order = [1, 0, 2].filter((rank) => rank < ranked.length);
  return {
    data: [
      {
        x: order.map((rank) => places[rank]),
        y: order.map((rank) => heights[rank]),
        type: 'bar',
        marker: { color: order.map((rank) => colors[rank]) },
        text: order.map(
          (rank) =>
            `<b>${ranked[rank].modelLabel}</b><br>RMSE ${fmt(metricOf(ranked[rank].row, 'test_rmse'), 3)}<br>R2 ${fmt(metricOf(ranked[rank].row, 'test_rsq'), 3)}`,
        ),
        textposition: 'inside',
        insidetextanchor: 'middle',
        textfont: { color: '#1e293b', size: 12 },
        hovertemplate: '%{x}<br>%{text}<extra></extra>',
      } as Plotly.Data,
    ],
    layout: {
      xaxis: { type: 'category' },
      yaxis: { visible: false, range: [0, 3.2] },
      showlegend: false,
      bargap: 0.15,
    },
    summary: `Lowest test RMSE: ${ranked
      .map(
        (fit, rank) =>
          `${places[rank]} ${fit.modelLabel}, RMSE ${fmt(metricOf(fit.row, 'test_rmse'), 3)}, R2 ${fmt(metricOf(fit.row, 'test_rsq'), 3)}`,
      )
      .join('; ')}.`,
  };
}

// ---------------------------------------------------------------------------
// Dataset
// ---------------------------------------------------------------------------

export function distributionFigure(column: ProfileColumn | undefined): TileFigure | null {
  const histogram = column?.histogram;
  if (!column || !histogram || histogram.counts.length === 0) return null;
  const centers = histogram.counts.map((_, i) => (histogram.edges[i] + histogram.edges[i + 1]) / 2);
  const width = histogram.edges[1] - histogram.edges[0];
  const rows = histogram.counts.reduce((a, b) => a + b, 0);
  return {
    data: [
      {
        x: centers,
        y: histogram.counts,
        type: 'bar',
        width: width > 0 ? width * 0.95 : undefined,
        marker: { color: ACCENT, opacity: 0.8 },
        hovertemplate: 'Around %{x:.4g}<br>%{y} rows<extra></extra>',
      } as Plotly.Data,
    ],
    layout: {
      xaxis: { title: { text: column.name } },
      yaxis: { title: { text: 'Rows' } },
      showlegend: false,
    },
    summary: `Distribution of ${column.name} over ${rows} rows, from ${fmt(column.min, 2)} to ${fmt(column.max, 2)}, mean ${fmt(column.mean, 2)}.`,
  };
}

/** Columns of the correlation heatmap tile at most. */
export const MAX_HEATMAP_COLUMNS = 20;

/** Long-form pairs for the shared correlation heatmap. */
export function correlationPairs(
  correlation: ProfileCorrelation | null | undefined,
): { pairs: Array<{ var1: string; var2: string; correlation: number }>; shown: number; total: number } | null {
  if (!correlation || correlation.columns.length < 2) return null;
  const shown = Math.min(correlation.columns.length, MAX_HEATMAP_COLUMNS);
  const pairs: Array<{ var1: string; var2: string; correlation: number }> = [];
  for (let i = 0; i < shown; i += 1) {
    for (let j = 0; j < shown; j += 1) {
      pairs.push({ var1: correlation.columns[i], var2: correlation.columns[j], correlation: correlation.matrix[i][j] });
    }
  }
  return { pairs, shown, total: correlation.columns.length };
}

/** Pair names a compact Top Correlations chart can hold when the tile width is unknown. */
const COMPACT_PAIR_LABEL_CHARS = 40;

/**
 * "first / second", each name cut in the middle so the pair fits `maxChars`.
 * Two names that would read the same are cut where they differ.
 */
function pairLabel(first: string, second: string, maxChars: number): string {
  const each = Math.max(5, Math.floor((maxChars - 3) / 2));
  return shortenLabels([first, second], each).join(' / ');
}

/**
 * The strongest pairs by |r|. A narrow tile (`compact`) has no room for the
 * pair names beside the bars, so each name sits on its own line above its bar,
 * shortened to `labelChars` characters; hover keeps the full names.
 */
export function topCorrelationsFigure(
  correlation: ProfileCorrelation | null | undefined,
  options: { compact?: boolean; labelChars?: number } = {},
): TileFigure | null {
  if (!correlation || correlation.columns.length < 2) return null;
  const compact = options.compact ?? false;
  const labelChars = options.labelChars ?? COMPACT_PAIR_LABEL_CHARS;
  const pairs: Array<{ first: string; second: string; label: string; r: number }> = [];
  for (let i = 0; i < correlation.columns.length; i += 1) {
    for (let j = i + 1; j < correlation.columns.length; j += 1) {
      const [first, second] = [correlation.columns[i], correlation.columns[j]];
      pairs.push({ first, second, label: `${first} / ${second}`, r: correlation.matrix[i][j] });
    }
  }
  if (pairs.length === 0) return null;
  const top = [...pairs].sort((a, b) => Math.abs(b.r) - Math.abs(a.r)).slice(0, compact ? 6 : 10);
  // Drawn bottom-up, so the strongest pair is last.
  const drawn = [...top].reverse();
  const xaxis: Partial<Plotly.LayoutAxis> = {
    title: { text: 'Pearson r' },
    // Only the side of zero that has bars: ten positive pairs need no negative half.
    range: [top.some((p) => p.r < 0) ? -1 : 0, top.some((p) => p.r > 0) ? 1 : 0],
    zeroline: true,
  };
  const summary = `Strongest correlations: ${top.map((p) => `${p.label} ${p.r.toFixed(3)}`).join(', ')}.`;
  const note = joinNotes(cutNote(top.length, pairs.length, 'pairs'));

  if (compact) {
    // Each pair has a slot one unit tall: a thin bar in its lower part and the
    // name on the line above, starting at the left edge of the plot.
    return {
      data: [
        {
          y: drawn.map((_, i) => i - 0.27),
          x: drawn.map((p) => p.r),
          customdata: drawn.map((p) => p.label),
          type: 'bar',
          orientation: 'h',
          width: 0.3,
          marker: { color: drawn.map((p) => (p.r >= 0 ? ACCENT : SECONDARY)) },
          hovertemplate: '%{customdata}<br>r = %{x:.3f}<extra></extra>',
        } as Plotly.Data,
      ],
      layout: {
        xaxis,
        yaxis: { showticklabels: false, range: [-0.6, drawn.length - 0.4], zeroline: false, showgrid: false },
        margin: { l: 12 },
        showlegend: false,
        annotations: drawn.map((p, i) => ({
          text: pairLabel(p.first, p.second, labelChars),
          xref: 'paper',
          x: 0,
          xanchor: 'left',
          yref: 'y',
          y: i - 0.1,
          yanchor: 'bottom',
          showarrow: false,
          font: { size: 11 },
        })),
      },
      summary,
      note,
    };
  }

  return {
    data: [
      {
        y: drawn.map((p) => p.label),
        x: drawn.map((p) => p.r),
        type: 'bar',
        orientation: 'h',
        marker: { color: drawn.map((p) => (p.r >= 0 ? ACCENT : SECONDARY)) },
        hovertemplate: '%{y}<br>r = %{x:.3f}<extra></extra>',
      } as Plotly.Data,
    ],
    layout: { xaxis, yaxis: { automargin: true }, showlegend: false },
    summary,
    note,
  };
}

export function missingValuesFigure(profile: DatasetProfile): TileFigure | null {
  const all = profile.columns.filter((c) => c.missing > 0).sort((a, b) => b.missing - a.missing);
  if (all.length === 0) return null;
  const top = all.slice(0, 20);
  const share = (c: ProfileColumn) => (profile.rowsUsed > 0 ? (c.missing / profile.rowsUsed) * 100 : 0);
  return {
    data: [
      {
        y: top.map((c) => c.name).reverse(),
        x: top.map(share).reverse(),
        customdata: top.map((c) => c.missing).reverse(),
        type: 'bar',
        orientation: 'h',
        marker: { color: NEGATIVE, opacity: 0.7 },
        hovertemplate: '%{y}<br>%{customdata} rows missing (%{x:.1f}%)<extra></extra>',
      } as Plotly.Data,
    ],
    layout: {
      xaxis: { title: { text: '% of rows missing' }, rangemode: 'tozero' },
      yaxis: { automargin: true },
      showlegend: false,
    },
    summary: `Missing values: ${top.map((c) => `${c.name} ${c.missing} rows (${share(c).toFixed(1)}%)`).join(', ')}.`,
    note: joinNotes(cutNote(top.length, all.length, 'columns')),
  };
}

/**
 * A forecast block: the history the forecast starts from, the forecast and its
 * interval. The x values are the dates as the forecast returned them.
 */
export function scenarioForecastFigure(block: {
  dates: string[];
  predictions: number[];
  lower: Array<number | null> | null;
  upper: Array<number | null> | null;
  history: { dates: string[]; values: number[] };
  outcome: string | null;
  heldLast: boolean;
}): TileFigure | null {
  if (block.dates.length === 0) return null;
  const data: Plotly.Data[] = [];
  if (block.history.dates.length > 0) {
    data.push({
      x: block.history.dates,
      y: block.history.values,
      type: 'scatter',
      mode: 'lines',
      line: { color: MUTED, width: 1.5 },
      name: 'History',
      hovertemplate: '%{x}<br>%{y:.4f}<extra>History</extra>',
    });
  }
  const banded = block.lower !== null && block.upper !== null;
  if (banded) {
    data.push(
      {
        x: block.dates,
        y: block.upper ?? [],
        type: 'scatter',
        mode: 'lines',
        line: { width: 0 },
        hoverinfo: 'skip',
        showlegend: false,
        name: 'Upper',
      },
      {
        x: block.dates,
        y: block.lower ?? [],
        type: 'scatter',
        mode: 'lines',
        line: { width: 0 },
        fill: 'tonexty',
        fillcolor: 'rgba(16, 185, 129, 0.18)',
        hoverinfo: 'skip',
        name: 'Interval',
      },
    );
  }
  const name = block.heldLast ? 'Scenario forecast' : 'Forecast';
  data.push({
    x: block.dates,
    y: block.predictions,
    type: 'scatter',
    mode: 'lines+markers',
    line: { color: ACCENT, width: 2 },
    marker: { color: ACCENT, size: 4 },
    name,
    hovertemplate: `%{x}<br>%{y:.4f}<extra>${name}</extra>`,
  });
  const { min: low, max: high } = minMax(block.predictions) ?? { min: NaN, max: NaN };
  return {
    data,
    layout: {
      xaxis: { title: { text: 'Date' } },
      yaxis: { title: { text: block.outcome ?? 'Forecast' }, rangemode: 'normal' },
      showlegend: false,
    },
    summary:
      `${name} of ${block.outcome ?? 'the outcome'} for ${block.dates.length} periods, from ${block.dates[0]} to ` +
      `${block.dates[block.dates.length - 1]}, between ${fmt(low, 2)} and ${fmt(high, 2)}` +
      `${banded ? ', with its interval' : ''}${block.history.dates.length > 0 ? ', after the history it starts from' : ''}.`,
  };
}
