/**
 * ScatterExplorer - the scatter plot explorer shared by Data Exploration and
 * Model Details (Actual vs Fitted).
 *
 * Six controls: X Axis, Y Axis, Plot Type, Color By, Trendline and Facet By.
 * A control the chosen plot type cannot use is disabled and keeps its value.
 * Rows with a missing x or y are left out; categories are ordered by value.
 */
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react';
import { BarChart3 } from 'lucide-react';
import { SafePlot as Plot } from './SafePlot';
import {
  deepMergeLayout,
  getPlotlySemanticColors,
  getPlotlyThemeTokens,
  usePlotlyThemeLayout,
} from './plotlyTheme';
import { Select } from '../ui/Select';
import { minMax } from '../../utils/cellValues';
import { JointPlotChart } from './JointPlotChart';
import { RegressionPlotChart } from './RegressionPlotChart';
import { ContourPlotChart } from './ContourPlotChart';
import { HexbinPlotChart } from './HexbinPlotChart';
import { QuantileScatterChart } from './QuantileScatterChart';
import {
  PLOT_TYPE_OPTIONS,
  PLOT_TYPE_SUPPORT,
  TRENDLINE_OPTIONS,
  WEBGL_POINT_THRESHOLD,
  buildPoints,
  facetGrid,
  indicesByCategory,
  isFacetable,
  MAX_FACET_PANELS,
  lowessCurve,
  olsFit,
  pickPoints,
  quantileGroups,
  type ExplorerPoints,
  type ExplorerSplit,
  type PlotType,
  type Trendline,
} from './scatterExplorerData';

/** Panels supplied by the page (for example one snapshot per as-of date), offered under Facet By. */
export interface ExplorerPanelSource {
  value: string;
  label: string;
  /** One entry per panel; null while the panels are loading. */
  panels: Array<{ title: string; rows: Record<string, unknown>[] }> | null;
  /** Shown above the chart, e.g. which panels were chosen. */
  note?: string | null;
  error?: string | null;
  /** The columns the panel rows carry. Left out when they carry every column. */
  columns?: string[] | null;
}

export interface ScatterExplorerProps {
  rows: Record<string, unknown>[];
  /** Numeric columns offered for the axes. */
  columns: Array<{ value: string; label: string }>;
  defaultX?: string;
  defaultY?: string;
  /** Splits offered under Color By and Facet By. */
  splits: ExplorerSplit[];
  defaultColorBy?: string;
  panelSource?: ExplorerPanelSource | null;
  onFacetChange?: (value: string) => void;
  /**
   * The columns the explorer reads from panel rows for the current X Axis,
   * Y Axis and Color By; null when it may read any column. Called on mount and
   * whenever the set changes, so the page can load panels holding only these.
   */
  onPanelColumnsChange?: (columns: string[] | null) => void;
  /** A y = x reference line, drawn on the plain scatter of this pair of columns. */
  identityLine?: { x: string; y: string; name: string };
  plotConfig?: Partial<Plotly.Config>;
  /** Layout merged over the explorer's own (title, margins). */
  layout?: Partial<Plotly.Layout>;
  /** Shorter single plot for narrow portrait screens. */
  compact?: boolean;
}

const NONE = 'none';
const QUANTILE_CHOICES = [2, 3, 4, 5, 10];
const POINT_COLOR = '#10b981';
const IDENTITY_COLOR = '#ef4444';
/** Extra top margin a chart title needs above the facet panel titles. */
const TITLE_ROOM = 28;

const CATEGORY_FALLBACKS = [
  '#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6',
  '#ec4899', '#06b6d4', '#f97316', '#84cc16', '#6366f1',
  '#14b8a6', '#e11d48', '#a855f7', '#0ea5e9', '#d946ef',
  '#22c55e', '#eab308', '#64748b', '#fb923c', '#2dd4bf',
];

interface FigureOptions {
  xLabel: string;
  yLabel: string;
  colorLabel: string | null;
  trendline: Trendline;
  identityName: string | null;
  palette: string[];
  trendColor: string;
  text: string;
  compact: boolean;
  /** Facet panels per row: fewer on a narrow explorer. */
  facetColumns: number;
}

/** Facet panels per row for an explorer `width` pixels wide. */
function facetColumnsFor(width: number): number {
  return width < 560 ? 1 : width < 900 ? 2 : 3;
}

interface Figure {
  data: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
  height: number;
  faceted: boolean;
  /** Entries the legend lists; 0 when it is hidden. */
  legendEntries: number;
}

function markerType(pointCount: number): 'scatter' | 'scattergl' {
  return pointCount > WEBGL_POINT_THRESHOLD ? 'scattergl' : 'scatter';
}

/** Trend and reference line traces for one set of points. */
function lineTraces(
  points: ExplorerPoints,
  options: FigureOptions,
  color: string,
  axes: { xaxis?: string; yaxis?: string },
  inLegend: boolean,
): Plotly.Data[] {
  const traces: Plotly.Data[] = [];
  if (options.trendline === 'ols') {
    const fit = olsFit(points.x, points.y);
    if (fit) {
      traces.push({
        x: [fit.xMin, fit.xMax],
        y: [fit.slope * fit.xMin + fit.intercept, fit.slope * fit.xMax + fit.intercept],
        type: 'scatter',
        mode: 'lines',
        line: { color, width: 2, dash: 'dash' },
        name: inLegend ? `OLS (R²=${fit.r2.toFixed(3)})` : 'OLS',
        showlegend: inLegend,
        hovertemplate: `R² = ${fit.r2.toFixed(3)}<extra>OLS Trend</extra>`,
        ...axes,
      } as Plotly.Data);
    }
  } else if (options.trendline === 'lowess') {
    const curve = lowessCurve(points.x, points.y);
    if (curve) {
      traces.push({
        x: curve.x,
        y: curve.y,
        type: 'scatter',
        mode: 'lines',
        line: { color, width: 2 },
        name: 'LOWESS',
        showlegend: inLegend,
        hovertemplate: 'LOWESS<extra></extra>',
        ...axes,
      } as Plotly.Data);
    }
  }
  if (options.identityName) {
    const range = minMax(points.x);
    if (range) {
      traces.push({
        x: [range.min, range.max],
        y: [range.min, range.max],
        type: 'scatter',
        mode: 'lines',
        line: { color: IDENTITY_COLOR, dash: 'dash' },
        name: options.identityName,
        showlegend: inLegend,
        hoverinfo: 'skip',
        ...axes,
      } as Plotly.Data);
    }
  }
  return traces;
}

function singleFigure(points: ExplorerPoints, options: FigureOptions): Figure {
  const type = markerType(points.x.length);
  const useColor = points.colorCategories.length > 1;
  const hover = `${options.xLabel}: %{x:.3f}<br>${options.yLabel}: %{y:.3f}`;
  const data: Plotly.Data[] = [];
  if (useColor) {
    const groups = indicesByCategory(points.color, points.colorCategories);
    points.colorCategories.forEach((category, idx) => {
      const indices = groups.get(category) ?? [];
      data.push({
        x: indices.map((i) => points.x[i]),
        y: indices.map((i) => points.y[i]),
        type,
        mode: 'markers',
        marker: { color: options.palette[idx % options.palette.length], size: 5, opacity: 0.6 },
        name: category,
        hovertemplate: `${hover}<br>${options.colorLabel}: ${category}<extra></extra>`,
      } as Plotly.Data);
    });
  } else {
    data.push({
      x: points.x,
      y: points.y,
      type,
      mode: 'markers',
      marker: { color: POINT_COLOR, size: 5, opacity: 0.6 },
      name: 'data',
      hovertemplate: `${hover}<extra></extra>`,
    } as Plotly.Data);
  }
  data.push(...lineTraces(points, options, options.trendColor, {}, true));
  const showLegend = data.length > 1;
  const height = options.compact ? 280 : 420;
  return {
    data,
    height,
    faceted: false,
    legendEntries: showLegend ? data.length : 0,
    layout: {
      font: { size: 11 },
      xaxis: { title: { text: options.xLabel } },
      yaxis: { title: { text: options.yLabel } },
      margin: { l: 60, r: options.compact ? 16 : 30, t: 20, b: options.compact ? 72 : 50 },
      height,
      showlegend: showLegend,
    },
  };
}

function facetFigure(
  panels: Array<{ title: string; points: ExplorerPoints }>,
  colorCategories: string[],
  options: FigureOptions,
): Figure {
  const grid = facetGrid(panels.length, options.facetColumns);
  const total = panels.reduce((sum, panel) => sum + panel.points.x.length, 0);
  const type = markerType(total);
  const useColor = colorCategories.length > 1;
  const hover = `${options.xLabel}: %{x:.3f}<br>${options.yLabel}: %{y:.3f}`;
  const inLegend = new Set<string>();
  const data: Plotly.Data[] = [];
  // Plotly's layout typings do not cover numbered subplot axes.
  const layout: Record<string, unknown> = {
    font: { size: 10 },
    height: grid.height,
    showlegend: useColor,
    margin: { l: 50, r: 20, t: 30, b: 50 },
    // The gap between rows holds the tick labels of one row and the titles of the next.
    grid: { rows: grid.rows, columns: grid.columns, pattern: 'independent', xgap: 0.08, ygap: 0.26 },
    annotations: panels.map((panel, idx) => ({
      text: panel.title,
      xref: `x${idx === 0 ? '' : idx + 1} domain`,
      yref: `y${idx === 0 ? '' : idx + 1} domain`,
      x: 0.5,
      y: 1,
      yanchor: 'bottom',
      showarrow: false,
      font: { size: 11, color: options.text },
    })),
  };

  panels.forEach((panel, idx) => {
    const suffix = idx === 0 ? '' : String(idx + 1);
    const axes = { xaxis: `x${suffix}`, yaxis: `y${suffix}` };
    const panelColor = options.palette[idx % options.palette.length];
    if (useColor) {
      const groups = indicesByCategory(panel.points.color, colorCategories);
      colorCategories.forEach((category, colorIdx) => {
        const indices = groups.get(category) ?? [];
        if (indices.length === 0) return;
        const first = !inLegend.has(category);
        inLegend.add(category);
        data.push({
          x: indices.map((i) => panel.points.x[i]),
          y: indices.map((i) => panel.points.y[i]),
          type,
          mode: 'markers',
          marker: { color: options.palette[colorIdx % options.palette.length], size: 5, opacity: 0.6 },
          name: category,
          legendgroup: category,
          // Legend in category order, whichever panel a category first appears in.
          legendrank: 1000 + colorIdx,
          showlegend: first,
          hovertemplate: `${hover}<br>${options.colorLabel}: ${category}<br>${panel.title}<extra></extra>`,
          ...axes,
        } as Plotly.Data);
      });
    } else {
      data.push({
        x: panel.points.x,
        y: panel.points.y,
        type,
        mode: 'markers',
        marker: { color: panelColor, size: 5, opacity: 0.6 },
        name: panel.title,
        showlegend: false,
        hovertemplate: `${hover}<br>${panel.title}<extra></extra>`,
        ...axes,
      } as Plotly.Data);
    }
    data.push(...lineTraces(panel.points, options, useColor ? options.trendColor : panelColor, axes, false));
    layout[`xaxis${suffix}`] = {
      title: idx >= panels.length - grid.columns ? { text: options.xLabel, font: { size: 10 } } : undefined,
    };
    layout[`yaxis${suffix}`] = {
      title: idx % grid.columns === 0 ? { text: options.yLabel, font: { size: 10 } } : undefined,
    };
  });
  return {
    data,
    layout: layout as Partial<Plotly.Layout>,
    height: grid.height,
    faceted: true,
    legendEntries: useColor ? colorCategories.length : 0,
  };
}

function Message({ children, minHeight = 400 }: { children: ReactNode; minHeight?: number }) {
  return (
    <div className="flex items-center justify-center" style={{ minHeight }}>
      <span className="flex items-center text-[var(--text-muted)]">{children}</span>
    </div>
  );
}

export function ScatterExplorer({
  rows,
  columns,
  defaultX,
  defaultY,
  splits,
  defaultColorBy,
  panelSource,
  onFacetChange,
  onPanelColumnsChange,
  identityLine,
  plotConfig,
  layout: callerLayout,
  compact = false,
}: ScatterExplorerProps) {
  const idBase = useId();
  const { themeKey } = usePlotlyThemeLayout();
  const theme = useMemo(() => {
    const tokens = getPlotlyThemeTokens();
    return {
      text: tokens.text,
      palette: [...tokens.colorway, ...CATEGORY_FALLBACKS.slice(tokens.colorway.length)],
      trend: getPlotlySemanticColors().warning,
    };
    // Tokens are read off the live DOM; the palette key is what changes them.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [themeKey]);

  const [xChoice, setXChoice] = useState('');
  const [yChoice, setYChoice] = useState('');
  const [plotType, setPlotType] = useState<PlotType>('scatter');
  const [colorChoice, setColorChoice] = useState<string | null>(null);
  const [trendline, setTrendline] = useState<Trendline>('none');
  const [facetChoice, setFacetChoice] = useState(NONE);
  const [quantileCount, setQuantileCount] = useState(4);

  // Facet panels per row follow the explorer's own width.
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [facetColumns, setFacetColumns] = useState(3);
  useEffect(() => {
    const element = rootRef.current;
    if (!element || typeof ResizeObserver === 'undefined') return undefined;
    const observer = new ResizeObserver((entries) => {
      const width = entries[0]?.contentRect.width ?? 0;
      if (width > 0) setFacetColumns(facetColumnsFor(width));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const has = (value: string | undefined) => !!value && columns.some((c) => c.value === value);
  const xColumn = has(xChoice) ? xChoice : has(defaultX) ? (defaultX as string) : columns[0]?.value ?? '';
  const yColumn = has(yChoice)
    ? yChoice
    : has(defaultY)
      ? (defaultY as string)
      : (columns[1] ?? columns[0])?.value ?? '';
  const xLabel = columns.find((c) => c.value === xColumn)?.label ?? xColumn;
  const yLabel = columns.find((c) => c.value === yColumn)?.label ?? yColumn;

  const colorValue = (() => {
    const wanted = colorChoice ?? defaultColorBy ?? NONE;
    return splits.some((s) => s.value === wanted) ? wanted : NONE;
  })();
  const facetValue =
    splits.some((s) => s.value === facetChoice) || (panelSource && panelSource.value === facetChoice)
      ? facetChoice
      : NONE;

  const support = PLOT_TYPE_SUPPORT[plotType];
  const plotTypeLabel = PLOT_TYPE_OPTIONS.find((o) => o.value === plotType)?.label ?? plotType;
  const colorSplit = support.color ? splits.find((s) => s.value === colorValue) ?? null : null;
  const facetSplit = support.facet ? splits.find((s) => s.value === facetValue) ?? null : null;

  // What a panel row is read for: x, y and the colour split's columns. The
  // panel facet itself reads the row's position, not a column.
  const panelColumnsKey = useMemo(() => {
    if (!xColumn || !yColumn) return JSON.stringify([]);
    if (colorSplit && !colorSplit.columns) return JSON.stringify(null);
    return JSON.stringify([...new Set([xColumn, yColumn, ...(colorSplit?.columns ?? [])])]);
  }, [xColumn, yColumn, colorSplit]);
  const panelColumns = useMemo(() => JSON.parse(panelColumnsKey) as string[] | null, [panelColumnsKey]);
  useEffect(() => {
    onPanelColumnsChange?.(panelColumns);
  }, [onPanelColumnsChange, panelColumns]);

  // Panels loaded for another choice of columns count as still loading.
  const sourcePanels = useMemo(() => {
    if (!support.facet || !panelSource || panelSource.value !== facetValue) return null;
    const carried = panelSource.columns;
    const current = !carried || (panelColumns !== null && panelColumns.every((name) => carried.includes(name)));
    return current ? panelSource : { ...panelSource, panels: null, error: null };
  }, [support.facet, panelSource, facetValue, panelColumns]);

  // Points of the main table, with the colour and (column) facet categories.
  const points = useMemo(
    () => (xColumn && yColumn ? buildPoints(rows, xColumn, yColumn, colorSplit, facetSplit) : null),
    [rows, xColumn, yColumn, colorSplit, facetSplit],
  );

  // Points of the page-supplied panels, tagged with the panel they belong to.
  const sourcePoints = useMemo(() => {
    const panels = sourcePanels?.panels;
    if (!panels || !xColumn || !yColumn) return null;
    const allRows: Record<string, unknown>[] = [];
    const panelOfRow: number[] = [];
    panels.forEach((panel, idx) => {
      for (const row of panel.rows) {
        allRows.push(row);
        panelOfRow.push(idx);
      }
    });
    const byPanel: ExplorerSplit = {
      value: '__panel__',
      label: 'panel',
      categoryOf: (_row, index) => ({ label: panels[panelOfRow[index]].title, order: panelOfRow[index] }),
    };
    return buildPoints(allRows, xColumn, yColumn, colorSplit, byPanel);
  }, [sourcePanels, xColumn, yColumn, colorSplit]);

  const identityName =
    identityLine &&
    plotType === 'scatter' &&
    ((identityLine.x === xColumn && identityLine.y === yColumn) ||
      (identityLine.x === yColumn && identityLine.y === xColumn))
      ? identityLine.name
      : null;

  const figure = useMemo((): Figure | null => {
    if (plotType !== 'scatter') return null;
    const options: FigureOptions = {
      xLabel,
      yLabel,
      colorLabel: colorSplit?.label ?? null,
      trendline: support.trendline ? trendline : 'none',
      identityName,
      palette: theme.palette,
      trendColor: theme.trend,
      text: theme.text,
      compact,
      facetColumns,
    };
    const faceted = sourcePanels ? sourcePoints : points;
    if (!faceted || faceted.x.length === 0) return null;
    if ((sourcePanels || facetSplit) && isFacetable(faceted.facetCategories.length)) {
      const groups = indicesByCategory(faceted.facet, faceted.facetCategories);
      const panels = faceted.facetCategories.map((title) => ({
        title,
        points: pickPoints(faceted, groups.get(title) ?? []),
      }));
      return facetFigure(panels, faceted.colorCategories, options);
    }
    return singleFigure(faceted, options);
  }, [
    plotType, xLabel, yLabel, colorSplit, support.trendline, trendline, identityName, theme, compact,
    facetColumns, sourcePanels, sourcePoints, points, facetSplit,
  ]);

  // More values than panels: one plot is drawn, and the reader is told why.
  const facetLabel = sourcePanels?.label ?? facetSplit?.label ?? null;
  const facetCount = (sourcePanels ? sourcePoints : points)?.facetCategories.length ?? 0;
  const facetLimitNote =
    plotType === 'scatter' && facetLabel && facetCount > MAX_FACET_PANELS
      ? `${facetLabel} has ${facetCount} values. Facet By draws up to ${MAX_FACET_PANELS} panels, so one plot is shown.`
      : null;

  // A narrow explorer lists its legend under the plot instead of beside it.
  const narrowLegend = facetColumns === 1 && !!figure && figure.legendEntries > 0;
  const legendItems = useMemo(() => {
    if (!narrowLegend || !figure) return [];
    return (figure.data as Array<Record<string, unknown>>)
      .filter((trace) => trace.showlegend !== false && trace.name)
      // Category order, as in the chart legend.
      .sort((a, b) => (Number(a.legendrank) || 0) - (Number(b.legendrank) || 0))
      .map((trace) => {
        const isLine = trace.mode === 'lines';
        const style = (isLine ? trace.line : trace.marker) as { color?: string } | undefined;
        return { label: String(trace.name), color: style?.color ?? POINT_COLOR, isLine };
      });
  }, [narrowLegend, figure]);

  // The caller's layout over the explorer's own. Panel titles sit in the top
  // margin, so a chart title needs room above them.
  const figureLayout = useMemo(() => {
    if (!figure) return null;
    const merged = deepMergeLayout(figure.layout, callerLayout);
    if (figure.faceted && merged.title) {
      const top = typeof merged.margin?.t === 'number' ? merged.margin.t : 30;
      merged.margin = { ...merged.margin, t: top + TITLE_ROOM };
      if (typeof merged.title === 'object') {
        merged.title = { ...merged.title, pad: { ...merged.title.pad, b: (merged.title.pad?.b ?? 0) + TITLE_ROOM } };
      }
    }
    // On a narrow explorer the legend is listed under the plot (see below), so
    // it takes no width from the plot.
    if (narrowLegend) merged.showlegend = false;
    const height = figure.height;
    return { ...merged, height };
  }, [figure, callerLayout, narrowLegend]);

  // Joint, Regression, Contour and Hexbin take rows: complete cases only, with
  // the colour category as a column, so x and y stay paired.
  const colorKey = colorSplit
    ? colorSplit.label === xLabel || colorSplit.label === yLabel
      ? `${colorSplit.label} (colour)`
      : colorSplit.label
    : null;
  const completeRows = useMemo(() => {
    if (!points || plotType === 'scatter' || plotType === 'quantile_scatter') return [];
    return points.x.map((x, i) => {
      const row: Record<string, unknown> = { [xLabel]: x, [yLabel]: points.y[i] };
      if (colorKey) row[colorKey] = points.color[i];
      return row;
    });
  }, [points, plotType, xLabel, yLabel, colorKey]);
  const colorValues = points && points.colorCategories.length > 1 ? points.colorCategories : undefined;

  const quantileData = useMemo(
    () => (plotType === 'quantile_scatter' && points ? quantileGroups(points.x, points.y, quantileCount) : null),
    [plotType, points, quantileCount],
  );

  const splitOptions = splits.map((s) => ({ value: s.value, label: s.label }));
  const unused = (what: string) => `${plotTypeLabel} does not use ${what}`;
  const controls: Array<{
    key: string;
    label: string;
    value: string;
    options: Array<{ value: string; label: string }>;
    onChange: (value: string) => void;
    disabledReason?: string;
    width: string;
  }> = [
    { key: 'x', label: 'X Axis', value: xColumn, options: columns, onChange: setXChoice, width: 'min-w-[160px]' },
    { key: 'y', label: 'Y Axis', value: yColumn, options: columns, onChange: setYChoice, width: 'min-w-[160px]' },
    {
      key: 'type',
      label: 'Plot Type',
      value: plotType,
      options: PLOT_TYPE_OPTIONS,
      onChange: (v) => setPlotType(v as PlotType),
      width: 'min-w-[120px]',
    },
    {
      key: 'color',
      label: 'Color By',
      value: colorValue,
      options: [{ value: NONE, label: 'None' }, ...splitOptions],
      onChange: setColorChoice,
      disabledReason: support.color ? undefined : unused('a colour variable'),
      width: 'min-w-[160px]',
    },
    {
      key: 'trend',
      label: 'Trendline',
      value: trendline,
      options: TRENDLINE_OPTIONS,
      onChange: (v) => setTrendline(v as Trendline),
      disabledReason: support.trendline ? undefined : unused('a trend line'),
      width: 'min-w-[120px]',
    },
    {
      key: 'facet',
      label: 'Facet By',
      value: facetValue,
      options: [
        { value: NONE, label: 'None' },
        ...splitOptions,
        ...(panelSource ? [{ value: panelSource.value, label: panelSource.label }] : []),
      ],
      onChange: (v) => {
        setFacetChoice(v);
        onFacetChange?.(v);
      },
      disabledReason: support.facet ? undefined : unused('facets'),
      width: 'min-w-[160px]',
    },
  ];

  const config = { responsive: true, ...plotConfig };

  let chart: ReactNode;
  if (!xColumn || !yColumn) {
    chart = (
      <Message>
        <BarChart3 className="mr-2 h-5 w-5" />
        Select X and Y variables to generate scatter plot
      </Message>
    );
  } else if (sourcePanels && !sourcePanels.panels) {
    chart = <Message>{sourcePanels.error ?? `Loading ${sourcePanels.label}...`}</Message>;
  } else if (plotType === 'scatter') {
    chart = figure && figureLayout ? (
      <Plot
        data={figure.data}
        layout={figureLayout}
        config={config}
        style={{ width: '100%', minHeight: Math.min(figureLayout.height, 400) }}
      />
    ) : (
      <Message>No valid data points</Message>
    );
  } else if (plotType === 'quantile_scatter') {
    chart = (
      <div style={{ width: '100%', minHeight: 400 }}>
        <div className="mb-3 flex items-center gap-3">
          <span className="text-xs text-[var(--text-muted)]">Quantile groups:</span>
          <div className="flex gap-1">
            {QUANTILE_CHOICES.map((n) => (
              <button
                key={n}
                type="button"
                onClick={() => setQuantileCount(n)}
                aria-pressed={quantileCount === n}
                className={`rounded border px-2.5 py-1 text-xs transition-colors ${
                  quantileCount === n
                    ? 'border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)] bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)]'
                    : 'border-[var(--border)] text-[var(--text-muted)] hover:border-[var(--text-muted)]'
                }`}
              >
                {n}
              </button>
            ))}
          </div>
        </div>
        {quantileData ? (
          <QuantileScatterChart
            data={quantileData}
            xLabel={xLabel}
            yLabel={yLabel}
            title={`${yLabel} stratified by ${quantileCount} quantiles`}
            height={400}
          />
        ) : (
          <Message>Not enough data points for {quantileCount} quantile groups</Message>
        )}
      </div>
    );
  } else if (completeRows.length === 0) {
    chart = <Message>No valid data points</Message>;
  } else if (plotType === 'joint') {
    chart = (
      <div style={{ width: '100%', minHeight: 450 }}>
        <JointPlotChart
          data={completeRows}
          xColumn={xLabel}
          yColumn={yLabel}
          height={450}
          colorColumn={colorValues ? colorKey : null}
          colorValues={colorValues}
          colorPalette={theme.palette}
        />
      </div>
    );
  } else if (plotType === 'regression') {
    chart = (
      <div style={{ width: '100%', minHeight: 400 }}>
        <RegressionPlotChart
          data={completeRows}
          xColumn={xLabel}
          yColumn={yLabel}
          height={400}
          colorColumn={colorValues ? colorKey : null}
          colorValues={colorValues}
          colorPalette={theme.palette}
        />
      </div>
    );
  } else if (plotType === 'contour') {
    chart = (
      <div style={{ width: '100%', minHeight: 400 }}>
        <ContourPlotChart data={completeRows} xColumn={xLabel} yColumn={yLabel} height={400} />
      </div>
    );
  } else {
    chart = (
      <div style={{ width: '100%', minHeight: 400 }}>
        <HexbinPlotChart data={completeRows} xColumn={xLabel} yColumn={yLabel} height={400} />
      </div>
    );
  }

  return (
    <div ref={rootRef} className="space-y-4" data-testid="scatter-explorer">
      <div className="flex flex-col gap-3 landscape:min-[1024px]:flex-row landscape:min-[1024px]:flex-wrap landscape:min-[1024px]:items-end">
        {controls.map((control) => {
          const id = `${idBase}-${control.key}`;
          return (
            <div key={control.key} className={control.width}>
              <label htmlFor={id} className="mb-1 block text-xs text-[var(--text-muted)]">
                {control.label}
              </label>
              <Select
                id={id}
                aria-label={control.label}
                value={control.value}
                onChange={control.onChange}
                options={control.options}
                disabled={!!control.disabledReason}
                title={control.disabledReason}
              />
            </div>
          );
        })}
      </div>
      {sourcePanels?.panels && sourcePanels.note && plotType === 'scatter' && (
        <p className="text-xs text-[var(--text-muted)]" data-testid="scatter-explorer-note">
          {sourcePanels.note}
        </p>
      )}
      {facetLimitNote && (
        <p className="text-xs text-[var(--text-muted)]" role="status" data-testid="scatter-explorer-facet-limit">
          {facetLimitNote}
        </p>
      )}
      {chart}
      {plotType === 'scatter' && legendItems.length > 0 && (
        <ul
          className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-[var(--text-secondary)]"
          aria-label="Legend"
          data-testid="scatter-explorer-legend"
        >
          {legendItems.map((item) => (
            <li key={item.label} className="flex items-center gap-1.5">
              <span
                aria-hidden="true"
                className={item.isLine ? 'h-0.5 w-4' : 'h-2 w-2 rounded-full'}
                style={{ backgroundColor: item.color }}
              />
              {item.label}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
