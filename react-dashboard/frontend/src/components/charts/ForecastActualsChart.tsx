/**
 * ForecastActualsChart — the single, shared forecast-vs-actuals chart used by
 * Model Details, Model Comparison and the Reports tile (roadmap Phase 3, B3 /
 * MD-D / RP-C). Previously there were three divergent implementations of this
 * picture; this is the canonical one.
 *
 * Canonical spec (doc 03 §1.7 / §4):
 *   - bold `--on-surface` actual line (legendrank −1) with a glow shadow trace
 *     beneath it (hidden from legend, not hoverable);
 *   - one fitted line per model, coloured + dashed + markered from
 *     SERIES_PALETTE (colour-blind-safe, CD-1);
 *   - train/test background shading + a boundary line via Plotly `shapes`;
 *   - bottom-horizontal legend (outside the plot box), shared `plotTheme`, per-trace `hovertemplate`
 *     with formatted numbers (CD-4);
 *   - SafePlot so a mid-render unmount cannot crash Plotly.
 *
 * Handles a missing/invalid date column by falling back to an observation-index
 * x-axis, so cross-sectional results still render.
 */
import { useMemo, useState } from 'react';
import { SafePlot } from './SafePlot';
import { ChartEmptyState } from './ChartEmptyState';
import { ChartFigure } from './ChartFigure';
import { forecastSummary } from './chartSummary';
import {
  plotTheme,
  plotConfig,
  getPlotThemeColors,
  seriesEncoding,
  MODEBAR_TITLE_MARGIN_TOP,
  titleBelowModebar,
} from './plotTheme';
import { useReducedMotion } from './useReducedMotion';
import { useContainerWidth } from '../../hooks/useContainerWidth';
import type { OutputRow } from '../../types/modelResults';
import { outputTimestamp } from '../../utils/outputDates';

export interface ForecastActualsChartProps {
  /** Output rows (one or many models). */
  outputs: OutputRow[];
  /** Models to draw; empty ⇒ all distinct model_ids present. */
  selectedModels?: string[];
  isDark: boolean;
  /** Plot residuals instead of fitted. */
  showResiduals?: boolean;
  height?: number | string;
  /** Chart title. */
  title?: string;
  /** Click handler for a data point (model name + date). */
  onPointClick?: (modelName: string, date: string | null) => void;
  /**
   * Hard cap on the number of *model* fitted traces rendered (the actuals +
   * glow traces are always drawn on top of this). Plotly degrades sharply past
   * ~50 traces, so the default keeps the figure responsive even when hundreds
   * of models are selected. The remaining models are never silently dropped —
   * a visible "showing top N of M" banner is shown with a control to raise the
   * cap. Models are ranked by ascending test RMSE (best first) when residuals
   * are available, otherwise by selection order.
   */
  maxModelTraces?: number;
}

/** Default per-render model-trace cap (Plotly degrades past ~50 traces). */
export const DEFAULT_MAX_MODEL_TRACES = 25;

/** One step of the "show more" control, so very large M is reachable in clicks. */
const TRACE_CAP_STEP = 25;

const validDate = (d: string | Date | undefined): boolean => {
  if (!d) return false;
  return !isNaN(new Date(d).getTime());
};
// The stored calendar day, never a UTC conversion of it.
const toISO = (d: string | Date) => outputTimestamp(d) ?? '';
const toTime = (d: string | Date) => new Date(d).getTime();

const truncate = (s: string, n = 40) => (s.length > n ? s.slice(0, n) + '…' : s);

/** Plot width (px) below which a centred title would run under the modebar. */
const NARROW_TITLE_WIDTH = 720;

export function ForecastActualsChart({
  outputs,
  selectedModels = [],
  isDark,
  showResiduals = false,
  height = 500,
  title,
  onPointClick,
  maxModelTraces = DEFAULT_MAX_MODEL_TRACES,
}: ForecastActualsChartProps) {
  const reducedMotion = useReducedMotion();
  const c = getPlotThemeColors(isDark);
  // Plotly centres its title over the plot area and draws the modebar at the
  // top right; below this width the two overlap, so the title moves out of the
  // figure into a line above it.
  const { ref: plotBoxRef, width: plotBoxWidth } = useContainerWidth<HTMLDivElement>();
  const titleAbovePlot = !!title && plotBoxWidth > 0 && plotBoxWidth < NARROW_TITLE_WIDTH;

  // User-raisable cap. Starts at the prop default; "show more" bumps it so data
  // is never silently dropped — only deferred behind an explicit click.
  const [traceCap, setTraceCap] = useState(maxModelTraces);

  const hasDateColumn = useMemo(
    () => outputs.some((o) => validDate(o.date)),
    [outputs]
  );

  // All candidate models (selection order, or distinct model_ids present),
  // ranked best-first so the cap keeps the most informative traces.
  const rankedModels = useMemo(() => {
    const candidates =
      selectedModels.length > 0
        ? selectedModels
        : [...new Set(outputs.map((o) => o.model_id))];

    // Rank by ascending test RMSE (best first) when residuals are available,
    // falling back to the candidate (selection) order. A model with no usable
    // residuals sorts after ranked ones but keeps its relative selection order.
    const rmseFor = (modelId: string): number => {
      let sumSq = 0;
      let n = 0;
      for (const o of outputs) {
        if (o.model_id !== modelId) continue;
        if (o.split !== 'test') continue;
        const r = o.residuals;
        if (r == null || isNaN(r)) continue;
        sumSq += r * r;
        n += 1;
      }
      return n > 0 ? Math.sqrt(sumSq / n) : Number.POSITIVE_INFINITY;
    };

    const withScore = candidates.map((modelId, order) => ({
      modelId,
      order,
      rmse: rmseFor(modelId),
    }));
    // Stable: ties (incl. all-Infinity when no residuals) fall back to order.
    withScore.sort((a, b) => (a.rmse - b.rmse) || (a.order - b.order));
    return withScore.map((m) => m.modelId);
  }, [outputs, selectedModels]);

  const totalModels = rankedModels.length;
  const effectiveCap = Math.max(1, Math.floor(traceCap));
  const isCapped = totalModels > effectiveCap;

  // The capped slice actually drawn. Memoised so an unrelated re-render does not
  // rebuild the (expensive) traces array below.
  const modelsToShow = useMemo(
    () => (isCapped ? rankedModels.slice(0, effectiveCap) : rankedModels),
    [rankedModels, isCapped, effectiveCap]
  );

  const traces = useMemo<Plotly.Data[]>(() => {
    if (outputs.length === 0 || modelsToShow.length === 0) return [];
    const out: Plotly.Data[] = [];

    // Resolve the (x, value) series for one model in either axis mode.
    const seriesFor = (modelId: string): { x: (string | number)[]; rows: OutputRow[] } => {
      const rows = outputs.filter((o) => o.model_id === modelId);
      if (hasDateColumn) {
        const sorted = [...rows]
          .filter((o) => validDate(o.date))
          .sort((a, b) => toTime(a.date!) - toTime(b.date!));
        return { x: sorted.map((o) => toISO(o.date!)), rows: sorted };
      }
      // Observation-index fallback: train rows then test rows.
      const train = rows.filter((o) => o.split === 'train');
      const test = rows.filter((o) => o.split === 'test');
      const all = [...train, ...test];
      return { x: all.map((_, i) => i), rows: all };
    };

    // Actual line + glow from the first model that has data.
    const first = seriesFor(modelsToShow[0]);
    if (first.rows.length > 0) {
      out.push({
        x: first.x,
        y: first.rows.map((o) => o.actuals),
        type: 'scatter',
        mode: 'lines',
        name: '_actual_shadow',
        line: { color: c.actualShadow, width: 8 },
        showlegend: false,
        hoverinfo: 'skip',
      });
      out.push({
        x: first.x,
        y: first.rows.map((o) => o.actuals),
        type: 'scatter',
        mode: 'lines',
        name: 'Actual',
        line: { color: c.actual, width: 3 },
        legendrank: -1,
        hovertemplate: '<b>Actual</b><br>%{x}<br>%{y:.2f}<extra></extra>',
      });
    }

    const useMarkers = modelsToShow.length > 5;

    modelsToShow.forEach((modelId, idx) => {
      const { x, rows } = seriesFor(modelId);
      if (rows.length === 0) return;
      const enc = seriesEncoding(idx);
      const color = isDark ? enc.color : enc.colorLight;
      const modelName = truncate(rows[0].model ?? modelId);
      const y = rows.map((o) => (showResiduals ? o.residuals : o.fitted));

      out.push({
        x,
        y,
        type: 'scatter',
        mode: useMarkers ? 'lines+markers' : 'lines',
        name: modelName,
        line: { color, width: 2, dash: enc.dash },
        ...(useMarkers && {
          marker: { symbol: enc.marker, size: 5, color },
        }),
        hovertemplate: `<b>${modelName}</b><br>%{x}<br>%{y:.2f}<extra></extra>`,
      });
    });

    return out;
  }, [outputs, modelsToShow, hasDateColumn, showResiduals, isDark, c.actual, c.actualShadow]);

  // Train/test shading + boundary line (single-model only; multi-model overlays
  // share the x-axis but each may have its own split, so we shade off the first).
  const shapes = useMemo(() => {
    if (showResiduals || traces.length === 0) return [];
    const ref = outputs.filter((o) => o.model_id === modelsToShow[0]);
    const sorted = hasDateColumn
      ? [...ref].filter((o) => validDate(o.date)).sort((a, b) => toTime(a.date!) - toTime(b.date!))
      : [...ref.filter((o) => o.split === 'train'), ...ref.filter((o) => o.split === 'test')];
    const boundaryIdx = sorted.findIndex(
      (d, i) => i > 0 && sorted[i - 1].split === 'train' && d.split === 'test'
    );
    if (boundaryIdx <= 0) return [];
    const xAt = (i: number) => (hasDateColumn ? toISO(sorted[i].date!) : i);
    const result: Partial<Plotly.Shape>[] = [
      {
        type: 'rect', xref: 'x', yref: 'paper',
        x0: xAt(0), x1: xAt(boundaryIdx), y0: 0, y1: 1,
        fillcolor: 'rgba(74, 222, 128, 0.06)', line: { width: 0 }, layer: 'below',
      },
      {
        type: 'rect', xref: 'x', yref: 'paper',
        x0: xAt(boundaryIdx), x1: xAt(sorted.length - 1), y0: 0, y1: 1,
        fillcolor: 'rgba(251, 191, 36, 0.06)', line: { width: 0 }, layer: 'below',
      },
      {
        type: 'line', xref: 'x', yref: 'paper',
        x0: xAt(boundaryIdx), x1: xAt(boundaryIdx), y0: 0, y1: 1,
        line: { color: c.splitLine, width: 1.5, dash: 'dot' },
      },
    ];
    return result;
  }, [outputs, modelsToShow, hasDateColumn, showResiduals, traces.length, c.splitLine]);

  const handleClick = useMemo(
    () =>
      onPointClick
        ? (data: Plotly.PlotMouseEvent) => {
            if (!data.points?.length) return;
            const point = data.points[0];
            const name = (point.data as { name?: string }).name ?? '';
            if (name === 'Actual' || name === '_actual_shadow') return;
            onPointClick(name, point.x != null ? String(point.x) : null);
          }
        : undefined,
    [onPointClick]
  );

  if (traces.length === 0) {
    return (
      <ChartEmptyState
        message="No data available for forecast plot"
        reason="This model produced no output rows to chart."
        height={height}
      />
    );
  }

  const layout: Partial<Plotly.Layout> = {
    ...plotTheme(isDark, {
      legend: 'bottom-horizontal',
      reducedMotion,
      hovermode: 'x unified',
      margin: { t: title && !titleAbovePlot ? MODEBAR_TITLE_MARGIN_TOP : 44, b: 96, l: 60, r: 24 },
    }),
    title: title && !titleAbovePlot ? titleBelowModebar(title) : undefined,
    xaxis: {
      ...plotTheme(isDark).xaxis,
      title: { text: hasDateColumn ? 'Date' : 'Observation' },
    },
    yaxis: {
      ...plotTheme(isDark).yaxis,
      title: { text: showResiduals ? 'Residuals' : 'Value' },
      zeroline: showResiduals,
      zerolinecolor: showResiduals ? c.fail : undefined,
    },
    shapes,
  };

  return (
    <ChartFigure
      className="ipad-landscape-bleed"
      label={title ?? (showResiduals ? 'Residuals chart' : 'Forecast vs actuals chart')}
      summary={forecastSummary(outputs, { models: modelsToShow, showResiduals })}
    >
      {isCapped && (
        <div
          data-testid="forecast-trace-cap-banner"
          role="status"
          className="
            mb-2 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg px-3 py-1.5 text-xs
            bg-[var(--surface-2)] text-[var(--on-surface-muted)]
            border border-[var(--border)]
          "
        >
          <span>
            Showing top{' '}
            <span className="font-semibold tabular-nums text-[var(--on-surface)]">
              {modelsToShow.length}
            </span>{' '}
            of{' '}
            <span className="font-semibold tabular-nums text-[var(--on-surface)]">
              {totalModels}
            </span>{' '}
            models (ranked by test RMSE) for readability.
          </span>
          <button
            type="button"
            data-testid="forecast-trace-cap-show-more"
            onClick={() =>
              setTraceCap((prev) => Math.min(totalModels, Math.max(prev, effectiveCap) + TRACE_CAP_STEP))
            }
            className="
              font-semibold text-[var(--accent-text)] hover:underline
              focus:outline-none focus:ring-2 focus:ring-[var(--primary)] rounded
            "
          >
            Show more
          </button>
          <button
            type="button"
            data-testid="forecast-trace-cap-show-all"
            onClick={() => setTraceCap(totalModels)}
            className="
              font-semibold text-[var(--accent-text)] hover:underline
              focus:outline-none focus:ring-2 focus:ring-[var(--primary)] rounded
            "
          >
            Show all ({totalModels})
          </button>
        </div>
      )}
      <div ref={plotBoxRef}>
        {/* pl-4 clears the figure's status LED in the top-left corner. */}
        {titleAbovePlot && (
          <p
            className="pl-4 pr-1 pb-1 text-sm font-medium text-[var(--text-primary)]"
            data-testid="forecast-chart-title"
          >
            {title}
          </p>
        )}
        <SafePlot
          data={traces}
          layout={layout}
          config={plotConfig({
            toImageButtonOptions: { format: 'png', width: 1200, height: 600, scale: 2 },
          })}
          style={{ width: '100%', height: typeof height === 'number' ? `${height}px` : height }}
          onClick={handleClick}
        />
      </div>
    </ChartFigure>
  );
}

export default ForecastActualsChart;
