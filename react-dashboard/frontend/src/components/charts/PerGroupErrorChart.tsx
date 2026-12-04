/**
 * PerGroupErrorChart — per-group error breakdown for nested (grouped) runs
 * (UI redesign deferral 4, data-gated).
 *
 * For a nested fit the backend persists one error row per (model, group, split)
 * in the stats DataFrame; the results store materialises these as one
 * `RankedModel` per `model_id::group`, each carrying its own `group` plus
 * `test_*` / `train_*` metrics. This chart surfaces that breakdown directly: a
 * grouped bar chart with one bar per model within each group, so an analyst can
 * see *where* (which series / panel) a model wins or loses rather than only the
 * pooled metric.
 *
 * HONESTY HOLD: every bar is a real per-group metric already in the payload —
 * nothing is averaged, interpolated, or fabricated. Groups/models with no value
 * for the selected metric are simply omitted (no zero-fill). When the run is not
 * nested (fewer than two distinct groups) the chart renders an explicit empty
 * state instead of inventing a breakdown.
 *
 * Uses the shared plotTheme + SERIES_PALETTE colourway + SafePlot + ChartFigure,
 * matching every other chart in the redesigned dashboard.
 */
import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import { ChartEmptyState } from './ChartEmptyState';
import { ChartFigure } from './ChartFigure';
import {
  MODEBAR_TITLE_MARGIN_TOP,
  getPlotThemeColors,
  plotConfig,
  plotTheme,
  seriesColor,
  titleBelowModebar,
} from './plotTheme';
import { useReducedMotion } from './useReducedMotion';
import type { RankedModel } from '../../types/modelResults';
import { formatMda } from '../../utils/metricCalculations';

/** Error split the breakdown is computed on. */
export type PerGroupSplit = 'test' | 'train';

/** Metric key (without the split prefix) selectable for the breakdown. */
export type PerGroupMetric = 'rmse' | 'mae' | 'mape' | 'smape' | 'rsq' | 'mda';

export interface PerGroupErrorChartProps {
  /** Per-group ranked models (each carrying `group` + split-prefixed metrics). */
  models: RankedModel[];
  /** Error metric to break down (without split prefix). */
  metric: PerGroupMetric;
  /** Which split the metric is read from. */
  split: PerGroupSplit;
  isDark: boolean;
  height?: number | string;
  title?: string;
}

const METRIC_LABEL: Record<PerGroupMetric, string> = {
  rmse: 'RMSE',
  mae: 'MAE',
  mape: 'MAPE',
  smape: 'SMAPE',
  rsq: 'R²',
  mda: 'MDA',
};

/** "Higher is better" metrics (the rest are lower-is-better errors). */
const HIGHER_IS_BETTER = new Set<PerGroupMetric>(['rsq', 'mda']);

/** A model's label for the legend, falling back through the available ids. */
function modelLabel(m: RankedModel): string {
  return m.model || m.wflow_id || m.model_id;
}

export function PerGroupErrorChart({
  models,
  metric,
  split,
  isDark,
  height = 420,
  title,
}: PerGroupErrorChartProps) {
  const reducedMotion = useReducedMotion();
  const c = getPlotThemeColors(isDark);
  const statKey = `${split}_${metric}` as const;
  const metricLabel = METRIC_LABEL[metric];
  const chartTitle =
    title ?? `Per-group ${metricLabel} (${split === 'test' ? 'test' : 'train'} split)`;

  const { traces, groups, modelNames, totalBars } = useMemo(() => {
    // Distinct groups (only rows that actually carry a group), in stable order.
    const groupSet = new Set<string>();
    for (const m of models) {
      if (m.group != null && m.group !== '') groupSet.add(m.group);
    }
    const grps = [...groupSet].sort((a, b) => a.localeCompare(b));

    // Distinct models, keyed by their display label so the same model across
    // groups shares one legend entry / colour.
    const modelOrder: string[] = [];
    const seen = new Set<string>();
    for (const m of models) {
      const label = modelLabel(m);
      if (!seen.has(label)) {
        seen.add(label);
        modelOrder.push(label);
      }
    }

    // value[modelLabel][group] = real metric value (undefined when absent).
    const lookup = new Map<string, Map<string, number>>();
    for (const m of models) {
      if (m.group == null || m.group === '') continue;
      const raw = (m as unknown as Record<string, unknown>)[statKey];
      if (typeof raw !== 'number' || !Number.isFinite(raw)) continue;
      const label = modelLabel(m);
      if (!lookup.has(label)) lookup.set(label, new Map());
      // First real value wins; per (model, group) there is a single row.
      const inner = lookup.get(label)!;
      if (!inner.has(m.group)) inner.set(m.group, raw);
    }

    let bars = 0;
    const data: Plotly.Data[] = modelOrder
      .map((label, i): Plotly.Data | null => {
        const inner = lookup.get(label);
        if (!inner || inner.size === 0) return null;
        // Build aligned arrays; skip groups with no value for this model so a
        // missing bar reads as "no data" rather than a fabricated zero.
        const x: string[] = [];
        const y: number[] = [];
        for (const g of grps) {
          const v = inner.get(g);
          if (typeof v === 'number') {
            x.push(g);
            y.push(v);
            bars += 1;
          }
        }
        if (x.length === 0) return null;
        return {
          type: 'bar',
          name: label,
          x,
          y,
          // MDA is a fraction; its hover text comes from the shared formatter.
          customdata: y.map((v) => (metric === 'mda' ? formatMda(v) : v.toFixed(4))),
          marker: { color: seriesColor(i, isDark) },
          hovertemplate: `<b>%{x}</b><br>${label}<br>${metricLabel} %{customdata}<extra></extra>`,
        };
      })
      .filter((t): t is Plotly.Data => t !== null);

    return { traces: data, groups: grps, modelNames: modelOrder, totalBars: bars };
  }, [models, statKey, metric, metricLabel, isDark]);

  if (groups.length < 2 || traces.length === 0) {
    return (
      <ChartEmptyState
        message="No per-group breakdown available"
        reason={
          groups.length < 2
            ? 'This run is not grouped (a single series / panel), so there is no per-group error breakdown to show. Run a nested fit with a group column to populate this view.'
            : `No ${split} ${metricLabel} values are present per group for the current models.`
        }
        height={height}
      />
    );
  }

  const summary =
    `Per-group ${metricLabel} on the ${split} split: ${modelNames.length} ` +
    `${modelNames.length === 1 ? 'model' : 'models'} across ${groups.length} groups ` +
    `(${totalBars} real values). ` +
    `${HIGHER_IS_BETTER.has(metric) ? 'Higher is better.' : 'Lower is better.'}`;

  const layout: Partial<Plotly.Layout> = {
    ...plotTheme(isDark, {
      legend: 'bottom-horizontal',
      reducedMotion,
      // Two rows above the plot: the modebar, then the title, so the modebar
      // never sits on the title at phone width.
      margin: { t: MODEBAR_TITLE_MARGIN_TOP, b: 96, l: 64, r: 24 },
    }),
    title: titleBelowModebar(chartTitle),
    barmode: 'group',
    bargap: 0.25,
    bargroupgap: 0.08,
    xaxis: {
      ...plotTheme(isDark).xaxis,
      title: { text: 'Group' },
      automargin: true,
      tickangle: groups.length > 6 ? -35 : 0,
    },
    yaxis: {
      ...plotTheme(isDark).yaxis,
      title: { text: metricLabel },
      // Axis ticks of a fraction read as percentages, like the hover text.
      ...(metric === 'mda' ? { tickformat: '.0%' } : {}),
      zeroline: true,
      zerolinecolor: c.zeroline,
    },
  };

  return (
    <ChartFigure label={chartTitle} summary={summary}>
      <SafePlot
        data={traces}
        layout={layout}
        config={plotConfig()}
        style={{ width: '100%', height: typeof height === 'number' ? `${height}px` : height }}
      />
    </ChartFigure>
  );
}

export default PerGroupErrorChart;
