/**
 * MetricHeatmap - Heatmap view of models vs metrics.
 * Rows = models, columns = metrics, cells colored by percentile rank.
 * Green (good) -> yellow (average) -> red (poor).
 * On a nested run each row is one model on one group's series: a Group column
 * names it, and percentiles compare models within the same group only.
 * Click a row to drill down to model details.
 *
 * Only metrics that some row has are shown, and a split selector picks the
 * test (default), train or both columns, so the table fits its card. On a
 * narrow container (a phone) each model is a block of coloured chips that
 * wrap, instead of a table that scrolls sideways.
 */

import { useMemo, useCallback, useState } from 'react';
import { Trophy, Medal, Award, ArrowUp, ArrowDown, ArrowUpDown } from 'lucide-react';
import type { RankedModel } from '../../types/modelResults';
import { formatMetricValue } from '../../features/dashboard/model-comparison/helpers';
import { useContainerWidth } from '../../hooks/useContainerWidth';
import { readableTextOn } from '../../utils/heatmapStyles';

interface MetricHeatmapProps {
  models: RankedModel[];
  /** Callback when a model row is clicked */
  onModelClick?: (modelId: string) => void;
}

type MetricSplit = 'train' | 'test' | 'cv' | 'model';

/** Metric columns to display in the heatmap (train + test per metric) */
const HEATMAP_METRICS = [
  { key: 'train_rmse', label: 'Train RMSE', lowerIsBetter: true, split: 'train' },
  { key: 'test_rmse', label: 'Test RMSE', lowerIsBetter: true, split: 'test' },
  { key: 'train_mae', label: 'Train MAE', lowerIsBetter: true, split: 'train' },
  { key: 'test_mae', label: 'Test MAE', lowerIsBetter: true, split: 'test' },
  { key: 'train_smape', label: 'Train SMAPE', lowerIsBetter: true, split: 'train' },
  { key: 'test_smape', label: 'Test SMAPE', lowerIsBetter: true, split: 'test' },
  { key: 'train_mape', label: 'Train MAPE', lowerIsBetter: true, split: 'train' },
  { key: 'test_mape', label: 'Test MAPE', lowerIsBetter: true, split: 'test' },
  { key: 'train_rsq', label: 'Train R²', lowerIsBetter: false, split: 'train' },
  { key: 'test_rsq', label: 'Test R²', lowerIsBetter: false, split: 'test' },
  { key: 'train_mda', label: 'Train MDA', lowerIsBetter: false, split: 'train' },
  { key: 'test_mda', label: 'Test MDA', lowerIsBetter: false, split: 'test' },
  { key: 'cv_rmse', label: 'CV RMSE', lowerIsBetter: true, split: 'cv' },
  { key: 'cv_mae', label: 'CV MAE', lowerIsBetter: true, split: 'cv' },
  { key: 'cv_rsq', label: 'CV R²', lowerIsBetter: false, split: 'cv' },
  { key: 'durbin_watson', label: 'Durbin-Watson', lowerIsBetter: null, split: 'model' },
  { key: 'max_p_value', label: 'Max P', lowerIsBetter: true, split: 'model' },
] as const satisfies ReadonlyArray<{
  key: string;
  label: string;
  lowerIsBetter: boolean | null;
  split: MetricSplit;
}>;

type HeatmapMetric = (typeof HEATMAP_METRICS)[number];

/** Which metric columns the split selector shows. CV and model diagnostics show in every view. */
type SplitView = 'test' | 'train' | 'both';

const SPLIT_VIEWS: Array<{ value: SplitView; label: string }> = [
  { value: 'test', label: 'Test' },
  { value: 'train', label: 'Train' },
  { value: 'both', label: 'Both' },
];

function inView(metric: HeatmapMetric, view: SplitView): boolean {
  if (metric.split === 'cv' || metric.split === 'model') return true;
  return view === 'both' || metric.split === view;
}

/** Container width (px) below which models are shown as chip blocks, not a table. */
const NARROW_WIDTH = 640;

/** 10-shade percentile gradient from green (best) to red (worst) */
const PERCENTILE_COLORS = [
  '#10b981', // 0-10% best
  '#34d399', // 10-20%
  '#6ee7b7', // 20-30%
  '#a7f3d0', // 30-40%
  '#fef08a', // 40-50%
  '#fde047', // 50-60%
  '#fbbf24', // 60-70%
  '#f59e0b', // 70-80%
  '#f97316', // 80-90%
  '#ef4444', // 90-100% worst
];

/**
 * Text colour for a value on one of the percentile fills: the dark or the
 * light ink, whichever contrasts more (at least 4.5:1 on every shade).
 */
function getTextColor(bgColor: string): string {
  return readableTextOn(bgColor);
}

/**
 * Compute percentile rank (0 = best, 1 = worst) for a value within a set of values.
 */
function computePercentile(
  value: number,
  allValues: number[],
  lowerIsBetter: boolean | null,
): number {
  const sorted = [...allValues].sort((a, b) => a - b);
  const rank = sorted.filter((v) => v <= value).length;
  let percentile = (rank - 1) / Math.max(sorted.length - 1, 1);

  if (lowerIsBetter === false) {
    // Higher is better: invert so high values = low percentile (good)
    percentile = 1 - percentile;
  } else if (lowerIsBetter === null) {
    // Target-based (Durbin-Watson -> 2): closer to target is better
    const distances = allValues.map((v) => Math.abs(v - 2));
    const sortedDist = [...distances].sort((a, b) => a - b);
    const dist = Math.abs(value - 2);
    const distRank = sortedDist.filter((d) => d <= dist).length;
    percentile = (distRank - 1) / Math.max(sortedDist.length - 1, 1);
  }

  return percentile;
}

/** Key of the series a row belongs to ('' when the run has no groups). */
function groupKey(model: RankedModel): string {
  return model.group ?? '';
}

function metricValue(model: RankedModel, key: string): number | undefined {
  const v = (model as unknown as Record<string, number | undefined>)[key];
  return typeof v === 'number' && !Number.isNaN(v) ? v : undefined;
}

function RankIcon({ rank }: { rank: number }) {
  if (rank === 1) return <Trophy className="w-3.5 h-3.5 text-amber-400" />;
  if (rank === 2) return <Medal className="w-3.5 h-3.5 text-slate-300" />;
  if (rank === 3) return <Award className="w-3.5 h-3.5 text-orange-400" />;
  return <span className="text-[var(--text-muted)] text-xs">{rank}</span>;
}

export function MetricHeatmap({ models, onModelClick }: MetricHeatmapProps) {
  const [sortKey, setSortKey] = useState<string | null>(null);
  const [sortAsc, setSortAsc] = useState(true);
  const [splitView, setSplitView] = useState<SplitView>('test');
  const { ref: boxRef, width: boxWidth } = useContainerWidth<HTMLDivElement>();
  const narrow = boxWidth > 0 && boxWidth < NARROW_WIDTH;

  const hasGroups = useMemo(() => models.some((m) => !!m.group), [models]);

  // Metrics some row has a value for; a column of dashes only costs width.
  const presentMetrics = useMemo(
    () => HEATMAP_METRICS.filter((metric) => models.some((m) => metricValue(m, metric.key) !== undefined)),
    [models],
  );
  const hasTrainAndTest = useMemo(
    () => presentMetrics.some((m) => m.split === 'train') && presentMetrics.some((m) => m.split === 'test'),
    [presentMetrics],
  );
  const visibleMetrics = useMemo(
    () => presentMetrics.filter((metric) => !hasTrainAndTest || inView(metric, splitView)),
    [presentMetrics, hasTrainAndTest, splitView],
  );

  // Per-group, per-metric value arrays for percentile calculation: groups are
  // separate series, often on different scales, so they are never pooled.
  const metricValues = useMemo(() => {
    const result: Record<string, Record<string, number[]>> = {};
    for (const model of models) {
      const key = groupKey(model);
      if (!result[key]) {
        result[key] = {};
        for (const metric of HEATMAP_METRICS) result[key][metric.key] = [];
      }
      for (const metric of HEATMAP_METRICS) {
        const v = metricValue(model, metric.key);
        if (v !== undefined) result[key][metric.key].push(v);
      }
    }
    return result;
  }, [models]);

  // Sort models by selected metric column
  const sortedModels = useMemo(() => {
    if (!sortKey) return models;
    return [...models].sort((a, b) => {
      const va = metricValue(a, sortKey);
      const vb = metricValue(b, sortKey);
      if (va === undefined) return 1;
      if (vb === undefined) return -1;
      return sortAsc ? va - vb : vb - va;
    });
  }, [models, sortKey, sortAsc]);

  const handleSort = useCallback((key: string) => {
    if (sortKey === key) {
      setSortAsc((prev) => !prev);
    } else {
      setSortKey(key);
      setSortAsc(true);
    }
  }, [sortKey]);

  const handleRowClick = useCallback(
    (modelId: string) => {
      onModelClick?.(modelId);
    },
    [onModelClick],
  );

  /** Percentile colours of one cell, or null when the row has no value. */
  const cellColours = (model: RankedModel, metric: HeatmapMetric) => {
    const value = metricValue(model, metric.key);
    const values = metricValues[groupKey(model)]?.[metric.key] ?? [];
    if (value === undefined || values.length === 0) return null;
    const percentile = computePercentile(value, values, metric.lowerIsBetter);
    const bgColor = PERCENTILE_COLORS[Math.min(Math.floor(percentile * 10), 9)];
    return { value, bgColor, textColor: getTextColor(bgColor) };
  };

  if (models.length === 0) {
    return (
      <div className="text-center text-[var(--text-muted)] py-8 text-sm">
        No models to display
      </div>
    );
  }

  return (
    <div ref={boxRef}>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        {hasGroups ? (
          <p className="text-xs text-[var(--text-muted)]">
            Colours compare models within the same group.
          </p>
        ) : (
          <span />
        )}
        {hasTrainAndTest && (
          <div
            role="group"
            aria-label="Heatmap split"
            className="inline-flex rounded-md border border-[var(--border-primary)] overflow-hidden text-xs"
          >
            {SPLIT_VIEWS.map((view) => (
              <button
                key={view.value}
                type="button"
                aria-pressed={splitView === view.value}
                onClick={() => setSplitView(view.value)}
                className={`px-2.5 py-1 transition-colors ${
                  splitView === view.value
                    ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                {view.label}
              </button>
            ))}
          </div>
        )}
      </div>

      {narrow ? (
        <ul className="space-y-2" aria-label="Model metrics" data-testid="metric-heatmap-cards">
          {sortedModels.map((model, i) => (
            <li
              key={`${model.model_id}::${model.group ?? i}`}
              className="rounded-lg border border-[var(--border-primary)] p-2 cursor-pointer"
              onClick={() => handleRowClick(model.model_id)}
            >
              <div className="flex items-start gap-2">
                <span className="mt-0.5 inline-flex w-4 justify-center">
                  <RankIcon rank={model.rank} />
                </span>
                <div className="min-w-0 flex-1 [overflow-wrap:anywhere]">
                  <div className="text-xs font-medium text-[var(--text-primary)]">
                    {model.model}
                    {hasGroups && (
                      <span className="text-[var(--text-muted)] font-normal"> · {model.group ?? '-'}</span>
                    )}
                  </div>
                  <div className="text-xs text-[var(--text-muted)]">{model.wflow_id}</div>
                </div>
              </div>
              <div className="mt-1.5 flex flex-wrap gap-1">
                {visibleMetrics.map((metric) => {
                  const colours = cellColours(model, metric);
                  return (
                    <span
                      key={metric.key}
                      className="inline-flex items-baseline gap-1 rounded px-1.5 py-0.5 text-xs font-mono"
                      style={
                        colours
                          ? { backgroundColor: colours.bgColor, color: colours.textColor }
                          : undefined
                      }
                    >
                      {/* Full-strength ink: a faded label drops below 4.5:1 on the red fills. */}
                      <span className="font-sans">{metric.label}</span>
                      {colours ? formatMetricValue(colours.value, metric.key) : '-'}
                    </span>
                  );
                })}
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr>
                <th className="text-left py-2 px-2 font-medium text-[var(--text-muted)] sticky left-0 bg-[var(--bg-primary)] z-10">
                  #
                </th>
                <th className="text-left py-2 px-2 font-medium text-[var(--text-muted)] sticky left-8 bg-[var(--bg-primary)] z-10 min-w-[120px]">
                  Model
                </th>
                {hasGroups && (
                  <th className="text-left py-2 px-2 font-medium text-[var(--text-muted)] whitespace-nowrap">
                    Group
                  </th>
                )}
                {visibleMetrics.map((metric) => (
                  <th
                    key={metric.key}
                    className="text-center py-2 px-1.5 font-medium text-[var(--text-muted)] whitespace-nowrap cursor-pointer hover:text-[var(--text-primary)] select-none transition-colors"
                    onClick={() => handleSort(metric.key)}
                    title={`Sort by ${metric.label}`}
                  >
                    <span className="inline-flex items-center gap-0.5">
                      {metric.label}
                      {sortKey === metric.key ? (
                        sortAsc ? <ArrowUp className="w-3 h-3" /> : <ArrowDown className="w-3 h-3" />
                      ) : (
                        <ArrowUpDown className="w-2.5 h-2.5 opacity-30" />
                      )}
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sortedModels.map((model, i) => (
                <tr
                  key={`${model.model_id}::${model.group ?? i}`}
                  className="cursor-pointer hover:ring-1 hover:ring-[color-mix(in_srgb,var(--accent-text)_50%,transparent)] transition-shadow"
                  onClick={() => handleRowClick(model.model_id)}
                  title={`Click to view details for ${model.model}`}
                >
                  <td className="py-1.5 px-2 sticky left-0 bg-[var(--bg-primary)] z-10">
                    <span className="inline-flex items-center">
                      <RankIcon rank={model.rank} />
                    </span>
                  </td>
                  <td className="py-1.5 px-2 sticky left-8 bg-[var(--bg-primary)] z-10">
                    <div className="truncate max-w-[140px] text-[var(--text-primary)] font-medium" title={model.model}>
                      {model.model}
                    </div>
                    <div className="truncate max-w-[140px] text-xs text-[var(--text-muted)]" title={model.wflow_id}>
                      {model.wflow_id}
                    </div>
                  </td>
                  {hasGroups && (
                    <td className="py-1.5 px-2 whitespace-nowrap text-[var(--text-primary)]">
                      {model.group ?? '-'}
                    </td>
                  )}
                  {visibleMetrics.map((metric) => {
                    const colours = cellColours(model, metric);
                    if (!colours) {
                      return (
                        <td key={metric.key} className="py-1.5 px-1.5 text-center">
                          <span className="text-[var(--text-muted)]">-</span>
                        </td>
                      );
                    }
                    return (
                      <td key={metric.key} className="py-1 px-1 text-center">
                        <span
                          className="inline-block px-1.5 py-0.5 rounded text-xs font-mono font-medium min-w-[48px] whitespace-nowrap"
                          style={{ backgroundColor: colours.bgColor, color: colours.textColor }}
                        >
                          {formatMetricValue(colours.value, metric.key)}
                        </span>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
