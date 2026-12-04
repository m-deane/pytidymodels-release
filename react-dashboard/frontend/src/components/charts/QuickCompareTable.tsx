/**
 * QuickCompareTable - HTML table component for quick model metric comparison.
 * Highlights best/worst values per metric. Sortable by clicking column headers.
 */

import { useState, useMemo, useCallback } from 'react';
import { ArrowUp, ArrowDown } from 'lucide-react';
import { isHigherBetter } from '../../utils/metricThresholds';
import { formatMda, isMdaMetric } from '../../utils/metricCalculations';

export interface QuickCompareModel {
  name: string;
  metrics: Record<string, number>;
  /** Model type (e.g., linear_reg, boost_tree) */
  modelType?: string;
  /** Engine backend (e.g., sklearn, xgboost) */
  engine?: string;
}

export interface QuickCompareTableProps {
  models: QuickCompareModel[];
  primaryMetric?: string;
}

export function QuickCompareTable({
  models,
  primaryMetric,
}: QuickCompareTableProps) {
  const [sortMetric, setSortMetric] = useState<string | null>(primaryMetric ?? null);
  const [sortAsc, setSortAsc] = useState(true);

  // Collect all metric names
  const metricNames = useMemo(
    () => Array.from(new Set(models.flatMap((m) => Object.keys(m.metrics)))),
    [models]
  );

  // Sort models by selected metric
  const sortedModels = useMemo(() => {
    if (!sortMetric) return models;
    return [...models].sort((a, b) => {
      const va = a.metrics[sortMetric] ?? Infinity;
      const vb = b.metrics[sortMetric] ?? Infinity;
      return sortAsc ? va - vb : vb - va;
    });
  }, [models, sortMetric, sortAsc]);

  // Pre-compute best/worst per metric
  const bestWorst = useMemo(() => {
    const result: Record<string, { best: number; worst: number }> = {};
    for (const metric of metricNames) {
      const values = models
        .map((m) => m.metrics[metric])
        .filter((v): v is number => typeof v === 'number' && !isNaN(v));
      if (values.length === 0) continue;

      const higher = isHigherBetter(metric);
      if (higher === true) {
        result[metric] = { best: Math.max(...values), worst: Math.min(...values) };
      } else {
        // lower is better or neutral - treat lower as best
        result[metric] = { best: Math.min(...values), worst: Math.max(...values) };
      }
    }
    return result;
  }, [models, metricNames]);

  const handleSort = useCallback(
    (metric: string) => {
      if (sortMetric === metric) {
        setSortAsc((prev) => !prev);
      } else {
        setSortMetric(metric);
        setSortAsc(true);
      }
    },
    [sortMetric]
  );

  if (models.length === 0 || metricNames.length === 0) {
    return (
      <div className="text-center text-[var(--text-muted)] py-8 text-sm">
        No models to compare
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs border-collapse">
        <thead>
          <tr>
            <th className="text-left py-2 px-3 font-medium text-[var(--text-muted)] sticky left-0 bg-[var(--bg-primary)] z-10">
              Model
            </th>
            {metricNames.map((metric) => (
              <th
                key={metric}
                className="text-center py-2 px-2 font-medium text-[var(--text-muted)] whitespace-nowrap cursor-pointer hover:text-[var(--text-primary)] select-none"
                onClick={() => handleSort(metric)}
              >
                <span className="inline-flex items-center gap-0.5">
                  {metric.toUpperCase()}
                  {sortMetric === metric && (
                    sortAsc
                      ? <ArrowUp className="w-3 h-3" />
                      : <ArrowDown className="w-3 h-3" />
                  )}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sortedModels.map((model) => (
            <tr
              key={model.name}
              className="border-t border-[var(--border-primary)]"
            >
              <td className="py-1.5 px-3 sticky left-0 bg-[var(--bg-primary)] z-10">
                <div className="max-w-[200px]">
                  <span
                    className="truncate block text-[var(--text-primary)] font-medium"
                    title={model.name}
                  >
                    {model.name}
                  </span>
                  {(model.modelType || model.engine) && (
                    <span className="text-xs text-[var(--text-muted)] font-mono truncate block">
                      {model.modelType}{model.engine ? ` / ${model.engine}` : ''}
                    </span>
                  )}
                </div>
              </td>
              {metricNames.map((metric) => {
                const value = model.metrics[metric];
                const bw = bestWorst[metric];

                if (value === undefined || isNaN(value)) {
                  return (
                    <td key={metric} className="py-1.5 px-2 text-center">
                      <span className="text-[var(--text-muted)]">-</span>
                    </td>
                  );
                }

                let bgClass = '';
                if (bw && models.length > 1) {
                  if (value === bw.best) bgClass = 'bg-[color-mix(in_srgb,var(--success)_20%,transparent)] text-[var(--success-text)]';
                  else if (value === bw.worst) bgClass = 'bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--destructive-text)]';
                }

                return (
                  <td key={metric} className="py-1 px-1 text-center">
                    <span
                      className={`inline-block px-2 py-0.5 rounded text-xs font-mono font-medium min-w-[48px] ${bgClass}`}
                    >
                      {isMdaMetric(metric) ? formatMda(value) : value.toFixed(4)}
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
