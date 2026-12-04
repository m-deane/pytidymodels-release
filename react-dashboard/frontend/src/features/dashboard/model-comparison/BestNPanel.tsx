/**
 * BestNPanel - Select top N models by a chosen metric.
 * Supports directional sorting: ascending (lower is better), descending (higher is better),
 * and target (closest to 2 for Durbin-Watson).
 * Supports split selection: test, train, or CV metrics.
 */

import { useState, useMemo, useCallback } from 'react';
import { Trophy } from 'lucide-react';
import { Select } from '../../../components/ui/Select';
import { Button } from '../../../components/ui/Button';
import { Badge } from '../../../components/ui/Badge';
import { CollapsiblePanel } from './CollapsiblePanel';
import type { BestNConfig, MetricSplit } from '../../../types/modelResults';

// Per-split metric definitions
interface BestNMetric {
  value: string;
  label: string;
  direction: 'asc' | 'desc' | 'target';
  symbol: string;
}

const METRICS_BY_SPLIT: Record<MetricSplit, BestNMetric[]> = {
  test: [
    { value: 'test_rmse', label: 'Best RMSE', direction: 'asc', symbol: '\u2193' },
    { value: 'test_mae', label: 'Best MAE', direction: 'asc', symbol: '\u2193' },
    { value: 'test_smape', label: 'Best SMAPE', direction: 'asc', symbol: '\u2193' },
    { value: 'test_rsq', label: 'Best R\u00B2', direction: 'desc', symbol: '\u2191' },
    { value: 'test_mda', label: 'Best MDA', direction: 'desc', symbol: '\u2191' },
    { value: 'durbin_watson', label: 'Best DW', direction: 'target', symbol: '\u2192' },
  ],
  train: [
    { value: 'train_rmse', label: 'Best RMSE', direction: 'asc', symbol: '\u2193' },
    { value: 'train_mae', label: 'Best MAE', direction: 'asc', symbol: '\u2193' },
    { value: 'train_smape', label: 'Best SMAPE', direction: 'asc', symbol: '\u2193' },
    { value: 'train_rsq', label: 'Best R\u00B2', direction: 'desc', symbol: '\u2191' },
    { value: 'train_mda', label: 'Best MDA', direction: 'desc', symbol: '\u2191' },
  ],
  cv: [
    { value: 'cv_rmse', label: 'Best RMSE', direction: 'asc', symbol: '\u2193' },
    { value: 'cv_mae', label: 'Best MAE', direction: 'asc', symbol: '\u2193' },
    { value: 'cv_smape', label: 'Best SMAPE', direction: 'asc', symbol: '\u2193' },
    { value: 'cv_rsq', label: 'Best R\u00B2', direction: 'desc', symbol: '\u2191' },
    { value: 'cv_mda', label: 'Best MDA', direction: 'desc', symbol: '\u2191' },
  ],
};

// Flat list for backwards compatibility (all metrics across all splits)
const BEST_N_METRICS = [
  ...METRICS_BY_SPLIT.test,
  ...METRICS_BY_SPLIT.train,
  ...METRICS_BY_SPLIT.cv,
];

export { BEST_N_METRICS };

const SPLIT_OPTIONS = [
  { value: 'test', label: 'Test' },
  { value: 'train', label: 'Train' },
  { value: 'cv', label: 'CV' },
];

const SPLIT_LABELS: Record<MetricSplit, string> = {
  test: 'Test',
  train: 'Train',
  cv: 'CV',
};

interface BestNPanelProps {
  bestN: BestNConfig;
  onBestNChange: (config: Partial<BestNConfig>) => void;
}

export function BestNPanel({ bestN, onBestNChange }: BestNPanelProps) {
  const [localN, setLocalN] = useState(String(bestN.n));

  // Ensure split has a valid default
  const currentSplit: MetricSplit = bestN.split || 'test';

  // Get metrics for the current split
  const currentMetrics = useMemo(() => {
    return METRICS_BY_SPLIT[currentSplit] || METRICS_BY_SPLIT.test;
  }, [currentSplit]);

  // Find the current metric definition
  const currentMetricDef = useMemo(() => {
    return currentMetrics.find((m) => m.value === bestN.metric) ||
      BEST_N_METRICS.find((m) => m.value === bestN.metric);
  }, [currentMetrics, bestN.metric]);

  const handleSplitChange = useCallback((newSplit: string) => {
    const split = newSplit as MetricSplit;
    const newMetrics = METRICS_BY_SPLIT[split] || METRICS_BY_SPLIT.test;
    // Pick equivalent metric in the new split (e.g., test_rmse -> cv_rmse)
    const currentSuffix = bestN.metric.replace(/^(test_|train_|cv_)/, '');
    const equivalentMetric = newMetrics.find((m) => m.value.endsWith(currentSuffix));
    const metric = equivalentMetric?.value || newMetrics[0].value;
    onBestNChange({ split, metric });
  }, [bestN.metric, onBestNChange]);

  const handleApply = useCallback(() => {
    const n = parseInt(localN, 10);
    if (n > 0) {
      onBestNChange({ n, enabled: true });
    }
  }, [localN, onBestNChange]);

  const handleClear = useCallback(() => {
    onBestNChange({ enabled: false });
  }, [onBestNChange]);

  return (
    <CollapsiblePanel
      title="Model Selection"
      icon={<Trophy className="w-5 h-5" />}
      defaultOpen={false}
      badge={
        bestN.enabled ? (
          <Badge variant="success" size="sm">
            Top {bestN.n} by {SPLIT_LABELS[currentSplit]} {currentMetricDef?.label || bestN.metric}
          </Badge>
        ) : undefined
      }
    >
      <div className="flex flex-wrap items-end gap-4">
        <div className="w-20">
          <label className="block text-sm font-medium text-[var(--text-secondary)] mb-1">Top N</label>
          <input
            type="number"
            min="1"
            max="100"
            value={localN}
            onChange={(e) => setLocalN(e.target.value)}
            className="w-full rounded-md border px-3 py-1.5 text-sm bg-[var(--bg-tertiary)] text-[var(--text-primary)] border-[var(--border-primary)] focus:outline-none focus:ring-2 focus:ring-emerald-500"
          />
        </div>
        <div className="w-28">
          <Select
            label="Split"
            value={currentSplit}
            onChange={handleSplitChange}
            options={SPLIT_OPTIONS}
          />
        </div>
        <div className="w-48">
          <Select
            label="Metric"
            value={bestN.metric}
            onChange={(v) => onBestNChange({ metric: v })}
            options={currentMetrics.map((m) => ({
              value: m.value,
              label: `${m.label} ${m.symbol}`,
            }))}
          />
        </div>
        <Button variant="primary" size="sm" onClick={handleApply}>
          Apply
        </Button>
        {bestN.enabled && (
          <Button variant="ghost" size="sm" onClick={handleClear}>
            Clear
          </Button>
        )}
      </div>
      {bestN.enabled && (
        <p className="mt-2 text-xs text-[var(--text-muted)]">
          Showing top {bestN.n} models by {SPLIT_LABELS[currentSplit]} {currentMetricDef?.label || bestN.metric}
        </p>
      )}
    </CollapsiblePanel>
  );
}
