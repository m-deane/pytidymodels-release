/**
 * Metric Slicers Panel
 * Power BI-style metric range slicers with mini histograms
 *
 * Allows filtering models by metric value ranges with visual feedback.
 * Matches Plotly Dash dashboard functionality for feature parity.
 */

import { useMemo, useState, useCallback } from 'react';
import type { ModelStats } from '../../types/modelResults';

// ============================================
// Types
// ============================================

export interface MetricSlicerPanelProps {
  modelStats: ModelStats[];
  selectedMetrics: string[];
  onSelectedMetricsChange: (metrics: string[]) => void;
  slicerRanges: Record<string, [number, number]>;
  onSlicerRangesChange: (ranges: Record<string, [number, number]>) => void;
  isDark?: boolean;
}

interface MetricDefinition {
  id: string;
  label: string;
  lowerIsBetter: boolean | null;
}

interface SlicerData {
  metric: string;
  label: string;
  min: number;
  max: number;
  values: number[];
  lowerIsBetter: boolean | null;
}

// ============================================
// Constants
// ============================================

const SLICER_METRICS: MetricDefinition[] = [
  { id: 'train_smape', label: 'Train SMAPE', lowerIsBetter: true },
  { id: 'test_smape', label: 'Test SMAPE', lowerIsBetter: true },
  { id: 'train_rmse', label: 'Train RMSE', lowerIsBetter: true },
  { id: 'test_rmse', label: 'Test RMSE', lowerIsBetter: true },
  { id: 'train_rsq', label: 'Train R²', lowerIsBetter: false },
  { id: 'test_rsq', label: 'Test R²', lowerIsBetter: false },
  { id: 'durbin_watson', label: 'Durbin-Watson', lowerIsBetter: null },
  { id: 'max_p_value', label: 'Max P-Value', lowerIsBetter: true },
  { id: 'max_vif', label: 'Max VIF', lowerIsBetter: true },
  { id: 'aic', label: 'AIC', lowerIsBetter: true },
  { id: 'bic', label: 'BIC', lowerIsBetter: true },
];

// ============================================
// Helper Functions
// ============================================

/**
 * Calculate histogram bins and counts for mini histogram visualization
 */
function calculateHistogram(
  values: number[],
  numBins: number = 15
): { bins: number[]; counts: number[] } {
  if (values.length === 0) return { bins: [], counts: [] };

  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  const binWidth = range / numBins;

  const bins: number[] = [];
  const counts: number[] = new Array(numBins).fill(0);

  for (let i = 0; i < numBins; i++) {
    bins.push(min + (i + 0.5) * binWidth);
  }

  values.forEach((val) => {
    const binIndex = Math.min(Math.floor((val - min) / binWidth), numBins - 1);
    counts[binIndex]++;
  });

  return { bins, counts };
}

/**
 * Format metric value for display
 */
function formatValue(value: number, precision: number = 2): string {
  if (isNaN(value)) return '-';

  if (Math.abs(value) < 0.001) {
    return value.toExponential(2);
  }

  return value.toFixed(precision);
}

// ============================================
// Mini Histogram Component
// ============================================

interface MiniHistogramProps {
  values: number[];
  selectedMin: number;
  selectedMax: number;
  isDark: boolean;
}

function MiniHistogram({ values, selectedMin, selectedMax, isDark }: MiniHistogramProps) {
  const { bins, counts } = useMemo(() => calculateHistogram(values, 15), [values]);

  if (bins.length === 0) {
    return (
      <div
        className="h-12 rounded"
        style={{ backgroundColor: isDark ? 'rgba(30, 41, 59, 0.4)' : 'rgba(241, 245, 249, 0.8)' }}
      />
    );
  }

  const maxCount = Math.max(...counts, 1);

  return (
    <div className="h-12 flex items-end gap-px">
      {bins.map((bin, idx) => {
        const isInRange = bin >= selectedMin && bin <= selectedMax;
        const height = (counts[idx] / maxCount) * 100;

        return (
          <div
            key={idx}
            className="flex-1 transition-colors"
            style={{
              height: `${Math.max(height, 2)}%`,
              backgroundColor: isInRange
                ? 'rgba(16, 185, 129, 0.85)' // emerald-500
                : 'color-mix(in srgb, var(--text-faint) 30%, transparent)', // theme-aware dimmed
              borderRadius: '2px',
            }}
            title={`${bin.toFixed(2)}: ${counts[idx]} models`}
          />
        );
      })}
    </div>
  );
}

// ============================================
// Single Metric Slicer Component
// ============================================

interface MetricSlicerProps {
  metric: string;
  label: string;
  min: number;
  max: number;
  currentMin: number;
  currentMax: number;
  values: number[];
  lowerIsBetter: boolean | null;
  onRangeChange: (metric: string, min: number, max: number) => void;
  isDark: boolean;
}

function MetricSlicer({
  metric,
  label,
  min,
  max,
  currentMin,
  currentMax,
  values,
  lowerIsBetter: _lowerIsBetter,
  onRangeChange,
  isDark,
}: MetricSlicerProps) {
  const [localMin, setLocalMin] = useState(currentMin);
  const [localMax, setLocalMax] = useState(currentMax);
  const boundsKey = `${currentMin}:${currentMax}`;
  const [prevBoundsKey, setPrevBoundsKey] = useState(boundsKey);
  if (boundsKey !== prevBoundsKey) {
    setPrevBoundsKey(boundsKey);
    setLocalMin(currentMin);
    setLocalMax(currentMax);
  }

  const handleMinChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const val = parseFloat(e.target.value);
      if (!isNaN(val)) {
        setLocalMin(val);
        onRangeChange(metric, val, localMax);
      }
    },
    [metric, localMax, onRangeChange]
  );

  const handleMaxChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const val = parseFloat(e.target.value);
      if (!isNaN(val)) {
        setLocalMax(val);
        onRangeChange(metric, localMin, val);
      }
    },
    [metric, localMin, onRangeChange]
  );

  // Calculate step size for precision
  const range = max - min;
  const step = range > 0 ? Math.max(range / 100, 0.01) : 0.01;
  const precision = range < 1 ? 3 : range < 10 ? 2 : 1;

  return (
    <div
      className="p-3 rounded-lg"
      style={{
        backgroundColor: isDark ? 'rgba(30, 41, 59, 0.6)' : 'rgba(255, 255, 255, 0.8)',
        border: `1px solid ${isDark ? 'rgba(71, 85, 105, 0.5)' : 'rgba(226, 232, 240, 0.8)'}`,
        minWidth: '180px',
        width: '180px',
      }}
    >
      {/* Label */}
      <div className="mb-2 text-center">
        <span
          className="text-xs font-semibold"
          style={{ color: 'var(--on-surface)' }}
        >
          {label}
        </span>
      </div>

      {/* Mini Histogram */}
      <div className="mb-3">
        <MiniHistogram
          values={values}
          selectedMin={localMin}
          selectedMax={localMax}
          isDark={isDark}
        />
      </div>

      {/* Min/Max Inputs */}
      <div className="flex items-center gap-2 mb-2">
        <input
          type="number"
          value={formatValue(localMin, precision)}
          onChange={handleMinChange}
          step={step}
          className="flex-1 px-2 py-1.5 text-xs text-center rounded border"
          style={{
            // dark branch matched --background exactly (#0f172a); light branch
            // (#ffffff) is one shade off --background's own light (#f8fafc) --
            // mapped to --background for the recessed-input role. Alpha
            // midpoint of original 0.8 (dark) / 0.9 (light).
            backgroundColor: 'color-mix(in srgb, var(--background) 85%, transparent)',
            borderColor: isDark ? 'rgba(71, 85, 105, 0.5)' : 'rgba(203, 213, 225, 0.8)',
            color: 'var(--on-surface)',
          }}
        />
        <span style={{ color: 'var(--muted)', fontSize: '12px' }}>–</span>
        <input
          type="number"
          value={formatValue(localMax, precision)}
          onChange={handleMaxChange}
          step={step}
          className="flex-1 px-2 py-1.5 text-xs text-center rounded border"
          style={{
            // See min-input comment above: --background, alpha midpoint 0.85.
            backgroundColor: 'color-mix(in srgb, var(--background) 85%, transparent)',
            borderColor: isDark ? 'rgba(71, 85, 105, 0.5)' : 'rgba(203, 213, 225, 0.8)',
            color: 'var(--on-surface)',
          }}
        />
      </div>

      {/* Range Slider */}
      <input
        type="range"
        min={min}
        max={max}
        value={localMin}
        step={step}
        onChange={(e) => {
          const val = parseFloat(e.target.value);
          if (!isNaN(val) && val <= localMax) {
            setLocalMin(val);
            onRangeChange(metric, val, localMax);
          }
        }}
        className="w-full"
        style={{ height: '4px', marginBottom: '2px' }}
      />
      <input
        type="range"
        min={min}
        max={max}
        value={localMax}
        step={step}
        onChange={(e) => {
          const val = parseFloat(e.target.value);
          if (!isNaN(val) && val >= localMin) {
            setLocalMax(val);
            onRangeChange(metric, localMin, val);
          }
        }}
        className="w-full"
        style={{ height: '4px' }}
      />
    </div>
  );
}

// ============================================
// Main Panel Component
// ============================================

export function MetricSlicerPanel({
  modelStats,
  selectedMetrics,
  onSelectedMetricsChange,
  slicerRanges,
  onSlicerRangesChange,
  isDark = true,
}: MetricSlicerPanelProps) {
  // Calculate slicer data for each selected metric
  const slicersData = useMemo<SlicerData[]>(() => {
    const result: SlicerData[] = [];

    selectedMetrics.forEach((metricId) => {
      const metricDef = SLICER_METRICS.find((m) => m.id === metricId);
      if (!metricDef) return;

      // Extract values from modelStats
      const values = modelStats
        .map((s) => (s as unknown as Record<string, unknown>)[metricId])
        .filter((v): v is number => typeof v === 'number' && !isNaN(v));

      if (values.length === 0) return;

      const min = Math.min(...values);
      const max = Math.max(...values);

      result.push({
        metric: metricId,
        label: metricDef.label,
        min,
        max,
        values,
        lowerIsBetter: metricDef.lowerIsBetter,
      });
    });

    return result;
  }, [modelStats, selectedMetrics]);

  // Get available metrics that have data
  const availableMetrics = useMemo(() => {
    return SLICER_METRICS.filter((metricDef) => {
      const values = modelStats
        .map((s) => (s as unknown as Record<string, unknown>)[metricDef.id])
        .filter((v): v is number => typeof v === 'number' && !isNaN(v));
      return values.length > 0;
    });
  }, [modelStats]);

  const handleRangeChange = useCallback(
    (metric: string, min: number, max: number) => {
      const newRanges = {
        ...slicerRanges,
        [metric]: [min, max] as [number, number],
      };
      onSlicerRangesChange(newRanges);
    },
    [slicerRanges, onSlicerRangesChange]
  );

  const handleResetAll = useCallback(() => {
    onSlicerRangesChange({});
  }, [onSlicerRangesChange]);

  const handleMetricToggle = useCallback(
    (metricId: string) => {
      if (selectedMetrics.includes(metricId)) {
        // Remove metric
        onSelectedMetricsChange(selectedMetrics.filter((m) => m !== metricId));

        // Remove its range
        const newRanges = { ...slicerRanges };
        delete newRanges[metricId];
        onSlicerRangesChange(newRanges);
      } else {
        // Add metric
        onSelectedMetricsChange([...selectedMetrics, metricId]);
      }
    },
    [selectedMetrics, slicerRanges, onSelectedMetricsChange, onSlicerRangesChange]
  );

  if (modelStats.length === 0) {
    return null;
  }

  const hasActiveFilters = Object.keys(slicerRanges).length > 0;

  return (
    <div
      className="rounded-md p-3"
      style={{
        backgroundColor: isDark ? 'rgba(30, 41, 59, 0.4)' : 'rgba(248, 250, 252, 0.6)',
        border: `1px solid ${isDark ? 'rgba(71, 85, 105, 0.5)' : 'rgba(226, 232, 240, 0.8)'}`,
        marginBottom: '16px',
      }}
    >
      {/* Header with Reset Button */}
      <div className="flex items-center justify-between mb-3">
        <span
          className="font-semibold text-sm"
          style={{ color: '#10b981' }} // emerald-500
        >
          Filter by Metrics
        </span>
        {hasActiveFilters && (
          <button
            onClick={handleResetAll}
            className="px-3 py-1 text-xs rounded border transition-colors"
            style={{
              backgroundColor: isDark ? 'rgba(71, 85, 105, 0.3)' : 'rgba(226, 232, 240, 0.5)',
              borderColor: isDark ? 'rgba(100, 116, 139, 0.5)' : 'rgba(203, 213, 225, 0.8)',
              color: 'var(--on-surface-muted)',
            }}
          >
            Reset All
          </button>
        )}
      </div>

      {/* Metric Selector Dropdown */}
      <div className="mb-3">
        <label
          className="block text-xs font-semibold mb-1"
          style={{ color: 'var(--on-surface)' }}
        >
          Select Metrics to Filter On:
        </label>
        <select
          multiple
          value={selectedMetrics}
          onChange={(e) => {
            const selected = Array.from(e.target.selectedOptions, (option) => option.value);
            onSelectedMetricsChange(selected);
          }}
          className="w-full px-2 py-2 text-xs rounded border"
          style={{
            // See min-input comment: --background, alpha midpoint of
            // original 0.8 (dark) / 0.9 (light).
            backgroundColor: 'color-mix(in srgb, var(--background) 85%, transparent)',
            borderColor: isDark ? 'rgba(71, 85, 105, 0.5)' : 'rgba(203, 213, 225, 0.8)',
            color: 'var(--on-surface)',
            minHeight: '100px',
          }}
        >
          {availableMetrics.map((metric) => (
            <option key={metric.id} value={metric.id}>
              {metric.label}
            </option>
          ))}
        </select>
        <p
          className="text-xs mt-1"
          style={{ color: 'var(--muted)' }}
        >
          Hold Ctrl/Cmd to select multiple metrics
        </p>
      </div>

      {/* Quick Selection Buttons */}
      <div className="flex gap-2 mb-3 flex-wrap">
        {availableMetrics.slice(0, 6).map((metric) => (
          <button
            key={metric.id}
            onClick={() => handleMetricToggle(metric.id)}
            className="px-2 py-1 text-xs rounded border transition-colors"
            style={{
              backgroundColor: selectedMetrics.includes(metric.id)
                ? 'rgba(16, 185, 129, 0.2)'
                : isDark
                ? 'rgba(30, 41, 59, 0.6)'
                : 'rgba(255, 255, 255, 0.8)',
              borderColor: selectedMetrics.includes(metric.id)
                ? 'rgba(16, 185, 129, 0.5)'
                : isDark
                ? 'rgba(71, 85, 105, 0.5)'
                : 'rgba(203, 213, 225, 0.8)',
              color: selectedMetrics.includes(metric.id)
                ? '#10b981'
                : 'var(--on-surface-muted)',
            }}
          >
            {metric.label}
          </button>
        ))}
      </div>

      {/* Slicers Row with Horizontal Scroll */}
      {slicersData.length > 0 && (
        <div
          className="flex gap-3 pb-2"
          style={{
            overflowX: 'auto',
            overflowY: 'hidden',
          }}
        >
          {slicersData.map((slicer) => {
            const currentRange = slicerRanges[slicer.metric] || [slicer.min, slicer.max];

            return (
              <MetricSlicer
                key={slicer.metric}
                metric={slicer.metric}
                label={slicer.label}
                min={slicer.min}
                max={slicer.max}
                currentMin={currentRange[0]}
                currentMax={currentRange[1]}
                values={slicer.values}
                lowerIsBetter={slicer.lowerIsBetter}
                onRangeChange={handleRangeChange}
                isDark={isDark}
              />
            );
          })}
        </div>
      )}

      {slicersData.length === 0 && (
        <p
          className="text-xs text-center py-4"
          style={{ color: 'var(--muted)' }}
        >
          Select metrics from the dropdown above to add filters
        </p>
      )}
    </div>
  );
}
