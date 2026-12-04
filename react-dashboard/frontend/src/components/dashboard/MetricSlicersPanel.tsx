/**
 * Metric Slicers Panel
 * Power BI-style metric range slicers with mini histograms
 * Allows filtering models by metric value ranges
 */

import { useMemo, useState, useCallback } from 'react';
import { Sliders, RotateCcw, ChevronDown, ChevronRight } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Button } from '../ui/Button';
import { Input } from '../ui/Input';
import { Badge } from '../ui/Badge';
import { MetricTooltip } from '../ui/MetricTooltip';
import { useThemeStore } from '../../store/themeStore';
import type { ModelStats } from '../../types/modelResults';
import { formatMda, isMdaMetric } from '../../utils/metricCalculations';

// ============================================
// Types
// ============================================

export interface MetricSlicerRange {
  metric: string;
  label: string;
  tooltipMetric: string;
  min: number;
  max: number;
  currentMin: number;
  currentMax: number;
  lowerIsBetter: boolean | null;
}

export interface MetricSlicersPanelProps {
  modelStats: ModelStats[];
  onFilterChange: (filteredModelIds: string[]) => void;
  selectedMetrics?: string[];
}

// ============================================
// Constants
// ============================================

const AVAILABLE_METRICS = [
  // Test metrics
  { id: 'test_smape', label: 'Test SMAPE', tooltipMetric: 'smape', lowerIsBetter: true },
  { id: 'test_rmse', label: 'Test RMSE', tooltipMetric: 'rmse', lowerIsBetter: true },
  { id: 'test_rsq', label: 'Test R²', tooltipMetric: 'rsq', lowerIsBetter: false },
  { id: 'test_mae', label: 'Test MAE', tooltipMetric: 'mae', lowerIsBetter: true },
  { id: 'test_mape', label: 'Test MAPE', tooltipMetric: 'mape', lowerIsBetter: true },
  { id: 'test_mda', label: 'Test MDA', tooltipMetric: 'mda', lowerIsBetter: false },
  // Train metrics
  { id: 'train_smape', label: 'Train SMAPE', tooltipMetric: 'smape', lowerIsBetter: true },
  { id: 'train_rmse', label: 'Train RMSE', tooltipMetric: 'rmse', lowerIsBetter: true },
  { id: 'train_rsq', label: 'Train R²', tooltipMetric: 'rsq', lowerIsBetter: false },
  { id: 'train_mae', label: 'Train MAE', tooltipMetric: 'mae', lowerIsBetter: true },
  { id: 'train_mape', label: 'Train MAPE', tooltipMetric: 'mape', lowerIsBetter: true },
  { id: 'train_mda', label: 'Train MDA', tooltipMetric: 'mda', lowerIsBetter: false },
  // Diagnostics
  { id: 'durbin_watson', label: 'Durbin-Watson', tooltipMetric: 'durbin_watson', lowerIsBetter: null },
  { id: 'ljung_box_pvalue', label: 'Ljung-Box p', tooltipMetric: 'ljung_box_p', lowerIsBetter: false },
  { id: 'shapiro_wilk_p', label: 'Shapiro-Wilk p', tooltipMetric: 'shapiro_wilk_p', lowerIsBetter: false },
  { id: 'jarque_bera_pvalue', label: 'Jarque-Bera p', tooltipMetric: 'jarque_bera_p', lowerIsBetter: false },
  // Coefficient stats
  { id: 'max_p_value', label: 'Max P-Value', tooltipMetric: 'p_value', lowerIsBetter: true },
  { id: 'max_vif', label: 'Max VIF', tooltipMetric: 'vif', lowerIsBetter: true },
  // CV metrics
  { id: 'cv_rmse', label: 'CV RMSE', tooltipMetric: 'cv_rmse', lowerIsBetter: true },
  { id: 'cv_rsq', label: 'CV R²', tooltipMetric: 'cv_rsq', lowerIsBetter: false },
  { id: 'cv_mae', label: 'CV MAE', tooltipMetric: 'mae', lowerIsBetter: true },
  { id: 'cv_smape', label: 'CV SMAPE', tooltipMetric: 'smape', lowerIsBetter: true },
  { id: 'cv_mape', label: 'CV MAPE', tooltipMetric: 'mape', lowerIsBetter: true },
  { id: 'cv_mda', label: 'CV MDA', tooltipMetric: 'mda', lowerIsBetter: false },
  // Model fit
  { id: 'aic', label: 'AIC', tooltipMetric: 'aic', lowerIsBetter: true },
  { id: 'bic', label: 'BIC', tooltipMetric: 'bic', lowerIsBetter: true },
  { id: 'adj_rsq', label: 'Adjusted R²', tooltipMetric: 'adj_rsq', lowerIsBetter: false },
  { id: 'rse', label: 'RSE', tooltipMetric: 'rse', lowerIsBetter: true },
];

const DEFAULT_METRICS = ['test_smape', 'test_rsq', 'durbin_watson', 'max_p_value'];

// ============================================
// Helper Functions
// ============================================

function calculateHistogram(values: number[], numBins: number = 15): { bins: number[]; counts: number[] } {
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

function formatMetricValue(value: number | undefined, metric: string): string {
  if (value === undefined || isNaN(value)) return '-';

  if (metric.includes('rsq') || metric.includes('adj_rsq')) {
    return value.toFixed(3);
  }
  if (isMdaMetric(metric)) return formatMda(value);
  if (metric.includes('smape') || metric.includes('mape')) {
    return `${value.toFixed(1)}%`;
  }
  if (metric.includes('p_value') || metric === 'ljung_box_pvalue' || metric === 'shapiro_wilk_p' || metric === 'jarque_bera_pvalue') {
    return value < 0.001 ? '<0.001' : value.toFixed(3);
  }
  return value.toFixed(2);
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

/**
 * Compute a simple Gaussian KDE for a set of values.
 * Returns an array of density estimates at each bin center.
 */
function computeKDE(values: number[], bins: number[], bandwidth?: number): number[] {
  if (values.length === 0) return bins.map(() => 0);
  const n = values.length;
  // Use Silverman's rule of thumb for bandwidth
  const std = Math.sqrt(values.reduce((s, v) => s + (v - values.reduce((a, b) => a + b, 0) / n) ** 2, 0) / n) || 1;
  const h = bandwidth ?? 1.06 * std * Math.pow(n, -0.2);
  if (h === 0) return bins.map(() => 0);

  return bins.map((x) => {
    let sum = 0;
    for (const xi of values) {
      const u = (x - xi) / h;
      sum += Math.exp(-0.5 * u * u);
    }
    return sum / (n * h * Math.sqrt(2 * Math.PI));
  });
}

function MiniHistogram({ values, selectedMin, selectedMax, isDark: _isDark }: MiniHistogramProps) {
  const { bins, counts } = useMemo(() => calculateHistogram(values, 25), [values]);

  const kdePoints = useMemo(() => {
    if (values.length < 3) return null;
    const densities = computeKDE(values, bins);
    const maxDensity = Math.max(...densities);
    if (maxDensity === 0) return null;
    // Normalize to 0-100 range to match histogram height
    return densities.map((d) => (d / maxDensity) * 100);
  }, [values, bins]);

  const kdePath = useMemo(() => {
    if (!kdePoints || kdePoints.length === 0) return null;
    const width = 100; // percent
    const step = width / kdePoints.length;
    const points = kdePoints.map((h, i) => `${i * step + step / 2},${100 - h}`);
    return `M${points.join(' L')}`;
  }, [kdePoints]);

  if (bins.length === 0) {
    return <div className="h-12 bg-[var(--bg-tertiary)] rounded" />;
  }

  const maxCount = Math.max(...counts);

  return (
    <div className="h-12 relative">
      {/* Histogram bars */}
      <div className="absolute inset-0 flex items-end gap-px">
        {bins.map((bin, idx) => {
          const isInRange = bin >= selectedMin && bin <= selectedMax;
          const height = maxCount > 0 ? (counts[idx] / maxCount) * 100 : 0;

          return (
            <div
              key={idx}
              className="flex-1 transition-colors"
              style={{
                height: `${Math.max(height, 2)}%`,
                backgroundColor: isInRange
                  ? 'rgba(16, 185, 129, 0.7)'
                  : 'color-mix(in srgb, var(--text-faint) 25%, transparent)',
                borderRadius: '1px',
              }}
              title={`${formatMetricValue(bin, '')}: ${counts[idx]} models`}
            />
          );
        })}
      </div>
      {/* KDE curve overlay */}
      {kdePath && (
        <svg className="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 100 100" preserveAspectRatio="none">
          <path
            d={kdePath}
            fill="none"
            // original per-theme: dark rgba(16,185,129,0.9) / light rgba(5,150,105,0.8) -- --primary at midpoint alpha
            stroke="color-mix(in srgb, var(--primary) 85%, transparent)"
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
      )}
    </div>
  );
}

// ============================================
// Dual-handle Range Slider
// ============================================

interface RangeSliderProps {
  min: number;
  max: number;
  valueMin: number;
  valueMax: number;
  onChangeMin: (v: number) => void;
  onChangeMax: (v: number) => void;
}

function RangeSlider({ min, max, valueMin, valueMax, onChangeMin, onChangeMax }: RangeSliderProps) {
  const range = max - min || 1;
  const leftPct  = ((valueMin - min) / range) * 100;
  const rightPct = ((valueMax - min) / range) * 100;
  const step = range / 200 || 0.01;

  return (
    <div className="metric-slider relative h-5 flex items-center">
      {/* Track background */}
      <div className="absolute inset-x-0 h-1 bg-[var(--bg-secondary)] rounded-full" />
      {/* Active fill */}
      <div
        className="absolute h-1 bg-[var(--accent-text)] rounded-full pointer-events-none"
        style={{ left: `${leftPct}%`, right: `${100 - rightPct}%` }}
      />
      {/* Min handle (transparent range input) */}
      <input
        type="range"
        min={min} max={max} step={step}
        value={valueMin}
        onChange={(e) => {
          const v = parseFloat(e.target.value);
          if (v <= valueMax) onChangeMin(v);
        }}
        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
        style={{ zIndex: valueMin > max - range * 0.05 ? 5 : 3 }}
      />
      {/* Max handle (transparent range input) */}
      <input
        type="range"
        min={min} max={max} step={step}
        value={valueMax}
        onChange={(e) => {
          const v = parseFloat(e.target.value);
          if (v >= valueMin) onChangeMax(v);
        }}
        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
        style={{ zIndex: 4 }}
      />
      {/* Visible thumb — min */}
      <div
        className="absolute w-3 h-3 bg-[var(--accent-text)] rounded-full border-2 border-[var(--bg-primary)] shadow pointer-events-none"
        style={{ left: `calc(${leftPct}% - 6px)` }}
      />
      {/* Visible thumb — max */}
      <div
        className="absolute w-3 h-3 bg-[var(--accent-text)] rounded-full border-2 border-[var(--bg-primary)] shadow pointer-events-none"
        style={{ left: `calc(${rightPct}% - 6px)` }}
      />
    </div>
  );
}

// ============================================
// Single Metric Slicer Component
// ============================================

interface MetricSlicerProps {
  slicer: MetricSlicerRange;
  values: number[];
  onRangeChange: (metric: string, min: number, max: number) => void;
  isDark: boolean;
}

function MetricSlicer({ slicer, values, onRangeChange, isDark }: MetricSlicerProps) {
  const [localMin, setLocalMin] = useState(slicer.currentMin);
  const [localMax, setLocalMax] = useState(slicer.currentMax);

  const handleMinChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const val = parseFloat(e.target.value);
      if (!isNaN(val)) {
        setLocalMin(val);
        onRangeChange(slicer.metric, val, localMax);
      }
    },
    [slicer.metric, localMax, onRangeChange]
  );

  const handleMaxChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const val = parseFloat(e.target.value);
      if (!isNaN(val)) {
        setLocalMax(val);
        onRangeChange(slicer.metric, localMin, val);
      }
    },
    [slicer.metric, localMin, onRangeChange]
  );

  // Quick filter presets based on whether lower is better
  const applyPreset = useCallback(
    (preset: 'best' | 'top50' | 'all') => {
      const range = slicer.max - slicer.min;
      let newMin = slicer.min;
      let newMax = slicer.max;

      if (preset === 'all') {
        newMin = slicer.min;
        newMax = slicer.max;
      } else if (preset === 'best') {
        // Top 25% - depends on whether lower or higher is better
        if (slicer.lowerIsBetter) {
          newMin = slicer.min;
          newMax = slicer.min + range * 0.25;
        } else {
          newMin = slicer.max - range * 0.25;
          newMax = slicer.max;
        }
      } else if (preset === 'top50') {
        // Top 50%
        if (slicer.lowerIsBetter) {
          newMin = slicer.min;
          newMax = slicer.min + range * 0.5;
        } else {
          newMin = slicer.max - range * 0.5;
          newMax = slicer.max;
        }
      }

      setLocalMin(newMin);
      setLocalMax(newMax);
      onRangeChange(slicer.metric, newMin, newMax);
    },
    [slicer, onRangeChange]
  );

  const isModified = localMin !== slicer.min || localMax !== slicer.max;

  return (
    <div className="p-3 bg-[var(--bg-tertiary)] rounded-lg border border-[var(--border-secondary)]">
      {/* Label with Reset */}
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-semibold text-[var(--text-primary)] truncate inline-flex items-center gap-1">
          {slicer.label}
          <MetricTooltip metric={slicer.tooltipMetric} size="sm" />
        </span>
        {isModified && (
          <button
            onClick={() => {
              setLocalMin(slicer.min);
              setLocalMax(slicer.max);
              onRangeChange(slicer.metric, slicer.min, slicer.max);
            }}
            className="text-[var(--text-muted)] hover:text-[var(--accent-text)] transition-colors"
            title="Reset"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        )}
      </div>

      {/* Mini Histogram */}
      <div className="mb-2">
        <MiniHistogram
          values={values}
          selectedMin={localMin}
          selectedMax={localMax}
          isDark={isDark}
        />
      </div>

      {/* Range Slider */}
      <div className="mb-1 px-1">
        <RangeSlider
          min={slicer.min}
          max={slicer.max}
          valueMin={localMin}
          valueMax={localMax}
          onChangeMin={(v) => { setLocalMin(v); onRangeChange(slicer.metric, v, localMax); }}
          onChangeMax={(v) => { setLocalMax(v); onRangeChange(slicer.metric, localMin, v); }}
        />
      </div>

      {/* Current range display */}
      <div className="flex items-center justify-between text-xs text-[var(--text-muted)] px-1 mb-2">
        <span className="font-mono">{formatMetricValue(localMin, slicer.metric)}</span>
        <span>—</span>
        <span className="font-mono">{formatMetricValue(localMax, slicer.metric)}</span>
      </div>

      {/* Quick Preset Buttons */}
      <div className="flex gap-1 mb-2">
        <button
          onClick={() => applyPreset('best')}
          className={`flex-1 px-2 py-1 text-xs rounded transition-colors ${
            isModified && localMax <= slicer.min + (slicer.max - slicer.min) * 0.3
              ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]'
              : 'bg-[var(--bg-secondary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] border border-transparent'
          }`}
          title={slicer.lowerIsBetter ? 'Lowest 25%' : 'Highest 25%'}
        >
          Best
        </button>
        <button
          onClick={() => applyPreset('top50')}
          className={`flex-1 px-2 py-1 text-xs rounded transition-colors ${
            isModified && localMax <= slicer.min + (slicer.max - slicer.min) * 0.55 && localMax > slicer.min + (slicer.max - slicer.min) * 0.3
              ? 'bg-[color-mix(in_srgb,var(--warning)_20%,transparent)] text-[var(--warning-text)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]'
              : 'bg-[var(--bg-secondary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] border border-transparent'
          }`}
          title={slicer.lowerIsBetter ? 'Lowest 50%' : 'Highest 50%'}
        >
          Top 50%
        </button>
        <button
          onClick={() => applyPreset('all')}
          className={`flex-1 px-2 py-1 text-xs rounded transition-colors ${
            !isModified
              ? 'bg-[var(--bg-secondary)] text-[var(--text-secondary)] border border-[var(--border-secondary)]'
              : 'bg-[var(--bg-secondary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] border border-transparent'
          }`}
          title="Show all models"
        >
          All
        </button>
      </div>

      {/* Min/Max Inputs */}
      <div className="flex items-center gap-2">
        <Input
          type="number"
          value={localMin.toFixed(2)}
          onChange={handleMinChange}
          className="w-20 text-xs text-center"
          step="any"
        />
        <span className="text-[var(--text-muted)]">–</span>
        <Input
          type="number"
          value={localMax.toFixed(2)}
          onChange={handleMaxChange}
          className="w-20 text-xs text-center"
          step="any"
        />
      </div>
    </div>
  );
}

// ============================================
// Main Component
// ============================================

export function MetricSlicersPanel({ modelStats, onFilterChange, selectedMetrics = DEFAULT_METRICS }: MetricSlicersPanelProps) {
  const { theme } = useThemeStore();
  const isDark = theme === 'dark';
  const [isExpanded, setIsExpanded] = useState(false);
  const [slicerRanges, setSlicerRanges] = useState<Record<string, { min: number; max: number }>>({});

  // MC-4: drop slicer ranges for metrics that are no longer selected. The parent
  // is told on a microtask so this render does not update another component.
  const metricsKey = selectedMetrics.join('\0');
  const [prevMetricsKey, setPrevMetricsKey] = useState(metricsKey);
  if (metricsKey !== prevMetricsKey) {
    setPrevMetricsKey(metricsKey);
    const cleaned: Record<string, { min: number; max: number }> = {};
    let changed = false;
    for (const key of Object.keys(slicerRanges)) {
      if (selectedMetrics.includes(key)) {
        cleaned[key] = slicerRanges[key];
      } else {
        changed = true;
      }
    }
    if (changed) {
      setSlicerRanges(cleaned);
      const filteredIds = modelStats
        .filter((stats) => {
          return Object.entries(cleaned).every(([metricId, range]) => {
            const value = (stats as unknown as Record<string, unknown>)[metricId];
            if (typeof value !== 'number' || isNaN(value)) return true;
            return value >= range.min && value <= range.max;
          });
        })
        .map((s) => s.model_id);
      queueMicrotask(() => onFilterChange(filteredIds));
    }
  }

  // Calculate available slicers based on data
  const slicers = useMemo(() => {
    const result: MetricSlicerRange[] = [];

    selectedMetrics.forEach((metricId) => {
      const metricDef = AVAILABLE_METRICS.find((m) => m.id === metricId);
      if (!metricDef) return;

      const values = modelStats
        .map((s) => (s as unknown as Record<string, unknown>)[metricId])
        .filter((v): v is number => typeof v === 'number' && !isNaN(v));

      if (values.length === 0) return;

      const min = Math.min(...values);
      const max = Math.max(...values);

      // Get current range from state or use defaults
      const currentRange = slicerRanges[metricId] || { min, max };

      result.push({
        metric: metricId,
        label: metricDef.label,
        tooltipMetric: metricDef.tooltipMetric,
        min,
        max,
        currentMin: currentRange.min,
        currentMax: currentRange.max,
        lowerIsBetter: metricDef.lowerIsBetter,
      });
    });

    return result;
  }, [modelStats, selectedMetrics, slicerRanges]);

  // Get metric values for each slicer
  const metricValues = useMemo(() => {
    const result: Record<string, number[]> = {};

    selectedMetrics.forEach((metricId) => {
      result[metricId] = modelStats
        .map((s) => (s as unknown as Record<string, unknown>)[metricId])
        .filter((v): v is number => typeof v === 'number' && !isNaN(v));
    });

    return result;
  }, [modelStats, selectedMetrics]);

  // Handle range changes and filter models
  const handleRangeChange = useCallback(
    (metric: string, min: number, max: number) => {
      setSlicerRanges((prev) => ({
        ...prev,
        [metric]: { min, max },
      }));

      // Filter models based on all active slicers
      const newRanges = {
        ...slicerRanges,
        [metric]: { min, max },
      };

      const filteredIds = modelStats
        .filter((stats) => {
          return Object.entries(newRanges).every(([metricId, range]) => {
            const value = (stats as unknown as Record<string, unknown>)[metricId];
            if (typeof value !== 'number' || isNaN(value)) return true;
            return value >= range.min && value <= range.max;
          });
        })
        .map((s) => s.model_id);

      onFilterChange(filteredIds);
    },
    [slicerRanges, modelStats, onFilterChange]
  );

  // Reset all slicers
  const handleResetAll = useCallback(() => {
    setSlicerRanges({});
    onFilterChange(modelStats.map((s) => s.model_id));
  }, [modelStats, onFilterChange]);

  // Count active filters
  const activeFilterCount = Object.keys(slicerRanges).length;

  if (slicers.length === 0) {
    return null;
  }

  return (
    <Card>
      <CardHeader
        onClick={() => setIsExpanded(!isExpanded)}
        className="cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
      >
        {isExpanded ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
        <Sliders className="w-5 h-5" />
        Metric Filters
        {activeFilterCount > 0 && (
          <Badge variant="warning" size="sm" className="ml-2">
            {activeFilterCount} active
          </Badge>
        )}
        <div className="ml-auto flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
          {activeFilterCount > 0 && (
            <Button variant="ghost" size="sm" onClick={handleResetAll}>
              <RotateCcw className="w-3 h-3 mr-1" />
              Reset All
            </Button>
          )}
        </div>
      </CardHeader>

      {isExpanded && (
        <CardContent>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
            {slicers.map((slicer) => (
              <MetricSlicer
                key={slicer.metric}
                slicer={slicer}
                values={metricValues[slicer.metric] || []}
                onRangeChange={handleRangeChange}
                isDark={isDark}
              />
            ))}
          </div>
          <p className="text-xs text-[var(--text-muted)] mt-3">
            Use preset buttons (Best, Top 50%, All) or enter custom min/max values to filter models.
          </p>
        </CardContent>
      )}
    </Card>
  );
}
