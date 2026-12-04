/**
 * Metrics & Ranking Panel
 * Unified panel combining:
 *   1. Metric Selection  – checkboxes to pick which metrics appear as slicers
 *   2. Ranking Weights   – weight sliders for composite metric scoring
 *   3. Constraints       – p-value constraint to filter/flag models
 */

import { useState, useMemo, useCallback, useEffect, useRef } from 'react';
import { BarChart2, RotateCcw, ChevronDown, ChevronRight, AlertTriangle } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Button } from '../ui/Button';
import { Badge } from '../ui/Badge';
import { Input } from '../ui/Input';
import { Switch } from '../ui/Switch';
import { Select } from '../ui/Select';
import { MetricTooltip } from '../ui/MetricTooltip';
import type { ModelStats, RankedModel } from '../../types/modelResults';
import type { MetricWeight } from '../../features/dashboard/model-comparison';
import { COMPOSITE_METRIC_OPTIONS } from '../../features/dashboard/model-comparison';
import { X, Plus } from 'lucide-react';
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

/** @deprecated Use MetricConstraint[] instead */
export interface PValueConstraint {
  enabled: boolean;
  threshold: number;
}

export type ConstraintOperator = '>' | '<' | '>=' | '<=' | '=';

export interface MetricConstraint {
  id: string;
  metric: string;
  operator: ConstraintOperator;
  threshold: number;
  enabled: boolean;
}

export interface MetricsRankingPanelProps {
  /** All model stats (pre-filter, for building slicer ranges) */
  modelStats: ModelStats[];
  /** Called when slicer filters change – passes filtered model IDs */
  onFilterChange: (filteredModelIds: string[]) => void;
  /** Currently selected slicer metrics */
  selectedMetrics: string[];
  /** Called when selected metrics change */
  onSelectedMetricsChange: (metrics: string[]) => void;
  /** Custom ranking weights */
  customWeights: MetricWeight[];
  /** Called when a weight changes */
  onWeightChange: (index: number, field: 'metric' | 'weight', value: string | number) => void;
  /** Called to add a weight row */
  onAddWeight: () => void;
  /** Called to remove a weight row */
  onRemoveWeight: (index: number) => void;
  /** Whether custom ranking is active */
  customRankingEnabled: boolean;
  onCustomRankingEnabledChange: (v: boolean) => void;
  /** Dynamic metric constraints */
  constraints: MetricConstraint[];
  onConstraintsChange: (constraints: MetricConstraint[]) => void;
  /** Ranked models (used to apply constraint feedback) */
  rankedModels: RankedModel[];
  /** Called with model IDs that fail any constraint */
  onConstraintViolators: (modelIds: string[]) => void;
  /** Whether to show CV metrics in the metric selection list (default: true) */
  showCVMetrics?: boolean;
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

// ============================================
// Helper – mini histogram + range slider (kept from original MetricSlicersPanel)
// ============================================

function calculateHistogram(values: number[], numBins: number = 15): { bins: number[]; counts: number[] } {
  if (values.length === 0) return { bins: [], counts: [] };
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  const binWidth = range / numBins;
  const bins: number[] = [];
  const counts: number[] = new Array(numBins).fill(0);
  for (let i = 0; i < numBins; i++) bins.push(min + (i + 0.5) * binWidth);
  values.forEach((val) => {
    const binIndex = Math.min(Math.floor((val - min) / binWidth), numBins - 1);
    counts[binIndex]++;
  });
  return { bins, counts };
}

function formatMetricValue(value: number | undefined, metric: string): string {
  if (value === undefined || isNaN(value)) return '-';
  if (metric.includes('rsq') || metric.includes('adj_rsq')) return value.toFixed(3);
  if (isMdaMetric(metric)) return formatMda(value);
  if (metric.includes('smape') || metric.includes('mape')) return `${value.toFixed(1)}%`;
  if (metric.includes('p_value') || metric === 'ljung_box_pvalue' || metric === 'shapiro_wilk_p' || metric === 'jarque_bera_pvalue') {
    return value < 0.001 ? '<0.001' : value.toFixed(3);
  }
  return value.toFixed(2);
}

interface MiniHistogramProps { values: number[]; selectedMin: number; selectedMax: number; }

function MiniHistogram({ values, selectedMin, selectedMax }: MiniHistogramProps) {
  const { bins, counts } = useMemo(() => calculateHistogram(values, 25), [values]);
  if (bins.length === 0) return <div className="h-12 bg-[var(--bg-tertiary)] rounded" />;
  const maxCount = Math.max(...counts);
  return (
    <div className="h-12 relative">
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
    </div>
  );
}

interface RangeSliderProps { min: number; max: number; valueMin: number; valueMax: number; onChangeMin: (v: number) => void; onChangeMax: (v: number) => void; }

/**
 * H-P0-14: one pointer-event dual-thumb control. Each thumb is a 28px dot in a
 * 44px hit zone with `touch-action: none` and pointer capture, so a finger can
 * grab it (the previous stacked native inputs had a 0x0 thumb). Keyboard users
 * keep arrow/Home/End on each `role="slider"` thumb.
 */
function RangeSlider({ min, max, valueMin, valueMax, onChangeMin, onChangeMax }: RangeSliderProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const range = max - min || 1;
  const pct = (v: number) => Math.min(100, Math.max(0, ((v - min) / range) * 100));
  const leftPct = pct(valueMin);
  const rightPct = pct(valueMax);
  const step = range / 200 || 0.01;

  const valueFromPointer = (clientX: number): number => {
    const rect = trackRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return min;
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    return min + ratio * range;
  };

  const dragProps = (which: 'min' | 'max') => ({
    onPointerDown: (e: React.PointerEvent<HTMLDivElement>) => {
      e.currentTarget.setPointerCapture(e.pointerId);
      e.currentTarget.dataset.dragging = 'true';
      e.currentTarget.focus();
    },
    onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.currentTarget.dataset.dragging !== 'true') return;
      const v = valueFromPointer(e.clientX);
      if (which === 'min') onChangeMin(Math.min(v, valueMax));
      else onChangeMax(Math.max(v, valueMin));
    },
    onPointerUp: (e: React.PointerEvent<HTMLDivElement>) => {
      delete e.currentTarget.dataset.dragging;
      if (e.currentTarget.hasPointerCapture?.(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    },
    onPointerCancel: (e: React.PointerEvent<HTMLDivElement>) => {
      delete e.currentTarget.dataset.dragging;
    },
    onKeyDown: (e: React.KeyboardEvent<HTMLDivElement>) => {
      const current = which === 'min' ? valueMin : valueMax;
      let next = current;
      if (e.key === 'ArrowRight' || e.key === 'ArrowUp') next = current + step;
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') next = current - step;
      else if (e.key === 'Home') next = min;
      else if (e.key === 'End') next = max;
      else return;
      e.preventDefault();
      next = Math.min(max, Math.max(min, next));
      if (which === 'min') onChangeMin(Math.min(next, valueMax));
      else onChangeMax(Math.max(next, valueMin));
    },
  });

  const thumbClass =
    'absolute top-1/2 flex h-11 w-11 -translate-x-1/2 -translate-y-1/2 cursor-grab items-center justify-center rounded-full outline-none active:cursor-grabbing focus-visible:ring-2 focus-visible:ring-[var(--ring)]';

  return (
    <div className="metric-slider relative flex h-11 items-center px-[22px]" style={{ touchAction: 'none' }}>
      <div ref={trackRef} className="relative h-full w-full">
        <div className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 rounded-full bg-[var(--bg-secondary)]" />
        <div
          className="pointer-events-none absolute top-1/2 h-1 -translate-y-1/2 rounded-full bg-[var(--accent-text)]"
          style={{ left: `${leftPct}%`, right: `${100 - rightPct}%` }}
        />
        <div
          role="slider"
          tabIndex={0}
          aria-label="Minimum"
          aria-valuemin={min}
          aria-valuemax={valueMax}
          aria-valuenow={valueMin}
          className={thumbClass}
          style={{ left: `${leftPct}%`, touchAction: 'none', zIndex: leftPct > 95 ? 5 : 3 }}
          {...dragProps('min')}
        >
          <span className="pointer-events-none block h-7 w-7 rounded-full border-2 border-[var(--bg-primary)] bg-[var(--accent-text)] shadow" />
        </div>
        <div
          role="slider"
          tabIndex={0}
          aria-label="Maximum"
          aria-valuemin={valueMin}
          aria-valuemax={max}
          aria-valuenow={valueMax}
          className={thumbClass}
          style={{ left: `${rightPct}%`, touchAction: 'none', zIndex: 4 }}
          {...dragProps('max')}
        >
          <span className="pointer-events-none block h-7 w-7 rounded-full border-2 border-[var(--bg-primary)] bg-[var(--accent-text)] shadow" />
        </div>
      </div>
    </div>
  );
}

interface MetricSlicerItemProps { slicer: MetricSlicerRange; values: number[]; onRangeChange: (metric: string, min: number, max: number) => void; }

function MetricSlicerItem({ slicer, values, onRangeChange }: MetricSlicerItemProps) {
  const [localMin, setLocalMin] = useState(slicer.currentMin);
  const [localMax, setLocalMax] = useState(slicer.currentMax);

  const handleMinChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const val = parseFloat(e.target.value);
    if (!isNaN(val)) { setLocalMin(val); onRangeChange(slicer.metric, val, localMax); }
  }, [slicer.metric, localMax, onRangeChange]);

  const handleMaxChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const val = parseFloat(e.target.value);
    if (!isNaN(val)) { setLocalMax(val); onRangeChange(slicer.metric, localMin, val); }
  }, [slicer.metric, localMin, onRangeChange]);

  const applyPreset = useCallback((preset: 'best' | 'top50' | 'all') => {
    const range = slicer.max - slicer.min;
    let newMin = slicer.min, newMax = slicer.max;
    if (preset === 'best') {
      if (slicer.lowerIsBetter) { newMin = slicer.min; newMax = slicer.min + range * 0.25; }
      else { newMin = slicer.max - range * 0.25; newMax = slicer.max; }
    } else if (preset === 'top50') {
      if (slicer.lowerIsBetter) { newMin = slicer.min; newMax = slicer.min + range * 0.5; }
      else { newMin = slicer.max - range * 0.5; newMax = slicer.max; }
    }
    setLocalMin(newMin); setLocalMax(newMax);
    onRangeChange(slicer.metric, newMin, newMax);
  }, [slicer, onRangeChange]);

  const isModified = localMin !== slicer.min || localMax !== slicer.max;

  return (
    <div className="p-3 bg-[var(--bg-tertiary)] rounded-lg border border-[var(--border-secondary)]">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-semibold text-[var(--text-primary)] truncate inline-flex items-center gap-1">
          {slicer.label}
          <MetricTooltip metric={slicer.tooltipMetric} size="sm" />
        </span>
        {isModified && (
          <button onClick={() => { setLocalMin(slicer.min); setLocalMax(slicer.max); onRangeChange(slicer.metric, slicer.min, slicer.max); }}
            className="shell-hit inline-flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--accent-text)] transition-colors" title="Reset" aria-label="Reset range">
            <RotateCcw className="w-3 h-3" />
          </button>
        )}
      </div>
      <div className="mb-2">
        <MiniHistogram values={values} selectedMin={localMin} selectedMax={localMax} />
      </div>
      <div className="mb-1 px-1">
        <RangeSlider min={slicer.min} max={slicer.max} valueMin={localMin} valueMax={localMax}
          onChangeMin={(v) => { setLocalMin(v); onRangeChange(slicer.metric, v, localMax); }}
          onChangeMax={(v) => { setLocalMax(v); onRangeChange(slicer.metric, localMin, v); }}
        />
      </div>
      <div className="flex items-center justify-between text-xs text-[var(--text-muted)] px-1 mb-2">
        <span className="font-mono">{formatMetricValue(localMin, slicer.metric)}</span>
        <span>—</span>
        <span className="font-mono">{formatMetricValue(localMax, slicer.metric)}</span>
      </div>
      <div className="flex gap-1 mb-2">
        {(['best', 'top50', 'all'] as const).map((preset) => (
          <button key={preset} onClick={() => applyPreset(preset)}
            className="shell-hit flex-1 px-2 py-1 text-xs rounded transition-colors bg-[var(--bg-secondary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] border border-transparent"
            title={preset === 'all' ? 'Show all' : preset === 'best' ? (slicer.lowerIsBetter ? 'Lowest 25%' : 'Highest 25%') : (slicer.lowerIsBetter ? 'Lowest 50%' : 'Highest 50%')}
          >
            {preset === 'top50' ? 'Top 50%' : preset.charAt(0).toUpperCase() + preset.slice(1)}
          </button>
        ))}
      </div>
      <div className="flex items-center gap-2">
        <Input type="number" value={localMin.toFixed(2)} onChange={handleMinChange} className="w-20 text-xs text-center" step="any" />
        <span className="text-[var(--text-muted)]">–</span>
        <Input type="number" value={localMax.toFixed(2)} onChange={handleMaxChange} className="w-20 text-xs text-center" step="any" />
      </div>
    </div>
  );
}

// ============================================
// Sub-section header component
// ============================================

interface SectionHeaderProps { title: string; isOpen: boolean; onToggle: () => void; badge?: React.ReactNode; }

function SectionHeader({ title, isOpen, onToggle, badge }: SectionHeaderProps) {
  return (
    <button
      type="button"
      onClick={onToggle}
      className="w-full flex items-center gap-2 py-2 text-left hover:text-[var(--accent-text)] transition-colors"
    >
      {isOpen ? <ChevronDown className="w-3.5 h-3.5 text-[var(--text-muted)]" /> : <ChevronRight className="w-3.5 h-3.5 text-[var(--text-muted)]" />}
      <span className="text-sm font-semibold text-[var(--text-secondary)]">{title}</span>
      {badge && <span className="ml-auto">{badge}</span>}
    </button>
  );
}

// ============================================
// Main Component
// ============================================

export function MetricsRankingPanel({
  modelStats,
  onFilterChange,
  selectedMetrics,
  onSelectedMetricsChange,
  customWeights,
  onWeightChange,
  onAddWeight,
  onRemoveWeight,
  customRankingEnabled,
  onCustomRankingEnabledChange,
  constraints,
  onConstraintsChange,
  rankedModels,
  onConstraintViolators,
  showCVMetrics = true,
}: MetricsRankingPanelProps) {
  // Filter available metrics based on CV toggle
  const filteredMetrics = useMemo(
    () => showCVMetrics ? AVAILABLE_METRICS : AVAILABLE_METRICS.filter((m) => !m.id.startsWith('cv_')),
    [showCVMetrics]
  );

  // Panel collapsed state
  const [isPanelOpen, setIsPanelOpen] = useState(false);

  // Sub-section collapsed states
  const [metricSelectionOpen, setMetricSelectionOpen] = useState(true);
  const [rankingWeightsOpen, setRankingWeightsOpen] = useState(true);
  const [constraintsOpen, setConstraintsOpen] = useState(true);

  // Slicer range state
  const [slicerRanges, setSlicerRanges] = useState<Record<string, { min: number; max: number }>>({});

  // Drop slicer ranges for metrics that are no longer selected. The parent is
  // told on a microtask so this render does not update another component.
  const metricsKey = selectedMetrics.join('\0');
  const [prevMetricsKey, setPrevMetricsKey] = useState(metricsKey);
  if (metricsKey !== prevMetricsKey) {
    setPrevMetricsKey(metricsKey);
    const cleaned: Record<string, { min: number; max: number }> = {};
    let changed = false;
    for (const key of Object.keys(slicerRanges)) {
      if (selectedMetrics.includes(key)) cleaned[key] = slicerRanges[key];
      else changed = true;
    }
    if (changed) {
      setSlicerRanges(cleaned);
      const filteredIds = modelStats.filter((stats) =>
        Object.entries(cleaned).every(([metricId, range]) => {
          const value = (stats as unknown as Record<string, unknown>)[metricId];
          if (typeof value !== 'number' || isNaN(value)) return true;
          return value >= range.min && value <= range.max;
        })
      ).map((s) => s.model_id);
      queueMicrotask(() => onFilterChange(filteredIds));
    }
  }

  // Build slicers from selected metrics
  const slicers = useMemo(() => {
    const result: MetricSlicerRange[] = [];
    selectedMetrics.forEach((metricId) => {
      const metricDef = filteredMetrics.find((m) => m.id === metricId);
      if (!metricDef) return;
      const values = modelStats.map((s) => (s as unknown as Record<string, unknown>)[metricId])
        .filter((v): v is number => typeof v === 'number' && !isNaN(v));
      if (values.length === 0) return;
      const min = Math.min(...values);
      const max = Math.max(...values);
      const currentRange = slicerRanges[metricId] || { min, max };
      result.push({ metric: metricId, label: metricDef.label, tooltipMetric: metricDef.tooltipMetric, min, max, currentMin: currentRange.min, currentMax: currentRange.max, lowerIsBetter: metricDef.lowerIsBetter });
    });
    return result;
  }, [modelStats, selectedMetrics, slicerRanges, filteredMetrics]);

  const metricValues = useMemo(() => {
    const result: Record<string, number[]> = {};
    selectedMetrics.forEach((metricId) => {
      result[metricId] = modelStats.map((s) => (s as unknown as Record<string, unknown>)[metricId])
        .filter((v): v is number => typeof v === 'number' && !isNaN(v));
    });
    return result;
  }, [modelStats, selectedMetrics]);

  const handleRangeChange = useCallback((metric: string, min: number, max: number) => {
    setSlicerRanges((prev) => ({ ...prev, [metric]: { min, max } }));
    const newRanges = { ...slicerRanges, [metric]: { min, max } };
    const filteredIds = modelStats.filter((stats) =>
      Object.entries(newRanges).every(([metricId, range]) => {
        const value = (stats as unknown as Record<string, unknown>)[metricId];
        if (typeof value !== 'number' || isNaN(value)) return true;
        return value >= range.min && value <= range.max;
      })
    ).map((s) => s.model_id);
    onFilterChange(filteredIds);
  }, [slicerRanges, modelStats, onFilterChange]);

  const handleResetAllSlicers = useCallback(() => {
    setSlicerRanges({});
    onFilterChange(modelStats.map((s) => s.model_id));
  }, [modelStats, onFilterChange]);

  const activeFilterCount = Object.keys(slicerRanges).length;

  // Dynamic constraints: compute violators across all enabled constraints
  const constraintViolators = useMemo(() => {
    const enabledConstraints = constraints.filter((c) => c.enabled);
    if (enabledConstraints.length === 0) return new Set<string>();

    return new Set(
      rankedModels
        .filter((m) => {
          const rec = m as unknown as Record<string, unknown>;
          return enabledConstraints.some((c) => {
            const val = rec[c.metric];
            if (typeof val !== 'number' || isNaN(val)) return false;
            switch (c.operator) {
              case '>': return val > c.threshold;
              case '<': return val < c.threshold;
              case '>=': return val >= c.threshold;
              case '<=': return val <= c.threshold;
              case '=': return Math.abs(val - c.threshold) <= 1e-9;
              default: return false;
            }
          });
        })
        .map((m) => m.model_id)
    );
  }, [constraints, rankedModels]);

  // Constraint helpers
  const addConstraint = useCallback(() => {
    const newConstraint: MetricConstraint = {
      id: `c_${Date.now()}`,
      metric: 'max_p_value',
      operator: '>',
      threshold: 0.05,
      enabled: true,
    };
    onConstraintsChange([...constraints, newConstraint]);
  }, [constraints, onConstraintsChange]);

  const updateConstraint = useCallback((id: string, updates: Partial<MetricConstraint>) => {
    onConstraintsChange(
      constraints.map((c) => (c.id === id ? { ...c, ...updates } : c))
    );
  }, [constraints, onConstraintsChange]);

  const removeConstraint = useCallback((id: string) => {
    onConstraintsChange(constraints.filter((c) => c.id !== id));
  }, [constraints, onConstraintsChange]);

  // Notify parent of constraint violators
  useEffect(() => {
    onConstraintViolators(Array.from(constraintViolators));
  }, [constraintViolators, onConstraintViolators]);

  // Compute composite score total for display
  const compositeTotal = Math.round(customWeights.reduce((s, w) => s + w.weight, 0));

  const toggleMetric = useCallback((metricId: string) => {
    if (selectedMetrics.includes(metricId)) {
      onSelectedMetricsChange(selectedMetrics.filter((m) => m !== metricId));
    } else {
      onSelectedMetricsChange([...selectedMetrics, metricId]);
    }
  }, [selectedMetrics, onSelectedMetricsChange]);

  // Count total active state for badge
  const enabledConstraintCount = constraints.filter((c) => c.enabled).length;
  const totalActiveCount = activeFilterCount + enabledConstraintCount + (customRankingEnabled ? 1 : 0);

  return (
    <Card>
      <CardHeader
        onClick={() => setIsPanelOpen(!isPanelOpen)}
        className="cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
      >
        {isPanelOpen ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
        <BarChart2 className="w-5 h-5" />
        Metrics &amp; Ranking
        {totalActiveCount > 0 && (
          <Badge variant="warning" size="sm" className="ml-2">
            {totalActiveCount} active
          </Badge>
        )}
        <div className="ml-auto flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
          {activeFilterCount > 0 && (
            <Button variant="ghost" size="sm" onClick={handleResetAllSlicers}>
              <RotateCcw className="w-3 h-3 mr-1" />
              Reset Filters
            </Button>
          )}
        </div>
      </CardHeader>

      {isPanelOpen && (
        <CardContent>
          <div className="space-y-0 divide-y divide-[var(--border-primary)]">

            {/* ── Section 1: Metric Selection ── */}
            <div className="pb-4">
              <SectionHeader
                title="Metric Selection"
                isOpen={metricSelectionOpen}
                onToggle={() => setMetricSelectionOpen(!metricSelectionOpen)}
                badge={
                  <span className="text-xs text-[var(--text-muted)]">{selectedMetrics.length} selected</span>
                }
              />
              {metricSelectionOpen && (
                <div className="mt-2 space-y-3">
                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-1.5">
                    {filteredMetrics.map((metric) => {
                      const isSelected = selectedMetrics.includes(metric.id);
                      return (
                        <label
                          key={metric.id}
                          className={`flex items-center gap-2 px-2 py-1.5 rounded cursor-pointer text-xs transition-colors ${
                            isSelected
                              ? 'bg-[color-mix(in_srgb,var(--accent-text)_15%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]'
                              : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] border border-transparent hover:border-[var(--border-secondary)]'
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={isSelected}
                            onChange={() => toggleMetric(metric.id)}
                            className="rounded border-[var(--border-primary)] text-[var(--accent-text)] focus:ring-[var(--accent-text)] w-3 h-3"
                          />
                          <span className="truncate">{metric.label}</span>
                        </label>
                      );
                    })}
                  </div>
                  {/* Slicer range controls (shown below checkbox list) */}
                  {slicers.length > 0 && (
                    <div className="mt-3">
                      <div className="text-xs text-[var(--text-muted)] mb-2">
                        Range filters{activeFilterCount > 0 && <span className="ml-1 text-[var(--warning-text)]">({activeFilterCount} active)</span>}
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
                        {slicers.map((slicer) => (
                          <MetricSlicerItem
                            key={slicer.metric}
                            slicer={slicer}
                            values={metricValues[slicer.metric] || []}
                            onRangeChange={handleRangeChange}
                          />
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* ── Section 2: Ranking Weights ── */}
            <div className="py-4">
              <SectionHeader
                title="Ranking Weights"
                isOpen={rankingWeightsOpen}
                onToggle={() => setRankingWeightsOpen(!rankingWeightsOpen)}
                badge={
                  <div className="flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
                    <span className="text-xs text-[var(--text-muted)]">Enable</span>
                    <Switch checked={customRankingEnabled} onChange={onCustomRankingEnabledChange} size="sm" />
                  </div>
                }
              />
              {rankingWeightsOpen && (
                <div className="mt-2 space-y-3">
                  <p className="text-xs text-[var(--text-muted)]">
                    Assign weights to up to 3 metrics. Models are scored using min-max normalisation and weighted sum.
                    The "Composite" column appears in the summary table when enabled.
                  </p>
                  {customWeights.map((w, idx) => (
                    <div key={idx} className="flex items-center gap-2">
                      <Select
                        value={w.metric}
                        onChange={(v) => onWeightChange(idx, 'metric', v)}
                        options={COMPOSITE_METRIC_OPTIONS}
                        className="w-40"
                        aria-label="Composite ranking metric"
                      />
                      <input
                        type="range"
                        min={0} max={100}
                        value={Math.round(w.weight)}
                        onChange={(e) => onWeightChange(idx, 'weight', parseInt(e.target.value, 10))}
                        className="flex-1 accent-[var(--accent-text)]"
                        aria-label={`Weight for ${w.metric}`}
                      />
                      <span className="text-xs text-[var(--text-secondary)] w-12 text-right font-mono">
                        {Math.round(w.weight)}%
                      </span>
                      {customWeights.length > 1 && (
                        <Button variant="ghost" size="sm" onClick={() => onRemoveWeight(idx)} className="text-[var(--destructive-text)]">
                          <X className="w-3 h-3" />
                        </Button>
                      )}
                    </div>
                  ))}
                  {customWeights.length < 3 && (
                    <Button variant="ghost" size="sm" onClick={onAddWeight}>
                      + Add Metric
                    </Button>
                  )}
                  {customRankingEnabled && (
                    <div className="text-xs text-[var(--text-muted)]">
                      Weights sum to {compositeTotal}%.
                      {' '}Composite scores are shown in the summary table.
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* ── Section 3: Constraints ── */}
            <div className="pt-4">
              <SectionHeader
                title="Constraints"
                isOpen={constraintsOpen}
                onToggle={() => setConstraintsOpen(!constraintsOpen)}
                badge={
                  enabledConstraintCount > 0
                    ? <Badge variant="warning" size="sm">{enabledConstraintCount} active</Badge>
                    : undefined
                }
              />
              {constraintsOpen && (
                <div className="mt-2 space-y-3">
                  <p className="text-xs text-[var(--text-muted)]">
                    Add constraints to flag models that violate metric thresholds.
                    Flagged models are shown at the bottom of the ranking table with a warning indicator.
                  </p>

                  {/* Dynamic constraint rows */}
                  {constraints.map((constraint) => {
                    const metricInfo = filteredMetrics.find((m) => m.id === constraint.metric);
                    const violatorCount = (() => {
                      if (!constraint.enabled) return 0;
                      return rankedModels.filter((m) => {
                        const val = (m as unknown as Record<string, unknown>)[constraint.metric];
                        if (typeof val !== 'number' || isNaN(val)) return false;
                        switch (constraint.operator) {
                          case '>': return val > constraint.threshold;
                          case '<': return val < constraint.threshold;
                          case '>=': return val >= constraint.threshold;
                          case '<=': return val <= constraint.threshold;
                          case '=': return Math.abs(val - constraint.threshold) <= 1e-9;
                          default: return false;
                        }
                      }).length;
                    })();

                    return (
                      <div
                        key={constraint.id}
                        className="p-3 rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-secondary)]"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2 flex-1 min-w-0">
                            <Switch
                              checked={constraint.enabled}
                              onChange={(v) => updateConstraint(constraint.id, { enabled: v })}
                              size="sm"
                              aria-label={`Enable ${metricInfo?.label ?? constraint.metric} constraint`}
                            />
                            {/* Metric selector */}
                            <select
                              value={constraint.metric}
                              onChange={(e) => updateConstraint(constraint.id, { metric: e.target.value })}
                              aria-label="Constraint metric"
                              className="text-xs bg-[var(--bg-secondary)] text-[var(--text-primary)] border border-[var(--border-primary)] rounded px-2 py-1.5 max-w-[140px]"
                            >
                              {filteredMetrics.map((m) => (
                                <option key={m.id} value={m.id}>{m.label}</option>
                              ))}
                            </select>
                            {/* Operator selector */}
                            <select
                              value={constraint.operator}
                              onChange={(e) => updateConstraint(constraint.id, { operator: e.target.value as ConstraintOperator })}
                              aria-label="Constraint comparison operator"
                              className="text-xs bg-[var(--bg-secondary)] text-[var(--text-primary)] border border-[var(--border-primary)] rounded px-2 py-1.5 w-14 text-center"
                            >
                              <option value=">">&gt;</option>
                              <option value="<">&lt;</option>
                              <option value=">=">&ge;</option>
                              <option value="<=">&le;</option>
                              <option value="=">=</option>
                            </select>
                            {/* Threshold input */}
                            <Input
                              type="number"
                              step="any"
                              value={constraint.threshold}
                              onChange={(e) => {
                                const val = parseFloat(e.target.value);
                                if (!isNaN(val)) {
                                  updateConstraint(constraint.id, { threshold: val });
                                }
                              }}
                              className="w-20 text-xs text-center"
                            />
                          </div>
                          <button
                            onClick={() => removeConstraint(constraint.id)}
                            className="p-1 rounded hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--destructive-text)] transition-colors flex-shrink-0"
                            title="Remove constraint"
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        </div>
                        {/* Violation feedback */}
                        {constraint.enabled && violatorCount > 0 && (
                          <div className="flex items-center gap-2 text-xs text-[var(--warning-text)] mt-2">
                            <AlertTriangle className="w-3.5 h-3.5" />
                            {violatorCount} model{violatorCount !== 1 ? 's' : ''} violate{violatorCount === 1 ? 's' : ''} {metricInfo?.label ?? constraint.metric} {constraint.operator} {constraint.threshold}
                          </div>
                        )}
                        {constraint.enabled && violatorCount === 0 && rankedModels.length > 0 && (
                          <div className="text-xs text-[var(--success-text)] mt-2">
                            All models pass this constraint.
                          </div>
                        )}
                      </div>
                    );
                  })}

                  {/* Add constraint button */}
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={addConstraint}
                    className="w-full border border-dashed border-[var(--border-primary)] hover:border-[color-mix(in_srgb,var(--accent-text)_50%,transparent)]"
                  >
                    <Plus className="w-3.5 h-3.5 mr-1.5" />
                    Add Constraint
                  </Button>

                  {/* Overall summary */}
                  {enabledConstraintCount > 0 && constraintViolators.size > 0 && (
                    <div className="flex items-center gap-2 text-xs text-[var(--warning-text)] pt-1">
                      <AlertTriangle className="w-3.5 h-3.5" />
                      {constraintViolators.size} model{constraintViolators.size !== 1 ? 's' : ''} flagged across {enabledConstraintCount} constraint{enabledConstraintCount !== 1 ? 's' : ''}
                    </div>
                  )}
                  {enabledConstraintCount > 0 && constraintViolators.size === 0 && rankedModels.length > 0 && (
                    <div className="text-xs text-[var(--success-text)] pt-1">
                      All models pass all constraints.
                    </div>
                  )}
                </div>
              )}
            </div>

          </div>
        </CardContent>
      )}
    </Card>
  );
}
