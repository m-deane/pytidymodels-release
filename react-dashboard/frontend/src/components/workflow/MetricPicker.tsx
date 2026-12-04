/**
 * Metric Picker Component
 * Allows selection and configuration of evaluation metrics
 */

import { useState } from 'react';
import { Check, ChevronDown, ArrowUp, ArrowDown, X, Plus } from 'lucide-react';
import { clsx } from 'clsx';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Badge } from '../ui/Badge';
import { HelpTooltip } from '../ui/Tooltip';
import {
  REGRESSION_METRICS,
  CLASSIFICATION_METRICS,
  type MetricDefinition,
} from '../../data/metricsDefinitions';

export interface MetricPickerProps {
  selectedMetrics: string[];
  onChange: (metrics: string[]) => void;
  primaryMetric?: string;
  onPrimaryChange?: (metric: string) => void;
  mode?: 'regression' | 'classification' | 'both';
  maxMetrics?: number;
  showWeights?: boolean;
  weights?: Record<string, number>;
  onWeightsChange?: (weights: Record<string, number>) => void;
}

export function MetricPicker({
  selectedMetrics,
  onChange,
  primaryMetric,
  onPrimaryChange,
  mode = 'regression',
  maxMetrics = 10,
  showWeights = false,
  weights = {},
  onWeightsChange,
}: MetricPickerProps) {
  const [isExpanded, setIsExpanded] = useState(false);
  const [activeTab, setActiveTab] = useState<'regression' | 'classification'>(
    mode === 'classification' ? 'classification' : 'regression'
  );

  const availableMetrics =
    mode === 'both'
      ? activeTab === 'regression'
        ? REGRESSION_METRICS
        : CLASSIFICATION_METRICS
      : mode === 'regression'
      ? REGRESSION_METRICS
      : CLASSIFICATION_METRICS;

  const toggleMetric = (metricId: string) => {
    if (selectedMetrics.includes(metricId)) {
      // Don't allow removing the primary metric
      if (metricId === primaryMetric) return;
      onChange(selectedMetrics.filter((m) => m !== metricId));
    } else {
      if (selectedMetrics.length >= maxMetrics) return;
      onChange([...selectedMetrics, metricId]);
    }
  };

  const setPrimary = (metricId: string) => {
    if (!selectedMetrics.includes(metricId)) {
      onChange([...selectedMetrics, metricId]);
    }
    onPrimaryChange?.(metricId);
  };

  const updateWeight = (metricId: string, weight: number) => {
    onWeightsChange?.({ ...weights, [metricId]: weight });
  };

  const getMetricInfo = (id: string): MetricDefinition | undefined => {
    return [...REGRESSION_METRICS, ...CLASSIFICATION_METRICS].find((m) => m.id === id);
  };

  return (
    <Card>
      <CardHeader
        onClick={() => setIsExpanded(!isExpanded)}
        className="cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
      >
        <div className="flex items-center gap-2 flex-1">
          <span>Evaluation Metrics</span>
          <Badge variant="outline" size="sm">
            {selectedMetrics.length} selected
          </Badge>
        </div>
        <ChevronDown
          className={clsx('w-4 h-4 transition-transform', isExpanded && 'rotate-180')}
        />
      </CardHeader>

      {isExpanded && (
        <CardContent className="space-y-4">
          {/* Selected Metrics Summary */}
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-sm text-[var(--text-muted)]">
              <span>Selected Metrics</span>
              <HelpTooltip
                content="Choose metrics to evaluate model performance. The primary metric is used for optimization."
              />
            </div>
            <div className="flex flex-wrap gap-2">
              {selectedMetrics.map((metricId) => {
                const metric = getMetricInfo(metricId);
                if (!metric) return null;
                return (
                  <div
                    key={metricId}
                    className={clsx(
                      'flex items-center gap-1.5 px-2 py-1 rounded-md text-sm',
                      primaryMetric === metricId
                        ? 'bg-[color-mix(in_srgb,var(--primary)_20%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                        : 'bg-[var(--bg-tertiary)] text-[var(--text-secondary)]'
                    )}
                  >
                    {metric.higherIsBetter ? (
                      <ArrowUp className="w-3 h-3 text-[var(--accent-text)]" />
                    ) : (
                      <ArrowDown className="w-3 h-3 text-[var(--destructive)]" />
                    )}
                    <span>{metric.name}</span>
                    {primaryMetric === metricId && (
                      <Badge variant="success" size="sm">
                        Primary
                      </Badge>
                    )}
                    {metricId !== primaryMetric && (
                      <button
                        onClick={() => toggleMetric(metricId)}
                        className="ml-1 hover:text-[var(--destructive-text)]"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                );
              })}
              {selectedMetrics.length === 0 && (
                <span className="text-sm text-[var(--text-muted)]">No metrics selected</span>
              )}
            </div>
          </div>

          {/* Metric Weights (optional) */}
          {showWeights && selectedMetrics.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-sm text-[var(--text-muted)]">
                <span>Metric Weights</span>
                <HelpTooltip content="Adjust weights for ranking models. Higher weight = more importance." />
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {selectedMetrics.map((metricId) => {
                  const metric = getMetricInfo(metricId);
                  if (!metric) return null;
                  return (
                    <div key={metricId} className="flex items-center gap-2">
                      <span className="text-xs text-[var(--text-secondary)] w-16 truncate">
                        {metric.name}
                      </span>
                      <input
                        type="range"
                        min="0"
                        max="100"
                        value={weights[metricId] ?? 50}
                        onChange={(e) => updateWeight(metricId, Number(e.target.value))}
                        className="flex-1 h-1 bg-[var(--bg-tertiary)] rounded-lg appearance-none cursor-pointer"
                      />
                      <span className="text-xs text-[var(--text-muted)] w-8">
                        {weights[metricId] ?? 50}%
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Mode Tabs (if both) */}
          {mode === 'both' && (
            <div className="flex gap-2 border-b border-[var(--border-primary)]">
              <button
                onClick={() => setActiveTab('regression')}
                className={clsx(
                  'px-3 py-2 text-sm font-medium transition-colors',
                  activeTab === 'regression'
                    ? 'text-[var(--accent-text)] border-b-2 border-[var(--accent-text)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
                )}
              >
                Regression
              </button>
              <button
                onClick={() => setActiveTab('classification')}
                className={clsx(
                  'px-3 py-2 text-sm font-medium transition-colors',
                  activeTab === 'classification'
                    ? 'text-[var(--accent-text)] border-b-2 border-[var(--accent-text)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
                )}
              >
                Classification
              </button>
            </div>
          )}

          {/* Available Metrics Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {availableMetrics.map((metric) => {
              const isSelected = selectedMetrics.includes(metric.id);
              const isPrimary = primaryMetric === metric.id;
              return (
                <div
                  key={metric.id}
                  className={clsx(
                    'p-3 rounded-lg border transition-colors cursor-pointer',
                    isSelected
                      ? 'bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                      : 'bg-[var(--bg-secondary)] border-[var(--border-primary)] hover:border-[var(--border-secondary)]'
                  )}
                  onClick={() => toggleMetric(metric.id)}
                >
                  <div className="flex items-start gap-2">
                    <div
                      className={clsx(
                        'w-5 h-5 rounded border flex items-center justify-center mt-0.5',
                        isSelected
                          ? 'bg-[var(--primary)] border-[var(--primary)]'
                          : 'border-[var(--border-secondary)]'
                      )}
                    >
                      {isSelected && <Check className="w-3 h-3 text-[var(--on-primary)]" />}
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-[var(--text-primary)]">
                          {metric.name}
                        </span>
                        {metric.higherIsBetter ? (
                          <ArrowUp className="w-3 h-3 text-[var(--accent-text)]" />
                        ) : (
                          <ArrowDown className="w-3 h-3 text-[var(--destructive)]" />
                        )}
                        {isPrimary && (
                          <Badge variant="success" size="sm">
                            Primary
                          </Badge>
                        )}
                      </div>
                      <p className="text-xs text-[var(--text-muted)] mt-0.5 line-clamp-2">
                        {metric.description}
                      </p>
                      {metric.formula && (
                        <code className="text-xs text-[var(--text-muted)] mt-1 block font-mono opacity-60">
                          {metric.formula}
                        </code>
                      )}
                    </div>
                    {isSelected && !isPrimary && onPrimaryChange && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          setPrimary(metric.id);
                        }}
                        className="text-xs text-[var(--text-muted)] hover:text-[var(--accent-text)] px-2 py-1 rounded hover:bg-[color-mix(in_srgb,var(--primary)_10%,transparent)]"
                      >
                        Set Primary
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </CardContent>
      )}
    </Card>
  );
}

// ============================================
// Quick Metric Selector (Compact Version)
// ============================================
export interface QuickMetricSelectProps {
  selectedMetrics: string[];
  onChange: (metrics: string[]) => void;
  mode?: 'regression' | 'classification';
}

export function QuickMetricSelect({
  selectedMetrics,
  onChange,
  mode = 'regression',
}: QuickMetricSelectProps) {
  const metrics = mode === 'regression' ? REGRESSION_METRICS : CLASSIFICATION_METRICS;

  return (
    <div className="flex flex-wrap gap-1">
      {metrics.slice(0, 7).map((metric) => {
        const isSelected = selectedMetrics.includes(metric.id);
        return (
          <button
            key={metric.id}
            onClick={() => {
              if (isSelected) {
                onChange(selectedMetrics.filter((m) => m !== metric.id));
              } else {
                onChange([...selectedMetrics, metric.id]);
              }
            }}
            className={clsx(
              'px-2 py-1 text-xs rounded-md transition-colors',
              isSelected
                ? 'bg-[color-mix(in_srgb,var(--primary)_20%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
            )}
          >
            {metric.name}
          </button>
        );
      })}
      <button className="px-2 py-1 text-xs text-[var(--text-muted)] hover:text-[var(--text-secondary)]">
        <Plus className="w-3 h-3" />
      </button>
    </div>
  );
}
