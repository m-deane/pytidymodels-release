/**
 * WaterfallChart Component
 * Plotly waterfall chart showing how each changed feature contributes to
 * the prediction delta from baseline.
 */

import { useState, useEffect, useMemo, useRef } from 'react';
import { SafePlot as Plot } from '../../charts/SafePlot';
import { Loader2 } from 'lucide-react';
import { useThemeStore } from '../../../store/themeStore';
import { useWorkflowStore } from '../../../store/workflowStore';
import { asOfBody } from '../../../services/asOf';
import { whatIfPredict } from '../../../api/whatif';

export interface WaterfallChartProps {
  workflowId: string;
  modelId?: string;
  /** E5whatif: group context for nested/grouped fits — must match the group
   * selected for the main prediction, or contributions would be computed
   * against the wrong per-group model. */
  groupVal?: string;
  /** All current feature values */
  featureValues: Record<string, unknown>;
  /** Default/baseline feature values */
  defaults: Record<string, unknown>;
  /** Set of changed feature names */
  changedFeatures: Set<string>;
  /** Overall baseline prediction */
  baseline: number | null;
  /** Overall current prediction */
  prediction: number | null;
  /**
   * Set when the main What-If prediction's baseline computation failed
   * (WhatIfPanel's useWhatIfPrediction.baselineError). Every per-feature call
   * below uses the same `baseline_features` (defaults), so a failed baseline
   * fails identically for all of them — short-circuit rather than firing N
   * doomed requests and coercing each to a fabricated 0 contribution.
   */
  baselineError?: string | null;
}

interface FeatureContribution {
  name: string;
  contribution: number;
}

/** Truncate long feature names for chart labels */
function truncateLabel(name: string, maxLen: number = 20): string {
  if (name.length <= maxLen) return name;
  return name.slice(0, maxLen - 1) + '\u2026';
}

export function WaterfallChart({
  workflowId,
  modelId,
  groupVal,
  featureValues,
  defaults,
  changedFeatures,
  baseline,
  prediction,
  baselineError,
}: WaterfallChartProps) {
  const { theme } = useThemeStore();
  const isDark = theme === 'dark';
  const [storedContributions, setContributions] = useState<FeatureContribution[]>([]);
  const [storedFailed, setFailedFeatures] = useState<string[]>([]);
  const [storedLoading, setIsLoading] = useState(false);
  const [storedError, setComputeError] = useState<string | null>(null);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const blocked =
    !workflowId || changedFeatures.size === 0 || baseline === null || prediction === null;
  const baselineFailed = !blocked && Boolean(baselineError);
  const contributions = blocked || baselineFailed ? [] : storedContributions;
  const failedFeatures = blocked ? [] : baselineFailed ? Array.from(changedFeatures) : storedFailed;
  const computeError = blocked || baselineFailed ? null : storedError;
  const isLoading = blocked || baselineFailed ? false : storedLoading;

  // Compute per-feature contributions (debounced to avoid spamming API)
  // For each changed feature, predict with ONLY that feature changed (others at default)
  // and compute delta from baseline
  useEffect(() => {
    if (
      !workflowId ||
      changedFeatures.size === 0 ||
      baseline === null ||
      prediction === null
    ) {
      return;
    }

    // The overall baseline already failed (all per-feature calls below reuse
    // the identical `baseline_features: defaults`, so they would fail too) —
    // skip the N doomed API calls. The render derives an empty chart and lists
    // every changed feature as failed.
    if (baselineError) {
      return;
    }

    // Debounce waterfall computation (500ms) since it makes N API calls
    if (debounceRef.current) {
      clearTimeout(debounceRef.current);
    }

    let cancelled = false;

    debounceRef.current = setTimeout(() => {
      setIsLoading(true);
      setComputeError(null);

      const changedArray = Array.from(changedFeatures);

      Promise.all(
        changedArray.map((featureName) => {
          // Create feature set with only this one changed
          const singleChange = { ...defaults, [featureName]: featureValues[featureName] };
          const stored = useWorkflowStore.getState().dataConfig;
          const snapshot = asOfBody(stored.asOf, stored.dateColumn, stored.groupColumn);
          return whatIfPredict({
            workflow_id: workflowId,
            model_id: modelId || null,
            group_val: groupVal || null,
            features: singleChange,
            baseline_features: defaults,
            include_intervals: false,
            ...(snapshot ?? {}),
          }).then((resp) => ({
            name: featureName,
            // A failed baseline (resp.baseline_error set) means delta is
            // null for a reason, not a real zero — never coerce it to 0.
            contribution: resp.delta,
            failed: resp.delta === null || !!resp.baseline_error,
          }));
        })
      )
        .then((results) => {
          if (cancelled) return;
          const succeeded = results
            .filter((r): r is { name: string; contribution: number; failed: boolean } => !r.failed)
            .map((r) => ({ name: r.name, contribution: r.contribution as number }));
          // Sort by absolute contribution descending
          succeeded.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
          setContributions(succeeded);
          setFailedFeatures(results.filter((r) => r.failed).map((r) => r.name));
          setComputeError(null);
        })
        .catch((err) => {
          if (cancelled) return;
          setContributions([]);
          setFailedFeatures([]);
          setComputeError(err instanceof Error ? err.message : 'Failed to compute contributions');
        })
        .finally(() => {
          if (!cancelled) setIsLoading(false);
        });
    }, 500);

    return () => {
      cancelled = true;
      if (debounceRef.current) {
        clearTimeout(debounceRef.current);
      }
    };
  }, [workflowId, modelId, groupVal, changedFeatures, defaults, featureValues, baseline, prediction, baselineError]);

  const plotData = useMemo(() => {
    if (contributions.length === 0 || baseline === null || prediction === null) {
      return null;
    }

    // Build waterfall: Base -> individual contributions -> Total
    const labels = [
      'Baseline',
      ...contributions.map((c) => truncateLabel(c.name)),
      'Prediction',
    ];
    const customData = [
      'Baseline',
      ...contributions.map((c) => c.name),
      'Prediction',
    ];
    const measures = [
      'absolute',
      ...contributions.map(() => 'relative' as const),
      'total',
    ];
    const values = [
      baseline,
      ...contributions.map((c) => c.contribution),
      prediction,
    ];
    const textValues = [
      baseline.toFixed(2),
      ...contributions.map((c) => {
        const sign = c.contribution >= 0 ? '+' : '';
        return `${sign}${c.contribution.toFixed(2)}`;
      }),
      prediction.toFixed(2),
    ];

    return {
      labels,
      customData,
      measures,
      values,
      textValues,
    };
  }, [contributions, baseline, prediction]);

  // Compute dynamic height based on number of features
  const chartHeight = useMemo(() => {
    const featureCount = contributions.length;
    if (featureCount <= 3) return 240;
    if (featureCount <= 6) return 280;
    return 320;
  }, [contributions.length]);

  const colors = useMemo(
    () => ({
      background: 'transparent',
      paper: 'transparent',
      text: 'var(--on-surface)',
      grid: 'var(--border)',
      increasing: '#10b981',   // emerald-500 (green for positive)
      decreasing: '#ef4444',   // red-500 (red for negative)
      total: 'var(--muted)',  // neutral slate
      connector: 'var(--border-strong)',
    }),
    [isDark]
  );

  if (changedFeatures.size === 0) {
    return (
      <div className="flex items-center justify-center h-32 text-[var(--text-muted)] text-sm">
        Adjust features above to see contribution breakdown
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-32">
        <Loader2 className="w-5 h-5 text-[var(--accent-text)] animate-spin mr-2" />
        <span className="text-sm text-[var(--text-muted)]">Computing contributions...</span>
      </div>
    );
  }

  if (computeError) {
    return (
      <div className="flex items-center justify-center h-32 text-sm text-[var(--destructive-text)]">
        {computeError}
      </div>
    );
  }

  // Every changed feature's contribution failed to compute (baseline
  // unavailable) — never fall through to a blank chart or a fabricated 0.
  if (!plotData && failedFeatures.length > 0) {
    return (
      <div className="flex flex-col items-center justify-center h-32 gap-1 text-center px-4">
        <span className="text-sm text-[var(--warning-text)]">
          Contribution could not be computed for: {failedFeatures.join(', ')}
        </span>
        <span className="text-xs text-[var(--text-muted)]">
          The baseline prediction failed for this feature combination, so the impact is unknown
          — not zero.
        </span>
      </div>
    );
  }

  if (!plotData) {
    return null;
  }

  return (
    <div className="ipad-landscape-bleed min-w-0 space-y-2">
      {failedFeatures.length > 0 && (
        <div className="text-xs text-[var(--warning-text)] px-1">
          Contribution unavailable (baseline prediction failed) for: {failedFeatures.join(', ')}
        </div>
      )}
      <Plot
        data={[
          {
            type: 'waterfall',
            orientation: 'v',
            x: plotData.labels,
            y: plotData.values,
            measure: plotData.measures,
            text: plotData.textValues,
            customdata: plotData.customData,
            textposition: 'outside',
            textfont: { size: 11, color: colors.text },
            hovertemplate: '%{customdata}: %{text}<extra></extra>',
            connector: {
              line: { color: colors.connector, width: 1, dash: 'dot' },
            },
            increasing: {
              marker: {
                color: colors.increasing,
                line: { color: colors.increasing, width: 0 },
              },
            },
            decreasing: {
              marker: {
                color: colors.decreasing,
                line: { color: colors.decreasing, width: 0 },
              },
            },
            totals: {
              marker: {
                color: colors.total,
                line: { color: colors.total, width: 0 },
              },
            },
          } as Plotly.Data,
        ]}
        layout={{
          paper_bgcolor: colors.paper,
          plot_bgcolor: colors.background,
          font: { color: colors.text, size: 11, family: 'inherit' },
          xaxis: {
            tickangle: contributions.length > 4 ? -35 : 0,
            tickfont: { size: 11 },
          },
          yaxis: {
            title: { text: 'Prediction Value', font: { size: 11 } },
            gridcolor: colors.grid,
            zeroline: false,
          },
          margin: {
            l: 60,
            r: 20,
            t: 10,
            b: contributions.length > 4 ? 90 : 60,
          },
          height: chartHeight,
          showlegend: false,
          // H-P1-63: no animated transition on the debounced slider path; it
          // re-ran on every update and ignored reduced motion.
        }}
        config={{ displayModeBar: false, responsive: true }}
        style={{ width: '100%', height: chartHeight }}
      />
    </div>
  );
}
