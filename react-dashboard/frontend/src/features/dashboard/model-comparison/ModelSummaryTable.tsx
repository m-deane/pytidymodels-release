/**
 * ModelSummaryTable - Summary statistics table with color-coded metrics.
 * Features: pagination, quick selection buttons, column sorting (C3),
 * additional metric columns (H1), per-column gradient coloring (H2),
 * expandable rows with per-fold metrics, sparklines, performance bars,
 * and inline action buttons (S7 leaderboard).
 */

import { Fragment, useState, useMemo, useCallback, type ReactNode } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertCircle, ChevronDown, ChevronUp,
  ArrowUp, ArrowDown, AlertTriangle, Trophy, Medal, Award,
  Eye, Download, GitCompare,
} from 'lucide-react';
import { Badge } from '../../../components/ui/Badge';
import { Button } from '../../../components/ui/Button';
import { Select } from '../../../components/ui/Select';
import { MetricTooltip } from '../../../components/ui/MetricTooltip';
import { useVirtualScroll } from '../../../hooks/useVirtualScroll';
import { Tooltip } from '../../../components/ui/Tooltip';
// B8/MC-E: summary-table mini-bars (Sparkline / PerformanceBar /
// MetricBarSparkline) are intentionally not used here — the Heatmap toggle
// covers the visual scan; numeric columns stay clean right-aligned tabular-nums.
import { formatMetricValue, buildColumnRanges, getGradientColor, isMetricLowerBetter } from './helpers';
import { getHeatmapTintStyle } from '../../../utils/heatmapStyles';
import { useNavigationStore } from '../../../store/navigationStore';
import { useResultsStore } from '../../../store/resultsStore';
import type { RankedModel } from '../../../types/modelResults';
import { rankingBasisFromKey } from '../../../utils/modelRanking';
import type { ColumnRange } from './helpers';

// ============================================
// Formula parsing & display helpers
// ============================================

/** Split predictor string on top-level '+' only (respects parentheses for I(...)) */
function splitFormulaPredictors(predictorStr: string): string[] {
  const result: string[] = [];
  let depth = 0;
  let current = '';
  for (const char of predictorStr) {
    if (char === '(') depth++;
    else if (char === ')') depth--;
    else if (char === '+' && depth === 0) {
      const trimmed = current.trim();
      if (trimmed) result.push(trimmed);
      current = '';
      continue;
    }
    current += char;
  }
  const trimmed = current.trim();
  if (trimmed) result.push(trimmed);
  return result;
}

/** Build a short summary string for display in the table cell */
function buildShortDisplay(predictors: string[], maxChars = 38): string {
  let display = '';
  for (let i = 0; i < predictors.length; i++) {
    const sep = i > 0 ? ' + ' : '';
    const candidate = display + sep + predictors[i];
    if (candidate.length > maxChars) {
      const remaining = predictors.length - i;
      return display + ` +···(${remaining})`;
    }
    display = candidate;
  }
  return display;
}

/** Formatted formula popover shown on hover */
function FormulaTooltipContent({ outcome, predictors, formula }: {
  outcome: string;
  predictors: string[];
  formula: string;
}) {
  if (predictors.length === 0) {
    return <div className="font-mono text-xs break-all">{formula}</div>;
  }
  return (
    <div className="font-mono text-xs space-y-1.5">
      <div className="flex items-baseline gap-1.5 pb-1 border-b border-[var(--border-primary)]">
        <span className="text-[var(--accent-text)] font-semibold">{outcome}</span>
        <span className="text-[var(--text-muted)]">~</span>
        <span className="text-[var(--text-muted)] text-xs">{predictors.length} predictor{predictors.length !== 1 ? 's' : ''}</span>
      </div>
      <div className="max-h-64 overflow-y-auto space-y-0.5 pr-1">
        {predictors.map((p, i) => (
          <div key={i} className="flex items-baseline gap-1.5">
            <span className="text-[var(--text-muted)] w-4 flex-shrink-0 text-right text-xs">{i === 0 ? '' : '+'}</span>
            <span className="text-[var(--text-primary)] break-all leading-relaxed">{p}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/** Formula table cell: compact display + hover popover with full breakdown */
function FormulaCell({ formula }: { formula: string | undefined }) {
  if (!formula || formula === '-') {
    return <span className="text-[var(--text-muted)]">-</span>;
  }

  const tilde = formula.indexOf('~');
  const hasParsed = tilde !== -1;
  const outcome = hasParsed ? formula.slice(0, tilde).trim() : formula;
  const predictors = hasParsed ? splitFormulaPredictors(formula.slice(tilde + 1)) : [];
  const shortPredictors = buildShortDisplay(predictors);

  return (
    <Tooltip
      content={<FormulaTooltipContent outcome={outcome} predictors={predictors} formula={formula} />}
      position="bottom"
      maxWidth={400}
    >
      <div className="font-mono text-xs cursor-help whitespace-nowrap">
        {hasParsed ? (
          <>
            <span className="text-[var(--accent-text)]">{outcome}</span>
            <span className="text-[var(--text-muted)] mx-1">~</span>
            <span className="text-[var(--text-secondary)]">{shortPredictors}</span>
          </>
        ) : (
          <span className="text-[var(--text-secondary)]">{formula}</span>
        )}
      </div>
    </Tooltip>
  );
}

// ============================================
// Expanded Row Content
// ============================================

/**
 * Get CV fold metrics for a model from the active result's stats. On a nested
 * run `group` names the row's series, and only that series' folds are used.
 */
function useCVFoldMetrics(modelId: string, group?: string): { foldRmse: number[]; foldMae: number[] } {
  const getActiveResult = useResultsStore((s) => s.getActiveResult);
  return useMemo(() => {
    const result = getActiveResult();
    if (!result) return { foldRmse: [], foldMae: [] };

    // Look for per-fold CV results
    if (result.cvResults) {
      const modelCv = result.cvResults.filter(
        (cv) => cv.model_id === modelId && (!group || cv.group == null || cv.group === group),
      );
      const rmseByFold = modelCv
        .filter((cv) => cv.metric === 'rmse')
        .sort((a, b) => a.fold - b.fold)
        .map((cv) => cv.estimate);
      const maeByFold = modelCv
        .filter((cv) => cv.metric === 'mae')
        .sort((a, b) => a.fold - b.fold)
        .map((cv) => cv.estimate);
      return { foldRmse: rmseByFold, foldMae: maeByFold };
    }

    return { foldRmse: [], foldMae: [] };
  }, [modelId, group, getActiveResult]);
}

/**
 * Get top features (coefficients) for a model. On a nested run each group has
 * its own coefficients, so `group` keeps the list to the row's series.
 */
function useTopFeatures(modelId: string, group?: string): Array<{ variable: string; coefficient: number }> {
  const getActiveResult = useResultsStore((s) => s.getActiveResult);
  return useMemo(() => {
    const result = getActiveResult();
    if (!result) return [];
    const coefs = result.coefficients
      .filter((c) => c.model_id === modelId && (!group || c.group === group))
      .filter((c) => c.variable !== 'Intercept' && c.variable !== '(Intercept)')
      .sort((a, b) => Math.abs(b.coefficient) - Math.abs(a.coefficient))
      .slice(0, 5);
    return coefs.map((c) => ({ variable: c.variable, coefficient: c.coefficient }));
  }, [modelId, group, getActiveResult]);
}

/** Expanded row detail section */
function ExpandedRowContent({
  model,
  bestRmse,
  onViewDetails,
  onExport,
  onCompare,
  isCompareSelected,
}: {
  model: RankedModel;
  bestRmse: number;
  onViewDetails: () => void;
  onExport: () => void;
  onCompare: () => void;
  isCompareSelected: boolean;
}) {
  const { foldRmse, foldMae } = useCVFoldMetrics(model.model_id, model.group);
  const topFeatures = useTopFeatures(model.model_id, model.group);

  // Compute performance as percentage of best model (inverted: lower RMSE = better)
  const testRmse = model.test_rmse ?? 0;
  const performance = bestRmse > 0 && testRmse > 0
    ? Math.max(0, Math.min(100, (bestRmse / testRmse) * 100))
    : 0;

  return (
    <motion.div
      initial={{ height: 0, opacity: 0 }}
      animate={{ height: 'auto', opacity: 1 }}
      exit={{ height: 0, opacity: 0 }}
      transition={{ duration: 0.2, ease: 'easeInOut' }}
      className="overflow-hidden"
    >
      <div className="px-4 py-3 bg-[var(--bg-tertiary)] border-b border-[var(--border-primary)]">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Column 1: Performance (text only, no visual bars — B8/MC-E) */}
          <div className="space-y-3">
            <div>
              <div className="text-xs uppercase tracking-wider text-[var(--text-muted)] mb-1">
                Relative Performance
              </div>
              <span className="text-sm font-medium text-[var(--accent-text)]">
                {performance.toFixed(1)}%
              </span>
            </div>
            {foldRmse.length > 1 && (
              <div>
                <div className="text-xs uppercase tracking-wider text-[var(--text-muted)] mb-1">
                  CV Fold RMSE ({foldRmse.length} folds)
                </div>
                <div className="text-xs font-mono text-[var(--text-secondary)]">
                  min: {Math.min(...foldRmse).toFixed(4)} / max: {Math.max(...foldRmse).toFixed(4)}
                </div>
              </div>
            )}
            {foldMae.length > 1 && (
              <div>
                <div className="text-xs uppercase tracking-wider text-[var(--text-muted)] mb-1">
                  CV Fold MAE ({foldMae.length} folds)
                </div>
                <div className="text-xs font-mono text-[var(--text-secondary)]">
                  min: {Math.min(...foldMae).toFixed(4)} / max: {Math.max(...foldMae).toFixed(4)}
                </div>
              </div>
            )}
          </div>

          {/* Column 2: Top features */}
          <div>
            <div className="text-xs uppercase tracking-wider text-[var(--text-muted)] mb-1">
              Top Features
            </div>
            {topFeatures.length > 0 ? (
              <div className="space-y-1">
                {topFeatures.map((f) => (
                  <div key={f.variable} className="flex items-center justify-between text-xs">
                    <span className="text-[var(--text-secondary)] font-mono truncate max-w-[140px]" title={f.variable}>
                      {f.variable}
                    </span>
                    <span className={`font-mono tabular-nums ${f.coefficient >= 0 ? 'text-[var(--success-text)]' : 'text-[var(--destructive-text)]'}`}>
                      {f.coefficient >= 0 ? '+' : ''}{f.coefficient.toFixed(4)}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-xs text-[var(--text-muted)] italic">
                No coefficient data available
              </div>
            )}
          </div>

          {/* Column 3: Hyperparameters + Actions */}
          <div className="space-y-3">
            {model.parameters && (
              <div>
                <div className="text-xs uppercase tracking-wider text-[var(--text-muted)] mb-1">
                  Hyperparameters
                </div>
                <div className="space-y-0.5">
                  {(() => {
                    try {
                      const params = typeof model.parameters === 'string'
                        ? JSON.parse(model.parameters)
                        : model.parameters;
                      return Object.entries(params).slice(0, 5).map(([k, v]) => (
                        <div key={k} className="flex items-center justify-between text-xs">
                          <span className="text-[var(--text-muted)] font-mono">{k}</span>
                          <span className="text-[var(--text-secondary)] font-mono">{String(v)}</span>
                        </div>
                      ));
                    } catch {
                      return (
                        <div className="text-xs text-[var(--text-muted)] italic">
                          {String(model.parameters)}
                        </div>
                      );
                    }
                  })()}
                </div>
              </div>
            )}

            {/* Inline action buttons */}
            <div className="flex items-center gap-2 pt-1">
              <button
                onClick={(e) => { e.stopPropagation(); onViewDetails(); }}
                className="inline-flex items-center gap-1 px-2 py-1 text-xs rounded
                  bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)] hover:bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)]
                  border border-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] transition-colors"
                title="View model details"
              >
                <Eye className="w-3 h-3" />
                Details
              </button>
              <button
                onClick={(e) => { e.stopPropagation(); onExport(); }}
                className="inline-flex items-center gap-1 px-2 py-1 text-xs rounded
                  bg-[color-mix(in_srgb,var(--info)_10%,transparent)] text-[var(--info-text)] hover:bg-[color-mix(in_srgb,var(--info)_20%,transparent)]
                  border border-[color-mix(in_srgb,var(--info)_20%,transparent)] transition-colors"
                title="Export model metrics as CSV"
              >
                <Download className="w-3 h-3" />
                Export
              </button>
              <button
                onClick={(e) => { e.stopPropagation(); onCompare(); }}
                className={`inline-flex items-center gap-1 px-2 py-1 text-xs rounded
                  border transition-colors ${
                    isCompareSelected
                      ? 'bg-[color-mix(in_srgb,var(--series-5)_20%,transparent)] text-[var(--series-5)] border-[color-mix(in_srgb,var(--series-5)_30%,transparent)]'
                      : 'bg-[var(--bg-tertiary)]/50 text-[var(--text-muted)] hover:bg-[var(--bg-hover)]/50 border-[var(--border-primary)]'
                  }`}
                title={isCompareSelected ? 'Remove from comparison' : 'Add to comparison'}
              >
                <GitCompare className="w-3 h-3" />
                {isCompareSelected ? 'Comparing' : 'Compare'}
              </button>
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  );
}

// ============================================
// CSV Export Helper
// ============================================

function exportModelCsv(model: RankedModel) {
  const metricKeys = [
    'rank', 'rank_metric', 'rank_score', 'model_id', 'model', 'wflow_id', 'formula',
    'test_rmse', 'test_mae', 'test_smape', 'test_mape', 'test_rsq', 'test_mda',
    'train_rmse', 'train_mae', 'train_smape', 'train_rsq',
    'cv_rmse', 'cv_mae', 'cv_smape', 'cv_rsq',
    'durbin_watson', 'max_p_value', 'max_vif', 'n_params',
  ];
  const header = metricKeys.join(',');
  const values = metricKeys.map((k) => {
    const v = (model as unknown as Record<string, unknown>)[k];
    if (v === undefined || v === null) return '';
    if (typeof v === 'string' && v.includes(',')) return `"${v}"`;
    return String(v);
  }).join(',');

  const csv = `${header}\n${values}\n`;
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `${model.model_id}_metrics.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

// ============================================
// Constants
// ============================================

/**
 * Fixed body-row height (px) used by the virtual-scroll windowing math.
 * The tallest base cell (model_id) stacks two short lines inside `py-2`
 * padding; 56px comfortably fits it while keeping every row uniform so the
 * useVirtualScroll offset/translate math stays exact.
 */
const ROW_HEIGHT = 56;

/** Height (px) of the scrollable virtualized body viewport. */
const BODY_VIEWPORT_HEIGHT = 560;

/**
 * Below this many rows the whole list is rendered without windowing — the
 * spacer/translate machinery is pure overhead for small tables and plays
 * badly with inline expanded panels. Above it, only the visible window mounts.
 */
const VIRTUALIZE_THRESHOLD = 60;

// ============================================
// RankCard - the single touch rank-card pattern (H-P0-13 / H-P1-57)
// ============================================

export interface RankCardMetric {
  label: string;
  value: ReactNode;
}

export interface RankCardProps {
  title: string;
  subtitle?: string;
  /** The headline metrics shown on the face of the card. */
  metrics: RankCardMetric[];
  /** Every remaining metric; rendered behind an "All metrics" expander. */
  details?: RankCardMetric[];
  /** Extra expander content (for example a sparkline) rendered after `details`. */
  detailsExtra?: ReactNode;
  /** Card tap handler: toggles selection (comparison) or drills in (leaderboard). */
  onPress?: () => void;
  /** Set only when the card is a selection toggle; becomes `aria-pressed`. */
  pressed?: boolean;
  dimmed?: boolean;
}

/**
 * Shared rank card for the portrait/touch list. The face is one `shell-hit`
 * button (toggle or drill-in) and the full metric set sits behind a native
 * `<details>` so every column stays within two taps. The expander is a sibling
 * of the button, never nested inside it.
 */
export function RankCard({
  title,
  subtitle,
  metrics,
  details,
  detailsExtra,
  onPress,
  pressed,
  dimmed,
}: RankCardProps) {
  const hasDetails = (details && details.length > 0) || Boolean(detailsExtra);
  return (
    <li
      className={`min-w-0 rounded-[var(--radius-md)] border bg-[var(--surface)] ${
        pressed ? 'border-[var(--accent-text)] bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)]' : 'border-[var(--border)]'
      } ${dimmed ? 'opacity-60' : ''}`}
    >
      <button
        type="button"
        className="shell-hit block w-full min-w-0 rounded-[var(--radius-md)] p-3 text-left transition-transform active:scale-[0.99]"
        aria-pressed={pressed}
        onClick={onPress}
      >
        <p className="truncate text-sm font-medium text-[var(--on-surface)]" title={title}>
          {title}
        </p>
        {subtitle && (
          <p className="truncate text-xs text-[var(--muted)]" title={subtitle}>
            {subtitle}
          </p>
        )}
        <dl className="mt-2 grid grid-cols-3 gap-2">
          {metrics.map((m) => (
            <div key={m.label} className="min-w-0">
              <dt className="text-xs text-[var(--muted)]">{m.label}</dt>
              <dd className="num text-sm text-[var(--on-surface)]">{m.value}</dd>
            </div>
          ))}
        </dl>
      </button>
      {hasDetails && (
        <details className="border-t border-[var(--border)] px-3 pb-3">
          <summary className="shell-hit inline-flex cursor-pointer items-center text-xs font-medium text-[var(--accent-text)]">
            All metrics
          </summary>
          {details && details.length > 0 && (
            <dl className="mt-1 grid grid-cols-3 gap-2">
              {details.map((m) => (
                <div key={m.label} className="min-w-0">
                  <dt className="text-xs text-[var(--muted)]">{m.label}</dt>
                  <dd className="num text-sm text-[var(--on-surface)]">{m.value}</dd>
                </div>
              ))}
            </dl>
          )}
          {detailsExtra}
        </details>
      )}
    </li>
  );
}

// ============================================
// Column Definitions
// ============================================

interface ColumnDef {
  key: string;
  label: string;
  shortLabel?: string;
  tooltipMetric?: string;
  /**
   * 'always' | 'group' (nested runs only) | 'workflow' (only when a workflow id
   * says more than the model id beside it) | 'train' | 'formula' |
   * 'diagnostics' | 'cv'
   */
  visibility: 'always' | 'group' | 'workflow' | 'train' | 'formula' | 'diagnostics' | 'cv';
  align: 'left' | 'right';
  isMetric: boolean;
  /** For metrics: function to get value from model */
  getValue?: (m: RankedModel) => number | undefined;
}

/** A model with no value for the ranking metric has rank 0: it sorts last. */
function rankOrUndefined(m: RankedModel): number | undefined {
  return m.rank > 0 ? m.rank : undefined;
}

/** Default direction when a column is first sorted: higher-is-better metrics descend. */
function sortDefaultDir(key: string): SortDir {
  const col = COLUMNS.find((c) => c.key === key);
  return col?.getValue && (key.includes('rsq') || key.includes('mda') || key === 'composite_score') ? 'desc' : 'asc';
}

const COLUMNS: ColumnDef[] = [
  { key: 'rank', label: '#', visibility: 'always', align: 'left', isMetric: false },
  { key: 'model_id', label: 'Model', visibility: 'always', align: 'left', isMetric: false },
  { key: 'group', label: 'Group', visibility: 'group', align: 'left', isMetric: false },
  { key: 'wflow_id', label: 'Workflow', visibility: 'workflow', align: 'left', isMetric: false },
  { key: 'formula', label: 'Formula', visibility: 'formula', align: 'left', isMetric: false },
  // Train metrics
  { key: 'train_rmse', label: 'Train RMSE', tooltipMetric: 'rmse', visibility: 'train', align: 'right', isMetric: true,
    getValue: (m) => m.train_rmse },
  { key: 'train_mae', label: 'Train MAE', tooltipMetric: 'mae', visibility: 'train', align: 'right', isMetric: true,
    getValue: (m) => m.train_mae },
  { key: 'train_smape', label: 'Train SMAPE', tooltipMetric: 'smape', visibility: 'train', align: 'right', isMetric: true,
    getValue: (m) => m.train_smape },
  { key: 'train_rsq', label: 'Train R\u00B2', tooltipMetric: 'rsq', visibility: 'train', align: 'right', isMetric: true,
    getValue: (m) => m.train_rsq },
  { key: 'train_mda', label: 'Train MDA', tooltipMetric: 'mda', visibility: 'train', align: 'right', isMetric: true,
    getValue: (m) => m.train_mda },
  // Test metrics
  { key: 'test_rmse', label: 'Test RMSE', tooltipMetric: 'rmse', visibility: 'always', align: 'right', isMetric: true,
    getValue: (m) => m.test_rmse ?? undefined },
  { key: 'test_mae', label: 'Test MAE', tooltipMetric: 'mae', visibility: 'always', align: 'right', isMetric: true,
    getValue: (m) => m.test_mae ?? undefined },
  { key: 'test_smape', label: 'Test SMAPE', tooltipMetric: 'smape', visibility: 'always', align: 'right', isMetric: true,
    getValue: (m) => m.test_smape ?? undefined },
  { key: 'test_mape', label: 'Test MAPE', tooltipMetric: 'mape', visibility: 'always', align: 'right', isMetric: true,
    getValue: (m) => m.test_mape ?? undefined },
  { key: 'test_rsq', label: 'Test R\u00B2', tooltipMetric: 'rsq', visibility: 'always', align: 'right', isMetric: true,
    getValue: (m) => m.test_rsq ?? undefined },
  { key: 'test_mda', label: 'Test MDA', tooltipMetric: 'mda', visibility: 'always', align: 'right', isMetric: true,
    getValue: (m) => m.test_mda ?? undefined },
  // CV metrics
  { key: 'cv_rmse', label: 'CV RMSE', tooltipMetric: 'rmse', visibility: 'cv', align: 'right', isMetric: true,
    getValue: (m) => m.cv_rmse },
  { key: 'cv_rsq', label: 'CV R\u00B2', tooltipMetric: 'rsq', visibility: 'cv', align: 'right', isMetric: true,
    getValue: (m) => m.cv_rsq },
  { key: 'cv_mae', label: 'CV MAE', tooltipMetric: 'mae', visibility: 'cv', align: 'right', isMetric: true,
    getValue: (m) => m.cv_mae },
  { key: 'cv_smape', label: 'CV SMAPE', tooltipMetric: 'smape', visibility: 'cv', align: 'right', isMetric: true,
    getValue: (m) => m.cv_smape },
  { key: 'cv_mape', label: 'CV MAPE', tooltipMetric: 'mape', visibility: 'cv', align: 'right', isMetric: true,
    getValue: (m) => m.cv_mape },
  { key: 'cv_mda', label: 'CV MDA', tooltipMetric: 'mda', visibility: 'cv', align: 'right', isMetric: true,
    getValue: (m) => m.cv_mda },
  // Diagnostics
  { key: 'durbin_watson', label: 'Durbin-Watson', tooltipMetric: 'durbin_watson', visibility: 'always', align: 'right', isMetric: true,
    getValue: (m) => m.durbin_watson },
  { key: 'ljung_box_pvalue', label: 'LB p', shortLabel: 'LB p', tooltipMetric: 'ljung_box_p', visibility: 'diagnostics', align: 'right', isMetric: true,
    getValue: (m) => m.ljung_box_pvalue },
  { key: 'shapiro_wilk_p', label: 'SW p', shortLabel: 'SW p', tooltipMetric: 'shapiro_wilk_p', visibility: 'diagnostics', align: 'right', isMetric: true,
    getValue: (m) => m.shapiro_wilk_p },
  { key: 'adj_rsq', label: 'Adj R\u00B2', tooltipMetric: 'adj_rsq', visibility: 'diagnostics', align: 'right', isMetric: true,
    getValue: (m) => m.adj_rsq },
  { key: 'rse', label: 'RSE', tooltipMetric: 'rse', visibility: 'diagnostics', align: 'right', isMetric: true,
    getValue: (m) => m.rse },
  { key: 'max_p_value', label: 'Max P', tooltipMetric: 'p_value', visibility: 'always', align: 'right', isMetric: true,
    getValue: (m) => m.max_p_value },
  { key: 'max_vif', label: 'Max VIF', tooltipMetric: 'vif', visibility: 'diagnostics', align: 'right', isMetric: true,
    getValue: (m) => m.max_vif },
  { key: 'n_params', label: 'Params', visibility: 'diagnostics', align: 'right', isMetric: false,
    getValue: (m) => m.n_params },
];

type SortDir = 'asc' | 'desc';

/** Key of the series a row belongs to ('' when the run has no groups). */
function groupKey(m: RankedModel): string {
  return m.group ?? '';
}

interface SortState {
  key: string;
  dir: SortDir;
}

interface ModelSummaryTableProps {
  modelStats: RankedModel[];
  showTrainMetrics: boolean;
  showFormula: boolean;
  showDiagnostics?: boolean;
  showCVMetrics?: boolean;
  selectedModels: string[];
  onSelectModel: (modelId: string) => void;
  isDark: boolean;
  searchQuery: string;
  /** Optional composite scores from custom ranking (model_id -> score 0-100) */
  compositeScores?: Record<string, number>;
  /** Header of the composite column: what the composite is made of. */
  compositeLabel?: string;
  /** Model selection rule designation: model_id of the 1-SE selected model */
  oneStdErrModelId?: string | null;
  /** Model IDs that violate the p-value constraint -- shown at bottom with warning */
  constraintViolatorIds?: string[];
  /** Drill-down callback: navigate to model details for a specific model */
  onDrillDown?: (modelId: string) => void;
}

export function ModelSummaryTable({
  modelStats,
  showTrainMetrics,
  showFormula,
  showDiagnostics = true,
  showCVMetrics = true,
  selectedModels,
  onSelectModel,
  isDark,
  searchQuery,
  compositeScores,
  compositeLabel,
  // B4: 1-SE selection was removed from Model Comparison; `oneStdErrModelId`
  // stays in the props interface for API compatibility but is intentionally
  // not destructured/rendered here.
  constraintViolatorIds = [],
  onDrillDown,
}: ModelSummaryTableProps) {
  const [sort, setSort] = useState<SortState>({ key: 'rank', dir: 'asc' });
  const [expandedRows, setExpandedRows] = useState<Set<string>>(new Set());
  // What the rank column counts: the rows carry the field they were ranked on.
  const rankBasis = useMemo(
    () =>
      rankingBasisFromKey(
        modelStats.find((m) => m.rank_metric)?.rank_metric,
        Array.from(new Set(modelStats.flatMap((m) => m.rank_metrics_used ?? []))),
      ),
    [modelStats],
  );

  const navigateToModelDetails = useNavigationStore((s) => s.navigateToModelDetails);

  // Check if any model has CV metrics. Must cover ALL six cv_* fields the
  // COLUMNS define (rmse/mae/mape/smape/rsq/mda) — a run can surface only
  // percentage/directional CV metrics (e.g. cv_mape + cv_mda), and omitting
  // those from the probe would hide every CV column despite real CV data.
  const hasCVMetrics = useMemo(() => {
    return modelStats.some((m) =>
      m.cv_rmse !== undefined || m.cv_mae !== undefined || m.cv_mape !== undefined ||
      m.cv_smape !== undefined || m.cv_rsq !== undefined || m.cv_mda !== undefined
    );
  }, [modelStats]);

  // On a nested run every group is its own series, often on its own scale, so
  // colours, the best value and the 'Best' badge compare models within a group.
  const hasGroups = useMemo(() => modelStats.some((m) => !!m.group), [modelStats]);
  // The Model cell already shows the model id, which is the workflow id or the
  // workflow id followed by the model type. The Workflow column is kept only
  // for runs where some workflow id says something the model id does not.
  const workflowAddsInfo = useMemo(
    () =>
      modelStats.some(
        (m) => !!m.wflow_id && m.model_id !== m.wflow_id && !m.model_id.startsWith(`${m.wflow_id} |`),
      ),
    [modelStats],
  );
  const statsByGroup = useMemo(() => {
    const byGroup = new Map<string, RankedModel[]>();
    for (const m of modelStats) {
      const key = groupKey(m);
      const list = byGroup.get(key);
      if (list) list.push(m);
      else byGroup.set(key, [m]);
    }
    return byGroup;
  }, [modelStats]);

  // Best RMSE per group for the relative-performance figure
  const bestRmseByGroup = useMemo(() => {
    const best: Record<string, number> = {};
    for (const [key, models] of statsByGroup) {
      const rmseValues = models
        .map((m) => m.test_rmse)
        .filter((v): v is number => typeof v === 'number' && v > 0);
      best[key] = rmseValues.length > 0 ? Math.min(...rmseValues) : 0;
    }
    return best;
  }, [statsByGroup]);

  // Determine visible columns
  const visibleColumns = useMemo(() => {
    const cols = COLUMNS.filter((col) => {
      if (col.visibility === 'group') return hasGroups;
      if (col.visibility === 'workflow') return workflowAddsInfo;
      if (col.visibility === 'train') return showTrainMetrics;
      if (col.visibility === 'formula') return showFormula;
      if (col.visibility === 'diagnostics') return showDiagnostics;
      if (col.visibility === 'cv') return hasCVMetrics && showCVMetrics;
      return true;
    });

    // Add composite column when active
    if (compositeScores && Object.keys(compositeScores).length > 0) {
      const compositeCol: ColumnDef = {
        key: 'composite_score',
        label: compositeLabel || 'Composite',
        visibility: 'always',
        align: 'right',
        isMetric: true,
        getValue: (m) => compositeScores[m.model_id],
      };
      // Insert ahead of the metric columns
      const firstMetricIdx = cols.findIndex((c) => c.isMetric);
      cols.splice(firstMetricIdx < 0 ? cols.length : firstMetricIdx, 0, compositeCol);
    }

    return cols;
  }, [showTrainMetrics, showFormula, showDiagnostics, showCVMetrics, hasCVMetrics, compositeScores, compositeLabel, hasGroups, workflowAddsInfo]);

  // Sort choices for the portrait card list (mirrors the table's sortable headers).
  const sortableColumns = useMemo(
    () => visibleColumns.filter((c) => c.key === 'rank' || c.key === 'model_id' || c.key === 'group' || (c.isMetric && c.getValue)),
    [visibleColumns],
  );

  // Per-group, per-column ranges for gradient coloring
  const columnRanges = useMemo(() => {
    const ranges: Record<string, Record<string, ColumnRange | null>> = {};
    for (const [key, models] of statsByGroup) {
      ranges[key] = {};
      for (const col of visibleColumns) {
        if (col.isMetric && col.getValue) {
          ranges[key][col.key] = buildColumnRanges(models.map((m) => col.getValue!(m)));
        }
      }
    }
    return ranges;
  }, [statsByGroup, visibleColumns]);

  // Per-group best metric values for the delta indicators and the 'Best' badge
  const bestMetricValues = useMemo(() => {
    const best: Record<string, Record<string, number>> = {};
    for (const [key, models] of statsByGroup) {
      best[key] = {};
      for (const col of visibleColumns) {
        if (!col.isMetric || !col.getValue) continue;
        const values = models
          .map((m) => col.getValue!(m))
          .filter((v): v is number => v !== undefined && !isNaN(v));
        if (values.length === 0) continue;
        const lowerBetter = isMetricLowerBetter(col.key);
        best[key][col.key] = lowerBetter ? Math.min(...values) : Math.max(...values);
      }
    }
    return best;
  }, [statsByGroup, visibleColumns]);

  const filteredStats = useMemo(() => {
    if (!searchQuery) return modelStats;
    const query = searchQuery.toLowerCase();
    return modelStats.filter(
      (s) =>
        s.model_id.toLowerCase().includes(query) ||
        s.model.toLowerCase().includes(query) ||
        s.wflow_id.toLowerCase().includes(query) ||
        (s.group?.toLowerCase().includes(query) ?? false) ||
        (s.engine?.toLowerCase().includes(query) ?? false) ||
        (s.formula?.toLowerCase().includes(query) ?? false)
    );
  }, [modelStats, searchQuery]);

  // Violator set for fast lookup
  const violatorSet = useMemo(() => new Set(constraintViolatorIds), [constraintViolatorIds]);

  // Apply sorting (C3)
  const sortedStats = useMemo(() => {
    const sorted = [...filteredStats];
    const col = COLUMNS.find((c) => c.key === sort.key) ||
      visibleColumns.find((c) => c.key === sort.key);

    sorted.sort((a, b) => {
      // Push constraint violators to the bottom
      const aViolates = violatorSet.has(a.model_id) ? 1 : 0;
      const bViolates = violatorSet.has(b.model_id) ? 1 : 0;
      if (aViolates !== bViolates) return aViolates - bViolates;

      let aVal: number | string | undefined;
      let bVal: number | string | undefined;

      if (col?.getValue) {
        aVal = col.getValue(a);
        bVal = col.getValue(b);
      } else {
        switch (sort.key) {
          case 'rank': aVal = rankOrUndefined(a); bVal = rankOrUndefined(b); break;
          case 'model_id': aVal = a.model_id; bVal = b.model_id; break;
          case 'model': aVal = a.model; bVal = b.model; break;
          case 'wflow_id': aVal = a.wflow_id; bVal = b.wflow_id; break;
          case 'group': aVal = a.group ?? ''; bVal = b.group ?? ''; break;
          case 'formula': aVal = a.formula || ''; bVal = b.formula || ''; break;
          case 'n_params': aVal = a.n_params; bVal = b.n_params; break;
          default: aVal = rankOrUndefined(a); bVal = rankOrUndefined(b);
        }
      }

      // Handle undefined
      if (aVal === undefined && bVal === undefined) return 0;
      if (aVal === undefined) return 1;
      if (bVal === undefined) return -1;

      // String comparison
      if (typeof aVal === 'string' && typeof bVal === 'string') {
        const cmp = aVal.localeCompare(bVal);
        return sort.dir === 'asc' ? cmp : -cmp;
      }

      // Numeric comparison
      const diff = (aVal as number) - (bVal as number);
      return sort.dir === 'asc' ? diff : -diff;
    });

    return sorted;
    // violatorSet participates in the comparator (violators sink to the bottom),
    // so it must invalidate the memo alongside the data/sort/column inputs.
  }, [filteredStats, sort, visibleColumns, violatorSet]);

  // ── Row virtualization ────────────────────────────────────────────────────
  // Large tables (hundreds of rows from a recipe-grid sweep) mount and scroll
  // without rendering every DOM row. We reuse the production useVirtualScroll
  // hook for the index/offset math and render only the visible window plus a
  // top/bottom spacer row so the <table> markup stays valid (and the rich
  // per-cell heatmap/delta rendering below is untouched). Below the threshold
  // we render the full list (no spacers) — windowing is overhead for a handful
  // of rows and conflicts with inline expanded panels.
  const isVirtualized = sortedStats.length > VIRTUALIZE_THRESHOLD;

  const {
    visibleItems,
    totalHeight,
    offsetTop,
    onScrollHandler,
    containerRef,
  } = useVirtualScroll({
    itemCount: sortedStats.length,
    itemHeight: ROW_HEIGHT,
    containerHeight: BODY_VIEWPORT_HEIGHT,
    overscan: 8,
  });

  // Indices of the rows to actually render. When virtualized this is the
  // windowed slice; otherwise it is every row.
  const renderIndices = useMemo(() => {
    if (!isVirtualized) {
      return sortedStats.map((_, i) => i);
    }
    return visibleItems.filter((i) => i < sortedStats.length);
  }, [isVirtualized, visibleItems, sortedStats]);

  // Spacer heights that pad the windowed slice so the scrollbar reflects the
  // full row count and the visible rows sit at the correct scroll offset.
  const topSpacer = isVirtualized ? offsetTop : 0;
  const renderedCount = renderIndices.length;
  const bottomSpacer = isVirtualized
    ? Math.max(0, totalHeight - offsetTop - renderedCount * ROW_HEIGHT)
    : 0;

  const handleSort = useCallback((key: string) => {
    setSort((prev) => {
      if (prev.key === key) {
        return { key, dir: prev.dir === 'asc' ? 'desc' : 'asc' };
      }
      // Default sort direction based on metric type
      return { key, dir: sortDefaultDir(key) };
    });
    // Return scroll to the top so the new ordering starts from row 1.
    if (containerRef.current) containerRef.current.scrollTop = 0;
  }, [containerRef]);

  const toggleExpanded = useCallback((modelId: string) => {
    setExpandedRows((prev) => {
      const next = new Set(prev);
      if (next.has(modelId)) {
        next.delete(modelId);
      } else {
        next.add(modelId);
      }
      return next;
    });
  }, []);

  // Quick selection handlers
  const handleSelectAll = useCallback(() => {
    const allIds = filteredStats.map((s) => s.model_id);
    const allSelected = allIds.every((id) => selectedModels.includes(id));
    if (allSelected) {
      for (const id of allIds) {
        if (selectedModels.includes(id)) onSelectModel(id);
      }
    } else {
      for (const id of allIds) {
        if (!selectedModels.includes(id)) onSelectModel(id);
      }
    }
  }, [filteredStats, selectedModels, onSelectModel]);

  const handleClearAll = useCallback(() => {
    for (const id of selectedModels) {
      onSelectModel(id);
    }
  }, [selectedModels, onSelectModel]);

  const handleSelectTop10 = useCallback(() => {
    for (const id of selectedModels) {
      onSelectModel(id);
    }
    const top10 = sortedStats.slice(0, 10).map((s) => s.model_id);
    for (const id of top10) {
      onSelectModel(id);
    }
  }, [sortedStats, selectedModels, onSelectModel]);

  const handleViewDetails = useCallback((modelId: string) => {
    if (onDrillDown) {
      onDrillDown(modelId);
    } else {
      navigateToModelDetails(modelId);
    }
  }, [onDrillDown, navigateToModelDetails]);

  if (filteredStats.length === 0) {
    return (
      <div className="flex items-center justify-center h-32 text-[var(--text-muted)]">
        <AlertCircle className="w-5 h-5 mr-2" />
        No models match the current filters
      </div>
    );
  }

  return (
    <div className="space-y-2">
      {/* Portrait iPad is ~1024px, so the phone-only max-width:767 rule in
          index.css would keep the wide table. This override shows the same
          rank cards for any portrait orientation. The table stays mounted. */}
      <style>{`
        @media (pointer: coarse) and (orientation: portrait) {
          .rank-cards { display: block !important; }
          .rank-table { display: none !important; }
        }
      `}</style>
      {/* Quick selection buttons */}
      <div className="flex items-center gap-2 flex-wrap">
        <Button variant="ghost" size="sm" onClick={handleSelectAll}>
          Select All
        </Button>
        <Button variant="ghost" size="sm" onClick={handleClearAll} disabled={selectedModels.length === 0}>
          Clear All
        </Button>
        <Button variant="ghost" size="sm" onClick={handleSelectTop10} disabled={filteredStats.length === 0}>
          Top 10
        </Button>
        {selectedModels.length > 0 && (
          <span className="text-xs text-[var(--text-muted)]">
            {selectedModels.length} selected
          </span>
        )}
      </div>

      <div className="rank-cards space-y-2">
        {/* H-P0-13: the sortable headers are hidden with the table in portrait,
            so the sort control lives here. Same options as the table headers. */}
        <div className="flex items-center gap-2">
          <Select
            aria-label="Sort models by"
            value={sort.key}
            onChange={(value) => setSort((prev) => ({ key: value, dir: prev.key === value ? prev.dir : sortDefaultDir(value) }))}
            options={sortableColumns.map((c) => ({ value: c.key, label: c.label }))}
          />
          <Button
            variant="outline"
            size="sm"
            onClick={() => setSort((prev) => ({ ...prev, dir: prev.dir === 'asc' ? 'desc' : 'asc' }))}
            aria-label={`Sort direction: ${sort.dir === 'asc' ? 'ascending' : 'descending'}`}
          >
            {sort.dir === 'asc' ? <ArrowUp className="w-4 h-4" /> : <ArrowDown className="w-4 h-4" />}
          </Button>
        </div>
        <ul className="space-y-2" aria-label="Model ranks">
          {sortedStats.map((stats, index) => {
            const metricCols = visibleColumns.filter((c) => c.isMetric && c.getValue);
            const face = new Set(['test_rmse', 'test_mae', 'test_rsq']);
            const fmt = (col: ColumnDef) =>
              formatMetricValue(col.getValue!(stats), col.key);
            return (
              <RankCard
                key={stats.group ? `${stats.model_id}::${stats.group}` : stats.model_id || `card_${index}`}
                title={stats.rank > 0 ? `${stats.rank}. ${stats.model}` : stats.model}
                subtitle={stats.group ? `${stats.wflow_id} · ${stats.group}` : stats.wflow_id}
                pressed={selectedModels.includes(stats.model_id)}
                dimmed={violatorSet.has(stats.model_id)}
                onPress={() => onSelectModel(stats.model_id)}
                metrics={[
                  { label: 'RMSE', value: formatMetricValue(stats.test_rmse, 'rmse') },
                  { label: 'MAE', value: formatMetricValue(stats.test_mae, 'mae') },
                  { label: 'R²', value: formatMetricValue(stats.test_rsq, 'rsq') },
                ]}
                details={metricCols
                  .filter((c) => !face.has(c.key))
                  .map((c) => ({ label: c.shortLabel || c.label, value: fmt(c) }))}
              />
            );
          })}
        </ul>
      </div>

      <div
        ref={containerRef}
        onScroll={isVirtualized ? onScrollHandler : undefined}
        className="rank-table overflow-auto"
        style={{ maxHeight: BODY_VIEWPORT_HEIGHT }}
        role="region"
        aria-label="Summary statistics table"
      >
        <table className="w-full text-sm" role="grid" aria-label="Model comparison results" aria-rowcount={sortedStats.length}>
          {/* CD-8: sticky sortable header so column labels stay visible on scroll. */}
          <thead className="sticky top-0 z-[1] bg-[var(--surface)]">
            <tr className="border-b border-[var(--border-primary)]">
              {/* Expand column header */}
              <th className="py-2 px-1 w-8" />
              {visibleColumns.map((col) => {
                const sortDir = sort.key === col.key ? sort.dir : undefined;
                return (
                <th
                  key={col.key}
                  scope="col"
                  aria-sort={sortDir === 'asc' ? 'ascending' : sortDir === 'desc' ? 'descending' : 'none'}
                  className={`shell-hit ${col.align === 'right' ? 'text-right' : 'text-left'} py-2 px-2 font-medium text-[var(--muted)] cursor-pointer hover:text-[var(--on-surface)] select-none ${col.isMetric ? 'whitespace-normal leading-tight' : 'whitespace-nowrap'}`}
                  onClick={() => handleSort(col.key)}
                  title={
                    col.key === 'rank' && rankBasis
                      ? `${rankBasis.caption}. Select to sort by rank.`
                      : `Sort by ${col.label}`
                  }
                >
                  <span className={`inline-flex items-center gap-1 ${col.align === 'right' ? 'justify-end' : ''}`}>
                    {col.shortLabel || col.label}
                    {col.tooltipMetric && <MetricTooltip metric={col.tooltipMetric} />}
                    {sort.key === col.key && (
                      sort.dir === 'asc'
                        ? <ArrowUp className="w-3 h-3 text-[var(--accent-text)]" />
                        : <ArrowDown className="w-3 h-3 text-[var(--accent-text)]" />
                    )}
                  </span>
                </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {/* Top spacer: stands in for the rows scrolled out above the window. */}
            {topSpacer > 0 && (
              <tr aria-hidden="true" style={{ height: topSpacer }}>
                <td colSpan={visibleColumns.length + 1} style={{ padding: 0, border: 0 }} />
              </tr>
            )}
            {renderIndices.map((index) => {
              const stats = sortedStats[index];
              const isSelected = selectedModels.includes(stats.model_id);
              const isViolator = violatorSet.has(stats.model_id);
              const rowKey = stats.group ? `${stats.model_id}::${stats.group}` : stats.model_id || `row_${index}`;
              const isExpanded = expandedRows.has(rowKey);
              return (
                <Fragment key={rowKey}>
                <tr
                  role="row"
                  aria-rowindex={index + 1}
                  aria-selected={isSelected}
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      onSelectModel(stats.model_id);
                    }
                  }}
                  style={{ height: ROW_HEIGHT }}
                  className={`
                    border-b border-[var(--border-primary)] cursor-pointer transition-colors
                    ${isViolator ? 'opacity-50' : ''}
                    ${isSelected ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)]' : 'hover:bg-[var(--bg-tertiary)]'}
                    focus:outline-none focus:ring-2 focus:ring-[var(--accent-text)] focus:ring-inset
                  `}
                >
                  {/* Expand/collapse chevron */}
                  <td className="py-2 px-1 w-8">
                    <button
                      onClick={(e) => { e.stopPropagation(); toggleExpanded(rowKey); }}
                      className="p-0.5 rounded hover:bg-[var(--bg-secondary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
                      aria-label={isExpanded ? 'Collapse row' : 'Expand row'}
                      aria-expanded={isExpanded}
                    >
                      {isExpanded ? (
                        <ChevronUp className="w-4 h-4" />
                      ) : (
                        <ChevronDown className="w-4 h-4" />
                      )}
                    </button>
                  </td>
                  {visibleColumns.map((col) => {
                    // Non-metric columns
                    if (!col.isMetric) {
                      switch (col.key) {
                        case 'rank':
                          return (
                            <td key={col.key} className="py-2 px-2" onClick={() => onSelectModel(stats.model_id)}>
                              <span className="inline-flex items-center gap-1">
                                {stats.rank === 1 ? (
                                  <Trophy className="w-4 h-4 text-amber-400" />
                                ) : stats.rank === 2 ? (
                                  <Medal className="w-4 h-4 text-slate-300" />
                                ) : stats.rank === 3 ? (
                                  <Award className="w-4 h-4 text-orange-400" />
                                ) : (
                                  <span className="text-[var(--text-muted)]">{stats.rank > 0 ? stats.rank : '-'}</span>
                                )}
                                {isViolator && (
                                  <span title="Exceeds max p-value constraint">
                                    <AlertTriangle className="w-3 h-3 text-[var(--warning)]" />
                                  </span>
                                )}
                              </span>
                            </td>
                          );
                        case 'model_id':
                          return (
                            <td key={col.key} className="py-2 px-2 max-w-[200px]" onClick={() => onSelectModel(stats.model_id)}>
                              <div className="flex flex-col gap-0.5">
                                <div className="flex items-center gap-1">
                                  <span className="font-mono text-xs text-[var(--text-primary)] leading-tight truncate" title={stats.model_id}>
                                    {stats.model_id}
                                  </span>
                                  {onDrillDown && (
                                    <button
                                      onClick={(e) => { e.stopPropagation(); onDrillDown(stats.model_id); }}
                                      className="shrink-0 text-[var(--accent-text)] hover:opacity-80 text-xs underline"
                                      title="View details"
                                    >
                                      details
                                    </button>
                                  )}
                                </div>
                                <div className="inline-flex items-center gap-1">
                                  <Badge variant="outline" size="sm">{stats.model}</Badge>
                                  {stats.engine && (
                                    <span className="text-xs text-[var(--text-muted)] font-mono truncate">{stats.engine}</span>
                                  )}
                                </div>
                              </div>
                            </td>
                          );
                        case 'wflow_id':
                          return (
                            <td key={col.key} className="py-2 px-2 text-[var(--text-muted)]" onClick={() => onSelectModel(stats.model_id)}>{stats.wflow_id}</td>
                          );
                        case 'group':
                          return (
                            <td key={col.key} className="py-2 px-2 whitespace-nowrap text-[var(--text-primary)]" onClick={() => onSelectModel(stats.model_id)}>{stats.group ?? '-'}</td>
                          );
                        case 'formula':
                          return (
                            <td key={col.key} className="py-2 px-2" onClick={() => onSelectModel(stats.model_id)}>
                              <FormulaCell formula={stats.formula} />
                            </td>
                          );
                        case 'n_params':
                          return (
                            <td key={col.key} data-numeric className="py-2 px-2 text-right tabular-nums text-[var(--muted)]" onClick={() => onSelectModel(stats.model_id)}>
                              {stats.n_params !== undefined ? stats.n_params : '-'}
                            </td>
                          );
                        default:
                          return <td key={col.key} className="py-2 px-2" onClick={() => onSelectModel(stats.model_id)}>-</td>;
                      }
                    }

                    // B8/CD-8: clean numeric cells — right-aligned, tabular-nums.
                    // Conditional formatting is a per-metric value gradient: each
                    // cell gets a subtle background wash (better -> green, worse ->
                    // red) honouring the column's direction (lower-is-better for
                    // RMSE/MAE/SMAPE, higher-is-better for R²/MDA, target-based for
                    // Durbin-Watson). The wash is low-alpha so we never render
                    // white text on a solid fill.
                    const value = col.getValue!(stats);
                    const metricKey = col.key;
                    const colRange = columnRanges[groupKey(stats)]?.[col.key] || null;
                    // Degenerate column: a single row, or every row sharing the
                    // same value (min === max → no spread). Render neutral so a
                    // uniform column never reads as "all best" (avoids the
                    // divide-by-zero → all-green failure mode).
                    const isDegenerate = !colRange || colRange.min === colRange.max;
                    const gradientColor = getGradientColor(value, metricKey, colRange);
                    const tintStyle = getHeatmapTintStyle(gradientColor, isDegenerate, isDark);
                    const bestVal = bestMetricValues[groupKey(stats)]?.[col.key];
                    const lowerBetter = isMetricLowerBetter(col.key);

                    // Compute delta vs best
                    let deltaStr: string | null = null;
                    let deltaColor = '';
                    if (value !== undefined && bestVal !== undefined && !isNaN(value) && !isNaN(bestVal) && value !== bestVal) {
                      const delta = value - bestVal;
                      const sign = delta > 0 ? '+' : '';
                      deltaStr = `${sign}${Math.abs(delta) < 0.001 ? delta.toExponential(1) : delta.toFixed(2)}`;
                      // If lower is better, positive delta = worse (red); if higher is better, negative delta = worse (red)
                      deltaColor = (lowerBetter && delta > 0) || (!lowerBetter && delta < 0)
                        ? 'text-[var(--destructive-text)]'
                        : 'text-[var(--accent-text)]';
                    }
                    const isBest = value !== undefined && bestVal !== undefined && value === bestVal;

                    return (
                      <td
                        key={col.key}
                        data-numeric
                        className="py-2 px-2 text-right tabular-nums text-[var(--on-surface)] transition-colors"
                        style={tintStyle}
                        onClick={() => onSelectModel(stats.model_id)}
                      >
                        <div className="inline-flex items-center gap-1.5 justify-end">
                          <span>{formatMetricValue(value, metricKey)}</span>
                          {/* Best badge and delta only on the columns the rank is computed on */}
                          {rankBasis?.columns.includes(col.key) && (isBest ? (
                            <span className="text-xs px-1 py-0.5 rounded bg-[var(--accent-muted)] text-[var(--accent-text)] font-semibold whitespace-nowrap">
                              Best
                            </span>
                          ) : deltaStr ? (
                            <span className={`text-xs font-mono tabular-nums whitespace-nowrap ${deltaColor}`}>
                              {deltaStr}
                            </span>
                          ) : null)}
                        </div>
                      </td>
                    );
                  })}
                </tr>
                {/* Expanded detail rendered inline beneath its row (for visible
                    rows only — off-window rows are not mounted). A full-width
                    cell keeps the <table> markup valid while preserving the
                    existing ExpandedRowContent panel + animation. */}
                {isExpanded && (
                  <tr className="bg-transparent">
                    <td colSpan={visibleColumns.length + 1} className="p-0">
                      <AnimatePresence>
                        <ExpandedRowContent
                          model={stats}
                          bestRmse={bestRmseByGroup[groupKey(stats)] ?? 0}
                          onViewDetails={() => handleViewDetails(stats.model_id)}
                          onExport={() => exportModelCsv(stats)}
                          onCompare={() => onSelectModel(stats.model_id)}
                          isCompareSelected={selectedModels.includes(stats.model_id)}
                        />
                      </AnimatePresence>
                    </td>
                  </tr>
                )}
                </Fragment>
              );
            })}
            {/* Bottom spacer: stands in for the rows below the window. */}
            {bottomSpacer > 0 && (
              <tr aria-hidden="true" style={{ height: bottomSpacer }}>
                <td colSpan={visibleColumns.length + 1} style={{ padding: 0, border: 0 }} />
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Footer: row-count affordance ("showing N of M"). Replaces pagination —
          the body now scroll-virtualizes the full sorted/filtered list. */}
      <div className="flex items-center justify-between pt-2 border-t border-[var(--border-primary)]">
        <span className="text-xs text-[var(--text-muted)]">
          {isVirtualized
            ? `Showing ${renderedCount} of ${sortedStats.length.toLocaleString()} rows (scroll to load more)`
            : `${sortedStats.length.toLocaleString()} ${sortedStats.length === 1 ? 'row' : 'rows'}`}
          {searchQuery && modelStats.length !== filteredStats.length && (
            <span className="ml-1">· filtered from {modelStats.length.toLocaleString()}</span>
          )}
        </span>
        {sort.key && (
          <span className="text-xs text-[var(--text-muted)]">
            sorted by {sort.key} {sort.dir === 'asc' ? '↑' : '↓'}
          </span>
        )}
      </div>
    </div>
  );
}
