/**
 * ResultsGlance — results-at-a-glance for the end-to-end Orbital variations.
 *
 * Surfaces model outcomes WITHOUT opening a feature tab: run count, best
 * test-RMSE, a ranked top-N of models (model name + metric, tabular numerals),
 * a tiny recent-runs list, and live execution progress while a run is in
 * flight. All data is REAL — read from `resultsStore.results` (each result's
 * `modelStats[]` with model/group/test_rmse) and `workflowStore.executionStatus`
 * (+ `workflowHistory` for recent runs). Never mock data.
 *
 * Rows and the footer CTA cross-navigate via `useOrbitalNav`:
 *   - the top-ranked model row  → setActiveSection('details')
 *   - the "Compare all" CTA      → setActiveSection('comparison')
 *
 * Defensive about the `modelStats` shape — every field (model, group,
 * test_rmse) is treated as optional and validated before use. When no result
 * carries a usable metric the value renders as an em-dash (—).
 *
 * `layout` = 'compact' (a glance card: headline metrics + top models) or 'full'
 * (a richer panel that also lists recent runs and a deeper live-progress block).
 *
 * Tokens only (src/index.css :root, overridden per palette by
 * [data-orbital-theme]). Keyboard-accessible, ARIA-labelled, reduced-motion-safe.
 */
import { useMemo } from 'react';
import { ArrowRight, BarChart3, Inbox } from 'lucide-react';

import { useResultsStore } from '../../store/resultsStore';
import { useWorkflowStore } from '../../store/workflowStore';

import { useOrbitalNav } from '../useOrbitalNav';

import styles from './results-glance.module.css';

export interface ResultsGlanceProps {
  layout?: 'compact' | 'full';
}

/** Narrow, defensive view of the per-model stats we read. */
interface StatLike {
  model?: unknown;
  group?: unknown;
  test_rmse?: unknown;
  wflow_id?: unknown;
}

/** A model row resolved + ranked for display. */
interface RankedRow {
  key: string;
  name: string;
  group: string | null;
  rmse: number;
}

/** A recent-run row resolved for display. */
interface RecentRun {
  id: string;
  name: string;
  status: 'completed' | 'failed' | 'cancelled' | 'idle';
  models: number;
  rmse: number | null;
}

const isRealNumber = (v: unknown): v is number =>
  typeof v === 'number' && Number.isFinite(v);

const asNonEmptyString = (v: unknown): string | null =>
  typeof v === 'string' && v.trim().length > 0 ? v.trim() : null;

/** Format a metric for the readout — em-dash when absent / non-finite. */
function formatMetric(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—';
  if (value >= 1000) return value.toExponential(2);
  if (value >= 1) return value.toFixed(2);
  return value.toPrecision(3);
}

/** How many top models to surface per layout. */
const TOP_N: Record<NonNullable<ResultsGlanceProps['layout']>, number> = {
  compact: 3,
  full: 5,
};

/** Recent-run dot class for the run's terminal status. */
function runDotClass(status: RecentRun['status']): string {
  switch (status) {
    case 'completed':
      return styles.runDotCompleted;
    case 'failed':
      return styles.runDotFailed;
    case 'cancelled':
      return styles.runDotCancelled;
    default:
      return styles.runDot;
  }
}

export function ResultsGlance({ layout = 'compact' }: ResultsGlanceProps = {}): React.JSX.Element {
  const results = useResultsStore((s) => s.results);
  const executionStatus = useWorkflowStore((s) => s.executionStatus);
  const workflowHistory = useWorkflowStore((s) => s.workflowHistory);

  const { setActiveSection } = useOrbitalNav();

  const isFull = layout === 'full';
  const topN = TOP_N[layout];

  // --- Derive a ranked, deduped top-N of models by lowest test_rmse ----------
  // Defensive throughout: modelStats may be missing, not an array, or carry
  // rows with absent/NaN test_rmse or missing model names.
  const { rankedRows, bestRmse, modelCount } = useMemo(() => {
    const best = new Map<string, RankedRow>();
    let lowest: number | null = null;

    for (const result of results) {
      const stats = Array.isArray(result?.modelStats)
        ? (result.modelStats as unknown as StatLike[])
        : [];
      for (const stat of stats) {
        const name = asNonEmptyString(stat?.model);
        if (!name) continue;
        const group = asNonEmptyString(stat?.group);
        const rmse = stat?.test_rmse;
        // Track the global best across ALL valid rmse rows (even unnamed groups
        // contribute to the headline best-metric figure).
        if (isRealNumber(rmse) && rmse > 0) {
          lowest = lowest === null ? rmse : Math.min(lowest, rmse);
        }
        // For the ranked list we need a positive, finite rmse to sort on.
        if (!isRealNumber(rmse) || rmse <= 0) continue;
        const key = group ? `${name}::${group}` : name;
        const existing = best.get(key);
        if (!existing || rmse < existing.rmse) {
          best.set(key, { key, name, group, rmse });
        }
      }
    }

    const ranked = [...best.values()].sort((a, b) => a.rmse - b.rmse).slice(0, topN);
    return { rankedRows: ranked, bestRmse: lowest, modelCount: best.size };
  }, [results, topN]);

  // --- Recent runs: prefer real result sets, fall back to saved history ------
  const recentRuns = useMemo<RecentRun[]>(() => {
    const limit = isFull ? 4 : 3;
    if (results.length > 0) {
      // Newest first (results are appended in run order).
      return [...results]
        .slice(-limit)
        .reverse()
        .map((result): RecentRun => {
          const stats = Array.isArray(result?.modelStats)
            ? (result.modelStats as unknown as StatLike[])
            : [];
          let rmse: number | null = null;
          for (const stat of stats) {
            const v = stat?.test_rmse;
            if (isRealNumber(v) && v > 0) rmse = rmse === null ? v : Math.min(rmse, v);
          }
          return {
            id: result.id,
            name: asNonEmptyString(result.name) ?? 'Untitled run',
            status: 'completed',
            models: stats.length,
            rmse,
          };
        });
    }
    // No live results (e.g. not yet hydrated) — show saved history entries so
    // the panel still reflects what the user has done.
    return workflowHistory.slice(0, limit).map((entry): RecentRun => ({
      id: entry.id,
      name: asNonEmptyString(entry.name) ?? 'Untitled run',
      status: entry.status,
      models: entry.numModels,
      rmse: isRealNumber(entry.bestMetric?.value) ? entry.bestMetric.value : null,
    }));
  }, [results, workflowHistory, isFull]);

  const runState = executionStatus.status;
  const isRunning = runState === 'running';
  const runCount = results.length;
  const hasResults = runCount > 0;

  const panelClass = isFull ? styles.panel : `${styles.panel} ${styles.panelCompact}`;

  // --- Empty state: no results AND nothing in flight -------------------------
  if (!hasResults && !isRunning) {
    return (
      <section
        className={panelClass}
        data-orbital-results=""
        aria-label="Results at a glance"
      >
        <div className={styles.empty}>
          <Inbox className={styles.emptyIcon} aria-hidden="true" />
          <p className={styles.emptyTitle}>No runs yet</p>
          <p className={styles.emptyHint}>Build &amp; execute a workflow to see model outcomes here.</p>
          <button
            type="button"
            className={`${styles.emptyCta} shell-hit`}
            onClick={() => setActiveSection('build')}
          >
            <ArrowRight className={styles.ctaIcon} aria-hidden="true" />
            Build a workflow
          </button>
        </div>
      </section>
    );
  }

  const progressPct = Math.max(0, Math.min(100, Math.round(executionStatus.progress || 0)));
  const hasNumericProgress = (executionStatus.progress || 0) > 0;
  const progressLabel =
    executionStatus.currentWorkflow ||
    (executionStatus.totalFolds > 0
      ? `Fold ${executionStatus.currentFold} of ${executionStatus.totalFolds}`
      : 'Running workflow');

  return (
    <section className={panelClass} data-orbital-results="" aria-label="Results at a glance">
      {/* Header */}
      <div className={styles.head}>
        <h3 className={styles.title}>
          <span
            className={isRunning ? styles.runPipActive : styles.runPip}
            aria-hidden="true"
          />
          Results
        </h3>
      </div>

      {/* Headline metrics */}
      <div className={styles.metrics} role="group" aria-label="Run summary">
        <div className={styles.metric}>
          <span className={styles.metricLabel}>Runs</span>
          <span className={styles.metricValue}>{runCount}</span>
        </div>
        <div className={styles.metric}>
          <span className={styles.metricLabel}>Best RMSE</span>
          <span className={styles.metricValueAccent}>{formatMetric(bestRmse)}</span>
        </div>
        <div className={styles.metric}>
          <span className={styles.metricLabel}>Models</span>
          <span className={styles.metricValue}>{modelCount}</span>
        </div>
      </div>

      {/* Live execution progress — only while a run is in flight */}
      {isRunning && (
        <div className={styles.progress}>
          <div className={styles.progressHead}>
            <span className={styles.progressLabel}>{progressLabel}</span>
            {hasNumericProgress && <span className={styles.progressPct}>{progressPct}%</span>}
          </div>
          <div
            className={styles.track}
            role="progressbar"
            aria-label="Execution progress"
            aria-valuemin={0}
            aria-valuemax={100}
            {...(hasNumericProgress ? { 'aria-valuenow': progressPct } : {})}
          >
            <div
              className={hasNumericProgress ? styles.fill : styles.fillIndeterminate}
              style={hasNumericProgress ? { width: `${progressPct}%` } : undefined}
            />
          </div>
        </div>
      )}

      {/* Top models by test-RMSE */}
      {rankedRows.length > 0 && (
        <div className={styles.block}>
          <div className={styles.blockHead}>
            <span className={styles.blockTitle}>Top models</span>
          </div>
          <ul className={styles.list}>
            {rankedRows.map((row, index) => (
              <li key={row.key}>
                <button
                  type="button"
                  className={`${styles.row} shell-hit`}
                  onClick={() => setActiveSection('details')}
                  aria-label={`${row.name}${
                    row.group ? `, group ${row.group}` : ''
                  }, test RMSE ${formatMetric(row.rmse)}. Open model details.`}
                >
                  <span className={styles.rank} aria-hidden="true">
                    {index + 1}
                  </span>
                  <span className={styles.rowMain}>
                    <span className={styles.rowName}>{row.name}</span>
                    {row.group && <span className={styles.rowSub}>{row.group}</span>}
                  </span>
                  <span className={styles.rowMetric}>
                    <span className={styles.rowMetricValue}>{formatMetric(row.rmse)}</span>
                    <span className={styles.rowMetricUnit}>rmse</span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Recent runs — full layout only (richer panel) */}
      {isFull && recentRuns.length > 0 && (
        <div className={styles.block}>
          <div className={styles.blockHead}>
            <span className={styles.blockTitle}>Recent runs</span>
          </div>
          <ul className={styles.runs}>
            {recentRuns.map((run) => (
              <li key={run.id} className={styles.run}>
                <span className={runDotClass(run.status)} aria-hidden="true" />
                <span className={styles.runName}>{run.name}</span>
                <span className={styles.runMeta}>
                  {run.rmse !== null
                    ? formatMetric(run.rmse)
                    : `${run.models} model${run.models === 1 ? '' : 's'}`}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Footer CTA — jump to the full comparison view */}
      {hasResults && (
        <button
          type="button"
          className={`${styles.cta} shell-hit`}
          onClick={() => setActiveSection('comparison')}
        >
          <BarChart3 className={styles.ctaIcon} aria-hidden="true" />
          Compare all
        </button>
      )}
    </section>
  );
}
