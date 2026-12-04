/**
 * ReconcileTab — conditional surface for hierarchical-forecast reconciliation.
 *
 * RC-A (redesign deferral 2): Reconcile only applies to a *hierarchical /
 * grouped* forecast. Reconciliation round-trips by `job_id` (so a result must be
 * server-backed) AND it needs a coherent hierarchy of series — i.e. multiple
 * groups whose bottom-level forecasts roll up to a total. A flat, single-series
 * run has nothing to reconcile.
 *
 * Rather than always mounting the panel (which would render an interactive
 * config form that can never produce a coherent result for a flat run), we
 * detect the prerequisite from the REAL result shape and either surface the
 * panel or render a `ChartEmptyState` explaining what's missing — never a blank
 * or broken view. The detection is shape-only; no data is fabricated.
 */
import { GitMerge } from 'lucide-react';
import { ChartEmptyState } from '../../components/charts/ChartEmptyState';
import { NoRunEmptyState } from '../../components/common/NoRunEmptyState';
import { useResultsStore } from '../../store/resultsStore';
import type { WorkflowResult } from '../../types/modelResults';
import { ReconcilePanel } from '../../components/dashboard/reconcile/ReconcilePanel';

/**
 * Count the distinct, non-empty group labels reachable in a result. Reads the
 * detected `groupColumns`, the pre-computed `filterOptions.groups`, and the
 * distinct `group` values stamped on the output rows — whichever the backend
 * populated — and returns the largest count found. Purely structural: a flat
 * run yields 0, a grouped/nested run yields its group count.
 */
function distinctGroupCount(result: WorkflowResult): number {
  const groups = new Set<string>();

  for (const g of result.filterOptions?.groups ?? []) {
    if (typeof g === 'string' && g.trim()) groups.add(g);
  }
  // outputs carry the per-row group; counts here are authoritative even when
  // filterOptions was not populated (e.g. older/imported result snapshots).
  for (const row of result.outputs ?? []) {
    if (typeof row.group === 'string' && row.group.trim()) groups.add(row.group);
  }

  // `groupColumns` alone (without any resolved group labels) still signals a
  // grouped run was configured; treat a populated grouping schema as ≥2 series.
  const hasGroupSchema =
    Array.isArray(result.groupColumns) && result.groupColumns.length > 0;

  if (groups.size === 0 && hasGroupSchema) return 2;
  return groups.size;
}

/**
 * A result supports reconciliation when it is server-backed (reconciliation
 * round-trips by job_id) AND is a hierarchical/grouped forecast (≥2 distinct
 * groups — a hierarchy needs bottom-level series that roll up to a total).
 */
function supportsReconciliation(result: WorkflowResult | undefined): boolean {
  if (!result) return false;
  const isServerBacked = typeof result.jobId === 'string' && result.jobId.length > 0;
  return isServerBacked && distinctGroupCount(result) >= 2;
}

export function ReconcileTab() {
  const results = useResultsStore((s) => s.results);
  const activeResult = useResultsStore((s) => s.getActiveResult());

  // Surface the panel when the prerequisite is met. Prefer the active result,
  // but because the panel offers a workflow picker over all server-backed runs,
  // also surface it when ANY available result is a hierarchical/grouped
  // forecast — the picker then has at least one valid candidate.
  const hasReconcilable =
    supportsReconciliation(activeResult) || results.some(supportsReconciliation);

  if (hasReconcilable) {
    return <ReconcilePanel />;
  }

  // Tailor the empty-state copy to *why* the prerequisite is unmet so the user
  // knows the next action, without fabricating any result data.
  const hasAnyResult = results.length > 0;
  const hasServerBacked = results.some(
    (r) => typeof r.jobId === 'string' && r.jobId.length > 0,
  );

  if (!hasAnyResult) {
    return (
      <NoRunEmptyState
        shows="This tab checks and reconciles the forecasts of a run fitted per group (for example by region or store), so the series add up to their total."
        icon={GitMerge}
      />
    );
  }

  const reason = !hasServerBacked
      ? 'Reconciliation runs server-side and needs a live backend run. The loaded ' +
        'results were imported from a file, so there is no hierarchy to reconcile. ' +
        'Run a nested or global workflow with group columns to enable this.'
      : 'The available results are single-series (flat) forecasts. Reconciliation ' +
        'needs a hierarchy — a grouped forecast with multiple series (e.g. by ' +
        'region or store) that roll up to a total. Re-run as a nested or global ' +
        'workflow with group columns to enable this.';

  return (
    <div className="ipad-portrait-stack mx-auto w-full p-4 [@media(orientation:portrait)]:max-w-3xl">
      <ChartEmptyState
        icon={GitMerge}
        message="Reconciliation needs a hierarchical forecast"
        reason={reason}
        height={360}
      />
    </div>
  );
}

export default ReconcileTab;
