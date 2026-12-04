import type { WorkflowResult } from '../../types/modelResults';

/**
 * Shows stored workflow errors and warnings, and tells the user when a
 * readable legacy result is excluded from rankings until they rerun.
 */
export function RunIssuesBanner({ result }: { result: WorkflowResult | null | undefined }) {
  if (!result) return null;
  const issues = result.workflowErrors ?? [];
  const warnings = issues.filter((e) => e.kind === 'warning');
  const failures = issues.filter((e) => e.kind !== 'warning');
  const needsRerun = result.rankingContract !== 'provenance-v1';
  if (issues.length === 0 && !needsRerun) return null;

  return (
    <div className="space-y-2" data-testid="run-issues-banner">
      {needsRerun && (
        <p className="text-sm rounded-md border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2" role="status">
          This result stays readable, but it is excluded from rankings until you rerun it.
          Open Build &amp; Execute and start the workflow again.
        </p>
      )}
      {failures.length > 0 && (
        <div className="text-sm rounded-md border border-[var(--destructive)] px-3 py-2" role="alert">
          <p className="font-medium">{failures.length} workflow{failures.length === 1 ? '' : 's'} failed</p>
          <ul className="mt-1 list-disc pl-4">
            {failures.map((e, i) => (
              <li key={`${e.wflow_id}-${i}`}>{e.wflow_id}: {e.error}</li>
            ))}
          </ul>
        </div>
      )}
      {warnings.length > 0 && (
        <div className="text-sm rounded-md border border-[var(--warning)] px-3 py-2" role="status">
          <p className="font-medium">{warnings.length} warning{warnings.length === 1 ? '' : 's'}</p>
          <ul className="mt-1 list-disc pl-4">
            {warnings.map((e, i) => (
              <li key={`${e.wflow_id}-w-${i}`}>{e.error}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
