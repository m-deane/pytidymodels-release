/**
 * RunLabel: which run the results on screen come from.
 *
 * One label, the same on every results tab: the name the user gave the run
 * (when it has one), the data file it read and when it ran, followed by how
 * many models it holds. The name and the data file come from the run history;
 * a run the dashboard has not listed yet is looked up once.
 */

import { useEffect } from 'react';
import { Database } from 'lucide-react';

import { getRun } from '../../api/experiments';
import { runIdentityText } from '../../features/experiments/runIdentity';
import { serverBacked, useResultsStore } from '../../store/resultsStore';
import { claimRunLookup, useRunIdentityStore } from '../../store/runIdentityStore';

export function RunLabel({ className = '' }: { className?: string }) {
  const result = useResultsStore((s) => s.results.find((r) => r.id === s.activeResultId) ?? null);
  const stored = serverBacked(result);
  const jobId = stored && result ? result.jobId ?? null : null;
  const identity = useRunIdentityStore((s) => (jobId ? s.identities[jobId] : undefined));

  useEffect(() => {
    if (!jobId || identity || !claimRunLookup('identity', jobId)) return;
    getRun(jobId)
      .then((run) => {
        useRunIdentityStore.getState().setIdentity(jobId, {
          name: run.name ?? null,
          dataFileId: run.data_file_id,
          dataFileName: run.data_file_name,
        });
      })
      .catch(() => {
        // The label then shows what the result itself knows: its time.
      });
  }, [jobId, identity]);

  if (!result) return null;

  const text = runIdentityText({
    // A stored run is named in the run history; any other result (an import)
    // carries its own name.
    name: stored ? identity?.name ?? null : result.name,
    dataFileName: identity?.dataFileName ?? null,
    ranAt: result.timestamp,
  });
  const models = result.modelStats.length;

  return (
    <div
      data-testid="run-label"
      className={`flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-sm ${className}`}
    >
      <Database className="h-4 w-4 flex-shrink-0 text-[var(--accent-text)]" aria-hidden="true" />
      <span className="text-[var(--text-muted)]">Run</span>
      <span className="min-w-0 break-words font-medium text-[var(--text-primary)]" data-testid="run-label-text">
        {text}
      </span>
      <span className="text-[var(--text-muted)]">
        {models} model{models === 1 ? '' : 's'}
      </span>
    </div>
  );
}
