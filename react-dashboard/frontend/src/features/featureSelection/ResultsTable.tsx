/**
 * Per-method results: status, kept and dropped counts, timing, and an expandable
 * detail view with kept/dropped columns and scores. Error rows stay visible.
 * The expanded method's score chart is drawn below the table at the card's full
 * width (never inside the table's horizontal scroller), followed by a method x
 * column heatmap of what every ok method kept.
 */

import { Fragment, useState } from 'react';
import type { MethodResult, MethodStatus } from '../../api/featureSelection';
import { useFeatureSelectionStore, useViewResult } from './featureSelectionStore';
import {
  chartableScores,
  countCancelled,
  countStatuses,
  orderScores,
  parallelismText,
  plural,
  progressRows,
  runProgressSummary,
  scoreNote,
  scoreTitle,
  type ProgressTone,
} from './helpers';
import { ScoreChart, SelectionHeatmap } from './SelectionCharts';

const STATUS_STYLE: Record<MethodStatus, string> = {
  ok: 'bg-[var(--success)] text-[var(--on-primary)]',
  error: 'bg-[var(--destructive)] text-[var(--on-primary)]',
  skipped: 'border border-[var(--border-primary)] text-[var(--text-muted)]',
  cancelled: 'border border-[var(--warning)] text-[var(--warning-text)]',
};

/** Text colour of a running-list row; the words carry the state, the colour only supports them. */
const PROGRESS_TONE: Record<ProgressTone, string> = {
  pending: 'text-[var(--text-muted)]',
  running: 'text-[var(--accent-text)]',
  done: 'text-[var(--success-text)]',
  failed: 'text-[var(--destructive-text)]',
  cancelled: 'text-[var(--warning-text)]',
  skipped: 'text-[var(--text-muted)]',
};

function StatusBadge({ status }: { status: MethodStatus }) {
  return (
    <span className={`rounded px-1.5 py-0.5 text-[0.625rem] font-semibold uppercase ${STATUS_STYLE[status]}`}>
      {status === 'cancelled' ? 'Cancelled' : status}
    </span>
  );
}

/** One method's scores, strongest column first; or the sentence that says it has none. */
function ScoreList({ result }: { result: MethodResult }) {
  const rows = orderScores(chartableScores(result), result.score_direction);
  if (rows.length === 0) {
    return (
      <p data-testid="fs-no-scores" className="text-xs text-[var(--text-muted)]">
        {scoreNote(result)}
      </p>
    );
  }
  const kept = new Set(result.kept);
  return (
    <div className="space-y-1">
      <p className="text-[0.6875rem] text-[var(--text-muted)]">Score: {scoreTitle(result)}</p>
      <table className="min-w-full text-xs" aria-label="Scores by column">
        <tbody className="divide-y divide-[var(--border-primary)]">
          {rows.map((row) => (
            <tr key={row.column}>
              <td className="py-1 pr-4 text-[var(--text-primary)] [overflow-wrap:anywhere]">{row.column}</td>
              <td className="whitespace-nowrap py-1 pr-2 text-right text-[var(--text-secondary)]">
                {row.score.toPrecision(4)}
              </td>
              <td className="whitespace-nowrap py-1 text-right text-[var(--text-muted)]">
                {kept.has(row.column) ? 'kept' : 'dropped'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ScoreTable({ rows, label }: { rows: NonNullable<MethodResult['score_table']>; label: string | null }) {
  const ordered = [...rows].sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity));
  return (
    <div className="space-y-1">
      {label && <p className="text-[0.6875rem] text-[var(--text-muted)]">Score: {label} (rank 1 = best)</p>}
      <table className="min-w-full text-xs" aria-label="Filter score table">
        <thead>
          <tr className="text-[var(--text-muted)]">
            <th className="py-1 pr-2 text-left font-medium">#</th>
            <th className="py-1 pr-2 text-left font-medium">Variable</th>
            <th className="py-1 pr-2 text-right font-medium">Score</th>
            <th className="py-1 text-right font-medium">Selected</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-primary)]">
          {ordered.map((row) => (
            <tr key={row.variable}>
              <td className="py-1 pr-2 text-[var(--text-secondary)]">{row.rank ?? '-'}</td>
              <td className="py-1 pr-2 text-[var(--text-primary)] [overflow-wrap:anywhere]">{row.variable}</td>
              <td className="whitespace-nowrap py-1 pr-2 text-right text-[var(--text-secondary)]">
                {row.score === null || row.score === undefined ? '-' : row.score.toPrecision(4)}
              </td>
              <td className={`py-1 text-right ${row.selected ? 'text-[var(--success-text)]' : 'text-[var(--text-muted)]'}`}>
                {row.selected ? 'yes' : 'no'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/**
 * Kept, dropped and scores of one method. Column names wrap anywhere, so the
 * score table fits its third of the row and its values are never cut off.
 */
function ResultDetail({ result }: { result: MethodResult }) {
  return (
    <div className="grid grid-cols-1 gap-4 p-3 md:grid-cols-3">
      <div className="min-w-0">
        <h5 className="mb-1 text-[0.6875rem] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
          Kept ({result.kept.length})
        </h5>
        <p className="text-xs text-[var(--text-secondary)] [overflow-wrap:anywhere]">
          {result.kept.length > 0 ? result.kept.join(', ') : 'None'}
        </p>
      </div>
      <div className="min-w-0">
        <h5 className="mb-1 text-[0.6875rem] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
          Dropped ({result.dropped.length})
        </h5>
        <p className="text-xs text-[var(--text-secondary)] [overflow-wrap:anywhere]">
          {result.dropped.length > 0 ? result.dropped.join(', ') : 'None'}
        </p>
      </div>
      <div className="min-w-0">
        <h5 className="mb-1 text-[0.6875rem] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
          Scores
        </h5>
        {result.score_table && result.score_table.length > 0 ? (
          <ScoreTable rows={result.score_table} label={result.score_label} />
        ) : (
          <ScoreList result={result} />
        )}
      </div>
      {result.warnings.length > 0 && (
        <ul className="md:col-span-3 space-y-1 text-xs text-[var(--warning-text)]">
          {result.warnings.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      )}
      {result.error && (
        <pre className="md:col-span-3 whitespace-pre-wrap break-words rounded-md bg-[var(--bg-tertiary)] p-2 text-xs text-[var(--destructive-text)]">
          {result.error}
        </pre>
      )}
    </div>
  );
}

export function ResultsTable() {
  const runResult = useViewResult();
  const rawResult = useFeatureSelectionStore((s) => s.runResult);
  const running = useFeatureSelectionStore((s) => s.running);
  const cancelling = useFeatureSelectionStore((s) => s.cancelling);
  const runStartedMethods = useFeatureSelectionStore((s) => s.runStartedMethods);
  const runStartedJobs = useFeatureSelectionStore((s) => s.runStartedJobs);
  const runProgress = useFeatureSelectionStore((s) => s.runProgress);
  const runError = useFeatureSelectionStore((s) => s.runError);
  const [expanded, setExpanded] = useState<string | null>(null);

  if (running) {
    const rows = progressRows(runStartedMethods, runProgress);
    const summary = runProgressSummary(runProgress);
    return (
      <div className="space-y-2">
        <p className="text-sm text-[var(--text-muted)]">
          Running {runStartedMethods.length} method{runStartedMethods.length === 1 ? '' : 's'}.{' '}
          {parallelismText(runStartedJobs)}
          {cancelling && ' Cancelling the run.'}
        </p>
        {summary && (
          <p data-testid="fs-run-progress" role="status" className="num text-sm text-[var(--text-secondary)]">
            {summary}
          </p>
        )}
        <ul
          data-testid="fs-run-progress-list"
          className="divide-y divide-[var(--border-primary)] rounded-lg border border-[var(--border-primary)]"
        >
          {rows.map((row) => (
            <li key={row.step} data-tone={row.tone} className="flex flex-wrap items-center justify-between gap-x-3 px-3 py-2">
              <code className="min-w-0 text-xs text-[var(--text-primary)] [overflow-wrap:anywhere]">{row.step}</code>
              <span className={`text-xs ${PROGRESS_TONE[row.tone]}`}>
                {cancelling && (row.tone === 'pending' || row.tone === 'running') ? 'cancelling' : row.label}
              </span>
            </li>
          ))}
        </ul>
      </div>
    );
  }

  if (runError) {
    return (
      <div className="rounded-lg border border-[var(--destructive)] p-4 text-sm text-[var(--destructive-text)]">
        Run failed: {runError}
      </div>
    );
  }

  if (!runResult && rawResult) {
    return (
      <div className="rounded-lg border border-dashed border-[var(--border-primary)] p-6 text-center text-sm text-[var(--text-muted)]">
        No group was run. Every picked group has fewer usable rows than the minimum; see the skipped
        groups below.
      </div>
    );
  }

  if (!runResult) {
    return (
      <div className="rounded-lg border border-dashed border-[var(--border-primary)] p-6 text-center text-sm text-[var(--text-muted)]">
        Run the selected methods to see kept and dropped columns.
      </div>
    );
  }

  const counts = countStatuses(runResult.results);
  const nCancelled = countCancelled(runResult.results);
  const expandedResult = runResult.results.find((r) => r.step === expanded);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-4 text-xs text-[var(--text-secondary)]">
        <span>
          <strong className="text-[var(--text-primary)]">{runResult.n_rows_used.toLocaleString()}</strong> rows used
        </span>
        <span>
          <strong className="text-[var(--text-primary)]">{runResult.candidate_columns.length}</strong> candidate column
          {runResult.candidate_columns.length === 1 ? '' : 's'}
        </span>
        <span>{counts.ok} ok</span>
        <span className={counts.error > 0 ? 'text-[var(--destructive-text)]' : ''}>{counts.error} error</span>
        <span>{counts.skipped} skipped</span>
        {nCancelled > 0 && <span className="text-[var(--warning-text)]">{nCancelled} cancelled</span>}
      </div>

      {runResult.cancelled && (
        <p role="status" className="rounded-md border border-[var(--warning)] p-3 text-xs text-[var(--warning-text)]">
          The run was cancelled. Methods that had finished show their results; the rest are marked
          Cancelled.
        </p>
      )}

      {runResult.warnings.length > 0 && (
        <ul className="space-y-1 rounded-md border border-[var(--warning)] p-3 text-xs text-[var(--warning-text)]">
          {runResult.warnings.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      )}

      <div className="overflow-x-auto rounded-lg border border-[var(--border-primary)]">
        <table data-testid="fs-results-table" className="fs-results-responsive min-w-full text-left text-xs">
          <thead className="bg-[var(--bg-tertiary)] text-[var(--text-secondary)]">
            <tr>
              <th className="px-3 py-2 font-medium">Method</th>
              <th className="px-3 py-2 font-medium">Status</th>
              <th className="px-3 py-2 font-medium text-right">Kept</th>
              <th className="px-3 py-2 font-medium text-right">Dropped</th>
              <th className="px-3 py-2 font-medium text-right">Time (s)</th>
              <th className="px-3 py-2 font-medium">Detail</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-primary)] text-[var(--text-secondary)]">
            {runResult.results.map((r) => {
              const isOpen = expanded === r.step;
              const failed = r.status === 'error';
              return (
                <Fragment key={r.step}>
                  <tr className={failed ? 'bg-[var(--bg-secondary)]' : ''}>
                    <td className="min-w-0 px-3 py-1.5" data-label="Method">
                      <code className="min-w-0 text-[var(--text-primary)] [overflow-wrap:anywhere]">{r.step}</code>
                    </td>
                    <td className="px-3 py-1.5" data-label="Status">
                      <span className="inline-flex flex-wrap items-center justify-end gap-1">
                        <StatusBadge status={r.status} />
                        {r.status === 'ok' && r.kept_all_fallback && (
                          <span
                            data-testid={`fs-fallback-badge-${r.step}`}
                            title="The step kept every column as a fallback, so it casts no consensus vote."
                            className="rounded border border-[var(--border-primary)] px-1.5 py-0.5 text-[0.625rem] font-semibold text-[var(--text-secondary)]"
                          >
                            kept all (fallback, no vote)
                          </span>
                        )}
                        {/* A method that fell back (passed every column through,
                            say) still reports ok; its warnings must not hide behind Show. */}
                        {r.warnings.length > 0 && (
                          <button
                            type="button"
                            data-testid={`fs-warning-badge-${r.step}`}
                            onClick={() => setExpanded(isOpen ? null : r.step)}
                            aria-expanded={isOpen}
                            // aria-expanded says whether the detail is open; the name stays
                            // free of "Show"/"Hide" so it never matches the Detail button.
                            aria-label={`${plural(r.warnings.length, 'warning')} for ${r.step}`}
                            className="rounded border border-[var(--warning)] px-1.5 py-0.5 text-[0.625rem] font-semibold text-[var(--warning-text)]"
                          >
                            {plural(r.warnings.length, 'warning')}
                          </button>
                        )}
                      </span>
                    </td>
                    <td className="num px-3 py-1.5 text-right" data-label="Kept">{r.status === 'ok' ? r.kept.length : '-'}</td>
                    <td className="num px-3 py-1.5 text-right" data-label="Dropped">{r.status === 'ok' ? r.dropped.length : '-'}</td>
                    <td className="num px-3 py-1.5 text-right" data-label="Time (s)">{r.elapsed_seconds.toFixed(2)}</td>
                    <td className="px-3 py-1.5" data-label="Detail">
                      {r.error ? (
                        <span
                          className={`line-clamp-2 max-w-md ${
                            r.status === 'cancelled' ? 'text-[var(--text-muted)]' : 'text-[var(--destructive-text)]'
                          }`}
                        >
                          {r.error}
                        </span>
                      ) : (
                        <button
                          type="button"
                          onClick={() => setExpanded(isOpen ? null : r.step)}
                          aria-expanded={isOpen}
                          className="text-[var(--accent-text)] hover:underline"
                        >
                          {isOpen ? 'Hide' : 'Show'}
                        </button>
                      )}
                    </td>
                  </tr>
                  {(isOpen || (failed && r.error)) && (
                    <tr>
                      <td colSpan={6} className="bg-[var(--bg-primary)]">
                        <ResultDetail result={r} />
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>

      {expandedResult && chartableScores(expandedResult).length > 0 && (
        <section className="space-y-1" aria-label={`Scores for ${expandedResult.step}`}>
          <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            Scores, <code className="normal-case">{expandedResult.step}</code>
          </h3>
          <ScoreChart result={expandedResult} />
        </section>
      )}

      {counts.ok > 0 && (
        <div className="space-y-1">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            Kept or dropped, by method and column
          </h3>
          <SelectionHeatmap
            results={runResult.results}
            candidates={runResult.candidate_columns}
            consensus={runResult.consensus}
          />
        </div>
      )}
    </div>
  );
}

export default ResultsTable;
