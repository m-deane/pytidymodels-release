/**
 * Two stored runs side by side: how each was set up and its best score on
 * each metric, with which run is better. A metric is ranked only when both
 * runs scored it on the same kind of rows.
 */

import { useEffect, useState } from 'react';
import { AlertCircle, GitCompare, Loader2, X } from 'lucide-react';

import { compareRuns, type RunComparison, type RunSummary } from '../../api/experiments';
import { Button } from '../../components/ui/Button';
import { Card, CardContent, CardHeader } from '../../components/ui/Card';
import { formatMetric } from '../../utils/numberFormat';
import { differenceNote, metricVerdict, setupText, splitText } from './experimentsHelpers';
import { formatRunTime, runIdentityText } from './runIdentity';

function label(run: RunSummary): string {
  return runIdentityText({ name: run.name, dataFileName: run.data_file_name, ranAt: run.ran_at });
}

const TH = 'px-3 py-2 text-left align-top font-medium max-sm:px-1.5 [overflow-wrap:anywhere]';
const TD = 'px-3 py-2 align-top break-words max-sm:px-1.5 [overflow-wrap:anywhere]';
/**
 * Below `sm` both tables keep to the card's width with fixed columns, so Run B
 * sits beside Run A; with a 32rem minimum Run B was off screen at 390px and
 * only a sideways swipe inside the card reached it.
 */
const TABLE = 'w-full text-sm max-sm:table-fixed sm:min-w-[32rem]';

export function RunComparePanel({
  a,
  b,
  onClose,
  onOpen,
}: {
  a: RunSummary;
  b: RunSummary;
  onClose: () => void;
  onOpen: (run: RunSummary) => void;
}) {
  // The answer is kept with the pair it is for, so a new pair never shows the
  // previous pair's scores while its own are being read.
  const pair = `${a.job_id}\u0000${b.job_id}`;
  const [loaded, setLoaded] = useState<{ pair: string; comparison: RunComparison | null; error: string | null } | null>(null);

  useEffect(() => {
    let cancelled = false;
    compareRuns(a.job_id, b.job_id)
      .then((response) => {
        if (!cancelled) setLoaded({ pair, comparison: response, error: null });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setLoaded({
          pair,
          comparison: null,
          error: err instanceof Error ? err.message : 'The two runs could not be compared.',
        });
      });
    return () => {
      cancelled = true;
    };
  }, [a.job_id, b.job_id, pair]);

  const current = loaded && loaded.pair === pair ? loaded : null;
  const comparison = current?.comparison ?? null;
  const error = current?.error ?? null;

  const runA = comparison?.a ?? a;
  const runB = comparison?.b ?? b;
  const setupRows: Array<[string, (run: RunSummary) => string]> = [
    ['Ran', (run) => formatRunTime(run.ran_at) ?? run.ran_at],
    ['Data file', (run) => run.data_file_name ?? run.data_file_id ?? 'Not recorded'],
    ['Outcome', (run) => run.outcome ?? 'Not recorded'],
    ['Set-up', (run) => setupText(run)],
    ['Models', (run) => `${run.models.length > 0 ? run.models.join(', ') : 'None recorded'} (${run.n_models})`],
    ['Primary metric', (run) => run.primary_metric.toUpperCase()],
    ['Best model', (run) => run.best_model ?? 'No score'],
    ['Status', (run) => run.status.replace(/_/g, ' ')],
  ];
  const note = comparison ? differenceNote(comparison.differences) : null;

  return (
    <div data-testid="run-compare">
    <Card>
      <CardHeader>
        <div className="flex flex-1 items-center gap-2">
          <GitCompare className="h-5 w-5" aria-hidden="true" />
          Compare two runs
        </div>
        <Button variant="ghost" size="sm" onClick={onClose} aria-label="Close the comparison">
          <X className="mr-1 h-4 w-4" />
          Close
        </Button>
      </CardHeader>
      <CardContent className="space-y-4">
        {error && (
          <p className="flex items-center gap-2 text-sm text-[var(--destructive-text)]" role="alert">
            <AlertCircle className="h-4 w-4 flex-shrink-0" aria-hidden="true" />
            {error}
          </p>
        )}
        {note && (
          <p className="text-sm text-[var(--warning-text)]" data-testid="run-compare-note">
            {note}
          </p>
        )}
        <div className="overflow-x-auto">
          <table className={TABLE} data-testid="run-compare-setup">
            <caption className="sr-only">How the two runs were set up</caption>
            <thead>
              <tr className="text-xs uppercase tracking-wider text-[var(--text-secondary)]">
                <th scope="col" className={TH}>
                  <span className="sr-only">Field</span>
                </th>
                {[runA, runB].map((run, index) => (
                  <th scope="col" key={run.job_id} className={`${TH} normal-case tracking-normal`}>
                    <span className="block text-xs uppercase tracking-wider text-[var(--text-muted)]">
                      Run {index === 0 ? 'A' : 'B'}
                    </span>
                    <span className="block text-sm text-[var(--text-primary)]">{label(run)}</span>
                    <Button variant="outline" size="sm" className="mt-1" onClick={() => onOpen(run)}>
                      Reopen
                    </Button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {setupRows.map(([field, read]) => {
                const left = read(runA);
                const right = read(runB);
                return (
                  <tr key={field} className="border-t border-[var(--border)]">
                    <th scope="row" className={`${TH} text-[var(--text-secondary)]`}>
                      {field}
                    </th>
                    <td className={TD}>{left}</td>
                    <td className={`${TD} ${left !== right ? 'font-medium' : ''}`}>{right}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {!comparison && !error && (
          <p className="flex items-center gap-2 text-sm text-[var(--text-muted)]" role="status">
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            Reading both runs' scores...
          </p>
        )}
        {comparison && comparison.metrics.length === 0 && (
          <p className="text-sm text-[var(--text-muted)]">Neither run has a holdout or cross-validation score to compare.</p>
        )}
        {comparison && comparison.metrics.length > 0 && (
          <div className="overflow-x-auto">
            <table className={TABLE} data-testid="run-compare-metrics">
              <caption className="pb-1 text-left text-xs text-[var(--text-muted)]">
                Each run's best model on each metric.
              </caption>
              <thead>
                <tr className="text-xs uppercase tracking-wider text-[var(--text-secondary)]">
                  <th scope="col" className={TH}>Metric</th>
                  <th scope="col" className={TH}>Run A</th>
                  <th scope="col" className={TH}>Run B</th>
                  <th scope="col" className={TH}>Which is better</th>
                </tr>
              </thead>
              <tbody>
                {comparison.metrics.map((row) => (
                  <tr key={row.metric} className="border-t border-[var(--border)]" data-metric={row.metric}>
                    <th scope="row" className={TH}>
                      <span className="uppercase">{row.metric}</span>
                      <span className="block text-xs font-normal text-[var(--text-muted)]">
                        {row.minimize ? 'lower is better' : 'higher is better'}
                      </span>
                    </th>
                    {(['a', 'b'] as const).map((side) => {
                      const score = row[side];
                      return (
                        <td key={side} className={`${TD} ${row.better === side ? 'font-semibold' : ''}`}>
                          {score.value === null ? (
                            <span className="text-[var(--text-muted)]">No score</span>
                          ) : (
                            <>
                              <span className="tabular-nums">
                                {formatMetric(score.value, { metric: row.metric, fallback: 'No score' })}
                              </span>
                              <span className="block text-xs font-normal text-[var(--text-muted)]">
                                {[score.model, splitText(score.split), score.scope === 'mean_of_groups' ? 'mean of groups' : '']
                                  .filter(Boolean)
                                  .join(', ')}
                              </span>
                            </>
                          )}
                        </td>
                      );
                    })}
                    <td className={TD}>{metricVerdict(row, 'Run A', 'Run B')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
    </Card>
    </div>
  );
}
