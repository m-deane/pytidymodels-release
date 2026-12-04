/**
 * SignificanceMatrix - every pair of the run's models, tested at once.
 *
 * Comparing many pairs makes a "significant" result by chance more likely, so
 * each p-value is Holm-adjusted for the number of pairs that were tested. A
 * pair the backend refuses shows its reason and never a number. The parent
 * keys this component by group, h and loss, so a changed input starts it empty.
 */

import { useCallback, useRef, useState } from 'react';
import { AlertCircle, Loader2 } from 'lucide-react';
import { Button } from '../../../components/ui/Button';
import {
  runSignificanceMatrix,
  type SignificanceLoss,
  type SignificanceMatrix as Matrix,
} from '../../../api/significance';
import { formatP, pairOf, refusedPairs, testedPairs } from './significanceHelpers';

function formatStatistic(value: number): string {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs !== 0 && (abs >= 1e6 || abs < 1e-4)) return value.toExponential(3);
  return value.toFixed(4);
}

interface SignificanceMatrixProps {
  jobId: string;
  group: string;
  /** The horizon of the pair picker; the table is not run while it is invalid. */
  horizon: number;
  horizonValid: boolean;
  loss: SignificanceLoss;
}

export function SignificanceMatrix({
  jobId,
  group,
  horizon,
  horizonValid,
  loss,
}: SignificanceMatrixProps) {
  const [running, setRunning] = useState(false);
  const [matrix, setMatrix] = useState<Matrix | null>(null);
  const [refusal, setRefusal] = useState<string | null>(null);
  const requestSeq = useRef(0);

  const handleRun = useCallback(async () => {
    if (!horizonValid) return;
    const seq = ++requestSeq.current;
    setRunning(true);
    setMatrix(null);
    setRefusal(null);
    try {
      const response = await runSignificanceMatrix(jobId, { group: group || null, h: horizon, loss });
      if (seq === requestSeq.current) setMatrix(response);
    } catch (err) {
      if (seq === requestSeq.current) {
        setRefusal(err instanceof Error ? err.message : 'The pairs could not be tested.');
      }
    } finally {
      if (seq === requestSeq.current) setRunning(false);
    }
  }, [jobId, group, horizon, horizonValid, loss]);

  const tested = matrix ? testedPairs(matrix.pairs) : [];
  const refused = matrix ? refusedPairs(matrix.pairs) : [];

  return (
    <section
      aria-label="All pairs"
      data-testid="significance-matrix-section"
      className="space-y-3 pt-4 border-t border-[var(--border-primary)]"
    >
      <div>
        <h4 className="text-sm font-semibold text-[var(--text-primary)]">All pairs</h4>
        <p className="text-sm text-[var(--text-muted)]">
          Tests every pair of models with the group, horizon and loss chosen above. Testing many
          pairs makes a chance finding more likely, so each p-value is Holm-adjusted for the number
          of pairs tested.
        </p>
      </div>

      <Button
        variant="secondary"
        size="sm"
        className="max-sm:min-h-11"
        onClick={handleRun}
        disabled={running || !horizonValid}
      >
        {running ? (
          <>
            <Loader2 className="w-4 h-4 mr-2 animate-spin" />
            Testing all pairs...
          </>
        ) : (
          'Test all pairs'
        )}
      </Button>

      {refusal && (
        <div
          role="alert"
          data-testid="significance-matrix-refusal"
          className="flex items-start gap-2 px-4 py-3 rounded-lg bg-amber-500/10 border border-amber-500/30"
        >
          <AlertCircle className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
          <span className="text-sm text-[var(--text-primary)] break-words min-w-0">
            No result: {refusal}
          </span>
        </div>
      )}

      {matrix && (
        <div data-testid="significance-matrix" aria-live="polite" className="space-y-3">
          <p className="text-sm text-[var(--text-primary)]" data-testid="significance-matrix-summary">
            {matrix.n_tested === 0
              ? 'No pair could be tested.'
              : `${tested.filter((p) => p.significant).length} of ${matrix.n_tested} tested ${matrix.n_tested === 1 ? 'pair differs' : 'pairs differ'} significantly at 5% after the Holm adjustment.`}
            {matrix.n_refused > 0 &&
              ` ${matrix.n_refused} ${matrix.n_refused === 1 ? 'pair has' : 'pairs have'} no result; the ${matrix.n_refused === 1 ? 'reason is' : 'reasons are'} listed below.`}
          </p>

          <div className="overflow-x-auto rounded-lg border border-[var(--border-primary)]">
            <table className="w-full text-sm" data-testid="significance-matrix-table">
              <caption className="sr-only">
                Holm-adjusted p-value of each pair of models. Models are numbered in the first
                column.
              </caption>
              <thead>
                <tr className="text-xs text-[var(--text-muted)]">
                  <th scope="col" className="px-3 py-2 text-left font-medium">
                    Model
                  </th>
                  {matrix.models.map((model, index) => (
                    <th
                      key={model}
                      scope="col"
                      title={model}
                      aria-label={`Model ${index + 1}: ${model}`}
                      className="px-3 py-2 text-right font-medium"
                    >
                      {index + 1}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.models.map((rowModel, rowIndex) => (
                  <tr key={rowModel} className="border-t border-[var(--border-primary)]">
                    <th
                      scope="row"
                      className="px-3 py-2 text-left font-normal text-[var(--text-primary)] break-words min-w-40"
                    >
                      <span className="text-[var(--text-muted)]">{rowIndex + 1}.</span> {rowModel}
                    </th>
                    {matrix.models.map((colModel) => {
                      const pair = rowModel === colModel ? undefined : pairOf(matrix.pairs, rowModel, colModel);
                      if (!pair) {
                        return (
                          <td
                            key={colModel}
                            aria-label="Same model"
                            className="px-3 py-2 text-right text-[var(--text-muted)]"
                          >
                            —
                          </td>
                        );
                      }
                      if (pair.status === 'refused') {
                        return (
                          <td
                            key={colModel}
                            data-testid="significance-matrix-cell"
                            data-status="refused"
                            title={pair.reason}
                            className="px-3 py-2 text-right text-xs text-[var(--text-muted)] whitespace-nowrap"
                          >
                            No result
                          </td>
                        );
                      }
                      return (
                        <td
                          key={colModel}
                          data-testid="significance-matrix-cell"
                          data-status="tested"
                          data-significant={pair.significant ? 'true' : 'false'}
                          className={
                            pair.significant
                              ? 'px-3 py-2 text-right font-mono font-semibold text-[var(--accent-text)] whitespace-nowrap'
                              : 'px-3 py-2 text-right font-mono text-[var(--text-primary)] whitespace-nowrap'
                          }
                        >
                          {formatP(pair.p_adjusted)}
                          {pair.significant && <span className="sr-only"> (significant)</span>}
                          {pair.significant && <span aria-hidden="true"> *</span>}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-[var(--text-muted)]">
            Each cell is the Holm-adjusted p-value of that pair, adjusted over the{' '}
            {matrix.n_tested} {matrix.n_tested === 1 ? 'pair' : 'pairs'} tested at h = {matrix.h}
            {matrix.group ? ` in group ${matrix.group}` : ''}. A value marked * is below 0.05. A
            pair with no result is not counted in the adjustment.
          </p>

          {tested.length > 0 && (
            <div className="overflow-x-auto rounded-lg border border-[var(--border-primary)]">
              <table className="w-full text-sm" data-testid="significance-matrix-pairs">
                <caption className="sr-only">Each tested pair, with its unadjusted and adjusted p-value.</caption>
                <thead>
                  <tr className="text-xs text-[var(--text-muted)]">
                    <th scope="col" className="px-3 py-2 text-left font-medium">Pair</th>
                    <th scope="col" className="px-3 py-2 text-right font-medium">DM statistic</th>
                    <th scope="col" className="px-3 py-2 text-right font-medium">p-value</th>
                    <th scope="col" className="px-3 py-2 text-right font-medium">Holm-adjusted p</th>
                    <th scope="col" className="px-3 py-2 text-left font-medium">Lower loss</th>
                  </tr>
                </thead>
                <tbody>
                  {tested.map((pair) => (
                      <tr
                        key={`${pair.model_a}|${pair.model_b}`}
                        data-testid="significance-matrix-pair-row"
                        className="border-t border-[var(--border-primary)]"
                      >
                        <td className="px-3 py-2 text-[var(--text-primary)] break-words min-w-40">
                          {pair.model_a} vs {pair.model_b}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-[var(--text-primary)]">
                          {formatStatistic(pair.statistic)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-[var(--text-primary)]">
                          {formatP(pair.p_value)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-[var(--text-primary)]">
                          {formatP(pair.p_adjusted)}
                        </td>
                        <td className="px-3 py-2 text-[var(--text-primary)] break-words">
                          {pair.lower_loss_model ?? 'Neither'}
                        </td>
                      </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {refused.length > 0 && (
            <ul className="space-y-1 text-sm" data-testid="significance-matrix-refused">
              {refused.map((pair) => (
                  <li
                    key={`${pair.model_a}|${pair.model_b}`}
                    className="text-[var(--text-primary)] break-words"
                  >
                    <span className="font-medium">
                      No result for {pair.model_a} vs {pair.model_b}:
                    </span>{' '}
                    {pair.reason}
                  </li>
              ))}
            </ul>
          )}

          {tested.some((p) => p.overlap_note) && (
            <p className="text-xs text-amber-500" role="note" data-testid="significance-matrix-overlap">
              At least one model forecasts the whole test window from the end of training, so its
              errors overlap and the p-values of its pairs may be too small at this h. A larger h
              gives a more conservative test.
            </p>
          )}
        </div>
      )}
    </section>
  );
}
