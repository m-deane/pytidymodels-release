/**
 * SignificancePanel - is one model significantly more accurate than another?
 *
 * Runs the Diebold-Mariano test (GET /results/{job}/diebold-mariano) on the
 * two chosen models' test-split predictions, within one group on a grouped
 * run. Every number shown comes from that response; a test the backend
 * refuses is shown as its message, never as a number. The parent keys the
 * panel by job id, so another run starts from a fresh panel. Below the pair
 * picker, SignificanceMatrix tests every pair with Holm-adjusted p-values.
 */

import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { AlertCircle, Loader2, Scale } from 'lucide-react';
import { Button } from '../../../components/ui/Button';
import { Input } from '../../../components/ui/Input';
import { Select } from '../../../components/ui/Select';
import {
  getSignificanceOptions,
  runSignificanceTest,
  type SignificanceLoss,
  type SignificanceOptions,
  type SignificanceResult,
} from '../../../api/significance';
import { CollapsiblePanel } from './CollapsiblePanel';
import { SignificanceMatrix } from './SignificanceMatrix';
import { defaultHorizon, formatP, horizonHint } from './significanceHelpers';

const LOSS_OPTIONS: { value: SignificanceLoss; label: string }[] = [
  { value: 'squared', label: 'Squared error' },
  { value: 'absolute', label: 'Absolute error' },
];

const LOSS_NAMES: Record<SignificanceLoss, string> = {
  squared: 'Mean squared error',
  absolute: 'Mean absolute error',
};

function formatNumber(value: number, digits = 4): string {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs !== 0 && (abs >= 1e6 || abs < 1e-4)) return value.toExponential(3);
  return value.toFixed(digits);
}

interface SignificancePanelProps {
  jobId: string;
}

export function SignificancePanel({ jobId }: SignificancePanelProps) {
  const [options, setOptions] = useState<SignificanceOptions | null>(null);
  const [optionsError, setOptionsError] = useState<string | null>(null);
  const [modelA, setModelA] = useState('');
  const [modelB, setModelB] = useState('');
  const [group, setGroup] = useState('');
  // null: follow the default for the chosen pair; a string: what the user typed.
  const [horizonText, setHorizonText] = useState<string | null>(null);
  const [loss, setLoss] = useState<SignificanceLoss>('squared');
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<SignificanceResult | null>(null);
  const [refusal, setRefusal] = useState<string | null>(null);
  const requestSeq = useRef(0);
  const hintId = useId();

  useEffect(() => {
    let cancelled = false;
    getSignificanceOptions(jobId)
      .then((loaded) => {
        if (cancelled) return;
        setOptions(loaded);
        setModelA(loaded.models[0]?.model_id ?? '');
        setModelB(loaded.models[1]?.model_id ?? '');
        setGroup(loaded.groups[0] ?? '');
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setOptionsError(err instanceof Error ? err.message : 'Could not load the models of this run.');
      });
    return () => {
      cancelled = true;
    };
  }, [jobId]);

  const models = useMemo(() => options?.models ?? [], [options]);
  const optionA = models.find((m) => m.model_id === modelA);
  const optionB = models.find((m) => m.model_id === modelB);
  const fallbackHorizon = defaultHorizon(optionA, optionB, group);
  const horizonValue = horizonText ?? String(fallbackHorizon);
  const horizon = Number(horizonValue);
  const horizonValid = Number.isInteger(horizon) && horizon >= 1;
  const sameModel = modelA !== '' && modelA === modelB;

  /** A changed input makes the shown result stale, so it is cleared. */
  const clearOutcome = useCallback(() => {
    requestSeq.current += 1;
    setRunning(false);
    setResult(null);
    setRefusal(null);
  }, []);

  const changePair = useCallback(
    (setter: (value: string) => void) => (value: string) => {
      setter(value);
      setHorizonText(null);
      clearOutcome();
    },
    [clearOutcome],
  );

  const handleRun = useCallback(async () => {
    if (!horizonValid || sameModel || !modelA || !modelB) return;
    const seq = ++requestSeq.current;
    setRunning(true);
    setResult(null);
    setRefusal(null);
    try {
      const response = await runSignificanceTest(jobId, {
        modelA,
        modelB,
        group: group || null,
        h: horizon,
        loss,
      });
      if (seq === requestSeq.current) setResult(response);
    } catch (err) {
      if (seq === requestSeq.current) {
        setRefusal(err instanceof Error ? err.message : 'The significance test could not be run.');
      }
    } finally {
      if (seq === requestSeq.current) setRunning(false);
    }
  }, [jobId, modelA, modelB, group, horizon, horizonValid, loss, sameModel]);

  const modelOptions = models.map((m) => ({ value: m.model_id, label: m.model_id }));

  let body: React.ReactNode;
  if (optionsError) {
    body = (
      <div
        role="alert"
        className="flex items-start gap-2 px-4 py-3 rounded-lg bg-red-500/10 border border-red-500/30"
      >
        <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
        <span className="text-sm text-red-400">
          Could not load the models of this run: {optionsError}
        </span>
      </div>
    );
  } else if (!options) {
    body = (
      <div role="status" className="flex items-center gap-2 text-sm text-[var(--text-muted)]">
        <Loader2 className="w-4 h-4 animate-spin" />
        Loading the models of this run...
      </div>
    );
  } else if (models.length < 2) {
    body = (
      <p className="text-sm text-[var(--text-muted)]" data-testid="significance-empty">
        A significance test compares two models on the test split, and this run has{' '}
        {models.length === 0 ? 'no model' : 'one model'} with test predictions. Add a second model
        in the builder, keep a test split, and run the workflow again.
      </p>
    );
  } else {
    body = (
      <div className="space-y-4">
        <p className="text-sm text-[var(--text-muted)]">
          Diebold-Mariano test of equal accuracy on the test split: is the gap between two models
          larger than chance would give? Two-sided, with the Harvey-Leybourne-Newbold small-sample
          correction.
          {options.groups.length > 0 && ' Each group is tested on its own; groups are never pooled.'}
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 items-start">
          <Select
            label="Model A"
            id={`${hintId}-model-a`}
            value={modelA}
            onChange={changePair(setModelA)}
            options={modelOptions}
          />
          <Select
            label="Model B"
            id={`${hintId}-model-b`}
            value={modelB}
            onChange={changePair(setModelB)}
            options={modelOptions}
          />
          {options.groups.length > 0 && (
            <Select
              label="Group"
              id={`${hintId}-group`}
              value={group}
              onChange={changePair(setGroup)}
              options={options.groups.map((g) => ({ value: g, label: g }))}
            />
          )}
          <Input
            label="Horizon (h)"
            id={`${hintId}-h`}
            type="number"
            inputMode="numeric"
            min={1}
            step={1}
            value={horizonValue}
            aria-describedby={`${hintId}-h-hint`}
            error={horizonValid ? undefined : 'h must be a whole number of 1 or more.'}
            onChange={(e) => {
              setHorizonText(e.target.value);
              clearOutcome();
            }}
          />
          <Select
            label="Loss"
            id={`${hintId}-loss`}
            value={loss}
            onChange={(value) => {
              setLoss(value as SignificanceLoss);
              clearOutcome();
            }}
            options={LOSS_OPTIONS}
          />
        </div>

        <p id={`${hintId}-h-hint`} className="text-xs text-[var(--text-muted)]">
          {horizonHint(optionA, optionB, group)}
        </p>

        <div className="flex flex-wrap items-center gap-3">
          <Button
            variant="primary"
            size="sm"
            onClick={handleRun}
            disabled={running || sameModel || !horizonValid}
          >
            {running ? (
              <>
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                Running...
              </>
            ) : (
              'Run test'
            )}
          </Button>
          {sameModel && (
            <span className="text-sm text-[var(--text-muted)]">
              Choose two different models to compare.
            </span>
          )}
        </div>

        {refusal && (
          <div
            role="alert"
            data-testid="significance-refusal"
            className="flex items-start gap-2 px-4 py-3 rounded-lg bg-amber-500/10 border border-amber-500/30"
          >
            <AlertCircle className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
            <span className="text-sm text-[var(--text-primary)] break-words min-w-0">
              No result: {refusal}
            </span>
          </div>
        )}

        {result && (
          <div
            data-testid="significance-result"
            aria-live="polite"
            className="rounded-lg border border-[var(--border-primary)] p-4 space-y-3"
          >
            <p
              data-testid="significance-reading"
              className="text-sm font-medium text-[var(--text-primary)] break-words"
            >
              {result.reading}
            </p>
            <dl className="grid grid-cols-2 lg:grid-cols-4 gap-x-4 gap-y-3 text-sm">
              <div>
                <dt className="text-xs text-[var(--text-muted)]">DM statistic</dt>
                <dd
                  data-testid="significance-statistic"
                  className="font-mono text-[var(--text-primary)]"
                >
                  {formatNumber(result.statistic)}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-[var(--text-muted)]">p-value</dt>
                <dd data-testid="significance-p-value" className="font-mono text-[var(--text-primary)]">
                  {formatP(result.p_value)}
                </dd>
              </div>
              <div className="min-w-0">
                <dt className="text-xs text-[var(--text-muted)]">Lower loss</dt>
                <dd
                  data-testid="significance-lower-loss"
                  className="text-[var(--text-primary)] break-words"
                >
                  {result.lower_loss_model ?? 'Neither (equal mean loss)'}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-[var(--text-muted)]">Predictions used</dt>
                <dd data-testid="significance-n" className="font-mono text-[var(--text-primary)]">
                  {result.n}
                </dd>
              </div>
              <div className="min-w-0">
                <dt className="text-xs text-[var(--text-muted)] break-words">
                  {LOSS_NAMES[result.loss]}, {result.model_a}
                </dt>
                <dd className="font-mono text-[var(--text-primary)]">
                  {formatNumber(result.mean_loss_a)}
                </dd>
              </div>
              <div className="min-w-0">
                <dt className="text-xs text-[var(--text-muted)] break-words">
                  {LOSS_NAMES[result.loss]}, {result.model_b}
                </dt>
                <dd className="font-mono text-[var(--text-primary)]">
                  {formatNumber(result.mean_loss_b)}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-[var(--text-muted)]">Horizon (h)</dt>
                <dd className="font-mono text-[var(--text-primary)]">{result.h}</dd>
              </div>
              {result.group && (
                <div className="min-w-0">
                  <dt className="text-xs text-[var(--text-muted)]">Group</dt>
                  <dd className="text-[var(--text-primary)] break-words">{result.group}</dd>
                </div>
              )}
            </dl>
            <p className="text-xs text-[var(--text-muted)]">
              A negative statistic means {result.model_a} has the lower loss. Test rows are paired
              by {result.paired_on}. This is one holdout window from one forecast origin, so the
              verdict can change with h and with the split.
            </p>
            {result.overlap_note && (
              <p className="text-xs text-amber-500" role="note" data-testid="significance-overlap-note">
                {result.overlap_note}
              </p>
            )}
          </div>
        )}

        <SignificanceMatrix
          key={`${group}|${horizonValue}|${loss}`}
          jobId={jobId}
          group={group}
          horizon={horizon}
          horizonValid={horizonValid}
          loss={loss}
        />
      </div>
    );
  }

  return (
    <div data-testid="significance-panel">
      <CollapsiblePanel title="Pairwise Significance" icon={<Scale className="w-5 h-5" />}>
        {body}
      </CollapsiblePanel>
    </div>
  );
}
