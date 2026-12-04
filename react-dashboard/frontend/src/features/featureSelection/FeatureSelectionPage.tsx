/**
 * Feature Selection page: standalone dataset picker, EDA, method catalogue,
 * run, results, consensus and export. Every number shown comes from a real
 * py_recipes step run on the backend.
 */

import { useEffect, useRef, useState } from 'react';
import { ApiError } from '../../api/client';
import {
  cancelFeatureSelectionRun,
  getFeatureSelectionEda,
  isPerGroupResult,
  runFeatureSelection,
} from '../../api/featureSelection';
import { ConsensusPanel } from './ConsensusPanel';
import { DatasetPicker } from './DatasetPicker';
import { EdaPanel } from './EdaPanel';
import { ExportBar } from './ExportBar';
import { MethodPicker } from './MethodPicker';
import { AcrossGroupsPanel, GroupViewPicker } from './PerGroupResults';
import { ResultsTable } from './ResultsTable';
import { useFeatureSelectionStore } from './featureSelectionStore';
import {
  MAX_METHODS,
  MAX_STABILITY_FOLDS,
  N_JOBS_CHOICES,
  buildRunRequest,
  candidateColumns,
  changedRunSettings,
  eligibleGroups,
  newRunId,
  perGroupTaskCount,
  runSettingsKey,
  validateRunInput,
} from './helpers';
import { runTimeText } from './persistence';
import { useRunProgress } from './useRunProgress';

/** Stability folds the select offers: 0 (off), then 2 to MAX_STABILITY_FOLDS. */
const FOLD_CHOICES = [0, ...Array.from({ length: MAX_STABILITY_FOLDS - 1 }, (_, i) => i + 2)];

const CARD_CLASS =
  'rounded-xl border border-[var(--border-primary)] bg-[var(--bg-secondary)] p-5 shadow-sm';

const FIELD_CLASS =
  'shell-hit rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2 py-1 text-xs text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)]';

/** A select takes the width of its longest option, and at least the number field's. */
const SELECT_CLASS = `${FIELD_CLASS} min-w-28`;

/** Catalogue rows grow to 44pt on a finger. A mouse keeps the compact row. */
const METHOD_ROW_COARSE =
  '[@media(pointer:coarse)]:[&_[data-method-row]]:min-h-[var(--hit-min)] [@media(pointer:coarse)]:[&_[data-method-row]]:items-center [@media(pointer:coarse)]:[&_[data-method-row]>input[type=checkbox]]:h-11 [@media(pointer:coarse)]:[&_[data-method-row]>input[type=checkbox]]:w-11';

function errorText(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return 'Request failed';
}

/** Monotonic id of the latest run launched from this page (stale-response guard). */
let runToken = 0;

export default function FeatureSelectionPage() {
  const fileId = useFeatureSelectionStore((s) => s.fileId);
  const outcome = useFeatureSelectionStore((s) => s.outcome);
  const dateColumn = useFeatureSelectionStore((s) => s.dateColumn);
  const groupColumn = useFeatureSelectionStore((s) => s.groupColumn);
  const nJobs = useFeatureSelectionStore((s) => s.nJobs);
  const stabilityFolds = useFeatureSelectionStore((s) => s.stabilityFolds);
  const steps = useFeatureSelectionStore((s) => s.steps);
  const selectedMethods = useFeatureSelectionStore((s) => s.selectedMethods);
  const paramErrors = useFeatureSelectionStore((s) => s.paramErrors);
  const eda = useFeatureSelectionStore((s) => s.eda);
  const running = useFeatureSelectionStore((s) => s.running);
  const cancelling = useFeatureSelectionStore((s) => s.cancelling);
  const setCancelling = useFeatureSelectionStore((s) => s.setCancelling);
  const [cancelError, setCancelError] = useState<string | null>(null);
  const runResult = useFeatureSelectionStore((s) => s.runResult);
  const perGroup = useFeatureSelectionStore((s) => s.perGroup);
  const viewGroup = useFeatureSelectionStore((s) => s.viewGroup);
  const minGroupRows = useFeatureSelectionStore((s) => s.minGroupRows);
  const selectedGroups = useFeatureSelectionStore((s) => s.selectedGroups);
  const groupCounts = useFeatureSelectionStore((s) => s.groupCounts);
  const maxTasks = useFeatureSelectionStore((s) => s.maxTasks);
  const setEda = useFeatureSelectionStore((s) => s.setEda);
  const setEdaLoading = useFeatureSelectionStore((s) => s.setEdaLoading);
  const setEdaError = useFeatureSelectionStore((s) => s.setEdaError);
  const setNJobs = useFeatureSelectionStore((s) => s.setNJobs);
  const setStabilityFolds = useFeatureSelectionStore((s) => s.setStabilityFolds);
  const startRun = useFeatureSelectionStore((s) => s.startRun);
  const finishRun = useFeatureSelectionStore((s) => s.finishRun);
  const failRun = useFeatureSelectionStore((s) => s.failRun);
  const abandonRun = useFeatureSelectionStore((s) => s.abandonRun);
  const runSettings = useFeatureSelectionStore((s) => s.runSettings);
  const runRestored = useFeatureSelectionStore((s) => s.runRestored);
  const runFinishedAt = useFeatureSelectionStore((s) => s.runFinishedAt);
  const forgetFile = useFeatureSelectionStore((s) => s.forgetFile);
  const resultsRef = useRef<HTMLElement | null>(null);

  // While a run is in flight, ask the server how far it is.
  useRunProgress();

  // Profile the dataset whenever the file or the group column changes.
  useEffect(() => {
    if (!fileId) return;
    let cancelled = false;
    setEdaLoading(true);
    getFeatureSelectionEda(fileId, { groupColumn, outcome, dateColumn })
      .then((result) => {
        if (!cancelled) setEda(result);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        // The file is gone: its saved settings and saved run go with it.
        if (err instanceof ApiError && err.status === 404) forgetFile(fileId);
        setEdaError(errorText(err));
      });
    return () => {
      cancelled = true;
    };
  }, [fileId, groupColumn, outcome, dateColumn, setEda, setEdaLoading, setEdaError, forgetFile]);

  const candidates = candidateColumns(eda, outcome, groupColumn);
  const runInput = {
    fileId,
    outcome,
    dateColumn,
    groupColumn,
    methods: selectedMethods,
    nJobs,
    stabilityFolds,
    steps,
    paramErrors,
    perGroup,
    minGroupRows,
    selectedGroups,
    groupCounts,
    maxTasks,
    candidateCount: eda ? candidates.length : null,
  };
  const runErrors = validateRunInput(runInput);
  // Settings that changed since the run on screen (methods, folds, per-group
  // rows and groups); the dataset and roles clear the result instead.
  const changedSettings =
    runResult && fileId && outcome ? changedRunSettings(runSettings, buildRunRequest(runInput)) : [];
  const nGroupsToRun =
    perGroup && groupCounts ? eligibleGroups(groupCounts, selectedGroups, minGroupRows).length : null;
  const taskCount =
    nGroupsToRun === null ? null : perGroupTaskCount(selectedMethods.length, nGroupsToRun, stabilityFolds);
  const canRun = runErrors.length === 0 && !running;

  const handleRun = async () => {
    if (runErrors.length > 0) return;
    const runId = newRunId();
    const request = { ...buildRunRequest(runInput), run_id: runId };
    const token = ++runToken;
    setCancelError(null);
    startRun(runId, runSettingsKey(request));
    // A run is only applied if no newer run started and the dataset / outcome /
    // date / group selection it was launched with is still the current one.
    const isCurrent = () => {
      const s = useFeatureSelectionStore.getState();
      return (
        token === runToken &&
        s.fileId === request.file_id &&
        s.outcome === request.outcome &&
        (s.dateColumn || null) === (request.date_column || null) &&
        (s.groupColumn || null) === (request.group_column || null) &&
        s.perGroup === !!request.per_group
      );
    };
    try {
      const result = await runFeatureSelection(request);
      if (isCurrent()) {
        finishRun(result);
        showResults();
      } else if (token === runToken) {
        // The roles changed while this, the latest run, was in flight: its
        // result no longer answers the page, but the run is over.
        abandonRun();
      }
    } catch (err) {
      if (isCurrent()) failRun(errorText(err));
      else if (token === runToken) abandonRun();
    }
  };

  // Bring the Results heading into view when a run finishes below the fold.
  const showResults = () => {
    const el = resultsRef.current;
    if (!el || typeof el.getBoundingClientRect !== 'function' || typeof el.scrollIntoView !== 'function') return;
    if (el.getBoundingClientRect().top < window.innerHeight * 0.8) return;
    const reduced =
      typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    el.scrollIntoView({ block: 'start', behavior: reduced ? 'auto' : 'smooth' });
  };

  const handleCancel = async () => {
    const { runId } = useFeatureSelectionStore.getState();
    if (!runId) return;
    setCancelError(null);
    setCancelling(true);
    try {
      await cancelFeatureSelectionRun(runId);
    } catch (err) {
      // Only report the failure if that same run is still in flight.
      const s = useFeatureSelectionStore.getState();
      if (s.running && s.runId === runId) {
        setCancelling(false);
        setCancelError(`Could not cancel the run: ${errorText(err)}`);
      }
    }
  };

  return (
    <div className="fs-touch space-y-6" data-testid="feature-selection-page">
      <header className="space-y-1">
        {/* Both shells already title the page; the heading stays for screen
            readers and as the page's landmark name, without a third title. */}
        <h2 className="sr-only">Feature selection</h2>
        <p className="text-sm text-[var(--text-muted)]">
          Run catalogue feature-selection steps on a dataset, compare which columns each method keeps,
          and export the result. Each method runs in its own process on every row, several methods at
          a time.
        </p>
      </header>

      <div className="ipad-portrait-stack grid grid-cols-1 gap-6 landscape:min-[1024px]:grid-cols-[320px_minmax(0,1fr)] landscape:min-[1024px]:items-start">
        <aside className={`${CARD_CLASS} ipad-portrait-full h-fit space-y-6 landscape:min-[1024px]:sticky landscape:min-[1024px]:top-[var(--chrome-header)]`}>
          <DatasetPicker />
        </aside>

        <div className="min-w-0 space-y-6">
          <section className={CARD_CLASS}>
            <h2 className="mb-4 text-base font-semibold text-[var(--text-primary)]">Exploratory data</h2>
            <EdaPanel />
          </section>

          <section className={`${CARD_CLASS} ${METHOD_ROW_COARSE}`}>
            <div className="mb-4 flex items-center justify-between gap-3">
              <h2 className="text-base font-semibold text-[var(--text-primary)]">Methods</h2>
            </div>
            <MethodPicker />
          </section>

          <section className={`${CARD_CLASS} space-y-4`}>
            <div className="flex flex-wrap items-end gap-4">
              <div className="space-y-1">
                <label htmlFor="fs-n-jobs" className="block text-xs uppercase tracking-wide text-[var(--text-muted)]">
                  Parallel workers
                </label>
                <select
                  id="fs-n-jobs"
                  value={nJobs}
                  onChange={(e) => setNJobs(Number(e.target.value))}
                  className={SELECT_CLASS}
                >
                  {N_JOBS_CHOICES.map((choice) => (
                    <option key={choice.value} value={choice.value}>
                      {choice.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="space-y-1">
                <label
                  htmlFor="fs-stability-folds"
                  className="block text-xs uppercase tracking-wide text-[var(--text-muted)]"
                >
                  Stability folds
                </label>
                <select
                  id="fs-stability-folds"
                  value={stabilityFolds}
                  onChange={(e) => setStabilityFolds(Number(e.target.value))}
                  className={SELECT_CLASS}
                >
                  {FOLD_CHOICES.map((n) => (
                    <option key={n} value={n}>
                      {n === 0 ? 'Off' : `${n} folds`}
                    </option>
                  ))}
                </select>
              </div>
              <button
                type="button"
                onClick={handleRun}
                data-testid="fs-run"
                disabled={!canRun}
                className="shell-hit rounded-md bg-[var(--primary)] px-4 py-2 text-sm font-semibold text-[var(--on-primary)] hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {running ? 'Running...' : `Run ${selectedMethods.length} method${selectedMethods.length === 1 ? '' : 's'}`}
              </button>
              {running && (
                <button
                  type="button"
                  onClick={handleCancel}
                  data-testid="fs-cancel"
                  aria-label="Cancel the running feature selection"
                  disabled={cancelling}
                  className="shell-hit rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-4 py-2 text-sm font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)] disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {cancelling ? 'Cancelling...' : 'Cancel'}
                </button>
              )}
              <span className="text-xs text-[var(--text-muted)]">
                {candidates.length} candidate column{candidates.length === 1 ? '' : 's'} · max {MAX_METHODS} methods
              </span>
            </div>
            {perGroup && taskCount !== null && (
              <p data-testid="fs-task-count" className="text-xs text-[var(--text-secondary)]">
                Per group: {taskCount} task{taskCount === 1 ? '' : 's'} ({selectedMethods.length} method
                {selectedMethods.length === 1 ? '' : 's'} × {nGroupsToRun} group{nGroupsToRun === 1 ? '' : 's'} × (1 +{' '}
                {stabilityFolds >= 2 ? stabilityFolds : 0} folds)), each in its own process.
                {maxTasks ? ` Server limit: ${maxTasks.toLocaleString()} tasks per run.` : ''}
              </p>
            )}
            {running && cancelError && (
              <p role="alert" className="text-xs text-[var(--destructive-text)]">
                {cancelError}
              </p>
            )}
            {!running && runErrors.length > 0 && (
              <ul role="status" data-testid="fs-run-blocked" className="space-y-1 text-xs text-[var(--warning-text)]">
                {runErrors.map((e) => (
                  <li key={e}>{e}</li>
                ))}
              </ul>
            )}
          </section>

          <section ref={resultsRef} className={`${CARD_CLASS} scroll-mt-[var(--chrome-header)]`}>
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-base font-semibold text-[var(--text-primary)]">Results</h2>
              <ExportBar />
            </div>
            {runResult && runRestored && runFinishedAt !== null && !running && (
              <p
                role="status"
                data-testid="fs-restored-run"
                className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-md border border-[var(--border-primary)] p-3 text-xs text-[var(--text-secondary)]"
              >
                <span>
                  Restored result from {runTimeText(runFinishedAt)}. It was kept from before this page was
                  reloaded and has not been run again.
                </span>
                <button
                  type="button"
                  onClick={handleRun}
                  disabled={!canRun}
                  data-testid="fs-rerun"
                  className="shell-btn-sm rounded-md border border-[var(--border-primary)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Run again
                </button>
              </p>
            )}
            {changedSettings.length > 0 && !running && (
              <p
                role="status"
                data-testid="fs-settings-changed"
                className="mb-3 rounded-md border border-[var(--warning)] p-3 text-xs text-[var(--warning-text)]"
              >
                Settings changed since this run ({changedSettings.join(', ')}). The results, exports and
                Apply below are from the earlier settings; run again to update them.
              </p>
            )}
            <GroupViewPicker />
            <ResultsTable />
          </section>

          {runResult && (
            <section className={CARD_CLASS}>
              <h2 className="mb-4 text-base font-semibold text-[var(--text-primary)]">
                {isPerGroupResult(runResult) ? `Consensus in group ${viewGroup ?? runResult.groups[0]?.group ?? ''}` : 'Consensus'}
              </h2>
              <ConsensusPanel />
            </section>
          )}

          {runResult && isPerGroupResult(runResult) && (
            <section className={CARD_CLASS}>
              <h2 className="mb-4 text-base font-semibold text-[var(--text-primary)]">Across groups</h2>
              <AcrossGroupsPanel />
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
