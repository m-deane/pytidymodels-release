import { useMemo, useEffect, useRef } from 'react';


import { type RunLedgerLevel } from '../../../components/ui/RunLedger';

import { toast, useToastStore } from '../../../components/ui/toastStore';

import { useWorkflowStore, type RecipeConfig, type ModelConfig, type TimeSeriesSplitConfig } from '../../../store/workflowStore';

import { logger } from '../../../utils/logger';
import { useResultsStore } from '../../../store/resultsStore';


import { computeCvPreflight, extractColumnDates } from '../../../utils/cvPreflight';
import { executeWorkflow, WORKFLOW_CANCELLED_MESSAGE } from '../../../services/workflowExecutionService';
import { apiClient } from '../../../services/apiClient';
import { IncompleteOutputsError } from '../../../api/jobOutputs';
import { notifyRunNotLoaded } from '../../../services/runResultNotice';

import { useOnboardingStore } from '../../../store/onboardingStore';

import { validateFormula, checkModelCompatibility, estimateExecutionTime, hasDateTypedColumn, resolveEffectiveWorkers } from '../../../utils/formulaValidation';
import { getVariableShortlistById } from '../templateStore';

import { formatShortlistLabel, stampFromRecipes } from '../variableShortlist';
import { scrollMainToSection } from './sections';
import { perGroupNote } from '../../../utils/fitEstimate';
import { modelsTrainedLabel, runFailures, runIssuesToastMessage } from './runFailures';

export interface ValidationResult {
  isValid: boolean;
  errors: string[];
  warnings: string[];
}

// Validate workflow configuration before execution (I8 enhanced)
export function validateWorkflowConfig(
  dataConfig: { selectedFileId: string | null; outcomeColumn: string | null; dateColumn?: string | null },
  models: ModelConfig[],
  recipes: RecipeConfig[],
  selectedFile: { parsedData?: { data?: unknown[]; columnInfo?: Array<{ name: string; dtype?: string }> }; rows?: number } | undefined,
  timeSeriesSplitConfig?: TimeSeriesSplitConfig,
  tuningMethod?: string,
  fitMode?: 'standard' | 'nested' | 'global',
  groupColumn?: string | null,
  minGroupSize?: number,
): ValidationResult {
  const errors: string[] = [];
  const warnings: string[] = [];

  // Check data file
  if (!dataConfig.selectedFileId || !selectedFile) {
    errors.push('No data file selected');
  } else if (!selectedFile.parsedData?.data?.length) {
    errors.push('Selected file has no data');
  }

  // Check outcome column
  if (!dataConfig.outcomeColumn) {
    errors.push('No outcome column specified');
  }

  // Check models
  const enabledModels = models.filter(m => m.enabled);
  if (enabledModels.length === 0) {
    errors.push('No models enabled');
  } else {
    for (const model of enabledModels) {
      if (!model.type) {
        errors.push(`Model "${model.name}" is missing model type`);
      }
      if (!model.engine) {
        errors.push(`Model "${model.name}" is missing engine`);
      }
    }
  }

  // Check recipes
  if (recipes.length === 0) {
    warnings.push('No recipes configured - using default preprocessing');
  } else {
    for (const recipe of recipes) {
      // F-24: an empty formula or a formula missing the '~' separator is
      // rejected by the backend at run time, so block Start here — promoted
      // from warnings to errors to match the REQUIRED-rail "Valid formula"
      // predicate (which tests includes('~')).
      if (!recipe.formula || recipe.formula.trim() === '') {
        errors.push(`Recipe "${recipe.name}" has empty formula`);
      } else if (!recipe.formula.includes('~')) {
        errors.push(`Recipe "${recipe.name}" formula is missing '~' separator`);
      }
    }
  }

  // I8: Model compatibility warnings
  const dateColumn = dataConfig.dateColumn || null;
  const compatWarnings = checkModelCompatibility(
    enabledModels,
    dateColumn,
    selectedFile?.rows || null,
    hasDateTypedColumn(selectedFile?.parsedData?.columnInfo),
  );
  for (const cw of compatWarnings) {
    if (cw.type === 'error') {
      errors.push(cw.message);
    } else {
      warnings.push(cw.message);
    }
  }

  // I8: Formula validation against actual columns
  if (selectedFile?.parsedData?.columnInfo && dataConfig.outcomeColumn) {
    const colNames = selectedFile.parsedData.columnInfo.map(c => c.name);
    for (const recipe of recipes) {
      if (recipe.formula) {
        const fv = validateFormula(recipe.formula, colNames, dateColumn);
        for (const err of fv.errors) {
          errors.push(`Recipe "${recipe.name}": ${err}`);
        }
        for (const w of fv.warnings) {
          warnings.push(`Recipe "${recipe.name}": ${w}`);
        }
      }
    }
  }

  // Section C: explicit-date split validation. When the user enables explicit
  // date boundaries, ALL four dates (train start/end, test start/end) are
  // required — the backend's initial_time_split needs the full quartet — and
  // they only apply on a chronological split with a parseable date column.
  // Block the run with a clear message so dates are never silently dropped.
  if (timeSeriesSplitConfig?.useExplicitDates && timeSeriesSplitConfig.splitType === 'time') {
    const explicitDateColumnDates = extractColumnDates(
      selectedFile?.parsedData?.data as Array<Record<string, unknown>> | undefined,
      dateColumn,
    );
    if (!dateColumn || explicitDateColumnDates.length < 2) {
      errors.push(
        'Explicit dates are enabled but no parseable date column is available. ' +
          'Select a parseable date column or turn off explicit dates.',
      );
    } else {
      const missing: string[] = [];
      if (!timeSeriesSplitConfig.trainStartDate) missing.push('train start');
      if (!timeSeriesSplitConfig.trainEndDate) missing.push('train end');
      if (!timeSeriesSplitConfig.testStartDate) missing.push('test start');
      if (!timeSeriesSplitConfig.testEndDate) missing.push('test end');
      if (missing.length > 0) {
        errors.push(
          `Explicit dates are enabled but ${missing.join(', ')} ` +
            `${missing.length === 1 ? 'is' : 'are'} not set. All four boundaries ` +
            `(train start/end, test start/end) are required.`,
        );
      }
    }
  }

  // Section C: walk-forward requested without a usable date column. The backend
  // would silently downgrade to a random k-fold; surface a blocking error so the
  // user knows the requested validation cannot run.
  if (timeSeriesSplitConfig?.cvEnabled) {
    const walkForwardDates = extractColumnDates(
      selectedFile?.parsedData?.data as Array<Record<string, unknown>> | undefined,
      dateColumn,
    );
    if (!dateColumn || walkForwardDates.length < 2) {
      errors.push(
        'Walk-forward validation needs a parseable date column. Select one in the ' +
          'Data tab or switch to a single split.',
      );
    }
  }

  // H6 (ultra review 2026-06-10, 04 U2): pre-flight the time-series CV row
  // requirement against the uploaded dataset BEFORE the run is submitted.
  // Previously "Not enough data to create any splits. Need at least N rows"
  // only surfaced at run time as a clipped failure toast.
  if (timeSeriesSplitConfig?.cvEnabled && selectedFile) {
    const nRows = selectedFile.rows ?? selectedFile.parsedData?.data?.length ?? 0;
    const dates = extractColumnDates(
      selectedFile.parsedData?.data as Array<Record<string, unknown>> | undefined,
      dateColumn,
    );
    const preflight = computeCvPreflight(timeSeriesSplitConfig, nRows, dates);
    if (preflight && !preflight.ok && preflight.message) {
      // Mirror backend should_run_cv_metrics: walk-forward / enabled CV runs
      // even without tunables (ultrareview DASH-CV-PRE). Block when the CV
      // pass would actually execute; otherwise keep as a fix-me warning.
      const hasTunables = enabledModels.some(m => m.params.some(p => p.tune));
      const tuningIsResamples = ['fit_resamples', 'resamples'].includes(
        (tuningMethod || '').toLowerCase(),
      );
      const walkForwardEnabled = timeSeriesSplitConfig?.cvEnabled === true;
      const cvPassWouldRun = hasTunables || tuningIsResamples || walkForwardEnabled;
      if (cvPassWouldRun) {
        errors.push(preflight.message);
      } else {
        warnings.push(preflight.message);
      }
    } else if (preflight?.message) {
      warnings.push(preflight.message);
    }
  }

  if ((fitMode === 'nested' || fitMode === 'global') && !groupColumn) {
    errors.push('Grouping column is required before a nested or global fit');
  }

  const groupStats = (selectedFile?.parsedData as { groupStats?: Record<string, Array<{ count?: number }>> } | undefined)?.groupStats;
  const counts = groupColumn && groupStats ? groupStats[groupColumn] : undefined;
  if (counts && counts.length > 0) {
    const floor = minGroupSize ?? 30;
    const small = counts.filter((row) => typeof row.count === 'number' && row.count < floor);
    if (small.length > 0) {
      warnings.push(
        `${small.length} group(s) in the full-file preview have fewer than ${floor} rows. They may be skipped. This warning is not a failed run.`
      );
    }
  }

  return {
    isValid: errors.length === 0,
    errors,
    warnings,
  };
}

// ============================================
// Run execution — shared hook (#5 sticky Run Bar)
// ============================================
// The whole run CONCERN (orchestration handler + pendingRun auto-start effect +
// the derived figures the run controls show) is centralised here so it has a
// SINGLE owner. The sticky <RunBar> is that owner; the deep <ExecutionSection>
// config only re-derives the read-only display values it needs (pure, no side
// effects). Keeping `handleStart`/`pendingRun` in exactly one component avoids
// double-execution (two effect instances would fire `handleStart` twice).
export function useRunExecution() {
  const {
    executionStatus,
    setExecutionStatus,
    startExecution,
    getTotalWorkflows,
    getEstimatedGridSize,
    getCappedFitInfo,
    dataConfig,
    recipes,
    models,
    modelConfig,
    workflowSetConfig,
    workflowHistory,
    timeSeriesSplitConfig,
    getSelectedFile,
    addWorkflowHistory,
    pendingRun,
    clearPendingRun,
    cancelExecution,
    activeShortlistId,
  } = useWorkflowStore();
  const { addResult } = useResultsStore();
  const { completeMilestone } = useOnboardingStore();

  // E6: the id of the in-flight backend job, captured the instant the run is
  // submitted so the Cancel button can target DELETE /workflow/cancel/{jobId}.
  // A ref (not state) because it is read imperatively by handleCancel and must
  // not trigger a re-render when it lands.
  const jobIdRef = useRef<string | null>(null);

  const shortlistHistoryFields = () => {
    const fromRecipes = stampFromRecipes(recipes);
    if (fromRecipes.shortlistId) return fromRecipes;
    if (!activeShortlistId) return {};
    const sl = getVariableShortlistById(activeShortlistId);
    return sl
      ? { shortlistId: sl.id, shortlistLabel: formatShortlistLabel(sl, { includeCount: false }) }
      : { shortlistId: activeShortlistId };
  };

  const totalWorkflows = getTotalWorkflows();
  const selectedFile = getSelectedFile();
  const enabledModels = models.filter(m => m.enabled);
  const tunableParams = enabledModels.flatMap(m => m.params.filter(p => p.tune));
  const estimatedGridSize = getEstimatedGridSize();
  // F-BL-5/6: post-cap total + raw product so we can show "N of M (capped)".
  const fitInfo = getCappedFitInfo();

  // Validate workflow configuration
  const validation = useMemo(
    () =>
      validateWorkflowConfig(
        dataConfig,
        models,
        recipes,
        selectedFile,
        timeSeriesSplitConfig,
        workflowSetConfig.tuningMethod,
        workflowSetConfig.fitMode,
        dataConfig.groupColumn,
        workflowSetConfig.minGroupSize,
      ),
    [dataConfig, models, recipes, selectedFile, timeSeriesSplitConfig, workflowSetConfig.tuningMethod, workflowSetConfig.fitMode, workflowSetConfig.minGroupSize]
  );

  // I8: Estimate execution time
  const timeEstimate = useMemo(() => {
    const hasTuning = tunableParams.length > 0;
    return estimateExecutionTime(
      selectedFile?.rows || 1000,
      selectedFile?.columns || 10,
      enabledModels.length,
      workflowSetConfig.cvFolds,
      hasTuning,
      tunableParams.length,
      workflowSetConfig.tuningGridSize,
      estimatedGridSize,
      // F-BL-11: divide the estimate by the resolved parallel-worker count.
      workflowSetConfig.parallelWorkers,
    );
  }, [selectedFile, enabledModels.length, workflowSetConfig.cvFolds, tunableParams.length, workflowSetConfig.tuningGridSize, estimatedGridSize, workflowSetConfig.parallelWorkers]);

  // RunLedger inputs: dot-count level derived from fit count + time estimate.
  const ledgerLevel: RunLedgerLevel = useMemo(() => {
    const fits = Number.isFinite(fitInfo?.total) ? fitInfo.total : 0;
    const secs = timeEstimate?.seconds ?? 0;
    if (fits > 2000 || secs > 600) return 'high';
    if (fits > 300 || secs > 120) return 'warn';
    return 'ok';
  }, [fitInfo, timeEstimate]);

  // Optional breakdown line ("recipes × models × folds") for the full ledger.
  const { folds: fitFolds, groups: fitGroups } = fitInfo;
  const ledgerBreakdown = useMemo(() => {
    const r = recipes.length;
    const m = enabledModels.length;
    if (r === 0 || m === 0) return undefined;
    const workers = resolveEffectiveWorkers(workflowSetConfig.parallelWorkers);
    const parts = [`${r} recipe${r !== 1 ? 's' : ''}`, `${m} model${m !== 1 ? 's' : ''}`];
    if (fitFolds > 1) parts.push(`${fitFolds} folds`);
    if (fitGroups > 1) parts.push(`${fitGroups} groups`);
    const base = parts.join(' × ');
    return workers > 1 ? `${base} ÷ ${workers} workers` : base;
  }, [recipes.length, enabledModels.length, fitFolds, fitGroups, workflowSetConfig.parallelWorkers]);

  // "1 per group" beside a nested run's fit count.
  const ledgerNote = perGroupNote(fitInfo.total, fitInfo.groups);

  const resolveRunName = (baseName: string): string => {
    const history = workflowHistory || [];
    const matches = history.filter(
      (h) => h.name === baseName || h.name.startsWith(`${baseName} (#`)
    );
    return matches.length === 0 ? baseName : `${baseName} (#${matches.length + 1})`;
  };

  const handleStart = async () => {
    // Validate before starting
    if (!validation.isValid) {
      toast.error('Cannot start workflow', validation.errors.join('. '));
      return;
    }

    // Show warnings but continue
    if (validation.warnings.length > 0) {
      toast.warning('Workflow warnings', validation.warnings.join('. '));
    }

    // The run's own clock and log. `executionStatus` in this closure is the
    // value from the render in which Start was pressed (before the run began),
    // so the elapsed time and the log are never read from it: the duration
    // comes from this timestamp, and log lines are appended through the store.
    const startedAt = Date.now();
    const { appendExecutionLog } = useWorkflowStore.getState();
    let lastLoggedStep: string | null = null;

    startExecution();
    jobIdRef.current = null;
    toast.info('Workflow started', 'Training models...');

    try {
      // Execute workflow and generate results
      const result = await executeWorkflow(
        {
          dataConfig,
          recipes,
          models,
          modelConfig,
          workflowSetConfig,
          timeSeriesSplitConfig,
          parsedData: selectedFile?.parsedData || null,
          fileName: selectedFile?.name,
        },
        (progress, step) => {
          setExecutionStatus({ progress, currentWorkflow: step });
          // Progress is reported many times per step; log each step once.
          if (step && step !== lastLoggedStep) {
            lastLoggedStep = step;
            appendExecutionLog(`[${new Date().toLocaleTimeString()}] ${step}`);
          }
        },
        // E6: capture the backend job id so Cancel can target it mid-run.
        (jobId) => {
          jobIdRef.current = jobId;
        }
      );

      // Store result in results store
      addResult(result);

      const endTime = new Date();
      const duration = endTime.getTime() - startedAt;

      // Find best model from results
      const holdoutRmse = (row: { test_rmse?: number | null; test_rmse_provenance?: string }) =>
        (row.test_rmse_provenance === 'holdout' || row.test_rmse_provenance === 'recomputed_holdout') &&
        typeof row.test_rmse === 'number' && Number.isFinite(row.test_rmse)
          ? row.test_rmse
          : null;
      const bestModel = result.rankingContract === 'provenance-v1'
        ? result.modelStats.reduce<(typeof result.modelStats)[number] | undefined>((best, current) => {
            const currentMetric = holdoutRmse(current);
            if (currentMetric === null) return best;
            if (!best || holdoutRmse(best) === null || currentMetric < (holdoutRmse(best) as number)) return current;
            return best;
          }, undefined)
        : undefined;

      // Add to workflow history (use backend job ID so hydrateFromHistory can re-fetch)
      addWorkflowHistory({
        id: result.jobId || result.id,
        name: resolveRunName(workflowSetConfig.name || 'Untitled Workflow'),
        timestamp: endTime,
        status: 'completed',
        duration,
        numWorkflows: totalWorkflows,
        numModels: result.modelStats.length || models.filter(m => m.enabled).length,
        recipes: recipes.map(r => r.name),
        models: models.filter(m => m.enabled).map(m => m.name),
        tuningMethod: workflowSetConfig.tuningMethod,
        primaryMetric: workflowSetConfig.primaryMetric,
        bestModel: bestModel?.model,
        bestMetric: bestModel && typeof bestModel.test_rmse === 'number' ? {
          name: 'Holdout RMSE',
          value: bestModel.test_rmse,
        } : undefined,
        workflowErrors: result.workflowErrors,
        ...shortlistHistoryFields(),
      });

      const wfErrors = result.workflowErrors || [];
      const wfWarnings = wfErrors.filter((e) => e.kind === 'warning');
      const failures = runFailures(wfErrors, models);
      setExecutionStatus({
        status: 'completed',
        endTime,
        progress: 100,
        failures,
      });
      appendExecutionLog(
        `[${new Date().toLocaleTimeString()}] Workflow completed with ${result.modelStats.length} model${result.modelStats.length !== 1 ? 's' : ''}`,
      );

      completeMilestone('workflow_executed');
      const trained = result.modelStats.length;
      // A run with failures keeps its toast until it is dismissed; the run bar
      // carries the same lines for as long as the run state is on the page.
      const stickyWarning = (title: string, message: string) =>
        useToastStore.getState().addToast({ type: 'warning', title, message, duration: 0 });
      if (trained > 0 && (wfWarnings.length > 0 || failures.length > 0)) {
        const message = `${runIssuesToastMessage(
          failures,
          wfWarnings.map((e) => e.error),
        )} View the successful results in the Dashboard.`;
        if (failures.length > 0) stickyWarning(modelsTrainedLabel(trained), message);
        else toast.warning(modelsTrainedLabel(trained), message);
      } else if (trained > 0) {
        toast.success(
          'Workflow completed',
          `${modelsTrainedLabel(trained)} successfully. View results in Dashboard.`,
        );
      } else {
        const detail = failures.length > 0
          ? runIssuesToastMessage(failures, [])
          : 'Check recipe step configuration and data compatibility.';
        stickyWarning('No models trained', `All workflows failed. ${detail}`);
      }
    } catch (error) {
      const endTime = new Date();
      const duration = endTime.getTime() - startedAt;
      const errorMessage = error instanceof Error ? error.message : String(error);

      // E6: a cancelled run is not a failure. handleCancel already flipped the
      // status to 'cancelled'; keep that neutral terminal state and skip the
      // failed-history entry + error toast entirely.
      if (errorMessage === WORKFLOW_CANCELLED_MESSAGE) {
        jobIdRef.current = null;
        setExecutionStatus({ status: 'cancelled', endTime });
        return;
      }

      // The run finished on the server, but its results could not be loaded
      // whole. It is not a failed run: it goes into the history under its job
      // id (so Retry, a reload or Experiments can load it) and the user is
      // told, with a Retry.
      const finishedJobId = jobIdRef.current;
      if (error instanceof IncompleteOutputsError && finishedJobId) {
        const runName = resolveRunName(workflowSetConfig.name || 'Untitled Workflow');
        addWorkflowHistory({
          id: finishedJobId,
          name: runName,
          timestamp: endTime,
          status: 'completed',
          duration,
          numWorkflows: totalWorkflows,
          numModels: models.filter(m => m.enabled).length,
          recipes: recipes.map(r => r.name),
          models: models.filter(m => m.enabled).map(m => m.name),
          tuningMethod: workflowSetConfig.tuningMethod,
          ...shortlistHistoryFields(),
        });
        setExecutionStatus({
          status: 'failed',
          endTime,
          errors: [
            ...useWorkflowStore.getState().executionStatus.errors,
            `The run finished, but its results were not loaded. ${errorMessage}`,
          ],
        });
        appendExecutionLog(
          `[${new Date().toLocaleTimeString()}] Run finished; its results were not loaded: ${errorMessage}`,
        );
        notifyRunNotLoaded(
          {
            jobId: finishedJobId,
            config: { recipes, models, workflowSetConfig },
            failureTitle: `Run "${runName}" finished, but its results were not loaded`,
            onLoaded: (result) => {
              result.rankingContract = 'provenance-v1';
              addResult(result);
              useWorkflowStore.getState().setExecutionStatus({ status: 'completed', progress: 100, errors: [] });
              toast.success(
                'Results loaded',
                `${result.modelStats.length} model(s) from "${runName}". View results in Dashboard.`,
              );
            },
          },
          error,
        );
        return;
      }

      // WF-6: Add failed workflow to history with error details
      addWorkflowHistory({
        id: `failed-${Date.now()}`,
        name: resolveRunName(workflowSetConfig.name || 'Untitled Workflow'),
        timestamp: endTime,
        status: 'failed',
        duration,
        numWorkflows: totalWorkflows,
        numModels: models.filter(m => m.enabled).length,
        recipes: recipes.map(r => r.name),
        models: models.filter(m => m.enabled).map(m => m.name),
        tuningMethod: workflowSetConfig.tuningMethod,
        errorMessage,
        ...shortlistHistoryFields(),
      });

      setExecutionStatus({
        status: 'failed',
        endTime,
        errors: [...useWorkflowStore.getState().executionStatus.errors, errorMessage],
      });
      toast.error('Workflow failed', errorMessage);
    }
  };

  // E6: Cancel an in-flight run. Flips the local status to 'cancelled' at once
  // (responsive UI) and fires DELETE /workflow/cancel/{jobId} so the backend
  // actually stops. The backend then emits a `cancelled` WS message (and/or the
  // poll fallback sees status 'cancelled'), which rejects the executeWorkflow
  // promise with WORKFLOW_CANCELLED_MESSAGE — handled in handleStart's catch,
  // tearing down the socket and stopping the poll loop.
  const handleCancel = async () => {
    const jobId = jobIdRef.current;
    cancelExecution();
    toast.info('Cancelling workflow', 'Stopping the run…');
    if (!jobId) return;
    try {
      await apiClient.cancelJob(jobId);
    } catch (err) {
      // A cancel that never reached the backend still leaves the UI cancelled;
      // the poll fallback / socket teardown stops the client either way.
      logger.warn('Cancel request failed:', err);
    }
  };

  // Run-orchestration handoff (Wave A shared contract). When another surface
  // (e.g. "Apply & Run") raises `pendingRun`, the run owner either auto-starts
  // the run (when the config is valid, has ≥1 workflow, and is not already
  // running) or scrolls the Execute section into view so the user sees the
  // blocker. Either branch clears the flag, so it fires exactly once and never
  // loops. SINGLE owner: only the sticky <RunBar> instantiates this hook, so the
  // effect never double-fires.
  useEffect(() => {
    if (!pendingRun) return;
    if (validation.isValid && totalWorkflows > 0 && executionStatus.status !== 'running') {
      handleStart();
    } else {
      scrollMainToSection('execute');
    }
    clearPendingRun();
    // handleStart is recreated each render; it is intentionally excluded from
    // deps — the gating values it closes over (validation/totalWorkflows/etc.)
    // are current at the moment `pendingRun` flips true, which is what we want.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingRun]);

  return {
    executionStatus,
    handleStart,
    handleCancel,
    validation,
    totalWorkflows,
    fitInfo,
    ledgerNote,
    timeEstimate,
    ledgerLevel,
    ledgerBreakdown,
  };
}

// ============================================
// Sticky Run Bar (#5) — persistent run trigger + progress + result handoff
// ============================================
// RELOCATION of the run TRIGGER + live progress + the "Will do" plainspeak line
// + RunLedger cost strip + the Start→View-Results crossfade out of the deep
// ExecutionSection and into a sticky bottom dock that is visible on the Build
// page regardless of scroll position. This REUSES the existing
// `.run-action-slot` / `.run-action-layer` crossfade classes + handlers (the M3
// invariant: Start Workflow → View Results crossfade IN PLACE inside one slot is
// preserved). The deep Execute config (WorkflowSetConfiguration /
// AdvancedConfigSection / Execution Summary / logs) stays in ExecutionSection.
/**
 * The single run trigger — "Will do" plainspeak + RunLedger + the Start⇄View
 * crossfade + live progress. Owns the run via the one `useRunExecution` hook
 * (NEVER instantiated twice).
 *
 * `docked` (B6): when true the bar renders INLINE at the top of the
 * "WorkflowSet & Execution" panel instead of pinned to the bottom of the config
 * column. Docked drops the sticky `.run-bar` chrome (sticky/bottom/edge-bleed/
 * upward-shadow) but KEEPS `run-action-anchor` so the Start CTA + progress stay
 * above the M3 run scrim at full contrast.
 */
// Exported for the E6 cancel-affordance regression test (renders the run bar in
// isolation, drives Start → Cancel). Not part of the public app surface.
