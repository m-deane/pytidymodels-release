/**
 * Workflow Execution Service
 * Executes workflows via the py-tidymodels backend API
 */

import type {
  OutputRow,
  CoefficientRow,
  StatRow,
  WorkflowResult,
} from '../types/modelResults';
import { aggregateModelStats } from '../store/resultsStore';
import type { RecipeConfig, ModelConfig, WorkflowSetConfig, DataConfig, CVConfig, ConformalConfig, TimeSeriesSplitConfig, PostprocessorSettings } from '../store/workflowStore';
import type { ParsedCSV } from '../utils/csvParser';
import { apiClient, type WorkflowConfig as APIWorkflowConfig } from './apiClient';
import { logger } from '../utils/logger';
import { pollingDelayMs } from '../utils/pollingBackoff';
import { serializeStepColumns } from '../utils/serializeStepColumns';
import { formatTimeSeriesValue } from '../utils/timeSeriesFormatters';
import { stampFromRecipes } from '../features/workflow/variableShortlist';
import { asOfBody, asOfIsActive } from './asOf';
import { ADVANCED_TIME_SERIES_CV } from '../data/cvDefinitions';
import { postprocessorBody } from '../utils/postprocessorPayload';
import { storedLocalDate } from '../utils/outputDates';
import { loadAllOutputs } from '../api/jobOutputs';
import { builderStateForSubmission } from '../features/experiments/builderState';
import { useRunIdentityStore } from '../store/runIdentityStore';

// ============================================
// Types
// ============================================

/**
 * Sentinel rejection message used when a run is cancelled (via the WS
 * `cancelled` message or a polled `cancelled` status). Exported so the UI can
 * reliably distinguish a user-initiated cancellation from a genuine failure and
 * render a neutral cancelled state instead of an error (C9c / E6).
 */
export const WORKFLOW_CANCELLED_MESSAGE = 'Workflow was cancelled';

export interface GenerationConfig {
  dataConfig: DataConfig;
  recipes: RecipeConfig[];
  models: ModelConfig[];
  workflowSetConfig: WorkflowSetConfig;
  cvConfig?: CVConfig;
  conformalConfig?: ConformalConfig;
  timeSeriesSplitConfig?: TimeSeriesSplitConfig;
  parsedData: ParsedCSV | null;
  fileId?: string;
  /** The data file's name as the user knows it; recorded with the run. */
  fileName?: string;
  modelConfig?: {
    expectedSigns: Record<string, -1 | 0 | 1>;
    postprocessor?: PostprocessorSettings;
  };
}

/**
 * The part of a run's configuration a `WorkflowResult` is labelled with: its
 * name, tuning method, metrics, model types and recipe stamps. A fresh run
 * passes its whole `GenerationConfig`; a stored run reopened from the run
 * history passes what the history recorded.
 */
export type ResultLabelConfig = Pick<GenerationConfig, 'recipes' | 'models' | 'workflowSetConfig'>;

// ============================================
// Helper Functions
// ============================================

function generateId(): string {
  return Math.random().toString(36).substring(2, 9);
}

/**
 * Convert frontend config to backend API format.
 *
 * Exported for split_config / cv serialization regression testing: callers can
 * assert that explicit dates, splitType, and the walk-forward `enabled` flag are
 * faithfully serialized into the backend payload.
 */
export function convertToAPIConfig(config: GenerationConfig): APIWorkflowConfig {
  const { dataConfig, recipes, models, workflowSetConfig, cvConfig, conformalConfig, timeSeriesSplitConfig, fileId } = config;

  // Get enabled models and recipes
  const enabledModels = models.filter((m) => m.enabled);
  const enabledRecipes = recipes.filter((r) => r.formula || r.steps.length > 0);

  // Extract predictor columns from column roles
  const vintageColumn = dataConfig.asOf?.vintageColumn || null;
  let predictorColumns = dataConfig.columnRoles
    .filter((cr) => cr.role === 'predictor' && cr.column !== vintageColumn)
    .map((cr) => cr.column);

  // Auto-exclude grouping column from predictors for nested/global fit modes
  // This prevents the group column from being used as a predictor when fitting per-group models
  const fitMode = workflowSetConfig?.fitMode || 'standard';
  if ((fitMode === 'nested' || fitMode === 'global') && dataConfig.groupColumn) {
    const originalCount = predictorColumns.length;
    predictorColumns = predictorColumns.filter((col) => col !== dataConfig.groupColumn);
    if (predictorColumns.length < originalCount) {
      logger.debug(`Auto-excluded grouping column '${dataConfig.groupColumn}' from predictors for ${fitMode} fit mode`);
    }
  }

  // Extract CV params from cvConfig
  const cvParams = cvConfig?.params || {};

  return {
    data_file_id: fileId || dataConfig.selectedFileId || 'default',
    // An unsaved upload (or an example card's copy) has no sidecar to name it,
    // so the run records the name the dashboard shows.
    ...(config.fileName ? { data_file_name: config.fileName } : {}),
    column_roles: {
      target: dataConfig.outcomeColumn || 'y',
      predictors: predictorColumns,
      date: dataConfig.dateColumn || undefined,
      group: dataConfig.groupColumn || undefined,
      exclude: (() => {
        const excluded = dataConfig.columnRoles
          .filter((cr) => cr.role === 'exclude' || cr.role === 'vintage')
          .map((cr) => cr.column);
        if (vintageColumn && !excluded.includes(vintageColumn)) excluded.push(vintageColumn);
        return excluded;
      })(),
      excluded_groups: dataConfig.excludedGroups.length > 0 ? dataConfig.excludedGroups : undefined,
    },
    split_config: (() => {
      // Single train/test split. Prefer the TrainTestSplitPanel config
      // (timeSeriesSplitConfig) over the legacy DataConfig fields so the panel's
      // splitType and explicit-date boundaries are honoured end-to-end.
      const splitType = timeSeriesSplitConfig?.splitType ?? dataConfig.splitType;
      const prop =
        timeSeriesSplitConfig?.trainTestSplit ?? dataConfig.trainTestSplit ?? 0.8;

      // Explicit-date mode: only when the toggle is on AND all four boundaries
      // are present. A random split is incompatible with date boundaries, so the
      // type is always initial_time_split here. No prop is sent — the dates fully
      // determine the split (consumed as train_start/train_end/test_start/test_end).
      if (
        timeSeriesSplitConfig?.useExplicitDates &&
        timeSeriesSplitConfig.trainStartDate &&
        timeSeriesSplitConfig.trainEndDate &&
        timeSeriesSplitConfig.testStartDate &&
        timeSeriesSplitConfig.testEndDate
      ) {
        return {
          type: 'initial_time_split',
          train_start: timeSeriesSplitConfig.trainStartDate,
          train_end: timeSeriesSplitConfig.trainEndDate,
          test_start: timeSeriesSplitConfig.testStartDate,
          test_end: timeSeriesSplitConfig.testEndDate,
        };
      }

      // Proportion mode: a random split maps to initial_split, a time split to
      // initial_time_split.
      return {
        type: splitType === 'random' ? 'initial_split' : 'initial_time_split',
        prop,
      };
    })(),
    recipes: enabledRecipes.map((r) => ({
      name: r.name || r.id,
      formula: r.formula || 'y ~ .',
      steps: r.steps
        .filter((s) => s.enabled !== false)
        .map((s) => ({
          type: s.type,
          columns: serializeStepColumns(s.columns),
          params: s.params || {},
        })),
    })),
    models: enabledModels.map((m) => ({
      name: m.name || m.id,
      model_type: m.type,
      engine: m.engine || 'sklearn',
      params: m.params.reduce(
        (acc, p) => ({
          ...acc,
          [p.name]: p.tune
            ? { type: 'tune', range: p.tuneRange, scale: p.tuneScale }
            : { type: 'fixed', value: p.value },
        }),
        {}
      ),
    })),
    workflow_set: {
      mode: workflowSetConfig.mode || 'cross',
      fit_mode: workflowSetConfig.fitMode || 'standard',
      group_column: dataConfig.groupColumn || undefined,
      per_group_prep: workflowSetConfig.perGroupPrep ?? true,
      pre_prep_recipes: workflowSetConfig.prePrepRecipes ?? false,
      // BE9: Nested/grouped fitting options
      min_group_size: workflowSetConfig.minGroupSize ?? 30,
      allow_pooled_fallback: workflowSetConfig.allowPooledFallback ?? false,
      flatten_folds: workflowSetConfig.flattenFolds ?? false,
    },
    tuning: {
      method: workflowSetConfig.tuningMethod ?? 'grid',
      grid_levels: workflowSetConfig.tuningGridSize || 5,
      max_iterations: workflowSetConfig.tuningMaxIterations || 50,
      race_burn_in: workflowSetConfig.raceBurnIn ?? 4,
      race_confidence: workflowSetConfig.raceConfidence ?? 0.05,
      race_min_margin: workflowSetConfig.raceMinMargin ?? 0.05,
      sim_anneal_restart: workflowSetConfig.simAnnealRestart ?? true,
      sim_anneal_cooling: workflowSetConfig.simAnnealCooling ?? 0.9,
      genetic_population_size: workflowSetConfig.geneticPopulationSize ?? 50,
      genetic_crossover_rate: workflowSetConfig.geneticCrossoverRate ?? 0.8,
      genetic_mutation_rate: workflowSetConfig.geneticMutationRate ?? 0.1,
      genetic_elite_count: workflowSetConfig.geneticEliteCount ?? 2,
      genetic_selection: workflowSetConfig.geneticSelection ?? 'tournament',
      genetic_crossover: workflowSetConfig.geneticCrossover ?? 'uniform',
      // Expert knobs: undefined is dropped by JSON.stringify, so the backend
      // keeps the library default for anything the user did not set.
      bayes_n_initial: workflowSetConfig.bayesNInitial,
      bayes_acquisition: workflowSetConfig.bayesAcquisition,
      bayes_kappa: workflowSetConfig.bayesKappa,
      bayes_xi: workflowSetConfig.bayesXi,
      bayes_no_improve: workflowSetConfig.bayesNoImprove,
      sim_anneal_restart_after: workflowSetConfig.simAnnealRestartAfter,
      sim_anneal_initial_temp: workflowSetConfig.simAnnealInitialTemp,
      sim_anneal_cooling_schedule: workflowSetConfig.simAnnealCoolingSchedule,
      genetic_no_improve: workflowSetConfig.geneticNoImprove,
      genetic_tournament_size: workflowSetConfig.geneticTournamentSize,
      genetic_blend_alpha: workflowSetConfig.geneticBlendAlpha,
      genetic_mutation_scale: workflowSetConfig.geneticMutationScale,
      // BE6: Max grid size enforcement
      max_grid_size: workflowSetConfig.maxGridSize ?? 50,
      enforce_max_grid_size: workflowSetConfig.enforceMaxGridSize ?? true,
    },
    cv: (() => {
      // Prefer timeSeriesSplitConfig (from TrainTestSplitPanel) over legacy cvConfig
      if (timeSeriesSplitConfig?.cvEnabled) {
        const iUnit = timeSeriesSplitConfig.initialUnit || timeSeriesSplitConfig.windowUnit;
        const aUnit = timeSeriesSplitConfig.assessUnit || timeSeriesSplitConfig.windowUnit;
        const sUnit = timeSeriesSplitConfig.skipUnit || timeSeriesSplitConfig.windowUnit;
        // The five advanced py_rsample splitters are selected in the same panel
        // section; send the chosen type with its own params (backend dispatch in
        // _create_cv_splits reads them from cv). Everything else stays on
        // time_series_cv.
        const advancedType = ADVANCED_TIME_SERIES_CV.find((d) => d.id === cvConfig?.method);
        if (advancedType) {
          const advancedParams: Record<string, unknown> = {};
          for (const p of advancedType.params) {
            const v = cvParams[p.name];
            if (v !== undefined) advancedParams[p.name] = v;
          }
          return {
            type: advancedType.id,
            enabled: true,
            include_cv_metrics: timeSeriesSplitConfig.includeCvMetrics === true,
            ...advancedParams,
          };
        }
        return {
          type: 'time_series_cv',
          // Walk-forward validation is explicitly on. The backend gate
          // (should_run_cv_metrics) treats this as enabled so a walk-forward-only
          // run (no tuning) still validates.
          enabled: true,
          include_cv_metrics: timeSeriesSplitConfig.includeCvMetrics === true,
          initial: formatTimeSeriesValue(timeSeriesSplitConfig.initial, iUnit),
          assess: formatTimeSeriesValue(timeSeriesSplitConfig.assess, aUnit),
          skip: formatTimeSeriesValue(timeSeriesSplitConfig.skip, sUnit),
          slices: timeSeriesSplitConfig.slices,
          cumulative: timeSeriesSplitConfig.cumulative,
        };
      }
      // Cross-validation is switched off. The run still needs folds when a
      // parameter is tuned, when the method is Fit Resamples, or when CV metrics
      // were asked for; otherwise say so outright. Without `enabled: false` the
      // executor runs a walk-forward pass whenever the type is time_series_cv,
      // which is the store's default method.
      const includeCvMetrics = timeSeriesSplitConfig?.includeCvMetrics === true;
      const foldsNeeded =
        includeCvMetrics ||
        workflowSetConfig.tuningMethod === 'fit_resamples' ||
        enabledModels.some((m) => m.params.some((p) => p.tune));
      return {
        type: cvConfig?.method || 'vfold_cv',
        ...(foldsNeeded ? {} : { enabled: false }),
        include_cv_metrics: includeCvMetrics,
        initial: (cvParams.initial as number) || 100,
        assess: (cvParams.assess as number) || 30,
        skip: (cvParams.skip as number) || 0,
        slices: (cvParams.slices as number) || workflowSetConfig.cvFolds || 5,
        cumulative: (cvParams.cumulative as boolean) || false,
        v: (cvParams.v as number) || workflowSetConfig.cvFolds || 10,
        // Ultrareview DASH-CV-PARAMS: forward advertised catalog controls.
        repeats: (cvParams.repeats as number) || 1,
        // Boolean UI "Stratified" → stratify on the outcome column name.
        strata:
          cvParams.strata === true
            ? dataConfig.outcomeColumn || true
            : typeof cvParams.strata === 'string'
              ? cvParams.strata
              : undefined,
        lag: (cvParams.lag as number) ?? 0,
        prop: (cvParams.prop as number) || 0.8,
      };
    })(),
    metrics: {
      primary: workflowSetConfig.primaryMetric || 'rmse',
      all: workflowSetConfig.metrics || ['rmse', 'mae', 'rsq', 'smape'],
    },
    execution: {
      n_jobs: workflowSetConfig.parallelWorkers || 1,
      random_seed: workflowSetConfig.randomSeed ?? 42,
      save_intermediate: false,
      generate_shap: true,
      conformal_intervals: conformalConfig?.enabled || false,
      conformal_alpha: conformalConfig?.alpha || 0.05,
      conformal_method: conformalConfig?.method || 'auto',
      // BE9: Execution options
      verbose: workflowSetConfig.verbose ?? true,
      suppress_warnings: workflowSetConfig.suppressWarnings ?? false,
      show_progress: workflowSetConfig.showProgress ?? false,
    },
    expected_signs: config.modelConfig?.expectedSigns ?? {},
    postprocessor: postprocessorBody(config.modelConfig?.postprocessor),
    // NaN target handling
    nan_handling: dataConfig.nanHandling?.enabled
      ? {
          enabled: true,
          strategy: dataConfig.nanHandling.strategy,
          target_column: dataConfig.outcomeColumn || undefined,
          date_column: dataConfig.dateColumn || undefined,
        }
      : undefined,
    date_window:
      dataConfig.dateWindow &&
      (dataConfig.dateWindow.trimToCommonStart ||
        dataConfig.dateWindow.startDate ||
        dataConfig.dateWindow.endDate)
        ? {
            date_column: dataConfig.dateColumn || undefined,
            group_column: dataConfig.groupColumn || undefined,
            start: dataConfig.dateWindow.startDate || undefined,
            end: dataConfig.dateWindow.endDate || undefined,
            trim_to_common_start: dataConfig.dateWindow.trimToCommonStart,
          }
        : undefined,
    as_of: (() => {
      const spec = asOfBody(dataConfig.asOf, dataConfig.dateColumn, dataConfig.groupColumn);
      if (!spec) return undefined;
      return {
        ...spec.as_of,
        ...(spec.date_column ? { date_column: spec.date_column } : {}),
        ...(spec.group_column ? { group_column: spec.group_column } : {}),
      };
    })(),
  };
}

/**
 * Safely parse a date value from API output, guarding against epoch zero and invalid dates.
 * Returns undefined for missing/invalid dates instead of fabricating a date.
 */
function parseOutputDate(value: unknown): Date | undefined {
  if (!value && value !== 0) return undefined;
  if (typeof value === 'number') {
    // Reject zero or small integers (RangeIndex stored as epoch nanoseconds)
    if (value >= 0 && value < 1_000_000) return undefined;
    const stored = storedLocalDate(value);
    return stored && stored.getFullYear() >= 1971 ? stored : undefined;
  }
  const str = String(value);
  if (str === '0' || str === '' || str === 'null' || str === 'None') return undefined;
  // The written calendar day and time, as a local Date: 2024-01-01T00:00:00
  // and 2024-01-01 are both 1 January here in every time zone.
  const parsed = storedLocalDate(str);
  if (!parsed || parsed.getFullYear() < 1971) return undefined;
  return parsed;
}

/**
 * Coerce a raw API numeric field into a real number, preserving the
 * "no value" signal as NaN instead of fabricating a 0.
 *
 * UX-1: the backend deliberately emits null actuals/residuals for
 * prediction-only rows (forecast / global-fit test splits that lack ground
 * truth). The previous `|| 0` coercion turned those nulls into literal 0s,
 * which then flowed into `aggregateModelStats` and inflated/distorted the
 * recomputed test RMSE/MAE/R². NaN is a valid `number` (so the existing
 * OutputRow typing is preserved) and every metric helper already skips NaN,
 * so a missing actual no longer pollutes the metric calculation.
 *
 * NOTE (out of ownership): the canonical fix is to widen
 * `OutputRow.actuals`/`residuals` to `number | null` in
 * `src/types/modelResults.ts`. Using NaN here achieves the same runtime
 * behaviour without touching that file.
 */
function toNumberOrNaN(value: unknown): number {
  if (value === null || value === undefined || value === '') return NaN;
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isNaN(n) ? NaN : n;
}

/** A finite number from the API, or undefined when it is null, absent or NaN. */
function finiteOrUndefined(value: unknown): number | undefined {
  if (value === null || value === undefined || value === '') return undefined;
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : undefined;
}

/**
 * Convert API response to frontend WorkflowResult format.
 *
 * Exported for UX-1 regression testing: callers can assert that null
 * actuals/residuals are preserved (as NaN) rather than coerced to 0.
 */
export function convertFromAPIResponse(
  apiOutputs: Array<Record<string, unknown>>,
  apiCoefficients: Array<Record<string, unknown>>,
  apiStats: Array<Record<string, unknown>>,
  config: ResultLabelConfig
): WorkflowResult {
  // Convert outputs
  const outputs: OutputRow[] = apiOutputs.map((o) => {
    const fitted = toNumberOrNaN(o.fitted);
    const forecastRaw = toNumberOrNaN(o.forecast);
    return {
    date: parseOutputDate(o.date),
    // UX-1: preserve missing actuals/residuals as NaN (not coerced 0) so they
    // are excluded from metric recomputation in aggregateModelStats.
    actuals: toNumberOrNaN(o.actuals),
    // A missing fitted value stays missing too. Lag-based models (naive,
    // recursive, window) have no fitted value for their first rows; a 0 there
    // was scored as a prediction of 0 and drawn as a point at 0.
    fitted,
    forecast: Number.isNaN(forecastRaw) ? fitted : forecastRaw,
    residuals: toNumberOrNaN(o.residuals),
    model_id: (o.model_id as string) || '',
    model: (o.model as string) || '',
    wflow_id: (o.wflow_id as string) || '',
    group: o.group as string | undefined,
    split: (o.split as 'train' | 'test') || 'train',
    conf_lo: o.conf_lo as number | undefined,
    conf_hi: o.conf_hi as number | undefined,
    };
  });

  // Convert coefficients. Inference fields stay undefined when the API sends
  // null: penalised (Ridge/Lasso), SVM, PLS and tree fits have no standard
  // error or p-value, and a filled-in 0 would read as "p < 0.001".
  const coefficients: CoefficientRow[] = apiCoefficients.map((c) => ({
    variable: (c.variable as string) || '',
    coefficient: (c.coefficient as number) || (c.estimate as number) || 0,
    estimate: (c.estimate as number) || (c.coefficient as number) || 0,
    std_error: finiteOrUndefined(c.std_error),
    p_value: finiteOrUndefined(c.p_value),
    t_stat: finiteOrUndefined(c.t_stat),
    vif: c.vif as number | undefined,
    conf_low: c.conf_low as number | undefined,
    conf_high: c.conf_high as number | undefined,
    model_id: (c.model_id as string) || '',
    model: (c.model as string) || '',
    wflow_id: (c.wflow_id as string) || '',
    group: c.group as string | undefined,
  }));

  // Convert stats
  const stats: StatRow[] = apiStats.map((s) => ({
    metric: (s.metric as string) || '',
    value: s.value as number | string,
    // Preserve CV-summary / rank fields: these rows carry the metric under
    // `mean` (with value/split null) rather than `value`.
    mean: typeof s.mean === 'number' ? (s.mean as number) : undefined,
    std: typeof s.std === 'number' ? (s.std as number) : undefined,
    n: typeof s.n === 'number' ? (s.n as number) : undefined,
    split: (s.split as 'train' | 'test' | 'cv' | 'resample') || undefined,
    model_id: (s.model_id as string) || '',
    model: (s.model as string) || '',
    wflow_id: (s.wflow_id as string) || '',
    group: s.group as string | undefined,
  }));

  // Debug logging for grouped results
  if (stats.length > 0) {
    const uniqueModelIds = [...new Set(stats.map(s => s.model_id))];
    logger.debug(`[WorkflowExecution] Converted ${stats.length} stats for ${uniqueModelIds.length} unique model_ids`);
    logger.debug('[WorkflowExecution] Sample model_ids:', uniqueModelIds.slice(0, 3));
    const groupedStats = stats.filter(s => s.group);
    if (groupedStats.length > 0) {
      const uniqueGroups = [...new Set(groupedStats.map(s => s.group))];
      logger.debug(`[WorkflowExecution] Found ${uniqueGroups.length} groups:`, uniqueGroups);
    }
  }

  // Aggregate model stats
  const modelStats = aggregateModelStats(outputs, stats, coefficients);
  logger.debug(`[WorkflowExecution] Aggregated ${modelStats.length} model stats`);

  // Extract filter options - use outputs if available, fallback to stats for grouped results
  const outputWorkflows = outputs.map((o) => o.wflow_id);
  const statsWorkflows = stats.map((s) => (s as { wflow_id?: string }).wflow_id).filter((w): w is string => !!w);
  const outputGroups = outputs.map((o) => o.group).filter((g): g is string => !!g);
  const statsGroups = stats.map((s) => (s as { group?: string }).group).filter((g): g is string => !!g);
  const outputModels = outputs.map((o) => o.model);
  const statsModels = stats.map((s) => (s as { model?: string }).model).filter((m): m is string => !!m);

  const filterOptions = {
    workflows: [...new Set([...outputWorkflows, ...statsWorkflows])] as string[],
    groups: [...new Set([...outputGroups, ...statsGroups])],
    models: [...new Set([...outputModels, ...statsModels])] as string[],
    modelTypes: [...new Set(config.models.filter((m) => m.enabled).map((m) => m.type))],
    modelGroups: [],
    splits: [...new Set(outputs.map((o) => o.split))],
    years: [
      ...new Set(
        outputs
          .map((o) => (o.date ? new Date(o.date).getFullYear() : null))
          .filter((y): y is number => y !== null)
      ),
    ],
    months: [
      ...new Set(
        outputs
          .map((o) => (o.date ? new Date(o.date).getMonth() + 1 : null))
          .filter((m): m is number => m !== null)
      ),
    ],
  };

  return {
    id: generateId(),
    name: config.workflowSetConfig.name,
    timestamp: new Date(),
    outputs,
    coefficients,
    stats,
    modelStats,
    config: {
      cvFolds: config.workflowSetConfig.cvFolds,
      tuningMethod: config.workflowSetConfig.tuningMethod,
      metrics: config.workflowSetConfig.metrics,
      ...stampFromRecipes(config.recipes ?? []),
    },
    filterOptions,
  };
}

// ============================================
// Loading a job's stored results
// ============================================

/**
 * Load a backend job's stored results as a `WorkflowResult`.
 *
 * This is how a just-finished run reaches the dashboard (`executeWorkflow`
 * calls it once the job completes) and how the run history reopens a stored
 * run: outputs, coefficients, stats, workflow errors and selected features
 * are fetched by job id and converted in one place. The result's id is the
 * backend job id.
 */
export async function loadJobResult(
  jobId: string,
  config: ResultLabelConfig,
  onFetched?: () => void
): Promise<WorkflowResult> {
  // Fetch the results (including workflow errors for partial failure reporting)
  // Outputs are paged until the run's `total` rows are loaded; a run that
  // cannot be loaded whole throws instead of opening cut short.
  const [outputRows, coefficients, stats, workflowErrors, selectedFeaturesResp] =
    await Promise.all([
      loadAllOutputs((offset, limit) => apiClient.getOutputs(jobId, { limit, offset })),
      apiClient.getCoefficients(jobId),
      apiClient.getStats(jobId),
      apiClient.getWorkflowErrors(jobId).catch(() => []),
      apiClient.getSelectedFeatures(jobId).catch(() => ({ selected_features: {} })),
    ]);

  onFetched?.();

  // Convert to frontend format
  const result = convertFromAPIResponse(
    outputRows as unknown as Array<Record<string, unknown>>,
    coefficients as unknown as Array<Record<string, unknown>>,
    stats as unknown as Array<Record<string, unknown>>,
    config
  );

  // Use backend job ID as the result's primary ID so that:
  // 1. activeResultId (persisted) matches what hydrateFromHistory restores
  // 2. Workflow history entries can reference the same ID for re-fetching
  result.id = jobId;
  result.jobId = jobId;
  result.workflowErrors = workflowErrors;
  const selected = selectedFeaturesResp?.selected_features;
  if (selected && typeof selected === 'object' && !Array.isArray(selected)) {
    result.selectedFeatures = selected as WorkflowResult['selectedFeatures'];
  }
  return result;
}

// ============================================
// Main Execution Function
// ============================================

export async function executeWorkflow(
  config: GenerationConfig,
  onProgress?: (progress: number, step: string) => void,
  // E6: fired with the backend job id the instant the run is submitted, so the
  // caller (the run-progress UI) can wire a Cancel button to
  // apiClient.cancelJob(jobId) while the run is still in flight.
  onJobStart?: (jobId: string) => void
): Promise<WorkflowResult> {
  try {
    onProgress?.(5, 'Preparing workflow configuration...');

    // Always do a fresh availability check on each execute attempt
    apiClient.resetAvailabilityCache();
    const backendAvailable = await apiClient.isBackendAvailable();

    if (!backendAvailable) {
      throw new Error(
        'Backend server is not available. Please check your connection and try again.'
      );
    }

    // Convert config to API format
    const apiConfig = convertToAPIConfig(config);

    onProgress?.(10, 'Validating workflow...');

    // Validate the workflow
    const validation = await apiClient.validateWorkflow(apiConfig);
    if (!validation.valid) {
      throw new Error(`Workflow validation failed: ${validation.errors.join(', ')}`);
    }

    if (validation.warnings.length > 0) {
      logger.warn('Workflow warnings:', validation.warnings);
    }

    onProgress?.(15, 'Submitting workflow to backend...');

    // Submit the workflow, with the builder's state so the run can give its
    // settings back later ("Load settings into builder").
    const builderState = builderStateForSubmission(config);
    const jobResponse = await apiClient.runWorkflow(
      builderState ? { ...apiConfig, builder_state: builderState } : apiConfig,
    );
    const jobId = jobResponse.job_id;
    useRunIdentityStore.getState().setSettings(jobId, {
      dataFileId: apiConfig.data_file_id || null,
      builderState: builderState ?? null,
    });

    // E6: hand the job id to the caller so a Cancel affordance can target it.
    onJobStart?.(jobId);

    onProgress?.(20, 'Workflow submitted, monitoring progress...');

    // Set up WebSocket monitoring
    let wsCleanup: (() => void) | null = null;

    try {
      // Monitor via WebSocket
      const progressPromise = new Promise<void>((resolve, reject) => {
        // QW-11: gate the status-poll fallback on WS connection state. The WS is
        // the primary channel in the happy path; polling only fires when the WS
        // is disconnected (failed to open or dropped), as a recovery fallback.
        // `wsConnected` starts undefined (unknown) and is resolved to true on
        // onConnectionChange(true) or to false either on disconnect or by the
        // connect-race timeout below.
        let wsConnected = false;
        // Until the socket opens at least once, treat the channel as "not yet
        // known to be healthy" — but if it never opens within the race window,
        // we must start polling. `everConnected` distinguishes the two.
        let everConnected = false;
        let connectRaceTimer: ReturnType<typeof setTimeout> | null = null;

        // Connect-race guard: if onConnectionChange(true) never fires within
        // ~6s, treat the WS as disconnected so polling starts as a fallback.
        const CONNECT_RACE_MS = 6000;
        connectRaceTimer = setTimeout(() => {
          if (!everConnected) {
            wsConnected = false;
          }
        }, CONNECT_RACE_MS);

        wsCleanup = apiClient.monitorWorkflowProgress(jobId, {
          onConnectionChange: (connected) => {
            wsConnected = connected;
            if (connected) {
              everConnected = true;
              if (connectRaceTimer) {
                clearTimeout(connectRaceTimer);
                connectRaceTimer = null;
              }
            }
          },
          onProgress: (progress, message) => {
            // Scale progress from 20-90%
            const scaledProgress = 20 + (progress * 0.7);
            onProgress?.(scaledProgress, message || 'Processing...');
          },
          onWorkflowStart: (workflow, index, total) => {
            onProgress?.(20 + (index / total) * 70, `Training ${workflow} (${index}/${total})...`);
          },
          onWorkflowComplete: (workflow) => {
            logger.debug(`Workflow ${workflow} completed`);
          },
          onCancelled: () => {
            // E6/C9(b): the WS reported the run cancelled — reject with the
            // shared sentinel so the finally{} tears down the socket (stopping
            // the poll fallback) and the caller renders a cancelled state.
            if (connectRaceTimer) clearTimeout(connectRaceTimer);
            reject(new Error(WORKFLOW_CANCELLED_MESSAGE));
          },
          onComplete: () => {
            // F-BL-14: push a finalising tick so the bar leaves the last
            // scaled fit value (~62%) the instant the run is reported done,
            // rather than freezing until the post-fetch 90→95→100 ticks.
            onProgress?.(90, 'Finalising…');
            if (connectRaceTimer) clearTimeout(connectRaceTimer);
            resolve();
          },
          onError: (error) => {
            if (connectRaceTimer) clearTimeout(connectRaceTimer);
            reject(new Error(error));
          },
        });

        // QW-11: disconnect-gated status polling.
        //
        // Each tick we wait, then decide whether to actually hit the backend:
        //   - WS disconnected → poll at the normal M-P3-5 backoff cadence.
        //   - WS connected    → skip the network call (cheap heartbeat) EXCEPT a
        //     slow safety backstop: allow one real getJobStatus at most every
        //     ~20s even while connected, so a silently-stuck-but-open WS can
        //     never hang the run forever.
        //
        // `disconnectedPollNumber` only advances on real fallback polls so the
        // backoff cadence is preserved across connected/disconnected toggles.
        const SAFETY_BACKSTOP_MS = 20000;
        const pollStatus = async () => {
          let disconnectedPollNumber = 0;
          let lastBackstopAt = Date.now();

          while (true) {
            // While connected we idle at the slow safety cadence; while
            // disconnected we idle at the current backoff cadence.
            const tickDelay = wsConnected
              ? SAFETY_BACKSTOP_MS
              : pollingDelayMs(disconnectedPollNumber + 1);
            await new Promise((r) => setTimeout(r, tickDelay));

            // Re-read wsConnected AFTER the wait — the WS may have opened or
            // dropped during the idle.
            const connectedNow = wsConnected;
            const sinceBackstop = Date.now() - lastBackstopAt;

            // Skip the network call on a connected heartbeat unless the slow
            // backstop interval has elapsed.
            if (connectedNow && sinceBackstop < SAFETY_BACKSTOP_MS) {
              continue;
            }

            if (connectedNow) {
              lastBackstopAt = Date.now();
            } else {
              disconnectedPollNumber += 1;
            }

            try {
              const status = await apiClient.getJobStatus(jobId);

              if (status.status === 'completed') {
                // F-BL-14: if the WS onComplete never fired (socket closed),
                // the poll resolves here — push the same finalising tick so the
                // bar is never left frozen at the last scaled value (~62%).
                onProgress?.(90, 'Finalising…');
                if (connectRaceTimer) clearTimeout(connectRaceTimer);
                resolve();
                return;
              } else if (status.status === 'failed') {
                if (connectRaceTimer) clearTimeout(connectRaceTimer);
                reject(new Error(status.error || 'Workflow execution failed'));
                return;
              } else if (status.status === 'cancelled') {
                if (connectRaceTimer) clearTimeout(connectRaceTimer);
                reject(new Error(WORKFLOW_CANCELLED_MESSAGE));
                return;
              }

              // Update progress if WebSocket didn't provide it
              if (status.progress > 0) {
                const scaledProgress = 20 + (status.progress * 0.7);
                onProgress?.(scaledProgress, status.current_workflow || 'Processing...');
              }
            } catch (e) {
              // Ignore polling errors, continue waiting
              logger.warn('Status poll error:', e);
            }
          }
        };

        // Start the disconnect-gated poll loop in parallel.
        pollStatus();
      });

      await progressPromise;
    } finally {
      // Clean up WebSocket
      if (wsCleanup !== null) {
        (wsCleanup as () => void)();
      }
    }

    onProgress?.(90, 'Fetching results...');

    // Fetch the stored results and convert them to the dashboard's format.
    const result = await loadJobResult(jobId, config, () => onProgress?.(95, 'Processing results...'));

    if (asOfIsActive(config.dataConfig.asOf) && config.dataConfig.asOf?.vintageColumn && config.dataConfig.asOf.asOfDate) {
      result.asOf = {
        vintageColumn: config.dataConfig.asOf.vintageColumn,
        asOfDate: config.dataConfig.asOf.asOfDate,
        selection: config.dataConfig.asOf.selection || 'latest',
      };
    }
    result.rankingContract = 'provenance-v1';
    result.primaryMetric = config.workflowSetConfig.primaryMetric || undefined;

    onProgress?.(100, 'Complete!');

    return result;
  } catch (error) {
    logger.error('Workflow execution error:', error);

    // Reset availability cache so next execution will check again
    apiClient.resetAvailabilityCache();

    // Re-throw the error - no mock fallback
    throw error;
  }
}

