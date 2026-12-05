/**
 * Workflow State Store
 * Manages all workflow configuration state using Zustand
 */

import { create, type StateCreator, type StoreApi, type UseBoundStore } from 'zustand';
import { persist } from 'zustand/middleware';
import type { ParsedCSV, ParsedColumn } from '../utils/csvParser';
import { API_BASE_URL, apiFetch } from '../api/client';
import { reconcileColumnRoles } from './columnRoles';
import { EMPTY_AS_OF, previewPath, type AsOfConfig } from '../services/asOf';
import { planFolds, planGroups } from '../utils/fitEstimate';

// ============================================
// Type Definitions
// ============================================

/** Column roles a bundled sample dataset declares for itself. */
export interface SampleRoleHints {
  outcome?: string | null;
  date?: string | null;
  /** null: the dataset has no group, so none is guessed. */
  group?: string | null;
}

export interface UploadedFile {
  id: string;
  name: string;
  size: number;
  rows: number;
  columns: number;
  status: 'uploading' | 'processing' | 'ready' | 'error';
  parsedData?: ParsedCSV;
  uploadedAt: Date;
  /** Set on a bundled sample: the roles its listing declared when it was loaded. */
  sampleRoles?: SampleRoleHints;
}

export interface ColumnRole {
  column: string;
  role: 'outcome' | 'predictor' | 'date' | 'group' | 'id' | 'exclude' | 'vintage';
}

/** Named predictors that permutation importance shuffles together. */
export interface ImportanceGroup {
  name: string;
  members: string[];
}

export interface NanHandlingConfig {
  enabled: boolean;
  strategy: 'none' | 'drop_na' | 'truncate' | 'truncate_and_drop';
  // Stats (populated from data analysis)
  targetNanCount: number;
  targetNanPercent: number;
  trailingNanCount: number;
  scatteredNanCount: number;
  maxActualDate: string | null;
  affectedGroups: Array<{ group: string; nanCount: number; maxDate: string }>;
}

export interface DataConfig {
  selectedFileId: string | null;
  columnRoles: ColumnRole[];
  dateColumn: string | null;
  outcomeColumn: string | null;
  groupColumn: string | null;
  excludedGroups: string[]; // Groups to exclude from modeling
  /**
   * Modeling window applied server-side before the train/test split.
   * Omitted on older persisted configs; the store merge backfills defaults.
   */
  dateWindow?: {
    trimToCommonStart: boolean;
    startDate: string | null;
    endDate: string | null;
  };
  /**
   * Vintage snapshot. Omitted on older persisted configs; the store merge
   * backfills an empty snapshot, which leaves every row in place.
   */
  asOf?: AsOfConfig;
  trainTestSplit: number; // 0-1, e.g., 0.8 for 80% train
  splitType: 'time' | 'random';
  // NaN target handling
  nanHandling: NanHandlingConfig;
}

export interface ColumnPreset {
  id: string;
  name: string;
  datasetName: string; // filename the preset was saved from
  columnRoles: ColumnRole[];
  dateColumn: string | null;
  outcomeColumn: string | null;
  groupColumn: string | null;
  excludedGroups: string[]; // Groups excluded from modeling
  createdAt: string; // ISO timestamp
}

// Recipe Types

/**
 * Feature-2: combinable include/exclude × contains/starts_with/ends_with
 * pattern-rule column selection. Serialized 1:1 to the backend
 * `make_pattern_selector` contract (`type: "pattern_combo"`). Empty lists are
 * dropped before the call. `include_combine` toggles UNION ("any", default) vs
 * INTERSECTION ("all") of the include rules; exclude rules always subtract.
 */
export interface PatternCombo {
  type: 'pattern_combo';
  include_contains: string[];
  include_starts_with: string[];
  include_ends_with: string[];
  exclude_contains: string[];
  exclude_starts_with: string[];
  exclude_ends_with: string[];
  include_combine: 'any' | 'all';
  ignore_case: boolean;
}

export type StepColumns =
  | string[]
  | 'all_numeric'
  | 'all_numeric_predictors'
  | 'all_predictors'
  | 'all_nominal'
  | 'all_outcomes'
  | PatternCombo;

export interface StepConfig {
  id: string;
  type: string;
  name: string;
  category: string;
  columns: StepColumns;
  params: Record<string, unknown>;
  enabled: boolean;
}

/**
 * Lineage stamp when a recipe was materialised from a variable shortlist
 * (Formula Grid apply). Survives localStorage so a later run / generated
 * script can still name the snapshot that produced the formulas.
 */
export interface RecipeShortlistProvenance {
  id: string;
  familyId: string;
  version: number;
  name: string;
  stage?: string;
}

export interface RecipeConfig {
  id: string;
  name: string;
  formula: string;
  steps: StepConfig[];
  sourceShortlist?: RecipeShortlistProvenance;
}

/** Last successful `/recipes/bake` column snapshot — used by the shortlist picker. */
export interface LastBakeColumnSnapshot {
  recipeId: string;
  recipeName: string;
  columns: string[];
  newColumns: string[];
  bakedAt: string;
  fileId: string | null;
}

// Model Types
export interface ModelParam {
  name: string;
  value: unknown;
  tune: boolean;
  tuneRange?: [number, number];
  tuneScale?: 'linear' | 'log';
}

export interface ModelConfig {
  id: string;
  name: string;
  type: string;
  engine: string;
  params: ModelParam[];
  enabled: boolean;
}

// WorkflowSet Types
export interface WorkflowSetConfig {
  name: string;
  mode: 'cross' | 'individual'; // cross = all recipe x model combos, individual = pair by index
  fitMode: 'standard' | 'nested' | 'global';
  // TUNING cross-validation fold count. This is the (now independent) number of
  // resampling folds used for hyperparameter tuning, edited in the Tuning tab
  // (TuningConfigPanel). It is distinct from the walk-forward validation
  // `slices` in `timeSeriesSplitConfig`. (The CV-repeats field was removed
  // 2026-06-27 — it was orphaned: collected but never serialized or executed.)
  cvFolds: number;
  tuningMethod: 'grid' | 'random' | 'bayes' | 'race_anova' | 'race_win_loss' | 'sim_anneal' | 'genetic' | 'fit_resamples' | 'none';
  tuningGridSize: number;
  tuningMaxIterations: number; // Max iterations for bayes/sim_anneal tuning
  maxModelFits: number; // WF-2: Max total model fits warning threshold
  maxGridSize: number; // WF-2: Max grid size warning threshold
  metrics: string[];
  primaryMetric: string;
  parallelWorkers: number;
  randomSeed: number;
  // Nested/grouped fitting options
  perGroupPrep: boolean; // Apply recipe separately per group
  prePrepRecipes: boolean; // Pre-prepare recipes before CV folds
  // Racing control parameters
  raceBurnIn: number; // Burn-in candidates for racing methods
  raceConfidence: number; // Confidence level for ANOVA racing
  raceMinMargin: number; // Minimum margin for win/loss racing
  // Simulated annealing control parameters
  simAnnealRestart: boolean; // Enable restart for sim_anneal
  simAnnealCooling: number; // Cooling factor for sim_anneal
  // Genetic algorithm control parameters
  geneticPopulationSize: number; // Population size per generation
  geneticCrossoverRate: number; // Crossover probability
  geneticMutationRate: number; // Mutation probability per gene
  geneticEliteCount: number; // Elite individuals carried forward
  geneticSelection: string; // Selection method: tournament, roulette, rank
  geneticCrossover: string; // Crossover method: uniform, single_point, blend
  // Expert tuning knobs (py_tune BayesControl / SimAnnealControl / GeneticControl).
  // undefined = not set: the backend keeps the library default.
  bayesNInitial?: number; // Initial random samples (>= 1)
  bayesAcquisition?: 'ei' | 'pi' | 'ucb'; // Acquisition function
  bayesKappa?: number; // UCB exploration (> 0)
  bayesXi?: number; // EI/PI exploration (>= 0)
  bayesNoImprove?: number; // Stop after N iterations without improvement (>= 1)
  simAnnealRestartAfter?: number; // Restart from best after N stale iterations (>= 1); overrides the Enable Restart default of 10
  simAnnealInitialTemp?: number; // Starting temperature (> 0)
  simAnnealCoolingSchedule?: 'exponential' | 'linear' | 'logarithmic';
  geneticNoImprove?: number; // Stop after N generations without improvement (>= 1)
  geneticTournamentSize?: number; // Individuals per tournament (>= 1)
  geneticBlendAlpha?: number; // BLX-alpha crossover width (>= 0)
  geneticMutationScale?: number; // Std dev of Gaussian mutation, fraction of [0,1] range (> 0)
  // Enh 3: fast-path L-W1 opt-in — bypass formulaic mold/forge when the
  // recipe is trivial (`y ~ x1 + x2 + ...`) so tune_genetic can iterate
  // roughly 7x faster on raw numpy slices. Emitted as
  // `use_raw_evaluator=True` in the generated tune_genetic call.
  useRawEvaluator: boolean;
  // BE6: Enforce max grid size
  enforceMaxGridSize: boolean; // Truncate grid to maxGridSize via random sampling
  // BE9: Advanced fitting options
  verbose: boolean; // Enable detailed progress logging in backend
  suppressWarnings: boolean; // Suppress fitting warnings for clean output
  showProgress: boolean; // Display progress bar instead of verbose text
  minGroupSize: number; // Minimum samples for per-group preprocessing
  allowPooledFallback: boolean; // Opt in to leaky pooled recipe for undersized groups
  flattenFolds: boolean; // Parallelize across (workflow x group x fold) for nested CV
}

// CV Configuration Types
export interface CVConfig {
  method: string;
  params: Record<string, unknown>;
}

// Time Series Split Configuration
export interface TimeSeriesSplitConfig {
  // Initial train/test split
  trainTestSplit: number; // 0-1, e.g., 0.8 for 80% train
  splitType: 'time' | 'random';

  // Explicit date boundaries (optional - overrides percentage-based split)
  useExplicitDates: boolean; // Whether to use explicit dates instead of percentage
  trainStartDate?: string; // ISO date string
  trainEndDate?: string; // ISO date string
  testStartDate?: string; // ISO date string
  testEndDate?: string; // ISO date string

  // Time series CV enabled toggle
  cvEnabled: boolean; // Whether to use time series CV
  /** Opt into CV-metrics collection even when no tuning is configured. */
  includeCvMetrics?: boolean;

  // Time series CV parameters
  initial: number; // Initial training window
  assess: number; // Assessment window
  skip: number; // Gap between windows
  slices: number; // Number of CV slices
  cumulative: boolean; // Expanding (true) vs rolling (false) window

  // Units — per-field unit allows e.g. "1 year training, 3 months assessment"
  windowUnit: 'days' | 'weeks' | 'months' | 'years' | 'rows';
  initialUnit?: 'days' | 'weeks' | 'months' | 'years' | 'rows';
  assessUnit?: 'days' | 'weeks' | 'months' | 'years' | 'rows';
  skipUnit?: 'days' | 'weeks' | 'months' | 'years' | 'rows';
  autoDetectedUnit?: 'days' | 'business-daily' | 'weeks' | 'bi-weekly' | 'months' | 'quarterly' | 'years'; // Auto-detected from data frequency
  detectedFrequencyLabel?: string; // Human-readable detected frequency label
  frequencyOverride?: boolean; // User has manually overridden the detected frequency
  cvDetailCollapsed?: boolean; // Whether CV detail config is collapsed
}

// Workflow Execution History
export interface WorkflowHistoryEntry {
  id: string;
  name: string;
  timestamp: Date;
  status: 'completed' | 'failed' | 'cancelled';
  duration: number; // seconds
  numWorkflows: number;
  numModels: number;
  recipes: string[];
  models: string[];
  tuningMethod: string;
  /** The run's primary metric, kept so a restored run is ranked on it. */
  primaryMetric?: string;
  /** Variable shortlist that produced these formulas, when stamped at apply time. */
  shortlistId?: string;
  shortlistLabel?: string;
  bestModel?: string;
  bestMetric?: { name: string; value: number };
  errorMessage?: string; // WF-6: Error details for failed workflows
  workflowErrors?: Array<{ wflow_id: string; error: string; kind?: 'warning' | 'error' | string }>; // Per-workflow errors
}

// Conformal Prediction Types
export interface ConformalConfig {
  enabled: boolean;
  method: string;
  alpha: number;
  symmetry: boolean;
}

// Metric Weights
export interface MetricWeights {
  [metricId: string]: number;
}

// Execution Types
export interface ExecutionStatus {
  status: 'idle' | 'running' | 'completed' | 'failed' | 'cancelled';
  progress: number;
  currentWorkflow: string | null;
  currentFold: number;
  totalFolds: number;
  startTime: Date | null;
  endTime: Date | null;
  logs: string[];
  errors: string[];
  /** Workflows that failed in a run that otherwise completed. Absent when none did. */
  failures?: Array<{ wflowId: string; model: string; reason: string }>;
}

/** Prediction adjustments. Empty strings mean that adjustment is off. */
export interface PostprocessorSettings {
  clipLower: string;
  clipUpper: string;
  roundDigits: string;
  threshold: string;
  positiveClass: string;
  negativeClass: string;
  calibrate: string;
  calibrationProp: string;
  buffer: string;
}

export function emptyPostprocessorSettings(): PostprocessorSettings {
  return {
    clipLower: '',
    clipUpper: '',
    roundDigits: '',
    threshold: '',
    positiveClass: '',
    negativeClass: '',
    calibrate: '',
    calibrationProp: '',
    buffer: '',
  };
}

// Store Interface
export interface WorkflowState {
  // Files
  files: UploadedFile[];
  addFile: (file: UploadedFile) => void;
  updateFile: (id: string, updates: Partial<UploadedFile>) => void;
  removeFile: (id: string) => void;
  /**
   * C11: on app mount, `persist` restores `dataConfig.selectedFileId` +
   * `files` metadata from localStorage, but `parsedData` is deliberately
   * stripped (see `partialize`) — so the restored file has no columns/rows.
   * Wired into `onRehydrateStorage` below so it runs once, automatically,
   * right after the persisted store finishes hydrating (no dependency on
   * which workflow tab happens to be mounted). Re-fetches the dataset
   * preview from the backend by `selectedFileId`; if the backend no longer
   * has the file (404) it clears the stale dataset/roles config instead of
   * leaving the UI stuck on a dead file id.
   */
  rehydrateDataset: () => Promise<void>;

  // Data Configuration
  dataConfig: DataConfig;
  setDataConfig: (config: Partial<DataConfig>) => void;
  setColumnRole: (column: string, role: ColumnRole['role']) => void;
  /**
   * Apply a whole role list at once (a saved dataset's stored roles): the
   * date/outcome/group scalars, the vintage column of the as-of snapshot and
   * the recipe formulas' outcome, as setColumnRole does one column at a time.
   */
  applyColumnRoles: (roles: ColumnRole[], config?: Partial<DataConfig>) => void;
  toggleGroupExclusion: (group: string) => void;

  // Column Role Presets
  columnPresets: ColumnPreset[];
  saveColumnPreset: (name: string, datasetName: string) => void;
  loadColumnPreset: (presetId: string) => void;
  deleteColumnPreset: (presetId: string) => void;

  // Recipes
  recipes: RecipeConfig[];
  setRecipes: (recipes: RecipeConfig[]) => void;
  addRecipe: (recipe: RecipeConfig) => void;
  updateRecipe: (id: string, updates: Partial<RecipeConfig>) => void;
  removeRecipe: (id: string) => void;
  addStepToRecipe: (recipeId: string, step: StepConfig) => void;
  updateStepInRecipe: (recipeId: string, stepId: string, updates: Partial<StepConfig>) => void;
  removeStepFromRecipe: (recipeId: string, stepId: string) => void;
  reorderStepsInRecipe: (recipeId: string, fromIndex: number, toIndex: number) => void;

  // Models
  models: ModelConfig[];
  setModels: (models: ModelConfig[]) => void;
  addModel: (model: ModelConfig) => void;
  updateModel: (id: string, updates: Partial<ModelConfig>) => void;
  removeModel: (id: string) => void;
  updateModelParam: (modelId: string, paramName: string, updates: Partial<ModelParam>) => void;

  // Expected coefficient signs (R11) and untrained prediction adjustments (R16).
  modelConfig: {
    expectedSigns: Record<string, -1 | 0 | 1>;
    postprocessor: PostprocessorSettings;
  };
  setExpectedSign: (column: string, sign: -1 | 0 | 1 | null) => void;
  setPostprocessor: (updates: Partial<PostprocessorSettings>) => void;

  /** What-If PFI groups. Persisted with the rest of the workflow config. */
  importanceGroups: ImportanceGroup[];
  setImportanceGroups: (groups: ImportanceGroup[]) => void;

  // WorkflowSet
  workflowSetConfig: WorkflowSetConfig;
  setWorkflowSetConfig: (config: Partial<WorkflowSetConfig>) => void;

  // CV Configuration
  cvConfig: CVConfig;
  setCVConfig: (config: Partial<CVConfig>) => void;

  // Time Series Split Configuration
  timeSeriesSplitConfig: TimeSeriesSplitConfig;
  setTimeSeriesSplitConfig: (config: Partial<TimeSeriesSplitConfig>) => void;

  // Workflow History
  workflowHistory: WorkflowHistoryEntry[];
  addWorkflowHistory: (entry: WorkflowHistoryEntry) => void;
  clearWorkflowHistory: () => void;
  /** Replace the whole history (newest first); keeps the first 50 entries. */
  setWorkflowHistory: (entries: WorkflowHistoryEntry[]) => void;
  // HYDRATE: remove history entries by id (used when their backend results are
  // gone — HTTP 404 — so hydration stops re-requesting and re-spamming 404s).
  pruneWorkflowHistory: (ids: string[]) => void;

  /**
   * Currently tracked variable shortlist version (screening → Formula Grid).
   * Points at a `variable-shortlist` template id; versions of the same lineage
   * share familyId in the template store. Persisted so the builder remembers
   * which snapshot is in play across reloads.
   */
  activeShortlistId: string | null;
  setActiveShortlistId: (id: string | null) => void;

  /**
   * Columns from the last successful recipe bake (including `is_new` names).
   * Not recomputed on render — Recipe Studio / the shortlist panel write this
   * after an explicit bake. Cleared on workflow resets.
   */
  lastBakeColumns: LastBakeColumnSnapshot | null;
  setLastBakeColumns: (snapshot: LastBakeColumnSnapshot | null) => void;

  // Conformal Prediction
  conformalConfig: ConformalConfig;
  setConformalConfig: (config: Partial<ConformalConfig>) => void;

  // Metric Weights
  metricWeights: MetricWeights;
  setMetricWeights: (weights: MetricWeights) => void;

  // Execution
  executionStatus: ExecutionStatus;
  setExecutionStatus: (status: Partial<ExecutionStatus>) => void;
  startExecution: () => void;
  /** Append one line to the run log, reading the current log (never a stale copy). */
  appendExecutionLog: (line: string) => void;
  cancelExecution: () => void;
  resetExecution: () => void;

  // Run-orchestration handoff (Wave A shared contract). Another surface (e.g.
  // an "Apply & Run" button) calls `requestRun()`; the builder's Execute
  // effect observes `pendingRun`, auto-starts when the config is runnable (else
  // scrolls to Execute), then calls `clearPendingRun()`. Transient-only —
  // deliberately omitted from `partialize` so a stale flag never survives a
  // reload and silently re-triggers a run on hydration.
  pendingRun: boolean;
  requestRun: () => void;
  clearPendingRun: () => void;

  // Computed
  getSelectedFile: () => UploadedFile | undefined;
  getAvailableColumns: () => ParsedColumn[];
  getTotalWorkflows: () => number;
  getEstimatedGridSize: () => number;
  /**
   * Fit count of the configured run. `total` is what the run performs;
   * `uncapped` is the raw gridSize^params product; `capped` is true only when
   * an enforced Max Grid Size truncates a grid (`total < uncapped`).
   */
  getCappedFitInfo: () => {
    total: number;
    uncapped: number;
    capped: boolean;
    /** Fits per workflow and group: the CV folds the run performs, or 1 with no CV pass. */
    folds: number;
    /** Series a nested run fits separately; 1 for every other fit mode. */
    groups: number;
  };

  // Reset
  resetWorkflow: () => void;
  resetWorkflowForNewData: (keepFiles?: boolean) => void;
  resetWorkflowKeepData: () => void;
}

// ============================================
// Default Values
// ============================================

/**
 * Shared empty result for getAvailableColumns(). A fresh `[]` per call breaks
 * any `useWorkflowStore((s) => s.getAvailableColumns())` selector: zustand's
 * useSyncExternalStore sees a new snapshot every read and loops until React
 * throws "Maximum update depth exceeded" (hub Build panel with no data loaded).
 */
const EMPTY_COLUMNS: ParsedColumn[] = [];

const defaultNanHandling: NanHandlingConfig = {
  enabled: false,
  strategy: 'none',
  targetNanCount: 0,
  targetNanPercent: 0,
  trailingNanCount: 0,
  scatteredNanCount: 0,
  maxActualDate: null,
  affectedGroups: [],
};

const defaultDataConfig: DataConfig = {
  selectedFileId: null,
  columnRoles: [],
  dateColumn: null,
  outcomeColumn: null,
  groupColumn: null,
  excludedGroups: [],
  dateWindow: { trimToCommonStart: false, startDate: null, endDate: null },
  asOf: EMPTY_AS_OF,
  trainTestSplit: 0.8,
  splitType: 'time',
  nanHandling: defaultNanHandling,
};

const defaultWorkflowSetConfig: WorkflowSetConfig = {
  name: 'My Workflow',
  mode: 'cross',
  fitMode: 'standard',
  cvFolds: 5, // TUNING cross-validation folds (independent of walk-forward validation slices)
  tuningMethod: 'none',
  tuningGridSize: 10,
  tuningMaxIterations: 50, // Default max iterations for bayes/sim_anneal
  maxModelFits: 100, // WF-2: Default max model fits warning threshold
  maxGridSize: 50, // WF-2: Default max grid size warning threshold
  metrics: ['rmse', 'mae', 'rsq', 'smape'],  // Default metrics for CV evaluation
  primaryMetric: 'rmse',
  parallelWorkers: 1,
  randomSeed: 42,
  perGroupPrep: true, // POLICY (2026-06-04): default TRUE — prep each group's recipe independently so per-group statistics never leak across series. Users can disable it in the WorkflowSet panel.
  prePrepRecipes: false, // Default: false for WorkflowSet (matches library default)
  raceBurnIn: 4, // Default burn-in candidates for racing
  raceConfidence: 0.05, // Default confidence for ANOVA racing
  raceMinMargin: 0.05, // Default minimum margin for win/loss racing
  simAnnealRestart: true, // Default: enable restart for sim_anneal
  simAnnealCooling: 0.9, // Default cooling factor
  geneticPopulationSize: 50, // Default population size
  geneticCrossoverRate: 0.8, // Default crossover rate
  geneticMutationRate: 0.1, // Default mutation rate
  geneticEliteCount: 2, // Default elite count
  geneticSelection: 'tournament', // Default selection method
  geneticCrossover: 'uniform', // Default crossover method
  useRawEvaluator: false, // Enh 3: default off — opt-in fast path for simple formulas
  enforceMaxGridSize: true, // BE6: Default to enforcing max grid size
  // BE9: Advanced fitting options
  verbose: true, // Default: show progress (matches current hardcoded behavior)
  suppressWarnings: false, // Default: show warnings
  showProgress: false, // Default: verbose text over progress bar
  minGroupSize: 30, // Default: 30 (matches library default)
  allowPooledFallback: false, // Default: skip undersized groups (leak-safe)
  flattenFolds: false, // Default: off (matches library default)
};

const defaultCVConfig: CVConfig = {
  // Default to walk-forward / time-series resampling. The TrainTestSplitPanel
  // resolves its "Resampling method" to 'walk_forward' for any method that is
  // not 'vfold_cv' / 'group_vfold_cv', and writes exactly { method:
  // 'time_series_cv', params: {} } when the user picks walk-forward — so this
  // default makes a fresh config / reset start on walk-forward, matching that
  // explicit selection. The executor still drives time-series CV from
  // timeSeriesSplitConfig while cvEnabled (default true); this only affects the
  // disabled-CV fallback, where 'time_series_cv' is already a recognised type.
  method: 'time_series_cv',
  params: {},
};

const defaultTimeSeriesSplitConfig: TimeSeriesSplitConfig = {
  trainTestSplit: 0.8,
  splitType: 'time',
  useExplicitDates: false, // Use percentage by default
  trainStartDate: undefined,
  trainEndDate: undefined,
  testStartDate: undefined,
  testEndDate: undefined,
  cvEnabled: true, // CV enabled by default
  includeCvMetrics: false,
  initial: 12, // 12 months initial training window
  assess: 3, // 3 months assessment window
  skip: 1, // 1 month gap between windows
  slices: 5, // 5 CV slices
  cumulative: true, // Expanding window
  windowUnit: 'months', // Default to months (most common for business forecasting)
  autoDetectedUnit: undefined,
  detectedFrequencyLabel: undefined,
  frequencyOverride: false,
  cvDetailCollapsed: true, // BE3: Default collapsed
};

const defaultConformalConfig: ConformalConfig = {
  enabled: false,
  method: 'auto',
  alpha: 0.05,
  symmetry: true,
};

const defaultMetricWeights: MetricWeights = {
  rmse: 50,
  rsq: 30,
  mae: 20,
};

const defaultExecutionStatus: ExecutionStatus = {
  status: 'idle',
  progress: 0,
  currentWorkflow: null,
  currentFold: 0,
  totalFolds: 0,
  startTime: null,
  endTime: null,
  logs: [],
  errors: [],
};

// ============================================
// Store Implementation
// ============================================

/** Every recipe formula with its left-hand side (old outcome or placeholder) set to `outcome`. */
function withOutcome(recipes: RecipeConfig[], outcome: string): RecipeConfig[] {
  return recipes.map((recipe) => ({
    ...recipe,
    formula: recipe.formula.replace(/^\S+\s*~/, `${outcome} ~`),
  }));
}

/**
 * Keep the walk-forward default in step with date availability, so tabular /
 * no-date uploads are not blocked by cvEnabled:true (DASH-NODATE). `dateSet`
 * says a date role was just assigned.
 */
function splitForDate(
  split: TimeSeriesSplitConfig,
  nextDate: string | null,
  dateSet: boolean,
): TimeSeriesSplitConfig {
  if (!nextDate && split.cvEnabled) {
    return { ...split, cvEnabled: false, splitType: 'random' };
  }
  if (dateSet && nextDate && !split.cvEnabled && split.splitType === 'random') {
    // Restoring a date on a freshly auto-disabled tabular config brings
    // back the time-series defaults.
    return { ...split, cvEnabled: true, splitType: 'time' };
  }
  return split;
}

/** Mint an id not in `taken`, derived from `base` (`base-2`, `base-3`, ...). */
function uniqueId(taken: Set<string>, base: string): string {
  let n = 2;
  while (taken.has(`${base}-${n}`)) n += 1;
  return `${base}-${n}`;
}

/** Mint a model id not present in `models`, derived from `base` (`base-2`, `base-3`, ...). */
function uniqueModelId(models: ModelConfig[], base: string): string {
  return uniqueId(new Set(models.map((m) => m.id)), base);
}

/** Re-mint ids of later recipes and steps that repeat an earlier one. Step ids are
 *  unique across all recipes because they share the nextId counter. */
function dedupeRecipeIds(recipes: RecipeConfig[]): RecipeConfig[] {
  const taken = new Set<string>([
    ...recipes.map((r) => r.id),
    ...recipes.flatMap((r) => r.steps.map((s) => s.id)),
  ]);
  const seenRecipes = new Set<string>();
  const seenSteps = new Set<string>();
  const fresh = (seen: Set<string>, id: string) => {
    if (!seen.has(id)) {
      seen.add(id);
      return id;
    }
    const minted = uniqueId(taken, id);
    taken.add(minted);
    seen.add(minted);
    return minted;
  };
  return recipes.map((r) => ({
    ...r,
    id: fresh(seenRecipes, r.id),
    steps: r.steps.map((st) => ({ ...st, id: fresh(seenSteps, st.id) })),
  }));
}

/** Re-mint ids of later models that repeat an earlier id (heals persisted duplicates). */
function dedupeModelIds(models: ModelConfig[]): ModelConfig[] {
  const out: ModelConfig[] = [];
  for (const m of models) {
    out.push(out.some((o) => o.id === m.id) ? { ...m, id: uniqueModelId([...out, ...models], m.id) } : m);
  }
  return out;
}

// The state and every mutator, shared by the app's store and by any scoped
// instance (see createScopedWorkflowStore). Indented as an argument because it
// is the first argument of persist() below.
const workflowStateCreator: StateCreator<WorkflowState> =
    (set, get) => ({
      // Files
      files: [],
      addFile: (file) => set((state) => ({ files: [...state.files, file] })),
      updateFile: (id, updates) =>
        set((state) => ({
          files: state.files.map((f) => (f.id === id ? { ...f, ...updates } : f)),
        })),
      removeFile: (id) =>
        set((state) => ({
          files: state.files.filter((f) => f.id !== id),
          dataConfig:
            state.dataConfig.selectedFileId === id
              ? { ...state.dataConfig, selectedFileId: null }
              : state.dataConfig,
        })),

      // C11: reload rehydration. See interface doc comment above; triggered
      // from `onRehydrateStorage` so it fires once per app mount.
      rehydrateDataset: async () => {
        const state = get();
        const fileId = state.dataConfig.selectedFileId;
        if (!fileId) return;
        const file = state.files.find((f) => f.id === fileId);
        // Nothing to do if there's no persisted file row, or it already has
        // parsedData (e.g. rehydrate() was called more than once).
        if (!file || file.parsedData) return;

        try {
          const resp = await apiFetch(
            `${API_BASE_URL}${previewPath(fileId, 500, state.dataConfig)}`,
          );

          if (resp.status === 404) {
            // The backend no longer has this dataset (server restarted / file
            // cache cleared / dataset deleted). Clear the stale dataset+roles
            // config so the Data/Build sections fall back to a clean empty
            // state instead of showing a permanently broken file reference.
            get().resetWorkflowForNewData(false);
            return;
          }
          if (!resp.ok) return; // transient failure — leave state as-is; the
          // per-tab hydration effect / manual "Reload data" button remain
          // available as a retry path.

          const data = await resp.json();
          const columns: string[] = data.columns.map((c: { name: string }) => c.name);
          const dtypes: Record<string, string> = {};
          const columnInfo: ParsedColumn[] = data.columns.map(
            (c: { name: string; dtype: string; nullable: boolean; unique_count: number; sample_values: unknown[] }) => {
              dtypes[c.name] = c.dtype;
              return {
                name: c.name,
                dtype: c.dtype,
                nullCount: c.nullable ? 1 : 0, // Approximate; exact counts unavailable from preview
                uniqueCount: c.unique_count,
                sample: c.sample_values,
              };
            }
          );

          const parsedData: ParsedCSV = {
            columns,
            data: data.preview || [],
            dtypes,
            columnInfo,
            rowCount: data.rows,
            parseErrors: [],
            dateRanges: data.date_ranges || undefined,
            groupStats: data.group_stats || undefined,
          };

          get().updateFile(fileId, {
            parsedData,
            status: 'ready',
            rows: data.rows,
            columns: columns.length,
          });
        } catch {
          // Network error — leave state untouched. Do NOT wipe the user's
          // config on a transient failure; only a confirmed 404 does that.
        }
      },

      // Data Configuration
      dataConfig: defaultDataConfig,
      setDataConfig: (config) =>
        set((state) => ({ dataConfig: { ...state.dataConfig, ...config } })),
      setColumnRole: (column, role) =>
        set((state) => {
          const newRoles = state.dataConfig.columnRoles.map((r) => ({ ...r }));
          const existing = newRoles.find((r) => r.column === column);
          if (existing) existing.role = role;
          else newRoles.push({ column, role });

          // Date, outcome, and group are exclusive. The column just assigned
          // wins; any previous holder of that role becomes a predictor.
          if (role === 'date' || role === 'outcome' || role === 'group' || role === 'vintage') {
            for (const entry of newRoles) {
              if (entry.column !== column && entry.role === role) entry.role = 'predictor';
            }
          }

          const updates: Partial<DataConfig> = {
            columnRoles: newRoles,
            dateColumn: newRoles.find((r) => r.role === 'date')?.column ?? null,
            outcomeColumn: newRoles.find((r) => r.role === 'outcome')?.column ?? null,
            groupColumn: newRoles.find((r) => r.role === 'group')?.column ?? null,
            asOf: {
              vintageColumn: newRoles.find((r) => r.role === 'vintage')?.column ?? null,
              asOfDate: state.dataConfig.asOf?.asOfDate ?? null,
              selection: state.dataConfig.asOf?.selection ?? 'latest',
            },
          };

          // If outcome column is set, update recipe formulas to use actual column name
          const updatedRecipes =
            role === 'outcome' && column ? withOutcome(state.recipes, column) : state.recipes;

          return {
            dataConfig: { ...state.dataConfig, ...updates },
            recipes: updatedRecipes,
            timeSeriesSplitConfig: splitForDate(
              state.timeSeriesSplitConfig,
              updates.dateColumn ?? null,
              role === 'date',
            ),
          };
        }),

      applyColumnRoles: (roles, config = {}) =>
        set((state) => {
          const columnRoles = roles.map((entry) => ({ column: entry.column, role: entry.role }));
          const find = (role: ColumnRole['role']) =>
            columnRoles.find((entry) => entry.role === role)?.column ?? null;
          const outcomeColumn = find('outcome');
          const dateColumn = find('date');
          const asOf = { ...EMPTY_AS_OF, ...state.dataConfig.asOf, ...config.asOf };
          return {
            dataConfig: {
              ...state.dataConfig,
              ...config,
              columnRoles,
              dateColumn,
              outcomeColumn,
              groupColumn: find('group'),
              asOf: { ...asOf, vintageColumn: find('vintage') },
            },
            recipes: outcomeColumn ? withOutcome(state.recipes, outcomeColumn) : state.recipes,
            timeSeriesSplitConfig: splitForDate(
              state.timeSeriesSplitConfig,
              dateColumn,
              dateColumn !== null,
            ),
          };
        }),

      toggleGroupExclusion: (group) =>
        set((state) => {
          const excluded = state.dataConfig.excludedGroups;
          const newExcluded = excluded.includes(group)
            ? excluded.filter((g) => g !== group)
            : [...excluded, group];
          return {
            dataConfig: { ...state.dataConfig, excludedGroups: newExcluded },
          };
        }),

      // Column Role Presets
      columnPresets: [],
      saveColumnPreset: (name, datasetName) =>
        set((state) => ({
          columnPresets: [
            ...state.columnPresets,
            {
              id: `preset-${Date.now()}`,
              name,
              datasetName,
              columnRoles: [...state.dataConfig.columnRoles],
              dateColumn: state.dataConfig.dateColumn,
              outcomeColumn: state.dataConfig.outcomeColumn,
              groupColumn: state.dataConfig.groupColumn,
              excludedGroups: [...state.dataConfig.excludedGroups],
              createdAt: new Date().toISOString(),
            },
          ],
        })),
      loadColumnPreset: (presetId) =>
        set((state) => {
          const preset = state.columnPresets.find((p) => p.id === presetId);
          if (!preset) return {};

          // Filter column roles to only include columns that exist in current dataset
          const file = state.files.find((f) => f.id === state.dataConfig.selectedFileId);
          const availableCols = new Set(
            (file?.parsedData?.columnInfo || []).map((c) => c.name)
          );
          const filteredRoles = preset.columnRoles.filter((cr) => availableCols.has(cr.column));

          // Only apply key columns if they exist in current dataset
          const outcomeCol = preset.outcomeColumn && availableCols.has(preset.outcomeColumn) ? preset.outcomeColumn : state.dataConfig.outcomeColumn;
          const dateCol = preset.dateColumn && availableCols.has(preset.dateColumn) ? preset.dateColumn : state.dataConfig.dateColumn;
          const groupCol = preset.groupColumn && availableCols.has(preset.groupColumn) ? preset.groupColumn : state.dataConfig.groupColumn;

          // Update recipe formulas if outcome column changed
          let updatedRecipes = state.recipes;
          if (outcomeCol && outcomeCol !== state.dataConfig.outcomeColumn) {
            updatedRecipes = state.recipes.map((recipe) => {
              // Replace old outcome or placeholder with new outcome in formula
              const newFormula = recipe.formula.replace(/^\S+\s*~/, `${outcomeCol} ~`);
              return { ...recipe, formula: newFormula };
            });
          }

          return {
            dataConfig: {
              ...state.dataConfig,
              columnRoles: filteredRoles,
              dateColumn: dateCol,
              outcomeColumn: outcomeCol,
              groupColumn: groupCol,
              excludedGroups: preset.excludedGroups || [],
            },
            recipes: updatedRecipes,
          };
        }),
      deleteColumnPreset: (presetId) =>
        set((state) => ({
          columnPresets: state.columnPresets.filter((p) => p.id !== presetId),
        })),

      // Recipes
      recipes: [
        {
          id: 'recipe-1',
          name: 'Basic Recipe',
          formula: 'outcome ~ .',
          steps: [],
        },
      ],
      setRecipes: (recipes) => set({ recipes: dedupeRecipeIds(recipes) }),
      addRecipe: (recipe) =>
        set((state) => ({
          recipes: [
            ...state.recipes,
            state.recipes.some((r) => r.id === recipe.id)
              ? { ...recipe, id: uniqueId(new Set(state.recipes.map((r) => r.id)), recipe.id) }
              : recipe,
          ],
        })),
      updateRecipe: (id, updates) =>
        set((state) => ({
          recipes: state.recipes.map((r) => (r.id === id ? { ...r, ...updates } : r)),
        })),
      removeRecipe: (id) =>
        set((state) => ({
          recipes: state.recipes.filter((r) => r.id !== id),
        })),
      addStepToRecipe: (recipeId, step) =>
        set((state) => {
          const taken = new Set(state.recipes.flatMap((r) => r.steps.map((s) => s.id)));
          const placed = taken.has(step.id) ? { ...step, id: uniqueId(taken, step.id) } : step;
          return {
            recipes: state.recipes.map((r) =>
              r.id === recipeId ? { ...r, steps: [...r.steps, placed] } : r
            ),
          };
        }),
      updateStepInRecipe: (recipeId, stepId, updates) =>
        set((state) => ({
          recipes: state.recipes.map((r) =>
            r.id === recipeId
              ? {
                  ...r,
                  steps: r.steps.map((s) => (s.id === stepId ? { ...s, ...updates } : s)),
                }
              : r
          ),
        })),
      removeStepFromRecipe: (recipeId, stepId) =>
        set((state) => ({
          recipes: state.recipes.map((r) =>
            r.id === recipeId
              ? { ...r, steps: r.steps.filter((s) => s.id !== stepId) }
              : r
          ),
        })),
      reorderStepsInRecipe: (recipeId, fromIndex, toIndex) =>
        set((state) => ({
          recipes: state.recipes.map((r) => {
            if (r.id !== recipeId) return r;
            const len = r.steps.length;
            // Bail out if either index is out of range or they're the same
            if (len === 0 || fromIndex < 0 || fromIndex >= len || toIndex < 0 || toIndex >= len || fromIndex === toIndex) {
              return r;
            }
            const newSteps = [...r.steps];
            const [removed] = newSteps.splice(fromIndex, 1);
            newSteps.splice(toIndex, 0, removed);
            return { ...r, steps: newSteps };
          }),
        })),

      // Models
      models: [
        {
          id: 'model-1',
          name: 'Linear Regression',
          type: 'linear_reg',
          engine: 'sklearn',
          params: [],
          enabled: true,
        },
      ],
      setModels: (models) => set({ models: dedupeModelIds(models) }),
      addModel: (model) =>
        set((state) => ({
          models: [
            ...state.models,
            state.models.some((m) => m.id === model.id)
              ? { ...model, id: uniqueModelId(state.models, model.id) }
              : model,
          ],
        })),
      updateModel: (id, updates) =>
        set((state) => ({
          models: state.models.map((m) => (m.id === id ? { ...m, ...updates } : m)),
        })),
      removeModel: (id) =>
        set((state) => ({
          models: state.models.filter((m) => m.id !== id),
        })),
      modelConfig: { expectedSigns: {}, postprocessor: emptyPostprocessorSettings() },
      setExpectedSign: (column, sign) =>
        set((state) => {
          const expectedSigns = { ...state.modelConfig.expectedSigns };
          if (sign === null) {
            delete expectedSigns[column];
          } else {
            expectedSigns[column] = sign;
          }
          return { modelConfig: { ...state.modelConfig, expectedSigns } };
        }),
      setPostprocessor: (updates) =>
        set((state) => ({
          modelConfig: {
            ...state.modelConfig,
            postprocessor: { ...state.modelConfig.postprocessor, ...updates },
          },
        })),
      importanceGroups: [],
      setImportanceGroups: (groups) => set({ importanceGroups: groups }),
      updateModelParam: (modelId, paramName, updates) =>
        set((state) => ({
          models: state.models.map((m) =>
            m.id === modelId
              ? {
                  ...m,
                  params: m.params.map((p) =>
                    p.name === paramName ? { ...p, ...updates } : p
                  ),
                }
              : m
          ),
        })),

      // WorkflowSet
      workflowSetConfig: defaultWorkflowSetConfig,
      setWorkflowSetConfig: (config) =>
        set((state) => ({
          workflowSetConfig: { ...state.workflowSetConfig, ...config },
        })),

      // CV Configuration
      cvConfig: defaultCVConfig,
      setCVConfig: (config) =>
        set((state) => ({
          cvConfig: { ...state.cvConfig, ...config },
        })),

      // Time Series Split Configuration
      timeSeriesSplitConfig: defaultTimeSeriesSplitConfig,
      setTimeSeriesSplitConfig: (config) =>
        set((state) => ({
          timeSeriesSplitConfig: { ...state.timeSeriesSplitConfig, ...config },
        })),

      // Workflow History
      workflowHistory: [],
      addWorkflowHistory: (entry) =>
        set((state) => ({
          workflowHistory: [entry, ...state.workflowHistory].slice(0, 50), // Keep last 50 entries
        })),
      clearWorkflowHistory: () => set({ workflowHistory: [] }),
      setWorkflowHistory: (entries) => set({ workflowHistory: entries.slice(0, 50) }),
      // HYDRATE: drop history entries whose ids are in the provided set. Used by
      // resultsStore.hydrateFromHistory when a job's backend results 404 (gone),
      // so we never re-request them on the next page load.
      pruneWorkflowHistory: (ids) =>
        set((state) => {
          if (!ids || ids.length === 0) return {};
          const remove = new Set(ids);
          const next = state.workflowHistory.filter((e) => !remove.has(e.id));
          if (next.length === state.workflowHistory.length) return {};
          return { workflowHistory: next };
        }),

      activeShortlistId: null,
      setActiveShortlistId: (id) => set({ activeShortlistId: id }),

      lastBakeColumns: null,
      setLastBakeColumns: (snapshot) => set({ lastBakeColumns: snapshot }),

      // Conformal Prediction
      conformalConfig: defaultConformalConfig,
      setConformalConfig: (config) =>
        set((state) => ({
          conformalConfig: { ...state.conformalConfig, ...config },
        })),

      // Metric Weights
      metricWeights: defaultMetricWeights,
      setMetricWeights: (weights) => set({ metricWeights: weights }),

      // Execution
      executionStatus: defaultExecutionStatus,
      setExecutionStatus: (status) =>
        set((state) => ({
          executionStatus: { ...state.executionStatus, ...status },
        })),
      startExecution: () =>
        set({
          executionStatus: {
            ...defaultExecutionStatus,
            status: 'running',
            startTime: new Date(),
          },
        }),
      appendExecutionLog: (line) =>
        set((state) => ({
          executionStatus: {
            ...state.executionStatus,
            logs: [...state.executionStatus.logs, line],
          },
        })),
      cancelExecution: () =>
        set((state) => ({
          executionStatus: {
            ...state.executionStatus,
            status: 'cancelled',
            endTime: new Date(),
          },
        })),
      resetExecution: () => set({ executionStatus: defaultExecutionStatus }),

      // Run-orchestration handoff (Wave A). `requestRun` raises a one-shot flag
      // the builder's Execute effect consumes exactly once; `clearPendingRun`
      // lowers it. Not persisted (see partialize) so it never survives a reload.
      pendingRun: false,
      requestRun: () => set({ pendingRun: true }),
      clearPendingRun: () => set({ pendingRun: false }),

      // Computed
      getSelectedFile: () => {
        const state = get();
        return state.files.find((f) => f.id === state.dataConfig.selectedFileId);
      },
      getAvailableColumns: () => {
        const file = get().getSelectedFile();
        return file?.parsedData?.columnInfo || EMPTY_COLUMNS;
      },
      getTotalWorkflows: () => {
        const state = get();
        const enabledRecipes = state.recipes.filter((r) => r.steps.length > 0 || r.formula);
        const enabledModels = state.models.filter((m) => m.enabled);

        if (state.workflowSetConfig.mode === 'cross') {
          return Math.max(enabledRecipes.length, 1) * enabledModels.length;
        }
        return Math.min(Math.max(enabledRecipes.length, 1), enabledModels.length);
      },
      // The fit count the run performs, mirroring the backend:
      //  - fits = workflows × folds × groups: the folds of the chosen split (1
      //    when no cross-validation pass runs) and, for a nested fit, one set
      //    per group (utils/fitEstimate.ts);
      //  - a nested run with a search tunes once on folds pooled across the
      //    groups and then refits each group with the chosen values, so its
      //    search is not multiplied by the groups;
      //  - a grid is truncated to maxGridSize only when the limit is enforced
      //    (the backend samples the grid down only then);
      //  - Max Model Fits is a warning threshold, never a cap, so it does not
      //    enter the estimate;
      //  - the raw product is kept so the UI can show "limited from M".
      getCappedFitInfo: () => {
        const state = get();
        const enabledModels = state.models.filter((m) => m.enabled);
        const enabledRecipes = state.recipes.filter((r) => r.steps.length > 0 || r.formula);
        const nRecipes = Math.max(enabledRecipes.length, 1);
        const {
          tuningMethod,
          tuningGridSize,
          cvFolds,
          maxGridSize,
          enforceMaxGridSize,
          tuningMaxIterations,
          fitMode,
        } = state.workflowSetConfig;

        const anyTunable = enabledModels.some((m) => m.params.some((p) => p.tune));
        const split = state.timeSeriesSplitConfig;
        const { folds } = planFolds({
          cvEnabled: split.cvEnabled,
          slices: split.slices,
          includeCvMetrics: split.includeCvMetrics === true,
          cvMethod: state.cvConfig?.method,
          cvParams: state.cvConfig?.params,
          tuningFolds: cvFolds,
          tuningMethod,
          anyTunable,
          hasDateColumn: !!state.dataConfig.dateColumn,
        });
        const groups = planGroups(
          fitMode,
          state.dataConfig.groupColumn,
          state.getAvailableColumns(),
          state.dataConfig.excludedGroups,
        );
        // A search on a nested run is pooled: its fits are not repeated per
        // group, and each workflow is then refitted once for every group.
        const searching = anyTunable && tuningMethod !== 'none' && tuningMethod !== 'fit_resamples';
        const pooledSearch = searching && groups > 1;
        const perGroup = pooledSearch ? 1 : groups;
        const refits = pooledSearch ? enabledModels.length * nRecipes * groups : 0;
        const noWork = folds * perGroup;

        // Iterative methods scale by iterations/population, not by a grid
        // product, so no grid limit applies to them. They search only when a
        // parameter is marked to tune; with none marked the run evaluates each
        // workflow once per fold, which the grid branch below counts.
        if (tuningMethod === 'bayes' && anyTunable) {
          const maxIter = tuningMaxIterations || 50;
          const fits =
            enabledModels.length * maxIter * folds * nRecipes * perGroup + refits || noWork;
          return { total: fits, uncapped: fits, capped: false, folds, groups };
        }
        if (tuningMethod === 'genetic' && anyTunable) {
          const popSize = state.workflowSetConfig.geneticPopulationSize || 50;
          const maxGen = tuningMaxIterations || 25;
          const fits =
            enabledModels.length * popSize * maxGen * folds * nRecipes * perGroup + refits ||
            noWork;
          return { total: fits, uncapped: fits, capped: false, folds, groups };
        }

        // Grid / random: each model has its own independent grid — sum across
        // models, not multiply.
        const gridLimited = !!enforceMaxGridSize && maxGridSize > 0;
        let uncapped = 0;
        let total = 0;
        for (const model of enabledModels) {
          const tunableParams = model.params.filter((p) => p.tune);
          const rawGrid = tunableParams.length > 0
            ? Math.pow(tuningGridSize, tunableParams.length)
            : 1;
          // An enforced limit truncates the grid; a warn-only limit does not.
          const cappedGrid = tunableParams.length > 0 && gridLimited
            ? Math.min(rawGrid, maxGridSize)
            : rawGrid;
          uncapped += rawGrid * nRecipes * folds * perGroup;
          total += cappedGrid * nRecipes * folds * perGroup;
        }

        const safeUncapped = uncapped + (uncapped ? refits : 0) || noWork;
        const safeTotal = total + (total ? refits : 0) || noWork;
        return {
          total: safeTotal,
          uncapped: safeUncapped,
          capped: safeTotal < safeUncapped,
          folds,
          groups,
        };
      },

      getEstimatedGridSize: () => get().getCappedFitInfo().total,

      // Reset
      resetWorkflow: () =>
        set({
          files: [],
          dataConfig: defaultDataConfig,
          recipes: [
            {
              id: 'recipe-1',
              name: 'Basic Recipe',
              formula: 'outcome ~ .',
              steps: [],
            },
          ],
          models: [
            {
              id: 'model-1',
              name: 'Linear Regression',
              type: 'linear_reg',
              engine: 'sklearn',
              params: [],
              enabled: true,
            },
          ],
          modelConfig: { expectedSigns: {}, postprocessor: emptyPostprocessorSettings() },
          importanceGroups: [],
          workflowSetConfig: defaultWorkflowSetConfig,
          cvConfig: defaultCVConfig,
          timeSeriesSplitConfig: defaultTimeSeriesSplitConfig, // reset the split/walk-forward config too (parity with resetWorkflowForNewData / resetWorkflowKeepData)
          conformalConfig: defaultConformalConfig,
          metricWeights: defaultMetricWeights,
          executionStatus: defaultExecutionStatus,
          activeShortlistId: null,
          lastBakeColumns: null,
        }),

      // Reset workflow settings when new data is loaded (Items 1-3)
      // This clears column roles, recipe steps, and rebuilds the formula
      resetWorkflowForNewData: (keepFiles = true) =>
        set((state) => ({
          // Keep files if requested, otherwise clear them
          files: keepFiles ? state.files : [],
          // Reset data config - clear all column roles and special columns
          dataConfig: {
            ...defaultDataConfig,
            // Keep the selected file ID if we're keeping files
            selectedFileId: keepFiles ? state.dataConfig.selectedFileId : null,
          },
          // Reset recipes to default with empty formula (will be rebuilt when columns are assigned)
          recipes: [
            {
              id: 'recipe-1',
              name: 'Basic Recipe',
              formula: 'outcome ~ .', // Placeholder formula - rebuilt when outcome is set
              steps: [],
            },
          ],
          // Reset models to default - user must reconfigure for new data
          models: [
            {
              id: 'model-1',
              name: 'Linear Regression',
              type: 'linear_reg',
              engine: 'sklearn',
              params: [],
              enabled: true,
            },
          ],
          modelConfig: { expectedSigns: {}, postprocessor: emptyPostprocessorSettings() },
          importanceGroups: [],
          // Reset other configs to defaults
          workflowSetConfig: defaultWorkflowSetConfig,
          cvConfig: defaultCVConfig,
          timeSeriesSplitConfig: defaultTimeSeriesSplitConfig,
          conformalConfig: defaultConformalConfig,
          metricWeights: defaultMetricWeights,
          executionStatus: defaultExecutionStatus,
          activeShortlistId: null,
          lastBakeColumns: null,
        })),

      // Reset workflow config (recipes, models, tuning) but keep uploaded data and column roles
      resetWorkflowKeepData: () =>
        set((state) => {
          const outcome = state.dataConfig.outcomeColumn || 'outcome';
          const predictors = state.dataConfig.columnRoles
            .filter((cr) => cr.role === 'predictor')
            .map((cr) => cr.column);
          const rhs = predictors.length > 0 ? predictors.join(' + ') : '.';
          const formula = `${outcome} ~ ${rhs}`;

          return {
            recipes: [
              {
                id: 'recipe-1',
                name: 'Basic Recipe',
                formula,
                steps: [],
              },
            ],
            models: [
              {
                id: 'model-1',
                name: 'Linear Regression',
                type: 'linear_reg',
                engine: 'sklearn',
                params: [],
                enabled: true,
              },
            ],
            modelConfig: { expectedSigns: {}, postprocessor: emptyPostprocessorSettings() },
            importanceGroups: [],
            workflowSetConfig: defaultWorkflowSetConfig,
            cvConfig: defaultCVConfig,
            timeSeriesSplitConfig: defaultTimeSeriesSplitConfig,
            conformalConfig: defaultConformalConfig,
            metricWeights: defaultMetricWeights,
            executionStatus: defaultExecutionStatus,
            activeShortlistId: null,
            lastBakeColumns: null,
          };
        }),
    });

export const useWorkflowStore = create<WorkflowState>()(
  persist(
    workflowStateCreator,
    {
      name: 'workflow-storage',
      partialize: (state) => ({
        // Persist file metadata without parsedData (too large for localStorage)
        files: state.files.map(({ parsedData: _pd, ...meta }) => meta),
        dataConfig: state.dataConfig,
        recipes: state.recipes,
        models: state.models,
        modelConfig: state.modelConfig,
        importanceGroups: state.importanceGroups,
        workflowSetConfig: state.workflowSetConfig,
        cvConfig: state.cvConfig,
        timeSeriesSplitConfig: state.timeSeriesSplitConfig,
        workflowHistory: state.workflowHistory,
        conformalConfig: state.conformalConfig,
        metricWeights: state.metricWeights,
        columnPresets: state.columnPresets,
        activeShortlistId: state.activeShortlistId,
        lastBakeColumns: state.lastBakeColumns,
      }),
      // Deep merge persisted state with defaults so new fields (e.g. maxModelFits,
      // maxGridSize, tuningMaxIterations) are available even when hydrating from
      // localStorage that predates those additions.
      merge: (persistedState, currentState) => {
        // A level stored by an earlier version (`builderDepth`) is dropped here,
        // so it never re-enters the state or the next persisted snapshot.
        const { builderDepth: _legacyLevel, ...persisted } =
          (persistedState ?? {}) as Partial<WorkflowState> & { builderDepth?: unknown };
        const mergedWfConfig = { ...currentState.workflowSetConfig, ...(persisted.workflowSetConfig || {}) };
        // Migrate old default metrics: ['rmse'] -> full set
        if (mergedWfConfig.metrics && mergedWfConfig.metrics.length === 1 && mergedWfConfig.metrics[0] === 'rmse') {
          mergedWfConfig.metrics = currentState.workflowSetConfig.metrics;
        }
        return {
          ...currentState,
          ...persisted,
          models: dedupeModelIds(persisted.models ?? currentState.models),
          recipes: dedupeRecipeIds(persisted.recipes ?? currentState.recipes),
          dataConfig: {
            ...currentState.dataConfig,
            ...(persisted.dataConfig || {}),
            nanHandling: { ...currentState.dataConfig.nanHandling, ...((persisted.dataConfig as Partial<DataConfig>)?.nanHandling || {}) },
            dateWindow: {
              trimToCommonStart:
                (persisted.dataConfig as Partial<DataConfig>)?.dateWindow?.trimToCommonStart
                ?? currentState.dataConfig.dateWindow?.trimToCommonStart
                ?? false,
              startDate:
                (persisted.dataConfig as Partial<DataConfig>)?.dateWindow?.startDate
                ?? currentState.dataConfig.dateWindow?.startDate
                ?? null,
              endDate:
                (persisted.dataConfig as Partial<DataConfig>)?.dateWindow?.endDate
                ?? currentState.dataConfig.dateWindow?.endDate
                ?? null,
            },
            asOf: {
              vintageColumn:
                (persisted.dataConfig as Partial<DataConfig>)?.asOf?.vintageColumn
                ?? currentState.dataConfig.asOf?.vintageColumn
                ?? null,
              asOfDate:
                (persisted.dataConfig as Partial<DataConfig>)?.asOf?.asOfDate
                ?? currentState.dataConfig.asOf?.asOfDate
                ?? null,
              selection:
                (persisted.dataConfig as Partial<DataConfig>)?.asOf?.selection
                ?? currentState.dataConfig.asOf?.selection
                ?? 'latest',
            },
          },
          modelConfig: {
            expectedSigns: {
              ...currentState.modelConfig.expectedSigns,
              ...(persisted.modelConfig?.expectedSigns || {}),
            },
            postprocessor: {
              ...emptyPostprocessorSettings(),
              ...(persisted.modelConfig?.postprocessor || {}),
            },
          },
          workflowSetConfig: mergedWfConfig,
          cvConfig: { ...currentState.cvConfig, ...(persisted.cvConfig || {}) },
          timeSeriesSplitConfig: { ...currentState.timeSeriesSplitConfig, ...(persisted.timeSeriesSplitConfig || {}) },
          conformalConfig: { ...currentState.conformalConfig, ...(persisted.conformalConfig || {}) },
          lastBakeColumns: persisted.lastBakeColumns ?? currentState.lastBakeColumns ?? null,
          importanceGroups: persisted.importanceGroups ?? currentState.importanceGroups ?? [],
        };
      },
      // C11: fires once, right after the persisted store finishes hydrating
      // (i.e. on app mount) — kicks off the backend re-fetch for a persisted
      // `selectedFileId` whose `parsedData` was stripped from localStorage.
      onRehydrateStorage: () => (state, error) => {
        if (error || !state) return;
        void state.rehydrateDataset();
      },
    }
  )
);

/** The hook shape every workflow store instance satisfies (the app's and scoped ones). */
export type WorkflowStoreHook = UseBoundStore<StoreApi<WorkflowState>>;

// Heal column-role / scalar divergence after every dataConfig write,
// including rehydration. Idempotent: a consistent config returns null
// and does not set state again.
function healColumnRoles(store: WorkflowStoreHook): void {
  store.subscribe((state, prev) => {
    if (state.dataConfig === prev.dataConfig) return;
    const patch = reconcileColumnRoles(state.dataConfig);
    if (!patch) return;
    store.setState({
      dataConfig: { ...state.dataConfig, ...patch },
    });
  });
}
healColumnRoles(useWorkflowStore);

/**
 * A second, independent workflow store with the same state and mutators as
 * `useWorkflowStore`. A page that reuses the recipe components on state of its
 * own (the Recipes page) creates one and hands it to them through
 * `WorkflowStoreContext`, so nothing it does reaches the builder's store.
 * With `persistKey` only `recipes` is kept in localStorage under that key;
 * without it nothing is persisted.
 */
export function createScopedWorkflowStore(persistKey?: string): WorkflowStoreHook {
  const store: WorkflowStoreHook = persistKey
    ? create<WorkflowState>()(
        persist(workflowStateCreator, {
          name: persistKey,
          partialize: (state) => ({ recipes: state.recipes }),
          merge: (persistedState, currentState) => {
            const stored = (persistedState ?? {}) as { recipes?: unknown };
            return Array.isArray(stored.recipes) && stored.recipes.length > 0
              ? { ...currentState, recipes: dedupeRecipeIds(stored.recipes as RecipeConfig[]) }
              : currentState;
          },
        }),
      )
    : create<WorkflowState>()(workflowStateCreator);
  healColumnRoles(store);
  return store;
}
