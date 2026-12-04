/**
 * Configuration Import/Export Utilities
 * Allows expert users to save and load workflow configurations
 */

import type {
  RecipeConfig,
  ModelConfig,
  WorkflowSetConfig,
  CVConfig,
  TimeSeriesSplitConfig,
  ConformalConfig,
  MetricWeights,
  ColumnRole,
} from '../store/workflowStore';
import type { AsOfConfig } from '../services/asOf';

// ============================================
// Types
// ============================================

export interface ExportedConfig {
  version: string;
  exportedAt: string;
  name: string;
  description?: string;

  // Core configuration
  recipes: RecipeConfig[];
  models: ModelConfig[];
  workflowSetConfig: WorkflowSetConfig;

  // CV and time series settings
  cvConfig: CVConfig;
  timeSeriesSplitConfig: TimeSeriesSplitConfig;

  // Prediction settings
  conformalConfig: ConformalConfig;
  metricWeights: MetricWeights;

  // Data configuration (without file reference)
  columnRoles?: ColumnRole[];
  trainTestSplit?: number;
  splitType?: 'time' | 'random';
  asOf?: AsOfConfig;
}

export interface ImportResult {
  success: boolean;
  config?: ExportedConfig;
  errors: string[];
  warnings: string[];
}

// C3: a curated CONFIG_TEMPLATES preset projected into the unified template
// schema. `id` is derived deterministically from the preset name (so the same
// curated preset always folds in under the same id — dedupe-stable across
// reads) and `name`/`description` mirror the curated entry. `config` carries
// the original curated payload unchanged so the ConfigurationPanel apply path
// keeps its identical signature.
export interface CuratedPresetTemplate {
  id: string;
  name: string;
  description: string;
  config: ConfigTemplate['config'];
}

// Shape of a single curated CONFIG_TEMPLATES entry (named so the unified store
// can type its preset variant without re-deriving the inline object literal).
export interface ConfigTemplate {
  name: string;
  description: string;
  config: Partial<Omit<ExportedConfig, 'workflowSetConfig'>> & {
    workflowSetConfig?: Partial<WorkflowSetConfig>;
  };
}

// Current configuration schema version
const CONFIG_VERSION = '1.0.0';

// ============================================
// Export Functions
// ============================================

/**
 * Export current workflow configuration to JSON
 */
export function exportConfig(params: {
  recipes: RecipeConfig[];
  models: ModelConfig[];
  workflowSetConfig: WorkflowSetConfig;
  cvConfig: CVConfig;
  timeSeriesSplitConfig: TimeSeriesSplitConfig;
  conformalConfig: ConformalConfig;
  metricWeights: MetricWeights;
  columnRoles?: ColumnRole[];
  trainTestSplit?: number;
  splitType?: 'time' | 'random';
  asOf?: AsOfConfig;
  name?: string;
  description?: string;
}): ExportedConfig {
  return {
    version: CONFIG_VERSION,
    exportedAt: new Date().toISOString(),
    name: params.name || params.workflowSetConfig.name || 'Exported Configuration',
    description: params.description,
    recipes: params.recipes,
    models: params.models,
    workflowSetConfig: params.workflowSetConfig,
    cvConfig: params.cvConfig,
    timeSeriesSplitConfig: params.timeSeriesSplitConfig,
    conformalConfig: params.conformalConfig,
    metricWeights: params.metricWeights,
    columnRoles: params.columnRoles,
    trainTestSplit: params.trainTestSplit,
    splitType: params.splitType,
    asOf: params.asOf,
  };
}

/**
 * Convert configuration to JSON string
 */
export function configToJson(config: ExportedConfig): string {
  return JSON.stringify(config, null, 2);
}

/**
 * Download configuration as JSON file
 */
export function downloadConfig(config: ExportedConfig): void {
  const json = configToJson(config);
  const blob = new Blob([json], { type: 'application/json' });
  const url = URL.createObjectURL(blob);

  const link = document.createElement('a');
  link.href = url;
  link.download = `${sanitizeFilename(config.name)}_config.json`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

// ============================================
// Import Functions
// ============================================

/**
 * Parse and validate imported configuration JSON
 */
export function parseConfig(json: string): ImportResult {
  const errors: string[] = [];
  const warnings: string[] = [];

  // Try to parse JSON
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch {
    return {
      success: false,
      errors: ['Invalid JSON format. Please check the file contents.'],
      warnings: [],
    };
  }

  // Type check
  if (typeof parsed !== 'object' || parsed === null) {
    return {
      success: false,
      errors: ['Configuration must be a JSON object.'],
      warnings: [],
    };
  }

  const config = parsed as Record<string, unknown>;

  // Version check
  if (!config.version) {
    warnings.push('No version specified. Assuming compatible format.');
  } else if (typeof config.version === 'string') {
    const [major] = config.version.split('.');
    const [currentMajor] = CONFIG_VERSION.split('.');
    if (major !== currentMajor) {
      warnings.push(`Configuration version ${config.version} may not be fully compatible with current version ${CONFIG_VERSION}.`);
    }
  }

  // Required fields validation
  if (!config.recipes || !Array.isArray(config.recipes)) {
    errors.push('Missing or invalid "recipes" array.');
  }

  if (!config.models || !Array.isArray(config.models)) {
    errors.push('Missing or invalid "models" array.');
  }

  if (!config.workflowSetConfig || typeof config.workflowSetConfig !== 'object') {
    errors.push('Missing or invalid "workflowSetConfig" object.');
  }

  // Validate recipes
  if (Array.isArray(config.recipes)) {
    config.recipes.forEach((recipe, index) => {
      const r = recipe as Record<string, unknown>;
      if (!r.id) errors.push(`Recipe ${index + 1}: Missing "id" field.`);
      if (!r.name) errors.push(`Recipe ${index + 1}: Missing "name" field.`);
      if (!r.formula) warnings.push(`Recipe ${index + 1}: No formula specified.`);
    });
  }

  // Validate models
  if (Array.isArray(config.models)) {
    config.models.forEach((model, index) => {
      const m = model as Record<string, unknown>;
      if (!m.id) errors.push(`Model ${index + 1}: Missing "id" field.`);
      if (!m.name) errors.push(`Model ${index + 1}: Missing "name" field.`);
      if (!m.type) errors.push(`Model ${index + 1}: Missing "type" field.`);
      if (!m.engine) warnings.push(`Model ${index + 1}: No engine specified. Using default.`);
    });
  }

  // Validate workflowSetConfig
  if (config.workflowSetConfig && typeof config.workflowSetConfig === 'object') {
    const wsc = config.workflowSetConfig as Record<string, unknown>;
    if (wsc.tuningMethod && !isValidTuningMethod(wsc.tuningMethod as string)) {
      errors.push(`Invalid tuning method: ${wsc.tuningMethod}`);
    }
    if (wsc.fitMode && !isValidFitMode(wsc.fitMode as string)) {
      errors.push(`Invalid fit mode: ${wsc.fitMode}`);
    }
  }

  if (errors.length > 0) {
    return { success: false, errors, warnings };
  }

  // Build validated config
  const validatedConfig: ExportedConfig = {
    version: (config.version as string) || CONFIG_VERSION,
    exportedAt: (config.exportedAt as string) || new Date().toISOString(),
    name: (config.name as string) || 'Imported Configuration',
    description: config.description as string | undefined,
    recipes: normalizeRecipes(config.recipes as RecipeConfig[]),
    models: normalizeModels(config.models as ModelConfig[]),
    workflowSetConfig: normalizeWorkflowSetConfig(config.workflowSetConfig as Partial<WorkflowSetConfig>),
    cvConfig: normalizeCVConfig(config.cvConfig as Partial<CVConfig> | undefined),
    timeSeriesSplitConfig: normalizeTimeSeriesSplitConfig(config.timeSeriesSplitConfig as Partial<TimeSeriesSplitConfig> | undefined),
    conformalConfig: normalizeConformalConfig(config.conformalConfig as Partial<ConformalConfig> | undefined),
    metricWeights: normalizeMetricWeights(config.metricWeights as MetricWeights | undefined),
    columnRoles: config.columnRoles as ColumnRole[] | undefined,
    trainTestSplit: config.trainTestSplit as number | undefined,
    splitType: config.splitType as 'time' | 'random' | undefined,
    asOf: config.asOf as AsOfConfig | undefined,
  };

  return { success: true, config: validatedConfig, errors: [], warnings };
}

/**
 * Read configuration from uploaded file
 */
export function readConfigFile(file: File): Promise<ImportResult> {
  return new Promise((resolve) => {
    if (!file.name.endsWith('.json')) {
      resolve({
        success: false,
        errors: ['Please upload a JSON file.'],
        warnings: [],
      });
      return;
    }

    const reader = new FileReader();

    reader.onload = (e) => {
      const content = e.target?.result as string;
      resolve(parseConfig(content));
    };

    reader.onerror = () => {
      resolve({
        success: false,
        errors: ['Failed to read file. Please try again.'],
        warnings: [],
      });
    };

    reader.readAsText(file);
  });
}

// ============================================
// Normalization Functions
// ============================================

function normalizeRecipes(recipes: RecipeConfig[]): RecipeConfig[] {
  return recipes.map((recipe, index) => ({
    id: recipe.id || `recipe-imported-${index + 1}`,
    name: recipe.name || `Imported Recipe ${index + 1}`,
    formula: recipe.formula || 'outcome ~ .',
    steps: Array.isArray(recipe.steps) ? recipe.steps.map((step, stepIndex) => ({
      id: step.id || `step-imported-${index + 1}-${stepIndex + 1}`,
      type: step.type || 'unknown',
      name: step.name || step.type || 'Unknown Step',
      category: step.category || 'other',
      columns: step.columns || 'all_predictors',
      params: step.params || {},
      enabled: step.enabled !== false,
    })) : [],
  }));
}

function normalizeModels(models: ModelConfig[]): ModelConfig[] {
  return models.map((model, index) => ({
    id: model.id || `model-imported-${index + 1}`,
    name: model.name || `Imported Model ${index + 1}`,
    type: model.type || 'linear_reg',
    engine: model.engine || 'sklearn',
    params: Array.isArray(model.params) ? model.params.map(param => ({
      name: param.name,
      value: param.value,
      tune: param.tune || false,
      tuneRange: param.tuneRange,
      tuneScale: param.tuneScale,
    })) : [],
    enabled: model.enabled !== false,
  }));
}

// Expert tuning knobs are optional: undefined means "library default". A value
// that is not a valid number/enum for its knob is dropped (left unset) rather
// than coerced, so a bad import never becomes 0 or a garbage setting.
type KnobRule = { min: number; exclusiveMin?: boolean; integer?: boolean };
const TUNING_KNOB_RULES = {
  bayesNInitial: { min: 1, integer: true },
  bayesKappa: { min: 0, exclusiveMin: true },
  bayesXi: { min: 0 },
  bayesNoImprove: { min: 1, integer: true },
  simAnnealRestartAfter: { min: 1, integer: true },
  simAnnealInitialTemp: { min: 0, exclusiveMin: true },
  geneticNoImprove: { min: 1, integer: true },
  geneticTournamentSize: { min: 1, integer: true },
  geneticBlendAlpha: { min: 0 },
  geneticMutationScale: { min: 0, exclusiveMin: true },
} as const satisfies Record<string, KnobRule>;
const BAYES_ACQUISITIONS = ['ei', 'pi', 'ucb'] as const;
const COOLING_SCHEDULES = ['exponential', 'linear', 'logarithmic'] as const;

function knobNumber(value: unknown, rule: KnobRule): number | undefined {
  if (typeof value !== 'number' || !Number.isFinite(value)) return undefined;
  if (rule.integer && !Number.isInteger(value)) return undefined;
  if (rule.exclusiveMin ? value <= rule.min : value < rule.min) return undefined;
  return value;
}

function knobEnum<T extends string>(value: unknown, allowed: readonly T[]): T | undefined {
  return typeof value === 'string' && (allowed as readonly string[]).includes(value) ? (value as T) : undefined;
}

function normalizeWorkflowSetConfig(config: Partial<WorkflowSetConfig>): WorkflowSetConfig {
  return {
    name: config.name || 'Imported Workflow',
    mode: config.mode === 'individual' ? 'individual' : 'cross',
    fitMode: isValidFitMode(config.fitMode || '') ? config.fitMode as 'standard' | 'nested' | 'global' : 'standard',
    cvFolds: typeof config.cvFolds === 'number' ? Math.max(2, Math.min(20, config.cvFolds)) : 5,
    tuningMethod: isValidTuningMethod(config.tuningMethod || '') ? config.tuningMethod as WorkflowSetConfig['tuningMethod'] : 'grid',
    tuningGridSize: typeof config.tuningGridSize === 'number' ? Math.max(5, Math.min(50, config.tuningGridSize)) : 10,
    tuningMaxIterations: typeof config.tuningMaxIterations === 'number' ? Math.max(5, Math.min(100, config.tuningMaxIterations)) : 25,
    maxModelFits: typeof config.maxModelFits === 'number' ? Math.max(10, config.maxModelFits) : 100,
    maxGridSize: typeof config.maxGridSize === 'number' ? Math.max(5, config.maxGridSize) : 50,
    metrics: Array.isArray(config.metrics) && config.metrics.length > 0 ? config.metrics : ['rmse', 'rsq', 'mae'],
    primaryMetric: config.primaryMetric || 'rmse',
    parallelWorkers: typeof config.parallelWorkers === 'number'
      ? (config.parallelWorkers < 0 ? Math.max(-2, config.parallelWorkers) : Math.max(1, Math.min(16, config.parallelWorkers)))
      : 1,
    randomSeed: typeof config.randomSeed === 'number' ? Math.max(0, Math.min(99999, config.randomSeed)) : 42,
    perGroupPrep: config.perGroupPrep ?? true,
    prePrepRecipes: config.prePrepRecipes ?? false,
    raceBurnIn: config.raceBurnIn ?? 4,
    raceConfidence: config.raceConfidence ?? 0.05,
    raceMinMargin: config.raceMinMargin ?? 0.05,
    simAnnealRestart: config.simAnnealRestart ?? true,
    simAnnealCooling: config.simAnnealCooling ?? 0.9,
    geneticPopulationSize: config.geneticPopulationSize ?? 50,
    geneticCrossoverRate: config.geneticCrossoverRate ?? 0.8,
    geneticMutationRate: config.geneticMutationRate ?? 0.1,
    geneticEliteCount: config.geneticEliteCount ?? 2,
    geneticSelection: config.geneticSelection ?? 'tournament',
    geneticCrossover: config.geneticCrossover ?? 'uniform',
    bayesNInitial: knobNumber(config.bayesNInitial, TUNING_KNOB_RULES.bayesNInitial),
    bayesAcquisition: knobEnum(config.bayesAcquisition, BAYES_ACQUISITIONS),
    bayesKappa: knobNumber(config.bayesKappa, TUNING_KNOB_RULES.bayesKappa),
    bayesXi: knobNumber(config.bayesXi, TUNING_KNOB_RULES.bayesXi),
    bayesNoImprove: knobNumber(config.bayesNoImprove, TUNING_KNOB_RULES.bayesNoImprove),
    simAnnealRestartAfter: knobNumber(config.simAnnealRestartAfter, TUNING_KNOB_RULES.simAnnealRestartAfter),
    simAnnealInitialTemp: knobNumber(config.simAnnealInitialTemp, TUNING_KNOB_RULES.simAnnealInitialTemp),
    simAnnealCoolingSchedule: knobEnum(config.simAnnealCoolingSchedule, COOLING_SCHEDULES),
    geneticNoImprove: knobNumber(config.geneticNoImprove, TUNING_KNOB_RULES.geneticNoImprove),
    geneticTournamentSize: knobNumber(config.geneticTournamentSize, TUNING_KNOB_RULES.geneticTournamentSize),
    geneticBlendAlpha: knobNumber(config.geneticBlendAlpha, TUNING_KNOB_RULES.geneticBlendAlpha),
    geneticMutationScale: knobNumber(config.geneticMutationScale, TUNING_KNOB_RULES.geneticMutationScale),
    useRawEvaluator: config.useRawEvaluator ?? false,
    enforceMaxGridSize: config.enforceMaxGridSize ?? true,
    verbose: config.verbose ?? false,
    suppressWarnings: config.suppressWarnings ?? false,
    showProgress: config.showProgress ?? true,
    minGroupSize: config.minGroupSize ?? 30,
    allowPooledFallback: config.allowPooledFallback ?? false,
    flattenFolds: config.flattenFolds ?? false,
  };
}

function normalizeCVConfig(config?: Partial<CVConfig>): CVConfig {
  return {
    method: config?.method || 'vfold_cv',
    params: config?.params || { v: 5, repeats: 1 },
  };
}

function normalizeTimeSeriesSplitConfig(config?: Partial<TimeSeriesSplitConfig>): TimeSeriesSplitConfig {
  return {
    trainTestSplit: config?.trainTestSplit || 0.8,
    splitType: config?.splitType || 'time',
    useExplicitDates: config?.useExplicitDates || false,
    trainStartDate: config?.trainStartDate,
    trainEndDate: config?.trainEndDate,
    testStartDate: config?.testStartDate,
    testEndDate: config?.testEndDate,
    cvEnabled: config?.cvEnabled !== false,
    initial: config?.initial || 365,
    assess: config?.assess || 90,
    skip: config?.skip || 30,
    slices: config?.slices || 5,
    cumulative: config?.cumulative !== false,
    windowUnit: config?.windowUnit || 'days',
  };
}

function normalizeConformalConfig(config?: Partial<ConformalConfig>): ConformalConfig {
  return {
    enabled: config?.enabled || false,
    method: config?.method || 'auto',
    alpha: config?.alpha || 0.05,
    symmetry: config?.symmetry !== false,
  };
}

function normalizeMetricWeights(weights?: MetricWeights): MetricWeights {
  if (weights && typeof weights === 'object') {
    return weights;
  }
  return { rmse: 50, rsq: 30, mae: 20 };
}

// ============================================
// Validation Helpers
// ============================================

function isValidTuningMethod(method: string): boolean {
  return ['grid', 'bayes', 'race_anova', 'race_win_loss', 'sim_anneal', 'genetic', 'none'].includes(method);
}

function isValidFitMode(mode: string): boolean {
  return ['standard', 'nested', 'global'].includes(mode);
}

function sanitizeFilename(name: string): string {
  return name
    .replace(/[^a-z0-9]/gi, '_')
    .replace(/_+/g, '_')
    .replace(/^_|_$/g, '')
    .slice(0, 50) || 'config';
}

// ============================================
// Template Configurations
// ============================================

export const CONFIG_TEMPLATES: ConfigTemplate[] = [
  {
    name: 'Basic Time Series',
    description: 'Simple linear regression with time-based CV',
    config: {
      recipes: [{
        id: 'recipe-basic',
        name: 'Baseline Recipe',
        formula: 'outcome ~ .',
        steps: [],
      }],
      models: [{
        id: 'model-linear',
        name: 'Linear Regression',
        type: 'linear_reg',
        engine: 'sklearn',
        params: [],
        enabled: true,
      }],
      workflowSetConfig: {
        name: 'Basic Time Series',
        mode: 'cross',
        fitMode: 'standard',
        cvFolds: 5,
        tuningMethod: 'none',
        tuningGridSize: 10,
        tuningMaxIterations: 25,
        maxModelFits: 100,
        maxGridSize: 50,
        metrics: ['rmse', 'mae', 'rsq'],
        primaryMetric: 'rmse',
        parallelWorkers: 1,
      },
    },
  },
  {
    name: 'Multi-Model Comparison',
    description: 'Compare multiple models with grid search tuning',
    config: {
      recipes: [{
        id: 'recipe-feature',
        name: 'Feature Engineering',
        formula: 'outcome ~ .',
        steps: [
          { id: 'step-lag', type: 'lag', name: 'Add Lags', category: 'time_series', columns: 'all_predictors', params: { lags: [1, 7, 14] }, enabled: true },
          { id: 'step-normalize', type: 'normalize', name: 'Normalize', category: 'normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        ],
      }],
      models: [
        { id: 'model-lr', name: 'Linear Regression', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true },
        { id: 'model-rf', name: 'Random Forest', type: 'rand_forest', engine: 'sklearn', params: [
          { name: 'trees', value: 100, tune: true, tuneRange: [50, 500] },
          { name: 'min_n', value: 5, tune: true, tuneRange: [2, 20] },
        ], enabled: true },
        { id: 'model-xgb', name: 'XGBoost', type: 'boost_tree', engine: 'xgboost', params: [
          { name: 'trees', value: 100, tune: true, tuneRange: [50, 300] },
          { name: 'learn_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3], tuneScale: 'log' },
        ], enabled: true },
      ],
      workflowSetConfig: {
        name: 'Multi-Model Comparison',
        mode: 'cross',
        fitMode: 'standard',
        cvFolds: 5,
        tuningMethod: 'grid',
        tuningGridSize: 10,
        tuningMaxIterations: 25,
        maxModelFits: 100,
        maxGridSize: 50,
        metrics: ['rmse', 'mae', 'rsq', 'mape'],
        primaryMetric: 'rmse',
        parallelWorkers: 4,
      },
    },
  },
  {
    name: 'Panel Data (Grouped)',
    description: 'Nested modeling for multi-series forecasting',
    config: {
      recipes: [{
        id: 'recipe-panel',
        name: 'Panel Recipe',
        formula: 'outcome ~ .',
        steps: [],
      }],
      models: [{
        id: 'model-arima',
        name: 'Auto ARIMA',
        type: 'arima_reg',
        engine: 'auto_arima',
        params: [],
        enabled: true,
      }],
      workflowSetConfig: {
        name: 'Panel Forecasting',
        mode: 'cross',
        fitMode: 'nested',
        cvFolds: 3,
        tuningMethod: 'none',
        tuningGridSize: 10,
        tuningMaxIterations: 25,
        maxModelFits: 100,
        maxGridSize: 50,
        metrics: ['rmse', 'mape'],
        primaryMetric: 'rmse',
        parallelWorkers: 4,
      },
    },
  },
  {
    name: 'Bayesian Tuning',
    description: 'Advanced Bayesian optimization workflow',
    config: {
      recipes: [{
        id: 'recipe-advanced',
        name: 'Advanced Features',
        formula: 'outcome ~ .',
        steps: [
          { id: 'step-impute', type: 'impute_median', name: 'Impute Missing', category: 'imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
          { id: 'step-poly', type: 'poly', name: 'Polynomials', category: 'feature_engineering', columns: 'all_predictors', params: { degree: 2 }, enabled: true },
          { id: 'step-pca', type: 'pca', name: 'PCA', category: 'dimension_reduction', columns: 'all_numeric_predictors', params: { num_comp: 10 }, enabled: true },
        ],
      }],
      models: [{
        id: 'model-gbm',
        name: 'Gradient Boosting',
        type: 'boost_tree',
        engine: 'lightgbm',
        params: [
          { name: 'trees', value: 200, tune: true, tuneRange: [100, 1000] },
          { name: 'tree_depth', value: 6, tune: true, tuneRange: [3, 12] },
          { name: 'learn_rate', value: 0.05, tune: true, tuneRange: [0.001, 0.1], tuneScale: 'log' },
          { name: 'min_n', value: 10, tune: true, tuneRange: [5, 50] },
        ],
        enabled: true,
      }],
      workflowSetConfig: {
        name: 'Bayesian Tuning',
        mode: 'cross',
        fitMode: 'standard',
        cvFolds: 5,
        tuningMethod: 'bayes',
        tuningGridSize: 30,
        tuningMaxIterations: 25,
        maxModelFits: 100,
        maxGridSize: 50,
        metrics: ['rmse', 'mae', 'rsq'],
        primaryMetric: 'rmse',
        parallelWorkers: 4,
      },
      conformalConfig: {
        enabled: true,
        method: 'cv+',
        alpha: 0.05,
        symmetry: true,
      },
    },
  },
];

// ============================================
// C3: Curated-preset projection into the unified template store
// ============================================

/**
 * Derive a deterministic, stable id for a curated preset from its name. Curated
 * presets are code constants (not user-saved entries), so they must always fold
 * into the unified template read under the SAME id — otherwise a dedupe-by-id
 * read would duplicate them. Prefixed `preset-` so they never collide with the
 * user `tmpl-`/`wf-tmpl-`/`grp-` id spaces.
 */
export function curatedPresetId(name: string): string {
  const slug = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '');
  return `preset-${slug}`;
}

/**
 * Project the curated CONFIG_TEMPLATES into the unified template schema as
 * `preset`-tagged entries. This is the single read-through source the unified
 * template store folds in so the curated presets and the user-saved
 * recipe/workflow templates coexist under one key with NO preset lost. The
 * original curated `config` payload is carried through unchanged, so the
 * ConfigurationPanel apply path keeps its identical signature.
 */
export function getCuratedPresetTemplates(): CuratedPresetTemplate[] {
  return CONFIG_TEMPLATES.map((t) => ({
    id: curatedPresetId(t.name),
    name: t.name,
    description: t.description,
    config: t.config,
  }));
}
