/**
 * Code Generator for py-tidymodels
 *
 * Generates syntactically valid Python code from workflow store configuration.
 * Each section is generated independently so the LiveCodePreview can highlight
 * whichever section the user is currently editing.
 *
 * API conventions follow CLAUDE.md:
 *  - step_lag(lags=[1,7,14]) not lag=1
 *  - step_ewm(statistics=["mean","std"]) not statistic="mean"
 *  - step_normalize(["col1","col2"]) needs explicit column selector
 *  - exp_smoothing: trend/season must be None or "additive"/"multiplicative"
 *  - initial_time_split(date_column=...)
 */

import type {
  DataConfig,
  RecipeConfig,
  StepConfig,
  ModelConfig,
  WorkflowSetConfig,
  ConformalConfig,
  TimeSeriesSplitConfig,
  ColumnRole,
  PostprocessorSettings,
} from '../store/workflowStore';
import { getModelDefinition } from '../data/modelDefinitions';
import { postprocessorBody } from './postprocessorPayload';
import { formatTimeSeriesValue } from './timeSeriesFormatters';
import { asOfIsActive } from '../services/asOf';

// ============================================
// Types
// ============================================

export interface CodeSection {
  sectionId: string;
  title: string;
  code: string;
}

export interface GeneratedScript {
  sections: CodeSection[];
  fullCode: string;
}

// ============================================
// Helpers
// ============================================

/** Map frontend metric names to py_yardstick function names. */
const METRIC_NAME_MAP: Record<string, string> = {
  rsq: 'r_squared',
  adj_rsq: 'adjusted_r_squared',
  rsq_trad: 'rsq_trad',
};

function pyMetric(name: string): string {
  return METRIC_NAME_MAP[name] || name;
}

/** Format a Python value literal from a JS value. */
/**
 * A Python string literal for `value`. Backslashes, quotes, line breaks and
 * other control characters are escaped, so text that came from a file or a
 * typed name cannot end the literal and continue as code.
 */
/** True for a line break or another control character (C0, DEL, NEL, LS, PS). */
export function isControlCharacter(ch: string): boolean {
  const code = ch.codePointAt(0) ?? 0;
  return code < 0x20 || code === 0x7f || code === 0x85 || code === 0x2028 || code === 0x2029;
}

export function pyStr(value: unknown): string {
  const text = String(value ?? '');
  let out = '"';
  for (const ch of text) {
    const code = ch.codePointAt(0) ?? 0;
    if (ch === '\\') out += '\\\\';
    else if (ch === '"') out += '\\"';
    else if (ch === '\n') out += '\\n';
    else if (ch === '\r') out += '\\r';
    else if (ch === '\t') out += '\\t';
    else if (isControlCharacter(ch)) out += '\\u' + code.toString(16).padStart(4, '0');
    else out += ch;
  }
  return out + '"';
}

/**
 * `value` as the text of a one-line `#` comment: every line break and control
 * character becomes a space, so the comment cannot run on into a code line.
 */
export function pyCommentText(value: unknown): string {
  let out = '';
  for (const ch of String(value ?? '')) out += isControlCharacter(ch) ? ' ' : ch;
  return out.replace(/ {2,}/g, ' ').trim();
}

function pyVal(v: unknown): string {
  if (v === null || v === undefined) return 'None';
  if (v === true) return 'True';
  if (v === false) return 'False';
  if (typeof v === 'string') return pyStr(v);
  if (Array.isArray(v)) {
    return `[${v.map(pyVal).join(', ')}]`;
  }
  return String(v);
}

/** Convert a column selector constant to the Python equivalent.
 * Accepts three shapes:
 *   1. A plain string constant ('all_numeric' | 'all_predictors' | ...)
 *   2. An array of column names
 *   3. An object form from templates / backend: {type: 'all_outcomes'} or
 *      {type: 'specific', columns: ['x','y']}.
 * Previously hit a default stringify branch for the object form and emitted
 * `"[object Object]"` in Python (C-P3-1).
 */
export function pySelector(columns: StepConfig['columns']): string {
  if (Array.isArray(columns)) {
    return `[${columns.map(c => pyStr(c)).join(', ')}]`;
  }
  if (columns && typeof columns === 'object' && 'type' in columns) {
    const obj = columns as {
      type: string;
      columns?: string[];
      include_contains?: string[];
      include_starts_with?: string[];
      include_ends_with?: string[];
      exclude_contains?: string[];
      exclude_starts_with?: string[];
      exclude_ends_with?: string[];
      include_combine?: 'any' | 'all';
      ignore_case?: boolean;
    };
    if (obj.type === 'specific' && Array.isArray(obj.columns)) {
      return `[${obj.columns.map(c => pyStr(c)).join(', ')}]`;
    }
    // Feature-2: pattern_combo → a make_pattern_selector(...) call mirroring the
    // backend. Empty rule lists are omitted; the two toggles are emitted only
    // when non-default (combine="all" / ignore_case=True).
    if (obj.type === 'pattern_combo') {
      const kwargs: string[] = [];
      const ruleKeys = [
        'include_contains',
        'include_starts_with',
        'include_ends_with',
        'exclude_contains',
        'exclude_starts_with',
        'exclude_ends_with',
      ] as const;
      for (const key of ruleKeys) {
        const list = obj[key];
        if (Array.isArray(list) && list.length > 0) {
          kwargs.push(`${key}=[${list.map(c => pyStr(c)).join(', ')}]`);
        }
      }
      if (obj.include_combine === 'all') kwargs.push('include_combine="all"');
      if (obj.ignore_case === true) kwargs.push('ignore_case=True');
      return `make_pattern_selector(${kwargs.join(', ')})`;
    }
    return pySelector(obj.type as StepConfig['columns']);
  }
  // Each store name maps to the py_recipes selector of the SAME name, because
  // the backend (workflow_executor.resolve_selector_name) runs exactly that
  // selector: 'all_numeric' -> all_numeric() (INCLUDES the outcome) and
  // 'all_nominal' -> all_nominal(). Collapsing them to the *_predictors()
  // variants (the old behaviour) made the exported script exclude the outcome
  // where the dashboard run had included it, so the export did not reproduce
  // the run. all_numeric_predictors / all_nominal_predictors still map to
  // themselves.
  const selector = String(columns);
  switch (selector) {
    case 'all_numeric':
      return 'all_numeric()';
    case 'all_numeric_predictors':
      return 'all_numeric_predictors()';
    case 'all_predictors':
      return 'all_predictors()';
    case 'all_nominal':
      return 'all_nominal()';
    case 'all_nominal_predictors':
      return 'all_nominal_predictors()';
    case 'all_outcomes':
      return 'all_outcomes()';
    default:
      return pyStr(columns);
  }
}

const IMPORTABLE_SELECTORS = new Set([
  'all_numeric',
  'all_numeric_predictors',
  'all_predictors',
  'all_nominal',
  'all_nominal_predictors',
  'all_outcomes',
]);

/** The py_recipes.selectors name pySelector() emits for `columns`, or null. */
export function selectorImportName(columns: StepConfig['columns']): string | null {
  let name: unknown = columns;
  if (columns && typeof columns === 'object' && !Array.isArray(columns) && 'type' in columns) {
    name = (columns as { type: string }).type;
  }
  return typeof name === 'string' && IMPORTABLE_SELECTORS.has(name) ? name : null;
}

/** Build a Python keyword-argument string from a params dict, skipping defaults. */
function buildParams(params: Record<string, unknown>, skipKeys: string[] = []): string {
  return Object.entries(params)
    .filter(([k, v]) => v !== undefined && v !== '' && !skipKeys.includes(k))
    .map(([k, v]) => `${k}=${pyVal(v)}`)
    .join(', ');
}

// Map frontend step type names to actual Python method names
// These are convenience aliases in the UI that map to different core library methods
const STEP_NAME_MAP: Record<string, string> = {
  step_one_hot: 'step_dummy',   // step_one_hot → step_dummy(one_hot=True)
  step_spline: 'step_ns',       // step_spline → step_ns(df=N)
  step_ordinal: 'step_integer', // recipe_build.py: step_ordinal → step_integer(columns)
};

/**
 * Steps whose library signature has no `columns` / `column` / `date_column`
 * parameter at all. The codegen must NOT emit the selector for these — doing
 * so binds it to the wrong positional (e.g. `outcome`) and raises
 * `got multiple values for argument 'outcome'` (C-P4-1).
 */
const STEPS_WITHOUT_COLUMN_SELECTOR = new Set([
  // Supervised feature selection (outcome-first signatures)
  'step_boruta',
  'step_rfe',
  'step_vip',
  'step_select_permutation',
  'step_select_shap',
  'step_select_corr',
  'step_select_pcmci',
  'step_select_varlingam',
  'step_filter_anova',
  'step_filter_chisq',
  'step_filter_mutual_info',
  'step_filter_rf_importance',
  'step_filter_roc_auc',
  // Tree-based importance / explainability
  'step_eix',
  'step_safe',
  // Compositional / derivation steps that take their own spec dict
  'step_interact',
  'step_mutate',
  'step_ratio',
  // Financial/time-series steps that use date_col/close_col etc. instead
  'step_oscillators',
  'step_risk',
  'step_trend',
  'step_volatility',
  'step_volatility_ewm',
  'step_weight_time_decay',
  // Phase 2+3 feature-selection steps (outcome/params signatures, no columns arg)
  'step_select_autocorr_filter',
  'step_select_ts_stability',
  'step_select_fold_aware_importance',
  'step_select_block_permutation',
  'step_select_hsic_lasso',
  'step_select_domain_constraints',
  'step_select_for_model',
  'step_select_knockoff',
  'step_select_grouped',
  'step_select_corr_cluster',
  'step_select_ts_cv',
]);

/**
 * Steps whose selector is not called `columns`. Map step type → kwarg name.
 */
const SELECTOR_PARAM_BY_STEP: Record<string, string> = {
  step_bs: 'column',
  step_date: 'column',
  step_harmonic: 'column',
  step_ns: 'column',
  step_fourier: 'date_column',
};

// Map of step types that need special parameter handling
const STEP_PARAM_OVERRIDES: Record<string, (params: Record<string, unknown>) => string> = {
  step_one_hot: () => 'one_hot=True',  // Always inject one_hot=True for the one-hot alias
  step_spline: (p) => {
    // Map step_spline params to step_ns params (df= is the actual Python param name)
    const df = p.deg_free ?? p.df ?? 3;
    const rest = { ...p };
    delete rest.deg_free;
    delete rest.df;
    const extra = buildParams(rest);
    return `df=${pyVal(df)}${extra ? ', ' + extra : ''}`;
  },
  step_lag: (p) => {
    let lags: unknown = p.lags ?? p.lag ?? [1];
    // Coerce CSV string ("1,3,12") from a textbox into an int list so the
    // emitted call reads lags=[1,3,12], not lags="1,3,12" (C-P3-3).
    if (typeof lags === 'string') {
      lags = lags.split(',')
        .map(s => parseInt(s.trim(), 10))
        .filter(n => !isNaN(n));
    }
    const rest = { ...p };
    delete rest.lags;
    delete rest.lag;
    const extra = buildParams(rest);
    return `lags=${pyVal(lags)}${extra ? ', ' + extra : ''}`;
  },
  step_lead: (p) => {
    let leads: unknown = p.leads ?? p.lead ?? [1];
    if (typeof leads === 'string') {
      leads = leads.split(',')
        .map(s => parseInt(s.trim(), 10))
        .filter(n => !isNaN(n));
    }
    const rest = { ...p };
    delete rest.leads;
    delete rest.lead;
    const extra = buildParams(rest);
    return `leads=${pyVal(leads)}${extra ? ', ' + extra : ''}`;
  },
  step_ewm: (p) => {
    const stats = p.statistics ?? p.statistic ?? ['mean'];
    const rest = { ...p };
    delete rest.statistics;
    delete rest.statistic;
    const extra = buildParams(rest);
    return `statistics=${pyVal(stats)}${extra ? ', ' + extra : ''}`;
  },
  step_expanding: (p) => {
    const stats = p.statistics ?? p.statistic ?? ['mean'];
    const rest = { ...p };
    delete rest.statistics;
    delete rest.statistic;
    const extra = buildParams(rest);
    return `statistics=${pyVal(stats)}${extra ? ', ' + extra : ''}`;
  },
  step_stationary: (p) => {
    const test = p.test ?? p.method ?? 'adf';
    const rest = { ...p };
    delete rest.test;
    delete rest.method;
    const extra = buildParams(rest);
    return `test=${pyVal(test)}${extra ? ', ' + extra : ''}`;
  },
  // Phase 2+3 feature-selection steps
  step_select_autocorr_filter: (p) => {
    const lags = p.lags ?? [1, 2, 3];
    const threshold = p.threshold ?? 0.5;
    const rest = { ...p };
    delete rest.lags;
    delete rest.threshold;
    const extra = buildParams(rest);
    return `lags=${pyVal(lags)}, threshold=${pyVal(threshold)}${extra ? ', ' + extra : ''}`;
  },
  step_select_ts_stability: (p) => {
    const topN = p.top_n ?? 10;
    const freqThreshold = p.frequency_threshold ?? 0.7;
    const rest = { ...p };
    delete rest.top_n;
    delete rest.frequency_threshold;
    const extra = buildParams(rest);
    return `base_step=StepSelectFoldAwareImportance(top_n=${pyVal(topN)}), frequency_threshold=${pyVal(freqThreshold)}${extra ? ', ' + extra : ''}`;
  },
  step_select_fold_aware_importance: (p) => {
    const topN = p.top_n ?? 15;
    const guard = p.guard ?? 'holdout';
    const rest = { ...p };
    delete rest.top_n;
    delete rest.guard;
    const extra = buildParams(rest);
    return `top_n=${pyVal(topN)}, guard=${pyVal(guard)}${extra ? ', ' + extra : ''}`;
  },
  step_select_block_permutation: (p) => {
    const topN = p.top_n ?? 10;
    const blockSize = p.block_size ?? 20;
    const rest = { ...p };
    delete rest.top_n;
    delete rest.block_size;
    const extra = buildParams(rest);
    return `top_n=${pyVal(topN)}, block_size=${pyVal(blockSize)}${extra ? ', ' + extra : ''}`;
  },
  step_select_hsic_lasso: (p) => {
    const nFeatures = p.n_features ?? 10;
    const rest = { ...p };
    delete rest.n_features;
    const extra = buildParams(rest);
    return `n_features=${pyVal(nFeatures)}${extra ? ', ' + extra : ''}`;
  },
  step_select_domain_constraints: (p) => {
    const mustKeep = p.must_keep ?? null;
    const forbidden = p.forbidden ?? null;
    const rest = { ...p };
    delete rest.must_keep;
    delete rest.forbidden;
    const extra = buildParams(rest);
    return `must_keep=${pyVal(mustKeep)}, forbidden=${pyVal(forbidden)}${extra ? ', ' + extra : ''}`;
  },
  step_select_for_model: (p) => {
    const modelType = p.model_type ?? 'tree';
    const topN = p.top_n ?? null;
    const rest = { ...p };
    delete rest.model_type;
    delete rest.top_n;
    const extra = buildParams(rest);
    const topNPart = topN !== null ? `, top_n=${pyVal(topN)}` : '';
    return `model_type=${pyVal(modelType)}${topNPart}${extra ? ', ' + extra : ''}`;
  },
  step_select_knockoff: (p) => {
    const fdrLevel = p.fdr_level ?? 0.1;
    const rest = { ...p };
    delete rest.fdr_level;
    const extra = buildParams(rest);
    return `fdr_level=${pyVal(fdrLevel)}${extra ? ', ' + extra : ''}`;
  },
  step_select_grouped: (p) => {
    const groupCol = p.group_col ?? 'group';
    const topN = p.top_n ?? null;
    const rest = { ...p };
    delete rest.group_col;
    delete rest.top_n;
    const extra = buildParams(rest);
    const topNPart = topN !== null ? `, top_n=${pyVal(topN)}` : '';
    return `group_col=${pyVal(groupCol)}${topNPart}${extra ? ', ' + extra : ''}`;
  },
};

// ============================================
// Section Generators
// ============================================

/** Tuning methods that search hyperparameters (not 'none' / plain resampling). */
const SEARCH_METHODS = new Set<string>([
  'grid', 'random', 'bayes', 'race_anova', 'race_win_loss', 'sim_anneal', 'genetic',
]);

/**
 * True when the script runs a hyperparameter search: a search method is
 * selected AND at least one enabled model has a parameter marked to tune.
 * Otherwise the script evaluates the workflows across the folds as they are.
 */
function tuningIsActive(wfConfig: WorkflowSetConfig, models: ModelConfig[]): boolean {
  return (
    SEARCH_METHODS.has(wfConfig.tuningMethod) &&
    models.some((m) => m.enabled && m.params.some((p) => p.tune))
  );
}

/** Grid size of one model: levels ^ (number of tuned params). */
function rawGridSize(model: ModelConfig, levels: number): number {
  const n = model.params.filter((p) => p.tune).length;
  return n > 0 ? Math.pow(levels, n) : 0;
}

/** True when an enforced Max Grid Size cuts at least one model's grid. */
function gridIsTruncated(wfConfig: WorkflowSetConfig, models: ModelConfig[]): boolean {
  if (!wfConfig.enforceMaxGridSize || !(wfConfig.maxGridSize > 0)) return false;
  return models.some(
    (m) => m.enabled && rawGridSize(m, wfConfig.tuningGridSize) > wfConfig.maxGridSize,
  );
}

/**
 * True when the tuning section builds its grid with `grid_regular(...)`: every
 * grid-based search on a WorkflowSet (one grid per workflow), and a single
 * workflow whose grid is cut down by an enforced Max Grid Size.
 */
function gridUsesGridRegular(
  wfConfig: WorkflowSetConfig,
  models: ModelConfig[],
  recipes: RecipeConfig[],
): boolean {
  if (!tuningIsActive(wfConfig, models)) return false;
  const method = wfConfig.tuningMethod;
  if (method !== 'grid' && method !== 'race_anova' && method !== 'race_win_loss') return false;
  const useWorkflowSet = recipes.length > 1 || models.filter((m) => m.enabled).length > 1;
  return useWorkflowSet || gridIsTruncated(wfConfig, models);
}

/**
 * The import lines a set of recipes needs: `Recipe`, the selectors its enabled
 * steps name, and the step_eix helpers. Empty for no recipes.
 */
export function generateRecipeImports(recipes: RecipeConfig[]): string[] {
  const lines: string[] = [];
  if (recipes.length === 0) return lines;
  lines.push('from py_recipes import Recipe');
  // Collect selector imports
  const selectors = new Set<string>();
  for (const recipe of recipes) {
    for (const step of recipe.steps) {
      if (!step.enabled) continue;
      // Import exactly the selector pySelector() emits, for both the plain
      // string and the {type: '...'} object form, so the export never
      // references an un-imported name.
      const sel = selectorImportName(step.columns);
      if (sel) selectors.add(sel);
    }
  }
  if (selectors.size > 0) {
    lines.push(`from py_recipes.selectors import ${[...selectors].join(', ')}`);
  }
  // step_eix is exported as add_step(StepEIX(<unfitted booster>, fit_in_prep=True)).
  const eixEngines = new Set<string>();
  for (const recipe of recipes) {
    for (const step of recipe.steps) {
      if (step.enabled && step.type === 'step_eix') {
        eixEngines.add(String(step.params?.engine ?? 'xgboost').toLowerCase());
      }
    }
  }
  if (eixEngines.size > 0) {
    lines.push('from py_recipes.steps.interaction_detection import StepEIX');
    if (eixEngines.has('lightgbm')) lines.push('from lightgbm import LGBMRegressor');
    if ([...eixEngines].some(e => e !== 'lightgbm')) lines.push('from xgboost import XGBRegressor');
  }
  return lines;
}

export function generateImports(
  config: {
    models: ModelConfig[];
    recipes: RecipeConfig[];
    dataConfig: DataConfig;
    workflowSetConfig: WorkflowSetConfig;
    conformalConfig?: ConformalConfig;
    timeSeriesSplitConfig?: TimeSeriesSplitConfig;
  }
): CodeSection {
  const lines: string[] = [];
  const enabledModels = config.models.filter(m => m.enabled);
  const tuningMethod = config.workflowSetConfig.tuningMethod;
  const isTuned = tuningIsActive(config.workflowSetConfig, config.models);
  const useWorkflowSet = config.recipes.length > 1 || enabledModels.length > 1;
  // Prefer the time-series panel's splitType (single source) so imports match
  // the split/cv/forecast sections, which also prefer tsConfig.splitType.
  const isTS =
    (config.timeSeriesSplitConfig?.splitType ?? config.dataConfig.splitType) === 'time';
  const isNested = config.workflowSetConfig.fitMode === 'nested';
  const isGlobal = config.workflowSetConfig.fitMode === 'global';

  lines.push('import pandas as pd');
  lines.push('import numpy as np');
  lines.push('import json');
  if (asOfIsActive(config.dataConfig.asOf)) {
    lines.push('from py_backtest.vintage_utils import select_vintage');
  }
  lines.push('');

  // py-parsnip model imports
  const modelTypes = [...new Set(enabledModels.map(m => m.type))];
  if (modelTypes.length > 0) {
    lines.push(`from py_parsnip import ${modelTypes.join(', ')}`);
  }
  if (isTuned) {
    // tune() is a py_tune marker (TuneParameter placeholder), not a
    // py_parsnip export -- `from py_parsnip import tune` raises ImportError
    // immediately since py_parsnip has no such name. It is only used when the
    // script runs a search (see generateModel).
    lines.push('from py_tune import tune');
  }

  // py-recipes
  lines.push(...generateRecipeImports(config.recipes));

  // py-workflows
  lines.push('from py_workflows import Workflow');

  // py-workflowsets (if multiple recipes/models)
  if (config.recipes.length > 1 || enabledModels.length > 1) {
    lines.push('from py_workflowsets import WorkflowSet');
  }

  // py-rsample
  if (isTS) {
    lines.push('from py_rsample import initial_time_split');
    if (config.timeSeriesSplitConfig?.cvEnabled) {
      lines.push('from py_rsample import time_series_cv');
    }
  } else {
    lines.push('from py_rsample import initial_split');
    lines.push('from py_rsample import vfold_cv');
  }

  // py-tune. A WorkflowSet calls its own tune_*/fit_resamples methods, so the
  // free functions are imported only for a single workflow.
  if (isTuned) {
    lines.push('from py_tune import finalize_workflow');
    if (gridUsesGridRegular(config.workflowSetConfig, config.models, config.recipes)) {
      lines.push('from py_tune import grid_regular');
    }
    if (tuningMethod === 'grid') {
      if (!useWorkflowSet) lines.push('from py_tune import tune_grid');
    } else if (tuningMethod === 'bayes') {
      if (!useWorkflowSet) lines.push('from py_tune import tune_bayes');
      lines.push('from py_tune.bayes import BayesControl');
    } else if (tuningMethod === 'race_anova') {
      if (!useWorkflowSet) lines.push('from py_tune import tune_race_anova');
      lines.push('from py_tune.racing import RaceControl');
    } else if (tuningMethod === 'race_win_loss') {
      if (!useWorkflowSet) lines.push('from py_tune import tune_race_win_loss');
      lines.push('from py_tune.racing import RaceControl');
    } else if (tuningMethod === 'random') {
      if (!useWorkflowSet) lines.push('from py_tune import tune_random');
    } else if (tuningMethod === 'sim_anneal') {
      if (!useWorkflowSet) lines.push('from py_tune import tune_sim_anneal');
      lines.push('from py_tune.sim_anneal import SimAnnealControl');
    } else if (tuningMethod === 'genetic') {
      if (!useWorkflowSet) lines.push('from py_tune import tune_genetic');
      lines.push('from py_tune.genetic import GeneticControl');
    }
  } else if (!useWorkflowSet) {
    lines.push('from py_tune import fit_resamples');
  }

  // py-yardstick
  const metrics = config.workflowSetConfig.metrics.map(pyMetric);
  if (metrics.length > 0) {
    lines.push(`from py_yardstick import metric_set, ${metrics.join(', ')}`);
  }

  // Conformal
  if (config.conformalConfig?.enabled) {
    lines.push('# Conformal prediction intervals');
  }

  // Nested / global
  if (isNested || isGlobal) {
    // No extra import needed; fit_nested/fit_global are workflow methods
  }

  return { sectionId: 'imports', title: 'Imports', code: lines.join('\n') };
}

export function generateDataLoading(
  dataConfig: DataConfig,
  fileName?: string,
): CodeSection {
  const lines: string[] = [];
  const file = fileName || 'your_data.csv';

  lines.push(`df = pd.read_csv(${pyStr(file)})`);

  // Date parsing
  if (dataConfig.dateColumn) {
    lines.push(`df[${pyStr(dataConfig.dateColumn)}] = pd.to_datetime(df[${pyStr(dataConfig.dateColumn)}])`);
    lines.push(`df = df.sort_values(${pyStr(dataConfig.dateColumn)}).reset_index(drop=True)`);
  }

  // Column selection summary
  if (dataConfig.outcomeColumn) {
    lines.push(`\n# Outcome: ${pyCommentText(dataConfig.outcomeColumn)}`);
  }
  if (dataConfig.dateColumn) {
    lines.push(`# Date column: ${pyCommentText(dataConfig.dateColumn)}`);
  }
  if (dataConfig.groupColumn) {
    lines.push(`# Group column: ${pyCommentText(dataConfig.groupColumn)}`);
  }

  if (asOfIsActive(dataConfig.asOf) && dataConfig.asOf?.vintageColumn && dataConfig.asOf.asOfDate) {
    const parts = [
      `as_of_col=${pyVal(dataConfig.asOf.vintageColumn)}`,
      `vintage_date=${pyVal(dataConfig.asOf.asOfDate)}`,
      `vintage_selection=${pyVal(dataConfig.asOf.selection || 'latest')}`,
    ];
    if (dataConfig.dateColumn) parts.push(`date_column=${pyVal(dataConfig.dateColumn)}`);
    if (dataConfig.groupColumn) parts.push(`group_by=${pyVal(dataConfig.groupColumn)}`);
    lines.push(`df = select_vintage(df, ${parts.join(', ')})`);
  }

  return { sectionId: 'data', title: 'Data Loading', code: lines.join('\n') };
}

/**
 * Per-recipe structured code, split into the formula line (shown by default)
 * and the chained `.step_*` lines (collapsible). `generateRecipe` joins these
 * into the flat section; formula-first surfaces (e.g. the Recipe Configuration
 * plain-speak fallback) render the pieces directly so a recipe grid's per-step
 * code can stay collapsed until expanded.
 */
export interface RecipeCodeBlock {
  id: string;
  name: string;
  /** `recipe` for a lone recipe, else `recipe_<n>` — matches the flat section. */
  varName: string;
  formula: string;
  /** `Recipe("<formula>")` — the formula line shown up-front. */
  formulaLine: string;
  /** Chained `.step_*(...)` lines for the enabled steps (no leading indent). */
  stepLines: string[];
  /** Pandas statements for row-operation steps, applied to `df` before the recipe. */
  preLines?: string[];
}

/** Build a single enabled step's chained `.step_*(...)` line. */
/** Outcome column named on the left of a recipe formula ("y ~ ." -> "y"). */
function formulaOutcome(formula: string | undefined): string {
  const lhs = (formula ?? '').split('~')[0]?.trim();
  return lhs || 'outcome';
}

/**
 * step_eix export. The dashboard executor builds an UNFITTED booster from
 * engine / trees / tree_depth and adds StepEIX(..., fit_in_prep=True), so the
 * booster is fitted inside prep on the training split. Emit the same thing
 * (Recipe.step_eix itself needs a pre-fitted model, so it cannot reproduce it).
 */
function eixStepLine(params: Record<string, unknown>, outcome: string): string {
  const engine = String(params.engine ?? 'xgboost').toLowerCase();
  const trees = Math.round(Number(params.trees ?? 50));
  const depth = Math.round(Number(params.tree_depth ?? 3));
  const booster = engine === 'lightgbm'
    ? `LGBMRegressor(n_estimators=${trees}, max_depth=${depth}, random_state=0, n_jobs=1, verbose=-1)`
    : `XGBRegressor(n_estimators=${trees}, max_depth=${depth}, random_state=0, n_jobs=1)`;
  const topN = params.top_n;
  const parts = [
    `tree_model=${booster}`,
    `outcome=${pyVal(outcome)}`,
    `option=${pyVal(params.option ?? 'both')}`,
    `top_n=${topN === undefined || topN === null || topN === '' ? 'None' : Math.round(Number(topN))}`,
    `min_gain=${Number(params.min_gain ?? 0)}`,
    `create_interactions=${pyVal(params.create_interactions ?? true)}`,
    `keep_original_cols=${pyVal(params.keep_original_cols ?? false)}`,
    'fit_in_prep=True',
  ];
  return `.add_step(StepEIX(${parts.join(', ')}))`;
}

/** Column roles the recipe export may need (indicator steps take date/group columns). */
export interface RecipeCodeContext {
  dateColumn?: string;
  groupColumn?: string;
}

/** Explicit column names behind a step's selector, or [] for a dynamic selector. */
function explicitColumns(columns: StepConfig['columns']): string[] {
  if (Array.isArray(columns)) return columns.map(String);
  if (columns && typeof columns === 'object' && 'type' in columns) {
    const obj = columns as { type: string; columns?: string[] };
    if (obj.type === 'specific' && Array.isArray(obj.columns)) return obj.columns.map(String);
  }
  return [];
}

const isSet = (v: unknown): boolean => v !== undefined && v !== null && v !== '';
const num = (v: unknown, fallback: number): number => {
  const n = Number(v);
  return isSet(v) && Number.isFinite(n) ? n : fallback;
};

/**
 * Row operations the UI offers as steps. py_recipes has no such Recipe methods
 * and the dashboard backend rejects them, so the export applies the equivalent
 * pandas statement to `df` before the recipe instead of inventing a method.
 */
const ROW_OPERATION_STEPS = new Set([
  'step_filter',
  'step_slice',
  'step_arrange',
  'step_sample',
  'step_shuffle',
]);

function rowOperationLines(step: StepConfig): string[] {
  const p = step.params;
  const header = `# ${step.type}: row operation with no Recipe method, applied with pandas before the recipe`;
  switch (step.type) {
    case 'step_filter':
      return isSet(p.condition)
        ? [header, `df = df.query(${pyVal(String(p.condition))})`]
        : [header, '# (no filter condition set)'];
    case 'step_slice':
      return [header, `df = df.iloc[${Math.round(num(p.start, 0))}:${Math.round(num(p.end, 1000))}].reset_index(drop=True)`];
    case 'step_arrange': {
      const cols = explicitColumns(step.columns);
      return cols.length > 0
        ? [header, `df = df.sort_values(by=${pyVal(cols)}, ascending=${pyVal(!p.descending)}).reset_index(drop=True)`]
        : [header, '# (no sort columns selected)'];
    }
    case 'step_sample':
      return [header, `df = df.sample(n=${Math.round(num(p.size, 1000))}, replace=${pyVal(Boolean(p.replace))}).reset_index(drop=True)`];
    default: {
      const seed = isSet(p.seed) ? `, random_state=${Math.round(num(p.seed, 0))}` : '';
      return [header, `df = df.sample(frac=1${seed}).reset_index(drop=True)`];
    }
  }
}

/** kwargs for the financial single-indicator steps, mirroring recipe_build.py. */
function financialHead(step: StepConfig, ctx: RecipeCodeContext): { head: string[]; close: string | null } {
  const p = step.params;
  const cols = explicitColumns(step.columns);
  const date = isSet(p.date_col) ? String(p.date_col) : ctx.dateColumn;
  const close = isSet(p.close_col) ? String(p.close_col) : cols[0] ?? null;
  const group = isSet(p.group_col) ? String(p.group_col) : ctx.groupColumn;
  const head: string[] = [];
  if (date) head.push(`date_col=${pyVal(date)}`);
  if (close) head.push(`close_col=${pyVal(close)}`);
  if (group) head.push(`group_col=${pyVal(group)}`);
  return { head, close };
}

function financialStepLine(step: StepConfig, ctx: RecipeCodeContext): string {
  const p = step.params;
  const cols = explicitColumns(step.columns);
  const { head, close } = financialHead(step, ctx);
  const hi = isSet(p.high_col) ? String(p.high_col) : cols[1] ?? close;
  const lo = isSet(p.low_col) ? String(p.low_col) : cols[2] ?? close;
  const hiLo = (always: boolean): string[] => {
    const out: string[] = [];
    if (hi && (always || hi !== close)) out.push(`high_col=${pyVal(hi)}`);
    if (lo && (always || lo !== close)) out.push(`low_col=${pyVal(lo)}`);
    return out;
  };
  const period = (fallback: number) => Math.round(num(p.period, fallback));
  switch (step.type) {
    case 'step_macd':
      return `.step_oscillators(${[
        ...head,
        'rsi_periods=None',
        'macd=True',
        `macd_fast=${Math.round(num(p.fast_period, 12))}`,
        `macd_slow=${Math.round(num(p.slow_period, 26))}`,
        `macd_signal=${Math.round(num(p.signal_period, 9))}`,
      ].join(', ')})`;
    case 'step_rsi':
      return `.step_oscillators(${[...head, `rsi_periods=[${period(14)}]`, 'macd=False'].join(', ')})`;
    case 'step_bollinger':
      return `.step_volatility(${[
        ...head,
        'bbands=True',
        `bbands_period=${period(20)}`,
        `bbands_std=${num(p.std_dev, 2.0)}`,
        'atr=False',
      ].join(', ')})`;
    case 'step_atr':
      return `.step_volatility(${[
        ...head.filter(h => !h.startsWith('group_col')),
        ...hiLo(false),
        ...head.filter(h => h.startsWith('group_col')),
        'atr=True',
        `atr_periods=[${period(14)}]`,
        'bbands=False',
      ].join(', ')})`;
    default:
      return `.step_trend(${[
        ...head.filter(h => !h.startsWith('group_col')),
        ...hiLo(true),
        ...head.filter(h => h.startsWith('group_col')),
        'adx=True',
        `adx_periods=[${period(14)}]`,
      ].join(', ')})`;
  }
}

/**
 * Chained lines for UI-only step ids, mirroring the explicit branch each one
 * has in recipe_build.py. Returns null for steps handled by the generic path.
 */
function uiOnlyStepLines(step: StepConfig, outcome: string, ctx: RecipeCodeContext): string[] | null {
  const p = step.params;
  const sel = pySelector(step.columns);
  switch (step.type) {
    case 'step_sma':
      return [`.step_rolling(columns=${sel}, window=${Math.round(num(p.period ?? p.window, 20))}, stats=["mean"])`];
    case 'step_ema':
      return [`.step_ewm(columns=${sel}, span=${Math.round(num(isSet(p.span) ? p.span : p.period, 20))}, statistics=["mean"])`];
    case 'step_macd':
    case 'step_rsi':
    case 'step_bollinger':
    case 'step_atr':
    case 'step_adx':
      return [financialStepLine(step, ctx)];
    case 'step_target':
      return [`.step_target_encode(columns=${sel}, outcome=${pyVal(outcome)}, smooth=${pyVal(p.smooth ?? 'auto')})`];
    case 'step_bin':
      return [
        `.step_discretize(columns=${sel}, num_breaks=${Math.round(num(p.num_breaks ?? p.num_bins, 5))}, method=${pyVal(p.method ?? 'quantile')})`,
      ];
    case 'step_corr':
      return [`.step_select_corr(outcome=${pyVal(outcome)}, threshold=${num(p.threshold, 0.9)})`];
    case 'step_spline':
    case 'step_spline_b': {
      // step_ns / step_bs take ONE column; the backend loops over the resolved
      // columns, so the export emits one call per explicit column.
      const cols = explicitColumns(step.columns);
      const bs = step.type === 'step_spline_b';
      if (cols.length === 0) {
        return [`# ${step.type}: ${bs ? 'step_bs' : 'step_ns'} takes a single column; select explicit columns to export it`];
      }
      const df = Math.round(num(p.deg_free ?? p.df, bs ? 3 : 3));
      return cols.map(c =>
        bs
          ? `.step_bs(column=${pyVal(c)}, df=${df}, degree=${Math.round(num(p.degree, 3))})`
          : `.step_ns(column=${pyVal(c)}, df=${df})`,
      );
    }
    default:
      return null;
  }
}

function recipeStepLines(step: StepConfig, outcome: string, ctx: RecipeCodeContext): string[] {
  if (ROW_OPERATION_STEPS.has(step.type)) return [];
  return uiOnlyStepLines(step, outcome, ctx) ?? [recipeStepLine(step, outcome)];
}

function recipeStepLine(step: StepConfig, outcome = 'outcome'): string {
  if (step.type === 'step_eix') return eixStepLine(step.params, outcome);
  // Use special param builders for steps with known API quirks
  const override = STEP_PARAM_OVERRIDES[step.type];
  const paramsStr = override ? override(step.params) : buildParams(step.params);

  // Emit the selector as a kwarg (columns=..., column=..., date_column=...)
  // so it can't collide with the first library positional (outcome /
  // threshold / etc.) — C-P4-1. Skip entirely when the step has no
  // selector in its library signature.
  let selectorKwarg = '';
  if (!STEPS_WITHOUT_COLUMN_SELECTOR.has(step.type)) {
    const kwargName = SELECTOR_PARAM_BY_STEP[step.type] ?? 'columns';
    selectorKwarg = `${kwargName}=${pySelector(step.columns)}`;
  }

  const args = [selectorKwarg, paramsStr].filter(Boolean).join(', ');
  const pyStepName = STEP_NAME_MAP[step.type] ?? step.type;
  return `.${pyStepName}(${args})`;
}

function recipeShortlistComment(recipe: RecipeConfig): string | null {
  const p = recipe.sourceShortlist;
  if (!p) return null;
  const parts = [p.name, p.version ? `v${p.version}` : null, p.stage].filter(Boolean);
  return `# Variable shortlist: ${pyCommentText(parts.join(' · '))} [${pyCommentText(p.id)}]`;
}

export function generateRecipeBlocks(
  recipes: RecipeConfig[],
  ctx: RecipeCodeContext = {},
): RecipeCodeBlock[] {
  return recipes.map((recipe, idx) => ({
    id: recipe.id,
    name: recipe.name,
    varName: recipes.length === 1 ? 'recipe' : `recipe_${idx + 1}`,
    formula: recipe.formula,
    formulaLine: `Recipe(${pyStr(recipe.formula)})`,
    stepLines: recipe.steps
      .filter(s => s.enabled)
      .flatMap(s => recipeStepLines(s, formulaOutcome(recipe.formula), ctx)),
    preLines: recipe.steps
      .filter(s => s.enabled && ROW_OPERATION_STEPS.has(s.type))
      .flatMap(rowOperationLines),
  }));
}

export function generateRecipe(recipes: RecipeConfig[], ctx: RecipeCodeContext = {}): CodeSection {
  if (recipes.length === 0) {
    return { sectionId: 'recipe', title: 'Recipe (Preprocessing)', code: '# No recipes configured' };
  }

  const lines: string[] = [];
  generateRecipeBlocks(recipes, ctx).forEach((block, idx) => {
    if (idx > 0) lines.push('');
    for (const pre of block.preLines ?? []) lines.push(pre);
    lines.push(`# ${pyCommentText(block.name)}`);
    const shortlistLine = recipeShortlistComment(recipes[idx]);
    if (shortlistLine) lines.push(shortlistLine);
    lines.push(`${block.varName} = (`);
    lines.push(`    ${block.formulaLine}`);
    for (const stepLine of block.stepLines) {
      lines.push(`    ${stepLine}`);
    }
    lines.push(')');
  });

  return { sectionId: 'recipe', title: 'Recipe (Preprocessing)', code: lines.join('\n') };
}

/**
 * Model specifications. `searching` says whether the script runs a
 * hyperparameter search: only then does a parameter marked to tune become a
 * `tune()` placeholder. With tuning off (or the CV-only method) a marked
 * parameter is written with its value, or left to the engine default, because
 * a placeholder that no search fills in cannot be fitted.
 */
export function generateModel(models: ModelConfig[], searching = true): CodeSection {
  const enabledModels = models.filter(m => m.enabled);
  if (enabledModels.length === 0) {
    return { sectionId: 'model', title: 'Model Specifications', code: '# No models configured' };
  }

  const lines: string[] = [];

  enabledModels.forEach((model, idx) => {
    const varName = enabledModels.length === 1 ? 'model_spec' : `model_${idx + 1}`;

    if (idx > 0) lines.push('');
    lines.push(`# ${pyCommentText(model.name)}`);

    // Build model constructor params
    const modelDef = getModelDefinition(model.type);
    const paramParts: string[] = [];
    // 04-H4: treatment_col is executor plumbing (rename the chosen column to
    // `treatment` in the data), not a factory kwarg — emit the rename instead.
    const treatmentParam = model.params.find(p => p.name === 'treatment_col');
    const treatmentCol = treatmentParam?.value as string | undefined;
    if (treatmentCol && treatmentCol !== 'treatment') {
      lines.push(`# Causal engines require a binary 0/1 column literally named 'treatment'`);
      lines.push(`data = data.rename(columns={${pyVal(treatmentCol)}: "treatment"})`);
    }
    for (const p of model.params) {
      if (p.name === 'treatment_col') continue;
      const placeholder = p.tune && searching;
      if (p.value === undefined && !placeholder) continue;
      if (placeholder) {
        paramParts.push(`${p.name}=tune()`);
      } else {
        // Ensure integer params render without decimals in Python
        const paramType = modelDef?.params.find(pd => pd.name === p.name)?.type;
        const val = paramType === 'integer' && typeof p.value === 'number'
          ? String(Math.round(p.value))
          : pyVal(p.value);
        paramParts.push(`${p.name}=${val}`);
      }
    }
    const paramsStr = paramParts.join(', ');

    lines.push(`${varName} = ${model.type}(${paramsStr}).set_engine(${pyStr(model.engine)}).set_mode("regression")`);
  });

  return { sectionId: 'model', title: 'Model Specifications', code: lines.join('\n') };
}

/** The Model section's settings that apply to every workflow of a run. */
export interface ModelSectionConfig {
  expectedSigns: Record<string, -1 | 0 | 1>;
  postprocessor?: PostprocessorSettings;
}

/**
 * A class label as Python source, by the executor's rule: an integer-looking
 * label is an int (so it matches a 0/1 outcome), any other number a float,
 * everything else a string.
 */
function pyClassLabel(label: string): string {
  const text = label.trim();
  const n = Number(text);
  if (text !== '' && Number.isFinite(n)) return Number.isInteger(n) ? String(n) : String(n);
  return pyVal(text);
}

const pyNumOrNone = (v: number | null | undefined): string => (v == null ? 'None' : String(v));

/**
 * The `.add_expected_signs({...})` / `.add_postprocessor(...)` calls for the
 * Model section's settings, in the order the run applies them. Empty when
 * nothing is set. The postprocessor arguments come from the same mapping the
 * run payload uses (`postprocessorBody`), so the script and the run agree.
 */
export function modelAdjustmentCalls(modelConfig?: ModelSectionConfig): string[] {
  if (!modelConfig) return [];
  const calls: string[] = [];
  const signs = Object.entries(modelConfig.expectedSigns ?? {});
  if (signs.length > 0) {
    const body = signs.map(([column, sign]) => `${pyVal(column)}: ${sign}`).join(', ');
    calls.push(`.add_expected_signs({${body}})`);
  }
  const post = postprocessorBody(modelConfig.postprocessor);
  if (post) {
    const args: string[] = [];
    if (post.clip_lower != null || post.clip_upper != null) {
      args.push(`clip=(${pyNumOrNone(post.clip_lower)}, ${pyNumOrNone(post.clip_upper)})`);
    }
    if (post.round != null) args.push(`round=${post.round}`);
    if (post.threshold != null) args.push(`threshold=${post.threshold}`);
    if (post.positive_class != null) args.push(`positive_class=${pyClassLabel(post.positive_class)}`);
    if (post.negative_class != null) args.push(`negative_class=${pyClassLabel(post.negative_class)}`);
    if (post.calibrate != null) args.push(`calibrate=${pyVal(post.calibrate)}`);
    if (post.calibration_prop != null) args.push(`calibration_prop=${post.calibration_prop}`);
    if (post.buffer != null) args.push(`buffer=${post.buffer}`);
    calls.push(`.add_postprocessor(${args.join(', ')})`);
  }
  return calls;
}

/** Id of the workflow `WorkflowSet.from_cross` builds for a recipe x model pair. */
function workflowId(recipe: RecipeConfig, model: ModelConfig): string {
  return `${recipe.name}_${model.name}`;
}

export function generateWorkflow(
  recipes: RecipeConfig[],
  models: ModelConfig[],
  modelConfig?: ModelSectionConfig,
): CodeSection {
  const enabledModels = models.filter(m => m.enabled);
  const useWorkflowSet = recipes.length > 1 || enabledModels.length > 1;
  const adjustments = modelAdjustmentCalls(modelConfig);

  const lines: string[] = [];

  if (useWorkflowSet) {
    // One workflow per recipe x model pair, with the id "<recipe>_<model>".
    lines.push('wf_set = WorkflowSet.from_cross(');
    lines.push('    recipes={');
    recipes.forEach((recipe, idx) => {
      const varName = recipes.length === 1 ? 'recipe' : `recipe_${idx + 1}`;
      lines.push(`        ${pyVal(recipe.name)}: ${varName},`);
    });
    lines.push('    },');
    lines.push('    models={');
    enabledModels.forEach((model, idx) => {
      const varName = enabledModels.length === 1 ? 'model_spec' : `model_${idx + 1}`;
      lines.push(`        ${pyVal(model.name)}: ${varName},`);
    });
    lines.push('    }');
    lines.push(')');
    if (adjustments.length > 0) {
      lines.push('');
      lines.push('# Expected signs and prediction adjustments apply to every workflow');
      lines.push('for wf_id, wf in list(wf_set.workflows.items()):');
      lines.push(`    wf_set.workflows[wf_id] = wf${adjustments.join('')}`);
    }
  } else {
    const recipeVar = 'recipe';
    const modelVar = 'model_spec';
    lines.push('workflow = (');
    lines.push(`    Workflow()`);
    lines.push(`    .add_recipe(${recipeVar})`);
    lines.push(`    .add_model(${modelVar})`);
    for (const call of adjustments) lines.push(`    ${call}`);
    lines.push(')');
  }

  return { sectionId: 'workflow', title: 'Workflow', code: lines.join('\n') };
}

export function generateSplit(
  dataConfig: DataConfig,
  tsConfig?: TimeSeriesSplitConfig,
): CodeSection {
  const lines: string[] = [];
  // Prefer the time-series panel's splitType (single source); fall back to the
  // legacy DataConfig.splitType so existing behaviour is preserved.
  const splitType = tsConfig?.splitType ?? dataConfig.splitType;
  const isTS = splitType === 'time';
  const prop = tsConfig?.trainTestSplit ?? dataConfig.trainTestSplit;

  // Explicit-date split: emit initial_time_split(train_start=..., test_end=...)
  // to match the payload built in workflowExecutionService when
  // useExplicitDates is on and all four boundary dates are present. This mirrors
  // py_rsample.initial_time_split's explicit-date signature.
  const dates = tsConfig?.useExplicitDates
    ? [
        tsConfig.trainStartDate,
        tsConfig.trainEndDate,
        tsConfig.testStartDate,
        tsConfig.testEndDate,
      ]
    : [];
  const useExplicitDates =
    isTS && tsConfig?.useExplicitDates === true && dates.every((d) => !!d);

  if (useExplicitDates && tsConfig) {
    const args: string[] = ['df'];
    if (dataConfig.dateColumn) args.push(`date_column=${pyStr(dataConfig.dateColumn)}`);
    args.push(`train_start=${pyStr(tsConfig.trainStartDate)}`);
    args.push(`train_end=${pyStr(tsConfig.trainEndDate)}`);
    args.push(`test_start=${pyStr(tsConfig.testStartDate)}`);
    args.push(`test_end=${pyStr(tsConfig.testEndDate)}`);
    lines.push(`split = initial_time_split(${args.join(', ')})`);
  } else if (isTS) {
    const dateArg = dataConfig.dateColumn ? `, date_column=${pyStr(dataConfig.dateColumn)}` : '';
    lines.push(`split = initial_time_split(df, prop=${prop}${dateArg})`);
  } else {
    lines.push(`split = initial_split(df, prop=${prop})`);
  }

  lines.push('train_data = split.training()');
  lines.push('test_data = split.testing()');

  return { sectionId: 'split', title: 'Train/Test Split', code: lines.join('\n') };
}

export function generateCV(
  dataConfig: DataConfig,
  tsConfig?: TimeSeriesSplitConfig,
  wfConfig?: WorkflowSetConfig,
): CodeSection {
  const lines: string[] = [];
  const splitType = tsConfig?.splitType ?? dataConfig.splitType;
  const isTS = splitType === 'time';

  if (isTS && tsConfig?.cvEnabled) {
    // Mirror the run payload (workflowExecutionService): each window value is
    // unit-formatted via the SHARED formatter so the emitted Python matches what
    // actually runs. 'rows' stays a bare int; every other unit becomes a
    // "<n> <unit>" string (py_rsample.time_series_cv accepts both).
    const iUnit = tsConfig.initialUnit || tsConfig.windowUnit;
    const aUnit = tsConfig.assessUnit || tsConfig.windowUnit;
    const sUnit = tsConfig.skipUnit || tsConfig.windowUnit;
    const initialVal = formatTimeSeriesValue(tsConfig.initial, iUnit);
    const assessVal = formatTimeSeriesValue(tsConfig.assess, aUnit);
    const skipVal = formatTimeSeriesValue(tsConfig.skip, sUnit);

    const params: string[] = [
      'train_data',
      `initial=${pyVal(initialVal)}`,
      `assess=${pyVal(assessVal)}`,
      // Always emit skip= for round-trip fidelity — the payload sends it
      // unconditionally (unit-formatted), so the code must too.
      `skip=${pyVal(skipVal)}`,
    ];
    // Number of slices → slice_limit. The payload always sends `slices`, so the
    // code always emits slice_limit= to stay in lockstep.
    params.push(`slice_limit=${tsConfig.slices}`);
    // Always emit cumulative=True/False (expanding vs rolling window) to match
    // the payload, which always carries the boolean.
    params.push(`cumulative=${tsConfig.cumulative ? 'True' : 'False'}`);
    if (dataConfig.dateColumn) params.push(`date_column=${pyStr(dataConfig.dateColumn)}`);

    lines.push(`cv_folds = time_series_cv(${params.join(', ')})`);
  } else {
    const folds = wfConfig?.cvFolds ?? 5;
    const seed = wfConfig?.randomSeed ?? 42;
    lines.push(`cv_folds = vfold_cv(train_data, v=${folds}, seed=${seed})`);
  }

  return { sectionId: 'cv', title: 'Cross-Validation', code: lines.join('\n') };
}

/** `'name': {spec}` entries for one model's tuned params. */
function paramSpecEntries(model: ModelConfig): string[] {
  const modelDef = getModelDefinition(model.type);
  const entries: string[] = [];
  for (const p of model.params) {
    if (!p.tune) continue;
    const paramType = modelDef?.params.find(pd => pd.name === p.name)?.type;
    const [lo, hi] = p.tuneRange ?? [0.001, 1.0];
    const specParts = [`'range': (${lo}, ${hi})`];
    if (p.tuneScale === 'log') specParts.push(`'trans': 'log'`);
    if (paramType === 'integer') specParts.push(`'type': 'int'`);
    entries.push(`'${p.name}': {${specParts.join(', ')}},`);
  }
  return entries;
}

/**
 * Build the Python `param_info` dict literal (as source lines).
 *
 * Single workflow: the tuned params of its one model,
 *   param_info = {
 *       'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
 *   }
 *
 * WorkflowSet: one entry per workflow that has something to tune, keyed by
 * workflow id ("<recipe>_<model>"), each holding only that model's params.
 * A shared dict would hand every workflow the other models' parameters.
 *
 * Every tuning function needs this dict: an integer grid is expanded from it,
 * and the iterative searches read their ranges from it.
 */
function buildParamInfoLines(
  enabledModels: ModelConfig[],
  recipes: RecipeConfig[],
  useWorkflowSet: boolean,
): string[] {
  if (!useWorkflowSet) {
    const entries = enabledModels.flatMap(paramSpecEntries);
    return ['param_info = {', ...entries.map((e) => `    ${e}`), '}'];
  }
  const lines = ['# Search space of each workflow, keyed by workflow id ("<recipe>_<model>")', 'param_info = {'];
  for (const recipe of recipes) {
    for (const model of enabledModels) {
      const entries = paramSpecEntries(model);
      if (entries.length === 0) continue;
      lines.push(`    ${pyVal(workflowId(recipe, model))}: {`);
      for (const e of entries) lines.push(`        ${e}`);
      lines.push('    },');
    }
  }
  lines.push('}');
  return lines;
}

export function generateTuning(
  wfConfig: WorkflowSetConfig,
  models: ModelConfig[],
  recipes: RecipeConfig[],
): CodeSection {
  const enabledModels = models.filter(m => m.enabled);
  const hasTuning = enabledModels.some(m => m.params.some(p => p.tune));
  const useWorkflowSet = recipes.length > 1 || enabledModels.length > 1;
  const wfVar = useWorkflowSet ? 'wf_set' : 'workflow';
  const method = wfConfig.tuningMethod;
  const mappedMetrics = wfConfig.metrics.map(pyMetric);
  const metricsArg = mappedMetrics.length > 0
    ? `metrics=metric_set(${mappedMetrics.join(', ')})`
    : '';

  const lines: string[] = [];

  const nJobsArg = (wfConfig.parallelWorkers !== 1) ? `    n_jobs=${wfConfig.parallelWorkers},` : '';

  if (!hasTuning || !SEARCH_METHODS.has(method)) {
    // No search -- evaluate the workflow(s) across the folds as configured. A
    // WorkflowSet has its own fit_resamples method; the free function takes
    // one workflow.
    if (useWorkflowSet) {
      lines.push(`results = ${wfVar}.fit_resamples(`);
    } else {
      lines.push(`results = fit_resamples(`);
      lines.push(`    ${wfVar},`);
    }
    lines.push(`    resamples=cv_folds,`);
    if (metricsArg) lines.push(`    ${metricsArg},`);
    if (nJobsArg) lines.push(nJobsArg);
    lines.push(')');
    return { sectionId: 'tuning', title: 'FIT & EVALUATE (code)', code: lines.join('\n') };
  }

  // WorkflowSet exposes tune_grid()/tune_bayes()/tune_random()/
  // tune_race_anova()/tune_race_win_loss()/tune_sim_anneal()/tune_genetic()
  // as METHODS (no leading `workflow` arg) — call `wf_set.tune_grid(...)`
  // not `tune_grid(wf_set, ...)`, the latter fails since WorkflowSet has no
  // `.fit()`/`.preprocessor` for the free function to drive.
  const callTarget = useWorkflowSet ? `${wfVar}.tune_${method}` : null;

  // Every method gets an explicit search space: tune_grid needs it to expand
  // an integer grid, and the iterative searches read their ranges from it.
  lines.push(...buildParamInfoLines(enabledModels, recipes, useWorkflowSet));
  if (useWorkflowSet && enabledModels.some((m) => !m.params.some((p) => p.tune))) {
    lines.push('# A workflow whose model has nothing marked to tune is not part of the search,');
    lines.push('# so it is absent from `results` and from the ranking below.');
  }

  // Grid-based searches (grid, racing). A WorkflowSet takes one grid per
  // workflow; a single workflow takes the level count, unless an enforced Max
  // Grid Size cuts the grid down to a random sample of that many rows.
  const truncated = gridIsTruncated(wfConfig, models);
  const sampleSuffix = truncated
    ? `.sample(n=min(len(g), ${wfConfig.maxGridSize}), random_state=${wfConfig.randomSeed ?? 42})`
    : '';
  const hasUntunedModel = enabledModels.some((m) => !m.params.some((p) => p.tune));
  const gridKwarg = (): string => {
    if (useWorkflowSet) {
      lines.push('grid = {');
      lines.push(`    wf_id: grid_regular(spec, levels=${wfConfig.tuningGridSize})`);
      lines.push('    for wf_id, spec in param_info.items()');
      lines.push('}');
      if (truncated) {
        lines.push(`# Max Grid Size (enforced): keep at most ${wfConfig.maxGridSize} combinations per workflow`);
        lines.push(`grid = {wf_id: g${sampleSuffix} for wf_id, g in grid.items()}`);
      }
      if (method !== 'grid' && hasUntunedModel) {
        // tune_grid runs only the workflows that have a grid; the racing
        // methods look a grid up for every workflow of the set.
        lines.push('# Racing looks up a grid for every workflow; untuned ones get the level count');
        lines.push(`grid = {wf_id: grid.get(wf_id, ${wfConfig.tuningGridSize}) for wf_id in wf_set.workflow_ids}`);
      }
      return 'grid=grid,';
    }
    if (truncated) {
      lines.push(`g = grid_regular(param_info, levels=${wfConfig.tuningGridSize})`);
      lines.push(`# Max Grid Size (enforced): keep at most ${wfConfig.maxGridSize} combinations`);
      lines.push(`grid = g${sampleSuffix}`);
      return 'grid=grid,';
    }
    return `grid=${wfConfig.tuningGridSize},`;
  };

  // Emits either `results = wf_set.tune_X(\n    kwarg=...,\n)` (multi-model,
  // method-call syntax) or `results = tune_X(\n    workflow,\n    kwarg=...,\n)`
  // (single workflow, free-function syntax) depending on useWorkflowSet.
  const emitCall = (fnName: string, kwargLines: string[]) => {
    if (callTarget) {
      lines.push(`results = ${callTarget}(`);
    } else {
      lines.push(`results = ${fnName}(`);
      lines.push(`    ${wfVar},`);
    }
    for (const kw of kwargLines) lines.push(`    ${kw}`);
    lines.push(')');
  };

  if (method === 'grid') {
    const kwargs = [`resamples=cv_folds,`, gridKwarg()];
    // A WorkflowSet's grids are already expanded; a single workflow expands
    // its integer grid from param_info.
    if (!useWorkflowSet) kwargs.push('param_info=param_info,');
    if (metricsArg) kwargs.push(`${metricsArg},`);
    if (nJobsArg) kwargs.push(nJobsArg.trim());
    emitCall('tune_grid', kwargs);
  } else if (method === 'random') {
    const kwargs = [
      `resamples=cv_folds,`,
      `param_info=param_info,`,
      `size=${wfConfig.tuningGridSize},`,
    ];
    if (metricsArg) kwargs.push(`${metricsArg},`);
    if (nJobsArg) kwargs.push(nJobsArg.trim());
    emitCall('tune_random', kwargs);
  } else if (method === 'bayes') {
    const bayesParts = [`n_iter=${wfConfig.tuningMaxIterations}`];
    if (wfConfig.bayesNInitial !== undefined) bayesParts.push(`n_initial=${wfConfig.bayesNInitial}`);
    if (wfConfig.bayesAcquisition !== undefined) bayesParts.push(`acquisition='${wfConfig.bayesAcquisition}'`);
    if (wfConfig.bayesKappa !== undefined) bayesParts.push(`kappa=${wfConfig.bayesKappa}`);
    if (wfConfig.bayesXi !== undefined) bayesParts.push(`xi=${wfConfig.bayesXi}`);
    if (wfConfig.bayesNoImprove !== undefined) bayesParts.push(`no_improve=${wfConfig.bayesNoImprove}`);
    lines.push(`control = BayesControl(${bayesParts.join(', ')})`);
    const kwargs = [`resamples=cv_folds,`, `param_info=param_info,`];
    if (metricsArg) kwargs.push(`${metricsArg},`);
    kwargs.push('control=control,');
    if (nJobsArg) kwargs.push(nJobsArg.trim());
    emitCall('tune_bayes', kwargs);
  } else if (method === 'race_anova') {
    const ctrlParts: string[] = [];
    if (wfConfig.raceBurnIn !== 4) ctrlParts.push(`burn_in=${wfConfig.raceBurnIn}`);
    if (wfConfig.raceConfidence !== 0.05) ctrlParts.push(`alpha=${wfConfig.raceConfidence}`);
    lines.push(`control = RaceControl(${ctrlParts.join(', ')})`);
    const kwargs = [`resamples=cv_folds,`, gridKwarg(), `param_info=param_info,`];
    if (metricsArg) kwargs.push(`${metricsArg},`);
    kwargs.push('control=control,');
    if (nJobsArg) kwargs.push(nJobsArg.trim());
    emitCall('tune_race_anova', kwargs);
  } else if (method === 'race_win_loss') {
    const ctrlParts: string[] = [];
    if (wfConfig.raceBurnIn !== 4) ctrlParts.push(`burn_in=${wfConfig.raceBurnIn}`);
    // RaceControl has no margin field; the UI "race_min_margin" value IS alpha.
    if (wfConfig.raceMinMargin !== 0.05) ctrlParts.push(`alpha=${wfConfig.raceMinMargin}`);
    lines.push(`control = RaceControl(${ctrlParts.join(', ')})`);
    const kwargs = [`resamples=cv_folds,`, gridKwarg(), `param_info=param_info,`];
    if (metricsArg) kwargs.push(`${metricsArg},`);
    kwargs.push('control=control,');
    if (nJobsArg) kwargs.push(nJobsArg.trim());
    emitCall('tune_race_win_loss', kwargs);
  } else if (method === 'sim_anneal') {
    const ctrlParts: string[] = [];
    if (wfConfig.simAnnealRestartAfter !== undefined) ctrlParts.push(`restart_after=${wfConfig.simAnnealRestartAfter}`);
    else if (!wfConfig.simAnnealRestart) ctrlParts.push('restart_after=None');
    if (wfConfig.simAnnealInitialTemp !== undefined) ctrlParts.push(`initial_temp=${wfConfig.simAnnealInitialTemp}`);
    if (wfConfig.simAnnealCoolingSchedule !== undefined) ctrlParts.push(`cooling_schedule='${wfConfig.simAnnealCoolingSchedule}'`);
    if (wfConfig.simAnnealCooling !== 0.9) ctrlParts.push(`cooling_rate=${wfConfig.simAnnealCooling}`);
    ctrlParts.push('verbose=True');
    lines.push(`control = SimAnnealControl(${ctrlParts.join(', ')})`);
    // The iteration budget is a field of the control object, not an argument
    // of tune_sim_anneal.
    lines.push(`control.max_iter = ${wfConfig.tuningMaxIterations || 50}`);
    const kwargs = [
      `resamples=cv_folds,`,
      `param_info=param_info,`,
    ];
    if (metricsArg) kwargs.push(`${metricsArg},`);
    kwargs.push('control=control,');
    if (nJobsArg) kwargs.push(nJobsArg.trim());
    emitCall('tune_sim_anneal', kwargs);
  } else if (method === 'genetic') {
    const ctrlParts: string[] = [];
    if (wfConfig.geneticPopulationSize !== 50) ctrlParts.push(`population_size=${wfConfig.geneticPopulationSize}`);
    ctrlParts.push(`n_generations=${wfConfig.tuningMaxIterations || 25}`);
    if (wfConfig.geneticCrossoverRate !== 0.8) ctrlParts.push(`crossover_rate=${wfConfig.geneticCrossoverRate}`);
    if (wfConfig.geneticMutationRate !== 0.1) ctrlParts.push(`mutation_rate=${wfConfig.geneticMutationRate}`);
    if (wfConfig.geneticEliteCount !== 2) ctrlParts.push(`elite_count=${wfConfig.geneticEliteCount}`);
    if (wfConfig.geneticSelection !== 'tournament') ctrlParts.push(`selection_method='${wfConfig.geneticSelection}'`);
    if (wfConfig.geneticCrossover !== 'uniform') ctrlParts.push(`crossover_method='${wfConfig.geneticCrossover}'`);
    if (wfConfig.geneticNoImprove !== undefined) ctrlParts.push(`no_improve=${wfConfig.geneticNoImprove}`);
    if (wfConfig.geneticTournamentSize !== undefined) ctrlParts.push(`tournament_size=${wfConfig.geneticTournamentSize}`);
    if (wfConfig.geneticBlendAlpha !== undefined) ctrlParts.push(`blend_alpha=${wfConfig.geneticBlendAlpha}`);
    if (wfConfig.geneticMutationScale !== undefined) ctrlParts.push(`mutation_scale=${wfConfig.geneticMutationScale}`);
    ctrlParts.push('verbose=True');
    lines.push(`control = GeneticControl(${ctrlParts.join(', ')})`);
    const kwargs = [`resamples=cv_folds,`, `param_info=param_info,`];
    if (metricsArg) kwargs.push(`${metricsArg},`);
    kwargs.push('control=control,');
    // Enh 3: opt-in fast path. Only emitted when the user has flipped the
    // TuningConfigPanel toggle; keeps default behaviour stable.
    if (wfConfig.useRawEvaluator) {
      kwargs.push('use_raw_evaluator=True,');
    }
    if (nJobsArg) kwargs.push(nJobsArg.trim());
    emitCall('tune_genetic', kwargs);
  }

  return { sectionId: 'tuning', title: 'Tuning', code: lines.join('\n') };
}

export function generateExecution(
  wfConfig: WorkflowSetConfig,
  dataConfig: DataConfig,
  models: ModelConfig[],
  recipes: RecipeConfig[],
): CodeSection {
  const enabledModels = models.filter(m => m.enabled);
  const useWorkflowSet = recipes.length > 1 || enabledModels.length > 1;
  const fitMode = wfConfig.fitMode;
  const tuned = tuningIsActive(wfConfig, models);
  const metric = pyMetric(wfConfig.primaryMetric);
  const lines: string[] = [];
  // The workflow the final fit uses: the single workflow, or the set's best.
  let fitVar = 'workflow';

  if (useWorkflowSet) {
    // A WorkflowSet's results rank whole workflows; the best one is looked up
    // in the set by its id.
    lines.push('# Rank the workflows on the cross-validated metric');
    lines.push(`ranked = results.rank_results(metric=${pyStr(metric)})`);
    lines.push('print(ranked)');
    lines.push('');
    lines.push('# Best workflow');
    lines.push('best_id = ranked.iloc[0]["wflow_id"]');
    lines.push('best_workflow = wf_set[best_id]');
    if (tuned) {
      lines.push('# Fill its tune() placeholders with the best parameters found');
      lines.push(`best_params = results.get_fit(best_id).select_best(metric=${pyStr(metric)})`);
      lines.push('best_workflow = finalize_workflow(best_workflow, best_params)');
    }
    fitVar = 'best_workflow';
  } else {
    lines.push('# Best configuration');
    lines.push(`best = results.show_best(metric=${pyStr(metric)})`);
    lines.push('print(best)');
    if (tuned) {
      lines.push('');
      lines.push('# Fill the tune() placeholders with the best parameters found');
      lines.push(`best_params = results.select_best(metric=${pyStr(metric)})`);
      lines.push('final_workflow = finalize_workflow(workflow, best_params)');
      fitVar = 'final_workflow';
    }
  }

  lines.push('');

  if (fitMode === 'nested' && dataConfig.groupColumn) {
    lines.push('# Fit per-group models on full training data');
    lines.push(`final_fit = ${fitVar}.fit_nested(`);
    lines.push(`    train_data,`);
    lines.push(`    group_col=${pyStr(dataConfig.groupColumn)},`);
    lines.push(`    min_group_size=${wfConfig.minGroupSize ?? 30},`);
    lines.push(`    per_group_prep=${wfConfig.perGroupPrep === false ? 'False' : 'True'},`);
    lines.push(`    allow_pooled_fallback=${wfConfig.allowPooledFallback ? 'True' : 'False'},`);
    if (wfConfig.parallelWorkers !== 1) {
      lines.push(`    n_jobs=${wfConfig.parallelWorkers},`);
    }
    lines.push(')');
  } else if (fitMode === 'global' && dataConfig.groupColumn) {
    lines.push('# Fit global model on full training data');
    lines.push(`final_fit = ${fitVar}.fit_global(`);
    lines.push(`    train_data,`);
    lines.push(`    group_col=${pyStr(dataConfig.groupColumn)},`);
    if (wfConfig.parallelWorkers !== 1) {
      lines.push(`    n_jobs=${wfConfig.parallelWorkers},`);
    }
    lines.push(')');
  } else {
    lines.push('# Fit on full training data');
    lines.push(`final_fit = ${fitVar}.fit(train_data)`);
  }

  lines.push('');
  lines.push('# Predict on test data');
  lines.push('predictions = final_fit.predict(test_data)');

  return { sectionId: 'execution', title: 'Fit & Predict', code: lines.join('\n') };
}

export function generateEvaluation(
  wfConfig: WorkflowSetConfig,
  dataConfig?: DataConfig,
): CodeSection {
  const metrics = wfConfig.metrics;
  const lines: string[] = [];

  const pyMetrics = metrics.map(pyMetric);
  lines.push('# Evaluate predictions');
  if (pyMetrics.length > 0) {
    lines.push(`metrics_fn = metric_set(${pyMetrics.join(', ')})`);
  } else {
    lines.push('from py_yardstick import metric_set, rmse, r_squared, mae');
    lines.push('metrics_fn = metric_set(rmse, r_squared, mae)');
  }
  lines.push('');
  lines.push('# Extract outputs (split=train by default)');
  lines.push('outputs, coefficients, train_stats = final_fit.extract_outputs()');
  lines.push("train_stats = train_stats.copy()");
  lines.push("train_stats['split'] = train_stats.get('split', 'train')");
  lines.push('');

  // C2: parity with the dashboard executor — score the held-out test set too.
  const target = dataConfig?.outcomeColumn;
  if (target) {
    lines.push('# C2: test-split scoring — mirrors the dashboard executor.');
    lines.push('import pandas as pd');
    lines.push('from py_yardstick import metric_set, rmse, mae, r_squared');
    lines.push('');
    lines.push('test_preds = final_fit.predict(test_data)');
    lines.push('test_preds = test_preds.copy()');
    lines.push(`test_preds['actuals'] = test_data[${pyStr(target)}].values[-len(test_preds):]`);
    lines.push("test_preds['residuals'] = test_preds['actuals'] - test_preds['.pred']");
    lines.push("test_preds['split'] = 'test'");
    lines.push('');
    lines.push('_test_scorer = metric_set(rmse, mae, r_squared)');
    lines.push("test_stats = _test_scorer(test_preds['actuals'], test_preds['.pred'])");
    lines.push("test_stats['split'] = 'test'");
    lines.push('');
    lines.push('# Combine train + test stats so the DataFrame matches the dashboard.');
    lines.push('final_stats = pd.concat([train_stats, test_stats], ignore_index=True)');
    lines.push('print(final_stats)');
  } else {
    // Keep the historical behaviour when no target column is known.
    lines.push('final_stats = train_stats');
    lines.push('print(final_stats)');
  }

  return { sectionId: 'evaluation', title: 'Evaluation', code: lines.join('\n') };
}

// Autoregressive time-series model types that can extrapolate without
// needing future exogenous predictor values supplied via new_data.
const AUTOREGRESSIVE_MODEL_TYPES = new Set<string>([
  'naive_reg',
  'arima_reg',
  'sarimax_reg',
  'prophet_reg',
  'neural_prophet_reg',
  'exp_smoothing',
  'seasonal_reg',
  'varmax_reg',
  'tbats_reg',
  'theta_reg',
  'croston_reg',
  'stl_reg',
  'recursive_reg',
  'window_reg',
]);

/**
 * True when a formula's right-hand side names a predictor other than the date
 * column. `y ~ .` counts as having predictors (every remaining column is one),
 * so a univariate dataset written that way is treated conservatively.
 */
function formulaHasPredictors(formula: string | undefined, dateColumn: string | null | undefined): boolean {
  const rhs = (formula ?? '').split('~')[1];
  if (rhs === undefined) return true;
  const terms = rhs.split('+').map((t) => t.trim()).filter((t) => t !== '');
  return terms.some((t) => t !== '1' && t !== dateColumn);
}

export function generateForecasting(
  dataConfig: DataConfig,
  tsConfig?: TimeSeriesSplitConfig,
  models?: ModelConfig[],
  recipes?: RecipeConfig[],
): CodeSection {
  const isTS = (tsConfig?.splitType ?? dataConfig.splitType) === 'time';
  if (!isTS) {
    return { sectionId: 'forecast', title: 'Forecasting', code: '' };
  }

  const h = tsConfig?.assess ?? 3;
  const lines: string[] = [];

  // forecast(horizon=N) builds the future rows itself, which only works when
  // the model needs nothing but the date: every enabled model must be
  // autoregressive AND no recipe formula may name a predictor. With any
  // predictor in play the call fails ("Required base columns missing from
  // new_data"), so the script then carries the guidance as comments only.
  const enabledModels = (models ?? []).filter(m => m.enabled);
  const allAutoregressive =
    enabledModels.length === 0 || enabledModels.every(m => AUTOREGRESSIVE_MODEL_TYPES.has(m.type));
  const needsPredictors = (recipes ?? []).some((r) => formulaHasPredictors(r.formula, dataConfig.dateColumn));
  const canForecastFromDates = allAutoregressive && !needsPredictors;
  const dateCol = dataConfig.dateColumn ?? 'date';

  lines.push(`# Generate ${h}-step ahead forecast`);
  if (canForecastFromDates) {
    lines.push(`forecast_df = final_fit.forecast(horizon=${h})`);
    lines.push('print(forecast_df)');
  } else {
    lines.push(
      '# NOTE: this workflow uses predictors, so a forecast needs their future'
    );
    lines.push(
      '#       values. Supply them via new_data=..., or use an autoregressive'
    );
    lines.push(
      `#       model (recursive_reg, arima_reg, prophet_reg) with the formula "<outcome> ~ ${pyCommentText(dateCol)}".`
    );
    lines.push('# Example:');
    lines.push(
      `#   future_dates = pd.date_range(train_data[${pyStr(dateCol)}].max(), periods=${h + 1}, freq='MS')[1:]`
    );
    lines.push(
      `#   new_data = pd.DataFrame({${pyStr(dateCol)}: future_dates, 'predictor_1': [...], ...})`
    );
    lines.push(
      `#   forecast_df = final_fit.forecast(horizon=${h}, new_data=new_data)`
    );
    lines.push('#   print(forecast_df)');
  }

  return { sectionId: 'forecast', title: 'Forecasting', code: lines.join('\n') };
}

export function generateConformal(
  conformalConfig?: ConformalConfig,
): CodeSection {
  if (!conformalConfig?.enabled) {
    return { sectionId: 'conformal', title: 'Conformal Prediction', code: '' };
  }

  const pct = ((1 - conformalConfig.alpha) * 100).toFixed(0);
  const lines: string[] = [];

  lines.push(`# ${pct}% prediction intervals`);
  lines.push('intervals = final_fit.conformal_predict(');
  lines.push('    test_data,');
  lines.push(`    alpha=${conformalConfig.alpha},`);
  lines.push(`    method=${pyStr(conformalConfig.method)},`);
  lines.push(')');
  lines.push('print(intervals.head())');

  return { sectionId: 'conformal', title: 'Conformal Prediction', code: lines.join('\n') };
}

export function generateExportResults(
  workflowSetConfig: WorkflowSetConfig,
): CodeSection {
  const name = workflowSetConfig.name || 'My Workflow';
  const lines: string[] = [];

  lines.push('# Save results as JSON for dashboard import');
  lines.push('def _safe(val):');
  lines.push('    """Convert numpy/pandas types to JSON-serializable Python types."""');
  lines.push('    import numpy as _np');
  lines.push('    if isinstance(val, (float, _np.floating)):');
  lines.push('        return None if _np.isnan(val) else float(val)');
  lines.push('    if isinstance(val, (int, _np.integer)):');
  lines.push('        return int(val)');
  lines.push('    if isinstance(val, _np.bool_):');
  lines.push('        return bool(val)');
  lines.push('    if hasattr(val, "isoformat"):');
  lines.push('        return val.isoformat()');
  lines.push('    return val');
  lines.push('');
  lines.push('def _df_to_records(df):');
  lines.push('    return [{k: _safe(v) for k, v in row.items()} for row in df.to_dict(orient="records")]');
  lines.push('');
  lines.push('result_json = {');
  lines.push(`    "metadata": {"workflowName": ${pyVal(name)}},`);
  lines.push('    "outputs": _df_to_records(outputs),');
  // extract_outputs() binds stats to train_stats; final_stats is the concat of
  // train+test produced in the Evaluation section. Prefer final_stats when it
  // exists, fall back to train_stats to stay safe if the user regenerates.
  lines.push('    "stats": _df_to_records(final_stats if "final_stats" in dir() else train_stats),');
  lines.push('    "coefficients": _df_to_records(coefficients) if len(coefficients) > 0 else [],');
  lines.push('}');
  lines.push('');
  lines.push('with open("workflow_results.json", "w") as f:');
  lines.push('    json.dump(result_json, f)');
  lines.push('');
  lines.push('_stats_for_print = final_stats if "final_stats" in dir() else train_stats');
  lines.push('print(f"Saved {len(outputs)} output rows, {len(_stats_for_print)} stat rows, {len(coefficients)} coefficient rows")');
  lines.push('print("Import workflow_results.json into the dashboard via the Import button")');

  return { sectionId: 'export', title: 'Export Results for Dashboard', code: lines.join('\n') };
}

export function generateInterpretation(): CodeSection {
  const lines: string[] = [];

  lines.push('# SHAP explanations (methods on fitted workflow/model objects)');
  lines.push('shap_values = final_fit.explain(test_data)');
  lines.push('final_fit.explain_plot(test_data, plot_type="summary")');

  return { sectionId: 'interpret', title: 'Interpretability (SHAP)', code: lines.join('\n') };
}

export function generateReconciliation(
  dataConfig: DataConfig,
): CodeSection {
  if (!dataConfig.groupColumn) {
    return { sectionId: 'reconcile', title: 'Reconciliation', code: '' };
  }

  const lines: string[] = [];

  lines.push('# Hierarchical reconciliation');
  lines.push('from py_reconcile import HierarchySpec, reconcile');
  lines.push('from py_reconcile.methods import MinTrace');
  lines.push('');
  lines.push(`hierarchy = HierarchySpec.from_group_columns(df, [${pyStr(dataConfig.groupColumn)}])`);
  lines.push('reconciled = final_fit.reconcile(hierarchy, method=MinTrace("mint_shrink"))');
  lines.push('print(reconciled)');

  return { sectionId: 'reconcile', title: 'Reconciliation', code: lines.join('\n') };
}

// ============================================
// Formula Preview
// ============================================

/**
 * Generate a human-readable formula preview from the current data configuration.
 * Shows which columns are used as predictors vs excluded roles (date, group, id).
 * Especially useful for ARIMA/time series models where non-date predictor columns
 * become exogenous regressors.
 */
export function generateFormulaPreview(dataConfig: DataConfig): string {
  if (!dataConfig.outcomeColumn) return '';

  const target = dataConfig.outcomeColumn;

  // Collect predictor columns from column roles
  const excludedRoles = new Set<ColumnRole['role']>(['outcome', 'date', 'group', 'id', 'exclude']);
  const predictors: string[] = [];

  for (const cr of dataConfig.columnRoles) {
    if (!excludedRoles.has(cr.role) && cr.role === 'predictor') {
      predictors.push(cr.column);
    }
  }

  // If no explicit predictors assigned, use dot notation (all remaining columns)
  if (predictors.length === 0) {
    return `${target} ~ .`;
  }

  return `${target} ~ ${predictors.join(' + ')}`;
}

// ============================================
// Master Generator
// ============================================

export interface FullScriptConfig {
  dataConfig: DataConfig;
  recipes: RecipeConfig[];
  models: ModelConfig[];
  workflowSetConfig: WorkflowSetConfig;
  conformalConfig?: ConformalConfig;
  timeSeriesSplitConfig?: TimeSeriesSplitConfig;
  /** Expected signs and post-processing from the Model section. */
  modelConfig?: ModelSectionConfig;
  fileName?: string;
  /** Include optional sections like interpretation and reconciliation */
  includeOptional?: boolean;
}

export function generateFullScript(config: FullScriptConfig): GeneratedScript {
  const {
    dataConfig,
    recipes,
    models,
    workflowSetConfig,
    conformalConfig,
    timeSeriesSplitConfig,
    modelConfig,
    fileName,
    includeOptional = false,
  } = config;

  const sections: CodeSection[] = [];

  // 1. Imports
  sections.push(generateImports({
    models,
    recipes,
    dataConfig,
    workflowSetConfig,
    conformalConfig,
    timeSeriesSplitConfig,
  }));

  // 2. Data loading
  sections.push(generateDataLoading(dataConfig, fileName));

  // 3. Recipe
  sections.push(generateRecipe(recipes, {
    dateColumn: dataConfig.dateColumn || undefined,
    groupColumn: dataConfig.groupColumn || undefined,
  }));

  // 4. Model
  sections.push(generateModel(models, tuningIsActive(workflowSetConfig, models)));

  // 5. Workflow
  sections.push(generateWorkflow(recipes, models, modelConfig));

  // 6. Split
  sections.push(generateSplit(dataConfig, timeSeriesSplitConfig));

  // 7. CV
  sections.push(generateCV(dataConfig, timeSeriesSplitConfig, workflowSetConfig));

  // 8. Tuning / fit_resamples
  sections.push(generateTuning(workflowSetConfig, models, recipes));

  // 9. Execution
  sections.push(generateExecution(workflowSetConfig, dataConfig, models, recipes));

  // 10. Evaluation
  sections.push(generateEvaluation(workflowSetConfig, dataConfig));

  // 11. Forecasting (time series only)
  const forecastSection = generateForecasting(dataConfig, timeSeriesSplitConfig, models, recipes);
  if (forecastSection.code) sections.push(forecastSection);

  // 12. Conformal prediction
  const conformalSection = generateConformal(conformalConfig);
  if (conformalSection.code) sections.push(conformalSection);

  // 13. Export results for dashboard import
  sections.push(generateExportResults(workflowSetConfig));

  // 14. Optional: Interpretation
  if (includeOptional) {
    sections.push(generateInterpretation());
  }

  // 15. Optional: Reconciliation
  if (includeOptional && dataConfig.groupColumn) {
    const reconcileSection = generateReconciliation(dataConfig);
    if (reconcileSection.code) sections.push(reconcileSection);
  }

  // Combine into full script
  const header = [
    '"""',
    `py-tidymodels workflow: ${pyCommentText(workflowSetConfig.name).replace(/\\/g, '/').replace(/"/g, "'")}`,
    `Generated: ${new Date().toISOString().split('T')[0]}`,
    '"""',
    '',
  ].join('\n');

  const body = sections
    .filter(s => s.code.trim())
    .map(s => `# --- ${s.title} ---\n${s.code}`)
    .join('\n\n');

  return {
    sections,
    fullCode: header + body + '\n',
  };
}

// ---------------------------------------------------------------------------
// Signals: fair value vs forward curve
// ---------------------------------------------------------------------------

export interface SignalsScriptConfig {
  fundamentalsPath: string;
  forwardsPath: string;
  settlementsPath: string;
  target: string;
  drivers: string[];
  productType: 'outright' | 'spread' | 'margin';
  model: 'linear_reg' | 'rand_forest';
  /** Forecast dates (YYYY-MM-DD) the model is refit at, oldest first. */
  forecastDates: string[];
}

const pyString = (value: string): string => JSON.stringify(value);

/**
 * Emit a standalone Python script that reproduces a Signals run: per-forecast-date
 * refit on data published by that date, fair values, align, assess_signal.
 */
export function generateSignalsScript(config: SignalsScriptConfig): string {
  const model = config.model === 'rand_forest'
    ? 'rand_forest(trees=100).set_mode("regression")'
    : 'linear_reg()';
  return `# Research signal — not investment advice.
# Generated by the py-tidymodels dashboard (Signals).
# Run: PYTHONPATH=<repo root> python this_script.py <out.json>
import json
import sys

import numpy as np
import pandas as pd

from py_parsnip import ${config.model === 'rand_forest' ? 'rand_forest' : 'linear_reg'}
from py_workflows import workflow
from py_signals import ForwardCurve, Settlements, align, assess_signal
from py_signals.tidymodels import vintaged_forecast_from_predictions

# Load the three tables
fundamentals = pd.read_csv(${pyString(config.fundamentalsPath)}, parse_dates=["as_of_date", "date", "publication_date"])
forwards = pd.read_csv(${pyString(config.forwardsPath)}, parse_dates=["observation_date"])
settlements = pd.read_csv(${pyString(config.settlementsPath)})
TARGET = ${pyString(config.target)}
DRIVERS = ${JSON.stringify(config.drivers)}
FORECAST_DATES = [pd.Timestamp(d) for d in ${JSON.stringify(config.forecastDates)}]

# Fair values: refit at every forecast date on data published by then
per_vintage = {}
for forecast_date in FORECAST_DATES:
    snap = fundamentals[fundamentals["as_of_date"] == forecast_date]
    actual = snap[(snap["value_type"] == "vintage_actual") & snap["variable"].isin([TARGET] + DRIVERS)]
    values = actual.pivot_table(index="date", columns="variable", values="value", aggfunc="first")
    values = values.reindex(columns=[TARGET] + DRIVERS).dropna()
    published = actual.pivot_table(index="date", columns="variable", values="publication_date", aggfunc="first")
    fit_frame = values.assign(publication_date=published.loc[values.index, [TARGET] + DRIVERS].max(axis=1)).reset_index()
    issued = snap[(snap["value_type"] == "fundamental_forecast") & snap["variable"].isin(DRIVERS)]
    pred_frame = issued.pivot_table(index="date", columns="variable", values="value", aggfunc="first")
    pred_frame = pred_frame.reindex(columns=DRIVERS).dropna()
    pred_frame = pred_frame.assign(publication_date=forecast_date).reset_index()
    wf = workflow().add_formula(f"{TARGET} ~ {' + '.join(DRIVERS)}").add_model(${model})
    fitted = wf.fit(fit_frame[[TARGET] + DRIVERS])
    per_vintage[forecast_date] = (fit_frame, pred_frame, fitted.predict(pred_frame[DRIVERS])[".pred"].to_numpy())

fair_values = vintaged_forecast_from_predictions(per_vintage, product_type=${pyString(config.productType)})

# Divergence between fair values and the forward curve, then the signal
forward_curve = ForwardCurve.from_dataframe(
    forwards[forwards["observation_date"].isin(FORECAST_DATES)],
    observation_date="observation_date", target_period="target_period",
    value_col="forward_value", product_type=${pyString(config.productType)})
settled = Settlements.from_dataframe(
    settlements, settlement_period="settlement_period",
    value_col="settlement_value", product_type=${pyString(config.productType)})
panel = align(fair_values, forward_curve, settled)
frame = panel.to_dataframe()
latest = frame[frame["observation_date"] == frame["observation_date"].max()]
signal = assess_signal(panel, latest[latest["relative_horizon"] == 1]["target_period"].iloc[0])

with open(sys.argv[1], "w") as handle:
    json.dump({
        "divergence": frame["divergence"].tolist(),
        "direction": signal.direction.value,
        "confidence": signal.confidence.value,
    }, handle)
print(signal.direction.value, signal.confidence.value, len(frame))
`;
}
