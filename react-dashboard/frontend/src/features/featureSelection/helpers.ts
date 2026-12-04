/**
 * Pure helpers for the Feature Selection page.
 *
 * No React, no fetch, no store: everything here is deterministic so it can be
 * unit-tested directly (see __tests__/helpers.test.ts).
 */

import type {
  ColumnEda,
  ConsensusRow,
  CrossGroupRow,
  EdaResponse,
  EstimatorValue,
  MethodProgress,
  MethodRequest,
  MethodResult,
  NestedStepValue,
  ObjectOption,
  ObjectSetting,
  ParamInfo,
  SplitterValue,
  PerGroupRunResponse,
  RunFeatureSelectionRequest,
  RunFeatureSelectionResponse,
  RunStatus,
  StabilityRow,
  StepInfo,
} from '../../api/featureSelection';
import type { SavedDataset } from '../../api/datasets';

/** Default minimum usable rows a group needs in a per-group run (the server's default). */
export const DEFAULT_MIN_GROUP_ROWS = 30;

/** Backend cap on methods per request (contract: 422 beyond 25). */
export const MAX_METHODS = 25;
/** Parallel workers sent as n_jobs: -1 asks for every core; the server caps it. */
export const DEFAULT_N_JOBS = -1;
export const N_JOBS_CHOICES: ReadonlyArray<{ value: number; label: string }> = [
  { value: 1, label: '1 (one at a time)' },
  { value: 2, label: '2' },
  { value: 4, label: '4' },
  { value: -1, label: 'All cores' },
];
/** Stability folds: 0 is off, otherwise 2 to this many leave-one-block-out folds. */
export const MAX_STABILITY_FOLDS = 10;

// ============================================
// Catalogue grouping and search
// ============================================

export interface StepGroup {
  group: string;
  steps: StepInfo[];
}

/** Group catalogue rows by their catalogue group, groups and steps sorted alphabetically. */
export function groupSteps(steps: StepInfo[]): StepGroup[] {
  const byGroup = new Map<string, StepInfo[]>();
  for (const s of steps) {
    const key = s.group || 'other';
    const bucket = byGroup.get(key);
    if (bucket) bucket.push(s);
    else byGroup.set(key, [s]);
  }
  return [...byGroup.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([group, list]) => ({
      group,
      steps: [...list].sort((a, b) => a.step.localeCompare(b.step)),
    }));
}

/**
 * Plain-language names of the catalogue's methods, shown beside the step name.
 * A step missing here (a new one) gets a name derived from its step name.
 */
const METHOD_NAMES: Record<string, string> = {
  step_zv: 'Zero-variance filter',
  step_nzv: 'Near-zero-variance filter',
  step_lincomb: 'Linear-combination filter',
  step_filter_missing: 'Missing-value filter',
  step_vif: 'Variance inflation factor (VIF)',
  step_select_psi: 'Population stability index (PSI)',
  step_select_variance_threshold: 'Variance threshold',
  step_select_stationary: 'Stationarity test (ADF)',
  step_select_seasonal: 'Seasonality test',
  step_select_domain_constraints: 'Domain constraints',
  step_select_corr: 'Correlation filter',
  step_select_corr_cluster: 'Correlation clusters',
  step_select_smart_corr: 'Smart correlation filter',
  step_filter_anova: 'ANOVA F-test',
  step_filter_rf_importance: 'Random forest importance',
  step_filter_mutual_info: 'Mutual information',
  step_filter_roc_auc: 'ROC AUC filter',
  step_filter_chisq: 'Chi-squared test',
  step_pvalue: 'P-value filter',
  step_select_univariate: 'Univariate tests',
  step_select_auto: 'Blended score filter',
  step_predictors_best: 'Best-scoring predictors',
  step_predictors_desirability: 'Desirability blend',
  step_select_probe: 'Random probe features',
  step_mrmr: 'Minimum redundancy, maximum relevance (mRMR)',
  step_select_hsic_lasso: 'HSIC Lasso',
  step_select_shap: 'SHAP importance',
  step_select_permutation: 'Permutation importance',
  step_select_lofo: 'Leave one feature out (LOFO)',
  step_boruta: 'Boruta',
  step_rfe: 'Recursive feature elimination (RFE)',
  step_vip: 'Variable importance in projection (VIP)',
  step_select_powershap: 'PowerSHAP',
  step_select_shaprfecv: 'SHAP recursive elimination with CV',
  step_select_sage: 'SAGE importance',
  step_select_purged_background_shap: 'SHAP with purged background',
  step_select_block_permutation: 'Block permutation importance',
  step_select_fold_aware_importance: 'Fold-aware importance',
  step_select_knockoff: 'Knockoff filter',
  step_select_stability: 'Stability selection',
  step_select_ts_stability: 'Rolling-window stability',
  step_select_ts_cv: 'Time-series CV selection',
  step_select_consensus_boruta: 'Consensus Boruta',
  step_select_lasso: 'Lasso',
  step_select_ridge: 'Ridge',
  step_select_elastic_net: 'Elastic net',
  step_select_sgl: 'Sparse group lasso',
  step_select_stepwise: 'Stepwise (AIC/BIC)',
  step_select_genetic_algorithm: 'Genetic algorithm search',
  step_select_genetic_rl: 'Genetic algorithm with learned mutation',
  step_select_granger: 'Granger causality',
  step_select_pcmci: 'PCMCI causal discovery',
  step_select_varlingam: 'VARLiNGAM causal discovery',
  step_select_transfer_entropy: 'Transfer entropy',
  step_select_causal_impact: 'Causal impact',
  step_select_ccm: 'Convergent cross mapping',
  step_select_ci_tests: 'Conditional independence tests',
  step_select_ges: 'Greedy equivalence search',
  step_select_dynotears: 'DYNOTEARS graph learning',
  step_select_dowhy: 'DoWhy causal effects',
  step_select_iv: 'Instrumental variables',
  step_select_cointegration: 'Cointegration with the outcome',
  step_best_lag: 'Best lag (Granger)',
  step_select_autocorr_filter: 'Autocorrelation-confound filter',
  step_safe: 'Surrogate feature extraction (SAFE)',
  step_safe_v2: 'Surrogate feature extraction (SAFE v2)',
  step_eix: 'Boosted-tree interactions (EIX)',
  step_splitwise: 'Tree-based dummy encoding',
  step_sir: 'Sliced inverse regression',
  step_h_stat: 'H-statistic interactions',
  step_select_two_stage: 'Two selectors in sequence',
  step_select_aggregator: 'Aggregate selectors',
  step_select_ensemble: 'Selector ensemble (voting)',
  step_select_screening: 'Screen, then refine',
  step_select_for_model: 'Selection for a model type',
  step_select_grouped: 'Grouped panel selection',
  step_select_monotonic: 'Monotonic relationship',
  step_select_regime_aware: 'Regime-aware selection',
};

/** A method's plain-language name: the curated one, else its step name in words. */
export function methodDisplayName(step: string): string {
  const named = METHOD_NAMES[step];
  if (named) return named;
  const words = step.replace(/^step_/, '').replace(/^(select|filter)_/, '').replace(/_/g, ' ').trim();
  return words ? words[0].toUpperCase() + words.slice(1) : step;
}

/**
 * A short first pass: two cheap redundancy filters, a correlation screen and
 * two model-based selectors. None is marked heavy in the catalogue.
 */
export const STARTER_METHODS: readonly string[] = [
  'step_zv',
  'step_vif',
  'step_select_corr',
  'step_select_lasso',
  'step_filter_rf_importance',
];

/**
 * The starter methods a click would add: those in the catalogue that can run
 * and are not selected yet, as many as fit under the method cap.
 */
export function starterMethodsToAdd(steps: StepInfo[], selected: string[], cap: number = MAX_METHODS): string[] {
  const runnable = new Set(steps.filter((s) => s.runnable).map((s) => s.step));
  const chosen = new Set(selected);
  const room = Math.max(0, cap - selected.length);
  return STARTER_METHODS.filter((step) => runnable.has(step) && !chosen.has(step)).slice(0, room);
}

/** The starter methods the catalogue can run, by plain name: what the preset's caption lists. */
export function starterMethodNames(steps: StepInfo[]): string[] {
  const runnable = new Set(steps.filter((s) => s.runnable).map((s) => s.step));
  return STARTER_METHODS.filter((step) => runnable.has(step)).map(methodDisplayName);
}

/** One line on what a catalogue family is for; null for a family this page does not know. */
const FAMILY_NOTES: Record<string, string> = {
  'Unsupervised filters': 'Drop columns on their own properties (no outcome needed): constant, collinear, mostly missing.',
  'Supervised filters': 'Score each column against the outcome and keep the best. Fast.',
  'Importance and wrappers': 'Fit models and keep the columns they rely on. Slower; several are heavy.',
  'Embedded and search': 'Penalised regressions and searches that select while fitting.',
  'Time series and causal': 'Lag, causality and causal-discovery tests for ordered data.',
  'Extraction and interactions': 'Build or detect derived features and interactions.',
  'Meta selectors': 'Combine or chain other selection methods.',
};

export function familyNote(group: string): string | null {
  return FAMILY_NOTES[group] ?? null;
}

/**
 * The families shown open: every family while a search is on (so a match is
 * never hidden), else the user's set, else the first family only.
 */
export function openFamilies(groups: StepGroup[], query: string, chosen: ReadonlySet<string> | null): Set<string> {
  if (query.trim()) return new Set(groups.map((g) => g.group));
  if (chosen) return new Set(chosen);
  return new Set(groups.slice(0, 1).map((g) => g.group));
}

/** Case-insensitive search over step name, plain name, group and role. Empty query keeps everything. */
export function filterSteps(steps: StepInfo[], query: string): StepInfo[] {
  const q = query.trim().toLowerCase();
  if (!q) return steps;
  return steps.filter(
    (s) =>
      s.step.toLowerCase().includes(q) ||
      methodDisplayName(s.step).toLowerCase().includes(q) ||
      (s.group ?? '').toLowerCase().includes(q) ||
      (s.role ?? '').toLowerCase().includes(q),
  );
}

// ============================================
// Parameter editing
// ============================================

/** A plain decimal number token: 10, -2, 0.5, .5, 1e-3. */
const NUMBER_TOKEN = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;

export type ParamCoercion =
  | { ok: true; value: unknown | undefined }
  | { ok: false; error: string };

/**
 * Text values a number parameter also accepts: the stated choices and a text
 * default (threshold "mean", block_size "auto").
 */
export function namedValues(info: ParamInfo): string[] {
  if (info.kind !== 'int' && info.kind !== 'float') return [];
  const values = new Set<string>(Array.isArray(info.choices) ? info.choices : []);
  if (typeof info.default === 'string' && info.default !== '') values.add(info.default);
  return [...values];
}

/**
 * Recipe bookkeeping arguments of every step: `skip` (a skipped step is never
 * baked, so the method fails) and `id` (a label). Neither changes which
 * columns a method keeps, so the parameter editor leaves them out.
 */
export const RECIPE_PLUMBING_PARAMS: ReadonlySet<string> = new Set(['skip', 'id']);

/** The parameters the editor offers for a step: all but the recipe bookkeeping ones. */
export function editableParams(params: ParamInfo[]): ParamInfo[] {
  return params.filter((p) => !RECIPE_PLUMBING_PARAMS.has(p.name));
}

/**
 * Convert raw editor input into a typed parameter value.
 *
 * An empty string for a non-bool param means "use the signature default", so it
 * returns `{ ok: true, value: undefined }` and the caller drops the override.
 */
export function coerceParamValue(info: ParamInfo, raw: string | boolean): ParamCoercion {
  if (info.kind === 'bool') {
    return { ok: true, value: Boolean(raw) };
  }
  const text = String(raw).trim();
  if (text === '') {
    return { ok: true, value: undefined };
  }
  // A number parameter that also takes named values (threshold "mean" or a
  // float, block_size "auto" or an integer): a named value is sent as text.
  const named = namedValues(info);
  if (info.kind !== 'str' && named.includes(text)) {
    return { ok: true, value: text };
  }
  const orNamed = named.length > 0 ? ` or one of ${named.map((v) => `"${v}"`).join(', ')}` : '';
  switch (info.kind) {
    case 'int': {
      if (!/^-?\d+$/.test(text)) return { ok: false, error: `${info.name} must be an integer${orNamed}` };
      return { ok: true, value: Number(text) };
    }
    case 'float': {
      const n = Number(text);
      if (!Number.isFinite(n)) return { ok: false, error: `${info.name} must be a number${orNamed}` };
      return { ok: true, value: n };
    }
    case 'str':
      return { ok: true, value: text };
    case 'list': {
      if (text.startsWith('[')) {
        try {
          const parsed = JSON.parse(text);
          if (!Array.isArray(parsed)) return { ok: false, error: `${info.name} must be a JSON list` };
          return { ok: true, value: parsed };
        } catch {
          return { ok: false, error: `${info.name} is not valid JSON` };
        }
      }
      const parts = text
        .split(',')
        .map((part) => part.trim())
        .filter((part) => part.length > 0);
      // An all-numeric list (lib_sizes "10, 20") is sent as numbers; anything
      // else (column names) stays strings. JSON list syntax keeps exact types.
      if (parts.length > 0 && parts.every((part) => NUMBER_TOKEN.test(part))) {
        return { ok: true, value: parts.map(Number) };
      }
      return { ok: true, value: parts };
    }
    case 'other':
    default: {
      try {
        return { ok: true, value: JSON.parse(text) };
      } catch {
        return { ok: false, error: `${info.name} must be valid JSON` };
      }
    }
  }
}

/** The editor's display value for a parameter when no override is set. */
export function paramDisplayValue(info: ParamInfo, override: unknown): string {
  const value = override !== undefined ? override : info.default;
  if (value === undefined || value === null) return '';
  if (info.kind === 'list' || info.kind === 'other') {
    if (Array.isArray(value) && info.kind === 'list' && value.every((v) => typeof v === 'string')) {
      return value.join(', ');
    }
    return JSON.stringify(value);
  }
  return String(value);
}

/** The editor shows a select, not free text, for a string parameter with stated values. */
export function hasChoices(info: ParamInfo): boolean {
  return info.kind === 'str' && Array.isArray(info.choices) && info.choices.length > 0;
}

export function isObjectKind(kind: ParamInfo['kind']): boolean {
  return kind === 'estimator' || kind === 'cv' || kind === 'step' || kind === 'steps';
}

/** A parameter's default as the editor shows it: `10`, `"pearson"`, `none`. */
export function formatDefault(info: ParamInfo): string {
  const value = info.default;
  if (info.required) return 'required';
  if (value === null || value === undefined) return 'none';
  if (info.kind === 'estimator') return (value as EstimatorValue).estimator;
  if (info.kind === 'cv') return (value as SplitterValue).splitter;
  if (info.kind === 'step') return (value as NestedStepValue).step;
  if (info.kind === 'steps') return (value as NestedStepValue[]).map((v) => v.step).join(', ');
  return typeof value === 'string' ? `"${value}"` : JSON.stringify(value);
}

const KIND_LABEL: Record<ParamInfo['kind'], string> = {
  int: 'whole number',
  float: 'number',
  bool: 'yes / no',
  str: 'text',
  list: 'list',
  other: 'JSON',
  estimator: 'estimator',
  cv: 'CV splitter',
  step: 'selection step',
  steps: 'selection steps',
};

/** A parameter's type as the editor shows it; a string with stated values is a choice. */
export function kindLabel(info: ParamInfo): string {
  return hasChoices(info) ? 'choice' : KIND_LABEL[info.kind];
}

/** Stable JSON text of a value, with object keys sorted, for comparing values. */
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (value !== null && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, v]) => v !== undefined)
      .sort(([a], [b]) => a.localeCompare(b));
    return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonical(v)}`).join(',')}}`;
  }
  return JSON.stringify(value ?? null);
}

/** True when `value` is set and differs from the parameter's default. */
export function isOverridden(info: ParamInfo, value: unknown): boolean {
  if (value === undefined) return false;
  return canonical(value) !== canonical(info.default);
}

/** What to store for an edited value: undefined (no override) when it equals the default. */
export function overrideOrUndefined(info: ParamInfo, value: unknown): unknown | undefined {
  return isOverridden(info, value) ? value : undefined;
}

/** Text of an override for the selected-methods summary: `threshold=5`. */
export function overrideText(name: string, value: unknown): string {
  if (value !== null && typeof value === 'object' && !Array.isArray(value)) {
    const v = value as Partial<EstimatorValue & SplitterValue & NestedStepValue>;
    const id = v.estimator ?? v.splitter ?? v.step;
    if (id) return `${name}=${id}`;
  }
  if (Array.isArray(value) && value.every((v) => v && typeof v === 'object' && 'step' in (v as object))) {
    return `${name}=[${(value as NestedStepValue[]).map((v) => v.step).join(', ')}]`;
  }
  return `${name}=${typeof value === 'string' ? `"${value}"` : JSON.stringify(value)}`;
}

/**
 * Check one numeric setting of an estimator or splitter. Empty input means the
 * setting's default (`value: undefined`), or None for a nullable setting whose
 * default is not None.
 */
export function coerceSetting(setting: ObjectSetting, raw: string): ParamCoercion {
  const text = raw.trim();
  if (text === '') {
    if (setting.default === null) return { ok: true, value: undefined };
    if (setting.nullable) return { ok: true, value: null };
    return { ok: true, value: undefined };
  }
  if (!NUMBER_TOKEN.test(text)) return { ok: false, error: `${setting.name} must be a number` };
  const n = Number(text);
  if (!Number.isFinite(n)) return { ok: false, error: `${setting.name} must be a number` };
  if (setting.kind === 'int' && !Number.isInteger(n)) {
    return { ok: false, error: `${setting.name} must be a whole number` };
  }
  if (setting.minimum !== null) {
    const below = setting.exclusive_minimum ? n <= setting.minimum : n < setting.minimum;
    if (below) {
      return {
        ok: false,
        error: `${setting.name} must be ${setting.exclusive_minimum ? 'above' : 'at least'} ${setting.minimum}`,
      };
    }
  }
  if (setting.maximum !== null && n > setting.maximum) {
    return { ok: false, error: `${setting.name} must be at most ${setting.maximum}` };
  }
  return { ok: true, value: n === setting.default ? undefined : n };
}

/** The id key of an estimator / cv value. */
export function entryKey(kind: 'estimator' | 'cv'): 'estimator' | 'splitter' {
  return kind === 'estimator' ? 'estimator' : 'splitter';
}

/** The entry an estimator / cv value names (its override, else the default). */
export function currentEntry(
  info: ParamInfo,
  value: unknown,
): { id: string; params: Record<string, number | null>; option: ObjectOption | undefined } {
  const key = entryKey(info.kind as 'estimator' | 'cv');
  const source = (value ?? info.default ?? {}) as Record<string, unknown>;
  const id = typeof source[key] === 'string' ? (source[key] as string) : (info.options?.[0]?.id ?? '');
  const params = (source.params ?? {}) as Record<string, number | null>;
  return { id, params, option: info.options?.find((o) => o.id === id) };
}

/** The nested step a `step` value names (its override, else the default). */
export function currentNestedStep(info: ParamInfo, value: unknown): NestedStepValue {
  const source = (value ?? info.default) as NestedStepValue | null;
  if (source && typeof source.step === 'string') return { step: source.step, params: { ...(source.params ?? {}) } };
  return { step: info.options?.[0]?.id ?? '', params: {} };
}

/** The nested steps a `steps` value lists (its override, else the default). */
export function currentNestedSteps(info: ParamInfo, value: unknown): NestedStepValue[] {
  const source = (value ?? info.default) as NestedStepValue[] | null;
  if (!Array.isArray(source)) return [];
  return source.map((v) => ({ step: v.step, params: { ...(v.params ?? {}) } }));
}

/** Most nested steps a `steps` parameter takes (the server refuses more). */
export const MAX_NESTED_STEPS = 6;

/**
 * Parameters of a nested step that the nested editor offers: everything but
 * further nested steps, so steps nest one level deep.
 */
export function nestedStepParams(steps: StepInfo[], step: string): ParamInfo[] {
  const info = steps.find((s) => s.step === step);
  return info ? editableParams(info.params).filter((p) => p.kind !== 'step' && p.kind !== 'steps') : [];
}

// ============================================
// Method selection and run payload
// ============================================

export interface SelectedMethod {
  step: string;
  /** Only the user's overrides. Unset params fall back to the signature defaults server-side. */
  params: Record<string, unknown>;
}

export interface RunInput {
  fileId: string | null;
  outcome: string | null;
  dateColumn: string | null;
  groupColumn: string | null;
  methods: SelectedMethod[];
  /** n_jobs for the server; omitted means the server default (one at a time). */
  nJobs?: number;
  /** 0 or omitted = off; otherwise 2..MAX_STABILITY_FOLDS. */
  stabilityFolds?: number;
  /** The catalogue, used to name unset required parameters. Omitted skips that check. */
  steps?: StepInfo[];
  /** Parameter inputs that do not parse, keyed `step:param`; a run with any is refused. */
  paramErrors?: Record<string, string>;
  /** Run each method on each group's own rows (needs a group column). */
  perGroup?: boolean;
  /** Per-group: groups with fewer usable rows are skipped. */
  minGroupRows?: number;
  /** Per-group: the picked groups; null or omitted = all groups. */
  selectedGroups?: string[] | null;
  /** Per-group: usable rows per group from GET /groups; omitted when not loaded yet. */
  groupCounts?: { group: string; n_rows: number }[] | null;
  /** Per-group: the server's task limit (GET /groups `max_tasks`); null or omitted = none. */
  maxTasks?: number | null;
  /**
   * Candidate predictors once the dataset is profiled (candidateColumns);
   * null or omitted skips the check. Zero blocks the run.
   */
  candidateCount?: number | null;
}

function isUnset(value: unknown): boolean {
  return value === undefined || value === null || (typeof value === 'string' && value.trim() === '');
}

/** Required parameters of the selected methods that have no value yet. */
export function missingRequiredParams(
  methods: SelectedMethod[],
  steps: StepInfo[],
): { step: string; param: string }[] {
  const byStep = new Map(steps.map((s) => [s.step, s]));
  const missing: { step: string; param: string }[] = [];
  for (const method of methods) {
    const info = byStep.get(method.step);
    if (!info) continue;
    for (const param of info.params) {
      if (param.required && isUnset(method.params[param.name])) {
        missing.push({ step: method.step, param: param.name });
      }
    }
  }
  return missing;
}

/** Key of one parameter input in the page's error map: `step:path`. */
export function paramErrorKey(step: string, path: string): string {
  return `${step}:${path}`;
}

/** The step a parameter error key belongs to. */
export function paramErrorStep(key: string): string {
  return key.slice(0, key.indexOf(':'));
}

/** Human-readable reasons the run cannot start yet. Empty array means runnable. */
export function validateRunInput(input: RunInput): string[] {
  const errors: string[] = [];
  if (!input.fileId) errors.push('Choose a dataset first.');
  if (!input.outcome) errors.push('Choose a numeric outcome column.');
  if (input.methods.length === 0) errors.push('Select at least one method.');
  if (input.methods.length > MAX_METHODS) {
    errors.push(`Select at most ${MAX_METHODS} methods per run (currently ${input.methods.length}).`);
  }
  if (input.dateColumn && input.groupColumn && input.dateColumn === input.groupColumn) {
    errors.push('Date and group columns must be different.');
  }
  if (input.outcome && (input.outcome === input.dateColumn || input.outcome === input.groupColumn)) {
    errors.push('The outcome cannot also be the date or group column.');
  }
  if (input.fileId && input.outcome && input.candidateCount === 0) {
    errors.push(
      'No candidate predictors: the dataset has no numeric columns besides the outcome, date and group.',
    );
  }
  const folds = input.stabilityFolds;
  if (
    folds !== undefined &&
    folds !== 0 &&
    (!Number.isInteger(folds) || folds < 2 || folds > MAX_STABILITY_FOLDS)
  ) {
    errors.push(`Stability folds must be 0 (off) or a whole number from 2 to ${MAX_STABILITY_FOLDS}.`);
  }
  if (input.steps) {
    for (const { step, param } of missingRequiredParams(input.methods, input.steps)) {
      errors.push(`${step}: set the required parameter ${param}.`);
    }
  }
  const selected = new Set(input.methods.map((m) => m.step));
  for (const [key, message] of Object.entries(input.paramErrors ?? {})) {
    const step = paramErrorStep(key);
    if (selected.has(step)) errors.push(`${step}: ${message}.`);
  }
  if (input.perGroup) {
    const minRows = input.minGroupRows ?? DEFAULT_MIN_GROUP_ROWS;
    if (!input.groupColumn) errors.push('Running per group needs a group column.');
    if (!Number.isInteger(minRows) || minRows < 1) {
      errors.push('Minimum rows per group must be a whole number of at least 1.');
    } else if (input.groupColumn && input.groupCounts) {
      if (input.selectedGroups && input.selectedGroups.length === 0) {
        errors.push('Pick at least one group.');
      } else {
        const nGroups = eligibleGroups(input.groupCounts, input.selectedGroups ?? null, minRows).length;
        if (nGroups === 0) {
          errors.push(`No picked group has at least ${minRows} usable rows.`);
        } else if (input.maxTasks) {
          const tasks = perGroupTaskCount(input.methods.length, nGroups, input.stabilityFolds ?? 0);
          if (tasks > input.maxTasks) {
            errors.push(
              `This run would start ${tasks.toLocaleString()} tasks, above the server's limit of ${input.maxTasks.toLocaleString()}. Pick fewer groups or methods, drop the stability folds, or raise the minimum rows per group.`,
            );
          }
        }
      }
    }
  }
  return errors;
}

/** Build the POST /run body. Call only after validateRunInput returns no errors. */
export function buildRunRequest(input: RunInput): RunFeatureSelectionRequest {
  if (!input.fileId || !input.outcome) {
    throw new Error('buildRunRequest requires a file and an outcome');
  }
  const methods: MethodRequest[] = input.methods.map((m) => ({
    step: m.step,
    params: { ...m.params },
  }));
  const request: RunFeatureSelectionRequest = {
    file_id: input.fileId,
    outcome: input.outcome,
    methods,
    date_column: input.dateColumn || null,
    group_column: input.groupColumn || null,
  };
  if (input.nJobs !== undefined) request.n_jobs = input.nJobs;
  if (input.stabilityFolds !== undefined && input.stabilityFolds >= 2) {
    request.stability_folds = input.stabilityFolds;
  }
  if (input.perGroup) {
    request.per_group = true;
    request.min_group_rows = input.minGroupRows ?? DEFAULT_MIN_GROUP_ROWS;
    request.groups = input.selectedGroups ? [...input.selectedGroups] : null;
  }
  return request;
}

// ============================================
// Saved datasets
// ============================================

/** `saved_at` as `YYYY-MM-DD HH:MM:SS` UTC, or the raw text when it is not a date. */
function savedAtText(savedAt: string): string {
  const time = Date.parse(savedAt);
  if (Number.isNaN(time)) return savedAt;
  return new Date(time).toISOString().slice(0, 19).replace('T', ' ');
}

/**
 * Picker label of each saved dataset, in input order: "name (N rows)". Rows
 * that would read the same (one sample saved twice, say) also show when they
 * were saved, in UTC, and the start of their file id if that still repeats.
 */
export function savedDatasetLabels(saved: SavedDataset[]): string[] {
  const base = saved.map((d) => `${d.name || d.original_filename} (${d.rows} rows)`);
  const count = (labels: string[], label: string) => labels.filter((l) => l === label).length;
  const dated = saved.map((d, i) =>
    count(base, base[i]) > 1
      ? `${d.name || d.original_filename} (${d.rows} rows, saved ${savedAtText(d.saved_at)} UTC)`
      : base[i],
  );
  return saved.map((d, i) => (count(dated, dated[i]) > 1 ? `${dated[i]} [${d.file_id.slice(0, 8)}]` : dated[i]));
}

// ============================================
// Dataset sources
// ============================================

/** Column roles a source already knows for its dataset; the page prefills from them. */
export interface DatasetRoles {
  outcome?: string | null;
  date?: string | null;
  group?: string | null;
}

export type DatasetSourceKind = 'workflow' | 'upload' | 'example' | 'saved';

/** One entry of the dataset picker. */
export interface DatasetSourceOption {
  /** The option's value in the picker; a saved dataset's key is its file id. */
  key: string;
  kind: DatasetSourceKind;
  label: string;
  /** Name shown as the active dataset. */
  name: string;
  /** Server file id; absent for an example, which is registered when chosen. */
  fileId?: string;
  /** Listing name of a bundled example. */
  exampleName?: string;
  roles: DatasetRoles;
}

/** A dataset the Data tab holds (an entry of the workflow store's `files`). */
export interface WorkflowFileLike {
  id: string;
  name: string;
  rows: number;
  status: string;
  sampleRoles?: DatasetRoles;
}

export interface ExampleLike {
  name: string;
  rows: number;
  roles?: DatasetRoles;
}

/** A file uploaded from this page. */
export interface PageUpload {
  id: string;
  name: string;
  rows: number | null;
  /** False for a session-only upload (not in the saved datasets). */
  saved?: boolean;
}

export interface DatasetSources {
  /** The dataset loaded on the Data tab, when there is one. */
  workflow: DatasetSourceOption | null;
  /** Other files uploaded this session, on the Data tab or on this page. */
  uploads: DatasetSourceOption[];
  examples: DatasetSourceOption[];
  saved: DatasetSourceOption[];
}

export const WORKFLOW_SOURCE_KEY = 'workflow';
export const WORKFLOW_SOURCE_LABEL = 'Dataset loaded on the Data tab';

function rowsLabel(name: string, rows: number | null | undefined): string {
  return rows && rows > 0 ? `${name} (${rows} rows)` : name;
}

function rolesFromList(roles: Array<{ column: string; role: string }> | null | undefined): DatasetRoles {
  const find = (role: string) => roles?.find((entry) => entry.role === role)?.column ?? null;
  return { outcome: find('outcome'), date: find('date'), group: find('group') };
}

/** A Data tab file the server holds: ready, and not an offline-only local entry. */
function isServerFile(file: WorkflowFileLike): boolean {
  return file.status === 'ready' && !file.id.startsWith('file-');
}

/**
 * Picker entries in display order: the Data tab's dataset, the session's other
 * uploads, the bundled examples, then the saved datasets.
 */
export function buildDatasetSources(input: {
  files: WorkflowFileLike[];
  selectedFileId: string | null;
  /** Roles the Data tab holds for its selected dataset. */
  workflowRoles: DatasetRoles;
  pageUploads: PageUpload[];
  examples: ExampleLike[];
  saved: SavedDataset[];
}): DatasetSources {
  const serverFiles = input.files.filter(isServerFile);
  const loaded = serverFiles.find((f) => f.id === input.selectedFileId) ?? null;
  const workflow: DatasetSourceOption | null = loaded
    ? {
        key: WORKFLOW_SOURCE_KEY,
        kind: 'workflow',
        label: `${WORKFLOW_SOURCE_LABEL}: ${rowsLabel(loaded.name, loaded.rows)}`,
        name: loaded.name,
        fileId: loaded.id,
        roles: input.workflowRoles,
      }
    : null;
  const uploads: DatasetSourceOption[] = [];
  const seen = new Set<string>(loaded ? [loaded.id] : []);
  const pushUpload = (id: string, name: string, rows: number | null, roles: DatasetRoles) => {
    if (seen.has(id)) return;
    seen.add(id);
    uploads.push({ key: `upload:${id}`, kind: 'upload', label: rowsLabel(name, rows), name, fileId: id, roles });
  };
  for (const f of serverFiles) pushUpload(f.id, f.name, f.rows, f.sampleRoles ?? {});
  for (const u of input.pageUploads) pushUpload(u.id, u.name, u.rows, {});
  const examples: DatasetSourceOption[] = input.examples.map((e) => ({
    key: `example:${e.name}`,
    kind: 'example',
    label: rowsLabel(e.name, e.rows),
    name: e.name,
    exampleName: e.name,
    roles: e.roles ?? {},
  }));
  // A file uploaded this session is also listed as saved (the upload writes
  // its metadata); it is offered once, as the upload.
  const savedRows = input.saved.filter((d) => !seen.has(d.file_id));
  const savedLabels = savedDatasetLabels(savedRows);
  const saved: DatasetSourceOption[] = savedRows.map((d, i) => ({
    key: d.file_id,
    kind: 'saved',
    label: savedLabels[i],
    name: d.name || d.original_filename,
    fileId: d.file_id,
    roles: rolesFromList(d.column_roles),
  }));
  return { workflow, uploads, examples, saved };
}

/**
 * The picker entries whose label contains every word of `query` (any case).
 * The Data tab's dataset and the entry `keepKey` (the one shown) always stay.
 */
export function filterDatasetSources(sources: DatasetSources, query: string, keepKey = ''): DatasetSources {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return sources;
  const keep = (o: DatasetSourceOption) =>
    o.key === keepKey || words.every((w) => o.label.toLowerCase().includes(w));
  return {
    workflow: sources.workflow,
    uploads: sources.uploads.filter(keep),
    examples: sources.examples.filter(keep),
    saved: sources.saved.filter(keep),
  };
}

export function findDatasetSource(sources: DatasetSources, key: string): DatasetSourceOption | undefined {
  if (sources.workflow && sources.workflow.key === key) return sources.workflow;
  return [...sources.uploads, ...sources.examples, ...sources.saved].find((o) => o.key === key);
}

/**
 * The roles of `hints` that the profiled dataset can take: a numeric outcome,
 * a datetime date column and a categorical group, each a different column.
 */
export function applicableRoles(eda: EdaResponse | null, hints: DatasetRoles | null): {
  outcome: string | null;
  dateColumn: string | null;
  groupColumn: string | null;
} {
  const pick = (name: string | null | undefined, options: string[]) =>
    name && options.includes(name) ? name : null;
  const outcome = pick(hints?.outcome, outcomeOptions(eda));
  const dateColumn = pick(hints?.date, dateOptions(eda));
  const group = pick(hints?.group, groupOptions(eda));
  return { outcome, dateColumn, groupColumn: group && group !== outcome && group !== dateColumn ? group : null };
}

// ============================================
// Column pickers
// ============================================

/** Numeric columns eligible as outcome (regression contract). */
export function outcomeOptions(eda: EdaResponse | null): string[] {
  if (!eda) return [];
  return eda.columns.filter((c) => c.role === 'numeric').map((c) => c.name);
}

export function dateOptions(eda: EdaResponse | null): string[] {
  if (!eda) return [];
  return eda.columns.filter((c) => c.role === 'datetime').map((c) => c.name);
}

/** Group columns are non-numeric, non-datetime (categorical or other). */
export function groupOptions(eda: EdaResponse | null): string[] {
  if (!eda) return [];
  return eda.columns
    .filter((c) => c.role === 'categorical' || c.role === 'other')
    .map((c) => c.name);
}

/** Numeric predictors the methods will see: numeric, not the outcome, not date or group. */
export function candidateColumns(
  eda: EdaResponse | null,
  outcome: string | null,
  groupColumn: string | null,
): string[] {
  if (!eda) return [];
  return eda.columns
    .filter((c) => c.role === 'numeric' && c.name !== outcome && c.name !== groupColumn)
    .map((c) => c.name);
}

export function findColumn(eda: EdaResponse | null, name: string | null): ColumnEda | undefined {
  if (!eda || !name) return undefined;
  return eda.columns.find((c) => c.name === name);
}

// ============================================
// Results: consensus, counts, export
// ============================================

/**
 * Consensus over status === "ok" methods only (contract rule 8).
 * Sorted by n_kept descending, then column name. Candidate columns with zero keeps are included
 * when `candidates` is given so the table shows every column.
 */
/** An ok method that made a selection (not a keep-everything fallback): it counts in consensus. */
export function isVotingResult(r: MethodResult): boolean {
  return r.status === 'ok' && !r.kept_all_fallback;
}

export function buildConsensusRows(
  results: MethodResult[],
  candidates: string[] = [],
): ConsensusRow[] {
  const ok = results.filter(isVotingResult);
  const counts = new Map<string, string[]>();
  for (const c of candidates) counts.set(c, []);
  for (const r of ok) {
    for (const col of r.kept) {
      const list = counts.get(col);
      if (list) list.push(r.step);
      else counts.set(col, [r.step]);
    }
  }
  return [...counts.entries()]
    .map(([column, keptBy]) => ({
      column,
      n_kept: keptBy.length,
      n_methods: ok.length,
      kept_by: keptBy,
    }))
    .sort((a, b) => b.n_kept - a.n_kept || a.column.localeCompare(b.column));
}

export interface StatusCounts {
  ok: number;
  error: number;
  skipped: number;
}

/** Counts of the methods that ran to an end; cancelled methods are counted by countCancelled. */
export function countStatuses(results: MethodResult[]): StatusCounts {
  const counts: StatusCounts = { ok: 0, error: 0, skipped: 0 };
  for (const r of results) {
    if (r.status !== 'cancelled') counts[r.status] += 1;
  }
  return counts;
}

export function countCancelled(results: MethodResult[]): number {
  return results.filter((r) => r.status === 'cancelled').length;
}

/** A fresh id for one run (32 hex characters), sent with the run and used to cancel it. */
export function newRunId(): string {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

/** How the server schedules a run, from the n_jobs it was sent. */
export function parallelismText(nJobs: number): string {
  if (nJobs === 1) return 'Methods run one at a time on the server, each in its own process.';
  if (nJobs > 1) return `Up to ${nJobs} methods run at a time on the server, each in its own process.`;
  return 'Methods run in parallel on the server, up to one per core, each in its own process.';
}

// ============================================
// Progress of a run in flight
// ============================================

/** `mm:ss` (or `h:mm:ss` from an hour) of a duration in seconds. */
export function formatElapsed(seconds: number): string {
  const total = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const sec = String(total % 60).padStart(2, '0');
  return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${sec}` : `${String(m).padStart(2, '0')}:${sec}`;
}

export type ProgressTone = 'pending' | 'running' | 'done' | 'failed' | 'cancelled' | 'skipped';

export interface ProgressRow {
  step: string;
  tone: ProgressTone;
  /** What the row says: "pending", "running, 00:12", "done in 3.2 s", "4 of 10 groups done, 2 running". */
  label: string;
}

function seconds(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '';
  return value < 60 ? `${value.toFixed(1)} s` : formatElapsed(value);
}

function oneMethodRow(entry: MethodProgress): ProgressRow {
  const took = seconds(entry.seconds);
  switch (entry.status) {
    case 'ok':
      return { step: entry.step, tone: 'done', label: took ? `done in ${took}` : 'done' };
    case 'error':
      return { step: entry.step, tone: 'failed', label: took ? `failed after ${took}` : 'failed' };
    case 'cancelled':
      return { step: entry.step, tone: 'cancelled', label: 'cancelled' };
    case 'skipped':
      return { step: entry.step, tone: 'skipped', label: 'skipped (cannot run here)' };
    case 'running': {
      // With stability folds a method has several tasks; say how far it is.
      const tasks = entry.tasks_total > 1 ? `, ${entry.tasks_done} of ${entry.tasks_total} tasks done` : '';
      return { step: entry.step, tone: 'running', label: `running${took ? `, ${took}` : ''}${tasks}` };
    }
    default:
      return { step: entry.step, tone: 'pending', label: 'pending' };
  }
}

/** One row for a method that runs in several groups: how many groups are in each state. */
function groupedMethodRow(step: string, entries: MethodProgress[]): ProgressRow {
  const count = (status: MethodProgress['status']) => entries.filter((e) => e.status === status).length;
  const total = entries.length;
  const done = count('ok');
  const running = count('running');
  const failed = count('error');
  const cancelled = count('cancelled');
  const skipped = count('skipped');
  if (skipped === total) return { step, tone: 'skipped', label: 'skipped in every group (cannot run per group)' };
  const parts = [`${done} of ${plural(total, 'group')} done`];
  if (running > 0) parts.push(`${running} running`);
  if (failed > 0) parts.push(`${failed} failed`);
  if (cancelled > 0) parts.push(`${cancelled} cancelled`);
  if (skipped > 0) parts.push(`${skipped} skipped`);
  const finished = done + failed + cancelled + skipped === total;
  let tone: ProgressTone = 'pending';
  if (running > 0) tone = 'running';
  else if (finished) tone = failed > 0 ? 'failed' : cancelled > 0 ? 'cancelled' : 'done';
  else if (done + failed > 0) tone = 'running';
  return { step, tone, label: parts.join(', ') };
}

/**
 * The running list: one row per method the run was started with, in that
 * order, filled from the server's status as methods finish. Before the first
 * status arrives (or while the server is still preparing) every row is pending.
 */
export function progressRows(startedMethods: string[], status: RunStatus | null): ProgressRow[] {
  const byStep = new Map<string, MethodProgress[]>();
  for (const entry of status?.methods ?? []) {
    const list = byStep.get(entry.step);
    if (list) list.push(entry);
    else byStep.set(entry.step, [entry]);
  }
  return startedMethods.map((step) => {
    const entries = byStep.get(step);
    if (!entries || entries.length === 0) return { step, tone: 'pending', label: 'pending' };
    const grouped = entries.length > 1 || (entries[0].group !== null && entries[0].group !== undefined);
    return grouped ? groupedMethodRow(step, entries) : oneMethodRow(entries[0]);
  });
}

/** "3 of 12 tasks finished, 2 running. Elapsed 01:23." or null before the first status. */
export function runProgressSummary(status: RunStatus | null): string | null {
  if (!status) return null;
  const elapsed = `Elapsed ${formatElapsed(status.elapsed_seconds)}.`;
  if (status.tasks_total === 0) return `Preparing the run. ${elapsed}`;
  const running = status.tasks_running > 0 ? `, ${status.tasks_running} running` : '';
  return `${status.tasks_done} of ${plural(status.tasks_total, 'task')} finished${running}. ${elapsed}`;
}

/**
 * Finite scores of one method for its score chart: the score table when the
 * step publishes one, else the scores map.
 */
export function chartableScores(result: MethodResult): { column: string; score: number }[] {
  const rows =
    result.score_table && result.score_table.length > 0
      ? result.score_table.map((r) => ({ column: r.variable, score: r.score }))
      : Object.entries(result.scores).map(([column, score]) => ({ column, score }));
  return rows.filter(
    (r): r is { column: string; score: number } => typeof r.score === 'number' && Number.isFinite(r.score),
  );
}

/** Sentence shown for a method that finished without a per-column score. */
export const NO_SCORE_NOTE = 'This step publishes no per-column score, only the columns it kept and dropped.';

/** The method's own no-score sentence, or the general one. */
export function scoreNote(result: MethodResult): string {
  return result.score_note || NO_SCORE_NOTE;
}

/**
 * Scores with the strongest column first, by the method's direction: largest
 * first (`higher`, or unknown), smallest first (`lower`), largest size first
 * (`magnitude`).
 */
export function orderScores<T extends { score: number }>(
  rows: T[],
  direction: MethodResult['score_direction'],
): T[] {
  const sorted = [...rows];
  if (direction === 'lower') sorted.sort((a, b) => a.score - b.score);
  else if (direction === 'magnitude') sorted.sort((a, b) => Math.abs(b.score) - Math.abs(a.score));
  else sorted.sort((a, b) => b.score - a.score);
  return sorted;
}

/** How to read a method's score, in a few words; empty when the step does not say. */
export function scoreDirectionText(direction: MethodResult['score_direction']): string {
  if (direction === 'higher') return 'higher is stronger';
  if (direction === 'lower') return 'lower is stronger';
  if (direction === 'magnitude') return 'size matters, not sign';
  return '';
}

/** The score's name with how to read it: `p-value (lower is stronger)`. */
export function scoreTitle(result: MethodResult): string {
  const label = result.score_label ?? 'score';
  const reading = scoreDirectionText(result.score_direction);
  return reading ? `${label} (${reading})` : label;
}

// ============================================
// Chart label fitting
// ============================================

/** Width of one tick-label character at Plotly's default 12px font, in px (rounded up). */
export const TICK_CHAR_PX = 7;
/** Below this width (px) a chart is laid out for a phone. */
export const NARROW_CHART_WIDTH = 640;
/** Height of one heatmap row, in px. */
const HEATMAP_ROW_PX = 22;
/**
 * Characters a method label may use. Method labels turn vertical when they do
 * not fit across their cells, so they take height, not width, and catalogue
 * step names stay whole.
 */
const METHOD_LABEL_CHARS = 34;

/**
 * Shorten a label to at most `maxChars` characters with a middle ellipsis.
 * The start and the end both survive, because candidate names often differ
 * only in a lag or month suffix. A label that fits is returned unchanged.
 */
export function shortenLabel(label: string, maxChars: number): string {
  if (!Number.isFinite(maxChars)) return label;
  const budget = Math.max(5, Math.floor(maxChars));
  if (label.length <= budget) return label;
  return cutLabel(label, budget, Math.ceil((budget - 1) / 2));
}

/** `head` leading characters, an ellipsis, and the trailing rest of a `budget`-character label. */
function cutLabel(label: string, budget: number, head: number): string {
  return `${label.slice(0, head)}\u2026${label.slice(label.length - (budget - 1 - head))}`;
}

/**
 * Shorten every label like `shortenLabel`, then move the cut for labels that
 * would read the same (two lags of one series, say), so the part that
 * differs stays visible. The cut moves as little as it can.
 */
export function shortenLabels(labels: string[], maxChars: number): string[] {
  const text = labels.map((label) => shortenLabel(label, maxChars));
  if (!Number.isFinite(maxChars)) return text;
  const budget = Math.max(5, Math.floor(maxChars));
  const middle = Math.ceil((budget - 1) / 2);
  const heads = Array.from({ length: budget - 2 }, (_, k) => k + 1).sort(
    (a, b) => Math.abs(a - middle) - Math.abs(b - middle) || b - a,
  );
  const clashes = new Map<string, number[]>();
  text.forEach((t, i) => {
    if (t !== labels[i]) clashes.set(t, [...(clashes.get(t) ?? []), i]);
  });
  for (const group of clashes.values()) {
    if (group.length < 2) continue;
    const others = new Set(text.filter((_, i) => !group.includes(i)));
    for (const head of heads) {
      const tried = group.map((i) => cutLabel(labels[i], budget, head));
      if (new Set(tried).size === tried.length && tried.every((t) => !others.has(t))) {
        group.forEach((i, k) => {
          text[i] = tried[k];
        });
        break;
      }
    }
  }
  return text;
}

/**
 * Characters a tick label may use when labels may take `share` of a chart
 * `width` px wide. Infinity until the width is known (first paint, jsdom).
 */
export function labelCharBudget(width: number, share: number): number {
  if (!(width > 0)) return Infinity;
  return Math.max(8, Math.floor((width * share) / TICK_CHAR_PX));
}

export interface FittedAxisLabels {
  /** Display text per label, in input order. */
  text: string[];
  /** Estimated width of the widest display text, in px. */
  px: number;
  /**
   * Plotly axis props for a category axis. When a label was shortened, a tick
   * sits on every category (category i is at position i, in trace order) and
   * shows the short text; the trace keeps the full names for hover.
   */
  axis: { tickmode?: 'array'; tickvals?: number[]; ticktext?: string[] };
}

/** Fit category labels, given in the order the trace draws them, to `maxChars`. */
export function fitAxisLabels(labels: string[], maxChars: number): FittedAxisLabels {
  const text = shortenLabels(labels, maxChars);
  const px = Math.max(0, ...text.map((t) => t.length)) * TICK_CHAR_PX;
  const shortened = text.some((t, i) => t !== labels[i]);
  return {
    text,
    px,
    axis: shortened ? { tickmode: 'array', tickvals: labels.map((_, i) => i), ticktext: text } : {},
  };
}

/** Width of one axis-title character at Plotly's default 14px title font, in px (rounded up). */
export const TITLE_CHAR_PX = 8;

/**
 * Estimated plot-area width of a horizontal bar chart `width` px wide whose
 * category labels are `labelPx` wide: the chart's 10px side margins and the
 * tick standoff come off too. Infinity until the width is known.
 */
export function barPlotWidth(width: number, labelPx: number): number {
  if (!(width > 0)) return Infinity;
  return Math.max(0, width - labelPx - 26);
}

/**
 * An x-axis title that fits across a plot area `plotWidth` px wide (Plotly
 * centres it there): `full` when it fits, else `short` when given and it
 * fits, else `short ?? full` shortened with a middle ellipsis.
 */
export function fitAxisTitle(full: string, plotWidth: number, short?: string): string {
  if (!Number.isFinite(plotWidth) || full.length * TITLE_CHAR_PX <= plotWidth) return full;
  if (short !== undefined && short.length * TITLE_CHAR_PX <= plotWidth) return short;
  return shortenLabel(short ?? full, plotWidth / TITLE_CHAR_PX);
}

/** Room (px) at the right of the score chart's bars for the word kept or dropped. */
export const VERDICT_MARGIN_PX = 60;

/**
 * Right end of the score chart's x-axis domain, as a share of the plot area:
 * the bars stop VERDICT_MARGIN_PX short of it and the verdict words sit in
 * the gap. The gap is inside the plot area rather than in the right margin,
 * because the shared portrait chrome (applySharedChartChrome) caps the right
 * margin at 16px on a touch phone, which cut "kept" to "ke".
 */
export function verdictDomainEnd(width: number, labelPx: number): number {
  const plot = barPlotWidth(width, labelPx);
  if (!Number.isFinite(plot) || plot <= 0) return 0.82;
  return Math.min(0.95, Math.max(0.5, 1 - VERDICT_MARGIN_PX / plot));
}

export interface HeatmapPlan {
  narrow: boolean;
  height: number;
  /** Bottom margin, px: room for the colour bar when it sits under the plot. */
  marginBottom: number;
  /** Methods along the top axis; `tickangle` is set once the width is known. */
  x: FittedAxisLabels & { tickangle?: number };
  /** Candidate columns down the left axis. */
  y: FittedAxisLabels;
  /** Plotly colour bar props, or null when the chart has no colour bar. */
  colorbar: Record<string, unknown> | null;
}

/**
 * Size a method x column heatmap for its container width. `methods` and
 * `columns` are in the order the trace draws them (x left to right, y bottom
 * to top). Column labels are capped at 40% of the width. Method labels stay
 * whole up to 34 characters: horizontal when they fit across their cells,
 * vertical otherwise.
 * On a narrow chart the colour bar moves under the plot. The height grows by
 * the label room, so the cells keep their size.
 */
export function planMethodColumnHeatmap(
  width: number,
  methods: string[],
  columns: string[],
  colorbarTitle?: string,
): HeatmapPlan {
  const known = width > 0;
  const narrow = known && width < NARROW_CHART_WIDTH;
  const budget = labelCharBudget(width, 0.4);
  const y = fitAxisLabels(columns, budget);
  const x: HeatmapPlan['x'] = fitAxisLabels(methods, Math.max(budget, METHOD_LABEL_CHARS));
  const hasBar = colorbarTitle !== undefined;
  const sideBar = hasBar && !narrow;

  let top = 110; // width unknown: the allowance used before measuring
  if (known) {
    const plotWidth = Math.max(60, width - y.px - 30 - (sideBar ? 70 : 0));
    const cell = plotWidth / Math.max(1, methods.length);
    if (x.px + 8 <= cell) {
      x.tickangle = 0;
      top = 30;
    } else {
      x.tickangle = -90;
      top = x.px + 20;
    }
  }
  const marginBottom = hasBar && narrow ? 70 : 10;
  const rows = Math.min(780, Math.max(80, columns.length * HEATMAP_ROW_PX));

  let colorbar: Record<string, unknown> | null = null;
  if (hasBar && narrow) {
    colorbar = {
      orientation: 'h',
      x: 0.5,
      xanchor: 'center',
      y: 0,
      yanchor: 'top',
      ypad: 12,
      thickness: 10,
      title: { text: colorbarTitle, side: 'top' },
    };
  } else if (hasBar) {
    colorbar = { title: { text: colorbarTitle }, thickness: 12 };
  }
  return { narrow, height: rows + top + marginBottom, marginBottom, x, y, colorbar };
}

/** Smallest cell (px) that holds a two-decimal correlation. */
const MIN_VALUE_CELL_PX = 30;

export interface CorrelationFit {
  height: number;
  /** Print r in each cell; off when the cells are too narrow (hover keeps the value). */
  showValues: boolean;
  /** Phone layout of the shared heatmap: short names, colour bar above the grid. */
  compact: boolean;
  /** Column names along the bottom; off on a phone, where the rows name them. */
  showXLabels: boolean;
}

/**
 * Size the shared correlation heatmap (the one Data Exploration draws) for the
 * EDA card's width. The height follows the number of columns. A width not yet
 * measured (0) gets the wide layout with values.
 */
export function fitCorrelationHeatmap(width: number, columns: string[]): CorrelationFit {
  const n = Math.max(1, columns.length);
  const known = width > 0;
  const compact = known && width < NARROW_CHART_WIDTH;
  const longest = Math.max(0, ...columns.map((c) => c.length));
  // The shared heatmap's left margin (80 to 160 px by name length) and colour bar.
  const chrome = compact ? 16 : Math.max(80, Math.min(160, longest * TICK_CHAR_PX + 20)) + 60;
  const cell = known ? Math.max(0, width - chrome) / n : Infinity;
  // Rows of at least 24 px under the top margin, plus room for the slanted
  // column names along the bottom (the phone chart leaves naming to the rows).
  const bottomNames = compact ? 0 : Math.min(150, Math.round(longest * TICK_CHAR_PX * 0.75) + 16);
  return {
    height: Math.min(760, Math.max(320, n * 24 + (compact ? 96 : 60) + bottomNames)),
    showValues: cell >= MIN_VALUE_CELL_PX,
    compact,
    showXLabels: !compact,
  };
}

/** The EDA correlation matrix as the (var1, var2, r) pairs the shared heatmap takes. */
export function correlationPairs(
  columns: string[],
  matrix: (number | null)[][],
): { var1: string; var2: string; correlation: number | null }[] {
  const pairs: { var1: string; var2: string; correlation: number | null }[] = [];
  columns.forEach((var1, i) => {
    columns.forEach((var2, j) => {
      const value = matrix[i]?.[j];
      pairs.push({ var1, var2, correlation: typeof value === 'number' && Number.isFinite(value) ? value : null });
    });
  });
  return pairs;
}

// ============================================
// Results charts
// ============================================

/** A method x column grid for a Plotly heatmap: z[i][j] is method i, column j. */
export interface MethodColumnMatrix {
  methods: string[];
  columns: string[];
  z: (number | null)[][];
  text: string[][];
}

function scoreText(value: number | null | undefined): string {
  return value === null || value === undefined || !Number.isFinite(value) ? '' : value.toPrecision(4);
}

function resultScore(result: MethodResult, column: string): number | null {
  const row = result.score_table?.find((r) => r.variable === column);
  if (row && row.score !== null && row.score !== undefined) return row.score;
  const value = result.scores[column];
  return value === undefined ? null : value;
}

/** Columns in consensus order (most votes first), then any candidate the consensus lacks. */
function orderedColumns(candidates: string[], consensus: ConsensusRow[]): string[] {
  const candidateSet = new Set(candidates);
  const ordered = consensus.map((row) => row.column).filter((c) => candidateSet.has(c));
  const seen = new Set(ordered);
  return [...ordered, ...candidates.filter((c) => !seen.has(c))];
}

/** Cell value of a method that kept every column as a fallback: neither kept nor dropped. */
export const NO_VOTE_CELL = 0.5;

/** Axis label of a method in the kept/dropped matrix; a non-voting method says so. */
export function selectionMethodLabel(result: MethodResult): string {
  return isVotingResult(result) ? result.step : `${result.step} (no vote)`;
}

/**
 * Kept (1) / dropped (0) for every ok method and candidate column. A method
 * that kept every column as a fallback casts no vote, so its cells take a
 * third value (NO_VOTE_CELL) and its label ends "(no vote)": it is never drawn
 * as a real selection. Hover text carries the method's score for the column
 * when it publishes one.
 */
export function selectionMatrix(
  results: MethodResult[],
  candidates: string[],
  consensus: ConsensusRow[] = [],
): MethodColumnMatrix & { hasNoVote: boolean } {
  const ok = results.filter((r) => r.status === 'ok');
  const columns = orderedColumns(candidates, consensus);
  const z = ok.map((r) =>
    isVotingResult(r) ? columns.map((c) => (r.kept.includes(c) ? 1 : 0)) : columns.map(() => NO_VOTE_CELL),
  );
  const text = ok.map((r) =>
    columns.map((c) => {
      if (!isVotingResult(r)) return 'no vote (the method kept every column as a fallback)';
      const verdict = r.kept.includes(c) ? 'kept' : 'dropped';
      const score = scoreText(resultScore(r, c));
      return score ? `${verdict}, ${r.score_label ?? 'score'} ${score}` : verdict;
    }),
  );
  return { methods: ok.map(selectionMethodLabel), columns, z, text, hasNoVote: ok.some((r) => !isVotingResult(r)) };
}

/** Fold selection frequency per method and column, from the run's stability table. */
export function stabilityMatrix(stability: StabilityRow[], candidates: string[]): MethodColumnMatrix {
  // step -> column -> row; Map keeps the steps in first-seen (request) order.
  const byStep = new Map<string, Map<string, StabilityRow>>();
  for (const row of stability) {
    const byColumn = byStep.get(row.step) ?? new Map<string, StabilityRow>();
    byColumn.set(row.column, row);
    byStep.set(row.step, byColumn);
  }
  const methods = [...byStep.keys()];
  const present = new Set(stability.map((row) => row.column));
  const columns = candidates.filter((c) => present.has(c));
  const z = methods.map((m) => columns.map((c) => byStep.get(m)?.get(c)?.frequency ?? null));
  const text = methods.map((m) =>
    columns.map((c) => {
      const row = byStep.get(m)?.get(c);
      if (!row) return 'not run';
      if (row.n_folds === 0) return 'no fold finished';
      return `kept in ${row.n_selected} of ${row.n_folds} folds`;
    }),
  );
  return { methods, columns, z, text };
}

/** Quote a CSV cell only when needed (RFC 4180). */
export function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) return '';
  let text = String(value);
  // Neutralise spreadsheet formula injection (column names come from user uploads).
  if (typeof value === 'string' && /^[=+\-@\t\r]/.test(text)) text = `'${text}`;
  if (/[",\r\n]/.test(text)) return `"${text.replace(/"/g, '""')}"`;
  return text;
}

/**
 * CSV of (column, one kept flag per method, n_kept).
 * Flag is 1 if kept, 0 if dropped, blank if the method did not finish with status "ok".
 */
export function resultsToCsv(results: MethodResult[], candidates: string[] = []): string {
  const consensus = buildConsensusRows(results, candidates);
  const header = ['column', ...results.map((r) => r.step), 'n_kept'];
  const lines: string[] = [header.map(escapeCsvCell).join(',')];
  for (const row of consensus) {
    const cells: string[] = [row.column];
    for (const r of results) {
      if (r.status !== 'ok') cells.push('');
      else cells.push(r.kept.includes(row.column) ? '1' : '0');
    }
    cells.push(String(row.n_kept));
    lines.push(cells.map(escapeCsvCell).join(','));
  }
  return `${lines.join('\n')}\n`;
}

/** Concatenate the recipe snippets of every ok method, each prefixed with a summary comment. */
export function collectRecipeCode(results: MethodResult[]): string {
  return results
    .filter((r) => r.status === 'ok' && r.code.trim().length > 0)
    .map((r) => `# ${r.step}: kept ${r.kept.length}, dropped ${r.dropped.length}\n${r.code.trim()}`)
    .join('\n\n');
}

export function resultsFileStem(fileName: string | null | undefined): string {
  const base = (fileName ?? 'feature_selection').replace(/\.[^.]+$/, '');
  return base.replace(/[^A-Za-z0-9_-]+/g, '_') || 'feature_selection';
}

// ============================================
// Per-group mode
// ============================================

/** Picked groups (all when `selected` is null) with at least `minRows` usable rows, in list order. */
export function eligibleGroups(
  counts: { group: string; n_rows: number }[],
  selected: string[] | null,
  minRows: number,
): string[] {
  const picked = selected ? new Set(selected) : null;
  return counts
    .filter((c) => (picked ? picked.has(c.group) : true) && c.n_rows >= minRows)
    .map((c) => c.group);
}

/**
 * Tasks a per-group run starts: methods x groups x (1 + folds). Folds below 2
 * are off. Methods the server skips (for one, those that use the group
 * column) start no task, so this is an upper bound.
 */
export function perGroupTaskCount(nMethods: number, nGroups: number, folds: number): number {
  const f = folds >= 2 ? folds : 0;
  return nMethods * nGroups * (1 + f);
}

/**
 * One group of a per-group run in the pooled response's shape, so the
 * per-method table, score charts and consensus read it unchanged. The run's
 * warnings come first, then the group's stability note.
 */
export function groupViewResult(
  result: PerGroupRunResponse,
  group: string | null,
): RunFeatureSelectionResponse | null {
  const entry = result.groups.find((g) => g.group === group) ?? result.groups[0];
  if (!entry) return null;
  return {
    file_id: result.file_id,
    outcome: result.outcome,
    n_rows_used: entry.n_rows_used,
    candidate_columns: result.candidate_columns,
    results: entry.results,
    consensus: entry.consensus,
    stability: entry.stability ?? null,
    cancelled: result.cancelled,
    timed_out: result.timed_out,
    warnings: entry.stability_note ? [...result.warnings, entry.stability_note] : result.warnings,
  };
}

export interface GroupFeatureMatrix {
  groups: string[];
  columns: string[];
  /** counts[column index][group index]: methods that kept the column in that group. */
  counts: number[][];
  /** Ok methods per group (the most a cell can hold). */
  okMethods: number[];
}

/** Group x feature matrix: rows features, columns groups, cell = methods that kept it there. */
export function groupFeatureMatrix(result: PerGroupRunResponse): GroupFeatureMatrix {
  const groups = result.groups.map((g) => g.group);
  const columns = result.cross_group_consensus.map((r) => r.column);
  const byGroup = result.groups.map(
    (g) => new Map(g.consensus.map((row) => [row.column, row.n_kept] as const)),
  );
  const counts = columns.map((column) => byGroup.map((m) => m.get(column) ?? 0));
  const okMethods = result.groups.map((g) => g.results.filter(isVotingResult).length);
  return { groups, columns, counts, okMethods };
}

/** Default k for "kept in at least k of G groups": a majority, ceil(G / 2), and at least 1. */
export function defaultCrossGroupK(nGroups: number): number {
  return Math.max(1, Math.ceil(nGroups / 2));
}

/** Default "kept by at least N methods": a majority of the voting methods, ceil(n / 2), and at least 1. */
export function defaultMinVotes(nVoting: number): number {
  return Math.max(1, Math.ceil(nVoting / 2));
}

/**
 * The vote threshold in force: the user's choice (null = not chosen, so a
 * majority), held between 1 and the number of voting methods.
 */
export function resolveMinVotes(chosen: number | null, nVoting: number): number {
  return Math.max(1, Math.min(chosen ?? defaultMinVotes(nVoting), Math.max(1, nVoting)));
}

/** The most voting methods any group of a per-group run has. */
export function maxVotingMethods(result: PerGroupRunResponse): number {
  return Math.max(0, ...result.groups.map((g) => g.results.filter(isVotingResult).length));
}

/**
 * Methods that must keep a feature for it to count as kept in each group, in
 * `result.groups` order: `groupMinVotes` (null = a majority of the group's
 * voting methods), held between 1 and the group's voting methods. The server
 * applies the same rule to `cross_group_consensus`.
 */
export function groupVoteThresholds(result: PerGroupRunResponse, groupMinVotes: number | null): number[] {
  return result.groups.map((g) => resolveMinVotes(groupMinVotes, g.results.filter(isVotingResult).length));
}

/**
 * The cross-group consensus for a per-group vote threshold, computed from each
 * group's own consensus: a feature is kept in a group when at least that
 * group's threshold of voting methods kept it there. Groups with no voting
 * method are not counted. Rows are ordered by groups kept, then name, in the
 * server's order.
 */
export function crossGroupRows(result: PerGroupRunResponse, groupMinVotes: number | null): CrossGroupRow[] {
  const thresholds = groupVoteThresholds(result, groupMinVotes);
  const eligible = result.groups
    .map((g, i) => ({ g, threshold: thresholds[i] }))
    .filter(({ g }) => g.results.some(isVotingResult))
    .map(({ g, threshold }) => ({
      group: g.group,
      kept: new Set(g.consensus.filter((row) => row.n_kept >= threshold).map((row) => row.column)),
    }));
  return result.candidate_columns
    .map((column) => {
      const keptIn = eligible.filter((e) => e.kept.has(column)).map((e) => e.group);
      return { column, n_groups_kept: keptIn.length, n_groups: eligible.length, kept_in: keptIn };
    })
    .sort((a, b) => b.n_groups_kept - a.n_groups_kept || (a.column < b.column ? -1 : a.column > b.column ? 1 : 0));
}

/** "a majority of the methods" or "at least 2 methods": the per-group half of the cross-group rule. */
export function groupVotesRuleText(groupMinVotes: number | null): string {
  return groupMinVotes === null ? 'a majority of the methods' : `at least ${plural(groupMinVotes, 'method')}`;
}

/** Columns kept in at least k groups, in the cross-group table's order. */
export function crossGroupKept(rows: CrossGroupRow[], k: number): string[] {
  return rows.filter((r) => r.n_groups_kept >= k && r.n_groups_kept > 0).map((r) => r.column);
}

/** Long CSV of a per-group run: group, method, feature, kept/dropped, score (ok methods only). */
export function perGroupLongCsv(result: PerGroupRunResponse): string {
  const lines = [['group', 'method', 'feature', 'selection', 'score'].join(',')];
  for (const group of result.groups) {
    for (const r of group.results) {
      if (r.status !== 'ok') continue;
      for (const column of result.candidate_columns) {
        const selection = r.kept.includes(column) ? 'kept' : r.dropped.includes(column) ? 'dropped' : '';
        if (!selection) continue;
        const score = r.scores[column];
        lines.push(
          [group.group, r.step, column, selection, typeof score === 'number' ? score : null]
            .map(escapeCsvCell)
            .join(','),
        );
      }
    }
  }
  return `${lines.join('\n')}\n`;
}

/** Matrix CSV: one row per feature, one column per group, cell = methods that kept it there. */
export function groupMatrixCsv(result: PerGroupRunResponse): string {
  const matrix = groupFeatureMatrix(result);
  const lines = [['feature', ...matrix.groups].map(escapeCsvCell).join(',')];
  matrix.columns.forEach((column, i) => {
    lines.push([column, ...matrix.counts[i]].map(escapeCsvCell).join(','));
  });
  return `${lines.join('\n')}\n`;
}

/**
 * Cross-group consensus CSV: feature, groups kept in, groups with a voting
 * method, the group list, and the per-group rule the counts were made with
 * ("majority" or the number of methods).
 */
export function crossGroupCsv(result: PerGroupRunResponse, groupMinVotes: number | null = null): string {
  const lines = [['feature', 'n_groups_kept', 'n_groups', 'kept_in', 'methods_needed_per_group'].join(',')];
  const rule = groupMinVotes === null ? 'majority' : groupMinVotes;
  for (const row of crossGroupRows(result, groupMinVotes)) {
    lines.push(
      [row.column, row.n_groups_kept, row.n_groups, row.kept_in.join('; '), rule].map(escapeCsvCell).join(','),
    );
  }
  return `${lines.join('\n')}\n`;
}

// ============================================
// Run settings of the result on screen
// ============================================

/** `1 column`, `7 columns`. */
export function plural(n: number, word: string, many = `${word}s`): string {
  return `${n} ${n === 1 ? word : many}`;
}

interface RunSettings {
  methods: string;
  stability: number;
  perGroup: boolean;
  minGroupRows: number | null;
  groups: string;
}

function runSettings(request: RunFeatureSelectionRequest): RunSettings {
  const methods = [...request.methods]
    .sort((a, b) => a.step.localeCompare(b.step))
    .map((m) => ({ step: m.step, params: m.params ?? {} }));
  return {
    methods: canonical(methods),
    stability: request.stability_folds ?? 0,
    perGroup: Boolean(request.per_group),
    minGroupRows: request.per_group ? (request.min_group_rows ?? DEFAULT_MIN_GROUP_ROWS) : null,
    groups: request.per_group ? canonical(request.groups ? [...request.groups].sort() : null) : 'null',
  };
}

/**
 * Key of the settings that change what a run returns, apart from the dataset
 * and column roles (which clear the result): the methods and their
 * parameters, stability folds, and per-group minimum rows and groups.
 * n_jobs and the run id are left out; they do not change the result.
 */
export function runSettingsKey(request: RunFeatureSelectionRequest): string {
  return JSON.stringify(runSettings(request));
}

/**
 * The settings that differ between the run on screen (`shownKey`) and the
 * controls as they are now (`current`), in words; empty when they match.
 */
export function changedRunSettings(shownKey: string | null, current: RunFeatureSelectionRequest | null): string[] {
  if (!shownKey || !current) return [];
  let shown: RunSettings;
  try {
    shown = JSON.parse(shownKey) as RunSettings;
  } catch {
    return [];
  }
  const now = runSettings(current);
  const changed: string[] = [];
  if (shown.methods !== now.methods) changed.push('methods or their parameters');
  if (shown.stability !== now.stability) changed.push('stability folds');
  if (shown.perGroup === now.perGroup && shown.perGroup) {
    if (shown.minGroupRows !== now.minGroupRows) changed.push('minimum rows per group');
    if (shown.groups !== now.groups) changed.push('picked groups');
  }
  return changed;
}

// ============================================
// Apply to the workflow
// ============================================

/** What Apply would write: the kept columns and the rule that kept them. */
export interface ApplyPlan {
  kept: string[];
  /** The rule in words, e.g. "kept by at least 2 of 3 methods". */
  rule: string;
}

/**
 * The columns "Apply" writes for the result on screen. A pooled result uses
 * the consensus threshold (`votes` of the voting methods); a per-group result
 * the features kept in at least `crossK` groups, where kept in a group means
 * kept by `groupMinVotes` of its voting methods (a majority by default).
 */
export function planApply(input: {
  pooled: RunFeatureSelectionResponse | null;
  perGroup: PerGroupRunResponse | null;
  votes: number;
  crossK: number;
  /** Per-group vote threshold of a per-group result; null or omitted = a majority. */
  groupMinVotes?: number | null;
}): ApplyPlan {
  if (input.perGroup) {
    const groupMinVotes = input.groupMinVotes ?? null;
    const rows = crossGroupRows(input.perGroup, groupMinVotes);
    return {
      kept: crossGroupKept(rows, input.crossK),
      rule:
        `kept by ${groupVotesRuleText(groupMinVotes)} in at least ${input.crossK} of ` +
        plural(rows[0]?.n_groups ?? 0, 'group'),
    };
  }
  const voting = input.pooled?.results.filter(isVotingResult).length ?? 0;
  return {
    kept: (input.pooled?.consensus ?? []).filter((row) => row.n_kept >= input.votes).map((row) => row.column),
    rule: `kept by at least ${input.votes} of ${plural(voting, 'method')}`,
  };
}

/** The Apply button's label: the count and the rule, so the click holds no surprise. */
export function applyButtonLabel(plan: ApplyPlan | null): string {
  if (!plan) return 'Apply to current workflow';
  return `Apply ${plural(plan.kept.length, 'column')} (${plan.rule})`;
}

/** `outcome ~ a + b`: the formula Apply writes into the first recipe. */
export function applyFormula(outcome: string, kept: string[]): string {
  return `${outcome} ~ ${kept.join(' + ')}`;
}

/**
 * Note under an unticked "Run per group" box when a group column is set: the
 * run stacks every group in one table. Null when there is one group or none.
 */
export function pooledGroupsNote(groupColumn: string | null, nGroups: number | null | undefined): string | null {
  if (!groupColumn) return null;
  if (nGroups !== null && nGroups !== undefined && nGroups < 2) return null;
  const groups = nGroups ? `all ${nGroups} groups` : 'every group';
  return (
    `Off: every method runs on ${groups} stacked together. Methods that use the order of rows ` +
    '(lags, Granger tests) read across group boundaries. Tick the box to run each group on its own rows.'
  );
}

/**
 * Why "Apply to current workflow" cannot write this page's result into the
 * workflow, or null when it can. The page's dataset must be the one loaded on
 * the Data tab, and the workflow's outcome, when it has one, must be the
 * page's outcome: otherwise the formula's left side would disagree with the
 * Data tab roles, and the workflow's outcome could land among the predictors.
 */
export function applyBlockReason(input: {
  fileId: string | null;
  outcome: string | null;
  workflowFileId: string | null;
  workflowFileName?: string | null;
  workflowOutcome: string | null;
}): string | null {
  if (!input.fileId) return null;
  if (!input.workflowFileId) {
    return 'Apply works on the dataset loaded on the Data tab, and none is loaded. Load this dataset there, then run again.';
  }
  if (input.fileId !== input.workflowFileId) {
    const current = input.workflowFileName ? ` (currently ${input.workflowFileName})` : '';
    return `Apply works on the dataset loaded on the Data tab${current}. Pick "Dataset loaded on the Data tab" above and run again, or load this dataset on the Data tab first.`;
  }
  if (input.outcome && input.workflowOutcome && input.workflowOutcome !== input.outcome) {
    return `The workflow's outcome is ${input.workflowOutcome}; feature selection ran on ${input.outcome}. Choose ${input.workflowOutcome} as the outcome here and run again, or make ${input.outcome} the outcome on the Data tab.`;
  }
  return null;
}
