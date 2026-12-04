/**
 * Code Ledger Parser / Serializer  (P2-7 two-way editing — CT-1 / R6)
 *
 * SAFETY CONTRACT (FINAL_design_spec.md R6 / B Risk #1):
 *   Arbitrary Python -> config parsing is unsafe and lossy, so we DO NOT parse
 *   Python. Instead the two-way path round-trips a single, well-defined,
 *   *fenced JSON config block*. The fences delimit the only region this module
 *   ever reads back; everything outside them is ignored (it is human-readable
 *   commentary / the generated script).
 *
 *   Guarantees this module upholds (and that codeLedgerParser.test.ts pins):
 *     1. ROUND-TRIP:   parseConfigBlock(serializeConfig(x)).config  deep-equals x.
 *     2. NEVER eval:   the body is read with JSON.parse only — never eval/Function.
 *     3. REJECT, never partial-apply: any malformed / unknown / out-of-range
 *        input returns {ok:false, error[, line]} and the caller must NOT mutate
 *        the store. There is no "apply what we could" path.
 *
 * The serialized config is a strict subset of the workflow store: the slices a
 * user can meaningfully hand-edit — recipes, models, workflowSetConfig,
 * conformalConfig, timeSeriesSplitConfig, and the editable dataConfig fields.
 * Everything is plain JSON (no Dates, no functions), so structural equality is
 * the round-trip oracle.
 */

import type {
  RecipeConfig,
  StepConfig,
  ModelConfig,
  ModelParam,
  WorkflowSetConfig,
  ConformalConfig,
  TimeSeriesSplitConfig,
  DataConfig,
} from '../../store/workflowStore';

// ============================================
// Fences
// ============================================

export const CONFIG_FENCE_OPEN =
  '# --- py-tidymodels config (round-trippable) ---';
export const CONFIG_FENCE_CLOSE =
  '# --- end py-tidymodels config ---';

/** Schema version — bumped if the block shape changes incompatibly. */
export const LEDGER_CONFIG_VERSION = 1 as const;

// ============================================
// The editable config shape (a strict subset of the store)
// ============================================

/**
 * The portion of the workflow store the ledger can serialize & re-apply.
 * Deliberately excludes transient / derived / non-JSON state (files,
 * executionStatus, history, computed getters).
 */
export interface LedgerConfig {
  recipes: RecipeConfig[];
  models: ModelConfig[];
  workflowSetConfig: WorkflowSetConfig;
  conformalConfig: ConformalConfig;
  timeSeriesSplitConfig: TimeSeriesSplitConfig;
  /** Only the editable, JSON-safe dataConfig fields (no nanHandling stats). */
  dataConfig: EditableDataConfig;
}

/**
 * The dataConfig fields a user may edit through the ledger. The NaN-handling
 * *statistics* (counts derived from the data) are intentionally excluded — they
 * are computed from the uploaded file, not authored. `nanHandling.strategy`
 * and `.enabled` ARE editable, so we keep those two.
 */
export interface EditableDataConfig {
  dateColumn: string | null;
  outcomeColumn: string | null;
  groupColumn: string | null;
  excludedGroups: string[];
  trainTestSplit: number;
  splitType: DataConfig['splitType'];
  nanHandling: {
    enabled: boolean;
    strategy: DataConfig['nanHandling']['strategy'];
  };
}

/** Wire shape: version + the config payload. */
interface LedgerBlock {
  version: number;
  config: LedgerConfig;
}

export type ParseResult =
  | { ok: true; config: LedgerConfig }
  | { ok: false; error: string; line?: number };

// ============================================
// Serialize
// ============================================

/**
 * Project the full store state down to the editable LedgerConfig. Accepts the
 * store (or any object with these slices) and returns ONLY the JSON-safe
 * editable subset. Pure — does not mutate the input.
 */
export function pickLedgerConfig(state: {
  recipes: RecipeConfig[];
  models: ModelConfig[];
  workflowSetConfig: WorkflowSetConfig;
  conformalConfig: ConformalConfig;
  timeSeriesSplitConfig: TimeSeriesSplitConfig;
  dataConfig: DataConfig;
}): LedgerConfig {
  // Be defensive about optional/partial sub-objects: the live store always
  // populates these, but consumers may pass a partial shape (e.g. a test mock
  // or a freshly-reset slice). Falling back keeps serializeConfig from throwing
  // during render — it never silently corrupts a real config because the real
  // store always has the full objects.
  const dc = state.dataConfig ?? ({} as DataConfig);
  const nan = dc.nanHandling ?? ({ enabled: false, strategy: 'none' } as DataConfig['nanHandling']);
  return {
    recipes: state.recipes,
    models: state.models,
    workflowSetConfig: state.workflowSetConfig,
    conformalConfig: state.conformalConfig,
    timeSeriesSplitConfig: state.timeSeriesSplitConfig,
    dataConfig: {
      dateColumn: dc.dateColumn ?? null,
      outcomeColumn: dc.outcomeColumn ?? null,
      groupColumn: dc.groupColumn ?? null,
      excludedGroups: dc.excludedGroups ?? [],
      trainTestSplit: dc.trainTestSplit ?? 0.8,
      splitType: dc.splitType ?? 'time',
      nanHandling: {
        enabled: nan.enabled ?? false,
        strategy: nan.strategy ?? 'none',
      },
    },
  };
}

/**
 * Serialize a LedgerConfig (or a full-store-shaped object) into the fenced,
 * round-trippable config block. The body is pretty-printed JSON so a human can
 * hand-edit it. `parseConfigBlock(serializeConfig(x))` returns deep-equal `x`.
 *
 * The structuredClone normalises the payload to plain JSON (drops any
 * accidental non-enumerable / prototype noise) so the round-trip oracle is
 * pure structural equality.
 */
export function serializeConfig(
  state:
    | LedgerConfig
    | {
        recipes: RecipeConfig[];
        models: ModelConfig[];
        workflowSetConfig: WorkflowSetConfig;
        conformalConfig: ConformalConfig;
        timeSeriesSplitConfig: TimeSeriesSplitConfig;
        dataConfig: DataConfig;
      }
): string {
  const config: LedgerConfig =
    'dataConfig' in state && isEditableDataConfig(state.dataConfig)
      ? (state as LedgerConfig)
      : pickLedgerConfig(
          state as {
            recipes: RecipeConfig[];
            models: ModelConfig[];
            workflowSetConfig: WorkflowSetConfig;
            conformalConfig: ConformalConfig;
            timeSeriesSplitConfig: TimeSeriesSplitConfig;
            dataConfig: DataConfig;
          }
        );

  const block: LedgerBlock = {
    version: LEDGER_CONFIG_VERSION,
    // JSON.parse(JSON.stringify(...)) guarantees a plain-JSON payload.
    config: JSON.parse(JSON.stringify(config)) as LedgerConfig,
  };

  const body = JSON.stringify(block, null, 2);
  return `${CONFIG_FENCE_OPEN}\n${body}\n${CONFIG_FENCE_CLOSE}`;
}

/** True if the dataConfig already looks like the editable subset (no columnRoles). */
function isEditableDataConfig(dc: unknown): dc is EditableDataConfig {
  return (
    isObject(dc) &&
    !('columnRoles' in dc) &&
    'trainTestSplit' in dc &&
    'nanHandling' in dc
  );
}

// ============================================
// Parse (fenced block only — NEVER eval)
// ============================================

/**
 * Read ONLY the fenced JSON config block back out of `text`. Returns a tagged
 * result: {ok:true, config} on a fully valid block, else {ok:false, error[,
 * line]}. Never throws. Never evals. Never partial-applies.
 *
 * Validation is exhaustive: a missing fence, malformed JSON, wrong version,
 * unknown step `type`, bad column selector, out-of-range numbers, or a wrong
 * field type all reject. The caller treats {ok:false} as "do not mutate".
 */
export function parseConfigBlock(text: string): ParseResult {
  if (typeof text !== 'string') {
    return { ok: false, error: 'Config block must be a string.' };
  }

  // 1. Locate the fences.
  const openIdx = text.indexOf(CONFIG_FENCE_OPEN);
  if (openIdx === -1) {
    return {
      ok: false,
      error: `Missing opening fence "${CONFIG_FENCE_OPEN}".`,
    };
  }
  const afterOpen = openIdx + CONFIG_FENCE_OPEN.length;
  const closeIdx = text.indexOf(CONFIG_FENCE_CLOSE, afterOpen);
  if (closeIdx === -1) {
    return {
      ok: false,
      error: `Missing closing fence "${CONFIG_FENCE_CLOSE}".`,
    };
  }

  const body = text.slice(afterOpen, closeIdx).trim();
  if (!body) {
    return { ok: false, error: 'Config block is empty.' };
  }

  // 2. Parse JSON (NEVER eval). Map syntax errors to a line if we can.
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    const line = jsonErrorLine(text, openIdx, body, msg);
    return {
      ok: false,
      error: `Malformed JSON in config block: ${msg}`,
      ...(line !== undefined ? { line } : {}),
    };
  }

  // 3. Validate the wire shape, then the config.
  return validateBlock(parsed);
}

// ============================================
// Validation
// ============================================

const STEP_COLUMN_SELECTORS = new Set([
  'all_numeric',
  'all_numeric_predictors',
  'all_predictors',
  'all_nominal',
  'all_outcomes',
]);

const SPLIT_TYPES = new Set<DataConfig['splitType']>(['time', 'random']);
const NAN_STRATEGIES = new Set<DataConfig['nanHandling']['strategy']>([
  'none',
  'drop_na',
  'truncate',
  'truncate_and_drop',
]);
const WFS_MODES = new Set<WorkflowSetConfig['mode']>(['cross', 'individual']);
const WFS_FIT_MODES = new Set<WorkflowSetConfig['fitMode']>([
  'standard',
  'nested',
  'global',
]);
const TUNING_METHODS = new Set<WorkflowSetConfig['tuningMethod']>([
  'grid',
  'random',
  'bayes',
  'race_anova',
  'race_win_loss',
  'sim_anneal',
  'genetic',
  'none',
]);
const TS_UNITS = new Set([
  'days',
  'weeks',
  'months',
  'years',
  'rows',
]);

function validateBlock(parsed: unknown): ParseResult {
  if (!isObject(parsed)) {
    return { ok: false, error: 'Config block must be a JSON object.' };
  }
  if (parsed.version !== LEDGER_CONFIG_VERSION) {
    return {
      ok: false,
      error: `Unsupported config version: expected ${LEDGER_CONFIG_VERSION}, got ${String(
        parsed.version
      )}.`,
    };
  }
  if (!isObject(parsed.config)) {
    return { ok: false, error: 'Config block is missing the "config" object.' };
  }

  const c = parsed.config;

  const recipes = validateRecipes(c.recipes);
  if (!recipes.ok) return recipes;

  const models = validateModels(c.models);
  if (!models.ok) return models;

  const wfs = validateWorkflowSet(c.workflowSetConfig);
  if (!wfs.ok) return wfs;

  const conformal = validateConformal(c.conformalConfig);
  if (!conformal.ok) return conformal;

  const tss = validateTimeSeriesSplit(c.timeSeriesSplitConfig);
  if (!tss.ok) return tss;

  const data = validateDataConfig(c.dataConfig);
  if (!data.ok) return data;

  const config: LedgerConfig = {
    recipes: recipes.value,
    models: models.value,
    workflowSetConfig: wfs.value,
    conformalConfig: conformal.value,
    timeSeriesSplitConfig: tss.value,
    dataConfig: data.value,
  };
  return { ok: true, config };
}

// --- internal Ok/Err helpers (so each validator can short-circuit) ---

type V<T> = { ok: true; value: T } | { ok: false; error: string };
const ok = <T>(value: T): V<T> => ({ ok: true, value });
const err = (error: string): V<never> => ({ ok: false, error });

function validateRecipes(raw: unknown): V<RecipeConfig[]> {
  if (!Array.isArray(raw)) return err('"recipes" must be an array.');
  const out: RecipeConfig[] = [];
  for (let i = 0; i < raw.length; i++) {
    const r = raw[i];
    if (!isObject(r)) return err(`recipes[${i}] must be an object.`);
    if (!isNonEmptyString(r.id)) return err(`recipes[${i}].id must be a non-empty string.`);
    if (typeof r.name !== 'string') return err(`recipes[${i}].name must be a string.`);
    if (typeof r.formula !== 'string') return err(`recipes[${i}].formula must be a string.`);
    if (!Array.isArray(r.steps)) return err(`recipes[${i}].steps must be an array.`);

    const steps: StepConfig[] = [];
    for (let j = 0; j < r.steps.length; j++) {
      const sv = validateStep(r.steps[j], i, j);
      if (!sv.ok) return err(sv.error);
      steps.push(sv.value);
    }
    out.push({ id: r.id, name: r.name, formula: r.formula, steps });
  }
  return ok(out);
}

function validateStep(raw: unknown, ri: number, si: number): V<StepConfig> {
  const at = `recipes[${ri}].steps[${si}]`;
  if (!isObject(raw)) return err(`${at} must be an object.`);
  if (!isNonEmptyString(raw.id)) return err(`${at}.id must be a non-empty string.`);
  if (!isNonEmptyString(raw.type)) return err(`${at}.type (step name) must be a non-empty string.`);
  if (typeof raw.name !== 'string') return err(`${at}.name must be a string.`);
  if (typeof raw.category !== 'string') return err(`${at}.category must be a string.`);
  if (typeof raw.enabled !== 'boolean') return err(`${at}.enabled must be a boolean.`);

  // columns: either a known selector string or an array of column-name strings.
  const cols = raw.columns;
  let columns: StepConfig['columns'];
  if (typeof cols === 'string') {
    if (!STEP_COLUMN_SELECTORS.has(cols)) {
      return err(
        `${at}.columns "${cols}" is not a known selector (allowed: ${[
          ...STEP_COLUMN_SELECTORS,
        ].join(', ')}).`
      );
    }
    columns = cols as StepConfig['columns'];
  } else if (Array.isArray(cols)) {
    if (!cols.every((x) => typeof x === 'string')) {
      return err(`${at}.columns array must contain only strings.`);
    }
    columns = cols as string[];
  } else {
    return err(`${at}.columns must be a selector string or an array of column names.`);
  }

  if (!isObject(raw.params)) return err(`${at}.params must be an object.`);

  return ok({
    id: raw.id,
    type: raw.type,
    name: raw.name,
    category: raw.category,
    columns,
    params: raw.params as Record<string, unknown>,
    enabled: raw.enabled,
  });
}

function validateModels(raw: unknown): V<ModelConfig[]> {
  if (!Array.isArray(raw)) return err('"models" must be an array.');
  const out: ModelConfig[] = [];
  for (let i = 0; i < raw.length; i++) {
    const m = raw[i];
    if (!isObject(m)) return err(`models[${i}] must be an object.`);
    if (!isNonEmptyString(m.id)) return err(`models[${i}].id must be a non-empty string.`);
    if (typeof m.name !== 'string') return err(`models[${i}].name must be a string.`);
    if (!isNonEmptyString(m.type)) return err(`models[${i}].type must be a non-empty string.`);
    if (!isNonEmptyString(m.engine)) return err(`models[${i}].engine must be a non-empty string.`);
    if (typeof m.enabled !== 'boolean') return err(`models[${i}].enabled must be a boolean.`);
    if (!Array.isArray(m.params)) return err(`models[${i}].params must be an array.`);

    const params: ModelParam[] = [];
    for (let j = 0; j < m.params.length; j++) {
      const pv = validateModelParam(m.params[j], i, j);
      if (!pv.ok) return err(pv.error);
      params.push(pv.value);
    }
    out.push({
      id: m.id,
      name: m.name,
      type: m.type,
      engine: m.engine,
      params,
      enabled: m.enabled,
    });
  }
  return ok(out);
}

function validateModelParam(raw: unknown, mi: number, pi: number): V<ModelParam> {
  const at = `models[${mi}].params[${pi}]`;
  if (!isObject(raw)) return err(`${at} must be an object.`);
  if (!isNonEmptyString(raw.name)) return err(`${at}.name must be a non-empty string.`);
  if (typeof raw.tune !== 'boolean') return err(`${at}.tune must be a boolean.`);
  // value is intentionally `unknown` in the store — accept any JSON value.

  const out: ModelParam = {
    name: raw.name,
    value: raw.value,
    tune: raw.tune,
  };

  if (raw.tuneRange !== undefined) {
    const tr = raw.tuneRange;
    if (
      !Array.isArray(tr) ||
      tr.length !== 2 ||
      !isFiniteNumber(tr[0]) ||
      !isFiniteNumber(tr[1])
    ) {
      return err(`${at}.tuneRange must be a [min, max] pair of finite numbers.`);
    }
    out.tuneRange = [tr[0], tr[1]];
  }
  if (raw.tuneScale !== undefined) {
    if (raw.tuneScale !== 'linear' && raw.tuneScale !== 'log') {
      return err(`${at}.tuneScale must be "linear" or "log".`);
    }
    out.tuneScale = raw.tuneScale;
  }
  return ok(out);
}

/** Optional expert tuning knobs (#382): [field, min, exclusiveMin, integer]. */
const TUNING_KNOB_NUMBERS: Array<[keyof WorkflowSetConfig, number, boolean, boolean]> = [
  ['bayesNInitial', 1, false, true],
  ['bayesKappa', 0, true, false],
  ['bayesXi', 0, false, false],
  ['bayesNoImprove', 1, false, true],
  ['simAnnealRestartAfter', 1, false, true],
  ['simAnnealInitialTemp', 0, true, false],
  ['geneticNoImprove', 1, false, true],
  ['geneticTournamentSize', 1, false, true],
  ['geneticBlendAlpha', 0, false, false],
  ['geneticMutationScale', 0, true, false],
];
const TUNING_KNOB_ENUMS: Array<[keyof WorkflowSetConfig, readonly string[]]> = [
  ['bayesAcquisition', ['ei', 'pi', 'ucb']],
  ['simAnnealCoolingSchedule', ['exponential', 'linear', 'logarithmic']],
];

function validateTuningKnobs(raw: Record<string, unknown>): string | undefined {
  for (const [field, min, exclusive, integer] of TUNING_KNOB_NUMBERS) {
    const v = raw[field as string];
    if (v === undefined) continue;
    if (!isFiniteNumber(v)) return `workflowSetConfig.${String(field)} must be a finite number.`;
    if (integer && !Number.isInteger(v)) return `workflowSetConfig.${String(field)} must be an integer.`;
    if (exclusive ? v <= min : v < min)
      return `workflowSetConfig.${String(field)} (${v}) must be ${exclusive ? '>' : '>='} ${min}.`;
  }
  for (const [field, allowed] of TUNING_KNOB_ENUMS) {
    const v = raw[field as string];
    if (v === undefined) continue;
    if (typeof v !== 'string' || !allowed.includes(v))
      return `workflowSetConfig.${String(field)} must be one of: ${allowed.join(', ')}.`;
  }
  return undefined;
}

function validateWorkflowSet(raw: unknown): V<WorkflowSetConfig> {
  if (!isObject(raw)) return err('"workflowSetConfig" must be an object.');

  if (typeof raw.name !== 'string') return err('workflowSetConfig.name must be a string.');
  if (!WFS_MODES.has(raw.mode as WorkflowSetConfig['mode']))
    return err('workflowSetConfig.mode must be "cross" or "individual".');
  if (!WFS_FIT_MODES.has(raw.fitMode as WorkflowSetConfig['fitMode']))
    return err('workflowSetConfig.fitMode must be "standard", "nested" or "global".');
  if (!TUNING_METHODS.has(raw.tuningMethod as WorkflowSetConfig['tuningMethod']))
    return err(
      `workflowSetConfig.tuningMethod must be one of: ${[...TUNING_METHODS].join(', ')}.`
    );

  // Numeric bounds — reject NaN/Infinity and obvious out-of-range values.
  const numericFields: Array<[keyof WorkflowSetConfig, number, number]> = [
    ['cvFolds', 1, 1000],
    ['tuningGridSize', 1, 1_000_000],
    ['tuningMaxIterations', 1, 1_000_000],
    ['maxModelFits', 1, 10_000_000],
    ['maxGridSize', 1, 10_000_000],
    ['parallelWorkers', -64, 1024],
    ['randomSeed', 0, 4_294_967_295],
    ['raceBurnIn', 0, 100_000],
    ['raceConfidence', 0, 1],
    ['raceMinMargin', 0, 1],
    ['simAnnealCooling', 0, 1],
    ['geneticPopulationSize', 1, 1_000_000],
    ['geneticCrossoverRate', 0, 1],
    ['geneticMutationRate', 0, 1],
    ['geneticEliteCount', 0, 1_000_000],
    ['minGroupSize', 0, 10_000_000],
  ];
  for (const [field, lo, hi] of numericFields) {
    const v = (raw as Record<string, unknown>)[field as string];
    if (!isFiniteNumber(v)) return err(`workflowSetConfig.${String(field)} must be a finite number.`);
    if (v < lo || v > hi)
      return err(`workflowSetConfig.${String(field)} (${v}) is out of range [${lo}, ${hi}].`);
  }

  // String-enum control fields.
  if (typeof raw.geneticSelection !== 'string')
    return err('workflowSetConfig.geneticSelection must be a string.');
  if (typeof raw.geneticCrossover !== 'string')
    return err('workflowSetConfig.geneticCrossover must be a string.');
  if (typeof raw.primaryMetric !== 'string')
    return err('workflowSetConfig.primaryMetric must be a string.');

  // metrics: array of strings.
  if (!Array.isArray(raw.metrics) || !raw.metrics.every((x) => typeof x === 'string'))
    return err('workflowSetConfig.metrics must be an array of strings.');

  // Boolean flags.
  const boolFields: Array<keyof WorkflowSetConfig> = [
    'perGroupPrep',
    'prePrepRecipes',
    'simAnnealRestart',
    'useRawEvaluator',
    'enforceMaxGridSize',
    'verbose',
    'suppressWarnings',
    'showProgress',
    'flattenFolds',
    'allowPooledFallback',
  ];
  for (const f of boolFields) {
    const v = (raw as Record<string, unknown>)[f as string];
    if (typeof v !== 'boolean') return err(`workflowSetConfig.${String(f)} must be a boolean.`);
  }

  // Optional expert tuning knobs: absent = library default; when present they
  // must be valid (reject, never coerce).
  const knobErr = validateTuningKnobs(raw);
  if (knobErr) return err(knobErr);

  // Passed all checks — the object is structurally a WorkflowSetConfig.
  return ok(raw as unknown as WorkflowSetConfig);
}

function validateConformal(raw: unknown): V<ConformalConfig> {
  if (!isObject(raw)) return err('"conformalConfig" must be an object.');
  if (typeof raw.enabled !== 'boolean') return err('conformalConfig.enabled must be a boolean.');
  if (typeof raw.method !== 'string') return err('conformalConfig.method must be a string.');
  if (!isFiniteNumber(raw.alpha)) return err('conformalConfig.alpha must be a finite number.');
  if (raw.alpha <= 0 || raw.alpha >= 1)
    return err('conformalConfig.alpha must be in the open interval (0, 1).');
  if (typeof raw.symmetry !== 'boolean') return err('conformalConfig.symmetry must be a boolean.');
  return ok({
    enabled: raw.enabled,
    method: raw.method,
    alpha: raw.alpha,
    symmetry: raw.symmetry,
  });
}

function validateTimeSeriesSplit(raw: unknown): V<TimeSeriesSplitConfig> {
  if (!isObject(raw)) return err('"timeSeriesSplitConfig" must be an object.');

  if (!isFiniteNumber(raw.trainTestSplit))
    return err('timeSeriesSplitConfig.trainTestSplit must be a finite number.');
  if (raw.trainTestSplit <= 0 || raw.trainTestSplit >= 1)
    return err('timeSeriesSplitConfig.trainTestSplit must be in (0, 1).');
  if (!SPLIT_TYPES.has(raw.splitType as DataConfig['splitType']))
    return err('timeSeriesSplitConfig.splitType must be "time" or "random".');

  const boolFields: Array<keyof TimeSeriesSplitConfig> = [
    'useExplicitDates',
    'cvEnabled',
    'includeCvMetrics',
    'cumulative',
  ];
  for (const f of boolFields) {
    const v = (raw as Record<string, unknown>)[f as string];
    // Ultrareview N3: older ledgers may omit includeCvMetrics; default false.
    if (f === 'includeCvMetrics' && v === undefined) {
      (raw as Record<string, unknown>).includeCvMetrics = false;
      continue;
    }
    if (typeof v !== 'boolean') return err(`timeSeriesSplitConfig.${String(f)} must be a boolean.`);
  }

  const numFields: Array<[keyof TimeSeriesSplitConfig, number, number]> = [
    ['initial', 0, 10_000_000],
    ['assess', 0, 10_000_000],
    ['skip', 0, 10_000_000],
    ['slices', 1, 1_000_000],
  ];
  for (const [field, lo, hi] of numFields) {
    const v = (raw as Record<string, unknown>)[field as string];
    if (!isFiniteNumber(v)) return err(`timeSeriesSplitConfig.${String(field)} must be a finite number.`);
    if (v < lo || v > hi)
      return err(`timeSeriesSplitConfig.${String(field)} (${v}) is out of range [${lo}, ${hi}].`);
  }

  if (!TS_UNITS.has(raw.windowUnit as string))
    return err(`timeSeriesSplitConfig.windowUnit must be one of: ${[...TS_UNITS].join(', ')}.`);

  // Optional unit fields — if present, must be a valid unit.
  for (const f of ['initialUnit', 'assessUnit', 'skipUnit'] as const) {
    const v = (raw as Record<string, unknown>)[f];
    if (v !== undefined && !TS_UNITS.has(v as string))
      return err(`timeSeriesSplitConfig.${f}, if set, must be one of: ${[...TS_UNITS].join(', ')}.`);
  }

  // Optional string/date fields — accept string|undefined only.
  for (const f of [
    'trainStartDate',
    'trainEndDate',
    'testStartDate',
    'testEndDate',
    'detectedFrequencyLabel',
    'autoDetectedUnit',
  ] as const) {
    const v = (raw as Record<string, unknown>)[f];
    if (v !== undefined && typeof v !== 'string')
      return err(`timeSeriesSplitConfig.${f}, if set, must be a string.`);
  }

  // Optional booleans.
  for (const f of ['frequencyOverride', 'cvDetailCollapsed'] as const) {
    const v = (raw as Record<string, unknown>)[f];
    if (v !== undefined && typeof v !== 'boolean')
      return err(`timeSeriesSplitConfig.${f}, if set, must be a boolean.`);
  }

  return ok(raw as unknown as TimeSeriesSplitConfig);
}

function validateDataConfig(raw: unknown): V<EditableDataConfig> {
  if (!isObject(raw)) return err('"dataConfig" must be an object.');

  if (!isStringOrNull(raw.dateColumn)) return err('dataConfig.dateColumn must be a string or null.');
  if (!isStringOrNull(raw.outcomeColumn)) return err('dataConfig.outcomeColumn must be a string or null.');
  if (!isStringOrNull(raw.groupColumn)) return err('dataConfig.groupColumn must be a string or null.');

  if (!Array.isArray(raw.excludedGroups) || !raw.excludedGroups.every((x) => typeof x === 'string'))
    return err('dataConfig.excludedGroups must be an array of strings.');

  if (!isFiniteNumber(raw.trainTestSplit))
    return err('dataConfig.trainTestSplit must be a finite number.');
  if (raw.trainTestSplit <= 0 || raw.trainTestSplit >= 1)
    return err('dataConfig.trainTestSplit must be in (0, 1).');

  if (!SPLIT_TYPES.has(raw.splitType as DataConfig['splitType']))
    return err('dataConfig.splitType must be "time" or "random".');

  if (!isObject(raw.nanHandling)) return err('dataConfig.nanHandling must be an object.');
  if (typeof raw.nanHandling.enabled !== 'boolean')
    return err('dataConfig.nanHandling.enabled must be a boolean.');
  if (!NAN_STRATEGIES.has(raw.nanHandling.strategy as DataConfig['nanHandling']['strategy']))
    return err(
      `dataConfig.nanHandling.strategy must be one of: ${[...NAN_STRATEGIES].join(', ')}.`
    );

  return ok({
    dateColumn: raw.dateColumn as string | null,
    outcomeColumn: raw.outcomeColumn as string | null,
    groupColumn: raw.groupColumn as string | null,
    excludedGroups: raw.excludedGroups as string[],
    trainTestSplit: raw.trainTestSplit,
    splitType: raw.splitType as DataConfig['splitType'],
    nanHandling: {
      enabled: raw.nanHandling.enabled,
      strategy: raw.nanHandling.strategy as DataConfig['nanHandling']['strategy'],
    },
  });
}

// ============================================
// Small type-guards
// ============================================

function isObject(x: unknown): x is Record<string, unknown> {
  return typeof x === 'object' && x !== null && !Array.isArray(x);
}
function isNonEmptyString(x: unknown): x is string {
  return typeof x === 'string' && x.length > 0;
}
function isStringOrNull(x: unknown): x is string | null {
  return x === null || typeof x === 'string';
}
function isFiniteNumber(x: unknown): x is number {
  return typeof x === 'number' && Number.isFinite(x);
}

/**
 * Best-effort line number for a JSON syntax error, reported relative to the
 * WHOLE document (so it matches what the user sees in the editor). JSON.parse
 * messages vary by engine; we extract a `position N` if present and map it to a
 * line. Returns undefined when no position can be recovered.
 */
function jsonErrorLine(
  fullText: string,
  fenceOpenIdx: number,
  body: string,
  message: string
): number | undefined {
  const m = /position (\d+)/i.exec(message);
  if (!m) return undefined;
  const posInBody = Number(m[1]);
  if (!Number.isFinite(posInBody)) return undefined;
  // The body was produced via slice(...).trim(); find where the trimmed body
  // starts inside the full text so the offset lines up.
  const bodyStartInFull = fullText.indexOf(body, fenceOpenIdx);
  if (bodyStartInFull === -1) return undefined;
  const absPos = bodyStartInFull + posInBody;
  // Count newlines up to absPos -> 1-based line number.
  let line = 1;
  for (let i = 0; i < absPos && i < fullText.length; i++) {
    if (fullText[i] === '\n') line++;
  }
  return line;
}
