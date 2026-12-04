/**
 * Code Ledger Python Parser  (P2-7 / R6 / CT-1 — TRUE two-way editing path)
 *
 * This module is the second, *richer* half of the two-way Code Ledger. Where
 * `codeLedgerParser.ts` round-trips a fenced JSON block (the safe, schema-pinned
 * path that stays the export-only `Raw ⌥R` mirror + the safe-block editor), THIS
 * module parses the *generated py-tidymodels Python* itself back into the
 * workflow config.
 *
 * SAFETY CONTRACT (identical guarantees to the JSON path — load-bearing):
 *   1. NEVER eval. The source is read line-by-line with a hand-written, total
 *      recognizer. There is no `eval`, no `new Function`, no `import()`, no
 *      template execution — nothing in this file ever *runs* the input. A line
 *      is only ever string-matched against a fixed set of regexes.
 *   2. REJECT, never partial-apply. `parseGeneratedCode(src)` returns
 *      `{ok:true, config}` only when EVERY meaningful (non-blank, non-comment,
 *      non-boilerplate) line is recognized AND every value is in range. The
 *      first line it cannot recognize, or any out-of-range / ambiguous / wrong
 *      value, returns `{ok:false, error, line?}` with the 1-based line number of
 *      the offending source line. There is no "apply what we could" path — the
 *      caller treats `{ok:false}` as "do not mutate the store at all".
 *   3. TOTAL against what the app generates. Every construct the canonical
 *      emitter (`generateLedgerScript`, below) produces is recognized, so
 *      `parseGeneratedCode(generateLedgerScript(cfg)).config` deep-equals `cfg`.
 *
 * Why a dedicated emitter (`generateLedgerScript`)?
 *   The display-oriented `utils/codeGenerator.ts` is intentionally *lossy*: it
 *   drops default-valued params, omits ids/names/categories, skips disabled
 *   steps, and re-shapes tuning controls for readability. That output cannot
 *   round-trip the full `LedgerConfig` deep-equal. The editing path needs a
 *   *lossless* projection, so this module emits its own Python — one line per
 *   binding, mirroring the real generated shapes (`Recipe("...").step_x(...)`,
 *   `model_spec = type(...).set_engine(...).set_mode(...)`,
 *   `WorkflowSet.from_cross(...)`, `tune_grid(...)`, `initial_time_split(...)`,
 *   `conformal_predict(...)`) — but carries every field the config needs so the
 *   parser is total and the round-trip is exact. The lossy display generator is
 *   untouched and still drives the read-only sectioned preview + `Raw ⌥R`.
 *
 * The reconstructed shape is the same `LedgerConfig` the JSON path uses, so the
 * caller can apply it through the EXACT same existing store setters.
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
import type { LedgerConfig, EditableDataConfig, ParseResult } from './codeLedgerParser';
import { pickLedgerConfig } from './codeLedgerParser';

// ============================================
// Fences (the canonical-Python region this module reads / writes)
// ============================================

/**
 * The generated-Python ledger lives between these markers. Everything outside
 * them is ignored (the user's surrounding script / commentary), exactly like
 * the JSON path treats text outside its fences. The fences are valid Python
 * comments so the emitted script stays runnable.
 */
export const PY_LEDGER_FENCE_OPEN =
  '# === py-tidymodels ledger (two-way editable Python) ===';
export const PY_LEDGER_FENCE_CLOSE =
  '# === end py-tidymodels ledger ===';

/** Bumped if the emitted Python shape changes incompatibly. */
export const PY_LEDGER_VERSION = 1 as const;
const PY_VERSION_LINE = `# ledger-version: ${PY_LEDGER_VERSION}`;

// ============================================
// Re-export the result type so callers have one import surface
// ============================================

export type { ParseResult } from './codeLedgerParser';

// ============================================
// Canonical enums (must match the store union types exactly)
// ============================================

type StepSelector =
  | 'all_numeric'
  | 'all_numeric_predictors'
  | 'all_predictors'
  | 'all_nominal'
  | 'all_outcomes';

/**
 * Stored selector constant <-> Python selector call. This is a strict BIJECTION
 * so the round-trip is exact: the store carries five distinct selector
 * constants (incl. both `all_numeric` and the library-canonical
 * `all_numeric_predictors`), so each maps to its own Python token. The
 * display-oriented codeGenerator.pySelector intentionally COLLAPSES
 * `all_numeric`→`all_numeric_predictors()` for readability — but that is lossy
 * and cannot round-trip, so the editing emitter keeps the names 1:1 instead.
 */
const STORE_TO_PY_SELECTOR: Record<StepSelector, string> = {
  all_numeric: 'all_numeric()',
  all_numeric_predictors: 'all_numeric_predictors()',
  all_predictors: 'all_predictors()',
  all_nominal: 'all_nominal()',
  all_outcomes: 'all_outcomes()',
};
/** Python selector call -> stored selector constant (the exact inverse). */
const PY_SELECTOR_TO_STORE: Record<string, StepSelector> = Object.fromEntries(
  (Object.keys(STORE_TO_PY_SELECTOR) as StepSelector[]).map((k) => [
    STORE_TO_PY_SELECTOR[k],
    k,
  ])
) as Record<string, StepSelector>;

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
const SPLIT_TYPES = new Set<DataConfig['splitType']>(['time', 'random']);
const NAN_STRATEGIES = new Set<DataConfig['nanHandling']['strategy']>([
  'none',
  'drop_na',
  'truncate',
  'truncate_and_drop',
]);
const TS_UNITS = new Set([
  'days',
  'weeks',
  'months',
  'years',
  'rows',
]);
const TUNE_SCALES = new Set(['linear', 'log']);

// ============================================
// Numeric range table (shared by emit-validation and parse-validation)
// ============================================

const WFS_NUM_RANGES: Array<[keyof WorkflowSetConfig, number, number]> = [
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

const WFS_BOOL_FIELDS: Array<keyof WorkflowSetConfig> = [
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

/**
 * Optional expert tuning knobs (#382). Emitted only when set, so an unset knob
 * stays unset (library default) after a round-trip. [field, min, exclusiveMin, integer]
 */
const WFS_OPTIONAL_NUMS: Array<[keyof WorkflowSetConfig, number, boolean, boolean]> = [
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
const WFS_OPTIONAL_ENUMS: Array<[keyof WorkflowSetConfig, readonly string[]]> = [
  ['bayesAcquisition', ['ei', 'pi', 'ucb']],
  ['simAnnealCoolingSchedule', ['exponential', 'linear', 'logarithmic']],
];

const TSS_NUM_RANGES: Array<[keyof TimeSeriesSplitConfig, number, number]> = [
  ['initial', 0, 10_000_000],
  ['assess', 0, 10_000_000],
  ['skip', 0, 10_000_000],
  ['slices', 1, 1_000_000],
];
const TSS_BOOL_FIELDS: Array<keyof TimeSeriesSplitConfig> = [
  'useExplicitDates',
  'cvEnabled',
  'includeCvMetrics',
  'cumulative',
];

// ============================================
// Python literal <-> JS value  (NEVER eval — pure string parsing)
// ============================================

/**
 * Emit a JS value as a Python literal. Mirrors `codeGenerator.pyVal` but is the
 * *lossless* inverse of `parsePyValue`: it round-trips strings, booleans, null,
 * finite numbers, and (recursively) arrays of those. Anything else is rejected
 * at emit time (it would not round-trip), so the emitter is total over the
 * value space the parser accepts.
 */
function emitPyValue(v: unknown): string | null {
  if (v === null || v === undefined) return 'None';
  if (v === true) return 'True';
  if (v === false) return 'False';
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return null;
    return numberToPy(v);
  }
  if (typeof v === 'string') return JSON.stringify(v); // double-quoted, escaped
  if (Array.isArray(v)) {
    const parts: string[] = [];
    for (const el of v) {
      const p = emitPyValue(el);
      if (p === null) return null;
      parts.push(p);
    }
    return `[${parts.join(', ')}]`;
  }
  return null;
}

/** Render a finite number the way Python would (no trailing `.0` noise issues). */
function numberToPy(n: number): string {
  // Integers render without a decimal point; floats keep their JS string form,
  // which JSON.parse reads back identically.
  return Object.is(n, -0) ? '0' : String(n);
}

type ValueParse =
  | { ok: true; value: unknown }
  | { ok: false; error: string };

/**
 * Parse a Python literal token into a JS value WITHOUT eval. Supports exactly
 * the literal forms `emitPyValue` produces:
 *   None | True | False | <number> | "<string>" | [ <literal>, ... ]
 * Anything else (identifiers, function calls, dicts, f-strings, comprehensions)
 * is rejected — there is no execution path.
 */
function parsePyValue(token: string): ValueParse {
  const t = token.trim();
  if (t === '') return { ok: false, error: 'empty value' };
  if (t === 'None') return { ok: true, value: null };
  if (t === 'True') return { ok: true, value: true };
  if (t === 'False') return { ok: true, value: false };

  // String literal (double or single quoted). Convert to a JSON string and
  // JSON.parse it — never eval.
  if (
    (t.startsWith('"') && t.endsWith('"') && t.length >= 2) ||
    (t.startsWith("'") && t.endsWith("'") && t.length >= 2)
  ) {
    const inner = t.slice(1, -1);
    // Reject embedded *unescaped* quotes of the delimiter (would mean the token
    // is actually two values / a call) — keeps the recognizer unambiguous.
    const json = `"${inner.replace(/\\'/g, "'").replace(/"/g, '\\"')}"`;
    try {
      const parsed = JSON.parse(json);
      if (typeof parsed !== 'string') return { ok: false, error: `bad string literal: ${t}` };
      return { ok: true, value: parsed };
    } catch {
      return { ok: false, error: `bad string literal: ${t}` };
    }
  }

  // List literal.
  if (t.startsWith('[') && t.endsWith(']')) {
    const elems = splitTopLevel(t.slice(1, -1));
    const out: unknown[] = [];
    for (const e of elems) {
      const trimmed = e.trim();
      if (trimmed === '') continue; // tolerate trailing comma / empty list
      const r = parsePyValue(trimmed);
      if (!r.ok) return r;
      out.push(r.value);
    }
    return { ok: true, value: out };
  }

  // Number (integer or float, optional sign / exponent). No leading-zero hex,
  // no `inf`/`nan` — those are not finite JSON numbers and must reject.
  if (/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(t)) {
    const n = Number(t);
    if (!Number.isFinite(n)) return { ok: false, error: `non-finite number: ${t}` };
    return { ok: true, value: n };
  }

  return { ok: false, error: `unrecognized value literal: ${t}` };
}

/**
 * Split a comma-separated argument string at top level only (respecting (), [],
 * {} nesting and quoted strings). Used to break `a=1, b=[2,3], c="x,y"` into its
 * three logical args without a parser generator.
 */
function splitTopLevel(s: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let quote: string | null = null;
  let buf = '';
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quote) {
      buf += ch;
      if (ch === '\\') {
        // copy the escaped char verbatim
        if (i + 1 < s.length) {
          buf += s[i + 1];
          i++;
        }
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      buf += ch;
      continue;
    }
    if (ch === '(' || ch === '[' || ch === '{') depth++;
    else if (ch === ')' || ch === ']' || ch === '}') depth--;
    if (ch === ',' && depth === 0) {
      out.push(buf);
      buf = '';
      continue;
    }
    buf += ch;
  }
  if (buf.trim() !== '' || out.length > 0) out.push(buf);
  return out;
}

/**
 * Parse a kwarg argument list (the inside of `f(...)`) into an ordered list of
 * `[key, valueToken]` pairs. Rejects positionals and malformed `k=v`.
 */
type KwargParse =
  | { ok: true; pairs: Array<[string, string]> }
  | { ok: false; error: string };

function parseKwargs(argStr: string): KwargParse {
  const pairs: Array<[string, string]> = [];
  const trimmed = argStr.trim();
  if (trimmed === '') return { ok: true, pairs };
  for (const raw of splitTopLevel(trimmed)) {
    const seg = raw.trim();
    if (seg === '') continue;
    const eq = findTopLevelEquals(seg);
    if (eq === -1) return { ok: false, error: `expected keyword argument, got "${seg}"` };
    const key = seg.slice(0, eq).trim();
    const val = seg.slice(eq + 1).trim();
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) {
      return { ok: false, error: `invalid argument name "${key}"` };
    }
    pairs.push([key, val]);
  }
  return { ok: true, pairs };
}

/** Index of the first top-level `=` that is NOT part of `==`/`!=`/`<=`/`>=`. */
function findTopLevelEquals(s: string): number {
  let depth = 0;
  let quote: string | null = null;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quote) {
      if (ch === '\\') { i++; continue; }
      if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") { quote = ch; continue; }
    if (ch === '(' || ch === '[' || ch === '{') depth++;
    else if (ch === ')' || ch === ']' || ch === '}') depth--;
    if (ch === '=' && depth === 0) {
      const prev = s[i - 1];
      const next = s[i + 1];
      if (prev === '!' || prev === '<' || prev === '>' || prev === '=') continue;
      if (next === '=') continue;
      return i;
    }
  }
  return -1;
}

// ============================================
// Emit — canonical, lossless Python ledger
// ============================================

/** Quote a JS string as a double-quoted Python string literal. */
function pyStr(s: string): string {
  return JSON.stringify(s);
}

/**
 * Build the canonical, round-trippable Python ledger from a LedgerConfig (or the
 * full store shape, projected via pickLedgerConfig). Returns the fenced Python
 * source. `parseGeneratedCode(generateLedgerScript(x)).config` deep-equals `x`.
 *
 * Throws only if a value cannot be expressed as a round-trippable Python literal
 * (e.g. a non-finite number or a function in params) — callers serialize live
 * store state which never contains those, and the JSON path is the fallback.
 */
export function generateLedgerScript(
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
  const cfg: LedgerConfig =
    isLedgerConfig(state) ? state : pickLedgerConfig(state);

  const lines: string[] = [];
  lines.push(PY_LEDGER_FENCE_OPEN);
  lines.push(PY_VERSION_LINE);

  // --- data ---
  const d = cfg.dataConfig;
  lines.push('# data');
  lines.push(`data = configure_data(date_column=${emitOrThrow(d.dateColumn)}, outcome_column=${emitOrThrow(d.outcomeColumn)}, group_column=${emitOrThrow(d.groupColumn)}, excluded_groups=${emitOrThrow(d.excludedGroups)}, train_test_split=${emitOrThrow(d.trainTestSplit)}, split_type=${pyStr(d.splitType)}, nan_enabled=${d.nanHandling.enabled ? 'True' : 'False'}, nan_strategy=${pyStr(d.nanHandling.strategy)})`);

  // --- recipes ---
  lines.push('# recipes');
  cfg.recipes.forEach((r, ri) => {
    const varName = `recipe_${ri}`;
    lines.push(
      `${varName} = recipe(${pyStr(r.id)}, ${pyStr(r.name)}, ${pyStr(r.formula)})`
    );
    r.steps.forEach((s) => {
      const cols =
        Array.isArray(s.columns)
          ? `[${s.columns.map(pyStr).join(', ')}]`
          : STORE_TO_PY_SELECTOR[s.columns as StepSelector];
      const paramsLit = emitDictOrThrow(s.params);
      lines.push(
        `${varName} = ${varName}.${s.type}(id=${pyStr(s.id)}, name=${pyStr(s.name)}, category=${pyStr(s.category)}, columns=${cols}, params=${paramsLit}, enabled=${s.enabled ? 'True' : 'False'})`
      );
    });
  });

  // --- models ---
  lines.push('# models');
  cfg.models.forEach((m, mi) => {
    const varName = `model_${mi}`;
    lines.push(
      `${varName} = ${m.type}(id=${pyStr(m.id)}, name=${pyStr(m.name)}, enabled=${m.enabled ? 'True' : 'False'}).set_engine(${pyStr(m.engine)}).set_mode("regression")`
    );
    m.params.forEach((p) => {
      lines.push(`${varName} = ${varName}.set_param(${emitModelParam(p)})`);
    });
  });

  // --- workflow set ---
  lines.push('# workflow_set');
  const w = cfg.workflowSetConfig;
  lines.push(
    `wf_set = workflow_set(name=${pyStr(w.name)}, mode=${pyStr(w.mode)}, fit_mode=${pyStr(w.fitMode)}, primary_metric=${pyStr(w.primaryMetric)}, metrics=${emitOrThrow(w.metrics)}, genetic_selection=${pyStr(w.geneticSelection)}, genetic_crossover=${pyStr(w.geneticCrossover)})`
  );
  for (const [field] of WFS_NUM_RANGES) {
    lines.push(`wf_set = wf_set.set(${String(field)}=${emitOrThrow(w[field])})`);
  }
  for (const field of WFS_BOOL_FIELDS) {
    lines.push(`wf_set = wf_set.set(${String(field)}=${w[field] ? 'True' : 'False'})`);
  }
  for (const [field] of WFS_OPTIONAL_NUMS) {
    if (w[field] !== undefined) lines.push(`wf_set = wf_set.set(${String(field)}=${emitOrThrow(w[field])})`);
  }
  for (const [field] of WFS_OPTIONAL_ENUMS) {
    if (w[field] !== undefined) lines.push(`wf_set = wf_set.set(${String(field)}=${pyStr(w[field] as string)})`);
  }

  // --- tuning (echoes the chosen method explicitly; method is also in wf_set,
  //     but emitting it lets the user see the resolved call) ---
  lines.push('# tuning');
  lines.push(`tuning = tune(method=${pyStr(w.tuningMethod)})`);

  // --- split / cv ---
  lines.push('# split');
  const ts = cfg.timeSeriesSplitConfig;
  lines.push(
    `split = initial_time_split(train_test_split=${emitOrThrow(ts.trainTestSplit)}, split_type=${pyStr(ts.splitType)}, window_unit=${pyStr(ts.windowUnit)})`
  );
  for (const [field] of TSS_NUM_RANGES) {
    lines.push(`split = split.set(${String(field)}=${emitOrThrow(ts[field])})`);
  }
  for (const field of TSS_BOOL_FIELDS) {
    lines.push(`split = split.set(${String(field)}=${ts[field] ? 'True' : 'False'})`);
  }
  // optional unit fields
  for (const field of ['initialUnit', 'assessUnit', 'skipUnit'] as const) {
    if (ts[field] !== undefined) {
      lines.push(`split = split.set(${field}=${pyStr(ts[field] as string)})`);
    }
  }
  for (const field of ['autoDetectedUnit', 'detectedFrequencyLabel'] as const) {
    if (ts[field] !== undefined) {
      lines.push(`split = split.set(${field}=${pyStr(ts[field] as string)})`);
    }
  }
  for (const field of [
    'trainStartDate',
    'trainEndDate',
    'testStartDate',
    'testEndDate',
  ] as const) {
    if (ts[field] !== undefined) {
      lines.push(`split = split.set(${field}=${pyStr(ts[field] as string)})`);
    }
  }
  for (const field of ['frequencyOverride', 'cvDetailCollapsed'] as const) {
    if (ts[field] !== undefined) {
      lines.push(`split = split.set(${field}=${ts[field] ? 'True' : 'False'})`);
    }
  }

  // --- conformal ---
  lines.push('# conformal');
  const c = cfg.conformalConfig;
  lines.push(
    `conformal = conformal_predict(enabled=${c.enabled ? 'True' : 'False'}, method=${pyStr(c.method)}, alpha=${emitOrThrow(c.alpha)}, symmetry=${c.symmetry ? 'True' : 'False'})`
  );

  lines.push(PY_LEDGER_FENCE_CLOSE);
  return lines.join('\n');
}

function emitModelParam(p: ModelParam): string {
  const parts: string[] = [
    `name=${pyStr(p.name)}`,
    `value=${emitOrThrow(p.value)}`,
    `tune=${p.tune ? 'True' : 'False'}`,
  ];
  if (p.tuneRange !== undefined) {
    parts.push(`tune_range=[${numberToPy(p.tuneRange[0])}, ${numberToPy(p.tuneRange[1])}]`);
  }
  if (p.tuneScale !== undefined) {
    parts.push(`tune_scale=${pyStr(p.tuneScale)}`);
  }
  return parts.join(', ');
}

function emitOrThrow(v: unknown): string {
  const lit = emitPyValue(v);
  if (lit === null) {
    throw new Error(
      'Value is not expressible as a round-trippable Python literal (only null/bool/finite-number/string/array of those are supported). Use the JSON config block instead.'
    );
  }
  return lit;
}

/**
 * Emit a plain-object params dict as a Python dict literal `{"k": <lit>, ...}`.
 * The inverse of `parsePyDict`. Keys are always string literals; values use
 * `emitPyValue` (so nested arrays/strings/numbers/bools/null round-trip). Throws
 * on a value that is not round-trippable (function, nested object, non-finite).
 */
function emitDictOrThrow(obj: Record<string, unknown>): string {
  const parts: string[] = [];
  // Preserve insertion order (JSON.parse round-trips object key order for
  // string keys), matching how the config stores params.
  for (const key of Object.keys(obj)) {
    const lit = emitPyValue(obj[key]);
    if (lit === null) {
      throw new Error(
        `params["${key}"] is not expressible as a round-trippable Python literal. Use the JSON config block instead.`
      );
    }
    parts.push(`${pyStr(key)}: ${lit}`);
  }
  return `{${parts.join(', ')}}`;
}

function isLedgerConfig(x: unknown): x is LedgerConfig {
  return (
    typeof x === 'object' &&
    x !== null &&
    'dataConfig' in x &&
    typeof (x as { dataConfig?: unknown }).dataConfig === 'object' &&
    (x as { dataConfig?: object }).dataConfig !== null &&
    !('columnRoles' in ((x as { dataConfig: object }).dataConfig))
  );
}

// ============================================
// Parse — recognize the canonical Python, TOTAL & reject-never-partial
// ============================================

interface Line {
  /** 1-based line number in the WHOLE source. */
  no: number;
  /** trimmed text */
  text: string;
}

type LineErr = { error: string; line?: number };

/**
 * Parse generated py-tidymodels Python back into a LedgerConfig. TOTAL and
 * reject-never-partial: any unrecognized / out-of-range / ambiguous line yields
 * `{ok:false}` with the offending 1-based line number. NEVER evals.
 */
export function parseGeneratedCode(src: string): ParseResult {
  if (typeof src !== 'string') {
    return { ok: false, error: 'Source must be a string.' };
  }

  // 1. Locate the fences.
  const allLines = src.split('\n');
  let openIdx = -1;
  let closeIdx = -1;
  for (let i = 0; i < allLines.length; i++) {
    const t = allLines[i].trim();
    if (openIdx === -1 && t === PY_LEDGER_FENCE_OPEN) openIdx = i;
    else if (openIdx !== -1 && t === PY_LEDGER_FENCE_CLOSE) {
      closeIdx = i;
      break;
    }
  }
  if (openIdx === -1) {
    return { ok: false, error: `Missing opening fence "${PY_LEDGER_FENCE_OPEN}".` };
  }
  if (closeIdx === -1) {
    return { ok: false, error: `Missing closing fence "${PY_LEDGER_FENCE_CLOSE}".` };
  }

  // 2. Collect the meaningful lines inside the fence (skip blanks + comments).
  const body: Line[] = [];
  let versionSeen = false;
  for (let i = openIdx + 1; i < closeIdx; i++) {
    const no = i + 1; // 1-based
    const text = allLines[i].trim();
    if (text === '') continue;
    if (text === PY_VERSION_LINE) {
      versionSeen = true;
      continue;
    }
    // A version comment with a DIFFERENT number is a hard reject (incompatible).
    if (text.startsWith('# ledger-version:')) {
      return {
        ok: false,
        error: `Unsupported ledger version on line ${no}: expected ${PY_LEDGER_VERSION}.`,
        line: no,
      };
    }
    if (text.startsWith('#')) continue; // section comments are decorative
    body.push({ no, text });
  }
  if (!versionSeen) {
    return {
      ok: false,
      error: `Missing "${PY_VERSION_LINE}" inside the ledger fence.`,
    };
  }
  if (body.length === 0) {
    return { ok: false, error: 'Ledger fence contains no statements.' };
  }

  // 3. Accumulators.
  const recipesByVar = new Map<string, RecipeConfig>();
  const recipeOrder: string[] = [];
  const modelsByVar = new Map<string, ModelConfig>();
  const modelOrder: string[] = [];
  let dataConfig: EditableDataConfig | null = null;
  let conformal: ConformalConfig | null = null;
  let wfsBase: Partial<WorkflowSetConfig> | null = null;
  const wfsSets = new Map<string, unknown>();
  let tssBase: Partial<TimeSeriesSplitConfig> | null = null;
  const tssSets = new Map<string, unknown>();
  let tuningMethod: WorkflowSetConfig['tuningMethod'] | null = null;
  const controls: ControlCall[] = [];

  // 4. Recognize each line. The FIRST unrecognized line rejects.
  for (const ln of body) {
    const r = recognizeLine(ln, {
      recipesByVar,
      recipeOrder,
      modelsByVar,
      modelOrder,
      setData: (dc) => { dataConfig = dc; },
      setConformal: (cc) => { conformal = cc; },
      setWfsBase: (w) => { wfsBase = w; },
      wfsSets,
      setTssBase: (t) => { tssBase = t; },
      tssSets,
      setTuning: (m) => { tuningMethod = m; },
      controls,
    });
    if (r) return { ok: false, error: r.error, line: r.line ?? ln.no };
  }

  // 5. Assemble + final completeness checks (any missing block rejects).
  if (dataConfig === null) {
    return { ok: false, error: 'Ledger is missing the data configuration (configure_data).' };
  }
  if (conformal === null) {
    return { ok: false, error: 'Ledger is missing the conformal configuration (conformal_predict).' };
  }
  if (wfsBase === null) {
    return { ok: false, error: 'Ledger is missing the workflow_set configuration.' };
  }
  if (tssBase === null) {
    return { ok: false, error: 'Ledger is missing the split configuration (initial_time_split).' };
  }
  if (tuningMethod === null) {
    return { ok: false, error: 'Ledger is missing the tuning method (tune).' };
  }

  // Fold the codeGenerator-style `control = XControl(...)` call (if any) into
  // the same field maps the `wf_set.set(...)` lines feed.
  const ctrlApplied = applyControlCalls(controls, tuningMethod, wfsBase, wfsSets);
  if (ctrlApplied) return { ok: false, error: ctrlApplied.error, line: ctrlApplied.line };

  // workflowSetConfig: base + every numeric/bool field must have arrived.
  const wfsAssembled = assembleWorkflowSet(wfsBase, wfsSets, tuningMethod);
  if (!wfsAssembled.ok) return { ok: false, error: wfsAssembled.error, line: wfsAssembled.line };

  const tssAssembled = assembleTimeSeriesSplit(tssBase, tssSets);
  if (!tssAssembled.ok) return { ok: false, error: tssAssembled.error, line: tssAssembled.line };

  const recipes = recipeOrder.map((v) => recipesByVar.get(v)!);
  const models = modelOrder.map((v) => modelsByVar.get(v)!);

  const config: LedgerConfig = {
    recipes,
    models,
    workflowSetConfig: wfsAssembled.value,
    conformalConfig: conformal,
    timeSeriesSplitConfig: tssAssembled.value,
    dataConfig,
  };
  return { ok: true, config };
}

// ============================================
// Per-construct recognizers
// ============================================

interface RecCtx {
  recipesByVar: Map<string, RecipeConfig>;
  recipeOrder: string[];
  modelsByVar: Map<string, ModelConfig>;
  modelOrder: string[];
  setData: (dc: EditableDataConfig) => void;
  setConformal: (cc: ConformalConfig) => void;
  setWfsBase: (w: Partial<WorkflowSetConfig>) => void;
  wfsSets: Map<string, unknown>;
  setTssBase: (t: Partial<TimeSeriesSplitConfig>) => void;
  tssSets: Map<string, unknown>;
  setTuning: (m: WorkflowSetConfig['tuningMethod']) => void;
  controls: ControlCall[];
}

/**
 * Recognize ONE statement. Returns a LineErr on rejection, or undefined when the
 * line was recognized and applied to the accumulators.
 */
function recognizeLine(ln: Line, ctx: RecCtx): LineErr | undefined {
  const t = ln.text;

  // assignment: <var> = <expr>
  const asn = /^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/.exec(t);
  if (!asn) {
    return { error: `Unrecognized statement: ${t}`, line: ln.no };
  }
  const lhs = asn[1];
  const rhs = asn[2].trim();

  // --- data: data = configure_data(...) ---
  if (lhs === 'data') {
    const call = matchCall(rhs, 'configure_data');
    if (!call) return { error: `Expected configure_data(...) on "data =": ${t}`, line: ln.no };
    return recognizeData(call.args, ln, ctx);
  }

  // --- conformal = conformal_predict(...) ---
  if (lhs === 'conformal') {
    const call = matchCall(rhs, 'conformal_predict');
    if (!call) return { error: `Expected conformal_predict(...) on "conformal =": ${t}`, line: ln.no };
    return recognizeConformal(call.args, ln, ctx);
  }

  // --- tuning = tune(method=...) ---
  if (lhs === 'tuning') {
    const call = matchCall(rhs, 'tune');
    if (!call) return { error: `Expected tune(...) on "tuning =": ${t}`, line: ln.no };
    return recognizeTuning(call.args, ln, ctx);
  }

  // --- control = BayesControl|RaceControl|SimAnnealControl|GeneticControl(...) ---
  if (lhs === 'control') {
    return recognizeControl(rhs, ln, ctx);
  }

  // --- wf_set = workflow_set(...)  OR  wf_set = wf_set.set(...) ---
  if (lhs === 'wf_set') {
    const base = matchCall(rhs, 'workflow_set');
    if (base) return recognizeWorkflowSetBase(base.args, ln, ctx);
    const setter = matchMethodCall(rhs, 'wf_set', 'set');
    if (setter) return recognizeKvSet(setter.args, ln, ctx.wfsSets, 'workflow_set');
    return { error: `Unrecognized wf_set statement: ${t}`, line: ln.no };
  }

  // --- split = initial_time_split(...)  OR  split = split.set(...) ---
  if (lhs === 'split') {
    const base = matchCall(rhs, 'initial_time_split');
    if (base) return recognizeSplitBase(base.args, ln, ctx);
    const setter = matchMethodCall(rhs, 'split', 'set');
    if (setter) return recognizeKvSet(setter.args, ln, ctx.tssSets, 'split');
    return { error: `Unrecognized split statement: ${t}`, line: ln.no };
  }

  // --- recipe_N = recipe(...)  OR  recipe_N = recipe_N.step_x(...) ---
  if (/^recipe_\d+$/.test(lhs)) {
    const base = matchCall(rhs, 'recipe');
    if (base) return recognizeRecipeBase(lhs, base.args, ln, ctx);
    const step = matchStepMethod(rhs, lhs);
    if (step) return recognizeStep(lhs, step.method, step.args, ln, ctx);
    return { error: `Unrecognized recipe statement: ${t}`, line: ln.no };
  }

  // --- model_N = <type>(...).set_engine(...).set_mode(...)  OR
  //     model_N = model_N.set_param(...) ---
  if (/^model_\d+$/.test(lhs)) {
    const param = matchMethodCall(rhs, lhs, 'set_param');
    if (param) return recognizeModelParam(lhs, param.args, ln, ctx);
    return recognizeModelBase(lhs, rhs, ln, ctx);
  }

  return { error: `Unrecognized assignment target "${lhs}": ${t}`, line: ln.no };
}

// --- low-level call matchers -------------------------------------------------

interface CallMatch {
  args: string;
}

/** Match `name(<args>)` exactly (whole string). Returns the raw inner args. */
function matchCall(expr: string, name: string): CallMatch | null {
  const prefix = `${name}(`;
  if (!expr.startsWith(prefix) || !expr.endsWith(')')) return null;
  // Confirm the closing paren we trust is the one that balances the opening.
  const inner = expr.slice(prefix.length, -1);
  if (!isBalanced(inner)) return null;
  return { args: inner };
}

/** Match `recv.method(<args>)` exactly. */
function matchMethodCall(expr: string, recv: string, method: string): CallMatch | null {
  const prefix = `${recv}.${method}(`;
  if (!expr.startsWith(prefix) || !expr.endsWith(')')) return null;
  const inner = expr.slice(prefix.length, -1);
  if (!isBalanced(inner)) return null;
  return { args: inner };
}

/** Match `recv.<step_method>(<args>)` and return the method name + args. */
function matchStepMethod(
  expr: string,
  recv: string
): { method: string; args: string } | null {
  const m = new RegExp(`^${recv}\\.([A-Za-z_][A-Za-z0-9_]*)\\((.*)\\)$`).exec(expr);
  if (!m) return null;
  if (!isBalanced(m[2])) return null;
  return { method: m[1], args: m[2] };
}

/** True if parens/brackets/braces are balanced and quotes closed. */
function isBalanced(s: string): boolean {
  let depth = 0;
  let quote: string | null = null;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quote) {
      if (ch === '\\') { i++; continue; }
      if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") { quote = ch; continue; }
    if (ch === '(' || ch === '[' || ch === '{') depth++;
    else if (ch === ')' || ch === ']' || ch === '}') {
      depth--;
      if (depth < 0) return false;
    }
  }
  return depth === 0 && quote === null;
}

// --- kwarg helpers -----------------------------------------------------------

type KwMap = Map<string, { token: string; line: number }>;

function kwargsToMap(argStr: string, no: number): { ok: true; map: KwMap } | { ok: false } & LineErr {
  const parsed = parseKwargs(argStr);
  if (!parsed.ok) return { ok: false, error: parsed.error, line: no };
  const map: KwMap = new Map();
  for (const [k, v] of parsed.pairs) {
    if (map.has(k)) return { ok: false, error: `Duplicate argument "${k}".`, line: no };
    map.set(k, { token: v, line: no });
  }
  return { ok: true, map };
}

/** Require a kwarg, parse it, and apply a value-type guard. */
function takeValue(map: KwMap, key: string, no: number): { ok: true; value: unknown } | ({ ok: false } & LineErr) {
  const entry = map.get(key);
  if (!entry) return { ok: false, error: `Missing required argument "${key}".`, line: no };
  const v = parsePyValue(entry.token);
  if (!v.ok) return { ok: false, error: `Bad value for "${key}": ${v.error}`, line: no };
  return { ok: true, value: v.value };
}

function asString(v: unknown): v is string { return typeof v === 'string'; }
function asBool(v: unknown): v is boolean { return typeof v === 'boolean'; }
function asFiniteNumber(v: unknown): v is number { return typeof v === 'number' && Number.isFinite(v); }
function asStringOrNull(v: unknown): v is string | null { return v === null || typeof v === 'string'; }
function asStringArray(v: unknown): v is string[] {
  return Array.isArray(v) && v.every((x) => typeof x === 'string');
}

// --- data --------------------------------------------------------------------

function recognizeData(argStr: string, ln: Line, ctx: RecCtx): LineErr | undefined {
  const km = kwargsToMap(argStr, ln.no);
  if (!km.ok) return km;
  const map = km.map;

  const date = takeValue(map, 'date_column', ln.no);
  if (!date.ok) return date;
  if (!asStringOrNull(date.value)) return { error: 'date_column must be a string or None.', line: ln.no };

  const outcome = takeValue(map, 'outcome_column', ln.no);
  if (!outcome.ok) return outcome;
  if (!asStringOrNull(outcome.value)) return { error: 'outcome_column must be a string or None.', line: ln.no };

  const group = takeValue(map, 'group_column', ln.no);
  if (!group.ok) return group;
  if (!asStringOrNull(group.value)) return { error: 'group_column must be a string or None.', line: ln.no };

  const excluded = takeValue(map, 'excluded_groups', ln.no);
  if (!excluded.ok) return excluded;
  if (!asStringArray(excluded.value)) return { error: 'excluded_groups must be a list of strings.', line: ln.no };

  const split = takeValue(map, 'train_test_split', ln.no);
  if (!split.ok) return split;
  if (!asFiniteNumber(split.value)) return { error: 'train_test_split must be a finite number.', line: ln.no };
  if (split.value <= 0 || split.value >= 1) return { error: 'train_test_split must be in (0, 1).', line: ln.no };

  const splitType = takeValue(map, 'split_type', ln.no);
  if (!splitType.ok) return splitType;
  if (!asString(splitType.value) || !SPLIT_TYPES.has(splitType.value as DataConfig['splitType'])) {
    return { error: 'split_type must be "time" or "random".', line: ln.no };
  }

  const nanEnabled = takeValue(map, 'nan_enabled', ln.no);
  if (!nanEnabled.ok) return nanEnabled;
  if (!asBool(nanEnabled.value)) return { error: 'nan_enabled must be a boolean.', line: ln.no };

  const nanStrategy = takeValue(map, 'nan_strategy', ln.no);
  if (!nanStrategy.ok) return nanStrategy;
  if (!asString(nanStrategy.value) || !NAN_STRATEGIES.has(nanStrategy.value as DataConfig['nanHandling']['strategy'])) {
    return { error: `nan_strategy must be one of: ${[...NAN_STRATEGIES].join(', ')}.`, line: ln.no };
  }

  // Reject any unknown kwarg (reject-never-partial: don't silently drop edits).
  const allowed = new Set([
    'date_column', 'outcome_column', 'group_column', 'excluded_groups',
    'train_test_split', 'split_type', 'nan_enabled', 'nan_strategy',
  ]);
  for (const k of map.keys()) {
    if (!allowed.has(k)) return { error: `Unknown configure_data argument "${k}".`, line: ln.no };
  }

  ctx.setData({
    dateColumn: date.value as string | null,
    outcomeColumn: outcome.value as string | null,
    groupColumn: group.value as string | null,
    excludedGroups: excluded.value as string[],
    trainTestSplit: split.value,
    splitType: splitType.value as DataConfig['splitType'],
    nanHandling: {
      enabled: nanEnabled.value,
      strategy: nanStrategy.value as DataConfig['nanHandling']['strategy'],
    },
  });
  return undefined;
}

// --- conformal ---------------------------------------------------------------

function recognizeConformal(argStr: string, ln: Line, ctx: RecCtx): LineErr | undefined {
  const km = kwargsToMap(argStr, ln.no);
  if (!km.ok) return km;
  const map = km.map;

  const enabled = takeValue(map, 'enabled', ln.no);
  if (!enabled.ok) return enabled;
  if (!asBool(enabled.value)) return { error: 'conformal enabled must be a boolean.', line: ln.no };

  const method = takeValue(map, 'method', ln.no);
  if (!method.ok) return method;
  if (!asString(method.value)) return { error: 'conformal method must be a string.', line: ln.no };

  const alpha = takeValue(map, 'alpha', ln.no);
  if (!alpha.ok) return alpha;
  if (!asFiniteNumber(alpha.value)) return { error: 'conformal alpha must be a finite number.', line: ln.no };
  if (alpha.value <= 0 || alpha.value >= 1) return { error: 'conformal alpha must be in (0, 1).', line: ln.no };

  const symmetry = takeValue(map, 'symmetry', ln.no);
  if (!symmetry.ok) return symmetry;
  if (!asBool(symmetry.value)) return { error: 'conformal symmetry must be a boolean.', line: ln.no };

  const allowed = new Set(['enabled', 'method', 'alpha', 'symmetry']);
  for (const k of map.keys()) {
    if (!allowed.has(k)) return { error: `Unknown conformal_predict argument "${k}".`, line: ln.no };
  }

  ctx.setConformal({
    enabled: enabled.value,
    method: method.value,
    alpha: alpha.value,
    symmetry: symmetry.value,
  });
  return undefined;
}

// --- tuning ------------------------------------------------------------------

function recognizeTuning(argStr: string, ln: Line, ctx: RecCtx): LineErr | undefined {
  const km = kwargsToMap(argStr, ln.no);
  if (!km.ok) return km;
  const map = km.map;
  if (map.size !== 1 || !map.has('method')) {
    return { error: 'tune(...) accepts exactly method=<...>.', line: ln.no };
  }
  const method = takeValue(map, 'method', ln.no);
  if (!method.ok) return method;
  if (!asString(method.value) || !TUNING_METHODS.has(method.value as WorkflowSetConfig['tuningMethod'])) {
    return { error: `tuning method must be one of: ${[...TUNING_METHODS].join(', ')}.`, line: ln.no };
  }
  ctx.setTuning(method.value as WorkflowSetConfig['tuningMethod']);
  return undefined;
}

// --- tuning control calls (codeGenerator.generateTuning output) --------------

type ControlName = 'BayesControl' | 'RaceControl' | 'SimAnnealControl' | 'GeneticControl';

interface ControlCall {
  name: ControlName;
  /** Parsed kwargs in source order. */
  kwargs: Array<{ key: string; value: unknown }>;
  line: number;
}

/** Tuning methods each control class may accompany. */
const CONTROL_METHODS: Record<ControlName, ReadonlyArray<WorkflowSetConfig['tuningMethod']>> = {
  BayesControl: ['bayes'],
  RaceControl: ['race_anova', 'race_win_loss'],
  SimAnnealControl: ['sim_anneal'],
  GeneticControl: ['genetic'],
};

/** kwarg -> store field for the control classes. `null` = accepted, not stored. */
const CONTROL_KWARGS: Record<ControlName, Record<string, string | null>> = {
  BayesControl: {
    n_iter: 'tuningMaxIterations',
    n_initial: 'bayesNInitial',
    acquisition: 'bayesAcquisition',
    kappa: 'bayesKappa',
    xi: 'bayesXi',
    no_improve: 'bayesNoImprove',
  },
  // `alpha` is routed per method in applyControlCalls (anova: raceConfidence,
  // win/loss: raceMinMargin) — the generator emits the same kwarg for both.
  RaceControl: { burn_in: 'raceBurnIn', alpha: '__race_alpha__', verbose: null },
  SimAnnealControl: {
    restart_after: 'simAnnealRestartAfter',
    initial_temp: 'simAnnealInitialTemp',
    cooling_schedule: 'simAnnealCoolingSchedule',
    cooling_rate: 'simAnnealCooling',
    verbose: null,
  },
  GeneticControl: {
    population_size: 'geneticPopulationSize',
    n_generations: 'tuningMaxIterations',
    crossover_rate: 'geneticCrossoverRate',
    mutation_rate: 'geneticMutationRate',
    elite_count: 'geneticEliteCount',
    selection_method: 'geneticSelection',
    crossover_method: 'geneticCrossover',
    no_improve: 'geneticNoImprove',
    tournament_size: 'geneticTournamentSize',
    blend_alpha: 'geneticBlendAlpha',
    mutation_scale: 'geneticMutationScale',
    verbose: null,
  },
};

function recognizeControl(rhs: string, ln: Line, ctx: RecCtx): LineErr | undefined {
  const name = (Object.keys(CONTROL_KWARGS) as ControlName[]).find((n) => matchCall(rhs, n) !== null);
  if (!name) {
    return {
      error: `Expected ${Object.keys(CONTROL_KWARGS).join(' / ')}(...) on "control =": ${ln.text}`,
      line: ln.no,
    };
  }
  if (ctx.controls.length > 0) {
    return { error: 'Only one "control =" statement is allowed.', line: ln.no };
  }
  const km = kwargsToMap(matchCall(rhs, name)!.args, ln.no);
  if (!km.ok) return km;
  const kwargs: ControlCall['kwargs'] = [];
  for (const [key, entry] of km.map) {
    if (!(key in CONTROL_KWARGS[name])) {
      return { error: `Unknown ${name} argument "${key}".`, line: ln.no };
    }
    const v = parsePyValue(entry.token);
    if (!v.ok) return { error: `Bad value for "${key}": ${v.error}`, line: ln.no };
    kwargs.push({ key, value: v.value });
  }
  ctx.controls.push({ name, kwargs, line: ln.no });
  return undefined;
}

/**
 * Merge a parsed control call into the workflow-set field maps. A value that
 * restates a field already given by a `wf_set` line must agree with it; a
 * contradiction is ambiguous and rejects. Range/type validation of the numeric
 * and enum fields happens in `assembleWorkflowSet` (shared with `.set(...)`).
 */
function applyControlCalls(
  controls: ControlCall[],
  method: WorkflowSetConfig['tuningMethod'],
  base: Partial<WorkflowSetConfig>,
  sets: Map<string, unknown>
): LineErr | undefined {
  const baseRec = base as Record<string, unknown>;
  for (const c of controls) {
    if (!CONTROL_METHODS[c.name].includes(method)) {
      return { error: `${c.name} does not match tuning method "${method}".`, line: c.line };
    }
    const conflict = (field: string, cur: unknown, value: unknown): LineErr => ({
      error: `${c.name} sets "${field}" to ${String(value)} but the ledger already sets ${String(cur)}.`,
      line: c.line,
    });
    for (const { key, value } of c.kwargs) {
      let field = CONTROL_KWARGS[c.name][key];
      if (field === null) {
        if (typeof value !== 'boolean') return { error: `${key} must be a boolean.`, line: c.line };
        continue;
      }
      if (field === '__race_alpha__') {
        field = method === 'race_anova' ? 'raceConfidence' : 'raceMinMargin';
      }
      if (field === 'geneticSelection' || field === 'geneticCrossover') {
        if (!asString(value)) return { error: `${key} must be a string.`, line: c.line };
        if (field in baseRec && baseRec[field] !== value) return conflict(field, baseRec[field], value);
        baseRec[field] = value;
        continue;
      }
      let target = field;
      let stored: unknown = value;
      if (c.name === 'SimAnnealControl' && key === 'restart_after' && value === null) {
        target = 'simAnnealRestart';
        stored = false;
      } else if (!asFiniteNumber(value) && !asString(value)) {
        return { error: `Bad value for "${key}": expected a number or string.`, line: c.line };
      }
      if (sets.has(target) && sets.get(target) !== stored) return conflict(target, sets.get(target), stored);
      sets.set(target, stored);
    }
  }
  return undefined;
}

// --- workflow set ------------------------------------------------------------

function recognizeWorkflowSetBase(argStr: string, ln: Line, ctx: RecCtx): LineErr | undefined {
  const km = kwargsToMap(argStr, ln.no);
  if (!km.ok) return km;
  const map = km.map;

  const name = takeValue(map, 'name', ln.no);
  if (!name.ok) return name;
  if (!asString(name.value)) return { error: 'workflow_set name must be a string.', line: ln.no };

  const mode = takeValue(map, 'mode', ln.no);
  if (!mode.ok) return mode;
  if (!asString(mode.value) || !WFS_MODES.has(mode.value as WorkflowSetConfig['mode'])) {
    return { error: 'workflow_set mode must be "cross" or "individual".', line: ln.no };
  }

  const fitMode = takeValue(map, 'fit_mode', ln.no);
  if (!fitMode.ok) return fitMode;
  if (!asString(fitMode.value) || !WFS_FIT_MODES.has(fitMode.value as WorkflowSetConfig['fitMode'])) {
    return { error: 'workflow_set fit_mode must be "standard", "nested" or "global".', line: ln.no };
  }

  const primary = takeValue(map, 'primary_metric', ln.no);
  if (!primary.ok) return primary;
  if (!asString(primary.value)) return { error: 'primary_metric must be a string.', line: ln.no };

  const metrics = takeValue(map, 'metrics', ln.no);
  if (!metrics.ok) return metrics;
  if (!asStringArray(metrics.value)) return { error: 'metrics must be a list of strings.', line: ln.no };

  const gsel = takeValue(map, 'genetic_selection', ln.no);
  if (!gsel.ok) return gsel;
  if (!asString(gsel.value)) return { error: 'genetic_selection must be a string.', line: ln.no };

  const gcross = takeValue(map, 'genetic_crossover', ln.no);
  if (!gcross.ok) return gcross;
  if (!asString(gcross.value)) return { error: 'genetic_crossover must be a string.', line: ln.no };

  const allowed = new Set([
    'name', 'mode', 'fit_mode', 'primary_metric', 'metrics',
    'genetic_selection', 'genetic_crossover',
  ]);
  for (const k of map.keys()) {
    if (!allowed.has(k)) return { error: `Unknown workflow_set argument "${k}".`, line: ln.no };
  }

  ctx.setWfsBase({
    name: name.value,
    mode: mode.value as WorkflowSetConfig['mode'],
    fitMode: fitMode.value as WorkflowSetConfig['fitMode'],
    primaryMetric: primary.value,
    metrics: metrics.value as string[],
    geneticSelection: gsel.value,
    geneticCrossover: gcross.value,
  });
  return undefined;
}

/** Recognize a `<recv>.set(key=value)` line and store the single kv pair. */
function recognizeKvSet(
  argStr: string,
  ln: Line,
  store: Map<string, unknown>,
  what: string
): LineErr | undefined {
  const km = kwargsToMap(argStr, ln.no);
  if (!km.ok) return km;
  const map = km.map;
  if (map.size !== 1) {
    return { error: `${what} .set(...) takes exactly one key=value.`, line: ln.no };
  }
  const [key, entry] = [...map.entries()][0];
  if (store.has(key)) {
    return { error: `${what} sets "${key}" more than once.`, line: ln.no };
  }
  const v = parsePyValue(entry.token);
  if (!v.ok) return { error: `Bad value for "${key}": ${v.error}`, line: ln.no };
  store.set(key, v.value);
  return undefined;
}

function assembleWorkflowSet(
  base: Partial<WorkflowSetConfig>,
  sets: Map<string, unknown>,
  tuningMethod: WorkflowSetConfig['tuningMethod']
): { ok: true; value: WorkflowSetConfig } | ({ ok: false } & LineErr) {
  const out = { ...base, tuningMethod } as Record<string, unknown>;

  for (const [field, lo, hi] of WFS_NUM_RANGES) {
    const key = field as string;
    if (!sets.has(key)) return { ok: false, error: `workflow_set is missing "${key}".` };
    const v = sets.get(key);
    if (!asFiniteNumber(v)) return { ok: false, error: `workflow_set.${key} must be a finite number.` };
    if (v < lo || v > hi) return { ok: false, error: `workflow_set.${key} (${v}) is out of range [${lo}, ${hi}].` };
    out[key] = v;
  }
  for (const field of WFS_BOOL_FIELDS) {
    const key = field as string;
    if (!sets.has(key)) return { ok: false, error: `workflow_set is missing "${key}".` };
    const v = sets.get(key);
    if (!asBool(v)) return { ok: false, error: `workflow_set.${key} must be a boolean.` };
    out[key] = v;
  }
  // Optional expert knobs: absent stays unset; present must be valid.
  for (const [field, min, exclusive, integer] of WFS_OPTIONAL_NUMS) {
    const key = field as string;
    if (!sets.has(key)) continue;
    const v = sets.get(key);
    if (!asFiniteNumber(v)) return { ok: false, error: `workflow_set.${key} must be a finite number.` };
    if (integer && !Number.isInteger(v)) return { ok: false, error: `workflow_set.${key} must be an integer.` };
    if (exclusive ? v <= min : v < min) {
      return { ok: false, error: `workflow_set.${key} (${v}) must be ${exclusive ? '>' : '>='} ${min}.` };
    }
    out[key] = v;
  }
  for (const [field, allowed] of WFS_OPTIONAL_ENUMS) {
    const key = field as string;
    if (!sets.has(key)) continue;
    const v = sets.get(key);
    if (!asString(v) || !allowed.includes(v)) {
      return { ok: false, error: `workflow_set.${key} must be one of: ${allowed.join(', ')}.` };
    }
    out[key] = v;
  }
  // Any extra `.set(...)` key that is not a known field is a hard reject.
  const known = new Set<string>([
    ...WFS_OPTIONAL_NUMS.map(([f]) => String(f)),
    ...WFS_OPTIONAL_ENUMS.map(([f]) => String(f)),
    ...WFS_NUM_RANGES.map(([f]) => String(f)),
    ...WFS_BOOL_FIELDS.map((f) => String(f)),
  ]);
  for (const k of sets.keys()) {
    if (!known.has(k)) return { ok: false, error: `Unknown workflow_set field "${k}".` };
  }
  // tuningMethod sanity (already validated in recognizeTuning).
  if (!TUNING_METHODS.has(tuningMethod)) {
    return { ok: false, error: `Unknown tuning method "${tuningMethod}".` };
  }
  return { ok: true, value: out as unknown as WorkflowSetConfig };
}

// --- split / time-series cv --------------------------------------------------

function recognizeSplitBase(argStr: string, ln: Line, ctx: RecCtx): LineErr | undefined {
  const km = kwargsToMap(argStr, ln.no);
  if (!km.ok) return km;
  const map = km.map;

  const split = takeValue(map, 'train_test_split', ln.no);
  if (!split.ok) return split;
  if (!asFiniteNumber(split.value)) return { error: 'split train_test_split must be a finite number.', line: ln.no };
  if (split.value <= 0 || split.value >= 1) return { error: 'split train_test_split must be in (0, 1).', line: ln.no };

  const splitType = takeValue(map, 'split_type', ln.no);
  if (!splitType.ok) return splitType;
  if (!asString(splitType.value) || !SPLIT_TYPES.has(splitType.value as DataConfig['splitType'])) {
    return { error: 'split split_type must be "time" or "random".', line: ln.no };
  }

  const windowUnit = takeValue(map, 'window_unit', ln.no);
  if (!windowUnit.ok) return windowUnit;
  if (!asString(windowUnit.value) || !TS_UNITS.has(windowUnit.value)) {
    return { error: `split window_unit must be one of: ${[...TS_UNITS].join(', ')}.`, line: ln.no };
  }

  const allowed = new Set(['train_test_split', 'split_type', 'window_unit']);
  for (const k of map.keys()) {
    if (!allowed.has(k)) return { error: `Unknown initial_time_split argument "${k}".`, line: ln.no };
  }

  ctx.setTssBase({
    trainTestSplit: split.value,
    splitType: splitType.value as DataConfig['splitType'],
    windowUnit: windowUnit.value as TimeSeriesSplitConfig['windowUnit'],
  });
  return undefined;
}

const TSS_OPTIONAL_UNIT_FIELDS = new Set(['initialUnit', 'assessUnit', 'skipUnit']);
const TSS_OPTIONAL_DATE_FIELDS = new Set([
  'trainStartDate', 'trainEndDate', 'testStartDate', 'testEndDate',
]);
const TSS_OPTIONAL_BOOL_FIELDS = new Set(['frequencyOverride', 'cvDetailCollapsed']);
const TSS_AUTO_DETECTED_UNITS = new Set([
  'days', 'business-daily', 'weeks', 'bi-weekly', 'months', 'quarterly', 'years',
]);

function assembleTimeSeriesSplit(
  base: Partial<TimeSeriesSplitConfig>,
  sets: Map<string, unknown>
): { ok: true; value: TimeSeriesSplitConfig } | ({ ok: false } & LineErr) {
  const out = { ...base } as Record<string, unknown>;

  for (const [field, lo, hi] of TSS_NUM_RANGES) {
    const key = field as string;
    if (!sets.has(key)) return { ok: false, error: `split is missing "${key}".` };
    const v = sets.get(key);
    if (!asFiniteNumber(v)) return { ok: false, error: `split.${key} must be a finite number.` };
    if (v < lo || v > hi) return { ok: false, error: `split.${key} (${v}) is out of range [${lo}, ${hi}].` };
    out[key] = v;
  }
  for (const field of TSS_BOOL_FIELDS) {
    const key = field as string;
    if (!sets.has(key)) {
      // Backward-compat: ledgers written before N3 omit includeCvMetrics.
      if (key === 'includeCvMetrics') {
        out[key] = false;
        continue;
      }
      return { ok: false, error: `split is missing "${key}".` };
    }
    const v = sets.get(key);
    if (!asBool(v)) return { ok: false, error: `split.${key} must be a boolean.` };
    out[key] = v;
  }

  // Optional fields — present only when the emitter wrote them; validate types.
  const required = new Set<string>([
    ...TSS_NUM_RANGES.map(([f]) => String(f)),
    ...TSS_BOOL_FIELDS.map((f) => String(f)),
  ]);
  for (const [key, v] of sets.entries()) {
    if (required.has(key)) continue;
    if (TSS_OPTIONAL_UNIT_FIELDS.has(key)) {
      if (typeof v !== 'string' || !TS_UNITS.has(v)) {
        return { ok: false, error: `split.${key} must be one of: ${[...TS_UNITS].join(', ')}.` };
      }
      out[key] = v;
    } else if (key === 'autoDetectedUnit') {
      if (typeof v !== 'string' || !TSS_AUTO_DETECTED_UNITS.has(v)) {
        return { ok: false, error: `split.autoDetectedUnit must be one of: ${[...TSS_AUTO_DETECTED_UNITS].join(', ')}.` };
      }
      out[key] = v;
    } else if (key === 'detectedFrequencyLabel') {
      if (typeof v !== 'string') return { ok: false, error: 'split.detectedFrequencyLabel must be a string.' };
      out[key] = v;
    } else if (TSS_OPTIONAL_DATE_FIELDS.has(key)) {
      if (typeof v !== 'string') return { ok: false, error: `split.${key} must be a string.` };
      out[key] = v;
    } else if (TSS_OPTIONAL_BOOL_FIELDS.has(key)) {
      if (typeof v !== 'boolean') return { ok: false, error: `split.${key} must be a boolean.` };
      out[key] = v;
    } else {
      return { ok: false, error: `Unknown split field "${key}".` };
    }
  }

  // Match store defaults: optional date/auto fields exist as `undefined` when
  // omitted from the ledger, so round-trips deep-equal the in-memory config.
  for (const key of [
    ...TSS_OPTIONAL_DATE_FIELDS,
    'autoDetectedUnit',
    'detectedFrequencyLabel',
  ]) {
    if (!(key in out)) out[key] = undefined;
  }

  return { ok: true, value: out as unknown as TimeSeriesSplitConfig };
}

// --- recipes -----------------------------------------------------------------

function recognizeRecipeBase(
  varName: string,
  argStr: string,
  ln: Line,
  ctx: RecCtx
): LineErr | undefined {
  if (ctx.recipesByVar.has(varName)) {
    return { error: `Recipe "${varName}" is declared more than once.`, line: ln.no };
  }
  // recipe("id", "name", "formula") — three positional string literals.
  const args = splitTopLevel(argStr);
  if (args.length !== 3) {
    return { error: 'recipe(...) takes (id, name, formula) as three string literals.', line: ln.no };
  }
  const parsed = args.map((a) => parsePyValue(a.trim()));
  for (const p of parsed) {
    if (!p.ok) return { error: `Bad recipe argument: ${p.error}`, line: ln.no };
  }
  const [id, name, formula] = parsed.map((p) => (p as { value: unknown }).value);
  if (typeof id !== 'string' || id.length === 0) return { error: 'recipe id must be a non-empty string.', line: ln.no };
  if (typeof name !== 'string') return { error: 'recipe name must be a string.', line: ln.no };
  if (typeof formula !== 'string') return { error: 'recipe formula must be a string.', line: ln.no };

  ctx.recipesByVar.set(varName, { id, name, formula, steps: [] });
  ctx.recipeOrder.push(varName);
  return undefined;
}

function recognizeStep(
  varName: string,
  method: string,
  argStr: string,
  ln: Line,
  ctx: RecCtx
): LineErr | undefined {
  const recipe = ctx.recipesByVar.get(varName);
  if (!recipe) {
    return { error: `Step references unknown recipe "${varName}".`, line: ln.no };
  }
  if (!/^step_[A-Za-z0-9_]+$/.test(method)) {
    return { error: `Step method "${method}" must look like step_*.`, line: ln.no };
  }
  const km = kwargsToMap(argStr, ln.no);
  if (!km.ok) return km;
  const map = km.map;

  const id = takeValue(map, 'id', ln.no);
  if (!id.ok) return id;
  if (typeof id.value !== 'string' || id.value.length === 0) return { error: 'step id must be a non-empty string.', line: ln.no };

  const name = takeValue(map, 'name', ln.no);
  if (!name.ok) return name;
  if (!asString(name.value)) return { error: 'step name must be a string.', line: ln.no };

  const category = takeValue(map, 'category', ln.no);
  if (!category.ok) return category;
  if (!asString(category.value)) return { error: 'step category must be a string.', line: ln.no };

  const enabled = takeValue(map, 'enabled', ln.no);
  if (!enabled.ok) return enabled;
  if (!asBool(enabled.value)) return { error: 'step enabled must be a boolean.', line: ln.no };

  // columns: a selector call OR a list-of-strings literal.
  const colEntry = map.get('columns');
  if (!colEntry) return { error: 'step is missing the "columns" argument.', line: ln.no };
  const colToken = colEntry.token.trim();
  let columns: StepConfig['columns'];
  if (PY_SELECTOR_TO_STORE[colToken]) {
    columns = PY_SELECTOR_TO_STORE[colToken];
  } else {
    const cv = parsePyValue(colToken);
    if (!cv.ok) return { error: `Bad columns value: ${cv.error}`, line: ln.no };
    if (!asStringArray(cv.value)) {
      return {
        error: `step columns must be a known selector (${Object.keys(PY_SELECTOR_TO_STORE).join(', ')}) or a list of column names.`,
        line: ln.no,
      };
    }
    columns = cv.value;
  }

  // params: must be a list (we emit []) or a dict literal — we only emit/accept
  // a dict via a list-of-pairs? No: params is a plain object. Re-parse it.
  const paramsEntry = map.get('params');
  if (!paramsEntry) return { error: 'step is missing the "params" argument.', line: ln.no };
  const params = parsePyDict(paramsEntry.token.trim());
  if (!params.ok) return { error: `Bad params: ${params.error}`, line: ln.no };

  const allowed = new Set(['id', 'name', 'category', 'columns', 'params', 'enabled']);
  for (const k of map.keys()) {
    if (!allowed.has(k)) return { error: `Unknown step argument "${k}".`, line: ln.no };
  }

  recipe.steps.push({
    id: id.value,
    type: method,
    name: name.value,
    category: category.value,
    columns,
    params: params.value,
    enabled: enabled.value,
  });
  return undefined;
}

// --- models ------------------------------------------------------------------

function recognizeModelBase(
  varName: string,
  rhs: string,
  ln: Line,
  ctx: RecCtx
): LineErr | undefined {
  if (ctx.modelsByVar.has(varName)) {
    return { error: `Model "${varName}" is declared more than once.`, line: ln.no };
  }
  // Shape: <type>(id=..., name=..., enabled=...).set_engine("...").set_mode("regression")
  const m = /^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)\.set_engine\((.*)\)\.set_mode\((.*)\)$/.exec(rhs);
  if (!m) {
    return { error: `Unrecognized model spec for "${varName}": ${rhs}`, line: ln.no };
  }
  const type = m[1];
  const ctorArgs = m[2];
  const engineArg = m[3];
  const modeArg = m[4];
  if (!isBalanced(ctorArgs) || !isBalanced(engineArg) || !isBalanced(modeArg)) {
    return { error: `Unbalanced model spec for "${varName}".`, line: ln.no };
  }

  const km = kwargsToMap(ctorArgs, ln.no);
  if (!km.ok) return km;
  const map = km.map;

  const id = takeValue(map, 'id', ln.no);
  if (!id.ok) return id;
  if (typeof id.value !== 'string' || id.value.length === 0) return { error: 'model id must be a non-empty string.', line: ln.no };

  const name = takeValue(map, 'name', ln.no);
  if (!name.ok) return name;
  if (!asString(name.value)) return { error: 'model name must be a string.', line: ln.no };

  const enabled = takeValue(map, 'enabled', ln.no);
  if (!enabled.ok) return enabled;
  if (!asBool(enabled.value)) return { error: 'model enabled must be a boolean.', line: ln.no };

  const allowed = new Set(['id', 'name', 'enabled']);
  for (const k of map.keys()) {
    if (!allowed.has(k)) return { error: `Unknown model argument "${k}".`, line: ln.no };
  }

  const engine = parsePyValue(engineArg.trim());
  if (!engine.ok) return { error: `Bad engine: ${engine.error}`, line: ln.no };
  if (typeof engine.value !== 'string' || engine.value.length === 0) {
    return { error: 'set_engine(...) must be a non-empty string literal.', line: ln.no };
  }
  const mode = parsePyValue(modeArg.trim());
  if (!mode.ok) return { error: `Bad mode: ${mode.error}`, line: ln.no };
  if (mode.value !== 'regression') {
    return { error: 'set_mode(...) must be "regression".', line: ln.no };
  }
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(type)) {
    return { error: `Model type "${type}" is not a valid identifier.`, line: ln.no };
  }

  ctx.modelsByVar.set(varName, {
    id: id.value,
    name: name.value,
    type,
    engine: engine.value,
    params: [],
    enabled: enabled.value,
  });
  ctx.modelOrder.push(varName);
  return undefined;
}

function recognizeModelParam(
  varName: string,
  argStr: string,
  ln: Line,
  ctx: RecCtx
): LineErr | undefined {
  const model = ctx.modelsByVar.get(varName);
  if (!model) {
    return { error: `set_param references unknown model "${varName}".`, line: ln.no };
  }
  const km = kwargsToMap(argStr, ln.no);
  if (!km.ok) return km;
  const map = km.map;

  const name = takeValue(map, 'name', ln.no);
  if (!name.ok) return name;
  if (typeof name.value !== 'string' || name.value.length === 0) return { error: 'param name must be a non-empty string.', line: ln.no };

  // value: any round-trippable literal.
  const valueEntry = map.get('value');
  if (!valueEntry) return { error: 'param is missing "value".', line: ln.no };
  const value = parsePyValue(valueEntry.token.trim());
  if (!value.ok) return { error: `Bad param value: ${value.error}`, line: ln.no };

  const tune = takeValue(map, 'tune', ln.no);
  if (!tune.ok) return tune;
  if (!asBool(tune.value)) return { error: 'param tune must be a boolean.', line: ln.no };

  const param: ModelParam = {
    name: name.value,
    value: value.value,
    tune: tune.value,
  };

  if (map.has('tune_range')) {
    const tr = parsePyValue(map.get('tune_range')!.token.trim());
    if (!tr.ok) return { error: `Bad tune_range: ${tr.error}`, line: ln.no };
    if (
      !Array.isArray(tr.value) ||
      tr.value.length !== 2 ||
      !asFiniteNumber(tr.value[0]) ||
      !asFiniteNumber(tr.value[1])
    ) {
      return { error: 'tune_range must be a [min, max] pair of finite numbers.', line: ln.no };
    }
    param.tuneRange = [tr.value[0] as number, tr.value[1] as number];
  }
  if (map.has('tune_scale')) {
    const tsv = parsePyValue(map.get('tune_scale')!.token.trim());
    if (!tsv.ok) return { error: `Bad tune_scale: ${tsv.error}`, line: ln.no };
    if (typeof tsv.value !== 'string' || !TUNE_SCALES.has(tsv.value)) {
      return { error: 'tune_scale must be "linear" or "log".', line: ln.no };
    }
    param.tuneScale = tsv.value as 'linear' | 'log';
  }

  const allowed = new Set(['name', 'value', 'tune', 'tune_range', 'tune_scale']);
  for (const k of map.keys()) {
    if (!allowed.has(k)) return { error: `Unknown set_param argument "${k}".`, line: ln.no };
  }

  model.params.push(param);
  return undefined;
}

// --- params dict parsing (params={...}) --------------------------------------

type DictParse =
  | { ok: true; value: Record<string, unknown> }
  | { ok: false; error: string };

/**
 * Parse a Python dict literal of the form `{"k": <literal>, ...}` into a plain
 * object. NEVER eval. Keys must be string literals; values are parsed via
 * parsePyValue. `{}` -> {}. Rejects anything else.
 */
function parsePyDict(token: string): DictParse {
  const t = token.trim();
  if (!(t.startsWith('{') && t.endsWith('}'))) {
    return { ok: false, error: 'params must be a dict literal {...}.' };
  }
  const inner = t.slice(1, -1).trim();
  const out: Record<string, unknown> = {};
  if (inner === '') return { ok: true, value: out };
  for (const segment of splitTopLevel(inner)) {
    const seg = segment.trim();
    if (seg === '') continue;
    const colon = findTopLevelColon(seg);
    if (colon === -1) return { ok: false, error: `dict entry missing ":": ${seg}` };
    const keyTok = seg.slice(0, colon).trim();
    const valTok = seg.slice(colon + 1).trim();
    const key = parsePyValue(keyTok);
    if (!key.ok || typeof key.value !== 'string') {
      return { ok: false, error: `dict key must be a string literal: ${keyTok}` };
    }
    if (Object.prototype.hasOwnProperty.call(out, key.value)) {
      return { ok: false, error: `duplicate dict key "${key.value}".` };
    }
    const val = parsePyValue(valTok);
    if (!val.ok) return { ok: false, error: val.error };
    out[key.value] = val.value;
  }
  return { ok: true, value: out };
}

/** Index of the first top-level `:` (respecting nesting + quotes). */
function findTopLevelColon(s: string): number {
  let depth = 0;
  let quote: string | null = null;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quote) {
      if (ch === '\\') { i++; continue; }
      if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") { quote = ch; continue; }
    if (ch === '(' || ch === '[' || ch === '{') depth++;
    else if (ch === ')' || ch === ']' || ch === '}') depth--;
    if (ch === ':' && depth === 0) return i;
  }
  return -1;
}
