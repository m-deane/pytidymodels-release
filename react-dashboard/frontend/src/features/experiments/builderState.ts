/**
 * The builder's state as a run carries it: the snapshot sent with a run, the
 * check a stored snapshot goes through before it is used, and the comparison
 * of the builder with the settings of the open run. Pure functions; the
 * store-bound parts are in `runSettings.ts`.
 */

import { getModelDefinition } from '../../data/modelDefinitions';
import { isControlCharacter } from '../../utils/codeGenerator';
import { readSteps } from '../workflow/templateTransfer';

/** The builder slices a run is submitted with, in the order they are stored. */
export const BUILDER_STATE_KEYS = [
  'dataConfig',
  'recipes',
  'models',
  'modelConfig',
  'importanceGroups',
  'workflowSetConfig',
  'cvConfig',
  'timeSeriesSplitConfig',
  'conformalConfig',
] as const;

type BuilderKey = (typeof BUILDER_STATE_KEYS)[number];
const LIST_KEYS: ReadonlySet<BuilderKey> = new Set(['recipes', 'models', 'importanceGroups']);

export type BuilderState = Record<string, unknown>;

/** Below the server's limit, so a snapshot that is sent is always accepted. */
export const MAX_BUILDER_STATE_CHARS = 250_000;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** A Python identifier: the only text allowed where exported code uses a name unquoted. */
const IDENTIFIER = /^[A-Za-z_][A-Za-z0-9_]{0,99}$/;
const ENGINE_NAME = /^[A-Za-z0-9_.-]{1,60}$/;
const MAX_TEXT = 10_000;

function plainText(value: unknown, max = MAX_TEXT): value is string {
  if (typeof value !== 'string' || value.length > max) return false;
  for (const ch of value) if (isControlCharacter(ch)) return false;
  return true;
}

/** Text, a finite number, true/false, null, or a list of those. */
function plainParamValue(value: unknown, depth = 0): boolean {
  if (value === null || value === undefined || typeof value === 'boolean') return true;
  if (typeof value === 'number') return Number.isFinite(value);
  if (typeof value === 'string') return plainText(value);
  if (Array.isArray(value)) return depth < 4 && value.every((v) => plainParamValue(v, depth + 1));
  return false;
}

/**
 * A stored recipe rebuilt field by field, or null when any part is malformed.
 * Step types and parameter names end up unquoted in the exported Python
 * script, so a step type must be a recipe step name and a parameter name an
 * identifier; a stored run is data from the server, not the builder's own state.
 */
function storedRecipe(value: Record<string, unknown>, index: number): Record<string, unknown> | null {
  if (!plainText(value.formula)) return null;
  if (value.name !== undefined && !plainText(value.name, 200)) return null;
  let steps;
  try {
    steps = readSteps(value.steps ?? [], 'stored run');
  } catch {
    return null;
  }
  if (steps.some((step) => Object.keys(step.params).some((key) => !IDENTIFIER.test(key)))) return null;
  const rebuilt: Record<string, unknown> = {
    id: plainText(value.id, 200) && value.id ? value.id : `recipe-restored-${index}`,
    name: typeof value.name === 'string' && value.name ? value.name : `Recipe ${index + 1}`,
    formula: value.formula,
    steps,
  };
  // Where the recipe's variables came from: shown as a note, kept when well formed.
  const source = value.sourceShortlist;
  if (
    isRecord(source) &&
    plainText(source.id, 200) &&
    plainText(source.familyId, 200) &&
    plainText(source.name, 200) &&
    typeof source.version === 'number' &&
    Number.isFinite(source.version) &&
    (source.stage === undefined || plainText(source.stage, 200))
  ) {
    rebuilt.sourceShortlist = {
      id: source.id,
      familyId: source.familyId,
      version: source.version,
      name: source.name,
      ...(source.stage === undefined ? {} : { stage: source.stage }),
    };
  }
  return rebuilt;
}

/** A stored model rebuilt field by field, or null when any part is malformed. */
function storedModel(value: Record<string, unknown>, index: number): Record<string, unknown> | null {
  const { type, engine } = value;
  if (typeof type !== 'string' || !IDENTIFIER.test(type) || !getModelDefinition(type)) return null;
  if (typeof engine !== 'string' || !ENGINE_NAME.test(engine)) return null;
  if (value.name !== undefined && !plainText(value.name, 200)) return null;
  const rawParams = value.params ?? [];
  if (!Array.isArray(rawParams)) return null;
  const params: Record<string, unknown>[] = [];
  for (const raw of rawParams) {
    if (!isRecord(raw) || typeof raw.name !== 'string' || !IDENTIFIER.test(raw.name)) return null;
    if (!plainParamValue(raw.value)) return null;
    const param: Record<string, unknown> = { name: raw.name, value: raw.value, tune: raw.tune === true };
    if (
      Array.isArray(raw.tuneRange) &&
      raw.tuneRange.length === 2 &&
      raw.tuneRange.every((v) => typeof v === 'number' && Number.isFinite(v))
    ) {
      param.tuneRange = [raw.tuneRange[0], raw.tuneRange[1]];
    }
    if (raw.tuneScale === 'linear' || raw.tuneScale === 'log') param.tuneScale = raw.tuneScale;
    params.push(param);
  }
  return {
    id: plainText(value.id, 200) && value.id ? value.id : `model-restored-${index}`,
    name: typeof value.name === 'string' && value.name ? value.name : type,
    type,
    engine,
    params,
    enabled: value.enabled !== false,
  };
}

/** Every entry rebuilt, or undefined when one is malformed (the slice is then not restored). */
function rebuiltList(
  value: unknown,
  rebuild: (entry: Record<string, unknown>, index: number) => Record<string, unknown> | null,
): Record<string, unknown>[] | undefined {
  if (!Array.isArray(value) || !value.every(isRecord)) return undefined;
  const out: Record<string, unknown>[] = [];
  for (const [index, entry] of value.entries()) {
    const rebuilt = rebuild(entry, index);
    if (rebuilt === null) return undefined;
    out.push(rebuilt);
  }
  return out;
}

/** A plain-JSON copy of the builder slices of `state`. */
export function builderStateOf(state: object): BuilderState {
  const source = state as Record<string, unknown>;
  const snapshot: BuilderState = {};
  for (const key of BUILDER_STATE_KEYS) {
    if (source[key] !== undefined) snapshot[key] = source[key];
  }
  return JSON.parse(JSON.stringify(snapshot)) as BuilderState;
}

/**
 * The snapshot a run is submitted with, or undefined when it would be larger
 * than the server stores (the run is then submitted without one and can
 * restore its dataset only).
 */
export function builderStateForSubmission(state: object): BuilderState | undefined {
  const snapshot = builderStateOf(state);
  return JSON.stringify(snapshot).length <= MAX_BUILDER_STATE_CHARS ? snapshot : undefined;
}

/**
 * The slices of a stored snapshot that have the shape the builder expects.
 * Anything else in the snapshot is dropped: it came back from storage, so it
 * is checked before it is put into the store. Recipes and models are rebuilt
 * field by field, and a list with one malformed entry is not restored at all.
 */
export function usableBuilderState(snapshot: unknown): Partial<Record<BuilderKey, unknown>> {
  if (!isRecord(snapshot)) return {};
  const usable: Partial<Record<BuilderKey, unknown>> = {};
  for (const key of BUILDER_STATE_KEYS) {
    const value = snapshot[key];
    if (key === 'recipes' || key === 'models') {
      const rebuilt = rebuiltList(value, key === 'recipes' ? storedRecipe : storedModel);
      if (rebuilt) usable[key] = rebuilt;
    } else if (LIST_KEYS.has(key)) {
      if (Array.isArray(value) && value.every(isRecord)) usable[key] = value;
    } else if (isRecord(value)) {
      usable[key] = value;
    }
  }
  if (Array.isArray(usable.recipes) && usable.recipes.length === 0) delete usable.recipes;
  if (Array.isArray(usable.models) && usable.models.length === 0) delete usable.models;
  return usable;
}

interface FingerprintRecipe {
  formula: unknown;
  steps: unknown;
}

/**
 * What decides the results of a run, as one comparable string: the dataset
 * and its roles, the recipes, the enabled models, the split and the tuning.
 * Display-only state (names, ids, counts the Data tab computes) is left out,
 * so two states that would produce the same run compare equal.
 */
export function builderFingerprint(state: unknown): string {
  const source = isRecord(state) ? state : {};
  const data = isRecord(source.dataConfig) ? source.dataConfig : {};
  const recipes = Array.isArray(source.recipes) ? source.recipes.filter(isRecord) : [];
  const models = Array.isArray(source.models) ? source.models.filter(isRecord) : [];
  const workflowSet = isRecord(source.workflowSetConfig) ? source.workflowSetConfig : {};
  const split = isRecord(source.timeSeriesSplitConfig) ? source.timeSeriesSplitConfig : {};
  const stepsOf = (recipe: Record<string, unknown>): unknown =>
    Array.isArray(recipe.steps)
      ? recipe.steps.filter(isRecord).map((step) => ({
          type: step.type ?? null,
          columns: step.columns ?? null,
          params: step.params ?? null,
          enabled: step.enabled ?? true,
        }))
      : [];
  const projection = {
    file: data.selectedFileId ?? null,
    outcome: data.outcomeColumn ?? null,
    date: data.dateColumn ?? null,
    group: data.groupColumn ?? null,
    excludedGroups: data.excludedGroups ?? [],
    dateWindow: data.dateWindow ?? null,
    asOf: data.asOf ?? null,
    trainTestSplit: data.trainTestSplit ?? null,
    splitType: data.splitType ?? null,
    recipes: recipes.map(
      (recipe): FingerprintRecipe => ({ formula: recipe.formula ?? null, steps: stepsOf(recipe) }),
    ),
    models: models
      .filter((model) => model.enabled !== false)
      .map((model) => ({
        type: model.type ?? null,
        engine: model.engine ?? null,
        params: model.params ?? null,
      })),
    workflowSet: {
      mode: workflowSet.mode ?? null,
      fitMode: workflowSet.fitMode ?? null,
      tuningMethod: workflowSet.tuningMethod ?? null,
      metrics: workflowSet.metrics ?? null,
      gridSize: workflowSet.gridSize ?? null,
    },
    split,
    cv: source.cvConfig ?? null,
  };
  return stableStringify(projection);
}

/** JSON with object keys in sorted order, so key order never changes the text. */
export function stableStringify(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  if (isRecord(value)) {
    const keys = Object.keys(value)
      .filter((key) => value[key] !== undefined)
      .sort();
    return `{${keys.map((key) => `${JSON.stringify(key)}:${stableStringify(value[key])}`).join(',')}}`;
  }
  return JSON.stringify(value ?? null);
}

export type BuilderVersusRun =
  /** Nothing to compare: no run is open, or its settings are not known yet. */
  | 'unknown'
  /** The builder holds what the open run was submitted with. */
  | 'matches'
  /** The builder holds something else: it is a draft, not the run's settings. */
  | 'draft';

/**
 * Whether the builder still holds the settings of the open run. A run with a
 * stored snapshot is compared on its fingerprint, over the slices the snapshot
 * holds; a run without one (an older
 * run) is compared on its dataset alone, which is all that is known of it.
 */
export function builderVersusRun(
  builder: unknown,
  run: { dataFileId: string | null; builderState: Record<string, unknown> | null } | undefined,
): BuilderVersusRun {
  if (!run) return 'unknown';
  if (run.builderState) {
    // Only the slices the run was submitted with are compared: a slice the run
    // never read (it was not sent) cannot make the builder differ from it.
    const source = isRecord(builder) ? builder : {};
    const sent: Record<string, unknown> = {};
    for (const key of Object.keys(run.builderState)) sent[key] = source[key];
    return builderFingerprint(sent) === builderFingerprint(run.builderState) ? 'matches' : 'draft';
  }
  if (!run.dataFileId) return 'unknown';
  const data = isRecord(builder) && isRecord(builder.dataConfig) ? builder.dataConfig : {};
  return data.selectedFileId === run.dataFileId ? 'unknown' : 'draft';
}
