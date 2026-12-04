/**
 * templateTransfer: move the user's saved templates between browsers as a
 * JSON file.
 *
 * A template saved in one browser lives in that browser's localStorage only.
 * `buildTemplatesFile` writes the user's own recipe, step-group, whole-grid and
 * single-stage templates to one file (curated presets are code constants and
 * are never written). `parseTemplatesFile` reads such a file back: the text is
 * parsed as JSON and every entry is rebuilt field by field from the values it
 * recognises, so nothing in the file is ever executed and no unknown field
 * reaches the store. A file with any malformed entry is refused whole, with a
 * message that names the entry. `importTemplates` then adds the entries under
 * fresh ids; a name already used by a saved template of the same kind keeps
 * both, the imported one with an "(imported)" suffix.
 */
import { isControlCharacter } from '../../utils/codeGenerator';
import { getStepDefinition } from '../../data/recipeSteps';
import type { StepColumns, StepConfig } from '../../store/workflowStore';
import type {
  GridAlternative,
  GridParam,
  GridStage,
  ParamValue,
} from '../../components/workflow/recipeGridTypes';
import {
  readUnifiedTemplates,
  writeUnifiedTemplates,
  type UnifiedTemplate,
} from './templateStore';

export const TEMPLATES_FILE_FORMAT = 'py-tidymodels-templates';
export const TEMPLATES_FILE_VERSION = 1;

/** The template kinds a file can carry. */
export const TRANSFER_KINDS = ['recipe', 'step-group', 'grid', 'grid-stage'] as const;
export type TransferKind = (typeof TRANSFER_KINDS)[number];

export type TransferTemplate = Extract<UnifiedTemplate, { type: TransferKind }>;

export interface TemplatesFile {
  format: typeof TEMPLATES_FILE_FORMAT;
  version: typeof TEMPLATES_FILE_VERSION;
  exportedAt: string;
  templates: TransferTemplate[];
}

export const TRANSFER_KIND_LABELS: Record<TransferKind, string> = {
  recipe: 'recipe templates',
  'step-group': 'step groups',
  grid: 'grid templates',
  'grid-stage': 'stage templates',
};

/** Largest file read and largest number of entries accepted. */
export const MAX_TEMPLATES_FILE_BYTES = 5 * 1024 * 1024;
export const MAX_TEMPLATES_PER_FILE = 2000;

const MAX_NAME_LENGTH = 200;
const MAX_JSON_DEPTH = 12;
const SELECTOR_NAME = /^[a-z][a-z_]{0,59}$/;
const STEP_TYPE = /^step_[a-z0-9_]+$/;

function isTransferKind(value: unknown): value is TransferKind {
  return typeof value === 'string' && (TRANSFER_KINDS as readonly string[]).includes(value);
}

// ---- Export ----

/** The user's saved templates of the given kinds, in stored order. */
export function getTransferTemplates(
  kinds: readonly TransferKind[] = TRANSFER_KINDS,
): TransferTemplate[] {
  return readUnifiedTemplates().filter(
    (t): t is TransferTemplate => isTransferKind(t.type) && kinds.includes(t.type),
  );
}

export function buildTemplatesFile(
  kinds: readonly TransferKind[] = TRANSFER_KINDS,
): TemplatesFile {
  return {
    format: TEMPLATES_FILE_FORMAT,
    version: TEMPLATES_FILE_VERSION,
    exportedAt: new Date().toISOString(),
    templates: getTransferTemplates(kinds),
  };
}

export function templatesFileName(date: Date = new Date()): string {
  return `py-tidymodels-templates-${date.toISOString().slice(0, 10)}.json`;
}

// ---- Parse and validate ----

class Malformed extends Error {}

function fail(where: string, problem: string): never {
  throw new Malformed(`${where}: ${problem}`);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Line breaks and other control characters: never part of a name, formula or parameter. */
const CONTROL_CHARACTERS = {
  test: (text: string): boolean => {
    for (const ch of text) if (isControlCharacter(ch)) return true;
    return false;
  },
};

function requireString(value: unknown, where: string, field: string, max = 2000): string {
  if (typeof value !== 'string') fail(where, `"${field}" must be text`);
  if (value.length > max) fail(where, `"${field}" is longer than ${max} characters`);
  if (CONTROL_CHARACTERS.test(value)) {
    fail(where, `"${field}" contains a line break or another control character`);
  }
  return value;
}

function requireName(value: unknown, where: string): string {
  const name = requireString(value, where, 'name', MAX_NAME_LENGTH).trim();
  if (!name) fail(where, '"name" is empty');
  return name;
}

/** Copy a JSON value (parameter values), refusing anything that is not plain data. */
function copyJson(value: unknown, where: string, depth = 0): unknown {
  if (value === null || typeof value === 'boolean') return value;
  if (typeof value === 'string') {
    if (CONTROL_CHARACTERS.test(value)) {
      fail(where, 'a parameter holds a line break or another control character');
    }
    return value;
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) fail(where, 'a parameter holds a non-finite number');
    return value;
  }
  if (depth >= MAX_JSON_DEPTH) fail(where, 'a parameter value is nested too deeply');
  if (Array.isArray(value)) return value.map((v) => copyJson(v, where, depth + 1));
  if (isPlainObject(value)) {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value)) {
      if (key === '__proto__' || key === 'constructor' || key === 'prototype') {
        fail(where, `a parameter uses the reserved key "${key}"`);
      }
      if (CONTROL_CHARACTERS.test(key)) {
        fail(where, 'a parameter name holds a line break or another control character');
      }
      out[key] = copyJson(value[key], where, depth + 1);
    }
    return out;
  }
  return fail(where, 'a parameter holds a value that is not plain data');
}

function requireStringList(value: unknown, where: string, field: string): string[] {
  if (!Array.isArray(value) || value.some((v) => typeof v !== 'string')) {
    fail(where, `"${field}" must be a list of text values`);
  }
  if ((value as string[]).some((v) => CONTROL_CHARACTERS.test(v))) {
    fail(where, `"${field}" contains a line break or another control character`);
  }
  return [...(value as string[])];
}

function readColumns(value: unknown, where: string): StepColumns {
  if (typeof value === 'string') {
    if (!SELECTOR_NAME.test(value)) fail(where, `"${value}" is not a column selector name`);
    return value as StepColumns;
  }
  if (Array.isArray(value)) return requireStringList(value, where, 'columns');
  // An object selection (a pattern rule set, or a tagged selector) is kept as
  // plain data; it needs the "type" tag every such selection carries.
  if (isPlainObject(value) && typeof value.type === 'string') {
    return copyJson(value, where) as StepColumns;
  }
  return fail(where, '"columns" is not a column selection');
}

function requireStepType(value: unknown, where: string, field: string): string {
  const type = requireString(value, where, field, 100);
  if (!STEP_TYPE.test(type)) fail(where, `"${type}" is not a recipe step name`);
  return type;
}

function readStep(value: unknown, where: string, index: number): StepConfig {
  const at = `${where}, step ${index + 1}`;
  if (!isPlainObject(value)) fail(at, 'is not an object');
  const type = requireStepType(value.type, at, 'type');
  const params = value.params === undefined ? {} : value.params;
  if (!isPlainObject(params)) fail(at, '"params" must be an object');
  if (value.enabled !== undefined && typeof value.enabled !== 'boolean') {
    fail(at, '"enabled" must be true or false');
  }
  const definition = getStepDefinition(type);
  return {
    id: typeof value.id === 'string' && value.id ? value.id : `step-imported-${index}`,
    type,
    name: typeof value.name === 'string' && value.name ? value.name : (definition?.name ?? type),
    category:
      typeof value.category === 'string' && value.category
        ? value.category
        : (definition?.category ?? ''),
    columns: value.columns === undefined ? [] : readColumns(value.columns, at),
    params: copyJson(params, at) as Record<string, unknown>,
    enabled: value.enabled !== false,
  };
}

/**
 * Steps rebuilt field by field from data that came from outside the builder (a
 * templates file, a stored run). Throws when a step is malformed: its type is
 * not a recipe step name, or a field holds something other than plain data.
 */
export function readSteps(value: unknown, where: string): StepConfig[] {
  if (!Array.isArray(value)) fail(where, '"steps" must be a list');
  return value.map((step, i) => readStep(step, where, i));
}

function isParamValue(value: unknown): value is ParamValue {
  return (
    typeof value === 'string' ||
    typeof value === 'boolean' ||
    (typeof value === 'number' && Number.isFinite(value))
  );
}

function readGridParam(value: unknown, where: string): GridParam {
  if (!isPlainObject(value)) fail(where, 'a parameter is not an object');
  const name = requireString(value.name, where, 'parameter name', 100);
  if (value.mode !== 'single' && value.mode !== 'multi') {
    fail(where, `parameter "${name}" must have mode "single" or "multi"`);
  }
  if (!isParamValue(value.value)) {
    fail(where, `parameter "${name}" must hold text, a number or true/false`);
  }
  if (!Array.isArray(value.values) || !value.values.every(isParamValue)) {
    fail(where, `parameter "${name}" must list text, numbers or true/false values`);
  }
  if (value.mode === 'multi' && value.values.length === 0) {
    fail(where, `parameter "${name}" lists no values`);
  }
  return { name, mode: value.mode, value: value.value, values: [...value.values] };
}

function readAlternative(value: unknown, where: string, index: number): GridAlternative {
  const at = `${where}, alternative ${index + 1}`;
  if (!isPlainObject(value)) fail(at, 'is not an object');
  const id = typeof value.id === 'string' && value.id ? value.id : `alt-imported-${index}`;
  if (value.kind === 'skip') return { id, kind: 'skip', params: [] };
  if (value.kind !== 'step') fail(at, '"kind" must be "step" or "skip"');
  if (!Array.isArray(value.params)) fail(at, '"params" must be a list');
  const alternative: GridAlternative = {
    id,
    kind: 'step',
    stepType: requireStepType(value.stepType, at, 'stepType'),
    params: value.params.map((p) => readGridParam(p, at)),
  };
  if (value.columns !== undefined) alternative.columns = readColumns(value.columns, at);
  return alternative;
}

function readStage(value: unknown, where: string, index: number): GridStage {
  const at = `${where}, stage ${index + 1}`;
  if (!isPlainObject(value)) fail(at, 'is not an object');
  if (!Array.isArray(value.alternatives) || value.alternatives.length === 0) {
    fail(at, '"alternatives" must be a list with at least one entry');
  }
  return {
    id: typeof value.id === 'string' && value.id ? value.id : `stage-imported-${index}`,
    name: requireString(value.name, at, 'name', MAX_NAME_LENGTH),
    alternatives: value.alternatives.map((a, i) => readAlternative(a, at, i)),
  };
}

function readSavedAt(value: unknown): string {
  return typeof value === 'string' && !Number.isNaN(Date.parse(value))
    ? value
    : new Date().toISOString();
}

function readTemplate(value: unknown, index: number): TransferTemplate {
  const where = `Template ${index + 1}`;
  if (!isPlainObject(value)) fail(where, 'is not an object');
  if (!isTransferKind(value.type)) {
    fail(where, `"type" must be one of ${TRANSFER_KINDS.join(', ')}`);
  }
  const name = requireName(value.name, where);
  const named = `${where} ("${name}")`;
  const base = {
    id: typeof value.id === 'string' ? value.id : '',
    name,
    savedAt: readSavedAt(value.savedAt),
  };
  switch (value.type) {
    case 'recipe':
      return {
        type: 'recipe',
        ...base,
        formula: requireString(value.formula, named, 'formula'),
        steps: readSteps(value.steps, named),
      };
    case 'step-group': {
      const steps = readSteps(value.steps, named);
      if (steps.length === 0) fail(named, 'a step group needs at least one step');
      return { type: 'step-group', ...base, steps };
    }
    case 'grid': {
      if (!Array.isArray(value.stages) || value.stages.length === 0) {
        fail(named, '"stages" must be a list with at least one stage');
      }
      return {
        type: 'grid',
        ...base,
        formula: requireString(value.formula, named, 'formula'),
        stages: value.stages.map((s, i) => readStage(s, named, i)),
      };
    }
    case 'grid-stage':
      return { type: 'grid-stage', ...base, stage: readStage(value.stage, named, 0) };
  }
}

export type ParsedTemplatesFile =
  | { ok: true; templates: TransferTemplate[] }
  | { ok: false; error: string };

/** Read a templates file. Any problem refuses the whole file. */
export function parseTemplatesFile(text: string): ParsedTemplatesFile {
  const refuse = (problem: string): ParsedTemplatesFile => ({
    ok: false,
    error: `This file was not imported. ${problem}`,
  });
  if (text.length > MAX_TEMPLATES_FILE_BYTES) {
    return refuse('It is larger than 5 MB.');
  }
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return refuse('It is not valid JSON.');
  }
  if (!isPlainObject(data) || data.format !== TEMPLATES_FILE_FORMAT) {
    return refuse('It is not a py-tidymodels templates file (use a file made by "Export templates").');
  }
  if (data.version !== TEMPLATES_FILE_VERSION) {
    return refuse(
      `It is templates file version ${String(data.version)}; this dashboard reads version ${TEMPLATES_FILE_VERSION}.`,
    );
  }
  if (!Array.isArray(data.templates)) {
    return refuse('Its "templates" entry is not a list.');
  }
  if (data.templates.length === 0) {
    return refuse('It holds no templates.');
  }
  if (data.templates.length > MAX_TEMPLATES_PER_FILE) {
    return refuse(`It holds more than ${MAX_TEMPLATES_PER_FILE} templates.`);
  }
  try {
    return { ok: true, templates: data.templates.map((t, i) => readTemplate(t, i)) };
  } catch (err) {
    if (err instanceof Malformed) return refuse(`${err.message}.`);
    throw err;
  }
}

// ---- Import ----

export interface TemplateImportSummary {
  imported: number;
  /** Imported templates given an "(imported)" suffix because the name was taken. */
  renamed: number;
  byKind: Record<TransferKind, number>;
}

function importedName(name: string, taken: Set<string>): string {
  if (!taken.has(name)) return name;
  let candidate = `${name} (imported)`;
  for (let n = 2; taken.has(candidate); n += 1) {
    candidate = `${name} (imported ${n})`;
  }
  return candidate;
}

/**
 * Add parsed templates to the store. Every entry gets a fresh id, so an import
 * never replaces a saved template. A name already used by a saved template of
 * the same kind (or by an earlier entry of the same file) keeps both.
 */
export function importTemplates(incoming: TransferTemplate[]): TemplateImportSummary {
  const templates = readUnifiedTemplates();
  const usedIds = new Set(templates.map((t) => t.id));
  const namesByKind = new Map<TransferKind, Set<string>>();
  for (const kind of TRANSFER_KINDS) namesByKind.set(kind, new Set());
  for (const t of templates) {
    if (isTransferKind(t.type)) namesByKind.get(t.type)?.add(t.name);
  }

  const summary: TemplateImportSummary = {
    imported: 0,
    renamed: 0,
    byKind: { recipe: 0, 'step-group': 0, grid: 0, 'grid-stage': 0 },
  };
  const stamp = Date.now();
  incoming.forEach((template, index) => {
    const names = namesByKind.get(template.type) as Set<string>;
    const name = importedName(template.name, names);
    names.add(name);
    let id = `imported-${template.type}-${stamp}-${index}`;
    while (usedIds.has(id)) id = `${id}-x`;
    usedIds.add(id);
    templates.push({ ...template, id, name });
    summary.imported += 1;
    summary.byKind[template.type] += 1;
    if (name !== template.name) summary.renamed += 1;
  });
  writeUnifiedTemplates(templates);
  return summary;
}

/** The sentence shown after an import. */
export function describeImport(summary: TemplateImportSummary): string {
  const count = `Imported ${summary.imported} ${summary.imported === 1 ? 'template' : 'templates'}`;
  if (summary.renamed === 0) return `${count}.`;
  return `${count}. ${summary.renamed} ${
    summary.renamed === 1 ? 'has a name' : 'have names'
  } already in use, so ${summary.renamed === 1 ? 'it was' : 'they were'} kept with "(imported)" added.`;
}
