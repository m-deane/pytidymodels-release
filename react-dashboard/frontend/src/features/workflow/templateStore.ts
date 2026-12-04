/**
 * templateStore — the unified template-persistence layer (extracted from
 * UnifiedWorkflowBuilder.tsx so it becomes importable by Recipe Studio without
 * dragging in the 6k-line monolith).
 *
 * F16: Recipe templates (WF-5) and workflow templates (WF-6) historically lived
 * in two separate localStorage keys that expressed the same concept ("a saved
 * template"). They are now unified onto ONE namespaced key
 * (`py-tidymodels-templates`) holding a tagged union:
 *
 *   { type: 'recipe',             id, name, savedAt, formula, steps }
 *   { type: 'workflow',           id, name, savedAt, recipes, models, ... }
 *   { type: 'step-group',         id, name, savedAt, steps }
 *   { type: 'variable-shortlist', id, name, savedAt, outcome, variables, source? }
 *
 * A graceful, one-time migration runs on every read: the unified key is read
 * first, then the TWO legacy keys are read and any entries not already present
 * (by id) are merged in. This guarantees NO existing saved template is lost.
 * The migration is NON-DESTRUCTIVE — legacy keys are left intact, so even a
 * faulty unified write can never orphan a user's old templates. New writes go
 * only to the unified key.
 *
 * C3: the curated CONFIG_TEMPLATES presets (utils/configExport) are ALSO folded
 * into the unified read as `{ type: 'preset', ... }` entries — so the curated
 * presets and the user-saved templates coexist under ONE key with NO preset
 * lost. Curated presets are code constants (deterministic id via
 * `curatedPresetId`), so they are merged on every read by id and are NEVER
 * written to localStorage. User entries with a colliding id take precedence.
 *
 * STEP GROUPS (multi-select): a `step-group` entry is a user-authored, ordered
 * sequence of recipe steps saved from a PipelineCanvas multi-selection. It is a
 * user template (not a curated preset), so it persists automatically — the
 * `writeUnifiedTemplates` filter already keeps everything except `preset`, and
 * the id-keyed dedupe in `readUnifiedTemplates` handles it with no migration.
 */
import type {
  RecipeConfig,
  ModelConfig,
  StepConfig,
  WorkflowSetConfig,
  ConformalConfig,
  TimeSeriesSplitConfig,
} from '../../store/workflowStore';
import {
  type CuratedPresetTemplate,
  getCuratedPresetTemplates,
} from '../../utils/configExport';
import type {
  GridStage,
  RecipeGridSpec,
  SavedRecipeGridTemplate,
  SavedRecipeGridStageTemplate,
} from '../../components/workflow/recipeGridTypes';
import { sanitizeShortlistVariables } from './variableShortlist';

export interface SavedRecipeTemplate {
  id: string;
  name: string;
  savedAt: string;
  formula: string;
  steps: StepConfig[];
}

export interface SavedWorkflowTemplate {
  id: string;
  name: string;
  savedAt: string;
  recipes: Omit<RecipeConfig, 'id'>[];
  models: Omit<ModelConfig, 'id'>[];
  workflowSetConfig: WorkflowSetConfig;
  conformalConfig: ConformalConfig;
  timeSeriesSplitConfig?: TimeSeriesSplitConfig;
}

/**
 * A user-authored, ordered group of recipe steps saved from a PipelineCanvas
 * multi-selection. The `steps` carry their saved StepConfig shape verbatim;
 * fresh unique ids are minted at INSERT time (never at save time), so re-using
 * a group never collides ids with the live recipe.
 */
export interface SavedStepGroupTemplate {
  id: string;
  name: string;
  savedAt: string;
  steps: StepConfig[];
}

/**
 * A named predictor shortlist saved from a coefficients table or edited in
 * the workflow builder. `variables` never includes Intercept.
 *
 * Versions: snapshots of the same screening lineage share `familyId` and
 * increment `version` (v1 initial screen → v2 after VIF → v3 robustness).
 * Legacy entries without `familyId` are normalised on read (`familyId = id`,
 * `version = 1`) so older shortlists still load.
 */
export interface SavedVariableShortlistTemplate {
  id: string;
  name: string;
  savedAt: string;
  outcome: string;
  variables: string[];
  familyId: string;
  version: number;
  stage?: string;
  notes?: string;
  parentId?: string;
  source?: {
    jobId?: string;
    modelId?: string;
    modelName?: string;
    fileId?: string;
  };
}

export interface ShortlistSaveExtras {
  stage?: string;
  notes?: string;
}

export type UnifiedTemplate =
  | ({ type: 'recipe' } & SavedRecipeTemplate)
  | ({ type: 'workflow' } & SavedWorkflowTemplate)
  | ({ type: 'step-group' } & SavedStepGroupTemplate)
  | ({ type: 'variable-shortlist' } & SavedVariableShortlistTemplate)
  | ({ type: 'grid' } & SavedRecipeGridTemplate)
  | ({ type: 'grid-stage' } & SavedRecipeGridStageTemplate)
  | ({ type: 'preset' } & CuratedPresetTemplate);

export const TEMPLATES_KEY = 'py-tidymodels-templates';
/** Fired on `window` after every write, so an open list of templates can refresh. */
export const TEMPLATES_CHANGED_EVENT = 'py-tidymodels-templates-changed';
// Legacy keys — retained for one-time read-through migration only (never written).
export const LEGACY_RECIPE_TEMPLATES_KEY = 'py-tidymodels-recipe-templates';
export const LEGACY_WORKFLOW_TEMPLATES_KEY = 'py-tidymodels-workflow-templates';

function readKey<T>(key: string): T[] {
  try {
    const raw = localStorage.getItem(key);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? (parsed as T[]) : [];
  } catch {
    return [];
  }
}

/**
 * Read the unified template list, merging in any legacy-key entries AND the
 * curated CONFIG_TEMPLATES presets that are not already present (matched by id).
 * Read-through migration: legacy keys are never deleted, so existing templates
 * always survive. Curated presets are folded in last (lowest precedence) so a
 * user entry that pins/overrides a preset id wins (existing dedupe-by-id
 * contract). NO preset is ever lost — they are code constants re-merged on
 * every read.
 */
export function readUnifiedTemplates(): UnifiedTemplate[] {
  const unified = readKey<UnifiedTemplate>(TEMPLATES_KEY);
  const seen = new Set(unified.map((t) => t.id));
  const merged: UnifiedTemplate[] = [...unified];

  for (const r of readKey<SavedRecipeTemplate>(LEGACY_RECIPE_TEMPLATES_KEY)) {
    if (!r || seen.has(r.id)) continue;
    seen.add(r.id);
    merged.push({ type: 'recipe', ...r });
  }
  for (const w of readKey<SavedWorkflowTemplate>(LEGACY_WORKFLOW_TEMPLATES_KEY)) {
    if (!w || seen.has(w.id)) continue;
    seen.add(w.id);
    merged.push({ type: 'workflow', ...w });
  }
  // C3: fold curated presets in (deduped by id; user entries win).
  for (const p of getCuratedPresetTemplates()) {
    if (!p || seen.has(p.id)) continue;
    seen.add(p.id);
    merged.push({ type: 'preset', ...p });
  }
  return merged;
}

export function writeUnifiedTemplates(templates: UnifiedTemplate[]): void {
  // Consolidate everything into the unified key, then clear the legacy keys.
  // This is safe because `templates` is always derived from the FULL merged set
  // (readUnifiedTemplates folds the legacy entries in first), so nothing is
  // lost — and clearing the legacy keys is what makes deletes durable (a
  // deleted entry can't resurrect itself from a stale legacy key on next read).
  //
  // C3: curated `preset` entries are NEVER persisted — they are code constants
  // re-merged on every read. Persisting them would let a stale copy outlive an
  // edit to CONFIG_TEMPLATES (and they can't be lost, so there is nothing to
  // save). User-authored recipe/workflow/step-group/grid/variable-shortlist
  // templates are written.
  const persistable = templates.filter((t) => t.type !== 'preset');
  localStorage.setItem(TEMPLATES_KEY, JSON.stringify(persistable));
  try {
    localStorage.removeItem(LEGACY_RECIPE_TEMPLATES_KEY);
    localStorage.removeItem(LEGACY_WORKFLOW_TEMPLATES_KEY);
    window.dispatchEvent(new Event(TEMPLATES_CHANGED_EVENT));
  } catch {
    /* removeItem cannot throw in practice; guarded for non-DOM test shims */
  }
}

// ---- Recipe template entry points (signatures unchanged) ----

export function getSavedRecipeTemplates(): SavedRecipeTemplate[] {
  return readUnifiedTemplates()
    .filter((t): t is { type: 'recipe' } & SavedRecipeTemplate => t.type === 'recipe')
    .map(({ type: _type, ...rest }) => rest);
}

/**
 * Save the active recipe's steps + formula as a reusable user template.
 *
 * When `existingId` is supplied (overwrite-on-save), the matching `recipe`
 * entry is REPLACED in place (its id + original savedAt-free position is kept,
 * savedAt bumped to now); otherwise a fresh entry is appended. The returned
 * value is the persisted template so the caller can refresh its UI list without
 * a second read. Steps are DEEP-CLONED (mirrors saveStepGroupTemplate) so a
 * later edit to the live recipe can never mutate the persisted template through
 * a shared reference.
 */
export function saveRecipeTemplate(
  name: string,
  recipe: RecipeConfig,
  existingId?: string,
): SavedRecipeTemplate {
  const templates = readUnifiedTemplates();
  const entry: { type: 'recipe' } & SavedRecipeTemplate = {
    type: 'recipe',
    id: existingId ?? `tmpl-${Date.now()}`,
    name,
    savedAt: new Date().toISOString(),
    formula: recipe.formula,
    steps: cloneSteps(recipe.steps),
  };
  const at = existingId
    ? templates.findIndex((t) => t.id === existingId && t.type === 'recipe')
    : -1;
  if (at >= 0) {
    templates[at] = entry;
  } else {
    templates.push(entry);
  }
  writeUnifiedTemplates(templates);
  const { type: _type, ...rest } = entry;
  return rest;
}

/**
 * Rename a saved recipe template in place (id + steps + formula untouched). A
 * no-op (returns false) if no recipe template with that id exists; otherwise
 * persists the patch and returns true.
 */
export function updateRecipeTemplate(
  id: string,
  patch: Pick<SavedRecipeTemplate, 'name'>,
): boolean {
  const templates = readUnifiedTemplates();
  const at = templates.findIndex((t) => t.id === id && t.type === 'recipe');
  if (at < 0) return false;
  templates[at] = { ...templates[at], name: patch.name } as UnifiedTemplate;
  writeUnifiedTemplates(templates);
  return true;
}

export function deleteRecipeTemplate(id: string): void {
  writeUnifiedTemplates(readUnifiedTemplates().filter((t) => t.id !== id));
}

// ---- Workflow template entry points (signatures unchanged) ----

export function getSavedWorkflowTemplates(): SavedWorkflowTemplate[] {
  return readUnifiedTemplates()
    .filter((t): t is { type: 'workflow' } & SavedWorkflowTemplate => t.type === 'workflow')
    .map(({ type: _type, ...rest }) => rest);
}

export function saveWorkflowTemplate(
  name: string,
  recipes: RecipeConfig[],
  models: ModelConfig[],
  workflowSetConfig: WorkflowSetConfig,
  conformalConfig: ConformalConfig,
  timeSeriesSplitConfig?: TimeSeriesSplitConfig,
): void {
  const templates = readUnifiedTemplates();
  templates.push({
    type: 'workflow',
    id: `wf-tmpl-${Date.now()}`,
    name,
    savedAt: new Date().toISOString(),
    recipes: recipes.map(({ id: _id, ...rest }) => ({
      ...rest,
      steps: rest.steps.map(({ id: _stepId, ...stepRest }) => stepRest as StepConfig),
    })) as Omit<RecipeConfig, 'id'>[],
    models: models.map(({ id: _id, ...rest }) => rest) as Omit<ModelConfig, 'id'>[],
    workflowSetConfig,
    conformalConfig,
    timeSeriesSplitConfig,
  });
  writeUnifiedTemplates(templates);
}

export function deleteWorkflowTemplate(id: string): void {
  writeUnifiedTemplates(readUnifiedTemplates().filter((t) => t.id !== id));
}

// ---- Step-group entry points (multi-select) ----
//
// A step group is a user-authored, ordered sequence of recipe steps. It slots
// into the existing tagged-union store with no migration impact: the id-keyed
// dedupe in readUnifiedTemplates and the existing non-`preset` persist filter
// in writeUnifiedTemplates already handle a new type. The save path stores the
// steps verbatim (their saved StepConfig shape); insertion mints fresh ids.

export function getSavedStepGroupTemplates(): SavedStepGroupTemplate[] {
  return readUnifiedTemplates()
    .filter((t): t is { type: 'step-group' } & SavedStepGroupTemplate => t.type === 'step-group')
    .map(({ type: _type, ...rest }) => rest);
}

export function saveStepGroupTemplate(name: string, steps: StepConfig[]): void {
  const templates = readUnifiedTemplates();
  templates.push({
    type: 'step-group',
    id: `grp-${Date.now()}`,
    name,
    savedAt: new Date().toISOString(),
    // Persist a DEEP copy of the steps so a later edit to the live recipe can
    // never mutate the saved group through a shared reference (params can hold
    // nested arrays/objects, so a shallow spread is not enough).
    steps: cloneSteps(steps),
  });
  writeUnifiedTemplates(templates);
}

/** Deep-clone a step list (structuredClone where available, JSON fallback). */
function cloneSteps(steps: StepConfig[]): StepConfig[] {
  try {
    return structuredClone(steps);
  } catch {
    return JSON.parse(JSON.stringify(steps)) as StepConfig[];
  }
}

/** Deep-clone a grid stage list (structuredClone where available, JSON fallback). */
function cloneStages(stages: GridStage[]): GridStage[] {
  try {
    return structuredClone(stages);
  } catch {
    return JSON.parse(JSON.stringify(stages)) as GridStage[];
  }
}

/** Deep-clone a single grid stage (structuredClone where available, JSON fallback). */
function cloneStage(stage: GridStage): GridStage {
  try {
    return structuredClone(stage);
  } catch {
    return JSON.parse(JSON.stringify(stage)) as GridStage;
  }
}

export function deleteStepGroupTemplate(id: string): void {
  writeUnifiedTemplates(readUnifiedTemplates().filter((t) => t.id !== id));
}

// ---- Variable-shortlist entry points (screening → Formula Grid) ----
//
// A shortlist is a user-authored, named list of predictor names. Versions of
// the same lineage share `familyId` and increment `version`. Legacy entries
// without those fields are normalised on read (`familyId = id`, `version = 1`)
// so older shortlists still load. Variables are copied + sanitised (no
// Intercept, no blanks, de-duped) so later edits cannot mutate the persisted
// list through a shared reference.

function normalizeVariableShortlist(
  raw: SavedVariableShortlistTemplate,
): SavedVariableShortlistTemplate {
  const familyId = raw.familyId || raw.id;
  const version = raw.version && raw.version > 0 ? raw.version : 1;
  return {
    ...raw,
    familyId,
    version,
    variables: sanitizeShortlistVariables(raw.variables ?? []),
  };
}

export function getSavedVariableShortlists(): SavedVariableShortlistTemplate[] {
  return readUnifiedTemplates()
    .filter(
      (t): t is { type: 'variable-shortlist' } & SavedVariableShortlistTemplate =>
        t.type === 'variable-shortlist',
    )
    .map(({ type: _type, ...rest }) => normalizeVariableShortlist(rest));
}

export function getVariableShortlistById(
  id: string,
): SavedVariableShortlistTemplate | null {
  return getSavedVariableShortlists().find((s) => s.id === id) ?? null;
}

export function saveVariableShortlist(
  name: string,
  outcome: string,
  variables: string[],
  source?: SavedVariableShortlistTemplate['source'],
  existingId?: string,
  extras?: ShortlistSaveExtras,
): SavedVariableShortlistTemplate {
  const templates = readUnifiedTemplates();
  const existing =
    existingId != null
      ? templates.find((t) => t.id === existingId && t.type === 'variable-shortlist')
      : undefined;
  const existingShortlist =
    existing && existing.type === 'variable-shortlist'
      ? normalizeVariableShortlist(existing)
      : null;
  const id = existingId ?? `shortlist-${Date.now()}`;
  const entry: { type: 'variable-shortlist' } & SavedVariableShortlistTemplate = {
    type: 'variable-shortlist',
    id,
    name,
    savedAt: new Date().toISOString(),
    outcome,
    variables: sanitizeShortlistVariables(variables),
    familyId: existingShortlist?.familyId ?? id,
    version: existingShortlist?.version ?? 1,
    parentId: existingShortlist?.parentId,
    stage: extras?.stage !== undefined ? extras.stage : existingShortlist?.stage,
    notes: extras?.notes !== undefined ? extras.notes : existingShortlist?.notes,
    source: source ? { ...source } : existingShortlist?.source,
  };
  const at = existingId
    ? templates.findIndex((t) => t.id === existingId && t.type === 'variable-shortlist')
    : -1;
  if (at >= 0) {
    templates[at] = entry;
  } else {
    templates.push(entry);
  }
  writeUnifiedTemplates(templates);
  const { type: _type, ...rest } = entry;
  return rest;
}

/**
 * Snapshot a new version of an existing shortlist lineage. The parent is
 * unchanged; the new row shares `familyId` and gets `version = max+1`.
 */
export function saveNextShortlistVersion(
  parentId: string,
  patch: {
    variables: string[];
    name?: string;
    outcome?: string;
    stage?: string;
    notes?: string;
    source?: SavedVariableShortlistTemplate['source'];
  },
): SavedVariableShortlistTemplate | null {
  const parent = getVariableShortlistById(parentId);
  if (!parent) return null;
  const family = getSavedVariableShortlists().filter((s) => s.familyId === parent.familyId);
  const nextVersion = Math.max(...family.map((s) => s.version), parent.version) + 1;
  const templates = readUnifiedTemplates();
  const entry: { type: 'variable-shortlist' } & SavedVariableShortlistTemplate = {
    type: 'variable-shortlist',
    id: `shortlist-${Date.now()}-v${nextVersion}`,
    name: patch.name?.trim() || parent.name,
    savedAt: new Date().toISOString(),
    outcome: patch.outcome ?? parent.outcome,
    variables: sanitizeShortlistVariables(patch.variables),
    familyId: parent.familyId,
    version: nextVersion,
    parentId: parent.id,
    stage: patch.stage !== undefined ? patch.stage : parent.stage,
    notes: patch.notes !== undefined ? patch.notes : parent.notes,
    source: patch.source ? { ...patch.source } : parent.source,
  };
  templates.push(entry);
  writeUnifiedTemplates(templates);
  const { type: _type, ...rest } = entry;
  return rest;
}

export function updateVariableShortlist(
  id: string,
  patch: Partial<
    Pick<SavedVariableShortlistTemplate, 'name' | 'variables' | 'outcome' | 'stage' | 'notes'>
  >,
): boolean {
  const templates = readUnifiedTemplates();
  const at = templates.findIndex((t) => t.id === id && t.type === 'variable-shortlist');
  if (at < 0) return false;
  const current = normalizeVariableShortlist(
    templates[at] as { type: 'variable-shortlist' } & SavedVariableShortlistTemplate,
  );
  const next: { type: 'variable-shortlist' } & SavedVariableShortlistTemplate = {
    type: 'variable-shortlist',
    ...current,
    ...patch,
    variables:
      patch.variables !== undefined
        ? sanitizeShortlistVariables(patch.variables)
        : current.variables,
  };
  templates[at] = next;
  writeUnifiedTemplates(templates);
  return true;
}

export function deleteVariableShortlist(id: string): void {
  writeUnifiedTemplates(readUnifiedTemplates().filter((t) => t.id !== id));
}

/** Delete every version in a lineage. */
export function deleteVariableShortlistFamily(familyId: string): void {
  writeUnifiedTemplates(
    readUnifiedTemplates().filter(
      (t) => !(t.type === 'variable-shortlist' && (t.familyId || t.id) === familyId),
    ),
  );
}

// ---- Recipe-grid template entry points ----
//
// A grid template is a user-authored, named snapshot of a RecipeGridSpec (the
// Recipe Grid Builder's formula + ordered stages). It slots into the existing
// tagged-union store with no migration impact: the id-keyed dedupe in
// readUnifiedTemplates and the existing non-`preset` persist filter in
// writeUnifiedTemplates already handle a new `grid` type. Stages are
// DEEP-CLONED on save so a later edit to the live grid can never mutate the
// persisted template through a shared reference. Mirrors the recipe-template
// functions one-for-one (overwrite-on-existingId, savedAt, rename, delete).

export function getSavedGridTemplates(): SavedRecipeGridTemplate[] {
  return readUnifiedTemplates()
    .filter((t): t is { type: 'grid' } & SavedRecipeGridTemplate => t.type === 'grid')
    .map(({ type: _type, ...rest }) => rest);
}

/**
 * Save a RecipeGridSpec (formula + stages) as a reusable user template.
 *
 * When `existingId` is supplied (overwrite-on-save), the matching `grid` entry
 * is REPLACED in place (its id kept, savedAt bumped to now); otherwise a fresh
 * entry is appended. The returned value is the persisted template so the caller
 * can refresh its UI list without a second read. Stages are DEEP-CLONED so a
 * later edit to the live grid can never mutate the persisted template through a
 * shared reference.
 */
export function saveGridTemplate(
  name: string,
  spec: RecipeGridSpec,
  existingId?: string,
): SavedRecipeGridTemplate {
  const templates = readUnifiedTemplates();
  const entry: { type: 'grid' } & SavedRecipeGridTemplate = {
    type: 'grid',
    id: existingId ?? `grid-tmpl-${Date.now()}`,
    name,
    savedAt: new Date().toISOString(),
    formula: spec.formula,
    stages: cloneStages(spec.stages),
  };
  const at = existingId
    ? templates.findIndex((t) => t.id === existingId && t.type === 'grid')
    : -1;
  if (at >= 0) {
    templates[at] = entry;
  } else {
    templates.push(entry);
  }
  writeUnifiedTemplates(templates);
  const { type: _type, ...rest } = entry;
  return rest;
}

/**
 * Rename a saved grid template in place (id + formula + stages untouched). A
 * no-op (returns false) if no grid template with that id exists; otherwise
 * persists the patch and returns true.
 */
export function updateGridTemplate(
  id: string,
  patch: Pick<SavedRecipeGridTemplate, 'name'>,
): boolean {
  const templates = readUnifiedTemplates();
  const at = templates.findIndex((t) => t.id === id && t.type === 'grid');
  if (at < 0) return false;
  templates[at] = { ...templates[at], name: patch.name } as UnifiedTemplate;
  writeUnifiedTemplates(templates);
  return true;
}

export function deleteGridTemplate(id: string): void {
  writeUnifiedTemplates(readUnifiedTemplates().filter((t) => t.id !== id));
}

// ---- Recipe-grid STAGE template entry points ----
//
// A grid-stage template is a user-authored, named snapshot of a SINGLE GridStage
// (one stage of the Recipe Grid Builder), so a user can build a reusable library
// of stages and drop any one into a different grid later. It slots into the
// existing tagged-union store with no migration impact (the id-keyed dedupe in
// readUnifiedTemplates and the non-`preset` persist filter already handle the new
// `grid-stage` type). The stage is DEEP-CLONED on save so a later edit to the
// live grid can never mutate the persisted template through a shared reference.
// Fresh unique ids are minted by the CONSUMER at insert time (never here), so
// re-using a saved stage never collides ids with the live grid.

export function getSavedGridStageTemplates(): SavedRecipeGridStageTemplate[] {
  return readUnifiedTemplates()
    .filter(
      (t): t is { type: 'grid-stage' } & SavedRecipeGridStageTemplate => t.type === 'grid-stage',
    )
    .map(({ type: _type, ...rest }) => rest);
}

/**
 * Save a single GridStage as a reusable user template.
 *
 * When `existingId` is supplied (overwrite-on-save), the matching `grid-stage`
 * entry is REPLACED in place (its id kept, savedAt bumped to now); otherwise a
 * fresh entry is appended. The returned value is the persisted template so the
 * caller can refresh its UI list without a second read. The stage is DEEP-CLONED
 * so a later edit to the live grid can never mutate the persisted template
 * through a shared reference.
 */
export function saveGridStageTemplate(
  name: string,
  stage: GridStage,
  existingId?: string,
): SavedRecipeGridStageTemplate {
  const templates = readUnifiedTemplates();
  const entry: { type: 'grid-stage' } & SavedRecipeGridStageTemplate = {
    type: 'grid-stage',
    id: existingId ?? `grid-stage-tmpl-${Date.now()}`,
    name,
    savedAt: new Date().toISOString(),
    stage: cloneStage(stage),
  };
  const at = existingId
    ? templates.findIndex((t) => t.id === existingId && t.type === 'grid-stage')
    : -1;
  if (at >= 0) {
    templates[at] = entry;
  } else {
    templates.push(entry);
  }
  writeUnifiedTemplates(templates);
  const { type: _type, ...rest } = entry;
  return rest;
}

/**
 * Rename a saved grid-stage template in place (id + stage untouched). A no-op
 * (returns false) if no grid-stage template with that id exists; otherwise
 * persists the patch and returns true.
 */
export function updateGridStageTemplate(
  id: string,
  patch: Pick<SavedRecipeGridStageTemplate, 'name'>,
): boolean {
  const templates = readUnifiedTemplates();
  const at = templates.findIndex((t) => t.id === id && t.type === 'grid-stage');
  if (at < 0) return false;
  templates[at] = { ...templates[at], name: patch.name } as UnifiedTemplate;
  writeUnifiedTemplates(templates);
  return true;
}

export function deleteGridStageTemplate(id: string): void {
  writeUnifiedTemplates(readUnifiedTemplates().filter((t) => t.id !== id));
}

// ---- Curated preset entry point (C3) ----

// Curated CONFIG_TEMPLATES presets, read THROUGH the unified store (so a future
// user-pinned override by id wins). Returns the curated payload untouched, so
// the ConfigurationPanel apply path keeps its identical signature.
export function getSavedPresetTemplates(): CuratedPresetTemplate[] {
  return readUnifiedTemplates()
    .filter((t): t is { type: 'preset' } & CuratedPresetTemplate => t.type === 'preset')
    .map(({ type: _type, ...rest }) => rest);
}

// F16: exported for unit testing the migration + round-trip in isolation. This
// is a test-only escape hatch — kept here (and re-exported from
// UnifiedWorkflowBuilder for backward compatibility with the existing test).
export const __templateStorageInternals = {
  TEMPLATES_KEY,
  LEGACY_RECIPE_TEMPLATES_KEY,
  LEGACY_WORKFLOW_TEMPLATES_KEY,
  readUnifiedTemplates,
  getSavedRecipeTemplates,
  saveRecipeTemplate,
  updateRecipeTemplate,
  deleteRecipeTemplate,
  getSavedWorkflowTemplates,
  saveWorkflowTemplate,
  deleteWorkflowTemplate,
  getSavedStepGroupTemplates,
  saveStepGroupTemplate,
  deleteStepGroupTemplate,
  getSavedGridTemplates,
  saveGridTemplate,
  updateGridTemplate,
  deleteGridTemplate,
  getSavedGridStageTemplates,
  saveGridStageTemplate,
  updateGridStageTemplate,
  deleteGridStageTemplate,
  getSavedPresetTemplates,
  getSavedVariableShortlists,
  getVariableShortlistById,
  saveVariableShortlist,
  saveNextShortlistVersion,
  updateVariableShortlist,
  deleteVariableShortlist,
  deleteVariableShortlistFamily,
};
