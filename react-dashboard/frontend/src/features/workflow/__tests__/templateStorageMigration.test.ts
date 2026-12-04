/**
 * F16 — unify the two template localStorage keys.
 *
 * Recipe templates (legacy key `py-tidymodels-recipe-templates`) and workflow
 * templates (legacy key `py-tidymodels-workflow-templates`) are unified onto a
 * single namespaced key `py-tidymodels-templates` holding a tagged-union shape
 * `{ type: 'recipe' | 'workflow', ... }`.
 *
 * Asserts:
 *  1. MIGRATION — legacy entries under BOTH old keys are read through and merged
 *     into the unified read (NO existing template lost).
 *  2. ROUND-TRIP — save → read returns the saved template under the new key.
 *  3. DELETE durability — a deleted template does not resurrect from a stale
 *     legacy key on the next read.
 *  4. Both entry points (recipe + workflow) keep working.
 */

import { describe, it, expect, beforeEach } from 'vitest';
import { __templateStorageInternals as T } from '../templateStore';
import { CONFIG_TEMPLATES, getCuratedPresetTemplates, curatedPresetId } from '../../../utils/configExport';

const legacyRecipe = {
  id: 'tmpl-legacy-1',
  name: 'Legacy Recipe A',
  savedAt: '2026-01-01T00:00:00.000Z',
  formula: 'sales ~ .',
  steps: [{ id: 's1', type: 'step_normalize', name: 'Normalize', category: 'transform', columns: 'all_numeric_predictors', params: {}, enabled: true }],
};

const legacyWorkflow = {
  id: 'wf-tmpl-legacy-1',
  name: 'Legacy Workflow A',
  savedAt: '2026-01-02T00:00:00.000Z',
  recipes: [{ name: 'R', formula: 'sales ~ .', steps: [] }],
  models: [{ name: 'LM', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true }],
  workflowSetConfig: { cvFolds: 5 } as never,
  conformalConfig: { enabled: false, method: 'auto', alpha: 0.05, symmetry: true } as never,
};

describe('F16 — unified template storage', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it('migrates BOTH legacy keys into the unified read (no loss)', () => {
    localStorage.setItem(T.LEGACY_RECIPE_TEMPLATES_KEY, JSON.stringify([legacyRecipe]));
    localStorage.setItem(T.LEGACY_WORKFLOW_TEMPLATES_KEY, JSON.stringify([legacyWorkflow]));

    const recipes = T.getSavedRecipeTemplates();
    const workflows = T.getSavedWorkflowTemplates();

    expect(recipes).toHaveLength(1);
    expect(recipes[0].id).toBe('tmpl-legacy-1');
    expect(recipes[0].formula).toBe('sales ~ .');

    expect(workflows).toHaveLength(1);
    expect(workflows[0].id).toBe('wf-tmpl-legacy-1');
    expect(workflows[0].name).toBe('Legacy Workflow A');
  });

  it('saves under the unified key and round-trips (recipe)', () => {
    T.saveRecipeTemplate('Fresh Recipe', {
      id: 'recipe-x',
      name: 'rx',
      formula: 'y ~ x1 + x2',
      steps: [],
    });

    // Persisted under the NEW key, tagged with type.
    const raw = JSON.parse(localStorage.getItem(T.TEMPLATES_KEY) as string);
    expect(raw.some((t: { type: string; name: string }) => t.type === 'recipe' && t.name === 'Fresh Recipe')).toBe(true);

    const recipes = T.getSavedRecipeTemplates();
    expect(recipes.find((r) => r.name === 'Fresh Recipe')?.formula).toBe('y ~ x1 + x2');
  });

  it('saves under the unified key and round-trips (workflow)', () => {
    T.saveWorkflowTemplate(
      'Fresh Workflow',
      [{ id: 'r1', name: 'R', formula: 'y ~ .', steps: [] }],
      [{ id: 'm1', name: 'LM', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true }],
      { cvFolds: 5 } as never,
      { enabled: false, method: 'auto', alpha: 0.05, symmetry: true } as never,
    );
    const workflows = T.getSavedWorkflowTemplates();
    expect(workflows.find((w) => w.name === 'Fresh Workflow')).toBeTruthy();
    // ids stripped from nested recipes/models (existing contract).
    const wf = workflows.find((w) => w.name === 'Fresh Workflow')!;
    expect((wf.recipes[0] as Record<string, unknown>).id).toBeUndefined();
  });

  it('preserves legacy templates after a new save (no loss on consolidation)', () => {
    localStorage.setItem(T.LEGACY_RECIPE_TEMPLATES_KEY, JSON.stringify([legacyRecipe]));
    T.saveRecipeTemplate('Fresh Recipe', { id: 'rx', name: 'rx', formula: 'y ~ x', steps: [] });

    const recipes = T.getSavedRecipeTemplates();
    const names = recipes.map((r) => r.name).sort();
    expect(names).toEqual(['Fresh Recipe', 'Legacy Recipe A']);
    // After a write the legacy key is consolidated (cleared) — its content now
    // lives in the unified key, so nothing is lost.
    expect(localStorage.getItem(T.LEGACY_RECIPE_TEMPLATES_KEY)).toBeNull();
  });

  it('deletes durably — a deleted template does not resurrect from a legacy key', () => {
    localStorage.setItem(T.LEGACY_RECIPE_TEMPLATES_KEY, JSON.stringify([legacyRecipe]));
    // Delete the legacy entry directly (first write triggers consolidation).
    T.deleteRecipeTemplate('tmpl-legacy-1');
    expect(T.getSavedRecipeTemplates()).toHaveLength(0);
    // Re-read must not bring it back.
    expect(T.readUnifiedTemplates().some((t) => t.id === 'tmpl-legacy-1')).toBe(false);
  });

  it('dedupes by id when an entry exists in both unified and legacy keys', () => {
    localStorage.setItem(T.TEMPLATES_KEY, JSON.stringify([{ type: 'recipe', ...legacyRecipe }]));
    localStorage.setItem(T.LEGACY_RECIPE_TEMPLATES_KEY, JSON.stringify([legacyRecipe]));
    expect(T.getSavedRecipeTemplates()).toHaveLength(1);
  });
});

describe('C3 — curated CONFIG_TEMPLATES presets unified into the template store', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it('folds EVERY curated preset into the unified read (no preset lost)', () => {
    const presets = T.getSavedPresetTemplates();
    // Every curated CONFIG_TEMPLATES entry is present, by deterministic id.
    expect(presets).toHaveLength(CONFIG_TEMPLATES.length);
    for (const curated of CONFIG_TEMPLATES) {
      const id = curatedPresetId(curated.name);
      const found = presets.find((p) => p.id === id);
      expect(found, `curated preset "${curated.name}" must survive`).toBeTruthy();
      expect(found!.name).toBe(curated.name);
      // The curated config payload is carried through unchanged (apply-path parity).
      expect(found!.config).toEqual(curated.config);
    }
  });

  it('curated presets coexist with user recipe + workflow templates under one key', () => {
    T.saveRecipeTemplate('User Recipe', { id: 'rx', name: 'rx', formula: 'y ~ x', steps: [] });
    T.saveWorkflowTemplate(
      'User Workflow',
      [{ id: 'r1', name: 'R', formula: 'y ~ .', steps: [] }],
      [{ id: 'm1', name: 'LM', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true }],
      { cvFolds: 5 } as never,
      { enabled: false, method: 'auto', alpha: 0.05, symmetry: true } as never,
    );

    const all = T.readUnifiedTemplates();
    const recipes = all.filter((t) => t.type === 'recipe');
    const workflows = all.filter((t) => t.type === 'workflow');
    const presets = all.filter((t) => t.type === 'preset');

    expect(recipes.some((r) => r.name === 'User Recipe')).toBe(true);
    expect(workflows.some((w) => w.name === 'User Workflow')).toBe(true);
    // ALL curated presets still present alongside the user entries.
    expect(presets).toHaveLength(CONFIG_TEMPLATES.length);
  });

  it('curated presets are NEVER persisted to localStorage (re-merged on read)', () => {
    // A write (saving a user template) consolidates into the unified key.
    T.saveRecipeTemplate('User Recipe', { id: 'rx', name: 'rx', formula: 'y ~ x', steps: [] });
    const persisted = JSON.parse(localStorage.getItem(T.TEMPLATES_KEY) as string);
    // Only the user recipe is written — no preset entries pollute the store.
    expect(persisted.some((t: { type: string }) => t.type === 'preset')).toBe(false);
    expect(persisted.some((t: { type: string; name: string }) => t.type === 'recipe' && t.name === 'User Recipe')).toBe(true);
    // But the read still folds the curated presets back in (nothing lost).
    expect(T.getSavedPresetTemplates()).toHaveLength(CONFIG_TEMPLATES.length);
  });

  it('a user entry pinning a curated preset id wins (dedupe-by-id precedence)', () => {
    const firstPreset = getCuratedPresetTemplates()[0];
    // Seed a unified entry with the SAME id as a curated preset.
    localStorage.setItem(
      T.TEMPLATES_KEY,
      JSON.stringify([{ type: 'recipe', id: firstPreset.id, name: 'Pinned', savedAt: '2026-01-01T00:00:00.000Z', formula: 'y ~ x', steps: [] }]),
    );
    const all = T.readUnifiedTemplates();
    const matches = all.filter((t) => t.id === firstPreset.id);
    // Exactly one entry for that id, and it's the user's (recipe) — preset deduped.
    expect(matches).toHaveLength(1);
    expect(matches[0].type).toBe('recipe');
  });

  it('curatedPresetId is deterministic and preset-namespaced', () => {
    expect(curatedPresetId('Basic Time Series')).toBe('preset-basic-time-series');
    expect(curatedPresetId('Panel Data (Grouped)')).toBe('preset-panel-data-grouped');
    // Stable across calls.
    expect(curatedPresetId('Bayesian Tuning')).toBe(curatedPresetId('Bayesian Tuning'));
  });
});
