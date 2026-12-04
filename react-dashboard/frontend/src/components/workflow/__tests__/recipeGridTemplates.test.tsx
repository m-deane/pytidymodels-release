import '@testing-library/jest-dom';
/**
 * Recipe Grid Builder — SAVE / LOAD / RENAME / DELETE grid templates.
 *
 * Mirrors recipeTemplateManager.test.tsx at the STORE level for the new grid
 * template variant. Pins the round-trip contract wired through templateStore's
 * grid entry points:
 *
 *   - saveGridTemplate persists a RecipeGridSpec (formula + stages) under the
 *     shared `py-tidymodels-templates` key as a `{ type: 'grid' }` union member,
 *     and the saved spec survives a localStorage read-back byte-for-byte.
 *   - saveGridTemplate deep-clones stages (a later edit to the live grid cannot
 *     mutate the persisted template through a shared reference).
 *   - saveGridTemplate with an existingId OVERWRITES in place (no duplicate).
 *   - updateGridTemplate renames in place (formula + stages untouched); a no-op
 *     (false) for a missing/non-grid id.
 *   - deleteGridTemplate removes the entry durably.
 *   - grid templates coexist with recipe templates under the SAME key without
 *     either filter leaking the other type.
 */
import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import {
  saveGridTemplate,
  getSavedGridTemplates,
  updateGridTemplate,
  deleteGridTemplate,
  saveRecipeTemplate,
  getSavedRecipeTemplates,
  readUnifiedTemplates,
  TEMPLATES_KEY,
} from '../../../features/workflow/templateStore';
import type { RecipeGridSpec, GridStage } from '../recipeGridTypes';

// --- seed helpers ------------------------------------------------------------

function stage(id: string, name: string, stepType: string): GridStage {
  return {
    id,
    name,
    alternatives: [
      {
        id: `${id}-alt`,
        kind: 'step',
        stepType,
        columns: 'all_numeric_predictors',
        params: [{ name: 'num_comp', mode: 'multi', value: 2, values: [2, 3, 5] }],
      },
      { id: `${id}-skip`, kind: 'skip', params: [] },
    ],
  };
}

function sampleSpec(): RecipeGridSpec {
  return {
    formula: 'sales ~ .',
    stages: [stage('s1', 'scale', 'step_normalize'), stage('s2', 'reduce', 'step_pca')],
  };
}

beforeEach(() => {
  localStorage.clear();
});

afterEach(() => {
  localStorage.clear();
});

// ---------------------------------------------------------------------------
// 1. save -> localStorage -> load round-trip (the headline contract)
// ---------------------------------------------------------------------------
describe('templateStore — grid template save/load round-trip', () => {
  it('saveGridTemplate persists a spec that survives a localStorage read-back', () => {
    const spec = sampleSpec();
    const saved = saveGridTemplate('My Grid', spec);

    expect(saved.name).toBe('My Grid');
    expect(saved.id).toMatch(/^grid-tmpl-/);
    expect(saved.savedAt).toBeTruthy();
    expect(saved.formula).toBe('sales ~ .');

    // It is physically in localStorage under the SHARED unified key, tagged
    // `grid` (proves it routes through the same persistence layer as recipes).
    const raw = localStorage.getItem(TEMPLATES_KEY);
    expect(raw).toBeTruthy();
    const parsed = JSON.parse(raw as string) as Array<{ type: string; name: string }>;
    expect(parsed.some((t) => t.type === 'grid' && t.name === 'My Grid')).toBe(true);

    // And it reads back through the public API with the full spec intact.
    const loaded = getSavedGridTemplates();
    expect(loaded).toHaveLength(1);
    expect(loaded[0].formula).toBe('sales ~ .');
    expect(loaded[0].stages).toHaveLength(2);
    expect(loaded[0].stages.map((s) => s.name)).toEqual(['scale', 'reduce']);
    // The nested multi-value param dimension round-trips verbatim (the headline
    // grid feature — parameter sweeps).
    const firstParam = loaded[0].stages[0].alternatives[0].params[0];
    expect(firstParam.mode).toBe('multi');
    expect(firstParam.values).toEqual([2, 3, 5]);

    // Structural equality with the source spec (JSON-safe, no adapter).
    expect({ formula: loaded[0].formula, stages: loaded[0].stages }).toEqual(spec);
  });

  it('loaded stages are independent of the source (deep-clone on save)', () => {
    const spec = sampleSpec();
    saveGridTemplate('Immutable', spec);

    // Mutate the SOURCE spec after saving.
    spec.stages[0].name = 'MUTATED';
    spec.stages[0].alternatives[0].params[0].values.push(999);

    const loaded = getSavedGridTemplates()[0];
    expect(loaded.stages[0].name).toBe('scale');
    expect(loaded.stages[0].alternatives[0].params[0].values).toEqual([2, 3, 5]);
  });

  it('saveGridTemplate with an existingId OVERWRITES in place (no duplicate)', () => {
    const first = saveGridTemplate('Mine', sampleSpec());
    // Save again under the SAME id with a different (single-stage) spec.
    const replacement: RecipeGridSpec = {
      formula: 'y ~ x',
      stages: [stage('only', 'encode', 'step_dummy')],
    };
    saveGridTemplate('Mine', replacement, first.id);

    const all = getSavedGridTemplates();
    expect(all).toHaveLength(1); // overwritten, not duplicated
    expect(all[0].id).toBe(first.id);
    expect(all[0].formula).toBe('y ~ x');
    expect(all[0].stages).toHaveLength(1);
    expect(all[0].stages[0].name).toBe('encode');
  });
});

// ---------------------------------------------------------------------------
// 2. rename / delete
// ---------------------------------------------------------------------------
describe('templateStore — grid template rename / delete', () => {
  it('updateGridTemplate renames in place (formula + stages untouched)', () => {
    const t = saveGridTemplate('Old Name', sampleSpec());
    const ok = updateGridTemplate(t.id, { name: 'New Name' });
    expect(ok).toBe(true);

    const saved = getSavedGridTemplates();
    expect(saved).toHaveLength(1);
    expect(saved[0].name).toBe('New Name');
    expect(saved[0].id).toBe(t.id);
    expect(saved[0].formula).toBe('sales ~ .');
    expect(saved[0].stages.map((s) => s.name)).toEqual(['scale', 'reduce']);
  });

  it('updateGridTemplate is a no-op (false) for a missing id', () => {
    expect(updateGridTemplate('does-not-exist', { name: 'x' })).toBe(false);
  });

  it('deleteGridTemplate removes the entry durably', () => {
    const t = saveGridTemplate('Doomed', sampleSpec());
    expect(getSavedGridTemplates()).toHaveLength(1);

    deleteGridTemplate(t.id);
    expect(getSavedGridTemplates()).toHaveLength(0);
    // Durable across a fresh read of the unified store (not resurrected).
    expect(readUnifiedTemplates().some((u) => u.id === t.id)).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// 3. coexistence with the existing recipe-template variant (no cross-leak)
// ---------------------------------------------------------------------------
describe('templateStore — grid + recipe templates coexist under one key', () => {
  it('grid and recipe templates do not leak into each other’s getters', () => {
    saveGridTemplate('Grid A', sampleSpec());
    saveRecipeTemplate('Recipe A', {
      id: 'r',
      name: 'r',
      formula: 'sales ~ x1',
      steps: [],
    });

    const grids = getSavedGridTemplates();
    const recipes = getSavedRecipeTemplates();
    expect(grids.map((g) => g.name)).toEqual(['Grid A']);
    expect(recipes.map((r) => r.name)).toEqual(['Recipe A']);

    // Both live in the same unified store.
    const unified = readUnifiedTemplates();
    expect(unified.some((u) => u.type === 'grid' && u.name === 'Grid A')).toBe(true);
    expect(unified.some((u) => u.type === 'recipe' && u.name === 'Recipe A')).toBe(true);
  });
});
