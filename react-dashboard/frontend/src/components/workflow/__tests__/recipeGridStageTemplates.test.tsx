import '@testing-library/jest-dom';
/**
 * Recipe Grid Builder — per-STAGE SAVE / LOAD / RENAME / DELETE templates.
 *
 * Distinct from recipeGridTemplates.test.tsx (which covers the WHOLE-grid
 * template). This pins the single-stage variant on two levels:
 *
 *   A. Store level (templateStore grid-stage entry points):
 *      - saveGridStageTemplate persists ONE GridStage under the shared
 *        `py-tidymodels-templates` key as a `{ type: 'grid-stage' }` member and
 *        reads back byte-for-byte;
 *      - it deep-clones the stage (a later edit to the live grid cannot mutate
 *        the persisted template via a shared reference);
 *      - saveGridStageTemplate with an existingId OVERWRITES in place;
 *      - updateGridStageTemplate renames in place / no-ops for a missing id;
 *      - deleteGridStageTemplate removes durably;
 *      - grid-stage and grid templates coexist under one key with no cross-leak.
 *
 *   B. Wired level (RecipeGridBuilder):
 *      - saving a stage via its bookmark then loading it via the "Add stage from
 *        template" menu APPENDS a new stage (fresh ids; non-destructive).
 */
import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import {
  saveGridStageTemplate,
  getSavedGridStageTemplates,
  updateGridStageTemplate,
  deleteGridStageTemplate,
  saveGridTemplate,
  getSavedGridTemplates,
  readUnifiedTemplates,
  TEMPLATES_KEY,
} from '../../../features/workflow/templateStore';
import type { GridStage, RecipeGridSpec } from '../recipeGridTypes';
import { RecipeGridBuilder } from '../RecipeGridBuilder';
import { useWorkflowStore } from '../../../store/workflowStore';

// --- seed helpers ------------------------------------------------------------

function sampleStage(
  id = 's1',
  name = 'scale',
  stepType = 'step_normalize',
): GridStage {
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

beforeEach(() => {
  localStorage.clear();
});

afterEach(() => {
  localStorage.clear();
});

// ===========================================================================
// A. Store level
// ===========================================================================

describe('templateStore — grid-stage save/load round-trip', () => {
  it('saveGridStageTemplate persists a stage that survives a localStorage read-back', () => {
    const stage = sampleStage();
    const saved = saveGridStageTemplate('My Stage', stage);

    expect(saved.name).toBe('My Stage');
    expect(saved.id).toMatch(/^grid-stage-tmpl-/);
    expect(saved.savedAt).toBeTruthy();

    // Physically in localStorage under the shared unified key, tagged `grid-stage`.
    const raw = localStorage.getItem(TEMPLATES_KEY);
    const parsed = JSON.parse(raw as string) as Array<{ type: string; name: string }>;
    expect(parsed.some((t) => t.type === 'grid-stage' && t.name === 'My Stage')).toBe(true);

    // Reads back through the public API with the full stage intact.
    const loaded = getSavedGridStageTemplates();
    expect(loaded).toHaveLength(1);
    expect(loaded[0].stage.name).toBe('scale');
    expect(loaded[0].stage.alternatives).toHaveLength(2);
    // The nested multi-value param dimension round-trips verbatim.
    const firstParam = loaded[0].stage.alternatives[0].params[0];
    expect(firstParam.mode).toBe('multi');
    expect(firstParam.values).toEqual([2, 3, 5]);
    // Structural equality with the source stage (JSON-safe, no adapter).
    expect(loaded[0].stage).toEqual(stage);
  });

  it('loaded stage is independent of the source (deep-clone on save)', () => {
    const stage = sampleStage();
    saveGridStageTemplate('Immutable', stage);

    // Mutate the SOURCE stage after saving.
    stage.name = 'MUTATED';
    stage.alternatives[0].params[0].values.push(999);

    const loaded = getSavedGridStageTemplates()[0];
    expect(loaded.stage.name).toBe('scale');
    expect(loaded.stage.alternatives[0].params[0].values).toEqual([2, 3, 5]);
  });

  it('saveGridStageTemplate with an existingId OVERWRITES in place (no duplicate)', () => {
    const first = saveGridStageTemplate('Mine', sampleStage());
    saveGridStageTemplate('Mine', sampleStage('only', 'encode', 'step_dummy'), first.id);

    const all = getSavedGridStageTemplates();
    expect(all).toHaveLength(1);
    expect(all[0].id).toBe(first.id);
    expect(all[0].stage.name).toBe('encode');
  });
});

describe('templateStore — grid-stage rename / delete', () => {
  it('updateGridStageTemplate renames in place (stage untouched)', () => {
    const t = saveGridStageTemplate('Old Name', sampleStage());
    expect(updateGridStageTemplate(t.id, { name: 'New Name' })).toBe(true);

    const saved = getSavedGridStageTemplates();
    expect(saved).toHaveLength(1);
    expect(saved[0].name).toBe('New Name');
    expect(saved[0].id).toBe(t.id);
    expect(saved[0].stage.name).toBe('scale');
  });

  it('updateGridStageTemplate is a no-op (false) for a missing id', () => {
    expect(updateGridStageTemplate('does-not-exist', { name: 'x' })).toBe(false);
  });

  it('deleteGridStageTemplate removes the entry durably', () => {
    const t = saveGridStageTemplate('Doomed', sampleStage());
    expect(getSavedGridStageTemplates()).toHaveLength(1);

    deleteGridStageTemplate(t.id);
    expect(getSavedGridStageTemplates()).toHaveLength(0);
    expect(readUnifiedTemplates().some((u) => u.id === t.id)).toBe(false);
  });
});

describe('templateStore — grid-stage + grid templates coexist under one key', () => {
  it('stage and whole-grid templates do not leak into each other’s getters', () => {
    const spec: RecipeGridSpec = { formula: 'y ~ .', stages: [sampleStage()] };
    saveGridStageTemplate('Stage A', sampleStage());
    saveGridTemplate('Grid A', spec);

    expect(getSavedGridStageTemplates().map((s) => s.name)).toEqual(['Stage A']);
    expect(getSavedGridTemplates().map((g) => g.name)).toEqual(['Grid A']);

    const unified = readUnifiedTemplates();
    expect(unified.some((u) => u.type === 'grid-stage' && u.name === 'Stage A')).toBe(true);
    expect(unified.some((u) => u.type === 'grid' && u.name === 'Grid A')).toBe(true);
  });
});

// ===========================================================================
// B. Wired RecipeGridBuilder save -> load
// ===========================================================================

describe('RecipeGridBuilder — save a stage, then add it from a template', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
  });

  it('saving a stage via its bookmark and loading it appends a new stage', () => {
    render(
      <RecipeGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={() => {}} />,
    );

    // Seed grid has two stages (scale, reduce).
    expect(screen.getAllByTestId('grid-stage')).toHaveLength(2);

    // Save the FIRST stage via its bookmark button.
    fireEvent.click(screen.getAllByTestId('grid-stage-save-template')[0]);
    const input = screen.getByTestId('grid-stage-save-template-input');
    fireEvent.change(input, { target: { value: 'Reusable Scale' } });
    fireEvent.click(screen.getByTestId('grid-stage-save-template-confirm'));

    // It is persisted.
    expect(getSavedGridStageTemplates().map((t) => t.name)).toEqual(['Reusable Scale']);

    // Open the "Add stage from template" menu and pick it.
    fireEvent.click(screen.getByTestId('grid-stage-load-template'));
    const menu = screen.getByTestId('grid-stage-load-template-menu');
    const item = within(menu).getByTestId('grid-stage-load-template-item');
    expect(item).toHaveTextContent('Reusable Scale');
    fireEvent.click(item);

    // A third stage is appended (non-destructive).
    expect(screen.getAllByTestId('grid-stage')).toHaveLength(3);
  });
});
