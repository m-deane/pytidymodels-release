/**
 * Recipe Studio — SAVE / LOAD / RENAME / OVERWRITE recipe templates.
 *
 * Pins the user-template lifecycle wired through RecipeTemplateManager (the
 * toolbar control that replaced the window.prompt save + lazy-read load menu):
 *
 *   STORE LEVEL (templateStore):
 *     - saveRecipeTemplate deep-clones steps (a later edit to the live recipe
 *       cannot mutate the persisted template) and returns the saved template.
 *     - saveRecipeTemplate with an existingId OVERWRITES in place (id kept).
 *     - updateRecipeTemplate renames in place (steps/formula untouched); a
 *       no-op (false) for a missing/non-recipe id.
 *
 *   UI LEVEL (RecipeStudio → RecipeTemplateManager):
 *     - "Save as template" opens an inline name-input popover (NOT window.prompt),
 *       persists on confirm, and the new template is visible in the Load menu
 *       IMMEDIATELY (no stale lazy-read).
 *     - Saving under an EXISTING name overwrites rather than duplicating.
 *     - A saved template can be RENAMED in the Load menu and the rename persists.
 *     - A saved template can be DELETED from the Load menu.
 *     - Curated presets stay VISUALLY DISTINCT (a "Curated presets" section with
 *       no rename/delete affordances) from the user's "Your templates" section.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';
import { RecipeStudio } from '../recipe/RecipeStudio';
import {
  useWorkflowStore,
  type StepConfig,
  type UploadedFile,
} from '../../../store/workflowStore';
import {
  saveRecipeTemplate,
  updateRecipeTemplate,
  getSavedRecipeTemplates,
  readUnifiedTemplates,
} from '../templateStore';

// --- shared render + seed helpers (mirror the sibling studio tests) ----------

function renderStudio() {
  return render(
    <MemoryRouter initialEntries={['/']}>
      <RecipeStudio />
    </MemoryRouter>,
  );
}

function step(id: string, type: string, name: string): StepConfig {
  return {
    id,
    type,
    name,
    category: 'Normalization',
    columns: 'all_numeric_predictors',
    params: {},
    enabled: true,
  };
}

function seedDataAndRecipe() {
  const file: UploadedFile = {
    id: 'file-1',
    name: 'sales.csv',
    size: 100,
    rows: 3,
    columns: 3,
    status: 'ready',
    uploadedAt: new Date(),
    parsedData: {
      columns: ['sales', 'x1', 'x2'],
      data: [],
      dtypes: { sales: 'float64', x1: 'float64', x2: 'float64' },
      columnInfo: [
        { name: 'sales', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [] },
        { name: 'x1', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [] },
        { name: 'x2', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [] },
      ],
      rowCount: 3,
      parseErrors: [],
    },
  };
  useWorkflowStore.getState().addFile(file);
  useWorkflowStore.getState().setDataConfig({ selectedFileId: 'file-1', outcomeColumn: 'sales' });
  useWorkflowStore.getState().setRecipes([
    {
      id: 'recipe-1',
      name: 'My Recipe',
      formula: 'sales ~ .',
      steps: [step('step-1', 'step_lag', 'Lag'), step('step-2', 'step_normalize', 'Normalize')],
    },
  ]);
}

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
  Element.prototype.scrollIntoView = vi.fn();
  localStorage.clear();
  useWorkflowStore.getState().resetWorkflow();
  seedDataAndRecipe();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  localStorage.clear();
});

// ---------------------------------------------------------------------------
// 1. STORE — save / overwrite / rename
// ---------------------------------------------------------------------------
describe('templateStore — recipe template save / overwrite / rename', () => {
  it('saveRecipeTemplate deep-clones steps (source mutation does not leak in)', () => {
    const steps: StepConfig[] = [
      { ...step('s', 'step_lag', 'Lag'), columns: ['sales'], params: { lags: [1] } },
    ];
    saveRecipeTemplate('Immutable', { id: 'r', name: 'r', formula: 'y ~ x', steps });

    // Mutate the SOURCE step list after saving.
    (steps[0].columns as string[]).push('promo');
    (steps[0].params as { lags: number[] }).lags.push(99);

    const saved = getSavedRecipeTemplates()[0];
    expect(saved.steps[0].columns).toEqual(['sales']);
    expect(saved.steps[0].params).toEqual({ lags: [1] });
  });

  it('saveRecipeTemplate returns the persisted template', () => {
    const t = saveRecipeTemplate('Returned', { id: 'r', name: 'r', formula: 'y ~ x', steps: [] });
    expect(t.name).toBe('Returned');
    expect(t.id).toMatch(/^tmpl-/);
    expect(t.savedAt).toBeTruthy();
  });

  it('saveRecipeTemplate with an existingId OVERWRITES in place (no duplicate)', () => {
    const first = saveRecipeTemplate('Mine', {
      id: 'r',
      name: 'r',
      formula: 'y ~ x',
      steps: [step('a', 'step_lag', 'Lag')],
    });
    // Save again under the SAME id with different steps.
    saveRecipeTemplate('Mine', { id: 'r', name: 'r', formula: 'y ~ x', steps: [] }, first.id);

    const all = getSavedRecipeTemplates();
    expect(all).toHaveLength(1); // overwritten, not duplicated
    expect(all[0].id).toBe(first.id);
    expect(all[0].steps).toHaveLength(0); // the new (empty) step list won
  });

  it('updateRecipeTemplate renames in place (steps + formula untouched)', () => {
    const t = saveRecipeTemplate('Old Name', {
      id: 'r',
      name: 'r',
      formula: 'sales ~ x1',
      steps: [step('a', 'step_lag', 'Lag')],
    });
    const ok = updateRecipeTemplate(t.id, { name: 'New Name' });
    expect(ok).toBe(true);

    const saved = getSavedRecipeTemplates();
    expect(saved).toHaveLength(1);
    expect(saved[0].name).toBe('New Name');
    expect(saved[0].id).toBe(t.id);
    expect(saved[0].formula).toBe('sales ~ x1');
    expect(saved[0].steps.map((s) => s.type)).toEqual(['step_lag']);
  });

  it('updateRecipeTemplate is a no-op (false) for a missing id', () => {
    expect(updateRecipeTemplate('does-not-exist', { name: 'x' })).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// 2. UI — inline save popover (no window.prompt) + immediate visibility
// ---------------------------------------------------------------------------
describe('RecipeTemplateManager — save flow (inline popover)', () => {
  it('"Save as template" opens an inline popover and persists on confirm', () => {
    const promptSpy = vi.spyOn(window, 'prompt');
    renderStudio();

    fireEvent.click(screen.getByTestId('toolbar-save-template'));
    // The popover (not window.prompt) is what opens.
    expect(promptSpy).not.toHaveBeenCalled();
    expect(screen.getByTestId('recipe-save-template-popover')).toBeInTheDocument();

    const input = screen.getByTestId('recipe-save-template-input') as HTMLInputElement;
    // Seeded with the active recipe's name.
    expect(input.value).toBe('My Recipe');
    fireEvent.change(input, { target: { value: 'TS Baseline' } });
    fireEvent.click(screen.getByTestId('recipe-save-template-confirm'));

    expect(
      readUnifiedTemplates().some((t) => t.type === 'recipe' && t.name === 'TS Baseline'),
    ).toBe(true);
  });

  it('Enter in the name field confirms the save', () => {
    renderStudio();
    fireEvent.click(screen.getByTestId('toolbar-save-template'));
    const input = screen.getByTestId('recipe-save-template-input');
    fireEvent.change(input, { target: { value: 'Via Enter' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(
      readUnifiedTemplates().some((t) => t.type === 'recipe' && t.name === 'Via Enter'),
    ).toBe(true);
  });

  it('an empty name does not persist (confirm is disabled)', () => {
    renderStudio();
    fireEvent.click(screen.getByTestId('toolbar-save-template'));
    const input = screen.getByTestId('recipe-save-template-input');
    fireEvent.change(input, { target: { value: '   ' } });
    expect(screen.getByTestId('recipe-save-template-confirm')).toBeDisabled();
    expect(getSavedRecipeTemplates()).toHaveLength(0);
  });

  it('a just-saved template is visible in the Load menu immediately (no stale read)', async () => {
    renderStudio();
    // Save a template through the UI.
    fireEvent.click(screen.getByTestId('toolbar-save-template'));
    fireEvent.change(screen.getByTestId('recipe-save-template-input'), {
      target: { value: 'Fresh One' },
    });
    fireEvent.click(screen.getByTestId('recipe-save-template-confirm'));

    // Open the Load menu — the template must already be listed.
    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');
    expect(within(menu).getByText('Fresh One')).toBeInTheDocument();
  });

  it('saving under an EXISTING name overwrites rather than duplicating', async () => {
    renderStudio();
    const save = (name: string) => {
      fireEvent.click(screen.getByTestId('toolbar-save-template'));
      fireEvent.change(screen.getByTestId('recipe-save-template-input'), {
        target: { value: name },
      });
      fireEvent.click(screen.getByTestId('recipe-save-template-confirm'));
    };
    save('Dup');
    save('Dup');

    const matching = getSavedRecipeTemplates().filter((t) => t.name === 'Dup');
    expect(matching).toHaveLength(1);
  });
});

// ---------------------------------------------------------------------------
// 3. UI — rename in the Load menu
// ---------------------------------------------------------------------------
describe('RecipeTemplateManager — rename a saved template', () => {
  it('renames a saved template inline and persists the new name', async () => {
    saveRecipeTemplate('Before', { id: 'r', name: 'r', formula: 'sales ~ .', steps: [] });
    renderStudio();

    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');
    // Enter rename mode.
    fireEvent.click(within(menu).getByTestId('recipe-rename-template'));
    const input = within(menu).getByTestId('recipe-rename-template-input');
    fireEvent.change(input, { target: { value: 'After' } });
    fireEvent.click(within(menu).getByTestId('recipe-rename-template-confirm'));

    expect(getSavedRecipeTemplates().map((t) => t.name)).toEqual(['After']);
    expect(within(menu).getByText('After')).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// 4. UI — curated vs user distinction (regression guard for the existing
//    contract preserved by the extracted component)
// ---------------------------------------------------------------------------
describe('RecipeTemplateManager — curated vs user sections stay distinct', () => {
  it('curated presets render with no rename/delete; user templates carry both', async () => {
    saveRecipeTemplate('User One', { id: 'r', name: 'r', formula: 'sales ~ .', steps: [] });
    renderStudio();

    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');

    // Curated section header + at least one curated item (no destructive affordances).
    expect(within(menu).getByText('Curated presets')).toBeInTheDocument();
    expect(within(menu).getAllByTestId('recipe-load-curated-item').length).toBeGreaterThan(0);

    // User section header + the user's template with rename + delete affordances.
    expect(within(menu).getByText('Your templates')).toBeInTheDocument();
    expect(within(menu).getByTestId('recipe-load-template-item')).toBeInTheDocument();
    expect(within(menu).getByTestId('recipe-rename-template')).toBeInTheDocument();
    expect(within(menu).getByTestId('recipe-delete-template')).toBeInTheDocument();
  });

  it('deleting a user template removes it from the menu and store', async () => {
    saveRecipeTemplate('Doomed', { id: 'r', name: 'r', formula: 'sales ~ .', steps: [] });
    renderStudio();
    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');
    expect(within(menu).getByText('Doomed')).toBeInTheDocument();

    fireEvent.click(within(menu).getByTestId('recipe-delete-template'));
    expect(getSavedRecipeTemplates()).toHaveLength(0);
    expect(within(menu).queryByText('Doomed')).not.toBeInTheDocument();
  });
});
