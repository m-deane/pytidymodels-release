/**
 * Recipe Studio — FULL recipe parity affordances (deprecation-blocker gaps).
 *
 * These pin the must-have-for-parity gaps wired into Recipe Studio (the sole
 * recipe builder after the classic RecipeManager was removed). Each renders
 * RecipeStudio and exercises the REAL wired shell + shared store, not an
 * isolated zone:
 *
 *   1. DELETE a recipe — the per-tab ✕ removes it from the store AND re-points
 *      the selection to a surviving recipe (mirrors the classic guard >1).
 *   2. DUPLICATE a recipe — deep copy w/ FRESH ids, "(Copy)" name, same steps,
 *      independent of the source (mutating the copy never touches the original).
 *   3. LOAD a saved recipe template — applies its STEPS as a NEW recipe (fresh
 *      step ids) and is FORMULA-AGNOSTIC (inherits the active formula, not the
 *      template's); DELETE a saved template removes it from the menu.
 *   4. RECIPE CONFIGURATION — the formula strip's Configure ▾ edits the outcome +
 *      formula through the SAME updateRecipe write path the classic card used.
 *   5. PREVIEW — the toolbar Preview button POSTs the active recipe to
 *      /recipes/bake and opens the shared RecipePreviewModal.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup, waitFor, within, act } from '@testing-library/react';
import { useToastStore } from '../../../components/ui/toastStore';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';
import type { ReactElement } from 'react';
import { RecipeStudio } from '../recipe/RecipeStudio';
import { openConfigure } from './_studioHelpers';
import {
  useWorkflowStore,
  type RecipeConfig,
  type StepConfig,
  type UploadedFile,
} from '../../../store/workflowStore';
import { saveRecipeTemplate, getSavedRecipeTemplates } from '../templateStore';

// RecipeStudio is the sole recipe builder. It is self-contained (mounts its own
// RecipeStateProvider) and no longer reads any router param, but the MemoryRouter
// wrapper is kept harmless so the render helper matches its siblings.
function renderStudio(ui: ReactElement = <RecipeStudio />) {
  return render(<MemoryRouter initialEntries={['/']}>{ui}</MemoryRouter>);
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

function seedDataAndRecipe(recipes?: RecipeConfig[]) {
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
  useWorkflowStore.getState().setRecipes(
    recipes ?? [
      {
        id: 'recipe-1',
        name: 'My Recipe',
        formula: 'sales ~ .',
        steps: [step('step-1', 'step_normalize', 'Normalize')],
      },
    ],
  );
}

const recipesOf = () => useWorkflowStore.getState().recipes;
const formulaOf = (id: string) => recipesOf().find((r) => r.id === id)?.formula;

describe('Recipe Studio parity — DELETE a recipe', () => {
  it('the per-tab ✕ is hidden with a single recipe', () => {
    renderStudio();
    expect(screen.queryByTestId('recipe-delete')).not.toBeInTheDocument();
  });

  it('deleting a recipe removes it from the store and re-selects a survivor', () => {
    // H-P1-28: deletion is no longer confirm-gated; it is reversible via Undo.
    seedDataAndRecipe([
      { id: 'recipe-1', name: 'Alpha', formula: 'sales ~ .', steps: [] },
      { id: 'recipe-2', name: 'Beta', formula: 'sales ~ x1', steps: [] },
    ]);
    renderStudio();
    expect(recipesOf()).toHaveLength(2);
    // Two ✕ controls (one per tab once >1 recipe). Delete the FIRST.
    const deletes = screen.getAllByTestId('recipe-delete');
    expect(deletes).toHaveLength(2);
    fireEvent.click(deletes[0]);
    // recipe-1 is gone; recipe-2 survives and is now the only one.
    expect(recipesOf()).toHaveLength(1);
    expect(recipesOf()[0].id).toBe('recipe-2');
    // The survivor is now selected (its tab is aria-selected).
    expect(screen.getByRole('tab', { name: /Beta/ })).toHaveAttribute('aria-selected', 'true');
  });

  it('Undo on the removal toast restores the recipe (H-P1-28: no confirm dialog)', () => {
    const confirmSpy = vi.spyOn(window, 'confirm');
    seedDataAndRecipe([
      { id: 'recipe-1', name: 'Alpha', formula: 'sales ~ .', steps: [] },
      { id: 'recipe-2', name: 'Beta', formula: 'sales ~ x1', steps: [] },
    ]);
    renderStudio();
    fireEvent.click(screen.getAllByTestId('recipe-delete')[0]);
    expect(confirmSpy).not.toHaveBeenCalled();
    expect(recipesOf()).toHaveLength(1);
    const toasts = useToastStore.getState().toasts;
    const undo = toasts[toasts.length - 1]?.action;
    expect(undo?.label).toBe('Undo');
    act(() => undo!.onClick());
    expect(recipesOf().map((r) => r.id)).toEqual(['recipe-1', 'recipe-2']);
  });
});

describe('Recipe Studio parity — DUPLICATE a recipe', () => {
  it('duplicate creates an independent "(Copy)" with fresh ids and the same steps', () => {
    renderStudio();
    expect(recipesOf()).toHaveLength(1);
    fireEvent.click(screen.getByTestId('recipe-duplicate'));

    const after = recipesOf();
    expect(after).toHaveLength(2);
    const copy = after[1];
    const original = after[0];

    // Name + formula carried over; name suffixed "(Copy)".
    expect(copy.name).toBe('My Recipe (Copy)');
    expect(copy.formula).toBe(original.formula);

    // Recipe id is fresh (differs from the source).
    expect(copy.id).not.toBe(original.id);

    // Steps are deep-copied: same count + types, but every step id is fresh.
    expect(copy.steps).toHaveLength(original.steps.length);
    expect(copy.steps[0].type).toBe(original.steps[0].type);
    expect(copy.steps[0].id).not.toBe(original.steps[0].id);

    // The copy is selected (its tab is active).
    expect(screen.getByRole('tab', { name: /My Recipe \(Copy\)/ })).toHaveAttribute(
      'aria-selected',
      'true',
    );

    // Independence: editing the copy's steps does not change the original.
    useWorkflowStore.getState().addStepToRecipe(copy.id, step('extra', 'step_log', 'Log'));
    expect(recipesOf().find((r) => r.id === original.id)?.steps).toHaveLength(1);
    expect(recipesOf().find((r) => r.id === copy.id)?.steps).toHaveLength(2);
  });
});

describe('Recipe Studio parity — LOAD / DELETE a saved recipe template', () => {
  it('loading a saved template applies its STEPS as a NEW recipe (formula-agnostic)', async () => {
    // Persist a template via the SAME store fn the save path uses.
    saveRecipeTemplate('Lag template', {
      id: 'tmpl-src',
      name: 'Lag template',
      formula: 'sales ~ x1 + x2',
      steps: [step('s-a', 'step_lag', 'Lag'), step('s-b', 'step_normalize', 'Normalize')],
    });

    renderStudio();
    expect(recipesOf()).toHaveLength(1);

    // Open the loader menu and pick the saved template.
    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');
    fireEvent.click(within(menu).getByTestId('recipe-load-template-item'));

    const after = recipesOf();
    expect(after).toHaveLength(2);
    const loaded = after[1];
    expect(loaded.name).toBe('Lag template');
    // FORMULA-AGNOSTIC: the loaded recipe inherits the ACTIVE recipe's formula
    // ('sales ~ .'), NOT the template's stored formula ('sales ~ x1 + x2') — so a
    // saved pipeline is reusable on a different dataset.
    expect(loaded.formula).toBe('sales ~ .');
    expect(loaded.formula).not.toBe('sales ~ x1 + x2');
    expect(loaded.steps.map((s) => s.type)).toEqual(['step_lag', 'step_normalize']);
    // Steps get FRESH ids (never the saved template's ids).
    expect(loaded.steps[0].id).not.toBe('s-a');
    expect(loaded.steps[1].id).not.toBe('s-b');
    // The loaded recipe is selected.
    expect(screen.getByRole('tab', { name: /Lag template/ })).toHaveAttribute(
      'aria-selected',
      'true',
    );
  });

  it('deleting a saved template removes it from the menu and store', async () => {
    saveRecipeTemplate('Disposable', {
      id: 'tmpl-del',
      name: 'Disposable',
      formula: 'sales ~ .',
      steps: [],
    });
    renderStudio();
    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');
    expect(within(menu).getByText('Disposable')).toBeInTheDocument();

    fireEvent.click(within(menu).getByTestId('recipe-delete-template'));
    // Persisted templates now empty.
    expect(getSavedRecipeTemplates()).toHaveLength(0);
    // The menu item is gone (re-reads the store on delete).
    expect(within(menu).queryByText('Disposable')).not.toBeInTheDocument();
  });

  it('the loader shows an empty state when there are no saved templates', async () => {
    renderStudio();
    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');
    // The curated section always has entries, so the SAVED sub-list carries the
    // empty-state copy (the overall menu is never empty).
    expect(within(menu).getByText(/No saved recipe templates yet/i)).toBeInTheDocument();
  });
});

describe('Recipe Studio parity — CURATED step-only presets', () => {
  it('the loader lists the curated presets even with no saved templates', async () => {
    renderStudio();
    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');
    // The curated section + at least one preset render unconditionally.
    expect(within(menu).getByText('Curated presets')).toBeInTheDocument();
    const curated = within(menu).getAllByTestId('recipe-load-curated-item');
    expect(curated.length).toBeGreaterThan(0);
    // One of the parity-port presets is the Time Series Baseline.
    expect(within(menu).getByText('Time Series Baseline')).toBeInTheDocument();
    // Curated items carry NO delete affordance (they are code constants).
    expect(within(menu).queryByTestId('recipe-delete-template')).not.toBeInTheDocument();
  });

  it('loading a curated preset adds a NEW recipe with the preset step types', async () => {
    renderStudio();
    expect(recipesOf()).toHaveLength(1);

    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');
    // "ML Tabular (impute + dummy + normalize)" → impute_median / dummy / normalize.
    fireEvent.click(within(menu).getByText(/ML Tabular/i));

    const after = recipesOf();
    expect(after).toHaveLength(2);
    const loaded = after[1];
    expect(loaded.name).toBe('ML Tabular (impute + dummy + normalize)');
    expect(loaded.steps.map((s) => s.type)).toEqual([
      'step_impute_median',
      'step_dummy',
      'step_normalize',
    ]);
    // Steps get FRESH non-empty ids (the adapter leaves them empty; the hook mints).
    expect(loaded.steps.every((s) => s.id && s.id.length > 0)).toBe(true);
    const ids = loaded.steps.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
    // The curated load is selected.
    expect(
      screen.getByRole('tab', { name: /ML Tabular/ }),
    ).toHaveAttribute('aria-selected', 'true');
  });

  it('a curated preset inherits the active recipe formula (steps only, no clobber)', async () => {
    // Active recipe carries a non-trivial formula; the curated load should keep it.
    seedDataAndRecipe([
      { id: 'recipe-1', name: 'Active', formula: 'sales ~ x1 + x2', steps: [] },
    ]);
    renderStudio();

    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const menu = await screen.findByTestId('recipe-load-template-menu');
    fireEvent.click(within(menu).getByText('Baseline (normalize only)'));

    const after = recipesOf();
    const loaded = after[after.length - 1];
    // Curated presets are step-only → the active recipe's formula is inherited.
    expect(loaded.formula).toBe('sales ~ x1 + x2');
    expect(loaded.steps.map((s) => s.type)).toEqual(['step_normalize']);
  });
});

describe('Recipe Studio parity — Recipe Configuration (outcome + formula)', () => {
  it('the Configure ▾ disclosure renders the rename input, target selector, and predictor picker', () => {
    renderStudio();
    openConfigure();
    expect(screen.getByTestId('recipe-config-panel')).toBeInTheDocument();
    expect(screen.getByTestId('recipe-rename-input')).toBeInTheDocument();
    expect(screen.getByTestId('recipe-outcome-select')).toBeInTheDocument();
    expect(screen.getByText(/Predictors:/)).toBeInTheDocument();
  });

  it('the PredictorPicker writes recipes[0].formula through the shared updateRecipe path', () => {
    renderStudio();
    openConfigure();
    // Seed "sales ~ ." (all predictors). Un-tick x2 → narrows to x1.
    fireEvent.click(screen.getByRole('checkbox', { name: /x2/i }));
    const after = formulaOf('recipe-1') ?? '';
    expect(after.startsWith('sales ~ ')).toBe(true);
    expect(after).toContain('x1');
    expect(after).not.toContain('x2');
  });

  it('renaming via the Configure ▾ disclosure updates the recipe name + its tab label', () => {
    renderStudio();
    openConfigure();
    fireEvent.change(screen.getByTestId('recipe-rename-input'), {
      target: { value: 'Renamed Recipe' },
    });
    expect(recipesOf()[0].name).toBe('Renamed Recipe');
    expect(screen.getByRole('tab', { name: /Renamed Recipe/ })).toBeInTheDocument();
  });
});

describe('Recipe Studio parity — Preview (bake)', () => {
  it('Preview POSTs the active recipe to /recipes/bake and opens the modal', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({
        columns: [
          { name: 'sales', dtype: 'float64', is_new: false },
          { name: 'x1_norm', dtype: 'float64', is_new: true },
        ],
        rows: [{ sales: 1, x1_norm: 0.5 }],
        row_count_before: 3,
        row_count_after: 3,
        error: null,
      }),
    });
    vi.stubGlobal('fetch', fetchMock);

    renderStudio();
    fireEvent.click(screen.getByTestId('recipe-preview'));

    // The bake POST is not necessarily the only fetch, so locate it among all
    // calls (robust to any incidental mount-time fetch).
    let bakeCall: unknown[] | undefined;
    await waitFor(() => {
      bakeCall = fetchMock.mock.calls.find((c) => String(c[0]).includes('/recipes/bake'));
      expect(bakeCall).toBeDefined();
    });
    // The bake endpoint was hit with the active recipe's formula.
    const [, init] = bakeCall as [string, RequestInit];
    const body = JSON.parse(init.body as string);
    expect(body.file_id).toBe('file-1');
    expect(body.formula).toBe('sales ~ .');

    // The shared preview modal opens with the baked data (NEW column flagged).
    expect(await screen.findByText('Recipe Preview (Baked Data)')).toBeInTheDocument();
    expect(screen.getByText('x1_norm')).toBeInTheDocument();
  });
});
