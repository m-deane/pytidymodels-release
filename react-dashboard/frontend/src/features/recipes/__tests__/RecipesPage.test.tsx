/**
 * Recipes page: it works with no dataset, keeps its recipes apart from the
 * workflow builder's until "Use in builder", shares saved templates with the
 * builder, and moves templates through a JSON file.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, render, screen, fireEvent, cleanup, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';

import RecipesPage from '../RecipesPage';
import { useRecipesPageStore } from '../recipesPageStore';
import { RecipeStudio } from '../../workflow/recipe/RecipeStudio';
import { useWorkflowStore } from '../../../store/workflowStore';
import { useNavigationStore } from '../../../store/navigationStore';
import { useToastStore } from '../../../components/ui/toastStore';
import {
  TEMPLATES_KEY,
  getSavedRecipeTemplates,
  saveRecipeTemplate,
} from '../../workflow/templateStore';

let exported: Blob[] = [];

function readBlob(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsText(blob);
  });
}

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
  Element.prototype.scrollIntoView = vi.fn();
  localStorage.clear();
  exported = [];
  URL.createObjectURL = vi.fn((blob: Blob) => {
    exported.push(blob);
    return 'blob:test';
  });
  URL.revokeObjectURL = vi.fn();
  useWorkflowStore.getState().resetWorkflow();
  useRecipesPageStore.getState().resetWorkflow();
  useNavigationStore.getState().setMainSection('recipes');
  useToastStore.getState().clearToasts();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function renderPage() {
  return render(
    <MemoryRouter>
      <RecipesPage />
    </MemoryRouter>,
  );
}

function addStep(type: string): void {
  fireEvent.click(screen.getByTestId(`toolbar-quick-add-${type}`));
}

function importFile(text: string, name = 'templates.json'): void {
  const input = within(screen.getByRole('region', { name: 'Templates' })).getByTestId(
    'templates-import-input',
  );
  fireEvent.change(input, { target: { files: [new File([text], name, { type: 'application/json' })] } });
}

function transferResult(): HTMLElement {
  return screen.getByTestId('templates-transfer-result');
}

describe('Recipes page', () => {
  it('renders with no dataset: builder, grid, templates and code, plus a link to the Data tab', () => {
    renderPage();
    expect(screen.getByRole('heading', { name: 'Recipes', level: 2 })).toBeInTheDocument();
    expect(screen.getByTestId('recipe-studio')).toBeInTheDocument();
    expect(screen.getByTestId('recipe-grid-generate')).toBeEnabled();
    expect(screen.getByTestId('recipes-code')).toHaveTextContent('Recipe("outcome ~ .")');
    expect(screen.getByTestId('recipes-template-counts')).toBeInTheDocument();

    // The parts that need data say so and stay off.
    expect(screen.getByTestId('recipes-no-dataset')).toHaveTextContent('No dataset is loaded');
    expect(screen.getByTestId('recipe-preview')).toBeDisabled();

    fireEvent.click(screen.getByTestId('recipes-go-to-data'));
    expect(useNavigationStore.getState().mainSection).toBe('workflow');
    expect(useNavigationStore.getState().workflowTab).toBe('data');
  });

  it('uses the dataset loaded in the dashboard: preview is on and bakes that file', async () => {
    useWorkflowStore.getState().addFile({
      id: 'file-1',
      name: 'sales.csv',
      size: 10,
      rows: 3,
      columns: 2,
      status: 'ready',
      uploadedAt: new Date(),
    });
    useWorkflowStore.getState().setDataConfig({ selectedFileId: 'file-1', outcomeColumn: 'sales' });
    const builderRecipes = JSON.stringify(useWorkflowStore.getState().recipes);
    renderPage();

    expect(screen.queryByTestId('recipes-no-dataset')).not.toBeInTheDocument();
    expect(screen.getByTestId('recipes-dataset')).toHaveTextContent('sales.csv (outcome sales)');
    // The page's formula takes the dataset's outcome; the builder's recipes are not rewritten by the page.
    expect(useRecipesPageStore.getState().recipes[0].formula).toBe('sales ~ .');
    expect(JSON.stringify(useWorkflowStore.getState().recipes)).toBe(builderRecipes);

    const preview = screen.getByTestId('recipe-preview');
    expect(preview).toBeEnabled();
    fireEvent.click(preview);
    await waitFor(() => {
      const bake = vi
        .mocked(fetch)
        .mock.calls.find(([url]) => String(url).includes('/recipes/bake'));
      expect(bake).toBeDefined();
      expect(String((bake?.[1] as RequestInit | undefined)?.body)).toContain('file-1');
    });
  });

  it('adding a step changes the page recipe and its code, not the workflow builder', () => {
    const before = JSON.stringify(useWorkflowStore.getState().recipes);
    renderPage();
    addStep('step_lag');
    addStep('step_rolling');

    expect(useRecipesPageStore.getState().recipes[0].steps.map((s) => s.type)).toEqual([
      'step_lag',
      'step_rolling',
    ]);
    const code = screen.getByTestId('recipes-code').textContent ?? '';
    expect(code).toContain('.step_lag(');
    expect(code).toContain('.step_rolling(');
    expect(code).toContain('from py_recipes import Recipe');

    expect(JSON.stringify(useWorkflowStore.getState().recipes)).toBe(before);
  });

  it('removing a step and undoing the removal both stay on the page store', () => {
    const before = JSON.stringify(useWorkflowStore.getState().recipes);
    renderPage();
    addStep('step_lag');
    const pageSteps = () => useRecipesPageStore.getState().recipes[0].steps;
    expect(pageSteps()).toHaveLength(1);

    // The quick add opened the step's settings; remove it from there.
    fireEvent.click(
      within(screen.getAllByTestId('recipe-inspector-drawer')[0]).getByRole('button', {
        name: /remove/i,
      }),
    );
    expect(pageSteps()).toHaveLength(0);

    const undo = useToastStore.getState().toasts.find((t) => t.action?.label === 'Undo');
    act(() => undo?.action?.onClick());
    expect(pageSteps().map((s) => s.type)).toEqual(['step_lag']);
    expect(JSON.stringify(useWorkflowStore.getState().recipes)).toBe(before);
  });

  it('"Use in builder" copies the selected recipe into the workflow builder', () => {
    renderPage();
    addStep('step_lag');
    const builderBefore = useWorkflowStore.getState().recipes.length;

    fireEvent.click(screen.getByTestId('recipes-use-in-builder'));

    const builder = useWorkflowStore.getState().recipes;
    expect(builder).toHaveLength(builderBefore + 1);
    const added = builder[builder.length - 1];
    expect(added.steps.map((s) => s.type)).toEqual(['step_lag']);
    // A copy with ids of its own: later page edits do not reach it.
    const page = useRecipesPageStore.getState().recipes[0];
    expect(added.id).not.toBe(page.id);
    expect(added.steps[0].id).not.toBe(page.steps[0].id);
    expect(screen.getByTestId('recipes-sent')).toHaveTextContent('to the workflow builder');

    addStep('step_rolling');
    expect(useWorkflowStore.getState().recipes[builder.length - 1].steps).toHaveLength(1);
  });

  it('expands a recipe grid into page recipes without touching the builder', () => {
    const before = JSON.stringify(useWorkflowStore.getState().recipes);
    const builderModels = JSON.stringify(useWorkflowStore.getState().models);
    renderPage();
    fireEvent.click(screen.getByTestId('recipe-grid-generate'));
    // The seed grid: normalize, then PCA or skip.
    expect(screen.getByTestId('recipe-grid-preview-count')).toHaveTextContent('2 recipes');
    fireEvent.click(screen.getByTestId('recipe-grid-apply'));

    expect(useRecipesPageStore.getState().recipes).toHaveLength(3);
    expect(screen.getByTestId('recipes-grid-note')).toHaveTextContent('Added 2 recipes');
    expect(JSON.stringify(useWorkflowStore.getState().recipes)).toBe(before);
    expect(JSON.stringify(useWorkflowStore.getState().models)).toBe(builderModels);
  });

  it('a template saved on the page is listed by the builder template manager', () => {
    renderPage();
    addStep('step_lag');
    fireEvent.click(screen.getByTestId('toolbar-save-template'));
    fireEvent.change(screen.getByTestId('recipe-save-template-input'), {
      target: { value: 'Page lags' },
    });
    fireEvent.click(screen.getByTestId('recipe-save-template-confirm'));
    expect(screen.getByTestId('recipes-template-counts')).toHaveTextContent('1 recipe templates');
    cleanup();

    // The workflow builder mounts the same studio on the app store.
    render(
      <MemoryRouter>
        <RecipeStudio />
      </MemoryRouter>,
    );
    fireEvent.click(screen.getByTestId('recipe-load-template'));
    const items = screen.getAllByTestId('recipe-load-template-item');
    expect(items.map((el) => el.textContent)).toEqual([expect.stringContaining('Page lags')]);
  });

  it('a template saved in the builder is listed on the page', () => {
    saveRecipeTemplate('Builder template', {
      id: 'r',
      name: 'R',
      formula: 'y ~ .',
      steps: [],
    });
    renderPage();
    fireEvent.click(screen.getByTestId('recipe-load-template'));
    expect(screen.getByTestId('recipe-load-template-item')).toHaveTextContent('Builder template');
  });

  it('exports the saved templates and imports them back unchanged', async () => {
    renderPage();
    addStep('step_lag');
    addStep('step_rolling');
    const saved = saveRecipeTemplate('Lags and windows', useRecipesPageStore.getState().recipes[0]);

    const templates = within(screen.getByRole('region', { name: 'Templates' }));
    fireEvent.click(templates.getByTestId('templates-export'));
    expect(transferResult()).toHaveTextContent('Exported 1 template.');
    expect(exported).toHaveLength(1);
    const text = await readBlob(exported[0]);
    const file = JSON.parse(text);
    expect(file.format).toBe('py-tidymodels-templates');
    expect(file.version).toBe(1);
    // Only the user's template: no curated preset is written.
    expect(file.templates.map((t: { type: string; name: string }) => [t.type, t.name])).toEqual([
      ['recipe', 'Lags and windows'],
    ]);

    // Another browser: nothing saved yet.
    localStorage.removeItem(TEMPLATES_KEY);
    expect(getSavedRecipeTemplates()).toHaveLength(0);

    importFile(text);
    await waitFor(() => expect(transferResult()).toHaveTextContent('Imported 1 template.'));
    const back = getSavedRecipeTemplates();
    expect(back).toHaveLength(1);
    expect(back[0].name).toBe('Lags and windows');
    expect(back[0].formula).toBe(saved.formula);
    expect(back[0].steps).toEqual(saved.steps);
    expect(screen.getByTestId('recipes-template-counts')).toHaveTextContent('1 recipe templates');
  });

  it('refuses a malformed file with the reason and imports nothing', async () => {
    saveRecipeTemplate('Keep me', { id: 'r', name: 'R', formula: 'y ~ .', steps: [] });
    const stored = localStorage.getItem(TEMPLATES_KEY);
    renderPage();

    importFile('{ not json');
    await waitFor(() =>
      expect(transferResult()).toHaveTextContent('This file was not imported. It is not valid JSON.'),
    );

    importFile(JSON.stringify({ recipes: [], models: [] }));
    await waitFor(() =>
      expect(transferResult()).toHaveTextContent('It is not a py-tidymodels templates file'),
    );

    importFile(
      JSON.stringify({
        format: 'py-tidymodels-templates',
        version: 1,
        templates: [
          { type: 'recipe', name: 'Good', formula: 'y ~ .', steps: [] },
          { type: 'recipe', name: 'Bad', formula: 'y ~ .', steps: [{ type: 'alert(1)' }] },
        ],
      }),
    );
    await waitFor(() =>
      expect(transferResult()).toHaveTextContent(
        'This file was not imported. Template 2 ("Bad"), step 1: "alert(1)" is not a recipe step name.',
      ),
    );

    // One bad entry refuses the whole file: the good one is not imported either.
    expect(localStorage.getItem(TEMPLATES_KEY)).toBe(stored);
  });

  it('keeps both templates on a name clash and says how many were imported', async () => {
    saveRecipeTemplate('Baseline', { id: 'r', name: 'R', formula: 'y ~ .', steps: [] });
    renderPage();

    importFile(
      JSON.stringify({
        format: 'py-tidymodels-templates',
        version: 1,
        templates: [
          { type: 'recipe', name: 'Baseline', formula: 'y ~ x', steps: [] },
          { type: 'recipe', name: 'Other', formula: 'y ~ x', steps: [] },
        ],
      }),
    );
    await waitFor(() => expect(transferResult()).toHaveTextContent('Imported 2 templates.'));
    expect(transferResult()).toHaveTextContent('1 has a name already in use');
    expect(getSavedRecipeTemplates().map((t) => t.name)).toEqual([
      'Baseline',
      'Baseline (imported)',
      'Other',
    ]);
    // The saved one is untouched.
    expect(getSavedRecipeTemplates()[0].formula).toBe('y ~ .');
  });
});
