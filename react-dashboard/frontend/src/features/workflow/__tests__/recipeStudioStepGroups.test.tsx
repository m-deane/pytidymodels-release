/**
 * Recipe Studio — Library facet removal · step-group flow · toolbar surfacing.
 *
 * Three behaviours that landed alongside the institutional Recipe Studio
 * redesign, pinned here so a regression in any one of them fails loudly:
 *
 *  1. FACET REMOVAL. The Library's old `All / For your data / Leak-safe` facet
 *     control is GONE from the studio. What stays is the category index (the
 *     scannable rail / scroll sections) and the search box — i.e. the browser
 *     lost a *filter mode*, not its structure.
 *
 *  2. STEP-GROUP FLOW (end-to-end through the real UI). Multi-select steps in
 *     the PipelineCanvas → "Save as step group" persists a {type:'step-group'}
 *     entry via the unified template store → the toolbar's "Insert step group"
 *     menu lists it and inserting APPENDS those steps (with FRESH ids) into the
 *     active recipe. Uses the redesign's data-testids: step-multiselect,
 *     step-group-save, toolbar-insert-stepgroup.
 *
 *  3. TOOLBAR SURFACING. The three new toolbar controls — toolbar-advanced-formula,
 *     toolbar-save-template, toolbar-insert-stepgroup — render in Recipe Studio.
 *
 * Like the sibling studio tests these render RecipeStudio (the sole recipe
 * builder) so the assertions exercise the real wired shell, not an isolated
 * zone. localStorage is cleared per test so saved step-groups never leak
 * between cases.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';
import type { ReactElement } from 'react';
import { RecipeStudio } from '../recipe/RecipeStudio';
import { openStepLibrary } from './_studioHelpers';
import {
  useWorkflowStore,
  type RecipeConfig,
  type StepConfig,
  type UploadedFile,
} from '../../../store/workflowStore';
import { getSavedStepGroupTemplates, readUnifiedTemplates } from '../templateStore';

function renderStudio(ui: ReactElement = <RecipeStudio />) {
  return render(<MemoryRouter initialEntries={['/']}>{ui}</MemoryRouter>);
}

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
  // LiveCodePreview / scroll-spy touch scrollIntoView on mount; jsdom lacks it.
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

/**
 * Seed a dataset + a recipe with THREE steps so multi-select (and a contiguous
 * range) is exercisable, and the canvas/inspector have real content.
 */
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
  useWorkflowStore.getState().setDataConfig({
    selectedFileId: 'file-1',
    outcomeColumn: 'sales',
  });
  const steps: StepConfig[] = [
    {
      id: 'step-1',
      type: 'step_normalize',
      name: 'Normalize',
      category: 'Normalization',
      columns: 'all_numeric_predictors',
      params: {},
      enabled: true,
    },
    {
      id: 'step-2',
      type: 'step_log',
      name: 'Log Transform',
      category: 'Normalization',
      columns: 'all_numeric_predictors',
      params: {},
      enabled: true,
    },
    {
      id: 'step-3',
      type: 'step_lag',
      name: 'Lag',
      category: 'Time Series',
      columns: ['x1'],
      params: { lags: [1, 7] },
      enabled: true,
    },
  ];
  const recipe: RecipeConfig = {
    id: 'recipe-1',
    name: 'My Recipe',
    formula: 'sales ~ .',
    steps,
  };
  useWorkflowStore.getState().setRecipes([recipe]);
}

const liveSteps = (): StepConfig[] => useWorkflowStore.getState().recipes[0].steps;

// ---------------------------------------------------------------------------
// 1. FACET REMOVAL
// ---------------------------------------------------------------------------
describe('Recipe Studio Library — facet control removed, structure kept', () => {
  it('the All / For your data / Leak-safe facet control is GONE from the Library', () => {
    renderStudio();
    openStepLibrary();
    // The Library (now the "+ Add step" palette) is mounted...
    expect(screen.getByText('Step Library')).toBeInTheDocument();
    // ...but none of the facet affordances are present anywhere in the studio.
    expect(screen.queryByRole('radiogroup')).not.toBeInTheDocument();
    // The three facet labels are gone (these were the segmented control options).
    expect(screen.queryByRole('radio', { name: /^All$/i })).not.toBeInTheDocument();
    expect(screen.queryByText('For your data')).not.toBeInTheDocument();
    expect(screen.queryByText('Leak-safe')).not.toBeInTheDocument();
  });

  it('the category index and the search box still render', () => {
    renderStudio();
    openStepLibrary();
    // Search box survives (the Library's primary filter affordance).
    expect(
      screen.getByRole('textbox', { name: /search preprocessing steps/i }),
    ).toBeInTheDocument();
    // The category index (a "Jump to step category" nav) survives, listing
    // categories. Both the rail (md+) and the chip strip (< md) carry this label;
    // assert at least one and that it contains real category entries.
    const navs = screen.getAllByRole('navigation', { name: /jump to step category/i });
    expect(navs.length).toBeGreaterThan(0);
    // A representative category is reachable as a jump target inside the index.
    const jumpButtons = within(navs[0]).getAllByRole('button', { name: /Normalization/i });
    expect(jumpButtons.length).toBeGreaterThan(0);
    // And the catalog sections themselves still render category headers.
    expect(screen.getAllByText('Time Series').length).toBeGreaterThan(0);
  });

  it('the search box still filters the catalog in place (structure intact)', () => {
    renderStudio();
    openStepLibrary();
    const search = screen.getByRole('textbox', { name: /search preprocessing steps/i });
    fireEvent.change(search, { target: { value: 'zzzznomatch' } });
    // The Library's own empty state appears — the search filter is still wired,
    // it just lost the facet *modes*, not the query box.
    expect(screen.getByText(/No steps found matching/i)).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// 2. STEP-GROUP FLOW (multi-select → save → insert)
// ---------------------------------------------------------------------------
describe('Recipe Studio — multi-select → save step group → insert', () => {
  it('multi-selecting + "Save as step group" persists a {type:"step-group"} entry', () => {
    renderStudio();

    // Select the first two steps via their multi-select checkboxes.
    const checks = screen.getAllByTestId('step-multiselect');
    expect(checks.length).toBe(3);
    fireEvent.click(checks[0]);
    fireEvent.click(checks[1]);

    // The "Save as step group" action surfaces only while a selection exists.
    const promptSpy = vi.spyOn(window, 'prompt').mockReturnValue('Scale pair');
    fireEvent.click(screen.getByTestId('step-group-save'));
    expect(promptSpy).toHaveBeenCalledTimes(1);

    // A tagged step-group entry is now persisted under the unified store.
    const groups = getSavedStepGroupTemplates();
    expect(groups).toHaveLength(1);
    expect(groups[0].name).toBe('Scale pair');
    expect(groups[0].steps.map((s) => s.type)).toEqual(['step_normalize', 'step_log']);
    // And it is genuinely tagged 'step-group' in the raw unified list.
    expect(
      readUnifiedTemplates().some((t) => t.type === 'step-group' && t.name === 'Scale pair'),
    ).toBe(true);
  });

  it('an empty prompt cancels the save (no group persisted)', () => {
    renderStudio();
    const checks = screen.getAllByTestId('step-multiselect');
    fireEvent.click(checks[0]);
    vi.spyOn(window, 'prompt').mockReturnValue('   '); // whitespace → trimmed empty
    fireEvent.click(screen.getByTestId('step-group-save'));
    expect(getSavedStepGroupTemplates()).toHaveLength(0);
  });

  it('"Insert step group" appends the saved steps (fresh ids) into the active recipe', () => {
    renderStudio();

    // --- Save a 2-step group ---
    const checks = screen.getAllByTestId('step-multiselect');
    fireEvent.click(checks[0]); // step_normalize
    fireEvent.click(checks[1]); // step_log
    vi.spyOn(window, 'prompt').mockReturnValue('Scale pair');
    fireEvent.click(screen.getByTestId('step-group-save'));

    const beforeIds = liveSteps().map((s) => s.id);
    expect(beforeIds).toHaveLength(3);

    // --- Open the toolbar "Insert step group" menu (reads groups lazily on open) ---
    fireEvent.click(screen.getByTestId('toolbar-insert-stepgroup'));
    const menu = screen.getByTestId('toolbar-insert-stepgroup-menu');
    const groupItem = within(menu).getByRole('menuitem', { name: /Scale pair/i });
    fireEvent.click(groupItem);

    // The two grouped steps were APPENDED → 5 steps total, in order.
    const after = liveSteps();
    expect(after).toHaveLength(5);
    expect(after.map((s) => s.type)).toEqual([
      'step_normalize',
      'step_log',
      'step_lag',
      'step_normalize', // appended group, in saved order
      'step_log',
    ]);

    // The appended steps carry FRESH ids — none collide with the pre-insert ids.
    const afterIds = after.map((s) => s.id);
    expect(new Set(afterIds).size).toBe(afterIds.length); // all ids unique
    const appendedIds = afterIds.slice(3);
    for (const id of appendedIds) {
      expect(beforeIds).not.toContain(id);
    }
  });

  it('the insert menu shows guidance copy when no step groups are saved yet', () => {
    renderStudio();
    fireEvent.click(screen.getByTestId('toolbar-insert-stepgroup'));
    const menu = screen.getByTestId('toolbar-insert-stepgroup-menu');
    expect(within(menu).getByText(/No saved step groups yet/i)).toBeInTheDocument();
    // No menuitems (no groups to insert).
    expect(within(menu).queryAllByRole('menuitem')).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 3. TOOLBAR SURFACING
// ---------------------------------------------------------------------------
describe('Recipe Studio — toolbar controls render', () => {
  it('renders Save as template + Insert step group regardless of wizard wiring', () => {
    renderStudio(<RecipeStudio />); // no onOpenWizard
    expect(screen.getByTestId('toolbar-save-template')).toBeInTheDocument();
    expect(screen.getByTestId('toolbar-insert-stepgroup')).toBeInTheDocument();
  });

  it('renders Advanced formula only when a wizard handler is wired', () => {
    // Standalone (no onOpenWizard): the formula entry points are gated off.
    renderStudio(<RecipeStudio />);
    expect(screen.queryByTestId('toolbar-advanced-formula')).not.toBeInTheDocument();
    cleanup();

    // Wired: all three new controls render together.
    renderStudio(<RecipeStudio onOpenWizard={vi.fn()} />);
    expect(screen.getByTestId('toolbar-advanced-formula')).toBeInTheDocument();
    expect(screen.getByTestId('toolbar-save-template')).toBeInTheDocument();
    expect(screen.getByTestId('toolbar-insert-stepgroup')).toBeInTheDocument();
  });

  it('"Advanced formula" opens the wizard at modeC', () => {
    const onOpenWizard = vi.fn();
    renderStudio(<RecipeStudio onOpenWizard={onOpenWizard} />);
    fireEvent.click(screen.getByTestId('toolbar-advanced-formula'));
    expect(onOpenWizard).toHaveBeenCalledTimes(1);
    expect(onOpenWizard).toHaveBeenCalledWith('modeC');
  });

  it('"Save as template" persists the active recipe as a {type:"recipe"} template', () => {
    renderStudio();
    // The redesigned save flow uses an inline name-input popover (no
    // window.prompt): click the toolbar button → fill the name → confirm.
    fireEvent.click(screen.getByTestId('toolbar-save-template'));
    const input = screen.getByTestId('recipe-save-template-input') as HTMLInputElement;
    fireEvent.change(input, { target: { value: 'Saved Recipe' } });
    fireEvent.click(screen.getByTestId('recipe-save-template-confirm'));
    expect(
      readUnifiedTemplates().some((t) => t.type === 'recipe' && t.name === 'Saved Recipe'),
    ).toBe(true);
  });
});
