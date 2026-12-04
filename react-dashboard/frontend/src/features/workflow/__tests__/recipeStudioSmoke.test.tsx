/**
 * Recipe Studio — smoke guard (Ledger redesign, 2026-08).
 *
 * RecipeStudio is the sole recipe builder (the classic RecipeManager has been
 * removed). These tests pin the SINGLE-SURFACE studio contract:
 *
 *  1. The STUDIO renders; the classic-only "Add Step" affordance is absent.
 *  2. The canvas shows the seeded step; the Step Library is NOT permanently
 *     mounted — it is a palette behind the toolbar's "+ Add step" button; there
 *     are no inner Pipeline / Inspector / Code tabs.
 *  3. Selecting a step (the card gear) opens its editor in the Inspector DRAWER
 *     beside the canvas — the list stays mounted; ✕ closes the drawer.
 *  4. The palette opens from the button / an external `paletteRequest`, closes
 *     on Escape / outside click / ✕, and STAYS open across an insert.
 *  5. The formula strip mirrors recipes[0].formula; Configure ▾ reveals the
 *     RecipeConfigPanel inline.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';
import type { ReactElement } from 'react';
import { RecipeStudio } from '../recipe/RecipeStudio';
import { summariseFormula } from '../recipe/formulaSummary';
import { openConfigure, openStepLibrary } from './_studioHelpers';
import {
  useWorkflowStore,
  type RecipeConfig,
  type StepConfig,
  type UploadedFile,
} from '../../../store/workflowStore';

// RecipeStudio is self-contained (its own RecipeStateProvider) and reads no
// router param; the MemoryRouter wrapper is kept harmless for parity with the
// sibling studio tests.
function renderStudio(ui: ReactElement = <RecipeStudio />) {
  return render(<MemoryRouter initialEntries={['/']}>{ui}</MemoryRouter>);
}

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
  // LiveCodePreview scrolls the active section into view on mount; jsdom has no
  // scrollIntoView. Stub it so the #9 code-ledger path mounts cleanly.
  Element.prototype.scrollIntoView = vi.fn();
  useWorkflowStore.getState().resetWorkflow();
  seedDataAndRecipe();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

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
  // A single leak-sensitive step so the canvas renders a card + stage band and
  // the Inspector has params to edit.
  const step: StepConfig = {
    id: 'step-1',
    type: 'step_normalize',
    name: 'Normalize',
    category: 'Normalization',
    columns: 'all_numeric_predictors',
    params: {},
    enabled: true,
  };
  const recipe: RecipeConfig = {
    id: 'recipe-1',
    name: 'My Recipe',
    formula: 'sales ~ .',
    steps: [step],
  };
  useWorkflowStore.getState().setRecipes([recipe]);
}

describe('Recipe Studio — single-surface smoke', () => {
  it('renders the STUDIO (no classic "Add Step" affordance)', () => {
    renderStudio();
    expect(screen.getByTestId('recipe-studio')).toBeInTheDocument();
    // "Add Step" was a classic-only affordance — absent in the studio.
    expect(screen.queryByText('Add Step')).not.toBeInTheDocument();
  });

  it('renders the canvas with the seeded step and NO inner tabs or mounted Library', () => {
    renderStudio();
    expect(screen.getByTestId('recipe-studio')).toBeInTheDocument();
    expect(screen.getByTestId('recipe-studio-canvas')).toBeInTheDocument();
    expect(screen.getByTestId('recipe-step-card')).toBeInTheDocument();
    expect(screen.getAllByTestId('pipeline-stage-band').length).toBeGreaterThan(0);
    // The Library is a palette now — not mounted until "+ Add step".
    expect(screen.queryByText('Step Library')).not.toBeInTheDocument();
    expect(screen.queryByRole('dialog', { name: 'Step library' })).not.toBeInTheDocument();
    // No inner work-panel tabs.
    expect(screen.queryByRole('tablist', { name: 'Recipe work panel' })).not.toBeInTheDocument();
    expect(screen.queryByTestId('recipe-tab-pipeline')).not.toBeInTheDocument();
    expect(screen.queryByTestId('recipe-tab-inspector')).not.toBeInTheDocument();
    expect(screen.queryByTestId('recipe-tab-code')).not.toBeInTheDocument();
    expect(screen.queryByTestId('recipe-studio-code')).not.toBeInTheDocument();
    // Nothing selected → no Inspector drawer, no step editor.
    expect(screen.queryByTestId('recipe-inspector-drawer')).not.toBeInTheDocument();
    expect(screen.queryByTestId('step-editor')).not.toBeInTheDocument();
  });

  it('the toolbar exposes a recipe switcher + Add recipe + Add step', () => {
    renderStudio();
    expect(screen.getByTestId('recipe-switcher')).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: /My Recipe/ })).toBeInTheDocument();
    expect(screen.getByTestId('recipe-add')).toBeInTheDocument();
    const addStep = screen.getByTestId('toolbar-add-step');
    expect(addStep).toHaveAttribute('aria-haspopup', 'dialog');
    expect(addStep).toHaveAttribute('aria-expanded', 'false');
  });

  it('selecting a step opens its editor in the Inspector drawer (list stays mounted); ✕ closes it', async () => {
    renderStudio();
    expect(screen.getByTestId('recipe-step-card')).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Open settings for Normalize'));
    const drawer = screen.getByTestId('recipe-inspector-drawer');
    expect(drawer).toBeInTheDocument();
    expect(screen.getByTestId('step-editor')).toBeInTheDocument();
    expect(screen.queryByTestId('recipe-studio-inspector-empty')).not.toBeInTheDocument();
    // The pipeline list did not get replaced — the card is still there.
    expect(screen.getByTestId('recipe-step-card')).toBeInTheDocument();
    // ✕ clears the selection and collapses the drawer.
    fireEvent.click(screen.getByLabelText('Close inspector'));
    // H-P0-8: in a narrow studio (jsdom measures 0px) the inspector is a Modal
    // sheet, which leaves after its exit animation rather than synchronously.
    await waitFor(() => expect(screen.queryByTestId('recipe-inspector-drawer')).not.toBeInTheDocument());
    expect(screen.queryByTestId('step-editor')).not.toBeInTheDocument();
    expect(screen.getByTestId('recipe-step-card')).toBeInTheDocument();
  });
});

describe('Recipe Studio — Step Library palette', () => {
  it('"+ Add step" opens the palette (focus → search), the button toggles it closed', () => {
    renderStudio();
    const trigger = screen.getByTestId('toolbar-add-step');
    fireEvent.click(trigger);
    const dialog = screen.getByRole('dialog', { name: 'Step library' });
    expect(dialog).toHaveAttribute('aria-modal', 'false');
    expect(trigger).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText('Step Library')).toBeInTheDocument();
    const search = screen.getByRole('textbox', { name: /search preprocessing steps/i });
    expect(search).toHaveFocus();
    fireEvent.click(trigger);
    expect(screen.queryByRole('dialog', { name: 'Step library' })).not.toBeInTheDocument();
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
  });

  it('Escape closes the palette (but first clears a typed query)', () => {
    renderStudio();
    openStepLibrary();
    const search = screen.getByRole('textbox', { name: /search preprocessing steps/i });
    fireEvent.change(search, { target: { value: 'lag' } });
    // Escape in a non-empty search box clears it — the palette stays open.
    fireEvent.keyDown(search, { key: 'Escape' });
    expect(screen.getByRole('dialog', { name: 'Step library' })).toBeInTheDocument();
    // Escape again (empty box) closes the palette.
    fireEvent.keyDown(document.body, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: 'Step library' })).not.toBeInTheDocument();
  });

  it('an outside pointer-down leaves the palette open; ✕ and the Add step toggle close it', () => {
    renderStudio();
    openStepLibrary();
    // A press on the pipeline acts on the pipeline; it does not dismiss the library.
    fireEvent.pointerDown(screen.getByTestId('recipe-studio-canvas'));
    fireEvent.pointerDown(document.body);
    expect(screen.getByRole('dialog', { name: 'Step library' })).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Close step library'));
    expect(screen.queryByRole('dialog', { name: 'Step library' })).not.toBeInTheDocument();
    openStepLibrary();
    fireEvent.click(screen.getByTestId('toolbar-add-step'));
    expect(screen.queryByRole('dialog', { name: 'Step library' })).not.toBeInTheDocument();
  });

  it('inserting a step keeps the palette OPEN and confirms the insert inline', () => {
    renderStudio();
    openStepLibrary();
    const before = useWorkflowStore.getState().recipes[0].steps.length;
    fireEvent.click(screen.getAllByRole('button', { name: /^Add Normalize \(Z-Score\) step/i })[0]);
    expect(useWorkflowStore.getState().recipes[0].steps.length).toBe(before + 1);
    expect(screen.getByRole('dialog', { name: 'Step library' })).toBeInTheDocument();
    expect(screen.getByTestId('step-library-palette-status')).toHaveTextContent(/Added Normalize \(Z-Score\)/);
  });

  it('an external paletteRequest opens the palette', () => {
    const { rerender } = renderStudio(<RecipeStudio paletteRequest={0} />);
    expect(screen.queryByRole('dialog', { name: 'Step library' })).not.toBeInTheDocument();
    rerender(
      <MemoryRouter initialEntries={['/']}>
        <RecipeStudio paletteRequest={1} />
      </MemoryRouter>,
    );
    expect(screen.getByRole('dialog', { name: 'Step library' })).toBeInTheDocument();
  });
});

describe('Recipe Studio — formula strip + Configure ▾', () => {
  it('the strip mirrors recipes[0].formula and Configure reveals the config panel', () => {
    renderStudio();
    expect(screen.getByTestId('recipe-formula-summary')).toHaveTextContent('sales ~ .');
    const toggle = screen.getByTestId('recipe-configure-toggle');
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByLabelText('Model formula')).not.toBeInTheDocument();
    openConfigure();
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText('Recipe Configuration')).toBeInTheDocument();
  });

  it('summariseFormula keeps two terms verbatim and counts the rest', () => {
    expect(summariseFormula('y ~ a + b')).toBe('y ~ a + b');
    expect(summariseFormula('y ~ a + b + c')).toBe('y ~ a + b + c');
    expect(summariseFormula('y ~ a + b + c + d')).toBe('y ~ a + b + 2 more');
    expect(summariseFormula('y ~ I(a + b) + c + d + e')).toBe('y ~ I(a + b) + c + 2 more');
    expect(summariseFormula('y ~ .')).toBe('y ~ .');
    expect(summariseFormula('')).toBe('');
  });
});
