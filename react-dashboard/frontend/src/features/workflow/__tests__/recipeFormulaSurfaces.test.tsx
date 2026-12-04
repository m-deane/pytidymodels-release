/**
 * ST4 — collapse the formula-authoring surfaces onto a coherent model.
 *
 * The Recipe panel exposes the PredictorPicker as the primary affordance and
 * demotes the raw formula string to a collapsed "Edit formula as code"
 * disclosure (a power-user escape hatch); both write the SAME
 * selectedRecipe.formula via the SAME updateRecipe path (one write path). The
 * wizard's multi-formula builders are reachable directly from the panel:
 * "Formula grid" → modeB, "Advanced formula" → modeC.
 *
 * After the classic RecipeManager was removed these surfaces live in Recipe
 * Studio: the Configure ▾ disclosure (RecipeConfigPanel + FormulaSurfaces) carries the
 * predictor picker + edit-as-code disclosure, and the toolbar carries the
 * modeB/modeC entry points. These tests render RecipeStudio (seeded store),
 * open the Configure disclosure where required, and assert:
 *  1. The textarea is collapsed by default; toggling the disclosure reveals it.
 *  2. PredictorPicker and the textarea both mutate recipes[0].formula through
 *     updateRecipe — one shared single-formula write path.
 *  3. The toolbar buttons open the wizard at modeB / modeC via onOpenWizard.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';
import type { ReactElement } from 'react';
import { RecipeStudio } from '../recipe/RecipeStudio';
import { useWorkflowStore, type RecipeConfig } from '../../../store/workflowStore';
import type { UploadedFile } from '../../../store/workflowStore';

// RecipeStudio is self-contained (its own RecipeStateProvider) and reads no
// router param; the MemoryRouter wrapper is kept harmless for parity with the
// sibling studio tests.
function renderRM(ui: ReactElement) {
  return render(<MemoryRouter initialEntries={['/']}>{ui}</MemoryRouter>);
}

// Open the formula strip's "Configure ▾" disclosure, where the formula-authoring
// surfaces (RecipeConfigPanel + FormulaSurfaces) live.
function openConfigure() {
  const toggle = screen.getByTestId('recipe-configure-toggle');
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle);
}

// RecipeStudio + the wizard children touch the formula API on mount; neither is
// under test here. Stub fetch so the jsdom run is quiet and deterministic.
beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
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
  const recipe: RecipeConfig = {
    id: 'recipe-1',
    name: 'My Recipe',
    formula: 'sales ~ .',
    steps: [],
  };
  useWorkflowStore.getState().setRecipes([recipe]);
}

const formulaOf = () => useWorkflowStore.getState().recipes[0].formula;

describe('ST4 — PredictorPicker primary, textarea = "edit as code"', () => {
  it('the raw formula textarea is collapsed by default behind the disclosure', () => {
    renderRM(<RecipeStudio />);
    openConfigure();
    // The disclosure trigger is present...
    expect(screen.getByRole('button', { name: /Edit formula as code/i })).toBeInTheDocument();
    // ...but the raw formula <input> is NOT mounted until expanded.
    expect(screen.queryByLabelText('Model formula')).not.toBeInTheDocument();
    // The PredictorPicker (primary affordance) IS shown.
    expect(screen.getByText(/Predictors:/)).toBeInTheDocument();
  });

  it('expanding the disclosure reveals the raw textarea', () => {
    renderRM(<RecipeStudio />);
    openConfigure();
    fireEvent.click(screen.getByRole('button', { name: /Edit formula as code/i }));
    expect(screen.getByLabelText('Model formula')).toBeInTheDocument();
  });
});

describe('ST4 — one shared single-formula write path (updateRecipe)', () => {
  it('PredictorPicker toggles write recipes[0].formula', () => {
    renderRM(<RecipeStudio />);
    openConfigure();
    // Seed formula is "sales ~ ." (all predictors). Un-tick x2 → narrows to x1.
    const x2 = screen.getByRole('checkbox', { name: /x2/i });
    fireEvent.click(x2);
    const after = formulaOf();
    expect(after.startsWith('sales ~ ')).toBe(true);
    expect(after).toContain('x1');
    expect(after).not.toContain('x2');
  });

  it('the raw textarea writes the SAME recipes[0].formula via updateRecipe', () => {
    renderRM(<RecipeStudio />);
    openConfigure();
    fireEvent.click(screen.getByRole('button', { name: /Edit formula as code/i }));
    const input = screen.getByLabelText('Model formula');
    fireEvent.change(input, { target: { value: 'sales ~ x1 + x2 + x1:x2' } });
    expect(formulaOf()).toBe('sales ~ x1 + x2 + x1:x2');
  });

  it('a picker edit is reflected in the textarea value (single source of truth)', () => {
    renderRM(<RecipeStudio />);
    openConfigure();
    // Edit via the picker first...
    fireEvent.click(screen.getByRole('checkbox', { name: /x2/i }));
    const viaPicker = formulaOf();
    // ...then open the code view: it shows the exact same formula the picker wrote.
    fireEvent.click(screen.getByRole('button', { name: /Edit formula as code/i }));
    expect(screen.getByLabelText('Model formula')).toHaveValue(viaPicker);
  });
});

describe('ST4 — Recipe-panel entry points open the wizard at modeB / modeC', () => {
  it('"Formula grid" opens the wizard at modeB', () => {
    const onOpenWizard = vi.fn();
    renderRM(<RecipeStudio onOpenWizard={onOpenWizard} />);
    fireEvent.click(screen.getByRole('button', { name: /^Formula grid$/i }));
    expect(onOpenWizard).toHaveBeenCalledTimes(1);
    expect(onOpenWizard).toHaveBeenCalledWith('modeB');
  });

  it('"Advanced formula" opens the wizard at modeC', () => {
    const onOpenWizard = vi.fn();
    renderRM(<RecipeStudio onOpenWizard={onOpenWizard} />);
    fireEvent.click(screen.getByRole('button', { name: /Advanced formula/i }));
    expect(onOpenWizard).toHaveBeenCalledTimes(1);
    expect(onOpenWizard).toHaveBeenCalledWith('modeC');
  });

  it('the entry points are absent when no onOpenWizard is wired (standalone render)', () => {
    renderRM(<RecipeStudio />);
    expect(screen.queryByRole('button', { name: /^Formula grid$/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Advanced formula/i })).not.toBeInTheDocument();
  });
});
