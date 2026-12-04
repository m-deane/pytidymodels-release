/**
 * Formula Grid large-size guardrail regression.
 *
 * FormulaGridBuilder (the formula-grid twin of RecipeGridBuilder) had NO
 * guardrail at all: `handleGenerateFormulas` posted straight to the backend
 * regardless of how large the positional cross-product was, with only a
 * passive "Will generate N formulas" badge and no warning or acknowledgement
 * gate. Likewise FormulaGridPreview (the model-selection screen) only showed
 * an informational `totalWorkflows > 50` banner with no Apply gate.
 *
 * Both now reuse the same `evaluateGridSizeGuard` guard RecipeGridBuilder /
 * RecipeGridPreview already used, via a generalised (item-count-based, not
 * recipe-stage-based) helper.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { FormulaGridBuilder } from '../FormulaGridBuilder';
import { FormulaGridPreview } from '../FormulaGridPreview';
import { WORKFLOW_TOTAL_WARN_THRESHOLD, RECIPE_GRID_WARN_THRESHOLD } from '../recipeGridExpand';
import { useWorkflowStore } from '../../../store/workflowStore';

// ~105 sequential clicks, each re-rendering the growing slot list (O(n^2)); passes in
// seconds alone but exceeds the 30s global testTimeout when the suite is under load.
const HEAVY_TEST_TIMEOUT_MS = 120_000;

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

// ============================================================
// FormulaGridBuilder — large-grid gate
// ============================================================

describe('FormulaGridBuilder — large-grid gate', () => {
  // The seed state has 2 slots, each with a single EMPTY group -- canGenerate
  // requires at least one non-empty group anywhere, so every test here first
  // checks 'x1' in both seed slots' default groups. Scoped to the "Position
  // Slots" section specifically: 'x1' ALSO appears as a checkbox in the
  // separate "always included" column picker above it, and checking a column
  // there REMOVES it from the per-slot pickers entirely (columns can't be
  // both always-on and slot-swept) -- so clicking that checkbox by accident
  // makes 'x1' disappear from the slots instead of selecting it there.
  function slotsSection(): HTMLElement {
    return screen.getByText('Position Slots').closest('div')!;
  }

  function selectX1InBothSeedSlots() {
    for (const cb of within(slotsSection()).getAllByRole('checkbox', { name: 'x1' })) {
      fireEvent.click(cb);
    }
  }

  it('the seed (small) grid shows no warning and Generate is enabled', () => {
    render(
      <FormulaGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={() => {}} />,
    );
    selectX1InBothSeedSlots();
    expect(screen.queryByTestId('formula-grid-size-warning')).toBeNull();
    const generate = screen.getByTestId('formula-grid-generate') as HTMLButtonElement;
    expect(generate.disabled).toBe(false);
  });

  it('inflating one slot past the formula-count ceiling surfaces the warning and gates Generate', () => {
    render(
      <FormulaGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={() => {}} />,
    );
    selectX1InBothSeedSlots();

    // Add enough group options to the first slot, and populate each with a
    // variable, to push formulaCount past the ceiling: slot 1 contributes
    // (1 + n) options, slot 2 contributes 2 (1 populated group + includeNone),
    // so (1 + n) x 2 > 200 once n > 99.
    const n = Math.floor(RECIPE_GRID_WARN_THRESHOLD / 2) + 5;
    for (let i = 0; i < n; i++) {
      fireEvent.click(screen.getAllByText('Add group option')[0]);
    }
    for (const cb of within(slotsSection()).getAllByRole('checkbox', { name: 'x1' })) {
      if (!(cb as HTMLInputElement).checked) fireEvent.click(cb);
    }

    const warning = screen.getByTestId('formula-grid-size-warning');
    expect(warning).toBeInTheDocument();
    expect(warning).toHaveTextContent(/formulas/);

    const generate = screen.getByTestId('formula-grid-generate') as HTMLButtonElement;
    expect(generate.disabled).toBe(true);
  }, HEAVY_TEST_TIMEOUT_MS);

  it('acknowledging the warning un-gates Generate (warn-only, not a hard block)', () => {
    render(
      <FormulaGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={() => {}} />,
    );
    selectX1InBothSeedSlots();

    const n = Math.floor(RECIPE_GRID_WARN_THRESHOLD / 2) + 5;
    for (let i = 0; i < n; i++) {
      fireEvent.click(screen.getAllByText('Add group option')[0]);
    }
    for (const cb of within(slotsSection()).getAllByRole('checkbox', { name: 'x1' })) {
      if (!(cb as HTMLInputElement).checked) fireEvent.click(cb);
    }

    const generate = screen.getByTestId('formula-grid-generate') as HTMLButtonElement;
    expect(generate.disabled).toBe(true);

    fireEvent.click(screen.getByTestId('formula-grid-size-ack'));
    expect(generate.disabled).toBe(false);
  }, HEAVY_TEST_TIMEOUT_MS);
});

// ============================================================
// FormulaGridPreview — large-grid gate (the actual model-selection screen)
// ============================================================

describe('FormulaGridPreview — large-grid gate reacts to model selection on THIS screen', () => {
  function manyFormulas(n: number): string[] {
    return Array.from({ length: n }, (_, i) => `y ~ x${i}`);
  }

  it('a small grid with the default model selection shows no warning and Apply is enabled', () => {
    render(
      <FormulaGridPreview
        formulas={manyFormulas(2)}
        target="y"
        onBack={() => {}}
        onApply={() => {}}
      />,
    );
    expect(screen.queryByTestId('formula-grid-preview-size-warning')).toBeNull();
    const apply = screen.getByTestId('formula-grid-apply') as HTMLButtonElement;
    expect(apply.disabled).toBe(false);
  });

  it('a fan-out past the workflow ceiling (default 1 pre-existing model) surfaces the warning and gates Apply', () => {
    // resetWorkflow() seeds exactly ONE default model (model-1, linear_reg/
    // sklearn), so the default selection here is 1 model -- n formulas x 1
    // model > 500.
    const n = WORKFLOW_TOTAL_WARN_THRESHOLD + 1;
    render(
      <FormulaGridPreview
        formulas={manyFormulas(n)}
        target="y"
        onBack={() => {}}
        onApply={() => {}}
      />,
    );

    const warning = screen.getByTestId('formula-grid-preview-size-warning');
    expect(warning).toBeInTheDocument();
    expect(warning).toHaveTextContent(/workflows/);

    const apply = screen.getByTestId('formula-grid-apply') as HTMLButtonElement;
    expect(apply.disabled).toBe(true);
  });

  it('acknowledging the warning un-gates Apply (warn-only, not a hard block)', () => {
    const n = WORKFLOW_TOTAL_WARN_THRESHOLD + 1;
    render(
      <FormulaGridPreview
        formulas={manyFormulas(n)}
        target="y"
        onBack={() => {}}
        onApply={() => {}}
      />,
    );

    const apply = screen.getByTestId('formula-grid-apply') as HTMLButtonElement;
    expect(apply.disabled).toBe(true);

    fireEvent.click(screen.getByTestId('formula-grid-preview-size-ack'));
    expect(apply.disabled).toBe(false);
  });
});
