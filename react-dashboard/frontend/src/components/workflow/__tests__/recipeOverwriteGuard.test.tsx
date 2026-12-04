/**
 * QW3 — confirm-before-overwrite on the wizard formula-apply paths.
 *
 * The "Setup with AI" wizard's apply handlers (modeA Replace, modeB Formula
 * Grid, modeC Advanced Formula) call setRecipes(...) and REPLACE the entire
 * recipes array. A user who built a step pipeline in RecipeManager and then
 * opened the wizard "to adjust the formula" used to lose every step silently.
 *
 * These tests assert:
 *  1. confirmRecipeOverwrite / hasUserBuiltRecipes detect "user-built" correctly
 *     (any recipe with steps, or more than the single seed recipe) and skip the
 *     prompt for an empty / seed-only recipe set.
 *  2. modeB (FormulaGridPreview.handleApply) prompts before replacing a
 *     step-bearing recipe set; declining aborts the mutation; a seed-only set
 *     applies silently (no prompt).
 *  3. modeA (AIResultsPreview.handleApply, Replace mode) prompts before
 *     replacing a step-bearing recipe set; declining aborts the mutation.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { useWorkflowStore, type RecipeConfig, type StepConfig } from '../../../store/workflowStore';
import {
  hasUserBuiltRecipes,
  confirmRecipeOverwrite,
  FormulaGridPreview,
} from '../FormulaGridPreview';
import { AIResultsPreview } from '../AIResultsPreview';
import type { WizardGenerateResponse } from '../../../api/wizard';

function makeStep(): StepConfig {
  return {
    id: crypto.randomUUID(),
    type: 'step_normalize',
    name: 'step_normalize',
    category: 'normalization',
    columns: 'all_numeric_predictors',
    params: {},
    enabled: true,
  };
}

function seedRecipe(): RecipeConfig {
  return { id: 'recipe-1', name: 'Basic Recipe', formula: 'outcome ~ .', steps: [] };
}

function recipeWithSteps(): RecipeConfig {
  return { id: 'recipe-1', name: 'My Recipe', formula: 'y ~ .', steps: [makeStep()] };
}

const AI_RESULT: WizardGenerateResponse = {
  total: 1,
  modeling_goal: 'prediction',
  workflows: [
    {
      name: 'Generated WF',
      description: 'A generated workflow',
      model: { type: 'linear_reg', engine: 'sklearn' },
      recipe_steps: [],
      excluded_vars: [],
    },
  ],
};

let confirmSpy: ReturnType<typeof vi.spyOn>;

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
  confirmSpy = vi.spyOn(window, 'confirm');
});

afterEach(() => {
  confirmSpy.mockRestore();
});

describe('QW3 — hasUserBuiltRecipes / confirmRecipeOverwrite', () => {
  it('a single seed recipe (0 steps) is NOT user-built', () => {
    expect(hasUserBuiltRecipes([seedRecipe()])).toBe(false);
  });

  it('a recipe carrying steps IS user-built', () => {
    expect(hasUserBuiltRecipes([recipeWithSteps()])).toBe(true);
  });

  it('more than one recipe IS user-built (even if all empty)', () => {
    expect(hasUserBuiltRecipes([seedRecipe(), { ...seedRecipe(), id: 'recipe-2' }])).toBe(true);
  });

  it('an empty recipes array is NOT user-built', () => {
    expect(hasUserBuiltRecipes([])).toBe(false);
  });

  it('confirmRecipeOverwrite skips the prompt for seed-only (returns true, no confirm)', () => {
    confirmSpy.mockReturnValue(false);
    expect(confirmRecipeOverwrite([seedRecipe()])).toBe(true);
    expect(confirmSpy).not.toHaveBeenCalled();
  });

  it('confirmRecipeOverwrite prompts for step-bearing recipes and returns the user choice', () => {
    confirmSpy.mockReturnValue(false);
    expect(confirmRecipeOverwrite([recipeWithSteps()])).toBe(false);
    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(String(confirmSpy.mock.calls[0][0]).toLowerCase()).toContain('replace');
    expect(String(confirmSpy.mock.calls[0][0]).toLowerCase()).toContain('step');
  });
});

describe('QW3 — modeB FormulaGridPreview replace guard', () => {
  it('prompts and ABORTS (no mutation) when declining over a step-bearing recipe set', () => {
    useWorkflowStore.getState().setRecipes([recipeWithSteps()]);
    confirmSpy.mockReturnValue(false);
    const onApply = vi.fn();

    render(
      <FormulaGridPreview
        formulas={['y ~ x1', 'y ~ x2']}
        target="y"
        onBack={() => {}}
        onApply={onApply}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: /Apply Grid/i }));

    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(onApply).not.toHaveBeenCalled();
    // The user-built recipe survives — its step is intact, nothing replaced.
    const after = useWorkflowStore.getState().recipes;
    expect(after).toHaveLength(1);
    expect(after[0].steps).toHaveLength(1);
    expect(after[0].formula).toBe('y ~ .');
  });

  it('applies on confirm — replaces with one recipe per formula', () => {
    useWorkflowStore.getState().setRecipes([recipeWithSteps()]);
    confirmSpy.mockReturnValue(true);
    const onApply = vi.fn();

    render(
      <FormulaGridPreview
        formulas={['y ~ x1', 'y ~ x2']}
        target="y"
        onBack={() => {}}
        onApply={onApply}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: /Apply Grid/i }));

    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(onApply).toHaveBeenCalledTimes(1);
    const after = useWorkflowStore.getState().recipes;
    expect(after).toHaveLength(2); // one per generated formula
    expect(after.map((r) => r.formula)).toEqual(['y ~ x1', 'y ~ x2']);
  });

  it('applies SILENTLY (no prompt) over a seed-only recipe set', () => {
    // resetWorkflow seeds exactly one empty recipe — leave it as-is.
    expect(useWorkflowStore.getState().recipes).toHaveLength(1);
    expect(useWorkflowStore.getState().recipes[0].steps).toHaveLength(0);
    const onApply = vi.fn();

    render(
      <FormulaGridPreview
        formulas={['y ~ x1']}
        target="y"
        onBack={() => {}}
        onApply={onApply}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: /Apply Grid/i }));

    expect(confirmSpy).not.toHaveBeenCalled();
    expect(onApply).toHaveBeenCalledTimes(1);
    expect(useWorkflowStore.getState().recipes.map((r) => r.formula)).toEqual(['y ~ x1']);
  });
});

describe('QW3 — modeA AIResultsPreview replace guard', () => {
  it('prompts and ABORTS (no mutation) when declining a Replace over a step-bearing recipe set', () => {
    useWorkflowStore.getState().setRecipes([recipeWithSteps()]);
    confirmSpy.mockReturnValue(false);
    const onApply = vi.fn();

    render(<AIResultsPreview result={AI_RESULT} onApply={onApply} onBack={() => {}} />);

    // Default applyMode is 'replace'; click Apply & Run.
    fireEvent.click(screen.getByRole('button', { name: /Apply & Run/i }));

    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(onApply).not.toHaveBeenCalled();
    const after = useWorkflowStore.getState().recipes;
    expect(after).toHaveLength(1);
    expect(after[0].steps).toHaveLength(1);
  });

  it('applies SILENTLY (no prompt) over a seed-only recipe set with no models', () => {
    // resetWorkflow seeds one empty recipe + one default model; clear the model
    // so this represents a truly-empty config (nothing worth losing).
    useWorkflowStore.getState().setModels([]);
    expect(useWorkflowStore.getState().recipes).toHaveLength(1);
    expect(useWorkflowStore.getState().recipes[0].steps).toHaveLength(0);
    expect(useWorkflowStore.getState().models).toHaveLength(0);
    const onApply = vi.fn();

    render(<AIResultsPreview result={AI_RESULT} onApply={onApply} onBack={() => {}} />);

    fireEvent.click(screen.getByRole('button', { name: /Apply & Run/i }));

    expect(confirmSpy).not.toHaveBeenCalled();
    expect(onApply).toHaveBeenCalledTimes(1);
  });
});
