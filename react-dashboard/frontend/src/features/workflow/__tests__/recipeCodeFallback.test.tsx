/**
 * Recipe Configuration fallback — formula-first, steps-collapsed.
 *
 * When a recipe configuration has no honest plain-English summary (e.g. a recipe
 * grid with feature-selection steps), the "Recipe Configuration" section used to
 * dump the FULL generated Python for every recipe into one <pre>. It now renders
 * each recipe's NAME + FORMULA up-front and collapses the per-step code behind a
 * per-recipe toggle. These tests pin both the pure split (`generateRecipeBlocks`)
 * and the collapse UI (`RecipeCodeFallback`).
 */
import { describe, it, expect } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent, within } from '@testing-library/react';
import { generateRecipeBlocks } from '../../../utils/codeGenerator';
import { RecipeCodeFallback } from '../UnifiedWorkflowBuilder';
import type { RecipeConfig, StepConfig } from '../../../store/workflowStore';

const step = (over: Partial<StepConfig>): StepConfig => ({
  id: 's',
  type: 'step_lag',
  name: 'Lag',
  category: 'TS',
  columns: 'all_numeric',
  params: {},
  enabled: true,
  ...over,
});

const recipe = (over: Partial<RecipeConfig>): RecipeConfig => ({
  id: 'r1',
  name: 'Recipe 1',
  formula: 'sales ~ .',
  steps: [],
  ...over,
});

describe('generateRecipeBlocks', () => {
  it('splits each recipe into a formula line and chained step lines', () => {
    const blocks = generateRecipeBlocks([
      recipe({
        steps: [
          step({ id: 's1', type: 'step_lag', params: { lags: '1,7' } }),
          step({ id: 's2', type: 'step_normalize', columns: 'all_numeric_predictors' }),
        ],
      }),
    ]);
    expect(blocks).toHaveLength(1);
    expect(blocks[0].formulaLine).toBe('Recipe("sales ~ .")');
    expect(blocks[0].stepLines).toHaveLength(2);
    expect(blocks[0].stepLines[0]).toContain('.step_lag(');
    expect(blocks[0].stepLines[1]).toContain('.step_normalize(');
  });

  it('names the var `recipe` for one recipe and `recipe_<n>` for many', () => {
    expect(generateRecipeBlocks([recipe({})])[0].varName).toBe('recipe');
    const many = generateRecipeBlocks([
      recipe({ id: 'a', name: 'A' }),
      recipe({ id: 'b', name: 'B' }),
    ]);
    expect(many.map((b) => b.varName)).toEqual(['recipe_1', 'recipe_2']);
  });

  it('excludes disabled steps from stepLines', () => {
    const blocks = generateRecipeBlocks([
      recipe({
        steps: [
          step({ id: 's1', type: 'step_lag', enabled: true }),
          step({ id: 's2', type: 'step_normalize', enabled: false }),
        ],
      }),
    ]);
    expect(blocks[0].stepLines).toHaveLength(1);
    expect(blocks[0].stepLines[0]).toContain('.step_lag(');
  });
});

describe('RecipeCodeFallback', () => {
  const recipes: RecipeConfig[] = [
    recipe({
      id: 'r1',
      name: 'Recipe 1',
      steps: [
        step({ id: 's1', type: 'step_lag', params: { lags: '1' } }),
        // a feature-selection step (no plain-English verb — the real fallback trigger)
        step({ id: 's2', type: 'step_select_shap', name: 'SHAP', params: { top_n: 5 } }),
      ],
    }),
    recipe({ id: 'r2', name: 'Recipe 2', steps: [] }),
  ];

  it('shows every recipe formula up-front but hides step code by default', () => {
    render(<RecipeCodeFallback recipes={recipes} />);
    // both formulas visible
    expect(screen.getAllByText('Recipe("sales ~ .")')).toHaveLength(2);
    // step code NOT rendered while collapsed
    expect(screen.queryByTestId('recipe-plainspeak-steps')).toBeNull();
    expect(screen.queryByText(/\.step_lag\(/)).toBeNull();
    // per-recipe step counts
    expect(screen.getByText('2 steps')).toBeInTheDocument();
    expect(screen.getByText('no steps')).toBeInTheDocument();
  });

  it('reveals a recipe’s steps when its toggle is clicked', () => {
    render(<RecipeCodeFallback recipes={recipes} />);
    fireEvent.click(screen.getByRole('button', { name: /Expand Recipe 1/ }));
    const steps = screen.getByTestId('recipe-plainspeak-steps');
    expect(within(steps).getByText(/\.step_lag\(/)).toBeInTheDocument();
    expect(within(steps).getByText(/\.step_select_shap\(/)).toBeInTheDocument();
  });

  it('the no-steps recipe has no toggle (its button is disabled)', () => {
    render(<RecipeCodeFallback recipes={recipes} />);
    const rows = screen.getAllByTestId('recipe-plainspeak-recipe');
    // r2 (index 1) — its header button is disabled (nothing to expand)
    const r2Button = within(rows[1]).getByRole('button');
    expect(r2Button).toBeDisabled();
  });

  it('Expand all / Collapse all flips every recipe with steps', () => {
    render(<RecipeCodeFallback recipes={recipes} />);
    const toggleAll = screen.getByTestId('recipe-plainspeak-toggle-all');
    expect(toggleAll).toHaveTextContent('Expand all');
    fireEvent.click(toggleAll);
    expect(screen.getByTestId('recipe-plainspeak-steps')).toBeInTheDocument();
    expect(toggleAll).toHaveTextContent('Collapse all');
    fireEvent.click(toggleAll);
    expect(screen.queryByTestId('recipe-plainspeak-steps')).toBeNull();
  });
});
