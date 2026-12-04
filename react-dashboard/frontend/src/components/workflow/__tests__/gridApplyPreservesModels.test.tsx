/**
 * Apply Grid (Recipe Grid + Formula Grid) must PRESERVE an existing,
 * still-selected model's params/tune configuration instead of silently
 * rebuilding it from catalog defaults.
 *
 * Before this fix, handleApply in both RecipeGridPreview and
 * FormulaGridPreview always constructed a brand-new ModelConfig per selected
 * model id from `modelDef.params.map(p => ({ value: p.default, tune: false }))`
 * -- even in RecipeGridPreview's default "Append" mode, which promises
 * non-destructiveness for recipes but silently wiped a user's tuned
 * hyperparameters (and tune flags) on every model that happened to already
 * be selected.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { useWorkflowStore, type ModelConfig } from '../../../store/workflowStore';
import { RecipeGridPreview } from '../RecipeGridPreview';
import { FormulaGridPreview } from '../FormulaGridPreview';
import type { RecipeGridSpec } from '../recipeGridTypes';

function tunedLinearModel(): ModelConfig {
  return {
    id: 'existing-linear',
    name: 'Linear Regression',
    type: 'linear_reg',
    engine: 'sklearn',
    params: [{ name: 'penalty', value: 5, tune: true }],
    enabled: true,
  };
}

const SPEC: RecipeGridSpec = {
  formula: 'y ~ .',
  stages: [
    {
      id: 's1',
      name: 'scale',
      alternatives: [
        { id: 'a1', kind: 'step', stepType: 'step_normalize', columns: 'all_numeric_predictors', params: [] },
      ],
    },
  ],
};

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
  vi.spyOn(window, 'confirm').mockReturnValue(true);
});

describe('RecipeGridPreview.handleApply preserves existing tuned models', () => {
  it('keeps the SAME ModelConfig (params/tune intact) for a still-selected model', () => {
    useWorkflowStore.getState().setModels([tunedLinearModel()]);
    const onApply = vi.fn();

    render(<RecipeGridPreview spec={SPEC} onBack={() => {}} onApply={onApply} />);
    fireEvent.click(screen.getByTestId('recipe-grid-apply'));

    expect(onApply).toHaveBeenCalledTimes(1);
    const models = useWorkflowStore.getState().models;
    const linear = models.find((m) => m.type === 'linear_reg' && m.engine === 'sklearn');
    expect(linear).toBeDefined();
    expect(linear?.params).toEqual([{ name: 'penalty', value: 5, tune: true }]);
  });
});

describe('FormulaGridPreview.handleApply preserves existing tuned models', () => {
  it('keeps the SAME ModelConfig (params/tune intact) for a still-selected model', () => {
    useWorkflowStore.getState().setModels([tunedLinearModel()]);
    const onApply = vi.fn();

    render(
      <FormulaGridPreview formulas={['y ~ x1']} target="y" onBack={() => {}} onApply={onApply} />,
    );
    fireEvent.click(screen.getByRole('button', { name: /Apply Grid/i }));

    expect(onApply).toHaveBeenCalledTimes(1);
    const models = useWorkflowStore.getState().models;
    const linear = models.find((m) => m.type === 'linear_reg' && m.engine === 'sklearn');
    expect(linear).toBeDefined();
    expect(linear?.params).toEqual([{ name: 'penalty', value: 5, tune: true }]);
  });
});
