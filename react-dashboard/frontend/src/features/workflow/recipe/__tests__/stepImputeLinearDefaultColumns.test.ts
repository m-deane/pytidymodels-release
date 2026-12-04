/**
 * Regression: adding step_impute_linear used to seed columns:[] (an empty
 * custom selection) instead of a real selector.
 *
 * Root cause: the catalog entry's columnSelector was 'all_outcomes', a value
 * useRecipeState.ts buildStep()'s ternary doesn't handle (it only recognizes
 * all_numeric / all_numeric_predictors / all_predictors / all_nominal), so it
 * fell through to the `[]` default. An empty array then failed the backend's
 * "'columns' parameter is required" validation, and the step's only visible
 * per-param column control ("Predictor Columns") was a dead param neither
 * dispatch path ever read — together, the user's actual experience of "can't
 * select all_numeric". Fixed by correcting columnSelector to
 * all_numeric_predictors (matching sibling step_impute_roll) and replacing
 * the dead `predictors` param with the step's real limit/limit_direction
 * params (see recipeSteps.test.ts for the catalog-shape half of this fix).
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import { useRecipeState } from '../useRecipeState';
import { useWorkflowStore } from '../../../../store/workflowStore';

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

describe('useRecipeState: step_impute_linear default columns', () => {
  it('addStepAtStage seeds a real selector, not an empty custom array', () => {
    const { result } = renderHook(() => useRecipeState());

    act(() => {
      result.current.addStepAtStage('step_impute_linear');
    });

    const recipe = useWorkflowStore
      .getState()
      .recipes.find((r) => r.id === result.current.selectedRecipeId);
    const step = recipe?.steps.find((s) => s.type === 'step_impute_linear');

    expect(step).toBeDefined();
    expect(step!.columns).toBe('all_numeric_predictors');
    expect(step!.params).not.toHaveProperty('predictors');
  });
});
