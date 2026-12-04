/**
 * useRecipeState — dangling selectedRecipeId regression.
 *
 * `recipes` can be replaced wholesale from OUTSIDE this hook (wizard apply,
 * dataset-change reset, code-ledger apply — all mint fresh ids via
 * setRecipes/resetWorkflowForNewData). Before this fix, `selectedRecipeId`
 * stayed pinned to the old (now-nonexistent) id: `selectedRecipe` resolved to
 * undefined, `steps` silently became `[]`, and every mutator's
 * `if (!selectedRecipeId) return` guard passed (the stale id is truthy) so
 * addStepAtStage/updateStep/etc. dispatched store mutations against an id no
 * recipe matches — a silent no-op with no error, no crash, no signal.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import { useRecipeState } from '../useRecipeState';
import { useWorkflowStore, type RecipeConfig } from '../../../../store/workflowStore';

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

function freshRecipes(): RecipeConfig[] {
  return [
    { id: 'fresh-a', name: 'Fresh A', formula: 'outcome ~ .', steps: [] },
    { id: 'fresh-b', name: 'Fresh B', formula: 'outcome ~ .', steps: [] },
  ];
}

describe('useRecipeState: dangling selectedRecipeId after external recipes[] replacement', () => {
  it('falls back to recipes[0] for THIS render when the stored id no longer resolves', () => {
    const { result } = renderHook(() => useRecipeState());
    // Store seeds with 'recipe-1'; the hook's initial selectedRecipeId matches it.
    expect(result.current.selectedRecipe?.id).toBe('recipe-1');

    // Simulate an external wholesale replacement (wizard apply / dataset reset).
    act(() => {
      useWorkflowStore.getState().setRecipes(freshRecipes());
    });

    // selectedRecipe must resolve to a REAL recipe immediately (same render),
    // not undefined -- this is what makes `steps` and the mutators work.
    expect(result.current.selectedRecipe).toBeDefined();
    expect(result.current.selectedRecipe?.id).toBe('fresh-a');
    expect(result.current.steps).toEqual([]);
  });

  it('re-points the exposed selectedRecipeId on the next render (tab highlighting stays consistent)', () => {
    const { result, rerender } = renderHook(() => useRecipeState());

    act(() => {
      useWorkflowStore.getState().setRecipes(freshRecipes());
    });
    rerender();

    expect(result.current.selectedRecipeId).toBe('fresh-a');
  });

  it('addStepAtStage actually mutates the store after recipes[] is replaced (no silent no-op)', () => {
    const { result } = renderHook(() => useRecipeState());

    act(() => {
      useWorkflowStore.getState().setRecipes(freshRecipes());
    });

    act(() => {
      result.current.addStepAtStage('step_normalize');
    });

    const storeRecipes = useWorkflowStore.getState().recipes;
    const target = storeRecipes.find((r) => r.id === 'fresh-a');
    expect(target?.steps.length).toBe(1);
    expect(target?.steps[0].type).toBe('step_normalize');
  });

  it('deleteRecipe re-points selection to a survivor when the ACTIVE (fallback) recipe is removed', () => {
    const { result, rerender } = renderHook(() => useRecipeState());

    act(() => {
      useWorkflowStore.getState().setRecipes(freshRecipes());
    });
    rerender();
    expect(result.current.selectedRecipeId).toBe('fresh-a');

    act(() => {
      result.current.deleteRecipe('fresh-a');
    });

    expect(useWorkflowStore.getState().recipes.map((r) => r.id)).toEqual(['fresh-b']);
    expect(result.current.selectedRecipeId).toBe('fresh-b');
  });
});
