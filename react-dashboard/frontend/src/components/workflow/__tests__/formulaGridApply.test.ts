/**
 * Formula Grid apply helpers — clone screening steps onto each formula.
 */
import { describe, it, expect } from 'vitest';
import {
  buildFormulaRecipes,
  cloneRecipeSteps,
  pickScreeningRecipe,
} from '../formulaGridApply';
import type { RecipeConfig, StepConfig } from '../../../store/workflowStore';

function makeStep(id: string, type = 'step_normalize'): StepConfig {
  return {
    id,
    type,
    name: type,
    category: 'normalization',
    columns: 'all_numeric_predictors',
    params: { nested: [1] },
    enabled: true,
  };
}

describe('cloneRecipeSteps', () => {
  it('mints a fresh id per step and does not share nested params', () => {
    const source = [makeStep('orig')];
    const cloned = cloneRecipeSteps(source);
    expect(cloned).toHaveLength(1);
    expect(cloned[0].id).not.toBe('orig');
    expect(cloned[0].type).toBe('step_normalize');
    (source[0].params as { nested: number[] }).nested.push(99);
    expect(cloned[0].params).toEqual({ nested: [1] });
  });
});

describe('pickScreeningRecipe', () => {
  const empty: RecipeConfig = { id: 'e', name: 'Empty', formula: 'y ~ .', steps: [] };
  const withSteps: RecipeConfig = {
    id: 's',
    name: 'Screen',
    formula: 'y ~ .',
    steps: [makeStep('a')],
  };
  const other: RecipeConfig = {
    id: 'o',
    name: 'Other',
    formula: 'y ~ .',
    steps: [makeStep('b', 'step_lag')],
  };

  it('returns the preferred recipe when it has steps', () => {
    expect(pickScreeningRecipe([empty, withSteps, other], 'o')?.id).toBe('o');
  });

  it('falls back to the first step-bearing recipe', () => {
    expect(pickScreeningRecipe([empty, withSteps, other])?.id).toBe('s');
  });

  it('returns null when nothing has steps', () => {
    expect(pickScreeningRecipe([empty])).toBeNull();
  });
});

describe('buildFormulaRecipes', () => {
  it('one recipe per formula, empty steps when none supplied', () => {
    const recipes = buildFormulaRecipes(['y ~ a', 'y ~ b']);
    expect(recipes.map((r) => r.formula)).toEqual(['y ~ a', 'y ~ b']);
    expect(recipes.every((r) => r.steps.length === 0)).toBe(true);
    expect(new Set(recipes.map((r) => r.id)).size).toBe(2);
  });

  it('clones source steps onto every formula with unique step ids', () => {
    const recipes = buildFormulaRecipes(['y ~ a', 'y ~ b'], [makeStep('orig')]);
    expect(recipes).toHaveLength(2);
    expect(recipes[0].steps[0].type).toBe('step_normalize');
    expect(recipes[1].steps[0].type).toBe('step_normalize');
    expect(recipes[0].steps[0].id).not.toBe(recipes[1].steps[0].id);
    expect(recipes[0].steps[0].id).not.toBe('orig');
  });

  it('stamps shortlist provenance onto every formula recipe', () => {
    const recipes = buildFormulaRecipes(['y ~ a', 'y ~ b'], [], {
      id: 's1',
      familyId: 'fam',
      version: 2,
      name: 'Screen',
      stage: 'after VIF',
    });
    expect(recipes.every((r) => r.sourceShortlist?.id === 's1')).toBe(true);
    expect(recipes[0].sourceShortlist).toEqual({
      id: 's1',
      familyId: 'fam',
      version: 2,
      name: 'Screen',
      stage: 'after VIF',
    });
    recipes[0].sourceShortlist!.name = 'mutated';
    expect(recipes[1].sourceShortlist?.name).toBe('Screen');
  });
});
