import { beforeEach, describe, expect, test } from 'vitest';

import { useWorkflowStore, type ModelConfig } from '../../../../store/workflowStore';
import { nextId } from '../ids';

// Own file so nextId's module counter is fresh: the first recipe minted in a
// session is 'recipe-1', the id the store seeds its default recipe with.
describe('ids stay unique across the shared nextId counter', () => {
  beforeEach(() => {
    useWorkflowStore.setState({
      recipes: [{ id: 'recipe-1', name: 'Basic Recipe', formula: 'outcome ~ .', steps: [] }],
    });
  });

  test('the first recipe added in a session does not reuse the seeded id', () => {
    const { addRecipe } = useWorkflowStore.getState();
    addRecipe({ id: nextId('recipe'), name: 'Second', formula: 'y ~ .', steps: [] });
    const ids = useWorkflowStore.getState().recipes.map((r) => r.id);
    expect(ids).toHaveLength(2);
    expect(new Set(ids).size).toBe(2);
  });

  test('a step added to a recipe never repeats a step id already in the store', () => {
    const s = useWorkflowStore.getState();
    const recipeId = s.recipes[0].id;
    const step = { id: 'step-1', type: 'step_normalize', params: {}, enabled: true } as never;
    useWorkflowStore.getState().addStepToRecipe(recipeId, step);
    useWorkflowStore.getState().addStepToRecipe(recipeId, { ...(step as object) } as never);
    const ids = useWorkflowStore.getState().recipes.flatMap((r) => r.steps.map((x) => x.id));
    expect(ids).toHaveLength(2);
    expect(new Set(ids).size).toBe(2);
  });

  test('a step id that repeats another recipe\'s step id is re-minted', () => {
    useWorkflowStore.setState({
      recipes: [
        { id: 'recipe-a', name: 'A', formula: 'y ~ .', steps: [] },
        { id: 'recipe-b', name: 'B', formula: 'y ~ .', steps: [] },
      ],
    });
    const [a, b] = useWorkflowStore.getState().recipes;
    const step = { id: 'step-9', type: 'step_center', params: {}, enabled: true } as never;
    useWorkflowStore.getState().addStepToRecipe(a.id, step);
    useWorkflowStore.getState().addStepToRecipe(b.id, { ...(step as object) } as never);
    const ids = useWorkflowStore.getState().recipes.flatMap((r) => r.steps.map((x) => x.id));
    expect(new Set(ids).size).toBe(ids.length);
  });

  test('setRecipes dedupes recipe ids and step ids', () => {
    const mk = (id: string, stepIds: string[]) => ({
      id,
      name: id,
      formula: 'y ~ .',
      steps: stepIds.map((sid) => ({ id: sid, type: 'step_scale', params: {}, enabled: true })),
    });
    useWorkflowStore.getState().setRecipes([mk('r', ['s', 's']), mk('r', ['s'])] as never);
    const recipes = useWorkflowStore.getState().recipes;
    expect(new Set(recipes.map((r) => r.id)).size).toBe(2);
    const stepIds = recipes.flatMap((r) => r.steps.map((x) => x.id));
    expect(stepIds).toHaveLength(3);
    expect(new Set(stepIds).size).toBe(3);
  });

  test('setModels with duplicate ids dedupes them and keeps order and fields', () => {
    const m = (name: string): ModelConfig =>
      ({ id: 'model-1', name, type: 'linear_reg', engine: 'sklearn', params: [], enabled: true }) as ModelConfig;
    useWorkflowStore.getState().setModels([m('A'), m('B'), m('C')]);
    const models = useWorkflowStore.getState().models;
    expect(models.map((x) => x.name)).toEqual(['A', 'B', 'C']);
    expect(models[0].id).toBe('model-1');
    expect(new Set(models.map((x) => x.id)).size).toBe(3);
  });
});
