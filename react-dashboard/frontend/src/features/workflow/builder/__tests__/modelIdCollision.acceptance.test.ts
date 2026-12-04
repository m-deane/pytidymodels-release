import { describe, expect, test } from 'vitest';

import { useWorkflowStore, type ModelConfig } from '../../../../store/workflowStore';
import { nextId } from '../ids';

// Spec builder-gating-fixes AC3 (report 08, finding 4). Kept in its own file so
// nextId's module counter is fresh: the first id minted in a session is the
// one that collided with the seeded 'model-1'.
describe('adding the first model of a session', () => {
  test('gives it an id no existing model already has', () => {
    useWorkflowStore.getState().addModel({
      id: nextId('model'),
      name: 'Random Forest',
      type: 'rand_forest',
      engine: 'sklearn',
      params: [],
      enabled: true,
    } as ModelConfig);
    const ids = useWorkflowStore.getState().models.map((m) => m.id);
    expect(ids).toHaveLength(2);
    expect(new Set(ids).size).toBe(ids.length);
  });
});
