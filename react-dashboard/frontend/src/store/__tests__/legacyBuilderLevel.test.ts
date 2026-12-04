/**
 * The builder has one layout. Earlier versions stored a Guided / Standard /
 * Expert level under `builderDepth` in 'workflow-storage'. A stored level must
 * not come back into the state on rehydration, and must not be written out
 * again with the next persisted snapshot.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import { useWorkflowStore } from '../workflowStore';

const STORE_KEY = 'workflow-storage';

beforeEach(() => {
  localStorage.clear();
  useWorkflowStore.getState().resetWorkflow();
});

describe('a level stored by an earlier version', () => {
  it('is not part of the store', () => {
    const state = useWorkflowStore.getState() as unknown as Record<string, unknown>;
    expect('builderDepth' in state).toBe(false);
    expect('setBuilderDepth' in state).toBe(false);
  });

  it('is dropped on rehydration while the rest of the stored workflow is kept', () => {
    localStorage.setItem(
      STORE_KEY,
      JSON.stringify({
        state: {
          builderDepth: 3,
          recipes: [{ id: 'r-kept', name: 'Kept recipe', formula: 'target ~ .', steps: [] }],
          models: [],
          workflowSetConfig: { name: 'Kept workflow' },
        },
        version: 0,
      }),
    );
    useWorkflowStore.persist.rehydrate();

    const state = useWorkflowStore.getState();
    expect('builderDepth' in (state as unknown as Record<string, unknown>)).toBe(false);
    expect(state.recipes[0].id).toBe('r-kept');
    expect(state.workflowSetConfig.name).toBe('Kept workflow');
  });

  it('is absent from the snapshot persisted afterwards', () => {
    localStorage.setItem(
      STORE_KEY,
      JSON.stringify({ state: { builderDepth: 2, recipes: [], models: [], workflowSetConfig: {} }, version: 0 }),
    );
    useWorkflowStore.persist.rehydrate();
    // Any write triggers a new persisted snapshot.
    useWorkflowStore.getState().setWorkflowSetConfig({ name: 'After reload' });

    const stored = JSON.parse(localStorage.getItem(STORE_KEY) ?? '{}');
    expect(stored.state.workflowSetConfig.name).toBe('After reload');
    expect('builderDepth' in stored.state).toBe(false);
  });
});
