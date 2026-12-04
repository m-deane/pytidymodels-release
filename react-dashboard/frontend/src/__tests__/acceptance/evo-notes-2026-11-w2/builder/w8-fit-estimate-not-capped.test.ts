/**
 * W8: the fit estimate shows the fits the run will perform.
 *
 * Today `getCappedFitInfo()` clamps the estimate to "Max Model Fits" (default
 * 100) and, for grid search, to "Max Grid Size" even when that limit is set to
 * "Warn only". The backend has no total-fit cap and truncates a grid only when
 * the limit is enforced, so the run bar and the Execution Summary report fewer
 * fits than the run performs ("100 fits (capped from 250)").
 */
import { beforeEach, describe, expect, it } from 'vitest';
import { getModelDefinition } from '../../../../data/modelDefinitions';
import { buildModelConfig } from '../../../../features/workflow/builder/modelFactory';
import { useWorkflowStore } from '../../../../store/workflowStore';
import { seedPreemStore } from './preemStore';

function addBoostedTrees(tunables: string[]): void {
  const def = getModelDefinition('boost_tree');
  if (!def) throw new Error('boost_tree is missing from the model catalogue');
  const store = useWorkflowStore.getState();
  const model = buildModelConfig(def, store.models);
  store.setModels([model]);
  for (const name of tunables) store.updateModelParam(model.id, name, { tune: true });
}

beforeEach(() => {
  seedPreemStore();
});

describe('fit estimate', () => {
  it('reports every Bayesian iteration, not the Max Model Fits warning threshold', () => {
    addBoostedTrees(['trees']);
    useWorkflowStore.getState().setWorkflowSetConfig({
      tuningMethod: 'bayes',
      tuningMaxIterations: 50,
      cvFolds: 5,
      maxModelFits: 100,
    });
    // 1 model x 50 iterations x 5 folds x 1 recipe.
    const info = useWorkflowStore.getState().getCappedFitInfo();
    expect(info.uncapped).toBe(250);
    expect(info.total).toBe(250);
    expect(info.capped).toBe(false);
  });

  it('reports the full grid when Max Grid Size is set to warn only', () => {
    addBoostedTrees(['trees', 'tree_depth']);
    useWorkflowStore.getState().setWorkflowSetConfig({
      tuningMethod: 'grid',
      tuningGridSize: 10,
      cvFolds: 5,
      maxGridSize: 50,
      enforceMaxGridSize: false,
      maxModelFits: 100,
    });
    // 10 levels ^ 2 parameters = 100 combinations x 5 folds; nothing truncates it.
    const info = useWorkflowStore.getState().getCappedFitInfo();
    expect(info.total).toBe(500);
    expect(info.capped).toBe(false);
  });

  it('still reports the truncated grid when Max Grid Size is enforced', () => {
    addBoostedTrees(['trees', 'tree_depth']);
    useWorkflowStore.getState().setWorkflowSetConfig({
      tuningMethod: 'grid',
      tuningGridSize: 10,
      cvFolds: 5,
      maxGridSize: 50,
      enforceMaxGridSize: true,
      maxModelFits: 100,
    });
    // The backend samples the grid down to 50 combinations x 5 folds.
    const info = useWorkflowStore.getState().getCappedFitInfo();
    expect(info.total).toBe(250);
    expect(info.uncapped).toBe(500);
    expect(info.capped).toBe(true);
  });
});
