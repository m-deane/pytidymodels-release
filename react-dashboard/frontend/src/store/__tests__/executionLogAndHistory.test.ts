/**
 * Run log, run history and the fit estimate.
 *
 *  - `appendExecutionLog` adds to the CURRENT log, so lines written from a
 *    long-lived callback accumulate instead of overwriting each other.
 *  - `setWorkflowHistory` puts a snapshot back (the Undo of "Clear history").
 *  - `getCappedFitInfo` reports the fits the run performs: Max Model Fits is a
 *    warning threshold and never lowers the estimate.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import { useWorkflowStore, type WorkflowHistoryEntry } from '../workflowStore';
import { getModelDefinition } from '../../data/modelDefinitions';
import { buildModelConfig } from '../../features/workflow/builder/modelFactory';

function entry(id: string): WorkflowHistoryEntry {
  return {
    id,
    name: `Run ${id}`,
    timestamp: new Date('2026-11-01T10:00:00Z'),
    status: 'completed',
    duration: 1234,
    numWorkflows: 1,
    numModels: 1,
    recipes: ['Basic Recipe'],
    models: ['Linear Regression'],
    tuningMethod: 'none',
  };
}

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
  useWorkflowStore.getState().clearWorkflowHistory();
});

describe('appendExecutionLog', () => {
  it('keeps every line, in order, when called from a stale closure', () => {
    const store = useWorkflowStore.getState();
    store.startExecution();
    // The same action reference is used for every call, as a progress callback
    // captured before the run started would.
    const { appendExecutionLog } = store;
    appendExecutionLog('one');
    appendExecutionLog('two');
    appendExecutionLog('three');
    expect(useWorkflowStore.getState().executionStatus.logs).toEqual(['one', 'two', 'three']);
  });

  it('leaves the rest of the run status alone', () => {
    const store = useWorkflowStore.getState();
    store.startExecution();
    store.setExecutionStatus({ progress: 40, currentWorkflow: 'Fitting' });
    store.appendExecutionLog('line');
    const status = useWorkflowStore.getState().executionStatus;
    expect(status.status).toBe('running');
    expect(status.progress).toBe(40);
    expect(status.currentWorkflow).toBe('Fitting');
  });

  it('starts from an empty log on the next run', () => {
    const store = useWorkflowStore.getState();
    store.startExecution();
    store.appendExecutionLog('first run');
    store.startExecution();
    expect(useWorkflowStore.getState().executionStatus.logs).toEqual([]);
  });
});

describe('setWorkflowHistory', () => {
  it('restores a snapshot taken before clearWorkflowHistory', () => {
    const store = useWorkflowStore.getState();
    store.addWorkflowHistory(entry('a'));
    store.addWorkflowHistory(entry('b'));
    const snapshot = useWorkflowStore.getState().workflowHistory;

    store.clearWorkflowHistory();
    expect(useWorkflowStore.getState().workflowHistory).toEqual([]);

    store.setWorkflowHistory(snapshot);
    expect(useWorkflowStore.getState().workflowHistory.map((e) => e.id)).toEqual(['b', 'a']);
  });

  it('keeps at most 50 entries', () => {
    const many = Array.from({ length: 60 }, (_, i) => entry(String(i)));
    useWorkflowStore.getState().setWorkflowHistory(many);
    const kept = useWorkflowStore.getState().workflowHistory;
    expect(kept).toHaveLength(50);
    expect(kept[0].id).toBe('0');
  });
});

describe('getCappedFitInfo', () => {
  function tunedBoostedTrees(): void {
    const def = getModelDefinition('boost_tree');
    if (!def) throw new Error('boost_tree is missing from the model catalogue');
    const store = useWorkflowStore.getState();
    const model = buildModelConfig(def, []);
    store.setModels([model]);
    store.updateModelParam(model.id, 'trees', { tune: true });
  }

  it('does not clamp a genetic run to Max Model Fits', () => {
    tunedBoostedTrees();
    useWorkflowStore.getState().setWorkflowSetConfig({
      tuningMethod: 'genetic',
      geneticPopulationSize: 10,
      tuningMaxIterations: 4,
      cvFolds: 5,
      maxModelFits: 100,
    });
    // 1 model x 10 individuals x 4 generations x 5 folds x 1 recipe.
    const info = useWorkflowStore.getState().getCappedFitInfo();
    expect(info).toMatchObject({ total: 200, uncapped: 200, capped: false });
  });

  it('counts one fit per fold when a search method is on but nothing is marked to tune', () => {
    // The default model has no parameter marked; the run then evaluates it
    // once per fold instead of searching.
    for (const tuningMethod of ['bayes', 'genetic'] as const) {
      useWorkflowStore.getState().setWorkflowSetConfig({ tuningMethod, tuningMaxIterations: 25, cvFolds: 5 });
      expect(useWorkflowStore.getState().getCappedFitInfo()).toMatchObject({ total: 5, uncapped: 5, capped: false });
    }
  });

  it('counts one fit per fold for an untuned model whatever the limits are', () => {
    useWorkflowStore.getState().setWorkflowSetConfig({
      tuningMethod: 'none',
      cvFolds: 5,
      maxModelFits: 2,
      maxGridSize: 1,
      enforceMaxGridSize: true,
    });
    const info = useWorkflowStore.getState().getCappedFitInfo();
    expect(info).toMatchObject({ total: 5, uncapped: 5, capped: false });
  });
});
