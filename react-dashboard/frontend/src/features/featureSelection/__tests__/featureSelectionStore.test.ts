import { describe, it, expect, beforeEach } from 'vitest';
import type { EdaResponse, MethodResult, RunFeatureSelectionResponse } from '../../../api/featureSelection';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { DEFAULT_N_JOBS, MAX_METHODS } from '../helpers';

const store = useFeatureSelectionStore;

const EDA: EdaResponse = {
  rows: 100,
  columns: [
    { name: 'y', dtype: 'float64', role: 'numeric', n_missing: 0, pct_missing: 0, n_unique: 90, mean: 1, std: 1, min: 0, max: 2, skew: 0, histogram: null },
    { name: 'x1', dtype: 'float64', role: 'numeric', n_missing: 0, pct_missing: 0, n_unique: 90, mean: 1, std: 1, min: 0, max: 2, skew: 0, histogram: null },
    { name: 'region', dtype: 'object', role: 'categorical', n_missing: 0, pct_missing: 0, n_unique: 3, mean: null, std: null, min: null, max: null, skew: null, histogram: null },
  ],
  correlation: null,
  vif: null,
  warnings: [],
};

const RUN: RunFeatureSelectionResponse = {
  file_id: 'f1',
  outcome: 'y',
  n_rows_used: 100,
  candidate_columns: ['x1'],
  results: [],
  consensus: [],
  warnings: [],
};

function result(step: string): MethodResult {
  return {
    step, status: 'ok', error: null, kept: [], dropped: [], scores: {}, score_label: null,
    elapsed_seconds: 0, warnings: [], code: '',
  };
}

beforeEach(() => {
  store.getState().resetAll();
  store.getState().setSteps([]);
});

describe('featureSelectionStore', () => {
  it('starts with contract defaults', () => {
    const s = store.getState();
    expect(s.nJobs).toBe(DEFAULT_N_JOBS);
    expect(DEFAULT_N_JOBS).toBe(-1);
    expect(s.stabilityFolds).toBe(0);
    expect(s.selectedMethods).toEqual([]);
    expect(s.outcome).toBeNull();
  });

  it('setOutcome sets the outcome and clears a previous run', () => {
    store.getState().finishRun(RUN);
    store.getState().setOutcome('y');
    const s = store.getState();
    expect(s.outcome).toBe('y');
    expect(s.runResult).toBeNull();
    expect(s.runError).toBeNull();
  });

  it('setOutcome(null) clears the outcome', () => {
    store.getState().setOutcome('y');
    store.getState().setOutcome(null);
    expect(store.getState().outcome).toBeNull();
  });

  it('setDateColumn and setGroupColumn also clear the previous run', () => {
    store.getState().finishRun(RUN);
    store.getState().setDateColumn('ds');
    expect(store.getState().dateColumn).toBe('ds');
    expect(store.getState().runResult).toBeNull();
    store.getState().finishRun(RUN);
    store.getState().setGroupColumn('region');
    expect(store.getState().groupColumn).toBe('region');
    expect(store.getState().runResult).toBeNull();
  });

  it('toggleMethod adds then removes a step with empty params', () => {
    store.getState().toggleMethod('step_select_lasso');
    expect(store.getState().selectedMethods).toEqual([{ step: 'step_select_lasso', params: {} }]);
    store.getState().toggleMethod('step_select_lasso');
    expect(store.getState().selectedMethods).toEqual([]);
  });

  it('toggleMethod keeps insertion order across several steps', () => {
    ['step_a', 'step_b', 'step_c'].forEach((s) => store.getState().toggleMethod(s));
    expect(store.getState().selectedMethods.map((m) => m.step)).toEqual(['step_a', 'step_b', 'step_c']);
  });

  it('setMethodParam sets, overwrites and deletes a param on the right method only', () => {
    store.getState().toggleMethod('step_a');
    store.getState().toggleMethod('step_b');
    store.getState().setMethodParam('step_a', 'alpha', 0.5);
    store.getState().setMethodParam('step_a', 'alpha', 0.25);
    store.getState().setMethodParam('step_b', 'beta', 2);
    expect(store.getState().selectedMethods).toEqual([
      { step: 'step_a', params: { alpha: 0.25 } },
      { step: 'step_b', params: { beta: 2 } },
    ]);
    store.getState().setMethodParam('step_a', 'alpha', undefined);
    expect(store.getState().selectedMethods[0].params).toEqual({});
  });

  it('resetMethodParams clears only that method overrides', () => {
    store.getState().toggleMethod('step_a');
    store.getState().toggleMethod('step_b');
    store.getState().setMethodParam('step_a', 'alpha', 0.5);
    store.getState().setMethodParam('step_b', 'beta', 2);
    store.getState().resetMethodParams('step_a');
    expect(store.getState().selectedMethods).toEqual([
      { step: 'step_a', params: {} },
      { step: 'step_b', params: { beta: 2 } },
    ]);
  });

  it('removeMethod and clearMethods', () => {
    store.getState().toggleMethod('step_a');
    store.getState().toggleMethod('step_b');
    store.getState().removeMethod('step_a');
    expect(store.getState().selectedMethods.map((m) => m.step)).toEqual(['step_b']);
    store.getState().clearMethods();
    expect(store.getState().selectedMethods).toEqual([]);
  });

  it('enforces the 25-method cap in the store and still allows deselecting at the cap', () => {
    for (let i = 0; i < MAX_METHODS + 1; i += 1) store.getState().toggleMethod(`step_${i}`);
    expect(store.getState().selectedMethods).toHaveLength(MAX_METHODS);
    expect(store.getState().selectedMethods.some((m) => m.step === `step_${MAX_METHODS}`)).toBe(false);
    store.getState().toggleMethod('step_0');
    expect(store.getState().selectedMethods).toHaveLength(MAX_METHODS - 1);
  });

  it('setDataset resets dataset, column roles and run state for a new file', () => {
    store.getState().setDataset({ fileId: 'f1', fileName: 'a.csv' });
    store.getState().setEda(EDA);
    store.getState().setOutcome('y');
    store.getState().setDateColumn(null);
    store.getState().setGroupColumn('region');
    store.getState().finishRun(RUN);

    store.getState().setDataset({ fileId: 'f2', fileName: 'b.csv' });
    const s = store.getState();
    expect(s.fileId).toBe('f2');
    expect(s.fileName).toBe('b.csv');
    expect(s.eda).toBeNull();
    expect(s.columns).toEqual([]);
    expect(s.rowCount).toBeNull();
    expect(s.outcome).toBeNull();
    expect(s.groupColumn).toBeNull();
    expect(s.runResult).toBeNull();
    expect(s.edaLoading).toBe(true);
  });

  it('setDataset keeps the selected methods and run settings (methods are dataset-independent)', () => {
    store.getState().toggleMethod('step_a');
    store.getState().setNJobs(2);
    store.getState().setStabilityFolds(5);
    store.getState().setDataset({ fileId: 'f2', fileName: 'b.csv' });
    expect(store.getState().selectedMethods.map((m) => m.step)).toEqual(['step_a']);
    expect(store.getState().nJobs).toBe(2);
    expect(store.getState().stabilityFolds).toBe(5);
  });

  it('setEda derives rowCount and columns and clears loading', () => {
    store.getState().setDataset({ fileId: 'f1', fileName: 'a.csv' });
    store.getState().setEda(EDA);
    const s = store.getState();
    expect(s.rowCount).toBe(100);
    expect(s.columns).toEqual(['y', 'x1', 'region']);
    expect(s.edaLoading).toBe(false);
  });

  it('startRun / finishRun / failRun transitions', () => {
    store.getState().toggleMethod('step_a');
    store.getState().toggleMethod('step_b');
    store.getState().startRun();
    expect(store.getState().running).toBe(true);
    expect(store.getState().runStartedMethods).toEqual(['step_a', 'step_b']);

    store.getState().finishRun(RUN);
    expect(store.getState().running).toBe(false);
    expect(store.getState().runResult).toEqual(RUN);
    expect(store.getState().runStartedMethods).toEqual([]);

    store.getState().startRun();
    store.getState().failRun('boom');
    expect(store.getState().running).toBe(false);
    expect(store.getState().runError).toBe('boom');
    expect(store.getState().runResult).toBeNull();
  });

  it('startRun clears a previous result and error', () => {
    store.getState().failRun('old');
    store.getState().startRun();
    expect(store.getState().runError).toBeNull();
    expect(store.getState().runResult).toBeNull();
  });

  it('resetAll restores defaults including methods and run settings', () => {
    store.getState().setDataset({ fileId: 'f1', fileName: 'a.csv' });
    store.getState().toggleMethod('step_a');
    store.getState().setNJobs(1);
    store.getState().setStabilityFolds(3);
    store.getState().finishRun(RUN);
    store.getState().resetAll();
    const s = store.getState();
    expect(s.fileId).toBeNull();
    expect(s.selectedMethods).toEqual([]);
    expect(s.nJobs).toBe(DEFAULT_N_JOBS);
    expect(s.stabilityFolds).toBe(0);
    expect(s.runResult).toBeNull();
  });

  it('setSteps clears loading and error', () => {
    store.getState().setStepsLoading(true);
    store.getState().setStepsError('x');
    store.getState().setSteps([]);
    expect(store.getState().stepsLoading).toBe(false);
    expect(store.getState().stepsError).toBeNull();
  });

  it('result helper resultForStep is used via the store shape', () => {
    store.getState().finishRun({ ...RUN, results: [result('step_a')] });
    expect(store.getState().runResult?.results.map((r) => r.step)).toEqual(['step_a']);
  });
});
