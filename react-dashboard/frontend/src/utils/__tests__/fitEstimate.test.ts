/**
 * The fit estimate is workflows × folds × groups: the folds of the chosen
 * split (1 when no cross-validation pass runs) and one set per group on a
 * nested run.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import { getModelDefinition } from '../../data/modelDefinitions';
import { buildModelConfig } from '../../features/workflow/builder/modelFactory';
import { useWorkflowStore } from '../../store/workflowStore';
import { perGroupNote, planFolds, planGroups } from '../fitEstimate';

const BASE = {
  cvEnabled: false,
  slices: 5,
  includeCvMetrics: false,
  cvMethod: 'vfold_cv',
  cvParams: {},
  tuningFolds: 5,
  tuningMethod: 'none',
  anyTunable: false,
  hasDateColumn: true,
};

describe('planFolds', () => {
  it('is one fit per workflow when no cross-validation pass runs', () => {
    expect(planFolds(BASE)).toEqual({ cvRuns: false, folds: 1 });
  });

  it('uses the walk-forward slices when cross-validation is on', () => {
    expect(planFolds({ ...BASE, cvEnabled: true, cvMethod: 'time_series_cv', slices: 8 })).toEqual({
      cvRuns: true,
      folds: 8,
    });
  });

  it('counts the k-fold repeats when a search needs folds', () => {
    expect(
      planFolds({ ...BASE, anyTunable: true, tuningMethod: 'grid', cvParams: { v: 4, repeats: 3 } }),
    ).toEqual({ cvRuns: true, folds: 12 });
  });

  it('runs the folds for Fit Resamples and for requested CV metrics', () => {
    expect(planFolds({ ...BASE, tuningMethod: 'fit_resamples', tuningFolds: 7 }).folds).toBe(7);
    expect(planFolds({ ...BASE, includeCvMetrics: true, tuningFolds: 3 }).folds).toBe(3);
  });

  it('fits once when cross-validation is off, whatever method is stored', () => {
    // The request carries enabled: false, so the executor makes no CV pass even
    // though the stored method is still time_series_cv.
    expect(planFolds({ ...BASE, cvMethod: 'time_series_cv', tuningFolds: 6 })).toEqual({
      cvRuns: false,
      folds: 1,
    });
  });

  it('keeps the walk-forward folds a tuned run needs with cross-validation off', () => {
    expect(
      planFolds({ ...BASE, cvMethod: 'time_series_cv', anyTunable: true, tuningFolds: 6 }),
    ).toEqual({ cvRuns: true, folds: 6 });
    // Without a date column that pass is run as random 5-fold.
    expect(
      planFolds({
        ...BASE,
        cvMethod: 'time_series_cv',
        anyTunable: true,
        tuningFolds: 6,
        hasDateColumn: false,
      }).folds,
    ).toBe(5);
  });
});

describe('planGroups', () => {
  const columns = [
    { name: 'country', uniqueCount: 10 },
    { name: 'y', uniqueCount: 400 },
  ];

  it('is the number of groups a nested run fits', () => {
    expect(planGroups('nested', 'country', columns)).toBe(10);
    expect(planGroups('nested', 'country', columns, ['Algeria', 'Denmark'])).toBe(8);
  });

  it('is 1 for a standard or global fit, or with no group column', () => {
    expect(planGroups('standard', 'country', columns)).toBe(1);
    expect(planGroups('global', 'country', columns)).toBe(1);
    expect(planGroups('nested', null, columns)).toBe(1);
    expect(planGroups('nested', 'region', columns)).toBe(1);
  });
});

describe('perGroupNote', () => {
  it('notes the fits per group on a nested run only', () => {
    expect(perGroupNote(10, 10)).toBe('1 per group');
    expect(perGroupNote(50, 10)).toBe('5 per group');
    expect(perGroupNote(5, 1)).toBeUndefined();
    expect(perGroupNote(260, 10)).toBe('26 per group');
    expect(perGroupNote(255, 10)).toBe('10 groups');
  });
});

/** A 3-country monthly panel with the roles a nested run needs. */
function seedPanel() {
  const countries = ['A', 'B', 'C'];
  const data = Array.from({ length: 120 }, (_, i) => ({
    date: `2020-${String((Math.floor(i / 3) % 12) + 1).padStart(2, '0')}-01`,
    country: countries[i % 3],
    x: i,
    y: i * 2,
  }));
  const store = useWorkflowStore.getState();
  store.resetWorkflow();
  store.addFile({
    id: 'panel',
    name: 'panel.csv',
    size: 1,
    rows: data.length,
    columns: 4,
    status: 'ready',
    parsedData: {
      data,
      columnInfo: [
        { name: 'date', type: 'date', uniqueCount: 12 },
        { name: 'country', type: 'categorical', uniqueCount: 3 },
        { name: 'x', type: 'numeric', uniqueCount: 120 },
        { name: 'y', type: 'numeric', uniqueCount: 120 },
      ],
    } as never,
    uploadedAt: new Date(),
  });
  store.setDataConfig({
    selectedFileId: 'panel',
    dateColumn: 'date',
    outcomeColumn: 'y',
    groupColumn: 'country',
  });
}

function addModel(type: string, tunables: string[] = []) {
  const def = getModelDefinition(type);
  if (!def) throw new Error(`${type} is missing from the model catalogue`);
  const store = useWorkflowStore.getState();
  const model = buildModelConfig(def, store.models);
  store.setModels([model]);
  for (const name of tunables) store.updateModelParam(model.id, name, { tune: true });
}

describe('getCappedFitInfo', () => {
  beforeEach(() => {
    seedPanel();
    addModel('linear_reg');
  });

  it('is one fit for one model with no cross-validation pass', () => {
    const store = useWorkflowStore.getState();
    store.setTimeSeriesSplitConfig({ cvEnabled: false });
    store.setCVConfig({ method: 'vfold_cv', params: {} });
    const info = useWorkflowStore.getState().getCappedFitInfo();
    expect(info).toMatchObject({ total: 1, folds: 1, groups: 1 });
  });

  it('is one fit per group on a nested run with no cross-validation pass', () => {
    const store = useWorkflowStore.getState();
    store.setTimeSeriesSplitConfig({ cvEnabled: false });
    store.setCVConfig({ method: 'vfold_cv', params: {} });
    store.setWorkflowSetConfig({ fitMode: 'nested' });
    const info = useWorkflowStore.getState().getCappedFitInfo();
    expect(info).toMatchObject({ total: 3, folds: 1, groups: 3 });
  });

  it('multiplies the walk-forward slices by the groups on a nested run', () => {
    const store = useWorkflowStore.getState();
    store.setTimeSeriesSplitConfig({ cvEnabled: true, slices: 4 });
    store.setWorkflowSetConfig({ fitMode: 'nested', cvFolds: 9 });
    const info = useWorkflowStore.getState().getCappedFitInfo();
    // 1 workflow × 4 slices × 3 groups; the tuning folds (9) play no part.
    expect(info).toMatchObject({ total: 12, folds: 4, groups: 3 });
  });

  it('leaves excluded groups out', () => {
    const store = useWorkflowStore.getState();
    store.setTimeSeriesSplitConfig({ cvEnabled: true, slices: 4 });
    store.setWorkflowSetConfig({ fitMode: 'nested' });
    store.setDataConfig({ excludedGroups: ['C'] });
    expect(useWorkflowStore.getState().getCappedFitInfo()).toMatchObject({ total: 8, groups: 2 });
  });

  it('does not multiply by the groups on a global or standard fit', () => {
    const store = useWorkflowStore.getState();
    store.setTimeSeriesSplitConfig({ cvEnabled: true, slices: 4 });
    store.setWorkflowSetConfig({ fitMode: 'global' });
    expect(useWorkflowStore.getState().getCappedFitInfo()).toMatchObject({ total: 4, groups: 1 });
  });

  it('counts a nested search once on pooled folds plus one refit per group', () => {
    addModel('boost_tree', ['trees']);
    const store = useWorkflowStore.getState();
    store.setTimeSeriesSplitConfig({ cvEnabled: true, slices: 5 });
    store.setWorkflowSetConfig({
      fitMode: 'nested',
      tuningMethod: 'grid',
      tuningGridSize: 10,
      enforceMaxGridSize: false,
    });
    // 10 grid points × 5 folds, searched once, then 1 workflow × 3 groups.
    expect(useWorkflowStore.getState().getCappedFitInfo()).toMatchObject({
      total: 53,
      folds: 5,
      groups: 3,
    });
  });
});
