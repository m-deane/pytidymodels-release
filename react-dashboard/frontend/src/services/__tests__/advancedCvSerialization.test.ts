/**
 * B2 regression: with walk-forward (cvEnabled) on, the five advanced py_rsample
 * split types must reach the backend as their own `type` with their own params,
 * not be flattened to time_series_cv. Existing types keep time_series_cv.
 */
import { describe, it, expect } from 'vitest';
import { convertToAPIConfig, type GenerationConfig } from '../workflowExecutionService';
import { ADVANCED_TIME_SERIES_CV } from '../../data/cvDefinitions';
import type { DataConfig, WorkflowSetConfig, TimeSeriesSplitConfig } from '../../store/workflowStore';

const dataConfig = {
  selectedFileId: 'file-123',
  columnRoles: [
    { column: 'y', role: 'outcome' },
    { column: 'x1', role: 'predictor' },
  ],
  dateColumn: 'date',
  outcomeColumn: 'y',
  groupColumn: null,
  excludedGroups: [],
  trainTestSplit: 0.8,
  splitType: 'time',
  nanHandling: { enabled: false },
} as unknown as DataConfig;

const workflowSetConfig = {
  name: 'r',
  mode: 'cross',
  fitMode: 'standard',
  cvFolds: 5,
  tuningMethod: 'none',
  metrics: ['rmse'],
  primaryMetric: 'rmse',
} as unknown as WorkflowSetConfig;

const ts = {
  trainTestSplit: 0.8,
  splitType: 'time',
  useExplicitDates: false,
  cvEnabled: true,
  initial: 100,
  assess: 30,
  skip: 0,
  slices: 5,
  cumulative: false,
  windowUnit: 'rows',
} as TimeSeriesSplitConfig;

function build(method: string, params: Record<string, unknown>) {
  const config = {
    dataConfig,
    recipes: [],
    models: [],
    workflowSetConfig,
    timeSeriesSplitConfig: ts,
    cvConfig: { method, params },
    parsedData: null,
    fileId: 'file-123',
  } as unknown as GenerationConfig;
  return convertToAPIConfig(config).cv as Record<string, unknown>;
}

describe('convertToAPIConfig — advanced CV types with walk-forward on', () => {
  const samples: Record<string, Record<string, unknown>> = {
    purged_cv: { v: 4, purge: 3, embargo: 2, drop_na_target: false },
    combinatorial_purged_cv: { n_groups: 7, k_test: 3, horizon: 5, embargo: 2, drop_na_target: true },
    walk_forward_cv: { rebalance: 'quarterly', embargo: 1, retrain_every: 2, min_train: 30, drop_na_target: true },
    sliding_index: { lookback: 120, assess_start: 2, assess_stop: 9, step: 5, skip: 1, complete: false, drop_na_target: true },
    sliding_period: { period: 'quarter', every: 2, lookback: 8, assess_start: 1, assess_stop: 2, step: 3, skip: 0, complete: true, drop_na_target: false },
  };

  it('covers every advanced definition', () => {
    expect(Object.keys(samples).sort()).toEqual(ADVANCED_TIME_SERIES_CV.map((d) => d.id).sort());
  });

  for (const [type, params] of Object.entries(samples)) {
    it(`sends type ${type} and its params`, () => {
      const cv = build(type, params);
      expect(cv.type).toBe(type);
      expect(cv.enabled).toBe(true);
      for (const [k, v] of Object.entries(params)) expect(cv[k]).toEqual(v);
    });
  }

  it('keeps time_series_cv for the existing walk-forward method', () => {
    const cv = build('time_series_cv', {});
    expect(cv.type).toBe('time_series_cv');
    expect(cv.initial).toBe(100);
  });

  it('keeps time_series_cv when a locked K-Fold id is stored while walk-forward is on', () => {
    expect(build('vfold_cv', { v: 5 }).type).toBe('time_series_cv');
  });
});
