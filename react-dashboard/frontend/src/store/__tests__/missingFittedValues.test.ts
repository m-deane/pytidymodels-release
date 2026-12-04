/**
 * A missing fitted value is missing, not a prediction of 0.
 *
 * Lag-based models (seasonal naive, recursive, window) have no fitted value for
 * their first training rows; the API sends `fitted: null`. The conversion used
 * to turn that into 0 and the train metrics were recomputed against the zeros:
 * a seasonal naive run on preem.csv showed train RMSE 63.07 where the server's
 * correct value was 49.59. The stored-run path kept the null, and
 * `actual - null` is the whole actual, so it produced the same wrong number.
 */

import { describe, it, expect } from 'vitest';
import { aggregateModelStats } from '../resultsStore';
import { convertFromAPIResponse } from '../../services/workflowExecutionService';
import { calculateMetric } from '../../utils/metricCalculations';
import type { OutputRow, StatRow, CoefficientRow } from '../../types/modelResults';

const CONFIG = {
  recipes: [],
  models: [],
  workflowSetConfig: {},
} as unknown as Parameters<typeof convertFromAPIResponse>[3];

const base = { model_id: 'm', model: 'naive_reg', wflow_id: 'wf1' };

// Two unfitted lead-in rows, then three fitted rows with errors 1, -1, 2.
const API_ROWS = [
  { ...base, date: '2024-01-01', actuals: 100, fitted: null, forecast: null, residuals: null, split: 'train' },
  { ...base, date: '2024-01-02', actuals: 110, fitted: null, forecast: null, residuals: null, split: 'train' },
  { ...base, date: '2024-01-03', actuals: 105, fitted: 104, forecast: 104, residuals: 1, split: 'train' },
  { ...base, date: '2024-01-04', actuals: 108, fitted: 109, forecast: 109, residuals: -1, split: 'train' },
  { ...base, date: '2024-01-05', actuals: 112, fitted: 110, forecast: 110, residuals: 2, split: 'train' },
];
const RMSE = Math.sqrt((1 + 1 + 4) / 3);
const MAE = (1 + 1 + 2) / 3;

describe('missing fitted values', () => {
  it('the conversion keeps a null fitted and forecast as NaN', () => {
    const { outputs } = convertFromAPIResponse(API_ROWS, [], [], CONFIG);
    expect(outputs).toHaveLength(5);
    expect(outputs[0].fitted).toBeNaN();
    expect(outputs[0].forecast).toBeNaN();
    expect(outputs[1].fitted).toBeNaN();
    expect(outputs[2].fitted).toBe(104);
    expect(outputs[2].forecast).toBe(104);
    expect(outputs.filter((o) => o.fitted === 0)).toHaveLength(0);
  });

  it('a live run scores only the fitted rows', () => {
    const { modelStats } = convertFromAPIResponse(API_ROWS, [], [], CONFIG);
    expect(modelStats).toHaveLength(1);
    expect(modelStats[0].train_rmse).toBeCloseTo(RMSE, 9);
    expect(modelStats[0].train_mae).toBeCloseTo(MAE, 9);
  });

  it('a stored run, whose rows keep fitted: null, scores only the fitted rows', () => {
    const rows = API_ROWS as unknown as OutputRow[];
    const stats = aggregateModelStats(rows, [] as StatRow[], [] as CoefficientRow[]);
    expect(stats[0].train_rmse).toBeCloseTo(RMSE, 9);
    expect(stats[0].train_mae).toBeCloseTo(MAE, 9);
  });

  it('calculateMetric skips a null prediction instead of reading it as 0', () => {
    const actuals = [100, 105, 108];
    const fitted = [null, 104, 109] as unknown as number[];
    expect(calculateMetric(actuals, fitted, 'rmse')).toBeCloseTo(1, 9);
    expect(calculateMetric(actuals, fitted, 'mae')).toBeCloseTo(1, 9);
  });

  it('falls back to the server stat when no training row has a fitted value', () => {
    const rows = API_ROWS.slice(0, 2) as unknown as OutputRow[];
    const stats: StatRow[] = [
      { metric: 'rmse', value: 7.5, split: 'train', ...base } as StatRow,
    ];
    const out = aggregateModelStats(rows, stats, [] as CoefficientRow[]);
    expect(out[0].train_rmse).toBeCloseTo(7.5, 9);
  });
});
