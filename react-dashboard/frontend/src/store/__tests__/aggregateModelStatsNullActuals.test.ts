/**
 * UX-1 regression: prediction-only rows must NOT pollute recomputed test metrics.
 *
 * The backend emits null actuals/residuals for forecast / global-fit test splits
 * that genuinely lack ground truth. Those nulls are converted to NaN (not coerced
 * to 0) in workflowExecutionService.convertFromAPIResponse, and aggregateModelStats
 * must:
 *   1. exclude NaN actuals from calculateMetric (no spurious 0 actuals), and
 *   2. prefer the authoritative backend stat when the test split has NO real
 *      actuals, instead of recomputing a distorted value from zeros.
 *
 * Fail-before: with `|| 0` coercion + unconditional recompute, the test split's
 * RMSE was computed from (0 - fitted) pairs, producing a large fabricated error
 * that overrode the backend stat and distorted ranking.
 */

import { describe, it, expect } from 'vitest';
import { aggregateModelStats } from '../resultsStore';
import { convertFromAPIResponse } from '../../services/workflowExecutionService';
import type { OutputRow, StatRow, CoefficientRow } from '../../types/modelResults';

function mkOutput(partial: Partial<OutputRow>): OutputRow {
  return {
    actuals: NaN,
    fitted: 0,
    residuals: NaN,
    model_id: 'linear_reg_sklearn',
    model: 'linear_reg',
    wflow_id: 'wf1',
    split: 'train',
    ...partial,
  } as OutputRow;
}

describe('UX-1: aggregateModelStats null/NaN actual handling', () => {
  it('prefers the backend test stat when the test split has no real actuals', () => {
    // Train split has real actuals; test split is prediction-only (NaN actuals).
    const outputs: OutputRow[] = [
      mkOutput({ split: 'train', actuals: 10, fitted: 9 }),
      mkOutput({ split: 'train', actuals: 20, fitted: 21 }),
      // Prediction-only test rows: backend sent null -> stored as NaN.
      mkOutput({ split: 'test', actuals: NaN, fitted: 100 }),
      mkOutput({ split: 'test', actuals: NaN, fitted: 200 }),
    ];

    // Authoritative backend test RMSE (small, the real model error).
    const stats: StatRow[] = [
      { metric: 'rmse', value: 1.5, split: 'test', model_id: 'linear_reg_sklearn', model: 'linear_reg', wflow_id: 'wf1' },
    ];

    const result = aggregateModelStats(outputs, stats, [] as CoefficientRow[]);
    expect(result).toHaveLength(1);

    // Must equal the backend stat (1.5), NOT a value recomputed from
    // (0 - 100) / (0 - 200) zero-coerced pairs (which would be ~158).
    expect(result[0].test_rmse).toBeCloseTo(1.5, 6);
  });

  it('recomputes test metrics from real actuals when they exist', () => {
    const outputs: OutputRow[] = [
      mkOutput({ split: 'train', actuals: 10, fitted: 10 }),
      mkOutput({ split: 'test', actuals: 10, fitted: 12 }),
      mkOutput({ split: 'test', actuals: 20, fitted: 18 }),
    ];
    // RMSE of [(10-12), (20-18)] = sqrt((4+4)/2) = 2.
    const result = aggregateModelStats(outputs, [] as StatRow[], [] as CoefficientRow[]);
    expect(result[0].test_rmse).toBeCloseTo(2, 6);
  });

  it('does not let a single NaN actual inflate the metric (filters NaN pairs)', () => {
    const outputs: OutputRow[] = [
      mkOutput({ split: 'test', actuals: 10, fitted: 11 }),
      // This row has no ground truth and must be dropped, not treated as 0.
      mkOutput({ split: 'test', actuals: NaN, fitted: 9999 }),
      mkOutput({ split: 'test', actuals: 30, fitted: 29 }),
    ];
    // RMSE over the two real pairs only = sqrt((1+1)/2) = 1.
    const result = aggregateModelStats(outputs, [] as StatRow[], [] as CoefficientRow[]);
    expect(result[0].test_rmse).toBeCloseTo(1, 6);
  });

  it('keeps a genuine recomputed zero and does not invent a zero when nothing was scored', () => {
    const perfect: OutputRow[] = [
      mkOutput({ split: 'test', actuals: 4, fitted: 4 }),
      mkOutput({ split: 'test', actuals: 9, fitted: 9 }),
    ];
    const perfectStats = aggregateModelStats(perfect, [] as StatRow[], [] as CoefficientRow[]);
    expect(perfectStats[0].test_rmse).toBe(0);
    expect(perfectStats[0].test_rmse_provenance).toBe('recomputed_holdout');

    const missing = aggregateModelStats([] as OutputRow[], [] as StatRow[], [] as CoefficientRow[]);
    expect(missing).toHaveLength(0);

    const namedButUnscored = aggregateModelStats(
      [] as OutputRow[],
      [{ metric: 'engine', value: 'sklearn', model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1' } as StatRow],
      [] as CoefficientRow[],
    );
    expect(namedButUnscored[0].test_rmse).toBeNull();
    expect(namedButUnscored[0].test_rmse_provenance).toBe('missing');
  });

  it('train metrics fall back to backend stat when train actuals are all NaN', () => {
    const outputs: OutputRow[] = [
      mkOutput({ split: 'train', actuals: NaN, fitted: 5 }),
      mkOutput({ split: 'train', actuals: NaN, fitted: 6 }),
    ];
    const stats: StatRow[] = [
      { metric: 'rmse', value: 0.7, split: 'train', model_id: 'linear_reg_sklearn', model: 'linear_reg', wflow_id: 'wf1' },
    ];
    const result = aggregateModelStats(outputs, stats, [] as CoefficientRow[]);
    expect(result[0].train_rmse).toBeCloseTo(0.7, 6);
  });
});

// ---------------------------------------------------------------------------
// Full-chain test: the converter must NOT coerce null actuals to 0.
// This is the fail-before / pass-after for the root cause: with the old
// `(o.actuals as number) || 0`, a JSON null became a literal 0, which then
// fed calculateMetric and produced a fabricated test RMSE that overrode the
// authoritative backend stat.
// ---------------------------------------------------------------------------
describe('UX-1: convertFromAPIResponse preserves null actuals', () => {
  // Minimal GenerationConfig shape consumed by convertFromAPIResponse.
  const minimalConfig = {
    workflowSetConfig: {
      name: 'test-run',
      cvFolds: 5,
      tuningMethod: 'grid',
      metrics: ['rmse'],
    },
    models: [{ id: 'm1', type: 'linear_reg', enabled: true }],
  } as unknown as Parameters<typeof convertFromAPIResponse>[3];

  it('maps null actuals/residuals to NaN, not 0', () => {
    const apiOutputs = [
      { actuals: 10, fitted: 9, residuals: 1, split: 'train', model_id: 'linear_reg_sklearn', model: 'linear_reg', wflow_id: 'wf1' },
      // Prediction-only row: backend sends null ground truth.
      { actuals: null, fitted: 100, residuals: null, split: 'test', model_id: 'linear_reg_sklearn', model: 'linear_reg', wflow_id: 'wf1' },
    ];

    const result = convertFromAPIResponse(apiOutputs, [], [], minimalConfig);

    const testRow = result.outputs.find((o) => o.split === 'test')!;
    expect(Number.isNaN(testRow.actuals)).toBe(true);
    expect(Number.isNaN(testRow.residuals)).toBe(true);
    // Critically: not coerced to 0.
    expect(testRow.actuals).not.toBe(0);
  });

  it('aggregated test RMSE equals the backend stat when test actuals are null', () => {
    const apiOutputs = [
      { actuals: 10, fitted: 10, residuals: 0, split: 'train', model_id: 'linear_reg_sklearn', model: 'linear_reg', wflow_id: 'wf1' },
      { actuals: null, fitted: 100, residuals: null, split: 'test', model_id: 'linear_reg_sklearn', model: 'linear_reg', wflow_id: 'wf1' },
      { actuals: null, fitted: 200, residuals: null, split: 'test', model_id: 'linear_reg_sklearn', model: 'linear_reg', wflow_id: 'wf1' },
    ];
    const apiStats = [
      { metric: 'rmse', value: 2.25, split: 'test', model_id: 'linear_reg_sklearn', model: 'linear_reg', wflow_id: 'wf1' },
    ];

    const result = convertFromAPIResponse(apiOutputs, [], apiStats, minimalConfig);
    const ms = result.modelStats.find((m) => m.model_id === 'linear_reg_sklearn')!;

    // Must equal the backend stat (2.25), NOT a value recomputed from
    // (0 - 100)/(0 - 200) coerced-zero pairs (~158).
    expect(ms.test_rmse).toBeCloseTo(2.25, 6);
  });
});

// ---------------------------------------------------------------------------
// Group-filter regression: stats with NO model_id (CV-summary / rank rows, or
// grouped runs with no per-row outputs) must still aggregate into per-(workflow,
// group) model entries that carry their group. Otherwise the dashboard offers
// the group/country filter options (built from stats.group) but shows ZERO
// models under any group — "no models for any of the countries".
// Fail-before: aggregateModelStats requires model_id for its composite keys, so
// model_id-less stats were dropped entirely -> empty model list.
// ---------------------------------------------------------------------------
describe('group-filter: stats without model_id still produce grouped models', () => {
  it('falls back to wflow_id so grouped model entries are not dropped', () => {
    // No outputs; stats carry group + model + wflow_id but NO model_id.
    const stats = [
      { wflow_id: 'formula_1_linear_reg', model: 'linear_reg', group: 'Italy', metric: 'rmse', value: 1.2, split: 'test' },
      { wflow_id: 'formula_1_rand_forest', model: 'rand_forest', group: 'Italy', metric: 'rmse', value: 0.9, split: 'test' },
      { wflow_id: 'formula_1_linear_reg', model: 'linear_reg', group: 'Germany', metric: 'rmse', value: 1.5, split: 'test' },
      { wflow_id: 'formula_1_rand_forest', model: 'rand_forest', group: 'Germany', metric: 'rmse', value: 1.1, split: 'test' },
    ] as unknown as StatRow[];

    const result = aggregateModelStats([] as OutputRow[], stats, [] as CoefficientRow[]);

    // One entry per (wflow_id, group): 2 models x 2 groups = 4 (was 0 before the fix).
    expect(result).toHaveLength(4);
    // Every entry carries its group, so the group filter can match it.
    expect(result.every((m) => !!m.group)).toBe(true);
    // Filtering by a group yields that group's models.
    const italy = result.filter((m) => m.group === 'Italy');
    expect(italy).toHaveLength(2);
    expect(italy.map((m) => m.model).sort()).toEqual(['linear_reg', 'rand_forest']);
  });

  it('does not change behaviour when model_id is present', () => {
    const stats = [
      { wflow_id: 'wf1', model_id: 'wf1 | linear_reg', model: 'linear_reg', group: 'Italy', metric: 'rmse', value: 1.0, split: 'test' },
    ] as unknown as StatRow[];
    const result = aggregateModelStats([] as OutputRow[], stats, [] as CoefficientRow[]);
    expect(result).toHaveLength(1);
    expect(result[0].model_id).toBe('wf1 | linear_reg');
    expect(result[0].group).toBe('Italy');
  });

  it('displays the CV-summary mean when stats carry `mean` instead of `value`', () => {
    // Rank-summary rows: the metric lives in `mean` (n folds), value/split null.
    const stats = [
      { wflow_id: 'wf_lin', model: 'linear_reg', group: 'Italy', metric: 'rmse', value: null, mean: 150.5, std: 23.3, n: 3, split: null },
      { wflow_id: 'wf_lin', model: 'linear_reg', group: 'Italy', metric: 'mae', value: null, mean: 122.6, std: 35.3, n: 3, split: null },
    ] as unknown as StatRow[];
    const result = aggregateModelStats([] as OutputRow[], stats, [] as CoefficientRow[]);
    expect(result).toHaveLength(1);
    // A null-split mean is a CV summary, not a holdout Test score.
    expect(result[0].test_rmse).toBeNull();
    expect(result[0].test_rmse_provenance).toBe('cv_mean');
    expect(result[0].cv_rmse).toBeCloseTo(150.5, 3);
    expect(result[0].test_mae).toBeNull();
    expect(result[0].cv_mae).toBeCloseTo(122.6, 3);
  });

  it('still prefers a real `value` over `mean` when both are present', () => {
    const stats = [
      { wflow_id: 'wf1', model_id: 'wf1 | m', model: 'm', group: 'Italy', metric: 'rmse', value: 2.0, mean: 999, split: 'test' },
    ] as unknown as StatRow[];
    const result = aggregateModelStats([] as OutputRow[], stats, [] as CoefficientRow[]);
    expect(result[0].test_rmse).toBeCloseTo(2.0, 6);
  });
});
