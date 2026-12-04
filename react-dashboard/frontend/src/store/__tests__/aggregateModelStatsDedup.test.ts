/**
 * C4 regression: a single-model run must NOT render as two models.
 *
 * A standard (non-grouped) run emits its one series under interchangeable
 * "global" labels: the output rows carry group '-' while the stats dataframe
 * carries group 'global' (CV-summary rows may carry null). Before the fix,
 * aggregateModelStats keyed on those raw group strings and produced TWO rows
 * for the same wflow_id — one recomputed client-side from outputs, one derived
 * from stats — with conflicting Test RMSE / R². This undermined the
 * leaderboard's "never fabricated" trust promise.
 *
 * The fix unifies the global-group aliases ('-' / null / 'global') into a
 * single canonical group and prefers the server split='test' stat over the
 * client recompute, so the single model renders once with consistent metrics.
 *
 * Fail-before: result.length === 2 with test_rmse 7.00 vs 7.45.
 * Pass-after: result.length === 1 with the server-emitted test_rmse.
 */

import { describe, it, expect } from 'vitest';
import { aggregateModelStats } from '../resultsStore';
import type { OutputRow, StatRow, CoefficientRow } from '../../types/modelResults';

function mkOutput(partial: Partial<OutputRow>): OutputRow {
  return {
    actuals: NaN,
    fitted: 0,
    residuals: NaN,
    model_id: 'recipe_1_linear_reg',
    model: 'linear_reg',
    wflow_id: 'recipe_1_linear_reg',
    group: '-',
    split: 'train',
    ...partial,
  } as OutputRow;
}

describe('C4: aggregateModelStats deduplicates global-group aliases', () => {
  it('collapses outputs(group "-") + stats(group "global") into one model', () => {
    // Outputs use group '-' (the executor's default for ungrouped runs).
    const outputs: OutputRow[] = [
      mkOutput({ split: 'train', actuals: 10, fitted: 9, group: '-' }),
      mkOutput({ split: 'train', actuals: 20, fitted: 21, group: '-' }),
      mkOutput({ split: 'test', actuals: 30, fitted: 37, group: '-' }),
      mkOutput({ split: 'test', actuals: 40, fitted: 47, group: '-' }),
    ];

    // Stats carry the SAME wflow under group 'global' with an authoritative
    // server test RMSE that differs from the client recompute.
    const stats: StatRow[] = [
      { metric: 'rmse', value: 7.45, split: 'test', group: 'global', model_id: 'recipe_1_linear_reg', model: 'linear_reg', wflow_id: 'recipe_1_linear_reg' },
      { metric: 'r_squared', value: 0.98, split: 'test', group: 'global', model_id: 'recipe_1_linear_reg', model: 'linear_reg', wflow_id: 'recipe_1_linear_reg' },
    ] as unknown as StatRow[];

    const result = aggregateModelStats(outputs, stats, [] as CoefficientRow[]);

    // Exactly ONE row — not the duplicate "2 models" artifact.
    expect(result).toHaveLength(1);

    const row = result[0];
    expect(row.wflow_id).toBe('recipe_1_linear_reg');
    // The authoritative server test RMSE wins (7.45), not the client recompute
    // from the (30,40) vs (37,47) pairs.
    expect(row.test_rmse).toBeCloseTo(7.45, 6);
    expect(row.test_rsq).toBeCloseTo(0.98, 6);
    // Train metrics still recompute from outputs (both split rows are present).
    expect(row.n_obs_train).toBe(2);
    expect(row.n_obs_test).toBe(2);
  });

  it('unifies a null-group stat with a "-"-group output for the same model', () => {
    const outputs: OutputRow[] = [
      mkOutput({ split: 'test', actuals: 5, fitted: 6, group: '-' }),
    ];
    const stats: StatRow[] = [
      { metric: 'rmse', value: 1.0, split: 'test', group: undefined, model_id: 'recipe_1_linear_reg', model: 'linear_reg', wflow_id: 'recipe_1_linear_reg' },
    ] as unknown as StatRow[];

    const result = aggregateModelStats(outputs, stats, [] as CoefficientRow[]);
    expect(result).toHaveLength(1);
    expect(result[0].test_rmse).toBeCloseTo(1.0, 6);
  });

  it('does NOT collapse genuine panel groups', () => {
    // Real per-group series (country names) must stay distinct.
    const stats: StatRow[] = [
      { metric: 'rmse', value: 1.2, split: 'test', group: 'Italy', model_id: 'wf | linear_reg', model: 'linear_reg', wflow_id: 'wf' },
      { metric: 'rmse', value: 1.5, split: 'test', group: 'Germany', model_id: 'wf | linear_reg', model: 'linear_reg', wflow_id: 'wf' },
    ] as unknown as StatRow[];

    const result = aggregateModelStats([] as OutputRow[], stats, [] as CoefficientRow[]);
    expect(result).toHaveLength(2);
    expect(result.map((r) => r.group).sort()).toEqual(['Germany', 'Italy']);
  });
});
