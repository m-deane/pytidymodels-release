/**
 * A standard (pooled) fit on panel data: one model for every country. Its
 * stats carry the pooled scores (test under no group, train under "global"),
 * its test outputs carry the country, its train outputs do not. A country's
 * entry must show that country's own holdout score, recomputed from its test
 * rows, not the pooled test RMSE, and a missing train score is missing, not 0.
 */
import { describe, it, expect } from 'vitest';
import { aggregateModelStats } from '../resultsStore';
import type { OutputRow, StatRow, CoefficientRow } from '../../types/modelResults';

const WF = 'formula_1_linear_reg';

function out(group: string | undefined, split: 'train' | 'test', actuals: number, fitted: number): OutputRow {
  return {
    actuals,
    fitted,
    residuals: actuals - fitted,
    model_id: WF,
    model: 'linear_reg',
    wflow_id: WF,
    group,
    split,
  } as OutputRow;
}

function stat(group: string | null, split: string, metric: string, value: number): StatRow {
  return { model_id: WF, wflow_id: WF, model: 'linear_reg', group, split, metric, value } as unknown as StatRow;
}

describe('aggregateModelStats keeps pooled train/test scores off a group entry', () => {
  const outputs: OutputRow[] = [
    out(undefined, 'train', 100, 90),
    out(undefined, 'train', 110, 112),
    out('Denmark', 'test', 200, 196),
    out('Denmark', 'test', 210, 216),
    out('Algeria', 'test', 400, 390),
  ];
  const stats: StatRow[] = [
    stat('global', 'train', 'rmse', 7.21),
    stat(null, 'test', 'rmse', 207.17),
    stat(null, 'cv', 'rmse', 172.35),
  ];
  const result = aggregateModelStats(outputs, stats, [] as CoefficientRow[]);
  const denmark = result.find((m) => m.group === 'Denmark')!;
  const pooled = result.find((m) => m.group === undefined)!;

  it("scores a group's holdout on its own test rows", () => {
    // sqrt(((200-196)^2 + (210-216)^2) / 2) = sqrt(26)
    expect(denmark.test_rmse).toBeCloseTo(Math.sqrt(26), 10);
    expect(denmark.test_rmse_provenance).toBe('recomputed_holdout');
  });

  it('leaves a group without train rows or train stats undefined, not 0', () => {
    expect(denmark.train_rmse).toBeUndefined();
    expect(denmark.train_rsq).toBeUndefined();
  });

  it('still shares the model-level CV score of the pooled fit', () => {
    expect(denmark.cv_rmse).toBe(172.35);
  });

  it('keeps the pooled scores on the pooled entry', () => {
    expect(pooled.test_rmse).toBe(207.17);
    expect(pooled.test_rmse_provenance).toBe('holdout');
    expect(pooled.train_rmse).toBeCloseTo(Math.sqrt((100 + 4) / 2), 10);
  });
});
