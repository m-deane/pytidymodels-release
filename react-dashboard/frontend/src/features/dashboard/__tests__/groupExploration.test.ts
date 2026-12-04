/**
 * GAP-04 / UX-4 regression test — grouped/nested Data Exploration must compute
 * REAL per-group summary statistics from persisted fit outputs, with NaN-safe
 * handling (groups lacking ground-truth actuals report null, never coerced 0).
 */
import { describe, it, expect } from 'vitest';
import { computeGroupExploration } from '../explorationStats';
import type { OutputRow } from '../../../types/modelResults';

function row(partial: Partial<OutputRow>): OutputRow {
  return {
    actuals: NaN,
    fitted: NaN,
    residuals: NaN,
    model_id: 'm',
    model: 'linear_reg',
    wflow_id: 'wf',
    split: 'train',
    ...partial,
  } as OutputRow;
}

describe('computeGroupExploration', () => {
  it('groups observations and counts train/test splits', () => {
    const outputs = [
      row({ group: 'A', split: 'train', actuals: 10, fitted: 9 }),
      row({ group: 'A', split: 'test', actuals: 12, fitted: 11 }),
      row({ group: 'B', split: 'train', actuals: 5, fitted: 6 }),
    ];
    const stats = computeGroupExploration(outputs);
    expect(stats.map((s) => s.group)).toEqual(['A', 'B']); // sorted
    const a = stats.find((s) => s.group === 'A')!;
    expect(a.n_obs).toBe(2);
    expect(a.n_train).toBe(1);
    expect(a.n_test).toBe(1);
  });

  it('computes real mean/min/max from actuals', () => {
    const outputs = [
      row({ group: 'A', actuals: 2, fitted: 2 }),
      row({ group: 'A', actuals: 4, fitted: 4 }),
      row({ group: 'A', actuals: 6, fitted: 6 }),
    ];
    const a = computeGroupExploration(outputs)[0];
    expect(a.mean_actual).toBeCloseTo(4, 10);
    expect(a.min_actual).toBe(2);
    expect(a.max_actual).toBe(6);
    expect(a.n_actuals).toBe(3);
  });

  it('computes RMSE/MAE from residual pairs', () => {
    // errors: 1, -1, 1 → sq: 1,1,1 → rmse=1 ; abs: 1,1,1 → mae=1
    const outputs = [
      row({ group: 'A', actuals: 10, fitted: 9 }),
      row({ group: 'A', actuals: 10, fitted: 11 }),
      row({ group: 'A', actuals: 10, fitted: 9 }),
    ];
    const a = computeGroupExploration(outputs)[0];
    expect(a.rmse).toBeCloseTo(1, 10);
    expect(a.mae).toBeCloseTo(1, 10);
  });

  it('reports null (never 0) when a group has no real actuals', () => {
    const outputs = [
      // forecast-only rows: null/NaN actuals
      row({ group: 'A', split: 'forecast', actuals: NaN, fitted: 7 }),
      row({ group: 'A', split: 'forecast', actuals: NaN, fitted: 8 }),
    ];
    const a = computeGroupExploration(outputs)[0];
    expect(a.n_obs).toBe(2);
    expect(a.n_actuals).toBe(0);
    expect(a.mean_actual).toBeNull();
    expect(a.rmse).toBeNull();
    expect(a.mae).toBeNull();
  });

  it('derives a date range only from rows that carry a date', () => {
    const outputs = [
      row({ group: 'A', date: '2020-03-01', actuals: 1, fitted: 1 }),
      row({ group: 'A', date: '2020-01-01', actuals: 2, fitted: 2 }),
      row({ group: 'A', actuals: 3, fitted: 3 }), // no date
    ];
    const a = computeGroupExploration(outputs)[0];
    expect(a.date_start).toBe('2020-01-01');
    expect(a.date_end).toBe('2020-03-01');
  });

  it('labels rows without a group as "(ungrouped)"', () => {
    const outputs = [row({ actuals: 1, fitted: 1 })];
    const stats = computeGroupExploration(outputs);
    expect(stats[0].group).toBe('(ungrouped)');
  });
});
