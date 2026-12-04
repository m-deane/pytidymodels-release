/**
 * Metrics by Aggregation: with grouping off, each (model, group) series of a
 * nested run keeps its own row instead of being pooled into one per model.
 * Rows without a real group (standard runs, or groups averaged away by
 * Grouped Analysis) still give one row per model.
 */
import { describe, expect, it } from 'vitest';
import { useResultsStore } from '../resultsStore';
import type { OutputRow } from '../../types/modelResults';

const LINEAR = 'formula_1_linear_reg | linear_reg';
const FOREST = 'formula_1_rand_forest | rand_forest';

function row(model_id: string, group: string | undefined, date: string, actuals: number, fitted: number): OutputRow {
  return {
    date,
    actuals,
    fitted,
    residuals: actuals - fitted,
    model_id,
    model: model_id.split(' | ')[1],
    wflow_id: model_id.split(' | ')[0],
    group,
    split: 'test',
  };
}

describe('aggregateByPeriod keys', () => {
  it('gives one key per (model, group) for grouped rows', () => {
    const rows = [
      row(LINEAR, 'Algeria', '2020-01-15', 10, 9),
      row(LINEAR, 'Denmark', '2020-01-15', 100, 90),
      row(FOREST, 'Algeria', '2020-01-15', 10, 11),
      row(FOREST, 'Denmark', '2020-01-15', 100, 101),
    ];
    const out = useResultsStore.getState().aggregateByPeriod(rows, 'month', 'rmse');
    expect(Object.keys(out).sort()).toEqual([
      `${LINEAR}::Algeria`,
      `${LINEAR}::Denmark`,
      `${FOREST}::Algeria`,
      `${FOREST}::Denmark`,
    ]);
    // Each series is scored on its own rows, not pooled with the other group.
    expect(out[`${LINEAR}::Algeria`]['01']).toBeCloseTo(1);
    expect(out[`${LINEAR}::Denmark`]['01']).toBeCloseTo(10);
  });

  it('gives one key per model for rows without a group', () => {
    const rows = [
      row(LINEAR, undefined, '2020-01-15', 10, 9),
      row(LINEAR, undefined, '2020-02-15', 12, 12),
      row(FOREST, undefined, '2020-01-15', 10, 11),
    ];
    const out = useResultsStore.getState().aggregateByPeriod(rows, 'month', 'rmse');
    expect(Object.keys(out).sort()).toEqual([LINEAR, FOREST]);
  });

  it('treats the global group aliases as no group', () => {
    const rows = [row(LINEAR, '-', '2020-01-15', 10, 9), row(FOREST, 'global', '2020-01-15', 10, 11)];
    const out = useResultsStore.getState().aggregateByPeriod(rows, 'month', 'rmse');
    expect(Object.keys(out).sort()).toEqual([LINEAR, FOREST]);
  });
});
