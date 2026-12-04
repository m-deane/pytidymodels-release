/**
 * Saved runs from before the CV ids were aligned: a global fit's outputs are
 * keyed by the bare workflow id ("wf") while its CV rows carry
 * "wf | linear_reg". Those CV rows must fold into the real model/group entry,
 * not appear as extra "wf | linear_reg::<group>" entries in the selector.
 */
import { describe, it, expect } from 'vitest';
import { aggregateModelStats } from '../resultsStore';
import type { OutputRow, StatRow, CoefficientRow } from '../../types/modelResults';

const WF = 'formula_1_linear_reg';

function out(group: string, split: 'train' | 'test', actuals: number, fitted: number): OutputRow {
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

function cvStat(group: string, metric: string, value: number): StatRow {
  return {
    model_id: `${WF} | linear_reg`,
    wflow_id: WF,
    model: 'linear_reg',
    group,
    metric,
    value,
    split: 'cv',
  } as unknown as StatRow;
}

describe('aggregateModelStats folds CV-only "<wflow> | <type>" ids into the output id', () => {
  it('lists each model/group once and attaches cv_rmse to it', () => {
    const outputs: OutputRow[] = [
      out('Algeria', 'train', 10, 9),
      out('Algeria', 'test', 12, 11),
      out('Denmark', 'train', 20, 21),
      out('Denmark', 'test', 22, 23),
    ];
    const stats: StatRow[] = [
      cvStat('Algeria', 'rmse', 1.25),
      cvStat('Denmark', 'rmse', 2.5),
    ];

    const result = aggregateModelStats(outputs, stats, [] as CoefficientRow[]);
    const keys = result.map((m) => (m.group ? `${m.model_id}::${m.group}` : m.model_id)).sort();
    expect(keys).toEqual([`${WF}::Algeria`, `${WF}::Denmark`]);

    const byGroup = Object.fromEntries(result.map((m) => [m.group, m]));
    expect(byGroup.Algeria.cv_rmse).toBe(1.25);
    expect(byGroup.Denmark.cv_rmse).toBe(2.5);
  });

  it('leaves runs without outputs untouched', () => {
    const stats: StatRow[] = [cvStat('Algeria', 'rmse', 1.25)];
    const result = aggregateModelStats([], stats, [] as CoefficientRow[]);
    expect(result.map((m) => m.model_id)).toEqual([`${WF} | linear_reg`]);
  });
});
