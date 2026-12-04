/**
 * Grouped Analysis averages a nested run's groups into one series per model
 * and keeps the ranked model_id, so panels that match outputs to ranked models
 * by model_id (Metrics by Aggregation among them) still find their rows.
 */
import { describe, expect, it } from 'vitest';
import { averageOutputsAcrossGroups } from '../groupedOutputs';
import type { OutputRow } from '../../../../types/modelResults';

const MODEL = 'formula_1_linear_reg | linear_reg';

function row(group: string, date: string, split: 'train' | 'test', actuals: number, fitted: number): OutputRow {
  return {
    date,
    actuals,
    fitted,
    residuals: actuals - fitted,
    model_id: MODEL,
    model: 'linear_reg',
    wflow_id: 'formula_1_linear_reg',
    group,
    split,
  };
}

describe('averageOutputsAcrossGroups', () => {
  const rows: OutputRow[] = [
    row('Algeria', '2020-01-01', 'train', 10, 8),
    row('Denmark', '2020-01-01', 'train', 30, 34),
    row('Algeria', '2020-02-01', 'train', 12, 12),
    row('Denmark', '2020-02-01', 'train', 20, 18),
    row('Algeria', '2020-02-01', 'test', 14, 13),
    row('Denmark', '2020-02-01', 'test', 40, 41),
  ];

  it('keeps the composite model_id instead of rewriting it to the workflow id', () => {
    const out = averageOutputsAcrossGroups(rows);
    expect(out.every((r) => r.model_id === MODEL)).toBe(true);
  });

  it('averages actuals, fitted and residuals per date and split, and clears group', () => {
    const out = averageOutputsAcrossGroups(rows);
    expect(out).toHaveLength(3);
    const jan = out.find((r) => r.date === '2020-01-01' && r.split === 'train')!;
    expect(jan.actuals).toBe(20);
    expect(jan.fitted).toBe(21);
    expect(jan.residuals).toBe(-1);
    expect(jan.group).toBeUndefined();
    const febTest = out.find((r) => r.date === '2020-02-01' && r.split === 'test')!;
    expect(febTest.actuals).toBe(27);
    expect(febTest.fitted).toBe(27);
    const febTrain = out.find((r) => r.date === '2020-02-01' && r.split === 'train')!;
    expect(febTrain.actuals).toBe(16);
  });

  it('keeps different models apart', () => {
    const other = rows.map((r) => ({ ...r, model_id: 'formula_1_rand_forest | rand_forest' }));
    const out = averageOutputsAcrossGroups([...rows, ...other]);
    expect(out).toHaveLength(6);
    expect(new Set(out.map((r) => r.model_id)).size).toBe(2);
  });
});
