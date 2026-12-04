/**
 * MetricHeatmap on a nested run: every row names its group, and percentile
 * colours compare models within the same group only (groups are separate
 * series, often on different scales).
 */
import { describe, expect, it } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MetricHeatmap } from '../MetricHeatmap';
import type { RankedModel } from '../../../types/modelResults';

const BEST = '#10b981';
const WORST = '#ef4444';

function model(id: string, group: string | undefined, test_rmse: number, rank: number): RankedModel {
  return {
    model_id: `${id} | ${id}`,
    model: id,
    wflow_id: `formula_1_${id}`,
    group,
    rank,
    rank_score: 1 / rank,
    test_rmse,
  };
}

/** Background colour of the Test RMSE cell in the row whose group cell reads `group`. */
function rmseColour(group: string, modelName: string): string {
  const row = screen
    .getAllByRole('row')
    .find((r) => within(r).queryByText(group, { exact: true }) && within(r).queryByText(modelName, { exact: true }));
  if (!row) throw new Error(`no row for ${modelName} in ${group}`);
  const header = screen.getAllByRole('columnheader');
  const idx = header.findIndex((h) => h.textContent?.includes('Test RMSE'));
  const cell = within(row).getAllByRole('cell')[idx];
  return (cell.querySelector('span') as HTMLElement).style.backgroundColor;
}

function hexToRgb(hex: string): string {
  const n = parseInt(hex.slice(1), 16);
  return `rgb(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255})`;
}

describe('MetricHeatmap groups', () => {
  // Denmark's series is ten times Algeria's scale: pooled percentiles would
  // colour both Denmark rows worse than both Algeria rows.
  const models = [
    model('linear_reg', 'Algeria', 2, 1),
    model('rand_forest', 'Algeria', 3, 2),
    model('linear_reg', 'Denmark', 25, 4),
    model('rand_forest', 'Denmark', 20, 3),
  ];

  it('labels every row with its group', () => {
    render(<MetricHeatmap models={models} />);
    expect(screen.getByRole('columnheader', { name: 'Group' })).toBeInTheDocument();
    const body = screen.getAllByRole('rowgroup')[1];
    for (const country of ['Algeria', 'Denmark']) {
      expect(within(body).getAllByRole('row').filter((r) => within(r).queryByText(country))).toHaveLength(2);
    }
    expect(screen.getByText('Colours compare models within the same group.')).toBeInTheDocument();
  });

  it('gives the best model of each group the best percentile colour', () => {
    render(<MetricHeatmap models={models} />);
    expect(rmseColour('Algeria', 'linear_reg')).toBe(hexToRgb(BEST));
    expect(rmseColour('Algeria', 'rand_forest')).toBe(hexToRgb(WORST));
    expect(rmseColour('Denmark', 'rand_forest')).toBe(hexToRgb(BEST));
    expect(rmseColour('Denmark', 'linear_reg')).toBe(hexToRgb(WORST));
  });

  it('shows no Group column on a run without groups', () => {
    render(<MetricHeatmap models={[model('linear_reg', undefined, 2, 1), model('rand_forest', undefined, 3, 2)]} />);
    expect(screen.queryByRole('columnheader', { name: 'Group' })).not.toBeInTheDocument();
    expect(screen.queryByText('Colours compare models within the same group.')).not.toBeInTheDocument();
  });
});
