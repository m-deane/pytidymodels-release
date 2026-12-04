/**
 * MetricHeatmap columns: only metrics some row has, and the test columns by
 * default when the run has both train and test metrics (the split selector
 * shows train or both), so the table fits its card.
 */
import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MetricHeatmap } from '../MetricHeatmap';
import type { RankedModel } from '../../../types/modelResults';

function model(id: string, rank: number): RankedModel {
  return {
    model_id: `${id} | ${id}`,
    model: id,
    wflow_id: `formula_1_${id}`,
    rank,
    rank_score: 1 / rank,
    train_rmse: rank,
    test_rmse: rank + 1,
    train_mae: rank / 2,
    test_mae: rank,
    durbin_watson: 1.9,
  } as RankedModel;
}

const headers = () => screen.getAllByRole('columnheader').map((h) => h.textContent?.trim());

describe('MetricHeatmap columns', () => {
  const models = [model('linear_reg', 1), model('rand_forest', 2)];

  it('shows the test columns and model diagnostics by default, and no empty column', () => {
    render(<MetricHeatmap models={models} />);
    expect(headers()).toEqual(['#', 'Model', 'Test RMSE', 'Test MAE', 'Durbin-Watson']);
    expect(screen.getByRole('button', { name: 'Test' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('switches to the train columns or both', () => {
    render(<MetricHeatmap models={models} />);
    fireEvent.click(screen.getByRole('button', { name: 'Train' }));
    expect(headers()).toEqual(['#', 'Model', 'Train RMSE', 'Train MAE', 'Durbin-Watson']);
    fireEvent.click(screen.getByRole('button', { name: 'Both' }));
    expect(headers()).toEqual(['#', 'Model', 'Train RMSE', 'Test RMSE', 'Train MAE', 'Test MAE', 'Durbin-Watson']);
  });

  it('has no split selector when the run has test metrics only', () => {
    render(
      <MetricHeatmap
        models={[
          { model_id: 'a', model: 'a', wflow_id: 'a', rank: 1, rank_score: 1, test_rmse: 1 } as RankedModel,
          { model_id: 'b', model: 'b', wflow_id: 'b', rank: 2, rank_score: 0.5, test_rmse: 2 } as RankedModel,
        ]}
      />,
    );
    expect(screen.queryByRole('group', { name: 'Heatmap split' })).not.toBeInTheDocument();
    expect(headers()).toEqual(['#', 'Model', 'Test RMSE']);
  });
});
