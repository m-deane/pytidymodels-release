/**
 * The podium shows the models in the order they were ranked, with the figure
 * and the name of the metric that ranked them, and keeps the model name on a
 * narrow screen (the cards stack instead of sharing one row).
 */
import { describe, expect, it } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { WinnerBanner } from '../WinnerBanner';
import { rankModels } from '../../../store/resultsStore';
import type { ModelStats } from '../../../types/modelResults';

function model(id: string, test_rmse: number, durbin_watson: number): ModelStats {
  return {
    model_id: id,
    model: id,
    wflow_id: `wf_${id}`,
    test_rmse,
    test_rmse_provenance: 'holdout',
    durbin_watson,
  };
}

const STATS = [
  model('decision_tree', 50.15, 1.6),
  model('linear_reg', 44.1, 0.88),
  model('rand_forest', 46.8, 1.07),
  model('boost_tree', 47.9, 0.95),
];

describe('WinnerBanner', () => {
  it('puts the best rank score first and labels the figure', () => {
    // Only RMSE is held, so the rank score is the scaled RMSE rank: 0, 1/3, 2/3.
    render(<WinnerBanner models={rankModels(STATS)} />);

    const cards = screen.getAllByTestId('winner-card');
    expect(cards).toHaveLength(3);
    expect(within(cards[0]).getByText('linear_reg')).toBeInTheDocument();
    expect(within(cards[0]).getByText('0.000')).toBeInTheDocument();
    expect(within(cards[0]).getByText('Rank score (test rows)')).toBeInTheDocument();
    expect(within(cards[1]).getByText('0.333')).toBeInTheDocument();
    expect(screen.queryByText('decision_tree')).not.toBeInTheDocument();
    expect(screen.queryByText(/composite/i)).not.toBeInTheDocument();
    expect(screen.queryByText('Score')).not.toBeInTheDocument();
  });

  it('stacks the cards below the sm breakpoint so the model name keeps its width', () => {
    render(<WinnerBanner models={rankModels(STATS)} />);

    const banner = screen.getByTestId('winner-banner');
    expect(banner.className).toContain('flex-col');
    expect(banner.className).toContain('sm:flex-row');
    for (const card of screen.getAllByTestId('winner-card')) {
      expect(within(card).getByTitle(/^(linear_reg|rand_forest|boost_tree)$/)).toHaveTextContent(
        /^(linear_reg|rand_forest|boost_tree)$/,
      );
    }
  });

  it('leaves a model with no value for the ranking metric off the podium', () => {
    const stats: ModelStats[] = [
      { model_id: 'no_score', model: 'no_score', wflow_id: 'w' },
      model('linear_reg', 44.1, 0.88),
    ];

    render(<WinnerBanner models={rankModels(stats)} />);

    expect(screen.getAllByTestId('winner-card')).toHaveLength(1);
    expect(screen.queryByText('no_score')).not.toBeInTheDocument();
  });
});
