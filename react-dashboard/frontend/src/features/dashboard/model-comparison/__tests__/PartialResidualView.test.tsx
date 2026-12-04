import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('react-plotly.js', () => ({
  default: () => <div data-testid="plotly-stub" />,
}));

vi.mock('../../../../api/partialResiduals', () => ({
  fetchPartialResiduals: vi.fn(),
}));

import { PartialResidualView } from '../PartialResidualView';
import { fetchPartialResiduals } from '../../../../api/partialResiduals';

const points = [
  { x: 1, partial_residual: 4, component: 3 },
  { x: 2, partial_residual: 7, component: 6 },
];

describe('PartialResidualView', () => {
  beforeEach(() => {
    vi.mocked(fetchPartialResiduals).mockReset();
    vi.mocked(fetchPartialResiduals).mockResolvedValue({
      term: 'price',
      split: 'train',
      panels: [
        {
          model_id: 'linear',
          term: 'price',
          split: 'train',
          n: 2,
          n_available: 2,
          sampled: false,
          terms: ['price'],
          points,
          smoother_x: [1, 2],
          smoother_y: [4, 7],
          error: null,
        },
        {
          model_id: 'ridge',
          term: 'price',
          split: 'train',
          n: 2,
          n_available: 2,
          sampled: false,
          terms: ['price'],
          points: [{ x: 1, partial_residual: 1.5, component: 1 }],
          smoother_x: [1],
          smoother_y: [1.5],
          error: null,
        },
      ],
    });
  });

  it('renders one panel per model using the response points', async () => {
    render(
      <PartialResidualView
        jobId="job1"
        models={[
          { id: 'linear', label: 'Linear' },
          { id: 'ridge', label: 'Ridge' },
        ]}
      />,
    );

    await waitFor(() => {
      expect(screen.getAllByTestId('partial-residual-panel')).toHaveLength(2);
    });
    const first = screen.getAllByTestId('partial-residual-panel')[0];
    expect(first).toHaveAttribute('data-split', 'train');
    expect(first).toHaveAttribute('data-n', '2');
    expect(first).toHaveAttribute('data-points', JSON.stringify(points));
    expect(screen.getByText('Linear · price')).toBeInTheDocument();
  });

  it('says when the run has no fitted workflow', () => {
    render(<PartialResidualView models={[{ id: 'linear', label: 'Linear' }]} />);
    expect(screen.getByTestId('partial-residuals')).toHaveTextContent('fitted workflow');
    expect(fetchPartialResiduals).not.toHaveBeenCalled();
  });
});
