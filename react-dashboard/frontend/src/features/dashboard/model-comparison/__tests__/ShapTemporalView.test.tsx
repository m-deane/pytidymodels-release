import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('react-plotly.js', () => ({
  default: () => <div data-testid="plotly-stub" />,
}));

vi.mock('../../../../api/shapTemporal', async () => {
  const actual = await vi.importActual<typeof import('../../../../api/shapTemporal')>(
    '../../../../api/shapTemporal',
  );
  return { ...actual, fetchShapTemporal: vi.fn() };
});

import { ShapTemporalView } from '../ShapTemporalView';
import { fetchShapTemporal } from '../../../../api/shapTemporal';
import { useNavigationStore } from '../../../../store/navigationStore';

const points = [
  { model_id: 'linear', feature: 'price', period: '2020-01', mean_abs_shap: 1.2, n: 10 },
  { model_id: 'linear', feature: 'promo', period: '2020-01', mean_abs_shap: 0.4, n: 10 },
];

describe('ShapTemporalView', () => {
  beforeEach(() => {
    useNavigationStore.setState({ dashboardTab: 'comparison' });
    vi.mocked(fetchShapTemporal).mockReset();
    vi.mocked(fetchShapTemporal).mockResolvedValue({
      split: 'train',
      period: 'month',
      n_rows: 10,
      n_available: 10,
      sampled: false,
      features: ['price', 'promo'],
      points,
    });
  });

  it('plots mean absolute SHAP for the train split', async () => {
    render(<ShapTemporalView jobId="job1" models={[{ id: 'linear', label: 'Linear' }]} />);

    await waitFor(() => {
      expect(screen.getByTestId('shap-temporal-panel')).toBeInTheDocument();
    });
    const panel = screen.getByTestId('shap-temporal-panel');
    expect(panel).toHaveAttribute('data-split', 'train');
    expect(panel).toHaveAttribute('data-n-rows', '10');
    expect(panel).toHaveAttribute('data-points', JSON.stringify(points));
    expect(screen.getByText(/10 rows explained/)).toBeInTheDocument();
  });

  it('shows the raw-path message and opens resample importance', async () => {
    vi.mocked(fetchShapTemporal).mockRejectedValue(
      new Error(
        'SHAP is not available for raw-path time-series engines such as arima_reg. Use resample importance instead.',
      ),
    );
    render(<ShapTemporalView jobId="job1" models={[{ id: 'arima', label: 'ARIMA' }]} />);

    await waitFor(() => {
      expect(screen.getByTestId('shap-temporal-unavailable')).toHaveTextContent(
        'SHAP is not available for raw-path time-series engines such as arima_reg.',
      );
    });
    expect(screen.queryByTestId('shap-temporal-panel')).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId('shap-resample-link'));
    expect(useNavigationStore.getState().dashboardTab).toBe('whatif');
  });
});
