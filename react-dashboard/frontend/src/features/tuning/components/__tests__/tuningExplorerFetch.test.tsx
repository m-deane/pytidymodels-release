/**
 * L3 smoke test — TuningExplorer fetches GET /results/{job_id}/tune_landscape
 * for the active run and renders the returned landscape.
 *
 * The panel previously carried a stale comment claiming the endpoint "does not
 * exist" and only ever rendered an empty state. It is now wired to the real
 * backend route. Only the fetch boundary (`fetchApi`) is mocked; the panel's
 * own data handling is exercised for real.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

// ---------------------------------------------------------------
// Mock the fetch boundary (external I/O).
// ---------------------------------------------------------------
const fetchApiMock = vi.fn();
vi.mock('../../../../api/client', () => ({
  fetchApi: (...args: unknown[]) => fetchApiMock(...args),
}));

// Heavy Plotly runtime — SafePlot wraps it; stub to a bare node.
vi.mock('../../../../components/charts/SafePlot', () => ({ SafePlot: () => <div /> }));

// Stores read via selectors.
vi.mock('../../../../store/themeStore', () => ({
  useThemeStore: (selector: (s: { theme: string }) => unknown) => selector({ theme: 'light' }),
}));

const activeResult = { jobId: 'job-tune-1', id: 'job-tune-1' };
vi.mock('../../../../store/resultsStore', () => ({
  useResultsStore: (selector: (s: { getActiveResult: () => typeof activeResult }) => unknown) =>
    selector({ getActiveResult: () => activeResult }),
}));

// Import AFTER mocks.
import { TuningExplorer } from '../TuningExplorer';

const LANDSCAPE = {
  available: true,
  combinations: [
    { params: { penalty: 0.1 }, metric: 'rmse', mean: 1.2, std: 0.1, wflow_id: 'w1', model: 'ridge', engine: 'sklearn' },
    { params: { penalty: 1.0 }, metric: 'rmse', mean: 1.5, std: 0.2, wflow_id: 'w1', model: 'ridge', engine: 'sklearn' },
  ],
  available_metrics: ['rmse'],
  best_params: { penalty: 0.1 },
  one_se_params: null,
};

describe('L3 — TuningExplorer wires to the tune_landscape endpoint', () => {
  beforeEach(() => {
    fetchApiMock.mockReset();
  });

  it('requests /results/{jobId}/tune_landscape for the active run', async () => {
    fetchApiMock.mockResolvedValue(LANDSCAPE);
    render(<TuningExplorer />);
    await waitFor(() => {
      expect(fetchApiMock).toHaveBeenCalledWith(
        '/results/job-tune-1/tune_landscape',
        expect.objectContaining({ signal: expect.any(AbortSignal) }),
      );
    });
  });

  it('renders the fetched landscape (tuning-mode header + configuration count)', async () => {
    fetchApiMock.mockResolvedValue(LANDSCAPE);
    render(<TuningExplorer />);
    expect(await screen.findByText('Hyperparameter Tuning Results')).toBeInTheDocument();
    expect(screen.getByText(/2 configurations/)).toBeInTheDocument();
  });

  it('falls through to the empty state when the endpoint reports available:false', async () => {
    fetchApiMock.mockResolvedValue({
      available: false,
      combinations: [],
      available_metrics: [],
      best_params: null,
      one_se_params: null,
    });
    render(<TuningExplorer />);
    expect(await screen.findByText('No Tuning Results Available')).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Regression test: higher-is-better metrics (R², Adjusted R², R² Traditional,
// MDA) must not have their best/worst ranking inverted. Every best/worst
// computation in TuningExplorer previously assumed a lower mean always wins,
// which flipped the "Best Configuration" card, the results-table Trophy row,
// and the Top 5 / Bottom 5 labels for these metrics.
// ---------------------------------------------------------------------------
describe('TuningExplorer — direction-aware best/worst ranking (higher-is-better metrics)', () => {
  beforeEach(() => {
    fetchApiMock.mockReset();
  });

  // mtry=8 has the HIGHER r_squared (0.9) and is therefore the genuinely best
  // configuration; mtry=3 (0.5) is the worst. Digits are chosen so each
  // combination's param value is not accidentally echoed by any other cell
  // (mean/std) in the rendered output, keeping row lookups by digit safe.
  const RSQ_LANDSCAPE = {
    available: true,
    combinations: [
      { params: { mtry: 3 }, metric: 'r_squared', mean: 0.5, std: 0.02, wflow_id: 'w1', model: 'rand_forest', engine: 'sklearn' },
      { params: { mtry: 8 }, metric: 'r_squared', mean: 0.9, std: 0.04, wflow_id: 'w1', model: 'rand_forest', engine: 'sklearn' },
    ],
    available_metrics: ['r_squared'],
    best_params: { mtry: 8 },
    one_se_params: null,
  };

  it('shows the highest-mean combination (not the lowest) in the Best Configuration card', async () => {
    fetchApiMock.mockResolvedValue(RSQ_LANDSCAPE);
    render(<TuningExplorer />);

    const heading = await screen.findByText('Best Configuration');
    const card = heading.closest('.flex-1') as HTMLElement;
    expect(card).toHaveTextContent('mtry:8');
    expect(card).toHaveTextContent('0.90');
    expect(card).not.toHaveTextContent('mtry:3');
  });

  it('labels Top N as the highest values and Bottom N as the lowest for a higher-is-better metric', async () => {
    fetchApiMock.mockResolvedValue(RSQ_LANDSCAPE);
    render(<TuningExplorer />);

    expect(await screen.findByText(/Top 2 \(Highest R²\)/)).toBeInTheDocument();
    expect(screen.getByText(/Bottom 2 \(Lowest R²\)/)).toBeInTheDocument();
  });

  it('highlights the highest-mean row (not the lowest) as best in the results table', async () => {
    fetchApiMock.mockResolvedValue(RSQ_LANDSCAPE);
    const { container } = render(<TuningExplorer />);

    await screen.findByText('Best Configuration');
    fireEvent.click(screen.getByRole('button', { name: /Table/ }));

    // The trial table, not the Selected configuration table above it.
    const rows = Array.from(
      container.querySelectorAll('table:not([data-testid="tuning-selected-configurations"]) tbody tr'),
    );
    const bestRow = rows.find((r) => r.textContent?.includes('8'));
    const worstRow = rows.find((r) => r.textContent?.includes('3'));

    expect(bestRow).toBeDefined();
    expect(worstRow).toBeDefined();
    expect(bestRow!.className).toMatch(/accent-text/);
    expect(worstRow!.className).not.toMatch(/accent-text/);
  });
});
