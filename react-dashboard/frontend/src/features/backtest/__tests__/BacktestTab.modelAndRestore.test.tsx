/**
 * Backtest tab: the Model select, the reload of the last stored backtest, and
 * the first plot.
 *
 * - A run with two models offers both; the request names the chosen one and
 *   the headings name the workflow that was scored.
 * - Opening the tab asks the server for this run's stored backtests and shows
 *   the last finished one, so a backtest survives a visit to another tab.
 * - The selected plot loads as soon as there are results; a failed load says
 *   so and can be retried.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('react-plotly.js', () => ({ default: () => <div data-testid="plot" /> }));
vi.mock('../../../hooks/useChartTheme', () => ({
  useChartTheme: () => ({ isDark: false, colors: {}, baseLayout: {}, groupColors: ['#10b981'] }),
}));

const activeResult = {
  jobId: 'job-two-models',
  stats: [
    { wflow_id: 'formula_1_linear_reg', metric: 'rmse', value: 1 },
    { wflow_id: 'formula_1_rand_forest', metric: 'rmse', value: 2 },
  ],
};
vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: () => ({ getActiveResult: () => activeResult }),
}));
vi.mock('../../../store/workflowStore', () => ({
  useWorkflowStore: (selector: (s: unknown) => unknown) =>
    selector({
      dataConfig: {
        selectedFileId: 'upload-file',
        dateColumn: 'date',
        asOf: { vintageColumn: 'as_of_date', asOfDate: null, selection: 'latest' },
      },
      getAvailableColumns: () => [],
    }),
}));

const mockRun = vi.fn();
const mockResults = vi.fn();
const mockViz = vi.fn();
const mockList = vi.fn();
const mockDrift = vi.fn();
vi.mock('../../../api/backtest', () => ({
  runBacktest: (req: unknown) => mockRun(req),
  getBacktestResults: (id: string) => mockResults(id),
  getBacktestVisualization: (id: string, plot: string) => mockViz(id, plot),
  listBacktests: (jobId?: string) => mockList(jobId),
  getDriftAnalysis: (id: string) => mockDrift(id),
}));

import { BacktestTab } from '../BacktestTab';

const metricsFor = (id: string, wflow: string | undefined) => ({
  backtest_id: id,
  wflow_id: wflow,
  fold_metrics: [{ fold: 1, rmse: 1.2 }],
  average_metrics: { rmse: 1.2 },
  metric_stability: { rmse: 0.1 },
  metric_cv: { rmse: 0.08 },
});

beforeEach(() => {
  vi.clearAllMocks();
  mockList.mockResolvedValue([]);
  mockDrift.mockRejectedValue(new Error('not part of this test'));
  mockViz.mockImplementation((id: string, plot: string) =>
    Promise.resolve({ backtest_id: id, plot_type: plot, data: [] }),
  );
});

describe('Model select', () => {
  it('offers the run\'s workflows and sends the chosen one', async () => {
    mockRun.mockResolvedValue({ status: 'completed', backtest_id: undefined });
    render(<BacktestTab />);

    const model = screen.getByLabelText('Model') as HTMLSelectElement;
    expect(within(model).getAllByRole('option').map((o) => (o as HTMLOptionElement).value)).toEqual([
      'formula_1_linear_reg',
      'formula_1_rand_forest',
    ]);
    expect(model.value).toBe('formula_1_linear_reg');

    fireEvent.change(model, { target: { value: 'formula_1_rand_forest' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Backtest/ }));

    await waitFor(() => expect(mockRun).toHaveBeenCalledTimes(1));
    const payload = mockRun.mock.calls[0][0] as Record<string, unknown>;
    expect(payload.workflow_id).toBe('job-two-models');
    expect(payload.wflow_id).toBe('formula_1_rand_forest');
  });
});

describe('reloading the last stored backtest', () => {
  it('asks for this run\'s backtests and shows the last finished one with its model named', async () => {
    mockList.mockResolvedValue([
      {
        backtest_id: 'bt-new',
        status: 'completed',
        type: 'backtest_run',
        created_at: '2026-12-03T09:00:00',
        completed_at: '2026-12-03T09:04:10',
        wflow_id: 'formula_1_rand_forest',
      },
      {
        backtest_id: 'bt-old',
        status: 'completed',
        type: 'backtest_run',
        created_at: '2026-12-01T09:00:00',
        wflow_id: 'formula_1_linear_reg',
      },
    ]);
    mockResults.mockImplementation((id: string) =>
      Promise.resolve(metricsFor(id, 'formula_1_rand_forest')),
    );

    render(<BacktestTab />);

    expect(await screen.findByText('Summary Metrics: formula_1_rand_forest')).toBeInTheDocument();
    expect(mockList).toHaveBeenCalledWith('job-two-models');
    expect(mockResults).toHaveBeenCalledWith('bt-new');
    expect(mockRun).not.toHaveBeenCalled();
    expect(screen.getByText('Drift Summary: formula_1_rand_forest')).toBeInTheDocument();
    expect(screen.getByTestId('backtest-restored')).toHaveTextContent('finished 2026-12-03 09:04 UTC');

    // The selected plot is fetched without a click.
    await waitFor(() => expect(mockViz).toHaveBeenCalledWith('bt-new', 'accuracy_over_time'));
    expect(screen.queryByText(/Click a plot type/)).not.toBeInTheDocument();
  });

  it('opens on the empty state when the run has no stored backtest', async () => {
    render(<BacktestTab />);
    await waitFor(() => expect(mockList).toHaveBeenCalledWith('job-two-models'));
    expect(screen.getByText(/Configure parameters and click "Run Backtest"/)).toBeInTheDocument();
    expect(mockResults).not.toHaveBeenCalled();
    expect(mockViz).not.toHaveBeenCalled();
  });

  it('says a chart could not be loaded and loads it on Retry', async () => {
    mockList.mockResolvedValue([
      { backtest_id: 'bt-1', status: 'completed', type: 'backtest_run', created_at: '2026-12-03T09:00:00' },
    ]);
    mockResults.mockResolvedValue(metricsFor('bt-1', 'formula_1_linear_reg'));
    mockViz.mockRejectedValueOnce(new Error('HTTP 500: boom'));

    render(<BacktestTab />);

    const failed = await screen.findByTestId('backtest-plot-error');
    expect(failed).toHaveTextContent('This chart could not be loaded');
    expect(failed).not.toHaveTextContent('boom');
    expect(mockViz).toHaveBeenCalledTimes(1);

    fireEvent.click(within(failed).getByRole('button', { name: 'Retry' }));
    await waitFor(() => expect(mockViz).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.queryByTestId('backtest-plot-error')).not.toBeInTheDocument());

    // Another plot type loads when it is chosen.
    fireEvent.click(screen.getByRole('button', { name: 'Vintage Drift' }));
    await waitFor(() => expect(mockViz).toHaveBeenCalledWith('bt-1', 'vintage_drift'));
  });
});

describe('field names', () => {
  it('ties every configuration label to its field and names the Metric select "Metric"', () => {
    render(<BacktestTab />);
    for (const name of ['N Vintages (1-20)', 'Horizon (1-52)', 'Gap (0-12)']) {
      expect(screen.getByLabelText(name)).toHaveAttribute('type', 'number');
      expect(screen.getByRole('spinbutton', { name })).toBeInTheDocument();
    }
    const metric = screen.getByRole('combobox', { name: 'Metric' }) as HTMLSelectElement;
    expect(metric.value).toBe('rmse');
    expect(screen.queryByRole('combobox', { name: 'RMSE' })).not.toBeInTheDocument();
    for (const name of ['Model', 'Vintage column (as-of)', 'Observation date column', 'Future predictors']) {
      expect(screen.getByLabelText(name)).toBeInTheDocument();
    }
  });
});
