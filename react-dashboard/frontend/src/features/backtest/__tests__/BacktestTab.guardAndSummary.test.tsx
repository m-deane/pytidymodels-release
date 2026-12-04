/**
 * Backtest tab on a dataset with no as-of column, and its Summary Metrics
 * table.
 *
 * - With no as-of column the vintage field is not prefilled with "date", Run
 *   is disabled, and a sentence says why. Nothing is sent to the server. The
 *   column fields are selects of the dataset's columns; choosing an as-of
 *   column lifts the block.
 * - The table shows the fold standard deviation as "Std across folds" and the
 *   server's coefficient of variation in its own column, which carries the
 *   colour. Metric names are printed for readers ("R²", not "R_SQUARED").
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('react-plotly.js', () => ({ default: () => <div data-testid="plot" /> }));
vi.mock('../../../hooks/useChartTheme', () => ({
  useChartTheme: () => ({ isDark: false, colors: {}, baseLayout: {}, groupColors: ['#10b981'] }),
}));
vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: () => ({ getActiveResult: () => ({ jobId: 'job-plain' }) }),
}));

const workflowState = {
  dataConfig: {
    selectedFileId: 'upload-plain',
    dateColumn: 'date' as string | null,
    asOf: undefined as { vintageColumn: string | null; asOfDate: string | null; selection: 'latest' } | undefined,
  },
  columns: [
    { name: 'date', dtype: 'datetime64[ns]', nullCount: 0, uniqueCount: 100, sample: [] },
    { name: 'release_date', dtype: 'datetime64[ns]', nullCount: 0, uniqueCount: 300, sample: [] },
    { name: 'refinery_kbd', dtype: 'float64', nullCount: 0, uniqueCount: 100, sample: [] },
  ],
};
vi.mock('../../../store/workflowStore', () => ({
  useWorkflowStore: (selector: (s: unknown) => unknown) =>
    selector({ dataConfig: workflowState.dataConfig, getAvailableColumns: () => workflowState.columns }),
}));

const mockRunBacktest = vi.fn();
const mockGetResults = vi.fn();
vi.mock('../../../api/backtest', () => ({
  runBacktest: (req: unknown) => mockRunBacktest(req),
  getBacktestResults: (id: string) => mockGetResults(id),
  getBacktestVisualization: vi.fn().mockResolvedValue({ backtest_id: 'x', plot_type: 'accuracy_over_time', data: [] }),
  listBacktests: vi.fn().mockResolvedValue([]),
  getDriftAnalysis: vi.fn().mockRejectedValue(new Error('not asked for in this test')),
}));

import { BacktestTab } from '../BacktestTab';
import { NO_AS_OF_COLUMN_MESSAGE } from '../backtestSetup';

beforeEach(() => {
  vi.clearAllMocks();
  workflowState.dataConfig.asOf = undefined;
});

describe('dataset with no as-of column', () => {
  it('does not prefill the vintage column and holds Run back with the reason', () => {
    render(<BacktestTab />);

    const vintage = screen.getByRole('combobox', { name: 'Vintage column (as-of)' }) as HTMLSelectElement;
    expect(vintage.value).toBe('');
    expect((screen.getByRole('combobox', { name: 'Observation date column' }) as HTMLSelectElement).value).toBe('date');

    const run = screen.getByRole('button', { name: /Run Backtest/ });
    expect(run).toBeDisabled();
    expect(screen.getByRole('status')).toHaveTextContent(NO_AS_OF_COLUMN_MESSAGE);

    fireEvent.click(run);
    expect(mockRunBacktest).not.toHaveBeenCalled();
  });

  it('offers the dataset columns and keeps the block while the vintage column is the date column', () => {
    render(<BacktestTab />);

    const vintage = screen.getByRole('combobox', { name: 'Vintage column (as-of)' });
    expect(
      within(vintage)
        .getAllByRole('option')
        .map((o) => (o as HTMLOptionElement).value)
        .filter(Boolean),
    ).toEqual(['date', 'release_date', 'refinery_kbd']);

    fireEvent.change(vintage, { target: { value: 'date' } });
    expect(screen.getByRole('button', { name: /Run Backtest/ })).toBeDisabled();
    expect(screen.getByRole('status')).toHaveTextContent('both "date"');
  });

  it('runs once a separate as-of column is chosen, and sends that column', async () => {
    mockRunBacktest.mockResolvedValue({ status: 'completed', backtest_id: undefined });
    render(<BacktestTab />);

    fireEvent.change(screen.getByRole('combobox', { name: 'Vintage column (as-of)' }), {
      target: { value: 'release_date' },
    });
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
    const run = screen.getByRole('button', { name: /Run Backtest/ });
    expect(run).toBeEnabled();

    fireEvent.click(run);
    await vi.waitFor(() => expect(mockRunBacktest).toHaveBeenCalledTimes(1));
    const payload = mockRunBacktest.mock.calls[0][0] as { vintage_cv: Record<string, unknown> };
    expect(payload.vintage_cv.vintage_col).toBe('release_date');
    expect(payload.vintage_cv.date_col).toBe('date');
  });
});

describe('Summary Metrics table', () => {
  it('shows the standard deviation and the CV in separate columns, coloured by the CV', async () => {
    workflowState.dataConfig.asOf = { vintageColumn: 'release_date', asOfDate: null, selection: 'latest' };
    mockRunBacktest.mockResolvedValue({ backtest_id: 'bt-8', status: 'completed' });
    mockGetResults.mockResolvedValue({
      backtest_id: 'bt-8',
      fold_metrics: [],
      average_metrics: { rmse: 1000, mae: 9.5683, r_squared: -15.9994 },
      // A 5% spread on a series in the thousands: the old column printed 50
      // in red because it compared the standard deviation with 0.3.
      metric_stability: { rmse: 50, mae: 3.9407, r_squared: 15.8594 },
      metric_cv: { rmse: 0.05, mae: 0.4119, r_squared: null },
    });
    render(<BacktestTab />);
    fireEvent.click(screen.getByRole('button', { name: /Run Backtest/ }));

    const heading = await screen.findByText('Summary Metrics', {}, { timeout: 6000 });
    const table = heading.closest('div')!.parentElement!.querySelector('table') as HTMLTableElement;
    const headers = within(table).getAllByRole('columnheader').map((h) => h.textContent?.trim());
    expect(headers).toEqual(['Metric', 'Average', 'Std across folds', 'CV (std / |mean|)']);
    expect(screen.queryByText('Stability (CV)')).not.toBeInTheDocument();

    const cells = (name: string) =>
      within(within(table).getByRole('row', { name: new RegExp(`^${name}`) })).getAllByRole('cell');

    const rmse = cells('RMSE');
    expect(rmse[2]).toHaveTextContent('50.0000');
    expect(rmse[2].querySelector('span')).toBeNull();
    const rmseCv = within(rmse[3]).getByText('0.05');
    expect(rmseCv.className).toContain('--accent-text');
    expect(rmseCv).toHaveAttribute('title', 'Spread across folds: stable');

    const maeCv = within(cells('MAE')[3]).getByText('0.41');
    expect(maeCv.className).toContain('--destructive');

    // R² is named for readers and has no ratio.
    const rsq = cells('R²');
    expect(rsq[2]).toHaveTextContent('15.8594');
    expect(rsq[3]).toHaveTextContent('-');
    expect(within(table).queryByText('R_SQUARED')).not.toBeInTheDocument();
  }, 10000);
});
