/**
 * UX-2 regression: BacktestTab must send a payload the backend can actually run.
 *
 * Fail-before: the tab sent { data_file_id: jobId, workflow_config: <vintage
 * settings> } with NO workflow_id, so the backend treated the job id as an
 * uploaded dataset (404 -> "not_available") and the vintage settings as model
 * config. Every run fell through to "Backtest Not Available for This Run".
 *
 * Pass-after: the payload sends
 *   - workflow_id = jobId (run against the fitted workflow),
 *   - data_file_id = the originally-uploaded vintage dataset,
 *   - vintage settings under vintage_cv (with skip derived from gap).
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

// ---------------------------------------------------------------
// Mock react-plotly.js (heavy, irrelevant to payload assertions)
// ---------------------------------------------------------------
vi.mock('react-plotly.js', () => ({
  default: () => <div data-testid="plot" />,
}));

// ---------------------------------------------------------------
// Mock chart theme hook
// ---------------------------------------------------------------
vi.mock('../../../hooks/useChartTheme', () => ({
  useChartTheme: () => ({
    isDark: false,
    colors: {},
    baseLayout: {},
    groupColors: ['#10b981', '#3b82f6'],
  }),
}));

// ---------------------------------------------------------------
// Mock results store: provide an active result with a jobId
// ---------------------------------------------------------------
vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: () => ({
    getActiveResult: () => ({ jobId: 'job-abc-123' }),
  }),
}));

// ---------------------------------------------------------------
// Mock workflow store: the uploaded vintage dataset id, with the as-of and
// date columns the Data tab set
// ---------------------------------------------------------------
vi.mock('../../../store/workflowStore', () => ({
  useWorkflowStore: (selector: (s: unknown) => unknown) =>
    selector({
      dataConfig: {
        selectedFileId: 'upload-file-xyz',
        dateColumn: 'date',
        asOf: { vintageColumn: 'as_of_date', asOfDate: null, selection: 'latest' },
      },
      getAvailableColumns: () => [],
    }),
}));

// ---------------------------------------------------------------
// Mock backtest API
// ---------------------------------------------------------------
const mockRunBacktest = vi.fn();
vi.mock('../../../api/backtest', () => ({
  runBacktest: (req: unknown) => mockRunBacktest(req),
  getBacktestResults: vi.fn(),
  getBacktestVisualization: vi.fn().mockResolvedValue({ backtest_id: 'x', plot_type: 'accuracy_over_time', data: [] }),
  listBacktests: vi.fn().mockResolvedValue([]),
}));

// Import AFTER mocks
import { BacktestTab } from '../BacktestTab';

describe('UX-2: BacktestTab run payload', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    // Return a completed status so the polling loop exits quickly.
    mockRunBacktest.mockResolvedValue({ status: 'completed', backtest_id: undefined });
  });

  it('sends workflow_id + real data_file_id + vintage_cv (not the broken payload)', async () => {
    render(<BacktestTab />);

    fireEvent.click(screen.getByRole('button', { name: /Run Backtest/i }));

    await waitFor(() => expect(mockRunBacktest).toHaveBeenCalledTimes(1));

    const payload = mockRunBacktest.mock.calls[0][0] as Record<string, unknown>;

    // workflow_id must be the job id (run against the fitted workflow).
    expect(payload.workflow_id).toBe('job-abc-123');

    // data_file_id must be the uploaded dataset, NOT the job id.
    expect(payload.data_file_id).toBe('upload-file-xyz');
    expect(payload.data_file_id).not.toBe('job-abc-123');

    // Vintage settings must live under vintage_cv, not workflow_config.
    expect(payload.workflow_config).toBeUndefined();
    const vintage = payload.vintage_cv as Record<string, unknown>;
    expect(vintage).toBeTruthy();
    expect(vintage.vintage_col).toBe('as_of_date');
    expect(vintage.date_col).toBe('date');
    expect(vintage.vintage_selection).toBe('latest');
    // Default horizon=12, gap=0, n_vintages=5 in the component.
    expect(vintage.initial).toBe('12 months');
    expect(vintage.assess).toBe('12 months');
    expect(vintage.skip).toBe('0 months');
    expect(vintage.slice_limit).toBe(5);
  });
});
