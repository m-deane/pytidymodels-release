/**
 * The Backtest dashboard tab with no run loaded: it says a workflow has to be
 * run first, and offers no control that would need one.
 */

import { describe, it, expect, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('react-plotly.js', () => ({ default: () => <div data-testid="plot" /> }));
vi.mock('../../../hooks/useChartTheme', () => ({
  useChartTheme: () => ({ isDark: false, colors: {}, baseLayout: {}, groupColors: ['#10b981'] }),
}));
vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: () => ({ getActiveResult: () => null }),
}));
vi.mock('../../../store/workflowStore', () => ({
  useWorkflowStore: (selector: (s: unknown) => unknown) =>
    selector({ dataConfig: { selectedFileId: null }, getAvailableColumns: () => [] }),
}));
vi.mock('../../../api/backtest', () => ({
  runBacktest: vi.fn(),
  getBacktestResults: vi.fn(),
  getBacktestVisualization: vi.fn().mockResolvedValue({ backtest_id: 'x', plot_type: 'accuracy_over_time', data: [] }),
  listBacktests: vi.fn().mockResolvedValue([]),
}));

import { BacktestTab } from '../BacktestTab';

describe('Backtest tab with no run', () => {
  it('shows the empty state and no run control', () => {
    render(<BacktestTab />);
    expect(screen.getByRole('heading', { name: 'No run loaded' })).toBeInTheDocument();
    expect(screen.getByText(/re-scores the run's models over past data vintages/)).toBeInTheDocument();
    // U21: the tab used to stop here with no way forward.
    expect(screen.getByRole('button', { name: 'Go to Build & Execute' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Open a past run in Experiments' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Run Backtest/ })).not.toBeInTheDocument();
  });
});
