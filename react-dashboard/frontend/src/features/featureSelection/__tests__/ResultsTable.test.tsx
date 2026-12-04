import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import React from 'react';
import { render, screen, fireEvent, within, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { MethodResult, RunFeatureSelectionResponse } from '../../../api/featureSelection';

// SafePlot wraps react-plotly.js; capture the figure props instead of drawing
// on a canvas jsdom does not have.
const plots: { data?: Array<Record<string, unknown>> }[] = [];
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: (props: { data?: Array<Record<string, unknown>> }) => {
    plots.push(props);
    return React.createElement('div', { 'data-testid': 'plotly-chart' });
  },
}));

import { useFeatureSelectionStore } from '../featureSelectionStore';
import { ResultsTable } from '../ResultsTable';

function mk(partial: Partial<MethodResult> & Pick<MethodResult, 'step' | 'status'>): MethodResult {
  return {
    error: null,
    kept: [],
    dropped: [],
    scores: {},
    score_label: null,
    elapsed_seconds: 1.234,
    warnings: [],
    code: '',
    ...partial,
  };
}

const RUN: RunFeatureSelectionResponse = {
  file_id: 'f1',
  outcome: 'y',
  n_rows_used: 1500,
  candidate_columns: ['x1', 'x2', 'x3'],
  results: [
    mk({ step: 'step_select_lasso', status: 'ok', kept: ['x1', 'x2'], dropped: ['x3'], scores: { x1: 0.9, x2: 0.4, x3: null }, score_label: 'coef' }),
    mk({ step: 'step_select_rfe', status: 'error', error: 'ImportError: No module named boruta_py' }),
    mk({ step: 'step_select_vif', status: 'skipped', error: null }),
  ],
  consensus: [],
  warnings: ['Dropped 3 rows with a missing outcome.'],
};

beforeEach(() => {
  useFeatureSelectionStore.getState().resetAll();
  plots.length = 0;
});

afterEach(() => {
  cleanup();
});

describe('ResultsTable', () => {
  it('exposes the results table test id', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ResultsTable />);
    const table = screen.getByTestId('fs-results-table');
    expect(table).toHaveClass('fs-results-responsive');
    expect(screen.getByText('step_select_lasso').closest('td')).toHaveAttribute('data-label', 'Method');
  });

  it('shows the empty-state prompt before any run', () => {
    render(<ResultsTable />);
    expect(screen.getByText(/Run the selected methods to see kept and dropped columns/)).toBeInTheDocument();
  });

  it('shows pending rows while a run is in flight', () => {
    useFeatureSelectionStore.setState({ running: true, runStartedMethods: ['step_a', 'step_b'] });
    render(<ResultsTable />);
    expect(screen.getByText(/Running 2 methods/)).toBeInTheDocument();
    expect(screen.getByText(/in parallel on the server, up to one per core/)).toBeInTheDocument();
    expect(screen.getAllByText('pending')).toHaveLength(2);
  });

  it('describes the worker count the run was started with', () => {
    useFeatureSelectionStore.setState({ nJobs: 1, selectedMethods: [{ step: 'step_a', params: {} }] });
    useFeatureSelectionStore.getState().startRun();
    // Changing the setting mid-run does not rewrite the message for the run in flight.
    useFeatureSelectionStore.getState().setNJobs(4);
    render(<ResultsTable />);
    expect(screen.getByText(/Running 1 method\./)).toBeInTheDocument();
    expect(screen.getByText(/one at a time on the server/)).toBeInTheDocument();
  });

  it('renders ok, error and skipped rows with their status badges', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ResultsTable />);

    const lassoRow = screen.getByText('step_select_lasso').closest('tr')!;
    expect(within(lassoRow).getByText('ok')).toBeInTheDocument();
    // ok row shows kept and dropped counts
    const lassoCells = within(lassoRow).getAllByRole('cell');
    expect(lassoCells[2]).toHaveTextContent('2');
    expect(lassoCells[3]).toHaveTextContent('1');
    expect(lassoCells[4]).toHaveTextContent('1.23');

    const rfeRow = screen.getByText('step_select_rfe').closest('tr')!;
    expect(within(rfeRow).getByText('error')).toBeInTheDocument();
    expect(within(rfeRow).getByText(/No module named boruta_py/)).toBeInTheDocument();

    const vifRow = screen.getByText('step_select_vif').closest('tr')!;
    expect(within(vifRow).getByText('skipped')).toBeInTheDocument();
    const vifCells = within(vifRow).getAllByRole('cell');
    // non-ok rows show "-" instead of kept/dropped counts
    expect(vifCells[2]).toHaveTextContent('-');
    expect(vifCells[3]).toHaveTextContent('-');
  });

  it('summarises status counts and warnings', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ResultsTable />);
    expect(screen.getByText('1,500')).toBeInTheDocument();
    expect(screen.getByText('1 ok')).toBeInTheDocument();
    expect(screen.getByText('1 error')).toBeInTheDocument();
    expect(screen.getByText('1 skipped')).toBeInTheDocument();
    expect(screen.getByText('Dropped 3 rows with a missing outcome.')).toBeInTheDocument();
    // Methods have no deadline, so there is no timeout count.
    expect(screen.queryByText(/timeout/i)).toBeNull();
  });

  it('shows the error text inline for failed rows without a Show toggle', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ResultsTable />);
    const rfeRow = screen.getByText('step_select_rfe').closest('tr')!;
    expect(within(rfeRow).queryByRole('button', { name: /Show|Hide/ })).toBeNull();
  });

  it('expands an ok row to show kept, dropped and scores, and collapses it again', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ResultsTable />);
    const lassoRow = screen.getByText('step_select_lasso').closest('tr')!;
    const toggle = within(lassoRow).getByRole('button', { name: 'Show' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');

    fireEvent.click(toggle);
    expect(screen.getByRole('button', { name: 'Hide' })).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText('Kept (2)')).toBeInTheDocument();
    expect(screen.getByText('Dropped (1)')).toBeInTheDocument();
    expect(screen.getByText('Score: coef')).toBeInTheDocument();
    expect(screen.getByText('0.9000')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Hide' }));
    expect(screen.queryByText('Kept (2)')).toBeNull();
  });

  it('shows a method x column selection heatmap under the table when a method is ok', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ResultsTable />);
    const heatmap = screen.getByTestId('fs-selection-heatmap');
    expect(within(heatmap).getByTestId('plotly-chart')).toBeInTheDocument();
    const trace = plots.map((p) => p.data?.[0]).find((t) => t?.type === 'heatmap')!;
    // Only the ok method is drawn (across the top). Columns run down the y axis
    // in candidate order, first at the top, so the y array is bottom-up.
    expect(trace.x).toEqual(['step_select_lasso']);
    expect(trace.y).toEqual(['x3', 'x2', 'x1']);
    expect(trace.z).toEqual([[0], [1], [1]]);
  });

  it('names the no-vote state in the heatmap key only when a method fell back to keeping everything', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    const { unmount } = render(<ResultsTable />);
    expect(screen.getByTestId('fs-selection-heatmap-key')).toHaveTextContent('kept');
    expect(screen.queryByTestId('fs-selection-heatmap-no-vote')).toBeNull();
    unmount();
    plots.length = 0;
    const fallback = {
      ...RUN,
      results: RUN.results.map((r) =>
        r.status === 'ok' ? { ...r, kept: ['x1', 'x2', 'x3'], dropped: [], kept_all_fallback: true } : r,
      ),
    };
    useFeatureSelectionStore.setState({ runResult: fallback });
    render(<ResultsTable />);
    expect(screen.getByTestId('fs-selection-heatmap-no-vote')).toHaveTextContent('no vote');
    const trace = plots.map((p) => p.data?.[0]).find((t) => t?.type === 'heatmap')!;
    expect(trace.x).toEqual(['step_select_lasso (no vote)']);
    expect(trace.z).toEqual([[0.5], [0.5], [0.5]]);
  });

  it('shows no selection heatmap when no method finished ok', () => {
    const failed = { ...RUN, results: RUN.results.filter((r) => r.status !== 'ok') };
    useFeatureSelectionStore.setState({ runResult: failed });
    render(<ResultsTable />);
    expect(screen.queryByTestId('fs-selection-heatmap')).toBeNull();
  });

  it('draws the expanded method score chart below the table, highest score first', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ResultsTable />);
    expect(screen.queryByTestId('fs-score-chart')).toBeNull();
    fireEvent.click(within(screen.getByText('step_select_lasso').closest('tr')!).getByRole('button', { name: 'Show' }));
    const chart = screen.getByTestId('fs-score-chart');
    expect(within(chart).getByTestId('plotly-chart')).toBeInTheDocument();
    // Outside the table, so the table's horizontal scroller never squeezes it.
    expect(screen.getByTestId('fs-results-table').contains(chart)).toBe(false);
    expect(screen.getByRole('region', { name: 'Scores for step_select_lasso' })).toContainElement(chart);
    const bar = plots.map((p) => p.data?.[0]).find((t) => t?.type === 'bar')!;
    // x3 has no finite score, so only x1 and x2 are drawn (highest at the top).
    expect(bar.y).toEqual(['x2', 'x1']);
    expect(bar.x).toEqual([0.4, 0.9]);
  });

  it('shows the run-level failure message when runError is set', () => {
    useFeatureSelectionStore.setState({ runError: 'Unknown file_id' });
    render(<ResultsTable />);
    expect(screen.getByText(/Run failed: Unknown file_id/)).toBeInTheDocument();
  });

  it('renders the filter score table with rank and selected when the step publishes one', () => {
    const filter = mk({
      step: 'step_filter_anova',
      status: 'ok',
      kept: ['x1'],
      dropped: ['x2'],
      scores: { x1: 12.5, x2: 0.3 },
      score_label: 'score',
      score_table: [
        { variable: 'x2', score: 0.3, rank: 2, selected: false },
        { variable: 'x1', score: 12.5, rank: 1, selected: true },
      ],
    });
    useFeatureSelectionStore.setState({ runResult: { ...RUN, results: [filter] } });
    render(<ResultsTable />);
    fireEvent.click(within(screen.getByText('step_filter_anova').closest('tr')!).getByRole('button', { name: 'Show' }));
    const table = screen.getByRole('table', { name: 'Filter score table' });
    const rows = within(table).getAllByRole('row');
    expect(rows[1]).toHaveTextContent('1x112.50yes');
    expect(rows[2]).toHaveTextContent('2x20.3000no');
  });
});
