import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import React from 'react';
import { render, screen, fireEvent, within, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { EdaResponse, MethodResult, RunFeatureSelectionResponse } from '../../../api/featureSelection';

/**
 * Every Feature Selection chart sets its height on the plot element as well as
 * in the layout. Plotly's resize handler drops layout.height when the layout
 * has no width, then sizes the plot to the element; without an element height
 * that is 0 in an auto-height card and the next chart is drawn over it.
 */
interface PlotProps {
  data?: Array<Record<string, unknown>>;
  layout?: { height?: number; xaxis?: { title?: { text?: string }; automargin?: boolean } };
  style?: { width?: string; height?: number | string };
}
const plots: PlotProps[] = [];
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: (props: PlotProps) => {
    plots.push(props);
    return React.createElement('div', { 'data-testid': 'plotly-chart' });
  },
}));

import { useFeatureSelectionStore } from '../featureSelectionStore';
import { ResultsTable } from '../ResultsTable';
import { ConsensusPanel } from '../ConsensusPanel';
import { EdaPanel } from '../EdaPanel';

function mk(partial: Partial<MethodResult> & Pick<MethodResult, 'step' | 'status'>): MethodResult {
  return {
    error: null,
    kept: [],
    dropped: [],
    scores: {},
    score_label: null,
    elapsed_seconds: 1,
    warnings: [],
    code: '',
    ...partial,
  };
}

const RUN: RunFeatureSelectionResponse = {
  file_id: 'f1',
  outcome: 'y',
  n_rows_used: 120,
  candidate_columns: ['x1', 'x2'],
  results: [
    mk({ step: 'step_vif', status: 'ok', kept: ['x1'], dropped: ['x2'], scores: { x1: 1.2, x2: 9.5 }, score_label: 'vif' }),
    mk({ step: 'step_select_corr', status: 'ok', kept: ['x1', 'x2'], scores: {} }),
  ],
  consensus: [
    { column: 'x1', n_kept: 2, n_methods: 2, kept_by: ['step_vif', 'step_select_corr'] },
    { column: 'x2', n_kept: 1, n_methods: 2, kept_by: ['step_select_corr'] },
  ],
  stability: [
    { step: 'step_vif', column: 'x1', n_folds: 3, n_selected: 3, frequency: 1 },
    { step: 'step_vif', column: 'x2', n_folds: 3, n_selected: 1, frequency: 1 / 3 },
  ],
  warnings: [],
};

const EDA: EdaResponse = {
  rows: 120,
  columns: [
    {
      name: 'x1', dtype: 'float64', role: 'numeric', n_missing: 3, pct_missing: 2.5, n_unique: 117,
      mean: 0, std: 1, min: -2, max: 2, skew: 0, histogram: { counts: [10, 50, 57], edges: [-2, -1, 1, 2] },
    },
    {
      name: 'x2', dtype: 'float64', role: 'numeric', n_missing: 0, pct_missing: 0, n_unique: 120,
      mean: 1, std: 2, min: -3, max: 5, skew: 0.1, histogram: { counts: [40, 80], edges: [-3, 1, 5] },
    },
  ],
  correlation: { columns: ['x1', 'x2'], matrix: [[1, 0.2], [0.2, 1]] },
  vif: [{ name: 'x1', vif: 1.04 }, { name: 'x2', vif: 1.04 }],
  warnings: [],
};

beforeEach(() => {
  useFeatureSelectionStore.getState().resetAll();
  plots.length = 0;
});

afterEach(() => {
  cleanup();
});

function expectElementHeights() {
  expect(plots.length).toBeGreaterThan(0);
  for (const p of plots) {
    expect(typeof p.layout?.height).toBe('number');
    expect(p.layout!.height).toBeGreaterThan(0);
    expect(p.style).toEqual({ width: '100%', height: p.layout!.height });
  }
}

describe('Feature Selection chart heights', () => {
  it('results charts: selection heatmap and the expanded score chart', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ResultsTable />);
    fireEvent.click(within(screen.getByText('step_vif').closest('tr')!).getByRole('button', { name: 'Show' }));
    expect(screen.getByTestId('fs-score-chart')).toBeInTheDocument();
    expect(screen.getByTestId('fs-selection-heatmap')).toBeInTheDocument();
    expectElementHeights();
  });

  it('consensus vote chart and fold stability heatmap', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ConsensusPanel />);
    expect(screen.getByTestId('fs-consensus-chart')).toBeInTheDocument();
    expect(screen.getByTestId('fs-stability-heatmap')).toBeInTheDocument();
    expectElementHeights();
    // jsdom measures no width, so the axis title is the full one.
    const bar = plots.find((p) => p.data?.[0]?.type === 'bar')!;
    expect(bar.layout?.xaxis?.title?.text).toBe('methods keeping column');
  });

  it('EDA missingness, histogram and correlation charts', () => {
    useFeatureSelectionStore.setState({ fileId: 'f1', eda: EDA, edaLoading: false, edaError: null });
    render(<EdaPanel />);
    expect(screen.getByTestId('fs-missingness-chart')).toBeInTheDocument();
    expect(screen.getByTestId('fs-histogram-chart')).toBeInTheDocument();
    expect(screen.getByTestId('fs-correlation-chart')).toBeInTheDocument();
    expectElementHeights();
  });
});

/**
 * A horizontal bar chart with an x-axis title leaves the bottom margin to
 * Plotly (automargin). With a fixed 30 px margin the title is drawn at the
 * height of the tick labels and covers the one at the middle of the axis.
 */
describe('Feature Selection bar chart x-axis titles', () => {
  function titledBars() {
    return plots.filter((p) => {
      const trace = p.data?.[0];
      return trace?.type === 'bar' && trace.orientation === 'h' && Boolean(p.layout?.xaxis?.title?.text);
    });
  }

  it('consensus vote chart', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ConsensusPanel />);
    const bars = titledBars();
    expect(bars.map((p) => p.layout?.xaxis?.title?.text)).toEqual(['methods keeping column']);
    expect(bars[0].layout?.xaxis?.automargin).toBe(true);
  });

  it('EDA missingness chart', () => {
    useFeatureSelectionStore.setState({ fileId: 'f1', eda: EDA, edaLoading: false, edaError: null });
    render(<EdaPanel />);
    const bars = titledBars();
    expect(bars.map((p) => p.layout?.xaxis?.title?.text)).toEqual(['% missing']);
    expect(bars[0].layout?.xaxis?.automargin).toBe(true);
  });

  it('expanded score chart', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ResultsTable />);
    fireEvent.click(within(screen.getByText('step_vif').closest('tr')!).getByRole('button', { name: 'Show' }));
    const bars = titledBars();
    expect(bars.map((p) => p.layout?.xaxis?.title?.text)).toEqual(['vif']);
    expect(bars[0].layout?.xaxis?.automargin).toBe(true);
  });
});
