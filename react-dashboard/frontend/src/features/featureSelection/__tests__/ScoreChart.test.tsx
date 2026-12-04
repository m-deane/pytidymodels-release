import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import React from 'react';
import { render, screen, fireEvent, within, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { MethodResult, RunFeatureSelectionResponse } from '../../../api/featureSelection';

interface PlotProps {
  data?: Array<Record<string, unknown>>;
  layout?: {
    height?: number;
    xaxis?: { title?: { text?: string } };
    margin?: { r?: number };
    xaxis?: { domain?: [number, number] };
    annotations?: Array<{ text: string; y: string; xref: string; x: number; xanchor?: string }>;
  };
  style?: { width?: string; height?: number | string };
  useResizeHandler?: boolean;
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
import { NO_SCORE_NOTE, orderScores, scoreNote, scoreTitle } from '../helpers';
import { verdictDomainEnd } from '../helpers';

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
  n_rows_used: 200,
  candidate_columns: ['x1', 'x2', 'x3'],
  results: [
    mk({
      step: 'step_select_granger',
      status: 'ok',
      kept: ['x1', 'x3'],
      dropped: ['x2'],
      scores: { x1: 0.04, x2: 0.6, x3: 0.001 },
      score_label: 'Granger test p-value',
      score_direction: 'lower',
    }),
    mk({
      step: 'step_select_lasso',
      status: 'ok',
      kept: ['x1', 'x2'],
      dropped: ['x3'],
      scores: { x1: 0.5, x2: -2, x3: 0 },
      score_label: 'lasso coefficient',
      score_direction: 'magnitude',
    }),
    mk({
      step: 'step_select_stepwise',
      status: 'ok',
      kept: ['x1'],
      dropped: ['x2', 'x3'],
      score_note: 'This step publishes no per-column score, only the columns it kept and dropped.',
    }),
    mk({
      step: 'step_h_stat',
      status: 'ok',
      kept: ['x1', 'x2', 'x3'],
      score_note: 'This step scores pairs of columns (interaction strength), not single columns.',
    }),
    mk({ step: 'step_old_server', status: 'ok', kept: ['x1'] }),
  ],
  consensus: [],
  warnings: [],
};

function show(step: string) {
  const row = screen.getByText(step, { selector: 'td code' }).closest('tr')!;
  fireEvent.click(within(row).getByRole('button', { name: 'Show' }));
}

/** The bar trace of the score chart: the last bar chart drawn. */
function scoreTrace(): Record<string, unknown> {
  const bars = plots.filter((p) => p.data?.[0]?.type === 'bar');
  return bars[bars.length - 1].data![0];
}

describe('per-method score chart', () => {
  beforeEach(() => {
    plots.length = 0;
    useFeatureSelectionStore.getState().resetAll();
    useFeatureSelectionStore.setState({ runResult: RUN });
  });
  afterEach(cleanup);

  it('draws a horizontal bar per column for a method with scores, strongest at the top', () => {
    render(<ResultsTable />);
    expect(screen.queryByTestId('fs-score-chart')).toBeNull();
    show('step_select_granger');
    expect(screen.getByTestId('fs-score-chart')).toBeInTheDocument();
    const trace = scoreTrace();
    expect(trace.type).toBe('bar');
    expect(trace.orientation).toBe('h');
    // A lower p-value is stronger; Plotly draws the first bar at the bottom.
    expect(trace.y).toEqual(['x2', 'x1', 'x3']);
    expect(trace.x).toEqual([0.6, 0.04, 0.001]);
    // The detail table lists the same values in the same reading order.
    const table = screen.getByRole('table', { name: 'Scores by column' });
    expect(within(table).getAllByRole('row').map((r) => r.textContent)).toEqual([
      'x30.001000kept',
      'x10.04000kept',
      'x20.6000dropped',
    ]);
    expect(screen.getByText('Score: Granger test p-value (lower is stronger)')).toBeInTheDocument();
  });

  it('tells kept from dropped by fill and by a word beside each bar, not by colour alone', () => {
    render(<ResultsTable />);
    show('step_select_granger');
    const trace = scoreTrace();
    const marker = trace.marker as { color: string[]; pattern: { shape: string[] } };
    expect(marker.pattern.shape).toEqual(['/', '', '']);
    expect(marker.color[1]).toBe(marker.color[2]);
    expect(marker.color[0]).not.toBe(marker.color[1]);
    expect(trace.customdata).toEqual(['dropped', 'kept', 'kept']);
    // One word per bar, at the bar's own row, in a gap the bars leave at the
    // right of the plot area (not in the right margin, which the portrait
    // touch chrome caps at 16px).
    const chart = plots.filter((p) => p.data?.[0]?.type === 'bar').pop()!;
    expect(chart.layout?.annotations?.map((a) => [a.y, a.text])).toEqual([
      ['x2', 'dropped'],
      ['x1', 'kept'],
      ['x3', 'kept'],
    ]);
    expect(chart.layout?.annotations?.every((a) => a.xref === 'paper' && a.x === 1 && a.xanchor === 'right')).toBe(true);
    const domainEnd = chart.layout?.xaxis?.domain?.[1] ?? 1;
    expect(domainEnd).toBeLessThan(1);
    expect(domainEnd).toBeGreaterThanOrEqual(0.5);
    expect(screen.getByTestId('fs-score-chart-key')).toHaveTextContent(
      'Solid bars are kept columns, hatched bars are dropped columns',
    );
  });

  it('sizes the chart by its container: full width, a height for its bars, and resize handling', () => {
    render(<ResultsTable />);
    show('step_select_granger');
    const chart = plots.filter((p) => p.data?.[0]?.type === 'bar').pop()!;
    expect(chart.style?.width).toBe('100%');
    expect(chart.useResizeHandler).toBe(true);
    expect(chart.layout?.height).toBe(chart.style?.height);
    expect(chart.layout?.height).toBeGreaterThanOrEqual(160);
    expect(chart.layout?.xaxis?.title?.text).toBe('Granger test p-value (lower is stronger)');
  });

  it('orders signed scores by size', () => {
    render(<ResultsTable />);
    show('step_select_lasso');
    const trace = scoreTrace();
    expect(trace.y).toEqual(['x3', 'x1', 'x2']);
    expect(trace.x).toEqual([0, 0.5, -2]);
    expect(trace.customdata).toEqual(['dropped', 'kept', 'kept']);
  });

  it('says in one sentence that a method publishes no score, and draws no chart', () => {
    render(<ResultsTable />);
    show('step_select_stepwise');
    expect(screen.getByTestId('fs-no-scores')).toHaveTextContent(
      'This step publishes no per-column score, only the columns it kept and dropped.',
    );
    expect(screen.queryByTestId('fs-score-chart')).toBeNull();
    show('step_h_stat');
    expect(screen.getByTestId('fs-no-scores')).toHaveTextContent(
      'This step scores pairs of columns (interaction strength), not single columns.',
    );
    expect(screen.queryByTestId('fs-score-chart')).toBeNull();
    // A response without the note still gets the general sentence.
    show('step_old_server');
    expect(screen.getByTestId('fs-no-scores')).toHaveTextContent(NO_SCORE_NOTE);
  });
});

describe('score helpers', () => {
  const rows = [
    { column: 'a', score: -3 },
    { column: 'b', score: 2 },
    { column: 'c', score: 0.5 },
  ];
  it('orders by direction', () => {
    expect(orderScores(rows, 'higher').map((r) => r.column)).toEqual(['b', 'c', 'a']);
    expect(orderScores(rows, 'lower').map((r) => r.column)).toEqual(['a', 'c', 'b']);
    expect(orderScores(rows, 'magnitude').map((r) => r.column)).toEqual(['a', 'b', 'c']);
    expect(orderScores(rows, null).map((r) => r.column)).toEqual(['b', 'c', 'a']);
    expect(rows.map((r) => r.column)).toEqual(['a', 'b', 'c']);
  });
  it('titles a score with how to read it, when the step says', () => {
    expect(scoreTitle(mk({ step: 's', status: 'ok', score_label: 'vif', score_direction: 'lower' }))).toBe(
      'vif (lower is stronger)',
    );
    expect(scoreTitle(mk({ step: 's', status: 'ok', score_label: 'seasonal strength' }))).toBe('seasonal strength');
    expect(scoreTitle(mk({ step: 's', status: 'ok' }))).toBe('score');
    expect(scoreNote(mk({ step: 's', status: 'ok' }))).toBe(NO_SCORE_NOTE);
  });
});

describe('verdictDomainEnd', () => {
  it('leaves 60px of the plot area for the verdict word, within 0.5 to 0.95', () => {
    // 390px phone card: about 330px wide, 60px of labels -> plot about 244px.
    const end = verdictDomainEnd(330, 60);
    expect((1 - end) * (330 - 60 - 26)).toBeCloseTo(60, 5);
    expect(verdictDomainEnd(2000, 60)).toBe(0.95);
    expect(verdictDomainEnd(100, 60)).toBe(0.5);
    expect(verdictDomainEnd(0, 0)).toBeCloseTo(0.82);
  });
});
