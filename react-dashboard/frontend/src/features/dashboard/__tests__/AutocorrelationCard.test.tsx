import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import React from 'react';
import { render, screen, fireEvent, cleanup, within } from '@testing-library/react';
import '@testing-library/jest-dom';

// SafePlot wraps react-plotly.js; capture the figure props instead of drawing
// on a canvas jsdom does not have.
type Trace = { x: number[]; y: (number | null)[]; type: string };
const plots: { data: Trace[] }[] = [];
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: (props: { data: Trace[] }) => {
    plots.push(props);
    return React.createElement('div', { 'data-testid': 'plotly-chart' });
  },
}));

import { AutocorrelationCard } from '../AutocorrelationCard';
import { computeACF } from '../../../components/charts/autocorrelation';

function day(i: number): string {
  const d = new Date(Date.UTC(2020, 0, 1 + i));
  return d.toISOString().slice(0, 10);
}

/** Two series stacked: A alternates, B trends. In B, x leads y by two days. */
function panelRows(): Record<string, unknown>[] {
  const rows: Record<string, unknown>[] = [];
  const xB = Array.from({ length: 40 }, (_, i) => Math.sin(i * 1.7) + (i % 5) * 0.3);
  for (let i = 0; i < 40; i++) {
    rows.push({ date: day(i), series: 'B', y: i >= 2 ? xB[i - 2] : null, x: xB[i] });
    rows.push({ date: day(i), series: 'A', y: i % 2 === 0 ? 1 : -1, x: i });
  }
  return rows;
}

const lastBars = (testId: string): Trace => {
  const host = screen.getByTestId(testId);
  expect(within(host).getByTestId('plotly-chart')).toBeInTheDocument();
  const bars = plots.filter((p) => p.data[0].type === 'bar');
  return bars[bars.length - (testId === 'autocorrelation-acf' ? 2 : 1)].data[0];
};

describe('AutocorrelationCard', () => {
  beforeEach(() => {
    plots.length = 0;
  });
  afterEach(cleanup);

  const renderCard = (rows = panelRows(), groups = ['A', 'B'], groupColumn: string | null = 'series') =>
    render(
      <AutocorrelationCard
        rows={rows}
        dateColumn="date"
        outcomeColumn="y"
        numericColumns={['y', 'x']}
        groupColumn={groupColumn}
        groups={groups}
      />,
    );

  it('starts on the outcome of the first group, one series at a time', () => {
    renderCard();
    expect(screen.getByLabelText('Autocorrelation series')).toHaveValue('y');
    expect(screen.getByLabelText('Autocorrelation group')).toHaveValue('A');
    expect(screen.getByTestId('autocorrelation-scope')).toHaveTextContent('series: A, 40 rows in date order.');
    expect(screen.queryByTestId('autocorrelation-repeated-dates')).toBeNull();
    const acf = lastBars('autocorrelation-acf');
    const expected = computeACF(Array.from({ length: 40 }, (_, i) => (i % 2 === 0 ? 1 : -1)), 19).slice(1);
    expect(acf.x).toEqual(Array.from({ length: 19 }, (_, i) => i + 1));
    expect(acf.y).toEqual(expected);
    // An alternating series: lag 1 strongly negative, lag 2 strongly positive.
    expect(acf.y[0] as number).toBeLessThan(-0.9);
    expect(acf.y[1] as number).toBeGreaterThan(0.9);
    expect(screen.getByTestId('autocorrelation-pacf')).toBeInTheDocument();
    expect(screen.getByTestId('autocorrelation-summary')).toHaveTextContent('y: 40 values.');
  });

  it('redraws for another group and counts the missing values it left out', () => {
    renderCard();
    fireEvent.change(screen.getByLabelText('Autocorrelation group'), { target: { value: 'B' } });
    expect(screen.getByTestId('autocorrelation-scope')).toHaveTextContent('series: B, 40 rows');
    expect(screen.getByTestId('autocorrelation-summary')).toHaveTextContent(
      'y: 38 values, 2 missing left out (the rest are treated as consecutive).',
    );
    expect(lastBars('autocorrelation-acf').x).toHaveLength(18);
  });

  it('draws the lead-lag chart of a predictor against the outcome and names the leading lag', () => {
    renderCard();
    fireEvent.change(screen.getByLabelText('Autocorrelation group'), { target: { value: 'B' } });
    fireEvent.change(screen.getByLabelText('Autocorrelation view'), { target: { value: 'leadlag' } });
    expect(screen.getByLabelText('Lead-lag predictor')).toHaveValue('x');
    expect(screen.queryByLabelText('Autocorrelation series')).toBeNull();
    const bars = lastBars('leadlag-chart');
    expect(bars.x).toEqual(Array.from({ length: 39 }, (_, i) => i - 19));
    expect(bars.y[bars.x.indexOf(2)] as number).toBeCloseTo(1, 10);
    expect(screen.getByTestId('leadlag-summary')).toHaveTextContent(
      'The strongest correlation is x 2 periods before y (r = 1.00, 38 pairs).',
    );
  });

  it('warns when the rows are several series stacked with no group column', () => {
    renderCard(panelRows(), [], null);
    expect(screen.queryByLabelText('Autocorrelation group')).toBeNull();
    expect(screen.getByTestId('autocorrelation-repeated-dates')).toHaveTextContent(
      '40 dates appear on more than one row, so these rows are not a single series',
    );
    expect(screen.getByTestId('autocorrelation-repeated-dates')).toHaveTextContent(
      'Set the group column on the Data page',
    );
  });

  it('says why nothing is drawn for a series that is too short', () => {
    renderCard(panelRows().filter((row) => row.series === 'A').slice(0, 5), [], null);
    expect(screen.getByTestId('autocorrelation-empty')).toHaveTextContent(
      'y needs at least 8 values that vary',
    );
    expect(screen.queryByTestId('autocorrelation-acf')).toBeNull();
  });

  it('renders nothing without a date column', () => {
    const { container } = render(
      <AutocorrelationCard
        rows={panelRows()}
        dateColumn={null}
        outcomeColumn="y"
        numericColumns={['y', 'x']}
        groupColumn={null}
        groups={[]}
      />,
    );
    expect(container).toBeEmptyDOMElement();
  });
});
