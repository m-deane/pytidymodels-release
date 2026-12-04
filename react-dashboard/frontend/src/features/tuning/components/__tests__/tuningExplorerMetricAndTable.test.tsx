/**
 * TuningExplorer: the "Metric to display" select and the Table view header.
 *
 * - The select offers only metrics that have rows. A run tuned on one metric
 *   lists every computed metric in `available_metrics` but carries rows for
 *   the tuned one only; offering the others emptied the page.
 * - The select starts on the tuned metric, the one the Best Configuration
 *   card reports, and is hidden when one metric has rows.
 * - The Table view's header sticks to the top of the table's own scroll area.
 *   An offset there is applied inside the table and draws the header over the
 *   first rows, hiding the best configuration.
 *
 * Only the fetch boundary and the Plotly runtime are replaced.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import '@testing-library/jest-dom';

const fetchApiMock = vi.fn();
vi.mock('../../../../api/client', () => ({
  fetchApi: (...args: unknown[]) => fetchApiMock(...args),
}));

vi.mock('../../../../components/charts/SafePlot', () => ({
  SafePlot: () => <div data-testid="safeplot" />,
}));

const activeResult = { jobId: 'job-metric', id: 'job-metric' };
vi.mock('../../../../store/resultsStore', () => ({
  useResultsStore: (selector: (s: { getActiveResult: () => typeof activeResult }) => unknown) =>
    selector({ getActiveResult: () => activeResult }),
}));

import { TuningExplorer, TUNE_TABLE_HEAD_CLASS, TUNE_TABLE_SCROLL_CLASS } from '../TuningExplorer';
import { activeTuningMetric, metricsWithRows } from '../tuningMetricOptions';

function row(metric: string, mixture: number, mean: number, std: number) {
  return {
    params: { mixture },
    metric,
    mean,
    std,
    n: 3,
    wflow_id: 'formula_1_linear_reg',
    model: 'linear_reg',
    source: 'tuning',
    split: null,
  };
}

const RMSE_ROWS = [row('rmse', 0, 41.67, 7.17), row('rmse', 0.5, 43.2, 6.9), row('rmse', 1, 45.9, 7.4)];

/** The shape the review saw: six metrics listed, rows for rmse only. */
const TUNED_ON_RMSE = {
  available: true,
  combinations: RMSE_ROWS,
  available_metrics: ['mae', 'mape', 'mda', 'r_squared', 'rmse', 'smape'],
  best_params: { mixture: 0 },
  one_se_params: { mixture: 0 },
};

const TWO_METRICS_WITH_ROWS = {
  ...TUNED_ON_RMSE,
  combinations: [...RMSE_ROWS, row('mae', 0, 30.1, 5.0), row('mae', 0.5, 29.4, 4.8), row('mae', 1, 33.3, 5.2)],
};

async function renderLandscape(landscape: unknown) {
  fetchApiMock.mockResolvedValue(landscape);
  render(<TuningExplorer />);
  await screen.findByText('Hyperparameter Tuning Results');
}

beforeEach(() => {
  fetchApiMock.mockReset();
});

describe('metrics offered', () => {
  it('lists the metrics that occur on rows, tuned metric first', () => {
    expect(metricsWithRows(TUNED_ON_RMSE.combinations)).toEqual(['rmse']);
    expect(metricsWithRows(TWO_METRICS_WITH_ROWS.combinations)).toEqual(['rmse', 'mae']);
    expect(metricsWithRows([{ metric: null }, { metric: '' }, {}])).toEqual([]);
  });

  it('shows the tuned metric until the user picks one that has rows', () => {
    expect(activeTuningMetric('', ['rmse', 'mae'])).toBe('rmse');
    expect(activeTuningMetric('mae', ['rmse', 'mae'])).toBe('mae');
    expect(activeTuningMetric('mape', ['rmse', 'mae'])).toBe('rmse');
    expect(activeTuningMetric('', [])).toBe('');
  });
});

describe('"Metric to display" select', () => {
  it('is hidden when only the tuned metric has rows, and every row stays shown', async () => {
    await renderLandscape(TUNED_ON_RMSE);

    expect(screen.queryByRole('combobox', { name: 'Metric to display' })).not.toBeInTheDocument();
    // No row is filtered away: the "N shown" badge appears only for a subset.
    expect(screen.getByText('3 configurations')).toBeInTheDocument();
    expect(screen.queryByText(/\d+ shown/)).not.toBeInTheDocument();
    expect(screen.getAllByText(/RMSE =/).length).toBeGreaterThan(0);
  });

  it('starts on the tuned metric and offers only metrics with rows', async () => {
    await renderLandscape(TWO_METRICS_WITH_ROWS);

    const select = screen.getByRole('combobox', { name: 'Metric to display' }) as HTMLSelectElement;
    expect(select.value).toBe('rmse');
    // U10: the options carry the metric's display name, not its id.
    expect(Array.from(select.options).map((o) => o.textContent)).toContain('RMSE');
    expect(within(select).getAllByRole('option').map((o) => (o as HTMLOptionElement).value)).toEqual([
      'rmse',
      'mae',
    ]);
    // The rows shown and the Best card are the tuned metric's.
    expect(screen.getByText('3 shown')).toBeInTheDocument();
    expect(screen.getAllByText(/RMSE =/).length).toBeGreaterThan(0);
    expect(screen.queryByText(/MAE =/)).not.toBeInTheDocument();
  });

  it('switches the rows and the Best card together', async () => {
    await renderLandscape(TWO_METRICS_WITH_ROWS);

    fireEvent.change(screen.getByRole('combobox', { name: 'Metric to display' }), {
      target: { value: 'mae' },
    });

    expect(screen.getByText('3 shown')).toBeInTheDocument();
    expect(screen.getAllByText(/MAE =/).length).toBeGreaterThan(0);
    expect(screen.queryByText(/RMSE =/)).not.toBeInTheDocument();
  });
});

describe('Table view header', () => {
  it('sticks to the top of its own scroll area, with no offset into the table', async () => {
    await renderLandscape(TUNED_ON_RMSE);
    fireEvent.click(screen.getByRole('button', { name: /Table/ }));

    const scroll = screen.getByTestId('tuning-table-scroll');
    const head = screen.getByTestId('tuning-table-head');
    expect(scroll).toContainElement(head);

    const headClasses = head.className.split(/\s+/);
    expect(headClasses).toContain('sticky');
    expect(headClasses).toContain('top-0');
    expect(headClasses.filter((c) => c.startsWith('top-'))).toEqual(['top-0']);
    expect(head.className).toBe(TUNE_TABLE_HEAD_CLASS);

    // The wrapper scrolls and has a height limit, so the sticky header is of use.
    const scrollClasses = scroll.className.split(/\s+/);
    expect(scrollClasses).toContain('overflow-auto');
    expect(scrollClasses.some((c) => c.startsWith('max-h-'))).toBe(true);
    expect(scroll.className).toBe(TUNE_TABLE_SCROLL_CLASS);

    // The best configuration is the first body row, directly after the header.
    const table = within(scroll).getByRole('table');
    const [, body] = within(table).getAllByRole('rowgroup');
    expect(within(body).getAllByRole('row')[0]).toHaveTextContent('41.67');
  });
});
