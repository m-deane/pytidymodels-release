/**
 * SignalsTab — model/chart lists from the dataset response, forecast_dates and
 * n_folds in the requests, and "Copy as Python" built from the run on screen.
 * Only the network boundary (api/signals) and Plotly are mocked.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('react-plotly.js', () => ({
  default: (props: { data: unknown[] }) => <div data-testid="plotly" data-traces={props.data.length} />,
}));

const upload = vi.fn();
const register = vi.fn();
const start = vi.fn();
const startBacktest = vi.fn();
const waitForJob = vi.fn();
const getFigure = vi.fn();
vi.mock('../../../api/signals', async () => {
  const actual = await vi.importActual<typeof import('../../../api/signals')>('../../../api/signals');
  return {
    ...actual,
    uploadSignalsTable: (...a: unknown[]) => upload(...a),
    registerSignalsDataset: (...a: unknown[]) => register(...a),
    startSignalsRun: (...a: unknown[]) => start(...a),
    startSignalsBacktest: (...a: unknown[]) => startBacktest(...a),
    waitForSignalsJob: (...a: unknown[]) => waitForJob(...a),
    getSignalsFigure: (...a: unknown[]) => getFigure(...a),
  };
});

import { SignalsTab } from '../SignalsTab';
import { useSignalsRunStore } from '../../../store/signalsRunStore';
import { resolveChartKinds, SIGNAL_CHART_KINDS } from '../signalsChartCatalog';

const DATES = ['2025-01-01', '2025-02-01', '2025-03-01', '2025-04-01', '2025-05-01', '2025-06-01', '2025-07-01', '2025-08-01'];
const RESULT = {
  label: 'Research signal — not investment advice', model: 'rand_forest', n_forecast_dates: 8, n_rows: 10,
  n_complete_cohorts: 5, uncensored_trials: 5, assessed_period: '2026-11',
  assessment: { direction: 'long', strength: 'weak', confidence: 'low', current_divergence: 1, convergence_probability: 0.5, warnings: [] },
  overall_verdict: 'x', key_findings: [], metrics: [], panel: [],
};

function file(name: string) {
  return new File(['a,b\n1,2\n'], name, { type: 'text/csv' });
}
function fill() {
  for (const key of ['fundamentals', 'forwards', 'settlements']) {
    fireEvent.change(screen.getByTestId(`signals-file-${key}`), { target: { files: [file(`${key}.csv`)] } });
  }
  fireEvent.change(screen.getByTestId('signals-target'), { target: { value: 'spread' } });
  fireEvent.change(screen.getByTestId('signals-drivers'), { target: { value: 'a, b' } });
}
const optionValues = (testId: string) =>
  Array.from(screen.getByTestId(testId).querySelectorAll('option')).map((o) => (o as HTMLOptionElement).value);

beforeEach(() => {
  vi.clearAllMocks();
  useSignalsRunStore.setState(useSignalsRunStore.getInitialState(), true);
  upload.mockResolvedValue('file-id');
  register.mockResolvedValue({
    dataset_id: 'ds1', label: RESULT.label, forecast_dates: DATES,
    models: ['rand_forest', 'xgb_future'], figure_kinds: ['coverage_heatmap', 'new_kind'],
  });
  start.mockResolvedValue({ job_id: 'job1', status: 'pending' });
  startBacktest.mockResolvedValue({ job_id: 'job2', status: 'pending' });
  getFigure.mockResolvedValue({ kind: 'x', figure: { data: [{}], layout: {} } });
  waitForJob.mockImplementation(async (id: string) =>
    id === 'job2' ? { label: RESULT.label, model: 'rand_forest', n_folds: 3, per_fold: [] } : RESULT);
});

describe('server-driven lists', () => {
  it('falls back to the built-in model list before a dataset exists', () => {
    render(<SignalsTab />);
    expect(optionValues('signals-model')).toEqual(['linear_reg', 'rand_forest']);
  });

  it('uses models and figure_kinds from the dataset response', async () => {
    render(<SignalsTab />);
    fill();
    fireEvent.click(screen.getByTestId('signals-run'));
    await waitFor(() => expect(screen.getByTestId('signals-summary')).toBeInTheDocument());
    expect(optionValues('signals-model')).toEqual(['rand_forest', 'xgb_future']);
    // current model (linear_reg) was not offered by the server: run used the first server model
    expect(start).toHaveBeenCalledWith(expect.objectContaining({ model: 'rand_forest' }));
    await waitFor(() => expect(screen.getByTestId('signal-chart-new_kind')).toBeInTheDocument());
    expect(screen.getByTestId('signal-chart-coverage_heatmap')).toBeInTheDocument();
    expect(screen.queryByTestId('signal-chart-divergence_heatmap')).toBeNull();
  });

  it('resolveChartKinds keeps the built-in list when the server sends none', () => {
    expect(resolveChartKinds(undefined)).toEqual([...SIGNAL_CHART_KINDS]);
    expect(resolveChartKinds([])).toEqual([...SIGNAL_CHART_KINDS]);
    expect(resolveChartKinds(['divergence_heatmap', 'my_kind']).map((k) => k.label)).toEqual([
      SIGNAL_CHART_KINDS[0].label, 'My kind',
    ]);
  });
});

describe('forecast_dates and n_folds', () => {
  it('sends n_forecast_dates by default and n_folds=3 for the backtest', async () => {
    render(<SignalsTab />);
    fill();
    fireEvent.click(screen.getByTestId('signals-run'));
    await waitFor(() => expect(screen.getByTestId('signals-backtest')).not.toBeDisabled());
    expect(start.mock.calls[0][0]).toEqual({ dataset_id: 'ds1', model: 'rand_forest', n_forecast_dates: 24 });
    fireEvent.click(screen.getByTestId('signals-backtest'));
    await waitFor(() => expect(startBacktest).toHaveBeenCalled());
    expect(startBacktest.mock.calls[0][0]).toEqual({ dataset_id: 'ds1', model: 'rand_forest', n_forecast_dates: 24, n_folds: 3 });
  });

  it('sends picked forecast_dates and a custom n_folds in run and backtest', async () => {
    render(<SignalsTab />);
    fill();
    fireEvent.click(screen.getByTestId('signals-run'));
    await waitFor(() => expect(screen.getByTestId('signals-backtest')).not.toBeDisabled());
    expect(optionValues('signals-forecast-dates')).toEqual(DATES);

    const select = screen.getByTestId('signals-forecast-dates') as HTMLSelectElement;
    for (const o of Array.from(select.options)) o.selected = DATES.slice(1, 7).includes(o.value);
    fireEvent.change(select);
    fireEvent.change(screen.getByTestId('signals-n-folds'), { target: { value: '2' } });
    fireEvent.click(screen.getByTestId('signals-run'));
    await waitFor(() => expect(start).toHaveBeenCalledTimes(2));
    expect(start.mock.calls[1][0]).toEqual({ dataset_id: 'ds1', model: 'rand_forest', forecast_dates: DATES.slice(1, 7) });
    await waitFor(() => expect(screen.getByTestId('signals-backtest')).not.toBeDisabled());
    fireEvent.click(screen.getByTestId('signals-backtest'));
    await waitFor(() => expect(startBacktest).toHaveBeenCalled());
    expect(startBacktest.mock.calls[0][0]).toEqual({
      dataset_id: 'ds1', model: 'rand_forest', forecast_dates: DATES.slice(1, 7), n_folds: 2,
    });
  });
});

describe('Copy as Python', () => {
  it('is disabled before a run', () => {
    render(<SignalsTab />);
    expect(screen.getByTestId('signals-copy-python')).toBeDisabled();
  });

  it('copies a script built from the run on screen, not later form edits', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    render(<SignalsTab />);
    fill();
    fireEvent.click(screen.getByTestId('signals-run'));
    await waitFor(() => expect(screen.getByTestId('signals-copy-python')).not.toBeDisabled());
    fireEvent.change(screen.getByTestId('signals-target'), { target: { value: 'edited_after_run' } });
    fireEvent.click(screen.getByTestId('signals-copy-python'));
    await waitFor(() => expect(writeText).toHaveBeenCalled());
    const script = writeText.mock.calls[0][0] as string;
    expect(script).toContain('TARGET = "spread"');
    expect(script).not.toContain('edited_after_run');
    expect(script).toContain('rand_forest');
    expect(script).toContain('"fundamentals.csv"');
    // no dates picked: the last n_forecast_dates (here all 8 available) of the dataset
    expect(script).toContain(JSON.stringify(DATES));
    expect(screen.getByTestId('signals-copy-status')).toBeInTheDocument();
  });

  it('shows a textarea and download when the clipboard is unavailable', async () => {
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: vi.fn().mockRejectedValue(new Error('denied')) }, configurable: true,
    });
    render(<SignalsTab />);
    fill();
    fireEvent.click(screen.getByTestId('signals-run'));
    await waitFor(() => expect(screen.getByTestId('signals-copy-python')).not.toBeDisabled());
    fireEvent.click(screen.getByTestId('signals-copy-python'));
    const box = (await screen.findByTestId('signals-script-text')) as HTMLTextAreaElement;
    expect(box.value).toContain('import json');
    expect(screen.getByTestId('signals-download-python')).toBeInTheDocument();
  });
});
