/**
 * SignalsTab — banner, labels, run flow and registration in both shells.
 * Only the network boundary (api/signals) and the Plotly runtime are mocked;
 * the real backend journey is covered by e2e/signals.spec.ts.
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
    getAsofOptions: () =>
      Promise.resolve({ label: '', generator_available: true, candidates: [], figure_kinds: [], variants: [], assumptions: [], trade_param_keys: [] }),
  };
});

import { SignalsTab } from '../SignalsTab';
import { SIGNAL_CHART_KINDS } from '../signalsChartCatalog';
import { useSignalsRunStore } from '../../../store/signalsRunStore';
import { DASHBOARD_TABS } from '../../../store/navigationStore';
import { SECTIONS } from '../../../preview-orbital/sections';
import { STATION_META } from '../../../preview-orbital/variations/hub/stationMeta';
import { locationToBreadcrumb } from '../../../navigation/routes';

const RESULT = {
  label: 'Research signal — not investment advice',
  model: 'linear_reg',
  n_forecast_dates: 24,
  n_rows: 120,
  n_complete_cohorts: 18,
  uncensored_trials: 40,
  assessed_period: '2026-11',
  assessment: {
    direction: 'long', strength: 'moderate', confidence: 'moderate', current_divergence: 1.25,
    convergence_probability: 0.61, warnings: ['small sample'],
  },
  overall_verdict: 'weak_signal',
  key_findings: ['Divergence is mean reverting'],
  metrics: [{ metric: 'signal_ic', value: 0.2, n: 18, horizon: 1, defined: true }],
  panel: [],
};

function file(name: string) {
  return new File(['a,b\n1,2\n'], name, { type: 'text/csv' });
}

function fillAndRun() {
  for (const key of ['fundamentals', 'forwards', 'settlements']) {
    fireEvent.change(screen.getByTestId(`signals-file-${key}`), { target: { files: [file(`${key}.csv`)] } });
  }
  fireEvent.change(screen.getByTestId('signals-target'), { target: { value: 'spread' } });
  fireEvent.change(screen.getByTestId('signals-drivers'), { target: { value: 'a, b' } });
  fireEvent.click(screen.getByTestId('signals-run'));
}

beforeEach(() => {
  vi.clearAllMocks();
  useSignalsRunStore.setState(useSignalsRunStore.getInitialState(), true);
  upload.mockResolvedValue('file-id');
  register.mockResolvedValue({ dataset_id: 'ds1', label: RESULT.label, forecast_dates: [], models: [], figure_kinds: [] });
  start.mockResolvedValue({ job_id: 'job1', status: 'pending' });
  startBacktest.mockResolvedValue({ job_id: 'job2', status: 'pending' });
  getFigure.mockResolvedValue({ kind: 'x', figure: { data: [{ type: 'heatmap' }], layout: {} } });
});

describe('SignalsTab', () => {
  it('shows the research-signal banner before any run', () => {
    render(<SignalsTab />);
    expect(screen.getByTestId('signals-banner')).toHaveTextContent('Research signal — not investment advice');
    expect(screen.getByTestId('signals-run')).toBeDisabled();
  });

  it('uploads three tables, registers them and renders the result with renamed labels', async () => {
    waitForJob.mockResolvedValueOnce(RESULT);
    render(<SignalsTab />);
    fillAndRun();
    await waitFor(() => expect(screen.getByTestId('signals-summary')).toBeInTheDocument());
    expect(upload).toHaveBeenCalledTimes(3);
    expect(register).toHaveBeenCalledWith(expect.objectContaining({ target: 'spread', drivers: ['a', 'b'] }));
    expect(start).toHaveBeenCalledWith(expect.objectContaining({ dataset_id: 'ds1', n_forecast_dates: 24 }));
    const summary = screen.getByTestId('signals-summary');
    expect(summary).toHaveTextContent('Signal direction');
    expect(summary).toHaveTextContent('Price convergence to settlement');
    expect(summary).not.toHaveTextContent(/recommendation/i);
    expect(screen.getByTestId('signals-cohorts')).toHaveTextContent('18');
    await waitFor(() => expect(screen.getAllByTestId('plotly')).toHaveLength(SIGNAL_CHART_KINDS.length));
  });

  it('shows the backend reason when a job fails', async () => {
    waitForJob.mockRejectedValueOnce(new Error('need at least 6 forecast dates, got 3'));
    render(<SignalsTab />);
    fillAndRun();
    await waitFor(() => expect(screen.getByTestId('signals-error')).toHaveTextContent('at least 6 forecast dates'));
  });

  it('says undefined for a metric that was scored but cannot be computed', async () => {
    waitForJob.mockResolvedValueOnce({
      ...RESULT,
      metrics: [{ metric: 'signal_ic', value: null, n: 14, horizon: 1, defined: false }],
    });
    render(<SignalsTab />);
    fillAndRun();
    await waitFor(() => expect(screen.getByTestId('signals-metrics')).toHaveTextContent('undefined'));
    expect(screen.getByTestId('signals-metrics')).toHaveTextContent('14');
  });

  it('lists fold results after a backtest', async () => {
    waitForJob.mockResolvedValueOnce(RESULT).mockResolvedValueOnce({
      label: RESULT.label, model: 'linear_reg', n_folds: 3,
      per_fold: [{ fold: 1, origin: '2025-01-01T00:00:00', metric: 'signal_ic', value: 0.1, n: 5, defined: true }],
    });
    render(<SignalsTab />);
    fillAndRun();
    await waitFor(() => expect(screen.getByTestId('signals-backtest')).not.toBeDisabled());
    fireEvent.click(screen.getByTestId('signals-backtest'));
    await waitFor(() => expect(screen.getByTestId('signals-backtest-table')).toHaveTextContent('2025-01-01'));
  });

  it('shows the finished run, its charts and its backtest again after leaving the tab', async () => {
    waitForJob.mockResolvedValueOnce(RESULT).mockResolvedValueOnce({
      label: RESULT.label, model: 'linear_reg', n_folds: 3,
      per_fold: [{ fold: 1, origin: '2025-01-01T00:00:00', metric: 'signal_ic', value: 0.1, n: 5, defined: true }],
    });
    const first = render(<SignalsTab />);
    fillAndRun();
    await waitFor(() => expect(screen.getByTestId('signals-backtest')).not.toBeDisabled());
    fireEvent.click(screen.getByTestId('signals-backtest'));
    await waitFor(() => expect(screen.getByTestId('signals-backtest-table')).toBeInTheDocument());
    first.unmount(); // another dashboard tab is opened

    render(<SignalsTab />); // and Signals is opened again
    expect(screen.getByTestId('signals-summary')).toHaveTextContent('Signal for 2026-11');
    expect(screen.getByTestId('signals-cohorts')).toHaveTextContent('18');
    expect(screen.getByTestId('signals-backtest-table')).toHaveTextContent('2025-01-01');
    await waitFor(() => expect(screen.getAllByTestId('plotly')).toHaveLength(SIGNAL_CHART_KINDS.length));
    expect(getFigure).toHaveBeenCalledWith('job1', expect.any(String), undefined);
    expect(start).toHaveBeenCalledTimes(1);

    // The backtest still runs on the dataset and model of the run on screen.
    waitForJob.mockResolvedValueOnce({ label: RESULT.label, model: 'linear_reg', n_folds: 3, per_fold: [] });
    fireEvent.click(screen.getByTestId('signals-backtest'));
    await waitFor(() => expect(startBacktest).toHaveBeenCalledTimes(2));
    expect(startBacktest).toHaveBeenLastCalledWith(expect.objectContaining({ dataset_id: 'ds1', model: 'linear_reg', n_forecast_dates: 24 }));
  });
});

describe('registration in both shells', () => {
  it('is a dashboard tab with a breadcrumb label', () => {
    expect(DASHBOARD_TABS).toContain('signals');
    expect(
      locationToBreadcrumb({ mainSection: 'dashboard', workflowTab: 'data', dashboardTab: 'signals' } as never).tab,
    ).toBe('Signals');
  });

  it('is a Spatial Hub section with station metadata', () => {
    expect(SECTIONS.map((s) => s.id)).toContain('signals');
    expect(STATION_META.signals.blurb).toMatch(/fair values/i);
  });
});
