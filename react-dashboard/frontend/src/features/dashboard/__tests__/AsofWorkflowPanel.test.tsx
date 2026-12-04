/**
 * AsofWorkflowPanel — controls, assumption flags, planted vs null rendering, empty/error states.
 * Only the network boundary (api/signals) and Plotly are mocked; the real journey runs in the backend e2e.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('react-plotly.js', () => ({
  default: (props: { data: unknown[] }) => <div data-testid="plotly" data-traces={props.data.length} />,
}));

const getOptions = vi.fn();
const startRun = vi.fn();
const waitForJob = vi.fn();
const getFigure = vi.fn();
const upload = vi.fn();
vi.mock('../../../api/signals', async () => {
  const actual = await vi.importActual<typeof import('../../../api/signals')>('../../../api/signals');
  return {
    ...actual,
    getAsofOptions: (...a: unknown[]) => getOptions(...a),
    startAsofRun: (...a: unknown[]) => startRun(...a),
    waitForAsofJob: (...a: unknown[]) => waitForJob(...a),
    getSignalsFigure: (...a: unknown[]) => getFigure(...a),
    uploadSignalsTable: (...a: unknown[]) => upload(...a),
  };
});

import { AsofWorkflowPanel } from '../AsofWorkflowPanel';
import { useAsofRunStore } from '../../../store/asofRunStore';
import { ASOF_CHART_KINDS } from '../signalsChartCatalog';

const OPTIONS = {
  label: 'Research signal — not investment advice',
  generator_available: true,
  candidates: [],
  figure_kinds: ASOF_CHART_KINDS.map((k) => k.kind),
  variants: ['planted', 'null'],
  assumptions: [],
  trade_param_keys: [],
};

const CANDS = [
  { id: 'baseline', label: 'Single-variable baseline', family: 'linear' },
  { id: 'ridge', label: 'Multivariate ridge', family: 'linear' },
];

function variant(name: string, detected: boolean, tradeOk: boolean) {
  const metrics = { n_trades: 4, total_pnl: 3.2, hit_rate: 0.75, sharpe_monthly: 1.1, max_drawdown: 0.5 };
  const slice = { metrics, baseline: { actual_total_pnl: 3.2, baseline_mean: 0, percentile: 0.97, p_value: 0.03, n_sims: 1000 }, equity: { date: [], cum_pnl: [], drawdown: [] } };
  return {
    variant: name, source: `generated:${name}`, groups: ['A', 'B'], n_months: 60, n_asof_dates: 37, n_tuning_asof: 27,
    n_holdout_asof: 10, tuning_cutoff: '2023-03-01', baseline_variable: 'diesel_crack', candidates: CANDS,
    candidate_errors: name === 'null' ? { arima_boost: 'failed to converge' } : {},
    error_by_horizon: CANDS.flatMap((c) => [1, 2, 3, 4, 5, 6].map((h) => ({ candidate: c.id, horizon: h, rmse: 2 + h / 10, mae: 1.5, n: 50 }))),
    direction_by_horizon: CANDS.flatMap((c) => [1, 2, 3, 4, 5, 6].map((h) => ({ candidate: c.id, horizon: h, n: 50, n_hits: 30, hit_rate: 0.6, ci_lower: 0.46, ci_upper: 0.72, n_asof: 25 }))),
    selection: {
      chosen: 'ridge',
      pareto: [{ wflow_id: 'ridge', pareto_rank: 0, rmse: 2.1, hit_rate: 0.6 }, { wflow_id: 'baseline', pareto_rank: 1, rmse: 2.5, hit_rate: 0.55 }],
      desirability: [{ rank: 1, wflow_id: 'ridge', desirability: 0.7 }, { rank: 2, wflow_id: 'baseline', desirability: 0.4 }],
      beats_baseline: { baseline: null, ridge: true },
    },
    signal_by_horizon: ['tuning', 'holdout'].flatMap((s) => [1, 2, 3, 4, 5, 6].map((h) => ({ slice: s, horizon: h, ic: 0.1 * h, p_value: 0.01, p_holm: h === 6 ? 0.0002 : 0.03, hit_rate: 0.7, ci_lower: 0.55, ci_upper: 0.8, n: 27 }))),
    entry_horizon: tradeOk ? 6 : null, entry_rule: 'highest IC', signal_detected: detected, n_trials: 6, validation: {},
    divergence_summary: [],
    trade: tradeOk
      ? { status: 'ok', entry_horizon: 6, defaults: { entry_threshold: 8.6, cost_per_trade: 0.39, exit_fraction: 0.5, stop_multiple: 2, slippage_frac: 0 },
          params: { entry_threshold: 8.6, cost_per_trade: 0.39, exit_fraction: 0.5, stop_multiple: 2, slippage_frac: 0 }, edited: [],
          assumptions: ['cost_per_trade = 5% of settlement std on the tuning slice'], tuning: slice, holdout: slice,
          gates: { holdout_pnl_positive: true, above_random_p95: true }, holdout_scored_count: 2, notes: ['The holdout has been scored more than once for this configuration; treat it as no longer a clean out-of-sample test.'] }
      : { status: 'no_entry_horizon', message: 'No horizon passes the pre-registered rule' },
  };
}

const RESULT = {
  label: OPTIONS.label,
  config: {},
  variants: { planted: variant('planted', true, true), null: variant('null', false, false) },
  comparison: { available: true, signal_survives_null: true, planted_detected: true, null_detected: false, verdict: 'The planted signal is detected and the null variant shows no Holm-significant horizon.' },
  assumptions: ['Generated data is synthetic.'],
};

beforeEach(() => {
  vi.clearAllMocks();
  useAsofRunStore.setState(useAsofRunStore.getInitialState(), true);
  getOptions.mockResolvedValue(OPTIONS);
  startRun.mockResolvedValue({ job_id: 'job1', status: 'pending' });
  waitForJob.mockResolvedValue(RESULT);
  getFigure.mockResolvedValue({ kind: 'x', figure: { data: [{}], layout: {} } });
});

describe('AsofWorkflowPanel', () => {
  it('starts empty with every trade parameter flagged as an assumption', async () => {
    render(<AsofWorkflowPanel />);
    expect(await screen.findByText('No as-of results yet')).toBeInTheDocument();
    const params = screen.getByTestId('asof-trade-params');
    expect(within(params).getAllByText('assumption')).toHaveLength(5);
    expect(screen.getByTestId('asof-run')).toBeEnabled();
  });

  it('sends edited trade parameters and renders planted and null side by side', async () => {
    render(<AsofWorkflowPanel />);
    await screen.findByText('No as-of results yet');
    fireEvent.change(screen.getByTestId('asof-trade-cost_per_trade'), { target: { value: '0.8' } });
    fireEvent.change(screen.getByTestId('asof-strength'), { target: { value: '1.5' } });
    fireEvent.click(screen.getByTestId('asof-run'));
    await waitFor(() => expect(screen.getByTestId('asof-comparison')).toBeInTheDocument());
    const request = startRun.mock.calls[0][0];
    expect(request.trade_params).toEqual({ cost_per_trade: 0.8 });
    expect(request.planted_strength).toBe(1.5);
    expect(request.variants).toEqual(['planted', 'null']);
    expect(screen.getByTestId('asof-comparison')).toHaveTextContent('Signal survives the null check');
    expect(screen.getByTestId('asof-detected-planted')).toHaveTextContent('signal detected');
    expect(screen.getByTestId('asof-detected-null')).toHaveTextContent('no Holm-significant horizon');
    for (const v of ['planted', 'null']) {
      expect(screen.getByTestId(`asof-error-table-${v}`)).toBeInTheDocument();
      expect(screen.getByTestId(`asof-direction-table-${v}`)).toHaveTextContent('0.60 [0.46, 0.72]');
      expect(screen.getByTestId(`asof-selection-${v}`)).toHaveTextContent('Multivariate ridge (chosen)');
      expect(screen.getByTestId(`asof-charts-${v}`)).toBeInTheDocument();
    }
    await waitFor(() => expect(screen.getAllByTestId('plotly')).toHaveLength(2 * ASOF_CHART_KINDS.length));
    expect(getFigure).toHaveBeenCalledWith('job1', 'equity_curve', 'null');
  });

  it('shows candidate failures, trade gates, holdout re-score warning and the no-trade empty state', async () => {
    render(<AsofWorkflowPanel />);
    await screen.findByText('No as-of results yet');
    fireEvent.click(screen.getByTestId('asof-run'));
    await screen.findByTestId('asof-comparison');
    expect(screen.getByTestId('asof-candidate-errors-null')).toHaveTextContent('failed to converge');
    expect(screen.getByTestId('asof-gates-planted')).toHaveTextContent('above random-entry 95th percentile: yes');
    expect(screen.getByTestId('asof-trade-planted')).toHaveTextContent('scored more than once');
    // the 0-1 share is shown as a percentile, and a tiny p-value is not printed as 0.000
    expect(screen.getByTestId('asof-trade-planted')).toHaveTextContent('97.0');
    const signal = screen.getByTestId('asof-signal-table-planted');
    expect(signal).toHaveTextContent('<0.001');
    expect(signal).toHaveTextContent('0.030');
    expect(signal).not.toHaveTextContent('0.000');
    expect(screen.getByTestId('asof-trade-null')).toHaveTextContent('No trades simulated');
    expect(screen.getByTestId('asof-assumptions')).toHaveTextContent('Generated data is synthetic.');
  });

  it('draws an empty state, not empty axes, for a chart the server sent without traces', async () => {
    getFigure.mockImplementation((_job: string, kind: string, v?: string) =>
      Promise.resolve({ kind, figure: { data: v === 'null' && kind === 'equity_curve' ? [] : [{}], layout: {} } }));
    render(<AsofWorkflowPanel />);
    await screen.findByText('No as-of results yet');
    fireEvent.click(screen.getByTestId('asof-run'));
    await screen.findByTestId('asof-comparison');
    const empty = await screen.findByTestId('signal-chart-null-equity_curve');
    await waitFor(() => expect(empty).toHaveTextContent('No trades to plot'));
    expect(within(empty).queryByTestId('plotly')).toBeNull();
    await waitFor(() => expect(screen.getAllByTestId('plotly')).toHaveLength(2 * ASOF_CHART_KINDS.length - 1));
  });

  it('keeps a finished run when the panel is unmounted and mounted again', async () => {
    const first = render(<AsofWorkflowPanel />);
    await screen.findByText('No as-of results yet');
    fireEvent.click(screen.getByTestId('asof-run'));
    await screen.findByTestId('asof-comparison');
    first.unmount();
    render(<AsofWorkflowPanel />);
    expect(await screen.findByTestId('asof-comparison')).toBeInTheDocument();
    expect(startRun).toHaveBeenCalledTimes(1);
  });

  it('shows the job error and keeps the run button usable', async () => {
    waitForJob.mockRejectedValueOnce(new Error('need more months'));
    render(<AsofWorkflowPanel />);
    await screen.findByText('No as-of results yet');
    fireEvent.click(screen.getByTestId('asof-run'));
    expect(await screen.findByTestId('asof-error')).toHaveTextContent('need more months');
    expect(screen.getByTestId('asof-run')).toBeEnabled();
  });

  it('blocks generated runs when the generator is not shipped and requires both uploads otherwise', async () => {
    getOptions.mockResolvedValue({ ...OPTIONS, generator_available: false });
    render(<AsofWorkflowPanel />);
    expect(await screen.findByTestId('asof-generator-missing')).toBeInTheDocument();
    expect(screen.getByTestId('asof-run')).toBeDisabled();
    fireEvent.change(screen.getByTestId('asof-source'), { target: { value: 'upload' } });
    expect(screen.getByTestId('asof-run')).toBeDisabled();
    const csv = (n: string) => new File(['a\n1\n'], n, { type: 'text/csv' });
    fireEvent.change(screen.getByTestId('asof-file-fundamentals'), { target: { files: [csv('f.csv')] } });
    expect(screen.getByTestId('asof-run')).toBeDisabled();
    fireEvent.change(screen.getByTestId('asof-file-curve'), { target: { files: [csv('c.csv')] } });
    expect(screen.getByTestId('asof-run')).toBeEnabled();
  });
});
