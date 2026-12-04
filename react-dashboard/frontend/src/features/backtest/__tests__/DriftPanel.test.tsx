/**
 * The Backtest tab's drift summary: absent until a backtest has finished,
 * then built from GET /backtest/drift-analysis/{id}.
 *
 * The two payloads are the backend's responses for real backtests of the
 * GDIST synthetic as-of table: eight three-month vintages (the recent-window
 * check runs) and the tab's default request (two vintages: too few).
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

import type { DriftAnalysis } from '../../../types';
import { buildDriftFigure, driftVerdict, revisionLine, vintageCount } from '../driftSummary';

const plotProps = vi.fn();
vi.mock('react-plotly.js', () => ({
  default: (props: Record<string, unknown>) => {
    plotProps(props);
    return <div data-testid="plot" />;
  },
}));

vi.mock('../../../hooks/useChartTheme', () => ({
  useChartTheme: () => ({
    isDark: false,
    colors: {},
    baseLayout: {},
    groupColors: ['#10b981', '#3b82f6', '#f59e0b'],
  }),
  useCoarsePortrait: () => false,
}));

vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: () => ({
    getActiveResult: () => ({ jobId: 'job-abc-123' }),
  }),
}));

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

const mockRunBacktest = vi.fn();
const mockGetResults = vi.fn();
const mockGetDrift = vi.fn();
vi.mock('../../../api/backtest', () => ({
  runBacktest: (req: unknown) => mockRunBacktest(req),
  getBacktestResults: (id: string) => mockGetResults(id),
  getBacktestVisualization: vi.fn().mockResolvedValue({ backtest_id: 'x', plot_type: 'accuracy_over_time', data: [] }),
  listBacktests: vi.fn().mockResolvedValue([]),
  getDriftAnalysis: (id: string) => mockGetDrift(id),
}));

import { BacktestTab } from '../BacktestTab';
import { DriftPanel } from '../DriftPanel';

const WF = 'formula_1_linear_reg';

function point(vintage: string, metricValue: number, driftPct: number) {
  return {
    wflow_id: WF,
    vintage: `${vintage} 00:00:00`,
    drift_score: driftPct / 100,
    metric_value: metricValue,
    drift_from_start: metricValue - 3.8543289251870023,
    drift_pct: driftPct,
    significant: Math.abs(driftPct) > 10,
  };
}

const REVISIONS = {
  avg_revision_magnitude: 0.7934772128373385,
  max_revision_magnitude: 5.054460653509253,
  avg_revision_pct: 1.4397517730496454,
  n_observations: 282,
};

const EIGHT_VINTAGES: DriftAnalysis = {
  backtest_id: 'bt-8',
  vintage_drift: [
    point('2020-03-01', 3.8543289251870023, 0),
    point('2020-07-01', 13.418566596898108, 248.14274695684077),
    point('2020-11-01', 14.76679106191504, 283.12223343000215),
    point('2021-03-01', 7.652419486685368, 98.5409038828748),
    point('2021-07-01', 8.9209472470978, 131.45267101626462),
    point('2021-11-01', 14.700563762911695, 281.40397584771415),
    point('2022-03-01', 12.402607300171415, 221.78383165805374),
    point('2022-07-01', 4.86430437686707, 26.20366531460638),
  ],
  degradation: {
    metric: 'rmse',
    threshold_pct: 10,
    window: 3,
    has_degradation: false,
    degradation_pct: 9.6,
    recent_avg: 10.6558,
    historical_avg: 9.7226,
    trend: 'stable',
    affected_workflows: [],
    n_workflows_compared: 1,
    details: [
      {
        wflow_id: WF,
        historical_avg: 9.7226,
        recent_avg: 10.6558,
        degradation_pct: 9.6,
        is_degraded: false,
        trend: 'stable',
      },
    ],
  },
  revision_impact: REVISIONS,
};

const TWO_VINTAGES: DriftAnalysis = {
  backtest_id: 'bt-2',
  vintage_drift: [
    { ...point('2020-12-01', 7.745568061161288, 0), drift_from_start: 0 },
    { ...point('2022-01-01', 9.101024358253367, 17.499766142250596), drift_from_start: 1.3554562970920792 },
  ],
  degradation: {
    metric: 'rmse',
    threshold_pct: 10,
    window: 3,
    has_degradation: false,
    degradation_pct: null,
    recent_avg: null,
    historical_avg: null,
    trend: 'unknown',
    affected_workflows: [],
    n_workflows_compared: 0,
    details: [],
  },
  revision_impact: REVISIONS,
};

describe('BacktestTab drift panel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('is absent, and asks for nothing, before a backtest exists', () => {
    render(<BacktestTab />);
    expect(screen.queryByTestId('drift-panel')).not.toBeInTheDocument();
    expect(screen.getByText(/click "Run Backtest"/)).toBeInTheDocument();
    expect(mockGetDrift).not.toHaveBeenCalled();
  });

  it('is absent when the backtest could not run', async () => {
    mockRunBacktest.mockResolvedValue({ backtest_id: '', status: 'failed', error: 'Every backtest fold failed (5 folds).' });
    render(<BacktestTab />);
    fireEvent.click(screen.getByRole('button', { name: /Run Backtest/ }));
    expect(await screen.findByText(/Every backtest fold failed/)).toBeInTheDocument();
    expect(screen.queryByTestId('drift-panel')).not.toBeInTheDocument();
    expect(mockGetDrift).not.toHaveBeenCalled();
  });

  it('appears above the plots once a backtest has finished', async () => {
    mockRunBacktest.mockResolvedValue({ backtest_id: 'bt-8', status: 'completed' });
    mockGetResults.mockResolvedValue({
      backtest_id: 'bt-8',
      fold_metrics: [],
      average_metrics: { rmse: 10.07 },
      metric_stability: { rmse: 0.4 },
    });
    mockGetDrift.mockResolvedValue(EIGHT_VINTAGES);
    render(<BacktestTab />);
    fireEvent.click(screen.getByRole('button', { name: /Run Backtest/ }));

    const panel = await screen.findByTestId('drift-panel', {}, { timeout: 6000 });
    expect(mockGetDrift).toHaveBeenCalledWith('bt-8');
    await waitFor(() => expect(screen.getByTestId('drift-verdict')).toBeInTheDocument());
    const plotsButton = screen.getByRole('button', { name: /Accuracy Over Time/ });
    expect(panel.compareDocumentPosition(plotsButton) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  }, 10000);
});

describe('DriftPanel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('states the recent-window comparison with its threshold and window', async () => {
    mockGetDrift.mockResolvedValue(EIGHT_VINTAGES);
    render(<DriftPanel backtestId="bt-8" />);
    expect(screen.getByRole('status')).toHaveTextContent('Loading the drift summary');

    const verdict = await screen.findByTestId('drift-verdict');
    expect(verdict).toHaveAttribute('data-tone', 'ok');
    expect(verdict).toHaveTextContent('No degradation flagged');
    expect(verdict).toHaveTextContent(
      'RMSE over the last 3 vintages is 9.6% worse than over the earlier ones (recent 10.656, earlier 9.723).',
    );
    expect(verdict).toHaveTextContent('more than 10% worse');
    expect(screen.getByTestId('drift-revisions')).toHaveTextContent(
      'mean absolute revision 0.793 (1.4% on average), largest 5.054, over 282 revised values',
    );

    // One Plotly figure through the shared wrapper, sized by its container.
    expect(screen.getByTestId('plot')).toBeInTheDocument();
    const props = plotProps.mock.calls.at(-1)?.[0] as {
      data: Array<{ name: string; y: number[] }>;
      style: { width: string };
      config: { responsive: boolean };
    };
    expect(props.style.width).toBe('100%');
    expect(props.config.responsive).toBe(true);
    expect(props.data.map((t) => t.name)).toEqual(['Fold RMSE', 'Earlier average', 'Last 3 average']);
    expect(props.data[0].y).toHaveLength(8);
    expect(props.data[1].y).toEqual([9.7226, 9.7226]);
    expect(props.data[2].y).toEqual([10.6558, 10.6558]);
  });

  it('says how to get the check when the backtest has too few vintages', async () => {
    mockGetDrift.mockResolvedValue(TWO_VINTAGES);
    render(<DriftPanel backtestId="bt-2" />);
    const verdict = await screen.findByTestId('drift-verdict');
    expect(verdict).toHaveAttribute('data-tone', 'neutral');
    expect(verdict).toHaveTextContent('Too few vintages for the recent-window check');
    expect(verdict).toHaveTextContent('needs at least 4 vintages and this backtest has 2');
    expect(verdict).toHaveTextContent('Raise N Vintages or shorten the Horizon');
    expect(verdict).not.toHaveTextContent('%');
  });

  it('shows an empty state when no vintage was scored', async () => {
    mockGetDrift.mockResolvedValue({ backtest_id: 'bt-0', vintage_drift: [], degradation: null });
    render(<DriftPanel backtestId="bt-0" />);
    expect(await screen.findByTestId('drift-empty')).toHaveTextContent(
      'Run the backtest again with at least two vintages',
    );
    expect(screen.queryByTestId('plot')).not.toBeInTheDocument();
  });

  it('shows the error when the route fails', async () => {
    mockGetDrift.mockRejectedValue(new Error('Backtest not found: bt-x'));
    render(<DriftPanel backtestId="bt-x" />);
    expect(await screen.findByRole('alert')).toHaveTextContent('Backtest not found: bt-x');
  });
});

describe('driftSummary', () => {
  it('flags a workflow the library marked as degraded', () => {
    const degraded: DriftAnalysis = {
      ...EIGHT_VINTAGES,
      degradation: {
        ...EIGHT_VINTAGES.degradation!,
        has_degradation: true,
        degradation_pct: 24.5,
        affected_workflows: [WF],
        trend: 'degrading',
      },
    };
    const verdict = driftVerdict(degraded);
    expect(verdict.tone).toBe('warn');
    expect(verdict.headline).toBe('Recent vintages are less accurate');
    expect(verdict.detail).toContain('24.5% worse');
    expect(verdict.detail).toContain(`Flagged: ${WF} is more than 10% worse.`);
    expect(verdict.detail).toContain('Trend across all vintages: degrading.');
  });

  it('counts vintages and leaves out missing revision numbers', () => {
    expect(vintageCount(EIGHT_VINTAGES)).toBe(8);
    expect(vintageCount(TWO_VINTAGES)).toBe(2);
    expect(revisionLine({ ...TWO_VINTAGES, revision_impact: null })).toBeNull();
    expect(
      revisionLine({ ...TWO_VINTAGES, revision_impact: { ...REVISIONS, avg_revision_pct: null } }),
    ).toBe('Data revisions: mean absolute revision 0.793, largest 5.054, over 282 revised values.');
  });

  it('draws no average lines when nothing was compared, and skips unscored vintages', () => {
    const figure = buildDriftFigure(
      {
        ...TWO_VINTAGES,
        vintage_drift: [...TWO_VINTAGES.vintage_drift, { ...point('2023-01-01', 1, 0), metric_value: null }],
      },
      ['#111', '#222', '#333'],
    );
    expect(figure?.traces).toHaveLength(1);
    expect((figure?.traces[0] as { x: string[] }).x).toEqual(['2020-12-01', '2022-01-01']);
    expect(figure?.layout.showlegend).toBe(false);
    expect(buildDriftFigure({ backtest_id: 'x', vintage_drift: [] }, ['#111'])).toBeNull();
  });
});
