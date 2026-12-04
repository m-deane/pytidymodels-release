/**
 * Backtest plot figures built from the `/backtest/visualize` payloads. The
 * rows below copy the payload shapes the backend returns for a GDIST as-of
 * backtest (linear_reg, two folds).
 */
import { describe, expect, it } from 'vitest';
import { buildBacktestFigure, horizonOrder } from '../backtestPlots';

const COLORS = ['#10b981', '#3b82f6', '#f59e0b'];

const ACCURACY = [
  { date: '2022-01-01 00:00:00', rmse: 8.473, mae: 7.256, r_squared: -0.2 },
  { date: '2020-12-01 00:00:00', rmse: 15.677, mae: 13.813, r_squared: -3.472 },
];

const HORIZON = ['1M ahead', '10M ahead', '2M ahead', '12M ahead', '11M ahead', '3M ahead'].flatMap(
  (horizon, i) =>
    ['rmse', 'mae', 'mape'].map((metric, j) => ({
      horizon,
      metric,
      value: 5 + i + j / 10,
      wflow_id: 'formula_1_linear_reg',
    })),
);

const DRIFT = [
  { vintage: '2020-12-01 00:00:00', drift_score: 0, metric_value: 15.677, drift_pct: 0 },
  { vintage: '2022-01-01 00:00:00', drift_score: -0.4595, metric_value: 8.473, drift_pct: -45.95 },
];

const REVISIONS = [
  { feature: 'brent', revision_magnitude: 1.231, revision_std: 0.871, n_observations: 47, max_revision: 3.588 },
  { feature: 'crude_inventory_days', revision_magnitude: 0.519, revision_std: 0.367, n_observations: 47, max_revision: 2.302 },
  { feature: 'demand_index', revision_magnitude: 1.631, revision_std: 1.153, n_observations: 47, max_revision: 5.054 },
];

describe('buildBacktestFigure', () => {
  it('plots accuracy over time against the forecast date, in date order', () => {
    const fig = buildBacktestFigure('accuracy_over_time', ACCURACY, { metric: 'rmse', colors: COLORS });
    expect(fig.emptyMessage).toBeNull();
    expect(fig.note).toBeNull();
    expect(fig.traces).toHaveLength(1);
    expect(fig.traces[0].x).toEqual(['2020-12-01', '2022-01-01']);
    expect(fig.traces[0].y).toEqual([15.677, 8.473]);
    expect(fig.traces[0].name).toBe('RMSE');
    // The date column is the x axis, never a plotted series.
    expect(fig.traces.map((t) => t.name)).not.toContain('date');
  });

  it('falls back to RMSE with a note when the picked metric is missing', () => {
    const fig = buildBacktestFigure('accuracy_over_time', ACCURACY, { metric: 'smape', colors: COLORS });
    expect(fig.traces[0].name).toBe('RMSE');
    expect(fig.note).toMatch(/SMAPE is not in this backtest's results; showing RMSE/);
  });

  it('pivots the long horizon rows into one trace per workflow, horizons in numeric order', () => {
    const fig = buildBacktestFigure('horizon_comparison', HORIZON, { metric: 'mae', colors: COLORS });
    expect(fig.emptyMessage).toBeNull();
    expect(fig.traces).toHaveLength(1);
    const trace = fig.traces[0];
    expect(trace.name).toBe('formula_1_linear_reg');
    expect(trace.x).toEqual(['1M ahead', '2M ahead', '3M ahead', '10M ahead', '11M ahead', '12M ahead']);
    // value = 5 + position in HORIZON + 0.1 for mae
    expect(trace.y).toEqual([5.1, 7.1, 10.1, 6.1, 9.1, 8.1]);
    expect(fig.layout.xaxis?.categoryarray).toEqual(trace.x);
    // The long-format columns never become series of their own.
    expect(fig.traces.map((t) => t.name)).not.toEqual(expect.arrayContaining(['metric', 'value', 'wflow_id']));
  });

  it('reads the wide horizon fallback rows', () => {
    const fig = buildBacktestFigure(
      'horizon_comparison',
      [
        { horizon: '2', rmse: 3, n_folds: 4 },
        { horizon: '1', rmse: 2, n_folds: 4 },
      ],
      { metric: 'rmse', colors: COLORS },
    );
    expect(fig.traces).toHaveLength(1);
    expect(fig.traces[0].x).toEqual(['1', '2']);
    expect(fig.traces[0].y).toEqual([2, 3]);
  });

  it('plots vintage drift as the fold RMSE with its change on a second axis', () => {
    const fig = buildBacktestFigure('vintage_drift', DRIFT, { metric: 'rmse', colors: COLORS });
    expect(fig.traces).toHaveLength(2);
    expect(fig.traces[0].y).toEqual([15.677, 8.473]);
    expect(fig.traces[1].y).toEqual([0, -45.95]);
    expect(fig.traces[1].yaxis).toBe('y2');
  });

  it('draws one bar per column for revision impact, largest on top', () => {
    const fig = buildBacktestFigure('revision_impact', REVISIONS, { metric: 'rmse', colors: COLORS });
    expect(fig.emptyMessage).toBeNull();
    expect(fig.traces).toHaveLength(2);
    expect(fig.traces[0].orientation).toBe('h');
    expect(fig.traces[0].y).toEqual(['crude_inventory_days', 'brent', 'demand_index']);
    expect(fig.traces[0].x).toEqual([0.519, 1.231, 1.631]);
    expect(fig.layout.yaxis?.automargin).toBe(true);
  });

  it('says so instead of drawing zero-length bars when nothing was revised', () => {
    const fig = buildBacktestFigure(
      'revision_impact',
      REVISIONS.map((r) => ({ ...r, revision_magnitude: 0, max_revision: 0, revision_std: 0 })),
      { metric: 'rmse', colors: COLORS },
    );
    expect(fig.traces).toHaveLength(0);
    expect(fig.emptyMessage).toMatch(/No column was revised/);
  });

  it('reports an empty payload instead of an empty chart', () => {
    for (const plot of ['accuracy_over_time', 'horizon_comparison', 'vintage_drift', 'revision_impact'] as const) {
      const fig = buildBacktestFigure(plot, [], { metric: 'rmse', colors: COLORS });
      expect(fig.traces).toHaveLength(0);
      expect(fig.emptyMessage).toBeTruthy();
    }
  });
});

describe('horizonOrder', () => {
  it('reads the step count from horizon labels', () => {
    expect(horizonOrder('10M ahead')).toBe(10);
    expect(horizonOrder('M+3')).toBe(3);
    expect(Number.isNaN(horizonOrder('final'))).toBe(true);
  });
});
