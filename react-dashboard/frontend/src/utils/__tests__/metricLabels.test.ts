/**
 * U10: one name per metric. The pages that print a metric's name read it from
 * utils/metricLabels, so Comparison, Tuning, Backtest, Reports and the
 * leaderboard agree with Model Details.
 */
import { describe, it, expect } from 'vitest';

import { formatMetricName } from '../../components/charts/metricSlicerMath';
import { metricLabel as reportMetricLabel } from '../../components/reports/tileFigures';
import { metricLabel as backtestMetricLabel } from '../../features/backtest/backtestPlots';
import { metricLabel as desirabilityMetricLabel } from '../../features/leaderboard/desirabilityScore';
import { LEADERBOARD_METRICS } from '../../features/leaderboard/leaderboardTypes';
import { metricTitle } from '../metricLabels';

describe('metricTitle', () => {
  it.each([
    ['rmse', 'RMSE'],
    ['mae', 'MAE'],
    ['smape', 'SMAPE'],
    ['mda', 'MDA'],
    ['rsq', 'R²'],
    ['r_squared', 'R²'],
    ['adj_rsq', 'Adj R²'],
    ['durbin_watson', 'Durbin-Watson'],
    ['test_rmse', 'Test RMSE'],
    ['train_smape', 'Train SMAPE'],
    ['cv_rsq', 'CV R²'],
    ['test_r_squared', 'Test R²'],
    ['RMSE', 'RMSE'],
    ['ljung_box_p', 'Ljung Box P'],
  ])('%s is shown as %s', (id, name) => {
    expect(metricTitle(id)).toBe(name);
  });

  it('never abbreviates the split or lower-cases a metric', () => {
    for (const id of ['test_rmse', 'train_mae', 'cv_mape', 'test_smape']) {
      expect(metricTitle(id)).not.toMatch(/^(Te|Tr|Cv) /);
      expect(metricTitle(id)).not.toMatch(/sMAPE|rmse|mae/);
    }
  });
});

describe('every label helper gives the same name', () => {
  it.each(['rmse', 'mae', 'smape', 'r_squared', 'mda'])('%s', (id) => {
    const name = metricTitle(id);
    expect(backtestMetricLabel(id)).toBe(name);
    expect(desirabilityMetricLabel(id)).toBe(name);
    expect(formatMetricName(id)).toBe(name);
    expect(reportMetricLabel(id)).toBe(name);
  });

  it.each(['test_rmse', 'train_rsq', 'cv_rmse', 'cv_rsq'])('%s', (id) => {
    expect(formatMetricName(id)).toBe(metricTitle(id));
    expect(reportMetricLabel(id)).toBe(metricTitle(id));
  });

  it('the leaderboard metric list uses the shared names', () => {
    for (const metric of LEADERBOARD_METRICS) expect(metric.label).toBe(metricTitle(metric.key));
  });
});
