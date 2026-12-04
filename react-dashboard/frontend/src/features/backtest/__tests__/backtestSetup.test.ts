/**
 * Backtest tab helpers: when a run is held back, which columns are offered,
 * and what the Summary Metrics rows say.
 */
import { describe, expect, it } from 'vitest';
import {
  NO_AS_OF_COLUMN_MESSAGE,
  backtestBlocker,
  columnOptions,
  cvTone,
  initialVintageColumn,
  summaryMetricRows,
} from '../backtestSetup';

describe('vintage column', () => {
  it('starts empty when the Data tab set no as-of column, never on "date"', () => {
    expect(initialVintageColumn(undefined)).toBe('');
    expect(initialVintageColumn(null)).toBe('');
    expect(initialVintageColumn('  ')).toBe('');
    expect(initialVintageColumn('as_of_date')).toBe('as_of_date');
  });
});

describe('backtestBlocker', () => {
  it('holds the run back, with the reason, when there is no as-of column', () => {
    const typed = backtestBlocker({ vintageCol: '', dateCol: 'date', canChooseColumn: false });
    expect(typed).toContain(NO_AS_OF_COLUMN_MESSAGE);
    expect(typed).toContain('Data tab');

    const chosen = backtestBlocker({ vintageCol: '', dateCol: 'date', canChooseColumn: true });
    expect(chosen).toContain(NO_AS_OF_COLUMN_MESSAGE);
    expect(chosen).toContain('choose it as the vintage column');
  });

  it('holds the run back when the observation date is given as the vintage column', () => {
    // The run the review made: both fields "date", every fold failed.
    const message = backtestBlocker({ vintageCol: 'date', dateCol: 'date', canChooseColumn: true });
    expect(message).toContain('both "date"');
    expect(message).toContain(NO_AS_OF_COLUMN_MESSAGE);
  });

  it('asks for the observation date column when it is missing', () => {
    expect(backtestBlocker({ vintageCol: 'as_of_date', dateCol: '', canChooseColumn: true })).toBe(
      'Choose the observation date column, then run the backtest.',
    );
  });

  it('lets a run with distinct as-of and date columns through', () => {
    expect(backtestBlocker({ vintageCol: 'as_of_date', dateCol: 'date', canChooseColumn: true })).toBeNull();
  });

  it('never shows a raw key or an endpoint name', () => {
    for (const vintageCol of ['', 'date']) {
      const message = backtestBlocker({ vintageCol, dateCol: 'date', canChooseColumn: true }) ?? '';
      expect(message).not.toMatch(/First error|\/api\/|KeyError/);
    }
  });
});

describe('columnOptions', () => {
  it('lists every column once, date-like columns first', () => {
    const options = columnOptions([
      { name: 'brent', dtype: 'float64' },
      { name: 'date', dtype: 'datetime64[ns]' },
      { name: 'country', dtype: 'object' },
      { name: 'as_of_date', dtype: 'object' },
      { name: 'published', dtype: 'datetime64[ns]' },
    ]);
    expect(options.map((o) => o.value)).toEqual(['date', 'as_of_date', 'published', 'brent', 'country']);
    expect(options.every((o) => o.label === o.value)).toBe(true);
  });
});

describe('Summary Metrics rows', () => {
  // The backtest the verifier ran: 8 vintages, horizon 3.
  const metrics = {
    backtest_id: 'bt',
    fold_metrics: [],
    average_metrics: { rmse: 10.0726, mae: 9.5683, r_squared: -15.9994 },
    metric_stability: { rmse: 4.0782, mae: 3.9407, r_squared: 15.8594 },
    metric_cv: { rmse: 0.4049, mae: 0.4119, r_squared: null },
  };

  it('keeps the standard deviation and the ratio apart, and names metrics for readers', () => {
    const rows = summaryMetricRows(metrics);
    expect(rows.map((r) => r.label)).toEqual(['RMSE', 'MAE', 'R²']);
    expect(rows[0]).toMatchObject({ average: 10.0726, std: 4.0782, cv: 0.4049, tone: 'unstable' });
    // R² has a standard deviation and no ratio, so nothing to colour.
    expect(rows[2]).toMatchObject({ std: 15.8594, cv: null, tone: null });
  });

  it('colours by the ratio, so the units of the series do not decide the colour', () => {
    // Same relative spread (5%) on a series in units of 1,000 and of 0.001.
    const large = summaryMetricRows({
      ...metrics,
      average_metrics: { rmse: 1000 },
      metric_stability: { rmse: 50 },
      metric_cv: { rmse: 0.05 },
    })[0];
    const small = summaryMetricRows({
      ...metrics,
      average_metrics: { rmse: 0.001 },
      metric_stability: { rmse: 0.00005 },
      metric_cv: { rmse: 0.05 },
    })[0];
    expect(large.tone).toBe('stable');
    expect(small.tone).toBe('stable');
  });

  it('shows no ratio for results that carry none', () => {
    const rows = summaryMetricRows({
      backtest_id: 'old',
      fold_metrics: [],
      average_metrics: { rmse: 10 },
      metric_stability: { rmse: 4 },
    });
    expect(rows[0]).toMatchObject({ std: 4, cv: null, tone: null });
  });

  it('uses the 0.15 and 0.30 cut-offs', () => {
    expect(cvTone(0.15)).toBe('stable');
    expect(cvTone(0.2)).toBe('moderate');
    expect(cvTone(0.3)).toBe('moderate');
    expect(cvTone(0.31)).toBe('unstable');
    expect(cvTone(null)).toBeNull();
    expect(cvTone(Number.NaN)).toBeNull();
  });
});
