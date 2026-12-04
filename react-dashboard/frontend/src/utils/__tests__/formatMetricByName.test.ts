/**
 * `formatMetric(name, value)`: one formatter that owns the unit, the stored
 * precision and the fallback, so a metric reads the same on every tab.
 */
import { afterEach, describe, expect, it } from 'vitest';

import { formatMetric, setDecimalPrecision } from '../numberFormat';

afterEach(() => {
  localStorage.removeItem('dashboard-decimal-precision');
});

describe('formatMetric(name, value)', () => {
  it('labels SMAPE and MAPE as percentages', () => {
    expect(formatMetric('smape', 13.7745)).toBe('13.77%');
    expect(formatMetric('test_smape', 13.7745)).toBe('13.77%');
    expect(formatMetric('MAPE', 9.08)).toBe('9.08%');
  });

  it('shows MDA, held as a fraction, as a percentage', () => {
    expect(formatMetric('mda', 0.6052631)).toBe('60.53%');
    expect(formatMetric('test_mda', 0.008)).toBe('0.80%');
    expect(formatMetric('cv_mda', 1)).toBe('100.00%');
  });

  it('gives error metrics and R² no unit', () => {
    expect(formatMetric('rmse', 50.1467)).toBe('50.15');
    expect(formatMetric('mae', 37.3932)).toBe('37.39');
    expect(formatMetric('rsq', -0.2412)).toBe('-0.24');
  });

  it('follows the stored Decimals setting', () => {
    setDecimalPrecision(4);
    expect(formatMetric('rmse', 50.1467)).toBe('50.1467');
    expect(formatMetric('smape', 13.7745)).toBe('13.7745%');
    expect(formatMetric('mda', 0.6052631)).toBe('60.5263%');
    setDecimalPrecision(0);
    expect(formatMetric('rmse', 50.1467)).toBe('50');
  });

  it('does not group thousands, as in the Model Comparison table', () => {
    expect(formatMetric('rmse', 12345.678)).toBe('12345.68');
  });

  it('keeps a small non-zero value readable', () => {
    expect(formatMetric('rmse', 0.00164)).toBe('1.64e-3');
    expect(formatMetric('rmse', 0)).toBe('0.00');
  });

  it('prints the fallback for a missing value, never a number', () => {
    expect(formatMetric('rmse', null)).toBe('-');
    expect(formatMetric('mda', undefined)).toBe('-');
    expect(formatMetric('smape', Number.NaN)).toBe('-');
    expect(formatMetric('rmse', null, { fallback: '—' })).toBe('—');
    expect(formatMetric('mda', null, { fallback: '—' })).toBe('—');
  });

  it('floors p-values', () => {
    expect(formatMetric('shapiro_wilk_p', 0.0000004)).toBe('<0.001');
    expect(formatMetric('p_value', 0.1242)).toBe('0.124');
  });
});

describe('formatMetric(value, options) is unchanged', () => {
  it('formats by options', () => {
    expect(formatMetric(13.7745, { metric: 'smape' })).toBe('13.77%');
    expect(formatMetric(12345.678)).toBe((12345.678).toLocaleString(undefined, {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    }));
    expect(formatMetric(0.61, { metric: 'mda' })).toBe('0.61');
    expect(formatMetric(null, { fallback: 'No score' })).toBe('No score');
    expect(formatMetric(1.23456, { precision: 4, grouping: false })).toBe('1.2346');
  });
});
