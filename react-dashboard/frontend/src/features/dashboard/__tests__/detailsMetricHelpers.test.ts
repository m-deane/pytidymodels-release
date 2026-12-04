import { describe, expect, it } from 'vitest';

import {
  computedDiagnosticRows,
  diagnosticsRowsLabel,
  durbinWatsonStatus,
  durbinWatsonText,
  outlierText,
  overfitNote,
  pValueStatus,
  pValueText,
  residualChecks,
  storedDiagnosticRows,
  trainTestChange,
} from '../detailsMetricHelpers';

describe('trainTestChange', () => {
  it('reads a higher test error as worse, not as an improvement', () => {
    const change = trainTestChange('rmse', 89.8, 149.06);
    expect(change).toEqual({ tone: 'worse', text: '↑66%', title: 'Test is worse than train' });
  });

  it('reads a lower test error as better', () => {
    expect(trainTestChange('mae', 40, 30)?.tone).toBe('better');
    expect(trainTestChange('smape', 40, 30)?.text).toBe('↓25%');
  });

  it('reads a lower test R² or MDA as worse and a higher one as better', () => {
    expect(trainTestChange('rsq', 1.0, -0.24)).toMatchObject({ tone: 'much_worse', text: '↓124%' });
    expect(trainTestChange('rsq', 0.5, 0.6)?.tone).toBe('better');
    expect(trainTestChange('mda', 0.7, 0.6)?.tone).toBe('worse');
    expect(trainTestChange('mda', 0.6, 0.7)?.tone).toBe('better');
  });

  it('caps a huge change instead of printing a seven-digit percentage', () => {
    const change = trainTestChange('rmse', 0.00164, 48.47);
    expect(change).toMatchObject({ tone: 'much_worse', text: '↑>10× train' });
    expect(trainTestChange('rsq', 0.01, -5)?.text).toBe('↓>1000%');
  });

  it('says train is about 0 instead of dividing by it', () => {
    expect(trainTestChange('rmse', 0, 12)).toMatchObject({ tone: 'much_worse', text: 'train ≈ 0' });
    expect(trainTestChange('rmse', 1e-12, 12)?.text).toBe('train ≈ 0');
  });

  it('marks a doubling of the error as much worse', () => {
    expect(trainTestChange('rmse', 10, 20)?.tone).toBe('much_worse');
    expect(trainTestChange('rmse', 10, 19)?.tone).toBe('worse');
  });

  it('is null when a score is missing and neutral when they are equal', () => {
    expect(trainTestChange('rmse', undefined, 3)).toBeNull();
    expect(trainTestChange('rmse', 3, null)).toBeNull();
    expect(trainTestChange('rmse', Number.NaN, 3)).toBeNull();
    expect(trainTestChange('rmse', 3, 3)?.tone).toBe('same');
  });
});

describe('overfitNote', () => {
  it('names the ratio when test error is more than twice train error', () => {
    expect(overfitNote({ train_rmse: 10, test_rmse: 32 })).toMatch(
      /^Test RMSE is 3\.2 times train RMSE: .*likely overfit\.$/,
    );
    expect(overfitNote({ train_rmse: 0.00164, test_rmse: 48.47 })).toMatch(
      /^Test RMSE is more than 1,000 times train RMSE/,
    );
  });

  it('handles a train error of about 0', () => {
    expect(overfitNote({ train_rmse: 0, test_rmse: 48.47 })).toMatch(
      /^Train RMSE is about 0 but test RMSE is 48\.47/,
    );
  });

  it('falls back to MAE, then to the R² gap', () => {
    expect(overfitNote({ train_mae: 5, test_mae: 20 })).toMatch(/^Test MAE is 4\.0 times train MAE/);
    expect(overfitNote({ train_rmse: 10, test_rmse: 15, train_rsq: 1.0, test_rsq: -0.24 })).toMatch(
      /^Train R² is 1\.00 but test R² is -0\.24/,
    );
  });

  it('says nothing for an ordinary gap or missing scores', () => {
    expect(overfitNote({ train_rmse: 89.8, test_rmse: 149.06, train_rsq: 0.3, test_rsq: 0.08 })).toBeNull();
    expect(overfitNote({ test_rmse: 149.06 })).toBeNull();
    expect(overfitNote({})).toBeNull();
  });
});

describe('residualChecks', () => {
  it('counts only rows with a real residual', () => {
    const checks = residualChecks([1, -1, Number.NaN, null, undefined, 2, -2]);
    expect(checks.n).toBe(4);
  });

  it('computes Durbin-Watson from the series', () => {
    // Alternating residuals: strong negative autocorrelation, DW near 4.
    const alternating = Array.from({ length: 40 }, (_, i) => (i % 2 === 0 ? 1 : -1));
    expect(residualChecks(alternating).durbinWatson).toBeCloseTo(3.9, 1);
    // A slow drift: strong positive autocorrelation, DW near 0.
    const drift = Array.from({ length: 40 }, (_, i) => i - 20);
    expect(residualChecks(drift).durbinWatson ?? 9).toBeLessThan(0.1);
  });

  it('gives a high Jarque-Bera p for a symmetric bell shape and a low one for a heavy tail', () => {
    const bell = [-2, -1.5, -1, -1, -0.5, -0.5, -0.5, 0, 0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1.5, 2];
    expect(residualChecks(bell).jarqueBeraP ?? 0).toBeGreaterThan(0.05);
    const heavyTail = [...Array.from({ length: 30 }, () => 0.1), 50];
    expect(residualChecks(heavyTail).jarqueBeraP ?? 1).toBeLessThan(0.001);
  });

  it('counts residuals beyond 2 standard deviations', () => {
    const series = [...Array.from({ length: 30 }, (_, i) => (i % 2 === 0 ? 1 : -1)), 20];
    expect(residualChecks(series).outliers).toBe(1);
  });

  it('returns null, never a default, for what cannot be computed', () => {
    expect(residualChecks([])).toEqual({ n: 0, jarqueBeraP: null, durbinWatson: null, outliers: null });
    expect(residualChecks([0, 0, 0]).durbinWatson).toBeNull();
    expect(residualChecks([1, 2, 3]).jarqueBeraP).toBeNull();
    expect(residualChecks([5]).durbinWatson).toBeNull();
  });
});

describe('diagnostic text and status', () => {
  it('shows a dash and no verdict for a missing statistic', () => {
    expect(pValueText(undefined)).toBe('—');
    expect(pValueText(null)).toBe('—');
    expect(pValueStatus(undefined)).toBe('none');
    expect(durbinWatsonText(undefined)).toBe('—');
    expect(durbinWatsonStatus(Number.NaN)).toBe('none');
    expect(outlierText({ n: 0, jarqueBeraP: null, durbinWatson: null, outliers: null })).toBe('—');
  });

  it('formats and grades real statistics', () => {
    expect(pValueText(3.67e-7)).toBe('p<0.001');
    expect(pValueText(0.1242)).toBe('p=0.1242');
    expect(pValueStatus(0.1242)).toBe('pass');
    expect(pValueStatus(0.03)).toBe('warning');
    expect(pValueStatus(0.0003)).toBe('fail');
    expect(durbinWatsonText(1.2451)).toBe('DW=1.25');
    expect(durbinWatsonStatus(1.2451)).toBe('warning');
    expect(durbinWatsonStatus(2.11)).toBe('pass');
    expect(outlierText({ n: 191, jarqueBeraP: 0.2, durbinWatson: 1.4, outliers: 5 })).toBe(
      '5 of 191 beyond 2 sd',
    );
  });

  it('names the rows the card used', () => {
    expect(diagnosticsRowsLabel('all', 191)).toBe('Train and test rows, n=191');
    expect(diagnosticsRowsLabel('train', 153)).toBe('Train rows, n=153');
    expect(diagnosticsRowsLabel('test', 38)).toBe('Test rows, n=38');
  });
});

describe('computedDiagnosticRows', () => {
  it('names the browser-side normality test Jarque-Bera and gives the outlier count no verdict', () => {
    const rows = computedDiagnosticRows({ n: 191, jarqueBeraP: 0.0002, durbinWatson: 1.43, outliers: 5 });
    expect(rows.map((r) => r.label)).toEqual([
      'Normality (Jarque-Bera)',
      'Autocorrelation (Durbin-Watson)',
      'Outliers',
    ]);
    expect(rows.some((r) => /shapiro/i.test(r.label))).toBe(false);
    expect(rows[2]).toMatchObject({ status: 'none', value: '5 of 191 beyond 2 sd' });
  });

  it('has no rows, and so no invented statistic, when no residual rows are shown', () => {
    expect(computedDiagnosticRows(residualChecks([]))).toEqual([]);
  });

  it('shows a dash for a check the rows cannot support', () => {
    const rows = computedDiagnosticRows(residualChecks([1, 2, 3]));
    expect(rows[0]).toMatchObject({ value: '—', status: 'none' });
  });
});

describe('storedDiagnosticRows', () => {
  it('lists the four stored tests with their values', () => {
    const rows = storedDiagnosticRows({
      shapiro_wilk_p: 3.67e-7,
      durbin_watson: 1.2451,
      ljung_box_pvalue: 2.63e-14,
      breusch_pagan_p: 3.08e-4,
    });
    expect(rows.map((r) => [r.key, r.value, r.status])).toEqual([
      ['shapiro_wilk', 'p<0.001', 'fail'],
      ['durbin_watson', 'DW=1.25', 'warning'],
      ['ljung_box', 'p<0.001', 'fail'],
      ['breusch_pagan', 'p<0.001', 'fail'],
    ]);
  });

  it('shows a dash for every statistic the run did not store', () => {
    const rows = storedDiagnosticRows({});
    expect(rows).toHaveLength(4);
    for (const row of rows) {
      expect(row.value).toBe('—');
      expect(row.status).toBe('none');
    }
  });
});
