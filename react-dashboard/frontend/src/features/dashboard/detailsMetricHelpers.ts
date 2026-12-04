/**
 * Pure helpers for two Model Details cards: Performance Metrics (the change
 * from train to test, and the overfit line) and Residual Diagnostics (the
 * checks computed here from the shown rows, and the statistics stored at fit).
 */
import { formatMetric } from '../../utils/numberFormat';
import { isMetricLowerBetter } from './model-comparison/helpers';

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

/** A train value this close to zero has no meaningful percentage change. */
const NEAR_ZERO = 1e-9;

// ============================================
// Performance Metrics: train to test
// ============================================

/** How test compares with train for one metric, given the metric's direction. */
export type ChangeTone = 'better' | 'worse' | 'much_worse' | 'same';

export interface TrainTestChange {
  tone: ChangeTone;
  /** Short text beside the test value, e.g. "↑66%", "↑>10× train", "train ≈ 0". */
  text: string;
  /** Sentence for the title attribute. */
  title: string;
}

/** Theme class of each tone. */
export const CHANGE_TONE_CLASS: Record<ChangeTone, string> = {
  better: 'text-[var(--success-text)]',
  worse: 'text-[var(--warning-text)]',
  much_worse: 'text-[var(--destructive-text)]',
  same: 'text-[var(--text-muted)]',
};

/**
 * The change from the train score to the test score of one metric. Whether a
 * rise is good or bad comes from the metric's direction (`isMetricLowerBetter`:
 * a higher RMSE is worse, a higher R² or MDA is better). Null when either
 * score is missing.
 */
export function trainTestChange(
  metric: string,
  train: unknown,
  test: unknown,
): TrainTestChange | null {
  if (!isFiniteNumber(train) || !isFiniteNumber(test)) return null;
  const diff = test - train;
  if (diff === 0) {
    return { tone: 'same', text: 'same as train', title: 'Test equals train' };
  }
  const worse = isMetricLowerBetter(metric) ? diff > 0 : diff < 0;
  const title = worse ? 'Test is worse than train' : 'Test is better than train';
  if (Math.abs(train) < NEAR_ZERO) {
    // No percentage of (about) zero: say so instead of printing millions of %.
    return { tone: worse ? 'much_worse' : 'better', text: 'train ≈ 0', title };
  }
  const arrow = diff < 0 ? '↓' : '↑';
  const pct = (Math.abs(diff) / Math.abs(train)) * 100;
  let text: string;
  if (pct > 1000) {
    text = diff > 0 && test / train > 0 ? `${arrow}>10× train` : `${arrow}>1000%`;
  } else {
    text = `${arrow}${pct.toFixed(0)}%`;
  }
  if (!worse) return { tone: 'better', text, title };
  return { tone: pct >= 100 ? 'much_worse' : 'worse', text, title };
}

export interface OverfitScores {
  train_rmse?: number | null;
  test_rmse?: number | null;
  train_mae?: number | null;
  test_mae?: number | null;
  train_rsq?: number | null;
  test_rsq?: number | null;
}

function timesText(ratio: number): string {
  if (ratio >= 1000) return 'more than 1,000';
  if (ratio >= 10) return ratio.toFixed(0);
  return ratio.toFixed(1);
}

/**
 * One sentence when the scores point to overfitting: test error more than
 * twice train error (RMSE, else MAE), or train R² more than 0.3 above test
 * R². Null otherwise, or when the scores needed are missing.
 */
export function overfitNote(scores: OverfitScores): string | null {
  const errors: Array<[string, unknown, unknown]> = [
    ['RMSE', scores.train_rmse, scores.test_rmse],
    ['MAE', scores.train_mae, scores.test_mae],
  ];
  const tail = 'the model fits its training rows far better than held-out rows, so it is likely overfit.';
  for (const [label, train, test] of errors) {
    if (!isFiniteNumber(train) || !isFiniteNumber(test) || train < 0 || test <= 0) continue;
    if (train < NEAR_ZERO) {
      return `Train ${label} is about 0 but test ${label} is ${formatMetric(label.toLowerCase(), test)}: ${tail}`;
    }
    const ratio = test / train;
    if (ratio > 2) return `Test ${label} is ${timesText(ratio)} times train ${label}: ${tail}`;
    break;
  }
  const { train_rsq: trainRsq, test_rsq: testRsq } = scores;
  if (isFiniteNumber(trainRsq) && isFiniteNumber(testRsq) && trainRsq - testRsq > 0.3) {
    return `Train R² is ${trainRsq.toFixed(2)} but test R² is ${testRsq.toFixed(2)}: ${tail}`;
  }
  return null;
}

// ============================================
// Residual Diagnostics
// ============================================

export type CheckStatus = 'pass' | 'warning' | 'fail' | 'none';

/** Checks computed in the browser from the residuals of the rows shown. */
export interface ResidualChecks {
  /** Rows with a real residual. */
  n: number;
  /** Jarque-Bera normality p-value; null with fewer than 8 rows or no spread. */
  jarqueBeraP: number | null;
  /** Durbin-Watson statistic; null with fewer than 2 rows or all-zero residuals. */
  durbinWatson: number | null;
  /** Residuals more than 2 standard deviations from their mean; null with no rows. */
  outliers: number | null;
}

/**
 * Jarque-Bera, Durbin-Watson and a 2-sd outlier count of a residual series.
 * Missing residuals (a lag model's unfitted lead-in rows) are left out. A
 * statistic that cannot be computed is null: nothing is defaulted.
 */
export function residualChecks(residuals: readonly unknown[]): ResidualChecks {
  const r = residuals.filter(isFiniteNumber);
  const n = r.length;
  if (n === 0) return { n: 0, jarqueBeraP: null, durbinWatson: null, outliers: null };

  let dwNum = 0;
  let dwDen = 0;
  for (let i = 1; i < n; i++) dwNum += (r[i] - r[i - 1]) ** 2;
  for (let i = 0; i < n; i++) dwDen += r[i] ** 2;
  const durbinWatson = n >= 2 && dwDen > 0 ? dwNum / dwDen : null;

  const mean = r.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(r.reduce((sum, v) => sum + (v - mean) ** 2, 0) / n);
  const outliers = r.filter((v) => Math.abs(v - mean) > 2 * sd).length;

  // JB = n/6 * (S^2 + K^2/4), S skewness, K excess kurtosis; under normality it
  // is chi-squared with 2 degrees of freedom, whose upper tail is exp(-JB/2).
  let jarqueBeraP: number | null = null;
  if (n >= 8 && sd > 0) {
    const skew = r.reduce((sum, v) => sum + ((v - mean) / sd) ** 3, 0) / n;
    const kurt = r.reduce((sum, v) => sum + ((v - mean) / sd) ** 4, 0) / n - 3;
    const jb = (n / 6) * (skew * skew + (kurt * kurt) / 4);
    jarqueBeraP = Math.min(1, Math.exp(-jb / 2));
  }
  return { n, jarqueBeraP, durbinWatson, outliers };
}

/** A p-value where a high value is the good outcome (normality, independence). */
export function pValueStatus(p: number | null | undefined): CheckStatus {
  if (!isFiniteNumber(p)) return 'none';
  return p > 0.05 ? 'pass' : p > 0.01 ? 'warning' : 'fail';
}

/** Durbin-Watson: between 1.5 and 2.5 reads as no first-order autocorrelation. */
export function durbinWatsonStatus(dw: number | null | undefined): CheckStatus {
  if (!isFiniteNumber(dw)) return 'none';
  return dw > 1.5 && dw < 2.5 ? 'pass' : 'warning';
}

/** P-value text: '—' when missing, '<0.001' below the floor. */
export function pValueText(p: number | null | undefined): string {
  if (!isFiniteNumber(p)) return '—';
  if (p < 0.001) return 'p<0.001';
  return `p=${p.toFixed(4)}`;
}

/** Durbin-Watson text: '—' when missing. */
export function durbinWatsonText(dw: number | null | undefined): string {
  return isFiniteNumber(dw) ? `DW=${dw.toFixed(2)}` : '—';
}

/** Outlier count text naming the rule, e.g. "5 of 191 beyond 2 sd". */
export function outlierText(checks: ResidualChecks): string {
  return checks.outliers === null ? '—' : `${checks.outliers} of ${checks.n} beyond 2 sd`;
}

/** Which rows the browser-side checks used, e.g. "Train rows, n=153". */
export function diagnosticsRowsLabel(split: 'all' | 'train' | 'test', n: number): string {
  const rows = split === 'train' ? 'Train rows' : split === 'test' ? 'Test rows' : 'Train and test rows';
  return `${rows}, n=${n}`;
}

export interface DiagnosticRow {
  key: string;
  label: string;
  status: CheckStatus;
  /** '—' when the statistic is not available. */
  value: string;
}

/**
 * Rows for the checks computed in the browser. The normality test is named
 * for what it is (Jarque-Bera, not the Shapiro-Wilk the library stores), and
 * the outlier count names its rule and carries no verdict.
 */
export function computedDiagnosticRows(checks: ResidualChecks): DiagnosticRow[] {
  if (checks.n === 0) return [];
  return [
    {
      key: 'jarque_bera',
      label: 'Normality (Jarque-Bera)',
      status: pValueStatus(checks.jarqueBeraP),
      value: pValueText(checks.jarqueBeraP),
    },
    {
      key: 'durbin_watson',
      label: 'Autocorrelation (Durbin-Watson)',
      status: durbinWatsonStatus(checks.durbinWatson),
      value: durbinWatsonText(checks.durbinWatson),
    },
    { key: 'outliers', label: 'Outliers', status: 'none', value: outlierText(checks) },
  ];
}

export interface StoredDiagnostics {
  shapiro_wilk_p?: number | null;
  durbin_watson?: number | null;
  ljung_box_pvalue?: number | null;
  breusch_pagan_p?: number | null;
}

export interface StoredDiagnosticRow extends DiagnosticRow {
  key: 'shapiro_wilk' | 'durbin_watson' | 'ljung_box' | 'breusch_pagan';
}

/**
 * The residual tests the library ran on the training residuals when the model
 * was fitted, one row each. A statistic the run did not store reads '—' with
 * no verdict.
 */
export function storedDiagnosticRows(model: StoredDiagnostics): StoredDiagnosticRow[] {
  return [
    {
      key: 'shapiro_wilk',
      label: 'Normality (Shapiro-Wilk)',
      status: pValueStatus(model.shapiro_wilk_p),
      value: pValueText(model.shapiro_wilk_p),
    },
    {
      key: 'durbin_watson',
      label: 'Autocorrelation (Durbin-Watson)',
      status: durbinWatsonStatus(model.durbin_watson),
      value: durbinWatsonText(model.durbin_watson),
    },
    {
      key: 'ljung_box',
      label: 'Autocorrelation (Ljung-Box)',
      status: pValueStatus(model.ljung_box_pvalue),
      value: pValueText(model.ljung_box_pvalue),
    },
    {
      key: 'breusch_pagan',
      label: 'Constant variance (Breusch-Pagan)',
      status: pValueStatus(model.breusch_pagan_p),
      value: pValueText(model.breusch_pagan_p),
    },
  ];
}
