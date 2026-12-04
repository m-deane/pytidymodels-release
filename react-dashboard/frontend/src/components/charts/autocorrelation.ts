/**
 * Autocorrelation, partial autocorrelation and lead-lag cross-correlation of
 * plain number series. Shared by the residual ACF/PACF plot and the Explore
 * page's Autocorrelation card.
 */
import { cellNumber, cellTimestamp } from '../../utils/cellValues';

/**
 * Compute the autocorrelation function for a given series.
 * ACF(k) = Cov(X_t, X_{t+k}) / Var(X_t)
 */
export function computeACF(values: number[], maxLag: number): number[] {
  const n = values.length;
  const mean = values.reduce((s, v) => s + v, 0) / n;
  const variance = values.reduce((s, v) => s + (v - mean) ** 2, 0) / n;

  if (variance === 0) return Array(maxLag + 1).fill(0);

  const acf: number[] = [];
  for (let k = 0; k <= maxLag; k++) {
    let sum = 0;
    for (let t = 0; t < n - k; t++) {
      sum += (values[t] - mean) * (values[t + k] - mean);
    }
    acf.push(sum / (n * variance));
  }
  return acf;
}

/**
 * Compute the partial autocorrelation function using the Durbin-Levinson algorithm.
 */
export function computePACF(acfValues: number[], maxLag: number): number[] {
  const pacf: number[] = [1]; // PACF at lag 0 is 1

  if (maxLag === 0) return pacf;

  // Durbin-Levinson recursion
  let prevCoeffs: number[] = [acfValues[1]];
  pacf.push(acfValues[1]);

  for (let k = 2; k <= maxLag; k++) {
    // Compute the k-th partial autocorrelation
    let num = acfValues[k];
    for (let j = 0; j < prevCoeffs.length; j++) {
      num -= prevCoeffs[j] * acfValues[k - 1 - j];
    }

    let den = 1;
    for (let j = 0; j < prevCoeffs.length; j++) {
      den -= prevCoeffs[j] * acfValues[j + 1];
    }

    const phi = den === 0 ? 0 : num / den;
    pacf.push(phi);

    // Update coefficients
    const newCoeffs: number[] = [];
    for (let j = 0; j < prevCoeffs.length; j++) {
      newCoeffs.push(prevCoeffs[j] - phi * prevCoeffs[prevCoeffs.length - 1 - j]);
    }
    newCoeffs.push(phi);
    prevCoeffs = newCoeffs;
  }

  return pacf;
}

/** The half-width of the 95% band around zero for a series of n values. */
export function whiteNoiseBand(n: number): number {
  return n > 0 ? 1.96 / Math.sqrt(n) : 0;
}

/** The largest lag a series of n values supports (at most half its length). */
export function maxUsableLag(n: number, requested: number): number {
  return Math.max(0, Math.min(Math.floor(requested), Math.floor(n / 2) - 1));
}

export interface OrderedSeries {
  /** One entry per kept row, in time order. */
  dates: string[];
  /** Per column, the values in the same order; NaN where the cell is missing. */
  values: Record<string, number[]>;
  /** Rows left out because their date cell could not be read. */
  undatedRows: number;
  /** Dates that appear on more than one row: the rows are not one series. */
  repeatedDates: number;
}

/**
 * The rows in time order with the named columns read as numbers. Rows with no
 * readable date are left out and counted; a missing cell stays NaN.
 */
export function orderedSeries(
  rows: Record<string, unknown>[],
  dateColumn: string,
  columns: string[],
): OrderedSeries {
  const dated: { at: string; row: Record<string, unknown> }[] = [];
  let undatedRows = 0;
  for (const row of rows) {
    const at = cellTimestamp(row[dateColumn]);
    if (at === null) undatedRows += 1;
    else dated.push({ at, row });
  }
  dated.sort((a, b) => (a.at < b.at ? -1 : a.at > b.at ? 1 : 0));
  let repeatedDates = 0;
  for (let i = 1; i < dated.length; i++) {
    if (dated[i].at === dated[i - 1].at && (i === 1 || dated[i - 2].at !== dated[i].at)) {
      repeatedDates += 1;
    }
  }
  const values: Record<string, number[]> = {};
  for (const column of columns) values[column] = dated.map(({ row }) => cellNumber(row[column]));
  return { dates: dated.map((d) => d.at), values, undatedRows, repeatedDates };
}

export interface SeriesAutocorrelation {
  /** Lags 1..maxLag. */
  lags: number[];
  acf: number[];
  pacf: number[];
  /** Values used. */
  n: number;
  /** Missing values left out; the remaining values are treated as consecutive. */
  nMissing: number;
  band: number;
}

/** Fewest values for which the card draws autocorrelations. */
export const MIN_AUTOCORRELATION_VALUES = 8;

/**
 * ACF and PACF of one series at lags 1..maxLag. Missing values are left out
 * and counted. Null when fewer than MIN_AUTOCORRELATION_VALUES remain or the
 * series does not vary.
 */
export function seriesAutocorrelation(values: number[], maxLag: number): SeriesAutocorrelation | null {
  const present = values.filter((v) => Number.isFinite(v));
  const n = present.length;
  if (n < MIN_AUTOCORRELATION_VALUES) return null;
  const first = present[0];
  if (present.every((v) => v === first)) return null;
  const lagCount = maxUsableLag(n, maxLag);
  if (lagCount < 1) return null;
  const acf = computeACF(present, lagCount);
  const pacf = computePACF(acf, lagCount);
  return {
    lags: acf.slice(1).map((_, i) => i + 1),
    acf: acf.slice(1),
    pacf: pacf.slice(1),
    n,
    nMissing: values.length - n,
    band: whiteNoiseBand(n),
  };
}

export interface LeadLagPoint {
  /** Positive: the predictor's value `lag` steps earlier, against the outcome now. */
  lag: number;
  /** Pearson correlation; null with fewer than 3 pairs or no variation. */
  r: number | null;
  /** Pairs with both values present. */
  n: number;
}

function pearson(xs: number[], ys: number[]): number | null {
  const n = xs.length;
  if (n < 3) return null;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  if (sxx === 0 || syy === 0) return null;
  return sxy / Math.sqrt(sxx * syy);
}

/**
 * Correlation of predictor(t - lag) with outcome(t) for lag = -maxLag..maxLag.
 * The two arrays are row-aligned and in time order. A positive lag asks whether
 * earlier predictor values go with later outcome values (the predictor leads);
 * a negative lag asks the reverse. Pairs with a missing value are left out.
 */
export function leadLagCorrelations(predictor: number[], outcome: number[], maxLag: number): LeadLagPoint[] {
  const n = Math.min(predictor.length, outcome.length);
  const span = maxUsableLag(n, maxLag);
  const points: LeadLagPoint[] = [];
  for (let lag = 0 - span; lag <= span; lag++) {
    const xs: number[] = [];
    const ys: number[] = [];
    for (let t = Math.max(0, lag); t < Math.min(n, n + lag); t++) {
      const x = predictor[t - lag];
      const y = outcome[t];
      if (Number.isFinite(x) && Number.isFinite(y)) {
        xs.push(x);
        ys.push(y);
      }
    }
    points.push({ lag, r: pearson(xs, ys), n: xs.length });
  }
  return points;
}

/** The lag with the largest absolute correlation; null when none is defined. */
export function strongestLag(points: LeadLagPoint[]): LeadLagPoint | null {
  let best: LeadLagPoint | null = null;
  for (const point of points) {
    if (point.r === null) continue;
    if (best === null || Math.abs(point.r) > Math.abs(best.r as number)) best = point;
  }
  return best;
}

/** One plain sentence describing the strongest lead-lag relation. */
export function leadLagSentence(point: LeadLagPoint | null, predictor: string, outcome: string): string {
  if (point === null || point.r === null) {
    return `There are too few paired values to relate ${predictor} to ${outcome}.`;
  }
  const r = point.r.toFixed(2);
  if (point.lag === 0) {
    return `The strongest correlation is in the same period (r = ${r}, ${point.n} pairs).`;
  }
  const steps = Math.abs(point.lag);
  const unit = steps === 1 ? 'period' : 'periods';
  return point.lag > 0
    ? `The strongest correlation is ${predictor} ${steps} ${unit} before ${outcome} (r = ${r}, ${point.n} pairs).`
    : `The strongest correlation is ${outcome} ${steps} ${unit} before ${predictor} (r = ${r}, ${point.n} pairs).`;
}
