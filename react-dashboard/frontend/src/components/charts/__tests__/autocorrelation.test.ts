import { describe, it, expect } from 'vitest';
import {
  computeACF,
  computePACF,
  leadLagCorrelations,
  leadLagSentence,
  maxUsableLag,
  orderedSeries,
  seriesAutocorrelation,
  strongestLag,
  whiteNoiseBand,
} from '../autocorrelation';

/** A repeatable stream of numbers in [-0.5, 0.5). */
function noise(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return state / 4294967296 - 0.5;
  };
}

function ar1(phi: number, n: number, seed: number): number[] {
  const next = noise(seed);
  const out: number[] = [];
  let x = 0;
  for (let i = 0; i < n + 200; i++) {
    x = phi * x + next();
    if (i >= 200) out.push(x);
  }
  return out;
}

describe('computeACF / computePACF', () => {
  it('gives the textbook values for 1..5', () => {
    // mean 3, variance 2: lag 1 = (2 + 0 + 0 + 2) / 10, lag 2 = (0 + 0 - 0 ... ) worked by hand.
    const acf = computeACF([1, 2, 3, 4, 5], 2);
    expect(acf[0]).toBeCloseTo(1, 12);
    expect(acf[1]).toBeCloseTo(0.4, 12);
    expect(acf[2]).toBeCloseTo(-0.1, 12);
  });

  it('shows an AR(1) series as a decaying ACF and a PACF that cuts off after lag 1', () => {
    const series = ar1(0.8, 4000, 7);
    const acf = computeACF(series, 5);
    const pacf = computePACF(acf, 5);
    expect(acf[1]).toBeGreaterThan(0.75);
    expect(acf[1]).toBeLessThan(0.85);
    expect(acf[2]).toBeCloseTo(acf[1] ** 2, 1);
    expect(pacf[1]).toBeCloseTo(acf[1], 12);
    for (const lag of [2, 3, 4, 5]) expect(Math.abs(pacf[lag])).toBeLessThan(0.06);
  });

  it('returns zeros for a constant series', () => {
    expect(computeACF([4, 4, 4, 4], 2)).toEqual([0, 0, 0]);
  });
});

describe('seriesAutocorrelation', () => {
  it('leaves missing values out, counts them and reports the band for the values used', () => {
    const series = ar1(0.5, 60, 3);
    const withGaps = [...series.slice(0, 20), NaN, ...series.slice(20), NaN];
    const result = seriesAutocorrelation(withGaps, 24);
    expect(result).not.toBeNull();
    expect(result!.n).toBe(60);
    expect(result!.nMissing).toBe(2);
    expect(result!.band).toBeCloseTo(1.96 / Math.sqrt(60), 12);
    expect(result!.lags).toEqual(Array.from({ length: 24 }, (_, i) => i + 1));
    expect(result!.acf).toHaveLength(24);
    expect(result!.pacf).toHaveLength(24);
  });

  it('holds the lags to half the series', () => {
    expect(maxUsableLag(20, 24)).toBe(9);
    expect(seriesAutocorrelation(ar1(0.5, 20, 5), 24)!.lags).toHaveLength(9);
  });

  it('refuses a short or constant series', () => {
    expect(seriesAutocorrelation([1, 2, 3, 4, 5, 6, 7], 12)).toBeNull();
    expect(seriesAutocorrelation(Array(30).fill(2), 12)).toBeNull();
    expect(seriesAutocorrelation([NaN, NaN, 1, 2], 12)).toBeNull();
  });
});

describe('leadLagCorrelations', () => {
  const next = noise(11);
  const predictor = Array.from({ length: 200 }, () => next());
  // The outcome is the predictor three periods earlier.
  const outcome = predictor.map((_, t) => (t >= 3 ? predictor[t - 3] : NaN));

  it('finds the lag at which the predictor leads the outcome', () => {
    const points = leadLagCorrelations(predictor, outcome, 12);
    expect(points.map((p) => p.lag)).toEqual(Array.from({ length: 25 }, (_, i) => i - 12));
    const best = strongestLag(points)!;
    expect(best.lag).toBe(3);
    expect(best.r).toBeCloseTo(1, 10);
    expect(best.n).toBe(197);
    const same = points.find((p) => p.lag === 0)!;
    expect(Math.abs(same.r as number)).toBeLessThan(0.25);
  });

  it('reports the reverse direction with a negative lag', () => {
    const best = strongestLag(leadLagCorrelations(outcome, predictor, 12))!;
    expect(best.lag).toBe(-3);
    expect(best.r).toBeCloseTo(1, 10);
  });

  it('leaves out pairs with a missing value and returns null where nothing varies', () => {
    const points = leadLagCorrelations([1, NaN, 3, 4, 5, 6, 7, 8], [2, 4, NaN, 8, 10, 12, 14, 16], 0);
    expect(points).toEqual([{ lag: 0, r: expect.closeTo(1, 10), n: 6 }]);
    const flat = leadLagCorrelations([1, 1, 1, 1, 1, 1], [1, 2, 3, 4, 5, 6], 1);
    expect(flat.every((p) => p.r === null)).toBe(true);
    expect(strongestLag(flat)).toBeNull();
  });

  it('says which series comes first in plain words', () => {
    expect(leadLagSentence({ lag: 3, r: 0.912, n: 197 }, 'rigs', 'output')).toBe(
      'The strongest correlation is rigs 3 periods before output (r = 0.91, 197 pairs).',
    );
    expect(leadLagSentence({ lag: -1, r: -0.5, n: 40 }, 'rigs', 'output')).toBe(
      'The strongest correlation is output 1 period before rigs (r = -0.50, 40 pairs).',
    );
    expect(leadLagSentence({ lag: 0, r: 0.3, n: 40 }, 'rigs', 'output')).toBe(
      'The strongest correlation is in the same period (r = 0.30, 40 pairs).',
    );
    expect(leadLagSentence(null, 'rigs', 'output')).toBe(
      'There are too few paired values to relate rigs to output.',
    );
  });
});

describe('orderedSeries', () => {
  it('sorts rows by date, keeps a missing cell as NaN and counts undated and repeated dates', () => {
    const rows = [
      { date: '2024-03-01', y: 3, x: '30' },
      { date: '2024-01-01', y: 1, x: 10 },
      { date: null, y: 99, x: 99 },
      { date: '2024-02-01', y: undefined, x: 20 },
      { date: '2024-03-01', y: 4, x: 40 },
    ];
    const series = orderedSeries(rows, 'date', ['y', 'x']);
    expect(series.dates).toEqual(['2024-01-01', '2024-02-01', '2024-03-01', '2024-03-01']);
    expect(series.values.y[0]).toBe(1);
    expect(Number.isNaN(series.values.y[1])).toBe(true);
    expect(series.values.x.slice(0, 2)).toEqual([10, 20]);
    expect(series.undatedRows).toBe(1);
    expect(series.repeatedDates).toBe(1);
  });
});

describe('whiteNoiseBand', () => {
  it('is 1.96 over root n, and 0 with no values', () => {
    expect(whiteNoiseBand(100)).toBeCloseTo(0.196, 12);
    expect(whiteNoiseBand(0)).toBe(0);
  });
});
