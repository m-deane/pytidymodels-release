/**
 * The Residuals view's Q-Q panel and the QQ Plot view draw the same points:
 * standardised residuals against standard normal quantiles.
 */
import { describe, it, expect } from 'vitest';

import { normalQQPoints, normalQuantile } from '../modelDetailsHelpers';

describe('normalQuantile', () => {
  it('matches known standard normal quantiles', () => {
    expect(normalQuantile(0.5)).toBeCloseTo(0, 2);
    expect(normalQuantile(0.975)).toBeCloseTo(1.96, 2);
    expect(normalQuantile(0.025)).toBeCloseTo(-1.96, 2);
    expect(normalQuantile(0.8413)).toBeCloseTo(1, 2);
  });
});

describe('normalQQPoints', () => {
  it('plots normal quantiles on x, not the rank fraction', () => {
    const residuals = [3, -1, 0, 1, -3, 2, -2];
    const { theoretical, standardized } = normalQQPoints(residuals);
    expect(theoretical).toHaveLength(7);
    // A rank fraction would run from 0 to 1; normal quantiles are symmetric
    // about 0 and reach beyond +/-1 for seven points.
    expect(theoretical[0]).toBeLessThan(-1);
    expect(theoretical[6]).toBeGreaterThan(1);
    expect(theoretical[3]).toBeCloseTo(0, 2);
    expect(theoretical[0]).toBeCloseTo(-theoretical[6], 6);
    // Residuals are sorted and standardised (mean 0, sd 2 here).
    expect(standardized).toEqual([-1.5, -1, -0.5, 0, 0.5, 1, 1.5]);
  });

  it('puts a normal sample close to the line y = x', () => {
    // Exact normal quantiles of 99 plotting positions, scaled and shifted.
    const sample = Array.from({ length: 99 }, (_, i) => 10 + 4 * normalQuantile((i + 0.5) / 99));
    const { theoretical, standardized } = normalQQPoints(sample);
    theoretical.forEach((q, i) => expect(Math.abs(standardized[i] - q)).toBeLessThan(0.05));
  });

  it('leaves out missing residuals and handles empty and constant samples', () => {
    expect(normalQQPoints([])).toEqual({ theoretical: [], standardized: [] });
    expect(normalQQPoints([null, undefined, NaN, Infinity])).toEqual({
      theoretical: [],
      standardized: [],
    });
    const constant = normalQQPoints([2, 2, null, 2]);
    expect(constant.theoretical).toHaveLength(3);
    expect(constant.standardized).toEqual([0, 0, 0]);
  });
});
