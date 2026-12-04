/**
 * Member Weights: a negative weight is active and is drawn left of zero; only
 * a zero weight is inactive.
 */
import { describe, it, expect } from 'vitest';
import { countActiveWeights, isActiveWeight, weightBar, weightScale } from '../memberWeightBars';

describe('active members', () => {
  it('counts negative weights as active and only zero as inactive', () => {
    // The Elastic Net stack from the review: one positive, three negative.
    expect(countActiveWeights([0.11, -0.02, -0.09, -0.45])).toBe(4);
    expect(countActiveWeights([0.7, 0, -0.3, 0])).toBe(2);
    expect(isActiveWeight(-0.45)).toBe(true);
    expect(isActiveWeight(0)).toBe(false);
    expect(isActiveWeight(-0)).toBe(false);
    expect(isActiveWeight(Number.NaN)).toBe(false);
  });
});

describe('bars', () => {
  it('fills from the left edge when no weight is negative, a weight of 1 filling the track', () => {
    const scale = weightScale([0.7, 0.3, 0]);
    expect(scale).toEqual({ diverging: false, maxAbs: 1 });
    expect(weightBar(0.7, scale)).toEqual({ side: 'positive', leftPct: 0, widthPct: 70, zeroPct: 0 });
    expect(weightBar(0, scale)).toEqual({ side: 'zero', leftPct: 0, widthPct: 0, zeroPct: 0 });
  });

  it('draws a negative weight left of a centre zero line and a positive one right of it', () => {
    const scale = weightScale([0.11, -0.02, -0.09, -0.45]);
    expect(scale.diverging).toBe(true);
    const negative = weightBar(-0.45, scale);
    expect(negative.side).toBe('negative');
    expect(negative.zeroPct).toBe(50);
    expect(negative.widthPct).toBeCloseTo(22.5);
    expect(negative.leftPct + negative.widthPct).toBeCloseTo(50);
    const positive = weightBar(0.11, scale);
    expect(positive.side).toBe('positive');
    expect(positive.leftPct).toBe(50);
    expect(positive.widthPct).toBeCloseTo(5.5);
    // The larger coefficient has the longer bar, whatever its sign.
    expect(negative.widthPct).toBeGreaterThan(positive.widthPct);
  });

  it('keeps every bar inside the track when a weight is larger than 1', () => {
    const scale = weightScale([1.8, -0.9]);
    expect(scale.maxAbs).toBe(1.8);
    const big = weightBar(1.8, scale);
    expect(big.leftPct + big.widthPct).toBeLessThanOrEqual(100);
    const negative = weightBar(-0.9, scale);
    expect(negative.leftPct).toBeGreaterThanOrEqual(0);
    expect(negative.widthPct).toBeCloseTo(25);
  });
});
