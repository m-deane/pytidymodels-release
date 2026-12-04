import { describe, expect, it } from 'vitest';
import {
  boundedVariableCount,
  changeFromBaseline,
  draftFromFeature,
  observedOutcomeRange,
  onBoundWarning,
  outsideRangeWarning,
  variablesOnBound,
} from '../optimiseHelpers';

const fmt = (value: number) => value.toLocaleString('en-US', { maximumFractionDigits: 2 });

describe('draftFromFeature', () => {
  it('starts a predictor with a known range unticked, bounds prefilled', () => {
    expect(
      draftFromFeature({ name: 'brent', type: 'numeric', min: 30.8, max: 131.22, available: true }),
    ).toEqual({ selected: false, low: '30.8', high: '131.22', levels: [] });
  });

  it('invents no bounds when the range is unknown', () => {
    expect(draftFromFeature({ name: 'x', type: 'numeric', available: false })).toEqual({
      selected: false,
      low: '',
      high: '',
      levels: [],
    });
  });
});

describe('observedOutcomeRange', () => {
  const rows = [
    { actuals: 0, wflow_id: 'lm', group: 'Italy' },
    { actuals: 666, wflow_id: 'lm', group: 'Italy' },
    { actuals: 900, wflow_id: 'lm', group: 'Germany' },
    { actuals: 5000, wflow_id: 'tree', group: 'Italy' },
    { actuals: Number.NaN, wflow_id: 'lm', group: 'Italy' },
  ];

  it('covers one model and one group, counting a zero as a value', () => {
    expect(observedOutcomeRange(rows, 'lm', 'Italy')).toEqual({ min: 0, max: 666, n: 2 });
  });

  it('covers every group of the model when none is named', () => {
    expect(observedOutcomeRange(rows, 'lm', null)).toEqual({ min: 0, max: 900, n: 3 });
  });

  it('is null when no row carries an observed value', () => {
    expect(observedOutcomeRange(rows, 'missing', null)).toBeNull();
  });
});

describe('outsideRangeWarning', () => {
  const range = { min: 0, max: 666, n: 384 };

  it('names the prediction and the observed range', () => {
    const text = outsideRangeWarning(1423.28, range, 'refinery_kbd', fmt);
    expect(text).toContain('The predicted refinery_kbd of 1,423.28 is above the largest value');
    expect(text).toContain('observed refinery_kbd runs from 0 to 666');
    expect(text).toContain('extrapolation');
  });

  it('says below for a prediction under the smallest value', () => {
    expect(outsideRangeWarning(-5, range, 'y', fmt)).toContain('is below the smallest value');
  });

  it('is silent inside the range, at its ends, and when the range is unknown', () => {
    expect(outsideRangeWarning(521.6, range, 'y', fmt)).toBeNull();
    expect(outsideRangeWarning(666, range, 'y', fmt)).toBeNull();
    expect(outsideRangeWarning(1423, null, 'y', fmt)).toBeNull();
    expect(outsideRangeWarning(null, range, 'y', fmt)).toBeNull();
  });
});

describe('bounds', () => {
  const vars = {
    brent: { low: 30.8, high: 131.22 },
    dubai: { low: 28, high: 131.22 },
    wti: { low: 20, high: 120 },
    grade: { type: 'categorical' as const, levels: ['a', 'b'] },
  };

  it('lists the searched predictors that ended on Low or High', () => {
    expect(variablesOnBound({ brent: 30.8, dubai: 131.22, wti: 64.5, grade: 'a' }, vars)).toEqual([
      'brent',
      'dubai',
    ]);
    expect(boundedVariableCount(vars)).toBe(3);
  });

  it('warns with the count and the names when most are on a bound', () => {
    const text = onBoundWarning(['brent', 'dubai'], 3);
    expect(text).toContain('2 of the 3 inputs searched ended on their Low or High bound');
    expect(text).toContain('(brent, dubai)');
  });

  it('is silent when half or fewer are on a bound', () => {
    expect(onBoundWarning(['brent'], 2)).toBeNull();
    expect(onBoundWarning([], 3)).toBeNull();
    expect(onBoundWarning([], 0)).toBeNull();
  });
});

describe('changeFromBaseline', () => {
  it('is best minus baseline', () => {
    expect(changeFromBaseline(30.8, 75.12)).toBeCloseTo(-44.32, 10);
    expect(changeFromBaseline(5, 1)).toBe(4);
  });

  it('is null for a level or a missing baseline', () => {
    expect(changeFromBaseline('b', 'a')).toBeNull();
    expect(changeFromBaseline(5, undefined)).toBeNull();
  });
});
