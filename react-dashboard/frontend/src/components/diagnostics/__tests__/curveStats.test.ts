import { describe, it, expect } from 'vitest';

import { curveStat, defaultCurveSplit } from '../curveStats';

describe('curveStat', () => {
  it('names the library statistics in words', () => {
    expect(curveStat('trend_score').label).toBe('Residual trend');
    expect(curveStat('trend_score_p').label).toBe('Residual trend p-value');
    expect(curveStat('envelope_coverage').label).toBe('Share of points inside the envelope');
    expect(curveStat('trend_score').hint).not.toBe('');
  });

  it('shows an unknown key in words, not as a column name', () => {
    expect(curveStat('some_new_stat')).toEqual({ label: 'Some new stat', hint: '' });
  });
});

describe('defaultCurveSplit', () => {
  it('opens on the test rows when the fit has any', () => {
    expect(defaultCurveSplit(['test', 'train'])).toBe('test');
    expect(defaultCurveSplit(['train'])).toBe('train');
    expect(defaultCurveSplit([])).toBe('train');
  });
});
