/**
 * Tests for metric color coding utility.
 *
 * Verifies that getMetricColor returns correct colors for
 * higher-is-better, lower-is-better, and neutral metrics.
 */

import { describe, it, expect } from 'vitest';
import { getMetricColor, isHigherBetter, evaluateGroupR2Regime, classifyVif } from '../metricThresholds';

import { NEUTRAL_TEXT, STATUS_TEXT } from '../statusColors';

// U9: the colours are theme-token mixes, not fixed hex values.
const COLOR_GOOD = STATUS_TEXT.good;
const COLOR_WARNING = STATUS_TEXT.fair;
const COLOR_BAD = STATUS_TEXT.poor;
const COLOR_NEUTRAL = NEUTRAL_TEXT;

// ---------------------------------------------------------------
// getMetricColor
// ---------------------------------------------------------------

describe('getMetricColor', () => {
  describe('higher-is-better metrics', () => {
    it('returns green for R-squared > 0.8', () => {
      expect(getMetricColor('rsq', 0.95)).toBe(COLOR_GOOD);
      expect(getMetricColor('rsq', 0.81)).toBe(COLOR_GOOD);
    });

    it('returns yellow for R-squared between 0.5 and 0.8', () => {
      expect(getMetricColor('rsq', 0.7)).toBe(COLOR_WARNING);
      expect(getMetricColor('rsq', 0.51)).toBe(COLOR_WARNING);
    });

    it('returns red for R-squared < 0.5', () => {
      expect(getMetricColor('rsq', 0.3)).toBe(COLOR_BAD);
      expect(getMetricColor('rsq', 0.0)).toBe(COLOR_BAD);
    });

    it('handles R-squared aliases', () => {
      expect(getMetricColor('r²', 0.9)).toBe(COLOR_GOOD);
      expect(getMetricColor('r_squared', 0.9)).toBe(COLOR_GOOD);
      expect(getMetricColor('adjusted_rsq', 0.9)).toBe(COLOR_GOOD);
      expect(getMetricColor('adj_rsq', 0.9)).toBe(COLOR_GOOD);
    });

    it('handles test-prefixed metric names', () => {
      expect(getMetricColor('test_rsq', 0.85)).toBe(COLOR_GOOD);
      expect(getMetricColor('train_rsq', 0.3)).toBe(COLOR_BAD);
    });

    it('handles MDA metric', () => {
      // MDA is a fraction in [0, 1].
      expect(getMetricColor('mda', 0.7)).toBe(COLOR_GOOD);
      expect(getMetricColor('mda', 0.55)).toBe(COLOR_WARNING);
      expect(getMetricColor('mda', 0.4)).toBe(COLOR_BAD);
    });
  });

  describe('lower-is-better metrics (percentage errors)', () => {
    it('returns green for MAPE < 10%', () => {
      expect(getMetricColor('mape', 5)).toBe(COLOR_GOOD);
      expect(getMetricColor('mape', 9.9)).toBe(COLOR_GOOD);
    });

    it('returns yellow for MAPE between 10% and 20%', () => {
      expect(getMetricColor('mape', 15)).toBe(COLOR_WARNING);
      expect(getMetricColor('mape', 19)).toBe(COLOR_WARNING);
    });

    it('returns red for MAPE > 20%', () => {
      expect(getMetricColor('mape', 25)).toBe(COLOR_BAD);
      expect(getMetricColor('mape', 100)).toBe(COLOR_BAD);
    });

    it('handles SMAPE the same as MAPE', () => {
      expect(getMetricColor('smape', 5)).toBe(COLOR_GOOD);
      expect(getMetricColor('smape', 15)).toBe(COLOR_WARNING);
      expect(getMetricColor('smape', 25)).toBe(COLOR_BAD);
    });

    it('handles test-prefixed percentage errors', () => {
      expect(getMetricColor('test_mape', 8)).toBe(COLOR_GOOD);
      expect(getMetricColor('test_smape', 22)).toBe(COLOR_BAD);
    });
  });

  describe('neutral/scale-dependent metrics', () => {
    it('returns neutral for RMSE regardless of value', () => {
      expect(getMetricColor('rmse', 0.001)).toBe(COLOR_NEUTRAL);
      expect(getMetricColor('rmse', 1000000)).toBe(COLOR_NEUTRAL);
    });

    it('returns neutral for MAE', () => {
      expect(getMetricColor('mae', 5)).toBe(COLOR_NEUTRAL);
    });

    it('returns neutral for MSE', () => {
      expect(getMetricColor('mse', 100)).toBe(COLOR_NEUTRAL);
    });

    it('returns neutral for information criteria', () => {
      expect(getMetricColor('aic', -500)).toBe(COLOR_NEUTRAL);
      expect(getMetricColor('bic', 200)).toBe(COLOR_NEUTRAL);
      expect(getMetricColor('hqic', 150)).toBe(COLOR_NEUTRAL);
    });

    it('returns neutral for diagnostic tests', () => {
      expect(getMetricColor('durbin_watson', 2.0)).toBe(COLOR_NEUTRAL);
      expect(getMetricColor('ljung_box', 0.5)).toBe(COLOR_NEUTRAL);
    });

    it('returns neutral for test-prefixed scale-dependent metrics', () => {
      expect(getMetricColor('test_rmse', 42)).toBe(COLOR_NEUTRAL);
      expect(getMetricColor('train_mae', 7)).toBe(COLOR_NEUTRAL);
    });
  });

  describe('unknown metrics', () => {
    it('returns neutral for unrecognized metric names', () => {
      expect(getMetricColor('custom_metric', 42)).toBe(COLOR_NEUTRAL);
      expect(getMetricColor('my_score', 0.9)).toBe(COLOR_NEUTRAL);
    });
  });

  describe('edge cases', () => {
    it('returns neutral for NaN values', () => {
      expect(getMetricColor('rsq', NaN)).toBe(COLOR_NEUTRAL);
    });

    it('handles boundary values for higher-is-better', () => {
      // 0.8 is not > 0.8, so should be yellow
      expect(getMetricColor('rsq', 0.8)).toBe(COLOR_WARNING);
      // 0.5 is not > 0.5, so should be red
      expect(getMetricColor('rsq', 0.5)).toBe(COLOR_BAD);
    });

    it('handles boundary values for lower-is-better', () => {
      // 10 is not < 10, so should be yellow
      expect(getMetricColor('mape', 10)).toBe(COLOR_WARNING);
      // 20 is not < 20, so should be red
      expect(getMetricColor('mape', 20)).toBe(COLOR_BAD);
    });

    it('is case insensitive', () => {
      expect(getMetricColor('RMSE', 5)).toBe(COLOR_NEUTRAL);
      expect(getMetricColor('RSQ', 0.9)).toBe(COLOR_GOOD);
    });

    it('converts spaces to underscores', () => {
      expect(getMetricColor('durbin watson', 2.0)).toBe(COLOR_NEUTRAL);
    });

    it('handles negative values for higher-is-better', () => {
      expect(getMetricColor('rsq', -0.5)).toBe(COLOR_BAD);
    });
  });
});

// ---------------------------------------------------------------
// isHigherBetter
// ---------------------------------------------------------------

describe('isHigherBetter', () => {
  it('returns true for R-squared', () => {
    expect(isHigherBetter('rsq')).toBe(true);
    expect(isHigherBetter('r²')).toBe(true);
    expect(isHigherBetter('adjusted_rsq')).toBe(true);
  });

  it('returns true for MDA', () => {
    expect(isHigherBetter('mda')).toBe(true);
  });

  it('returns false for MAPE and SMAPE', () => {
    expect(isHigherBetter('mape')).toBe(false);
    expect(isHigherBetter('smape')).toBe(false);
  });

  it('returns null for neutral metrics', () => {
    expect(isHigherBetter('rmse')).toBeNull();
    expect(isHigherBetter('mae')).toBeNull();
    expect(isHigherBetter('aic')).toBeNull();
  });

  it('returns null for unknown metrics', () => {
    expect(isHigherBetter('my_custom_metric')).toBeNull();
  });

  it('strips test_/train_ prefix', () => {
    expect(isHigherBetter('test_rsq')).toBe(true);
    expect(isHigherBetter('train_mape')).toBe(false);
    expect(isHigherBetter('test_rmse')).toBeNull();
  });
});

// ---------------------------------------------------------------
// H4: evaluateGroupR2Regime — flag regime shifts on held-out splits
// ---------------------------------------------------------------

describe('evaluateGroupR2Regime', () => {
  it('flags critical when more than 50% of groups have negative test R²', () => {
    const perGroup = [
      { group: 'A', testR2: -0.1 },
      { group: 'B', testR2: 0.3 },
      { group: 'C', testR2: -1.5 },
      { group: 'D', testR2: -5.0 },
    ];
    const result = evaluateGroupR2Regime(perGroup);
    expect(result.severity).toBe('critical');
    expect(result.negativeFraction).toBeCloseTo(0.75);
    expect(result.negativeGroups).toEqual(['A', 'C', 'D']);
  });

  it('returns warn when some (but not most) groups have negative test R²', () => {
    const perGroup = [
      { group: 'A', testR2: 0.5 },
      { group: 'B', testR2: 0.7 },
      { group: 'C', testR2: -0.2 },
    ];
    const result = evaluateGroupR2Regime(perGroup);
    expect(result.severity).toBe('warn');
    expect(result.negativeGroups).toEqual(['C']);
  });

  it('returns ok when all groups have positive test R²', () => {
    const perGroup = [
      { group: 'A', testR2: 0.5 },
      { group: 'B', testR2: 0.7 },
    ];
    const result = evaluateGroupR2Regime(perGroup);
    expect(result.severity).toBe('ok');
    expect(result.negativeFraction).toBe(0);
  });

  it('returns ok for an empty group list', () => {
    expect(evaluateGroupR2Regime([]).severity).toBe('ok');
  });
});

// ---------------------------------------------------------------
// H5: classifyVif — multicollinearity severity buckets
// ---------------------------------------------------------------

describe('classifyVif', () => {
  it('returns ok at VIF 1', () => {
    expect(classifyVif(1.0)).toBe('ok');
  });

  it('returns ok at VIF 10 (boundary)', () => {
    expect(classifyVif(10)).toBe('ok');
  });

  it('returns warn at VIF 12', () => {
    expect(classifyVif(12)).toBe('warn');
  });

  it('returns critical at VIF 1000', () => {
    expect(classifyVif(1000)).toBe('critical');
  });

  it('returns critical for Infinity (perfect collinearity)', () => {
    expect(classifyVif(Infinity)).toBe('critical');
  });

  it('returns ok for NaN (treated as unknown rather than flagged)', () => {
    expect(classifyVif(NaN)).toBe('ok');
  });
});
