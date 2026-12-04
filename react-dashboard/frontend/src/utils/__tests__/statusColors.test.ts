/**
 * U9: judged values are coloured with theme tokens, not fixed hex values, and
 * the colours pass 4.5:1 on every surface of every theme.
 */
import { describe, it, expect } from 'vitest';

import { getMetricColor as comparisonMetricColor } from '../../features/dashboard/model-comparison/helpers';
import { SURFACE_TOKENS, contrast, resolveColor, themeStates, tokenColor, type Rgb } from '../../test/__tests__/themeContrast';
import { getMetricColor, getMetricRating } from '../metricThresholds';
import { NEUTRAL_TEXT, STATUS_TEXT, STATUS_WORD } from '../statusColors';

const HEX = /#[0-9a-f]{3,8}\b/i;

/** Resolve one of the status text values against a theme's tokens. */
function resolve(value: string, tokens: Record<string, string>): Rgb {
  return resolveColor(tokens, value);
}

describe('status text colours', () => {
  it.each([...Object.entries(STATUS_TEXT), ['neutral', NEUTRAL_TEXT]])(
    '%s text is at least 4.5:1 on every surface of every theme',
    (_name, value) => {
      const failures: string[] = [];
      for (const state of themeStates()) {
        const text = resolve(value, state.tokens);
        for (const surface of SURFACE_TOKENS) {
          const ratio = contrast(text, tokenColor(state.tokens, surface));
          if (ratio < 4.5) failures.push(`${state.name} on ${surface}: ${ratio.toFixed(2)}`);
        }
      }
      expect(failures).toEqual([]);
    },
  );

  it('the fixed colours they replace fail in the light theme, so this test can fail', () => {
    const light = themeStates().find((s) => s.name === 'classic light');
    const card = tokenColor(light!.tokens, '--surface-2');
    const old: Rgb[] = [
      [0x94, 0xa3, 0xb8],
      [0xf5, 0x9e, 0x0b],
      [0xef, 0x44, 0x44],
    ];
    for (const colour of old) expect(contrast(colour, card)).toBeLessThan(4.5);
  });
});

describe('metric colours carry no fixed hex', () => {
  const cases: Array<[string, number]> = [
    ['rsq', 0.95],
    ['rsq', 0.6],
    ['rsq', 0.1],
    ['smape', 5],
    ['smape', 15],
    ['smape', 40],
    ['mda', 0.7],
    ['rmse', 12],
    ['mae', 3],
  ];

  it.each(cases)('Model Details %s = %s', (metric, value) => {
    expect(getMetricColor(metric, value)).not.toMatch(HEX);
  });

  it.each([
    ['test_rsq', 0.95],
    ['test_rsq', 0.2],
    ['test_smape', 30],
    ['durbin_watson', 2],
    ['p_value', 0.2],
    ['vif', 12],
    ['shapiro_wilk_p', 0.001],
  ] as Array<[string, number]>)('Model Comparison %s = %s', (metric, value) => {
    expect(comparisonMetricColor(value, metric, true)).not.toMatch(HEX);
    expect(comparisonMetricColor(value, metric, false)).not.toMatch(HEX);
  });

  it('a value with no universal threshold is in the body text colour', () => {
    expect(getMetricColor('rmse', 12)).toBe('var(--on-surface)');
    expect(getMetricRating('rmse', 12)).toBeNull();
  });

  it('the judgement is also available as a word', () => {
    expect(getMetricRating('rsq', 0.95)).toBe('good');
    expect(getMetricRating('rsq', 0.6)).toBe('fair');
    expect(getMetricRating('test_rsq', 0.1)).toBe('poor');
    expect(getMetricRating('smape', 40)).toBe('poor');
    expect(getMetricRating('rsq', Number.NaN)).toBeNull();
    expect(STATUS_WORD).toEqual({ good: 'good', fair: 'fair', poor: 'weak' });
  });
});
