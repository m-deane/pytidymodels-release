import { describe, it, expect } from 'vitest';
import { initialGroup, pickBestModelId } from '../useScoringContext';

const ranked = [
  { wflow_id: 'formula_1_arima_reg', model: 'arima_reg' },
  { wflow_id: 'formula_1_linear_reg', model: 'linear_reg' },
  { wflow_id: 'formula_1_rand_forest', model: 'rand_forest' },
];
const available = ranked.map((m) => m.wflow_id);
const types = Object.fromEntries(ranked.map((m) => [m.wflow_id, m.model]));

describe('pickBestModelId', () => {
  it('skips a better-ranked time-series model for a tab that scores a feature vector', () => {
    expect(pickBestModelId(ranked, available, types, false)).toBe('formula_1_linear_reg');
  });

  it('takes the best-ranked model outright for a forecast', () => {
    expect(pickBestModelId(ranked, available, types, true)).toBe('formula_1_arima_reg');
  });

  it('falls back to a time-series model when there is nothing else, and to the list when unranked', () => {
    expect(pickBestModelId(ranked.slice(0, 1), ['formula_1_arima_reg'], types, false)).toBe('formula_1_arima_reg');
    expect(pickBestModelId([], ['a', 'b'], {}, false)).toBe('a');
    expect(pickBestModelId([], [], {}, true)).toBeUndefined();
  });

  it('ignores ranked ids the tab cannot use', () => {
    expect(pickBestModelId(ranked, ['formula_1_rand_forest'], types, true)).toBe('formula_1_rand_forest');
  });
});

describe('initialGroup', () => {
  const groups = ['Algeria', 'Denmark'];

  it('starts a forecast on the first group and scoring on all groups pooled', () => {
    expect(initialGroup(undefined, undefined, groups, true)).toBe('Algeria');
    expect(initialGroup(undefined, undefined, groups, false)).toBe('');
  });

  it('prefers the group picked on the tab, then the dashboard filter', () => {
    expect(initialGroup('Denmark', 'Algeria', groups, true)).toBe('Denmark');
    expect(initialGroup(undefined, 'Denmark', groups, true)).toBe('Denmark');
    expect(initialGroup('Gone', 'Elsewhere', groups, true)).toBe('Algeria');
  });

  it('keeps a pooled choice for scoring but never for a forecast', () => {
    expect(initialGroup('', 'Denmark', groups, false)).toBe('');
    expect(initialGroup('', undefined, groups, true)).toBe('Algeria');
  });

  it('is empty for a run with no groups', () => {
    expect(initialGroup(undefined, undefined, [], true)).toBe('');
  });
});
