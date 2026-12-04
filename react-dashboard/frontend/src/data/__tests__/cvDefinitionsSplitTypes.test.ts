/**
 * Report 08 rows 8 and 12: py_rsample split functions that were unreachable
 * (purged_cv, combinatorial_purged_cv, walk_forward_cv, sliding_index,
 * sliding_period) are now catalog entries, and "Sliding Window CV" is labelled
 * for what the backend runs (time_series_cv, honouring the Expanding toggle).
 *
 * `EXECUTOR_TYPES` mirrors `_create_cv_splits` in
 * backend/services/workflow_executor.py; the backend side is covered by
 * react-dashboard/tests/test_executor_cv_new_split_types.py.
 */
import { describe, it, expect } from 'vitest';
import {
  ADVANCED_TIME_SERIES_CV,
  ALL_CV_METHODS,
  getCVDefinition,
} from '../cvDefinitions';

const NEW_IDS = [
  'purged_cv',
  'combinatorial_purged_cv',
  'walk_forward_cv',
  'sliding_index',
  'sliding_period',
];

// Real py_rsample keyword names (read from each function's signature).
const LIBRARY_PARAMS: Record<string, string[]> = {
  purged_cv: ['v', 'purge', 'embargo', 'drop_na_target'],
  combinatorial_purged_cv: ['n_groups', 'k_test', 'horizon', 'embargo', 'drop_na_target'],
  walk_forward_cv: ['rebalance', 'embargo', 'retrain_every', 'min_train', 'drop_na_target'],
  sliding_index: [
    'lookback', 'assess_start', 'assess_stop', 'complete', 'step', 'skip', 'drop_na_target',
  ],
  sliding_period: [
    'period', 'lookback', 'assess_start', 'assess_stop', 'complete', 'step', 'skip', 'every',
    'drop_na_target',
  ],
};

describe('advanced split definitions', () => {
  it('exposes exactly the five previously unreachable split types', () => {
    expect(ADVANCED_TIME_SERIES_CV.map((d) => d.id).sort()).toEqual([...NEW_IDS].sort());
  });

  it.each(NEW_IDS)('%s uses only real library parameter names', (id) => {
    const def = getCVDefinition(id)!;
    expect(def).toBeDefined();
    expect(def.implemented).toBe(true);
    expect(def.category).toBe('time_series');
    const names = def.params.map((p) => p.name).sort();
    expect(names).toEqual([...LIBRARY_PARAMS[id]].sort());
  });

  it.each(NEW_IDS)('%s offers drop_na_target defaulting to true', (id) => {
    const p = getCVDefinition(id)!.params.find((x) => x.name === 'drop_na_target')!;
    expect(p.type).toBe('boolean');
    expect(p.default).toBe(true);
  });

  it('has unique ids, none colliding with the existing catalog', () => {
    const existing = new Set(ALL_CV_METHODS.map((d) => d.id));
    for (const id of NEW_IDS) expect(existing.has(id)).toBe(false);
  });

  it('combinatorial_purged_cv defaults satisfy 1 <= k_test < n_groups', () => {
    const d = getCVDefinition('combinatorial_purged_cv')!;
    const g = d.params.find((p) => p.name === 'n_groups')!.default as number;
    const k = d.params.find((p) => p.name === 'k_test')!.default as number;
    expect(k).toBeGreaterThanOrEqual(1);
    expect(k).toBeLessThan(g);
  });

  it('walk_forward_cv rebalance offers the three library periods', () => {
    const p = getCVDefinition('walk_forward_cv')!.params.find((x) => x.name === 'rebalance')!;
    expect(p.options!.map((o) => o.value)).toEqual(['weekly', 'monthly', 'quarterly']);
  });

  it('sliding_period period options are library period names', () => {
    const p = getCVDefinition('sliding_period')!.params.find((x) => x.name === 'period')!;
    const allowed = ['year', 'quarter', 'month', 'week', 'day'];
    for (const o of p.options!) expect(allowed).toContain(o.value);
  });
});

describe('Sliding Window CV label (row 12)', () => {
  it('no longer claims a fixed window while exposing an Expanding toggle', () => {
    const d = getCVDefinition('sliding_window')!;
    expect(d.name).toBe('Rolling Window CV (fixed or expanding)');
    expect(d.params.find((p) => p.name === 'cumulative')).toBeDefined();
  });
});
