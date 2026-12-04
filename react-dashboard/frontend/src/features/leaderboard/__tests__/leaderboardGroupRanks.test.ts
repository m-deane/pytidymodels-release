/**
 * Rows of several series rank, and take desirability bounds, within their
 * own group. Numbers are the refinery Algeria/Denmark nested run's test RMSE
 * (Algeria about 150-160, Denmark about 13-15): pooled ranks and bounds put
 * every Denmark model above every Algeria model because of scale alone.
 */
import { describe, it, expect } from 'vitest';
import {
  buildLeaderboardRows,
  groupDesirabilityTargets,
  observedDesirabilityTargets,
} from '../leaderboardTypes';
import type { ModelStats } from '../../../types/modelResults';

function stat(partial: Partial<ModelStats>): ModelStats {
  return {
    model_id: 'm',
    model: 'linear_reg',
    wflow_id: 'wf',
    test_rmse_provenance: 'holdout',
    test_rsq_provenance: 'holdout',
    ...partial,
  };
}

const NESTED: ModelStats[] = [
  stat({ model_id: 'lin', group: 'Denmark', test_rmse: 14.89, test_mae: 10.1, test_rsq: 0.41 }),
  stat({ model_id: 'rf', group: 'Denmark', test_rmse: 13.18, test_mae: 8.17, test_rsq: 0.52 }),
  stat({ model_id: 'lin', group: 'Algeria', test_rmse: 150.77, test_mae: 80.2, test_rsq: -0.0026 }),
  stat({ model_id: 'rf', group: 'Algeria', test_rmse: 159.41, test_mae: 86.3, test_rsq: -0.12 }),
];

describe('leaderboard ranks on grouped runs', () => {
  it('ranks within each group and lists the rows group by group', () => {
    const rows = buildLeaderboardRows(NESTED, 'test_rmse', { search: '', group: '' });
    expect(rows.map((r) => [r.group, r.model_id, r.rank])).toEqual([
      ['Algeria', 'lin', 1],
      ['Algeria', 'rf', 2],
      ['Denmark', 'rf', 1],
      ['Denmark', 'lin', 2],
    ]);
  });

  it('keeps a single ranking when the rows carry one group or none', () => {
    const rows = buildLeaderboardRows(
      [stat({ model_id: 'a', test_rmse: 2 }), stat({ model_id: 'b', test_rmse: 1 })],
      'test_rmse',
      { search: '', group: '' },
    );
    expect(rows.map((r) => [r.model_id, r.rank])).toEqual([
      ['b', 1],
      ['a', 2],
    ]);
  });
});

describe('desirability bounds on grouped runs', () => {
  const goals = { rmse: 'minimize', r_squared: 'maximize' } as const;

  it('bounds each group at its own observed min and max', () => {
    const targets = groupDesirabilityTargets(NESTED, goals);
    expect(targets).not.toBeNull();
    expect(targets!.Algeria.rmse).toEqual({ goal: 'minimize', low: 150.77, high: 159.41 });
    expect(targets!.Denmark.rmse).toEqual({ goal: 'minimize', low: 13.18, high: 14.89 });
    expect(targets!.Algeria.r_squared).toEqual({ goal: 'maximize', low: -0.12, high: -0.0026 });
  });

  it('sends no group targets for a single series', () => {
    expect(groupDesirabilityTargets(NESTED.filter((s) => s.group === 'Denmark'), goals)).toBeNull();
    expect(groupDesirabilityTargets([stat({ test_rmse: 1 }), stat({ test_rmse: 2 })], goals)).toBeNull();
  });

  it('keeps the pooled targets at the min and max over every row', () => {
    expect(observedDesirabilityTargets(NESTED, goals).rmse).toEqual({
      goal: 'minimize',
      low: 13.18,
      high: 159.41,
    });
  });
});
