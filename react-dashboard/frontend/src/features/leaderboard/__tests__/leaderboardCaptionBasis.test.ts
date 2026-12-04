/**
 * The rank caption describes the rows the leaderboard ranks after its group
 * filter and search, not every row in scope.
 */
import { describe, it, expect } from 'vitest';
import { buildLeaderboardRows, filterLeaderboardStats } from '../leaderboardTypes';
import { resolveRankingBasis } from '../../../utils/modelRanking';
import type { ModelStats } from '../../../types/modelResults';

const STATS: ModelStats[] = [
  {
    model_id: 'holdout_model',
    model: 'linear_reg',
    wflow_id: 'wf_a',
    group: 'A',
    test_rmse: 2,
    test_mae: 1.5,
    test_rmse_provenance: 'holdout',
    test_mae_provenance: 'holdout',
  },
  { model_id: 'cv_only_model', model: 'rand_forest', wflow_id: 'wf_b', group: 'B', cv_rmse: 3, cv_mae: 2 },
  { model_id: 'cv_only_other', model: 'decision_tree', wflow_id: 'wf_c', group: 'B', cv_rmse: 4, cv_mae: 2.5 },
];

describe('leaderboard rank caption', () => {
  it('reads the same rows the ranks use', () => {
    expect(resolveRankingBasis(STATS).split).toBe('test');

    const filters = { search: '', group: 'B' };
    const shown = filterLeaderboardStats(STATS, filters);
    expect(shown.map((s) => s.model_id)).toEqual(['cv_only_model', 'cv_only_other']);
    const basis = resolveRankingBasis(shown);
    expect(basis.split).toBe('cv');
    expect(basis.caption).toContain('cross-validation means');

    // With group B alone the CV-only models are ranked (on CV), not left unranked.
    const rows = buildLeaderboardRows(STATS, 'rank_composite', filters);
    expect(rows.map((r) => [r.model_id, r.rank])).toEqual([
      ['cv_only_model', 1],
      ['cv_only_other', 2],
    ]);
  });

  it('applies the search box the same way', () => {
    const shown = filterLeaderboardStats(STATS, { search: 'HOLDOUT', group: '' });
    expect(shown.map((s) => s.model_id)).toEqual(['holdout_model']);
    expect(resolveRankingBasis(shown).split).toBe('test');
  });
});
