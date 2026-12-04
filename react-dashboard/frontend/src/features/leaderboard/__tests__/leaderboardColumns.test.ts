/**
 * Leaderboard column set: it must fit its card on Compare with the
 * desirability column on. The engine moves under the model name, the plain
 * metric column that repeats the primary column is dropped, and the CV trend
 * column only appears when some row has a per-fold series.
 */
import { describe, it, expect } from 'vitest';
import { getLeaderboardColumnKeys } from '../leaderboardTypes';

describe('getLeaderboardColumnKeys', () => {
  it('has no engine column', () => {
    expect(getLeaderboardColumnKeys(true, true)).not.toContain('engine');
  });

  it('drops the plain column that repeats the primary metric', () => {
    const keys = getLeaderboardColumnKeys(true, true, { primaryMetric: 'test_rmse' });
    expect(keys).toEqual([
      'rank',
      'model_id',
      'group',
      'primaryValue',
      'desirability',
      'test_mae',
      'test_rsq',
      'cv_rmse',
      'cvTrajectory',
      'actions',
    ]);
    expect(getLeaderboardColumnKeys(false, false, { primaryMetric: 'test_rsq' })).not.toContain(
      'test_rsq',
    );
    // A primary metric with no plain column (AIC) keeps all four.
    expect(
      getLeaderboardColumnKeys(false, false, { primaryMetric: 'aic' }).filter((k) =>
        ['test_rmse', 'test_mae', 'test_rsq', 'cv_rmse'].includes(k),
      ),
    ).toHaveLength(4);
  });

  it('leaves out the CV trend column when no row has a series', () => {
    expect(getLeaderboardColumnKeys(true, false, { hasCvTrend: false })).not.toContain(
      'cvTrajectory',
    );
    expect(getLeaderboardColumnKeys(true, false)).toContain('cvTrajectory');
  });
});
