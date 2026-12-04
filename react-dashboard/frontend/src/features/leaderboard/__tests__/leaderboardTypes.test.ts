/**
 * Leaderboard scaffold regression tests — `buildLeaderboardRows` ranks and
 * filters REAL aggregated model stats. It must never fabricate a value: rows
 * lacking the primary metric get rank=null and sort to the end, and the
 * CV-trajectory (sparkline source) stays null until a real backend supplies it.
 */
import { describe, it, expect } from 'vitest';
import {
  buildLeaderboardRows,
  getLeaderboardColumnKeys,
  mergeServerTrajectories,
  type LeaderboardFilters,
} from '../leaderboardTypes';
import type { LeaderboardRowDTO, ModelStats } from '../../../types/modelResults';

const NO_FILTER: LeaderboardFilters = { search: '', group: '' };

function stat(partial: Partial<ModelStats>): ModelStats {
  const row: ModelStats = {
    model_id: 'm',
    model: 'linear_reg',
    wflow_id: 'wf',
    ...partial,
  };
  if (typeof row.test_rmse === 'number' && Number.isFinite(row.test_rmse) && !row.test_rmse_provenance) {
    row.test_rmse_provenance = 'holdout';
  }
  if (typeof row.test_rsq === 'number' && Number.isFinite(row.test_rsq) && !row.test_rsq_provenance) {
    row.test_rsq_provenance = 'holdout';
  }
  return row;
}

describe('buildLeaderboardRows', () => {
  it('does not rank a finite RMSE that has no holdout provenance', () => {
    const rows = buildLeaderboardRows(
      [stat({ model_id: 'A', test_rmse: 1, test_rmse_provenance: 'missing' })],
      'test_rmse',
      NO_FILTER,
    );
    expect(rows[0].primaryValue).toBeNull();
    expect(rows[0].rank).toBeNull();
  });

  it('ranks ascending for error metrics (lower RMSE = rank 1)', () => {
    const stats = [
      stat({ model_id: 'A', test_rmse: 5 }),
      stat({ model_id: 'B', test_rmse: 1 }),
      stat({ model_id: 'C', test_rmse: 3 }),
    ];
    const rows = buildLeaderboardRows(stats, 'test_rmse', NO_FILTER);
    expect(rows.map((r) => r.model_id)).toEqual(['B', 'C', 'A']);
    expect(rows.map((r) => r.rank)).toEqual([1, 2, 3]);
  });

  it('ranks descending for R² (higher = rank 1)', () => {
    const stats = [
      stat({ model_id: 'A', test_rsq: 0.2 }),
      stat({ model_id: 'B', test_rsq: 0.9 }),
    ];
    const rows = buildLeaderboardRows(stats, 'test_rsq', NO_FILTER);
    expect(rows[0].model_id).toBe('B');
    expect(rows[0].rank).toBe(1);
  });

  it('does NOT fabricate: missing metric → primaryValue null, rank null, sorted last', () => {
    const stats = [
      stat({ model_id: 'A', test_rmse: 2 }),
      stat({ model_id: 'B' }), // no test_rmse at all
    ];
    const rows = buildLeaderboardRows(stats, 'test_rmse', NO_FILTER);
    expect(rows[0].model_id).toBe('A');
    expect(rows[0].rank).toBe(1);
    expect(rows[1].model_id).toBe('B');
    expect(rows[1].primaryValue).toBeNull();
    expect(rows[1].rank).toBeNull();
  });

  it('treats NaN / Infinity as not-a-real-value (rank null)', () => {
    const stats = [
      stat({ model_id: 'A', test_rmse: 1 }),
      stat({ model_id: 'B', test_rmse: NaN }),
      stat({ model_id: 'C', test_rmse: Infinity }),
    ];
    const rows = buildLeaderboardRows(stats, 'test_rmse', NO_FILTER);
    expect(rows[0].model_id).toBe('A');
    expect(rows.find((r) => r.model_id === 'B')!.rank).toBeNull();
    expect(rows.find((r) => r.model_id === 'C')!.rank).toBeNull();
  });

  it('search filters by model_id / type / engine', () => {
    const stats = [
      stat({ model_id: 'arima_1', model: 'arima_reg', test_rmse: 1 }),
      stat({ model_id: 'linear_1', model: 'linear_reg', test_rmse: 2 }),
    ];
    const rows = buildLeaderboardRows(stats, 'test_rmse', { search: 'arima', group: '' });
    expect(rows).toHaveLength(1);
    expect(rows[0].model_id).toBe('arima_1');
  });

  it('group filter restricts to the chosen group', () => {
    const stats = [
      stat({ model_id: 'm', group: 'east', test_rmse: 1 }),
      stat({ model_id: 'm', group: 'west', test_rmse: 2 }),
    ];
    const rows = buildLeaderboardRows(stats, 'test_rmse', { search: '', group: 'west' });
    expect(rows).toHaveLength(1);
    expect(rows[0].group).toBe('west');
  });

  it('cvTrajectory is null until a real backend endpoint supplies per-fold series', () => {
    const rows = buildLeaderboardRows([stat({ test_rmse: 1 })], 'test_rmse', NO_FILTER);
    expect(rows[0].cvTrajectory).toBeNull();
  });
});

/**
 * BR2 regression: DataTable keys every header/filter/body cell by
 * String(column.key); duplicate keys produced ~20+ React duplicate-key
 * 'model_id' warnings per render. The action column was renamed 'model_id'
 * -> 'actions'. The rendered key set must stay unique in both the grouped
 * and ungrouped column layouts.
 */
describe('BR2: getLeaderboardColumnKeys uniqueness', () => {
  it('has no duplicate keys without a group column', () => {
    const keys = getLeaderboardColumnKeys(false);
    expect(new Set(keys).size).toBe(keys.length);
  });

  it('has no duplicate keys with the group column present', () => {
    const keys = getLeaderboardColumnKeys(true);
    expect(new Set(keys).size).toBe(keys.length);
    expect(keys).toContain('group');
  });

  it('keeps the action column key distinct from the Model column key', () => {
    const keys = getLeaderboardColumnKeys(false);
    // The 'Model' column uses 'model_id'; the action column must NOT reuse it.
    expect(keys.filter((k) => k === 'model_id')).toHaveLength(1);
    expect(keys).toContain('actions');
  });
});

/**
 * I9: mergeServerTrajectories overlays GENUINE per-fold CV series onto the
 * client-built rows. It is the anti-fabrication seam — a sparkline appears ONLY
 * when the backend reports real fold-level data. These tests assert that no
 * value is ever invented, averaged, or interpolated on the client.
 */
describe('mergeServerTrajectories', () => {
  function serverRow(partial: Partial<LeaderboardRowDTO>): LeaderboardRowDTO {
    return {
      rank: null,
      model_id: 'm',
      model: 'linear_reg',
      wflow_id: 'wf',
      primaryValue: null,
      cvTrajectory: null,
      cvTrajectoryStatus: 'pending',
      ...partial,
    };
  }

  it('attaches a real per-fold series to the matching row (exact values, in order)', () => {
    const rows = buildLeaderboardRows(
      [stat({ model_id: 'A', test_rmse: 2 })],
      'test_rmse',
      NO_FILTER
    );
    const merged = mergeServerTrajectories(rows, [
      serverRow({
        model_id: 'A',
        cvTrajectory: [0.62, 0.55, 0.48],
        cvTrajectoryStatus: 'per_fold',
        cvTrajectoryMetric: 'rmse',
      }),
    ]);
    expect(merged[0].cvTrajectory).toEqual([0.62, 0.55, 0.48]);
    expect(merged[0].cvTrajectoryStatus).toBe('per_fold');
    expect(merged[0].cvTrajectoryMetric).toBe('rmse');
  });

  it('leaves rows without a server match in the honest "pending" state', () => {
    const rows = buildLeaderboardRows(
      [stat({ model_id: 'A', test_rmse: 2 }), stat({ model_id: 'B', test_rmse: 3 })],
      'test_rmse',
      NO_FILTER
    );
    // Only A has a server trajectory; B has no match.
    const merged = mergeServerTrajectories(rows, [
      serverRow({
        model_id: 'A',
        cvTrajectory: [0.5, 0.4],
        cvTrajectoryStatus: 'per_fold',
      }),
    ]);
    const rowB = merged.find((r) => r.model_id === 'B')!;
    expect(rowB.cvTrajectory).toBeNull();
    expect(rowB.cvTrajectoryStatus).toBe('pending');
  });

  it('does NOT attach a trajectory when the server reports "pending"', () => {
    const rows = buildLeaderboardRows(
      [stat({ model_id: 'A', test_rmse: 2 })],
      'test_rmse',
      NO_FILTER
    );
    const merged = mergeServerTrajectories(rows, [
      serverRow({ model_id: 'A', cvTrajectory: null, cvTrajectoryStatus: 'pending' }),
    ]);
    expect(merged[0].cvTrajectory).toBeNull();
    expect(merged[0].cvTrajectoryStatus).toBe('pending');
  });

  it('rejects a non-finite server trajectory rather than rendering it', () => {
    const rows = buildLeaderboardRows(
      [stat({ model_id: 'A', test_rmse: 2 })],
      'test_rmse',
      NO_FILTER
    );
    const merged = mergeServerTrajectories(rows, [
      serverRow({
        model_id: 'A',
        cvTrajectory: [0.5, NaN, 0.4],
        cvTrajectoryStatus: 'per_fold',
      }),
    ]);
    // A trajectory with a non-finite value is NOT trusted — stays pending.
    expect(merged[0].cvTrajectory).toBeNull();
    expect(merged[0].cvTrajectoryStatus).toBe('pending');
  });

  it('matches per-group identities (model_id + group), no cross-group leakage', () => {
    const rows = buildLeaderboardRows(
      [
        stat({ model_id: 'A', group: 'north', test_rmse: 1 }),
        stat({ model_id: 'A', group: 'south', test_rmse: 2 }),
      ],
      'test_rmse',
      NO_FILTER
    );
    const merged = mergeServerTrajectories(rows, [
      serverRow({
        model_id: 'A',
        group: 'north',
        cvTrajectory: [0.41, 0.39],
        cvTrajectoryStatus: 'per_fold',
      }),
      serverRow({
        model_id: 'A',
        group: 'south',
        cvTrajectory: [0.72, 0.68],
        cvTrajectoryStatus: 'per_fold',
      }),
    ]);
    const north = merged.find((r) => r.group === 'north')!;
    const south = merged.find((r) => r.group === 'south')!;
    expect(north.cvTrajectory).toEqual([0.41, 0.39]);
    expect(south.cvTrajectory).toEqual([0.72, 0.68]);
  });

  it('returns rows unchanged when there are no server rows', () => {
    const rows = buildLeaderboardRows(
      [stat({ model_id: 'A', test_rmse: 2 })],
      'test_rmse',
      NO_FILTER
    );
    expect(mergeServerTrajectories(rows, null)).toBe(rows);
    expect(mergeServerTrajectories(rows, [])).toBe(rows);
  });
});
