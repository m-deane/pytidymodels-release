/**
 * E4 (2026-07-04): leaderboard scoring — Pareto front + Derringer-Suich
 * desirability. Covers the API request/response contract (mocked fetch), 404
 * graceful-degradation detection, and the pure `applyScoring` overlay that
 * attaches scores to client rows and filters to the Pareto front.
 */

import { describe, it, expect, vi, afterEach } from 'vitest';
import {
  getPareto,
  getDesirability,
  isNotFound,
  serializeParetoMetrics,
} from '../../../api/leaderboardScoring';
import { ApiError } from '../../../api/client';
import { applyScoring, buildLeaderboardRows } from '../leaderboardTypes';
import type { ModelStats } from '../../../types/modelResults';

function mockFetch(body: unknown, ok = true, status = 200) {
  return vi.fn().mockResolvedValue({
    ok,
    status,
    statusText: ok ? 'OK' : 'Not Found',
    json: async () => body,
  });
}

describe('leaderboardScoring API client', () => {
  const realFetch = global.fetch;
  afterEach(() => {
    global.fetch = realFetch;
    vi.restoreAllMocks();
  });

  it('serializes pareto metrics as comma-separated name:goal pairs', () => {
    expect(serializeParetoMetrics({ rmse: 'minimize', r_squared: 'maximize' })).toBe(
      'rmse:minimize,r_squared:maximize'
    );
  });

  it('getPareto GETs /results/{job}/pareto with the metrics query', async () => {
    const fetchMock = mockFetch({ rows: [{ wflow_id: 'wf', pareto_rank: 0 }] });
    global.fetch = fetchMock as unknown as typeof fetch;

    const resp = await getPareto('job-1', { rmse: 'minimize', r_squared: 'maximize' });
    expect(resp.rows[0].pareto_rank).toBe(0);

    const url = fetchMock.mock.calls[0][0] as string;
    expect(url).toContain('/results/job-1/pareto?');
    expect(decodeURIComponent(url)).toContain('metrics=rmse:minimize,r_squared:maximize');
  });

  it('getDesirability POSTs the targets body', async () => {
    const fetchMock = mockFetch({ rows: [{ wflow_id: 'wf', desirability: 0.8, d_rmse: 0.9 }] });
    global.fetch = fetchMock as unknown as typeof fetch;

    const targets = { rmse: { goal: 'minimize' as const, low: 1, high: 2 } };
    const resp = await getDesirability('job-1', { targets });
    expect(resp.rows[0].desirability).toBe(0.8);

    const [url, opts] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toContain('/results/job-1/desirability');
    expect(opts.method).toBe('POST');
    expect(JSON.parse(opts.body as string)).toEqual({ targets });
  });

  it('isNotFound(true) for a 404 so the UI can hide the controls', async () => {
    const fetchMock = mockFetch({ detail: 'no results' }, false, 404);
    global.fetch = fetchMock as unknown as typeof fetch;

    let caught: unknown;
    try {
      await getPareto('old-job', { rmse: 'minimize', mae: 'minimize' });
    } catch (e) {
      caught = e;
    }
    expect(caught).toBeInstanceOf(ApiError);
    expect(isNotFound(caught)).toBe(true);
  });

  it('isNotFound(false) for non-404 errors', () => {
    expect(isNotFound(new Error('network'))).toBe(false);
    expect(isNotFound(new ApiError(500, 'boom'))).toBe(false);
  });
});

function stat(p: Partial<ModelStats>): ModelStats {
  return { model_id: 'm', model: 'linear_reg', wflow_id: 'wf', ...p };
}

describe('applyScoring overlay', () => {
  const build = (stats: ModelStats[]) =>
    buildLeaderboardRows(stats, 'test_rmse', { search: '', group: '' });

  it('attaches desirability by (model_id, group) identity', () => {
    const rows = build([
      stat({ model_id: 'A', wflow_id: 'A', test_rmse: 1 }),
      stat({ model_id: 'B', wflow_id: 'B', test_rmse: 2 }),
    ]);
    const out = applyScoring(rows, {
      desirabilityRows: [
        { model_id: 'A', desirability: 0.9 },
        { model_id: 'B', desirability: 0.4 },
      ],
    });
    expect(out.find((r) => r.model_id === 'A')!.desirability).toBe(0.9);
    expect(out.find((r) => r.model_id === 'B')!.desirability).toBe(0.4);
  });

  it('matches on wflow_id when the server row omits model_id', () => {
    const rows = build([stat({ model_id: 'A | linear_reg', wflow_id: 'A', test_rmse: 1 })]);
    const out = applyScoring(rows, { desirabilityRows: [{ wflow_id: 'A', desirability: 0.7 }] });
    expect(out[0].desirability).toBe(0.7);
  });

  it('filters to the Pareto front (rank 0) when paretoFilter is on', () => {
    const rows = build([
      stat({ model_id: 'A', wflow_id: 'A', test_rmse: 1 }),
      stat({ model_id: 'B', wflow_id: 'B', test_rmse: 2 }),
      stat({ model_id: 'C', wflow_id: 'C', test_rmse: 3 }),
    ]);
    const out = applyScoring(rows, {
      paretoRows: [
        { model_id: 'A', pareto_rank: 0 },
        { model_id: 'B', pareto_rank: 1 },
        { model_id: 'C', pareto_rank: 0 },
      ],
      paretoFilter: true,
    });
    expect(out.map((r) => r.model_id).sort()).toEqual(['A', 'C']);
    expect(out.every((r) => r.paretoRank === 0)).toBe(true);
  });

  it('does NOT blank the table when no client row matches the server front', () => {
    const rows = build([stat({ model_id: 'A', wflow_id: 'A', test_rmse: 1 })]);
    const out = applyScoring(rows, {
      paretoRows: [{ model_id: 'ZZZ', pareto_rank: 0 }],
      paretoFilter: true,
    });
    expect(out).toHaveLength(1);
    expect(out[0].model_id).toBe('A');
  });

  it('shows no dominated rows when the matched rows have no front member', () => {
    // A group filter can leave only rows dominated within their group; those
    // must not be shown under "Pareto front".
    const rows = build([
      stat({ model_id: 'A', wflow_id: 'A', group: 'south', test_rmse: 2 }),
      stat({ model_id: 'B', wflow_id: 'B', group: 'south', test_rmse: 3 }),
    ]);
    const out = applyScoring(rows, {
      paretoRows: [
        { model_id: 'A', group: 'south', pareto_rank: 1 },
        { model_id: 'B', group: 'south', pareto_rank: 2 },
        { model_id: 'C', group: 'north', pareto_rank: 0 },
      ],
      paretoFilter: true,
    });
    expect(out).toEqual([]);
  });

  it('returns rows unchanged when there is no scoring data', () => {
    const rows = build([stat({ model_id: 'A', wflow_id: 'A', test_rmse: 1 })]);
    expect(applyScoring(rows, {})).toBe(rows);
    expect(applyScoring(rows, { desirabilityRows: [], paretoRows: [] })).toBe(rows);
  });

  it('matches per-group identities without cross-group leakage', () => {
    const rows = build([
      stat({ model_id: 'A', wflow_id: 'A', group: 'north', test_rmse: 1 }),
      stat({ model_id: 'A', wflow_id: 'A', group: 'south', test_rmse: 2 }),
    ]);
    const out = applyScoring(rows, {
      desirabilityRows: [
        { model_id: 'A', group: 'north', desirability: 0.9 },
        { model_id: 'A', group: 'south', desirability: 0.3 },
      ],
    });
    expect(out.find((r) => r.group === 'north')!.desirability).toBe(0.9);
    expect(out.find((r) => r.group === 'south')!.desirability).toBe(0.3);
  });
});
