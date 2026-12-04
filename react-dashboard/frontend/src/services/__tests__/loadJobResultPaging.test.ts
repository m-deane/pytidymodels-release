/**
 * A stored run is loaded whole or not at all.
 *
 * The outputs route returns at most `limit` rows from `offset` and reports the
 * run's row count as `total`. `loadJobResult` (a finished run, Reopen) and
 * `hydrateFromHistory` (page load) asked once and took the answer as the whole
 * run, so a run with more rows than the cap opened cut short: the models at
 * the tail had no test rows, and their train metrics were recomputed from the
 * rows that arrived.
 *
 * Only the network is replaced here: `fetch` answers as the route does, with a
 * small cap so two models' rows span three pages.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { loadJobResult } from '../workflowExecutionService';
import { useResultsStore, _resetHydrationStateForTests } from '../../store/resultsStore';
import { useWorkflowStore } from '../../store/workflowStore';

const CONFIG = {
  recipes: [],
  models: [],
  workflowSetConfig: { name: 'run' },
} as unknown as Parameters<typeof loadJobResult>[1];

const rowsFor = (model_id: string) => [
  ...[1, 2, 3, 4].map((day) => ({
    model_id, model: 'linear_reg', wflow_id: model_id, split: 'train',
    date: `2024-01-0${day}T00:00:00`, actuals: day, fitted: day, residuals: 0,
  })),
  ...[5, 6].map((day) => ({
    model_id, model: 'linear_reg', wflow_id: model_id, split: 'test',
    date: `2024-01-0${day}T00:00:00`, actuals: day, fitted: day + 1, residuals: -1,
  })),
];

// Twelve rows: model "first" then model "last". The route returns five at most.
const ALL_ROWS = [...rowsFor('first'), ...rowsFor('last')];
const SERVER_CAP = 5;

const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } }));

interface RouteOptions {
  /** Offsets whose request fails with a 502. */
  failingOffsets?: number[];
}

let outputRequests: Array<{ offset: number; limit: number }> = [];

function serveRun({ failingOffsets = [] }: RouteOptions = {}) {
  outputRequests = [];
  global.fetch = vi.fn((input: RequestInfo | URL) => {
    const url = new URL(String(input), 'http://localhost');
    if (url.pathname.endsWith('/outputs')) {
      const offset = Number(url.searchParams.get('offset') ?? 0);
      const limit = Number(url.searchParams.get('limit') ?? 100000);
      outputRequests.push({ offset, limit });
      if (failingOffsets.includes(offset)) return json({ detail: 'Bad Gateway' }, 502);
      const page = ALL_ROWS.slice(offset, offset + Math.min(limit, SERVER_CAP));
      return json({ file_id: 'J1', rows: page.length, data: page, columns: [], total: ALL_ROWS.length, offset, limit });
    }
    if (url.pathname.endsWith('/selected-features')) return json({ selected_features: {} });
    return json([]);
  }) as unknown as typeof fetch;
}

const realFetch = global.fetch;

afterEach(() => {
  global.fetch = realFetch;
  vi.restoreAllMocks();
});

describe('loadJobResult: output paging', () => {
  it('loads every output row of a run larger than one response', async () => {
    serveRun();
    const result = await loadJobResult('J1', CONFIG);

    expect(result.outputs).toHaveLength(ALL_ROWS.length);
    expect(outputRequests.map((r) => r.offset)).toEqual([0, 5, 10]);

    // The model at the tail has its holdout rows and a score from them.
    const last = result.modelStats.find((m) => m.model_id === 'last');
    expect(result.outputs.filter((o) => o.model_id === 'last' && o.split === 'test')).toHaveLength(2);
    expect(last?.test_rmse).toBeCloseTo(1, 10);
  });

  it('rejects instead of returning a partial run when a page keeps failing', async () => {
    serveRun({ failingOffsets: [5] });
    await expect(loadJobResult('J1', CONFIG)).rejects.toThrow(/Only 5 of 12 output rows could be loaded/);
    // The failing page was retried before giving up.
    expect(outputRequests.filter((r) => r.offset === 5)).toHaveLength(3);
  });
});

describe('hydrateFromHistory: output paging', () => {
  beforeEach(() => {
    _resetHydrationStateForTests();
    useResultsStore.setState({ results: [], hydrated: false, activeResultId: null, restoredJobCount: 0, groupOutliers: {} });
    useWorkflowStore.setState({
      workflowHistory: [
        {
          id: 'J1', name: 'j1', timestamp: new Date().toISOString() as unknown as Date,
          status: 'completed', duration: 1, numWorkflows: 1, numModels: 2,
          recipes: [], models: [], tuningMethod: 'grid',
        },
      ],
    });
  });

  afterEach(() => {
    useWorkflowStore.setState({ workflowHistory: [] });
    useResultsStore.setState({ results: [], hydrated: false, activeResultId: null, restoredJobCount: 0, groupOutliers: {} });
  });

  it('restores every output row of a run larger than one response', async () => {
    serveRun();
    await useResultsStore.getState().hydrateFromHistory();

    const restored = useResultsStore.getState().results.find((r) => r.id === 'J1');
    expect(restored?.outputs).toHaveLength(ALL_ROWS.length);
    expect(outputRequests.map((r) => r.offset)).toEqual([0, 5, 10]);
    expect(restored?.modelStats.find((m) => m.model_id === 'last')?.test_rmse).toBeCloseTo(1, 10);
  });

  it('does not restore a run whose later page keeps failing', async () => {
    serveRun({ failingOffsets: [10] });
    await useResultsStore.getState().hydrateFromHistory();

    const state = useResultsStore.getState();
    expect(state.hydrated).toBe(true);
    expect(state.results).toEqual([]);
    expect(state.restoredJobCount).toBe(0);
    // The page was retried, and the whole job was not fetched a second time.
    expect(outputRequests.filter((r) => r.offset === 10)).toHaveLength(3);
    expect(outputRequests.filter((r) => r.offset === 0)).toHaveLength(1);
  });
});
