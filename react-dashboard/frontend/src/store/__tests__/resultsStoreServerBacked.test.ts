/**
 * BR1 + HYDRATE regression tests for resultsStore.
 *
 * BR1: imported results have NO backend job. They must be flagged isImported,
 *      carry no jobId, and be reported NOT server-backed so server-dependent
 *      features (SHAP/PDP/interactions/What-If/HTML-PDF export) are gated off
 *      instead of firing requests that 404.
 *
 * HYDRATE: hydrateFromHistory must NOT retry (3× backoff) jobs whose backend
 *      results are gone (HTTP 404); it should fetch once, prune the stale
 *      history entry, and move on — eliminating the 404 console spam.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  serverBacked,
  useResultsStore,
  _resetHydrationStateForTests,
} from '../resultsStore';
import { useWorkflowStore } from '../workflowStore';
import type { WorkflowResult } from '../../types/modelResults';

// ── BR1: serverBacked helper ────────────────────────────────────────────────

describe('BR1: serverBacked', () => {
  it('is false for null/undefined', () => {
    expect(serverBacked(null)).toBe(false);
    expect(serverBacked(undefined)).toBe(false);
  });

  it('is false for imported results (flagged isImported, no jobId)', () => {
    expect(serverBacked({ id: 'import_123', isImported: true })).toBe(false);
  });

  it('is false when there is no jobId, even if not explicitly imported', () => {
    // A client-only id like "import_<ts>" never resolves server-side.
    expect(serverBacked({ id: 'import_999' })).toBe(false);
  });

  it('is true only for a result backed by a real backend jobId', () => {
    expect(serverBacked({ id: 'abc', jobId: 'job-uuid-1' })).toBe(true);
  });

  it('an isImported result is never server-backed even if a jobId leaked in', () => {
    expect(serverBacked({ id: 'x', jobId: 'job-uuid', isImported: true })).toBe(false);
  });
});

// ── BR1: importResultFromJSON flags imports ─────────────────────────────────

describe('BR1: importResultFromJSON marks imports as not server-backed', () => {
  beforeEach(() => {
    useResultsStore.getState().clearResults();
  });

  it('sets isImported, leaves jobId undefined, and serverBacked() is false', () => {
    const json = {
      metadata: { workflowName: 'My Export' },
      data: {
        outputs: [
          {
            model_id: 'linear_reg_sklearn',
            model: 'linear_reg',
            wflow_id: 'wf1',
            split: 'test',
            actuals: 10,
            fitted: 9,
            residuals: 1,
          },
        ],
        stats: [
          { metric: 'rmse', value: 1.2, split: 'test', model_id: 'linear_reg_sklearn', model: 'linear_reg', wflow_id: 'wf1' },
        ],
        coefficients: [],
      },
    };

    const result = useResultsStore.getState().importResultFromJSON(json) as WorkflowResult;
    expect(result).not.toBeNull();
    expect(result.isImported).toBe(true);
    expect(result.jobId).toBeUndefined();
    expect(result.id.startsWith('import_')).toBe(true);
    // The whole point of BR1: this result must NOT be treated as server-backed.
    expect(serverBacked(result)).toBe(false);
    // But the CLIENT-side data is fully present so tables/charts still work.
    expect(result.outputs.length).toBe(1);
    expect(result.modelStats.length).toBeGreaterThan(0);
  });

  it('marks a posted CSV bundle (jobId option) as server-backed', () => {
    const json = {
      outputs: [
        { date: '2024-01-01', actuals: 10, fitted: 9, residuals: 1, split: 'train', model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1' },
      ],
      stats: [
        { metric: 'rmse', value: 1.2, split: 'test', model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1' },
      ],
      coefficients: [],
    };
    const result = useResultsStore.getState().importResultFromJSON(json, {
      jobId: 'bundle-123',
      name: 'Result bundle',
    }) as WorkflowResult;
    expect(result).not.toBeNull();
    expect(result.jobId).toBe('bundle-123');
    expect(result.id).toBe('bundle-123');
    expect(result.isImported).toBe(false);
    expect(serverBacked(result)).toBe(true);
    expect(result.name).toBe('Result bundle');
  });
});

// ── HYDRATE: 404 jobs are not retried and are pruned ────────────────────────

describe('HYDRATE: hydrateFromHistory prunes gone (404) jobs without retry spam', () => {
  const realFetch = global.fetch;

  beforeEach(() => {
    _resetHydrationStateForTests();
    useResultsStore.setState({ results: [], hydrated: false, activeResultId: null, restoredJobCount: 0, groupOutliers: {} });
    useWorkflowStore.setState({ workflowHistory: [] });
  });

  afterEach(() => {
    global.fetch = realFetch;
    vi.restoreAllMocks();
  });

  it('fetches a 404 job only once (no 3× retry) and prunes it from history', async () => {
    // Two completed jobs: GONE returns 404, LIVE returns valid data.
    useWorkflowStore.setState({
      workflowHistory: [
        {
          id: 'GONE', name: 'gone', timestamp: new Date().toISOString() as unknown as Date,
          status: 'completed', duration: 1, numWorkflows: 1, numModels: 1,
          recipes: [], models: [], tuningMethod: 'grid',
        },
        {
          id: 'LIVE', name: 'live', timestamp: new Date(Date.now() - 1000).toISOString() as unknown as Date,
          status: 'completed', duration: 1, numWorkflows: 1, numModels: 1,
          recipes: [], models: [], tuningMethod: 'grid',
        },
      ],
    });

    const callsByJob: Record<string, number> = { GONE: 0, LIVE: 0 };

    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/results/GONE/')) {
        callsByJob.GONE += 1;
        return Promise.resolve(new Response('Not found', { status: 404 }));
      }
      callsByJob.LIVE += 1;
      // LIVE: outputs / coefficients / stats all 200 OK.
      if (url.includes('/outputs')) {
        return Promise.resolve(
          new Response(
            JSON.stringify({ data: [{ model_id: 'm', model: 'linear_reg', wflow_id: 'wf', split: 'test', actuals: 1, fitted: 1, residuals: 0 }] }),
            { status: 200, headers: { 'Content-Type': 'application/json' } }
          )
        );
      }
      // coefficients + stats
      return Promise.resolve(
        new Response(JSON.stringify([]), { status: 200, headers: { 'Content-Type': 'application/json' } })
      );
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    await useResultsStore.getState().hydrateFromHistory();

    // GONE: a 404 short-circuits the Promise.all on the first failing endpoint.
    // One attempt now fans out to outputs, coefficients, stats, and errors.
    // A retrying loop would issue about 4×3 = 12 calls. One attempt stays at 4.
    expect(callsByJob.GONE).toBeLessThanOrEqual(4);
    expect(callsByJob.GONE).toBeGreaterThan(0);

    // GONE is pruned from workflow history so it is never re-requested.
    const remainingIds = useWorkflowStore.getState().workflowHistory.map((e) => e.id);
    expect(remainingIds).not.toContain('GONE');
    expect(remainingIds).toContain('LIVE');

    // LIVE was restored.
    const restored = useResultsStore.getState().results.map((r) => r.id);
    expect(restored).toContain('LIVE');
  });

  it('hydrates warning-kind workflow errors and does not mark the result ranking-eligible', async () => {
    useWorkflowStore.setState({
      workflowHistory: [
        {
          id: 'LIVE', name: 'live', timestamp: new Date().toISOString() as unknown as Date,
          status: 'completed', duration: 1, numWorkflows: 1, numModels: 1,
          recipes: [], models: [], tuningMethod: 'grid',
        },
      ],
    });
    global.fetch = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/errors')) {
        return Promise.resolve(new Response(JSON.stringify([
          { wflow_id: '_nested', kind: 'warning', error: "Group 'tiny' has only 4 samples" },
          { wflow_id: 'wf-bad', error: 'fit exploded' },
        ]), { status: 200, headers: { 'Content-Type': 'application/json' } }));
      }
      if (url.includes('/outputs')) {
        return Promise.resolve(new Response(JSON.stringify({ data: [] }), { status: 200, headers: { 'Content-Type': 'application/json' } }));
      }
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200, headers: { 'Content-Type': 'application/json' } }));
    }) as unknown as typeof fetch;

    await useResultsStore.getState().hydrateFromHistory();
    const restored = useResultsStore.getState().results.find((r) => r.id === 'LIVE');
    expect(restored?.workflowErrors).toEqual([
      { wflow_id: '_nested', kind: 'warning', error: "Group 'tiny' has only 4 samples" },
      { wflow_id: 'wf-bad', error: 'fit exploded' },
    ]);
    expect(restored?.rankingContract).toBeUndefined();
  });
});
