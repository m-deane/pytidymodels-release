/**
 * Hydration merges into the store as it is when the fetches finish.
 *
 * `hydrateFromHistory` checked for results once, awaited the stored runs and
 * then wrote `results` and `activeResultId` from what it had fetched. A run
 * reopened from Experiments, imported from JSON or finished while those
 * fetches were in flight was dropped, and another run became the active one.
 *
 * Only the network is replaced: `fetch` holds the outputs response back until
 * the test releases it, so a result can be added mid-hydration.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { useResultsStore, _resetHydrationStateForTests } from '../resultsStore';
import { useWorkflowStore } from '../workflowStore';
import type { WorkflowResult } from '../../types/modelResults';

const json = (body: unknown) =>
  new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });

const outputFor = (jobId: string) => ({
  model_id: `${jobId}-model`, model: 'linear_reg', wflow_id: 'wf1', split: 'test', actuals: 10, fitted: 9, residuals: 1,
});

/** A result as `addResult` receives it from Reopen, an import or a finished run. */
function liveResult(id: string, name: string): WorkflowResult {
  return {
    id,
    jobId: id,
    name,
    timestamp: new Date(),
    outputs: [],
    stats: [],
    coefficients: [],
    modelStats: [],
    config: { cvFolds: 0, tuningMethod: 'none', metrics: ['rmse'] },
    filterOptions: { workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [] },
  } as unknown as WorkflowResult;
}

let releaseOutputs: () => void = () => {};
let outputsRequested = 0;

/** Stored runs whose outputs response waits for `releaseOutputs()`. */
function serveHeldRuns() {
  outputsRequested = 0;
  const gate = new Promise<void>((resolve) => {
    releaseOutputs = resolve;
  });
  global.fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const jobId = /\/results\/([^/]+)\//.exec(url)?.[1] ?? '';
    if (url.includes('/outputs')) {
      outputsRequested += 1;
      await gate;
      return json({ data: [outputFor(jobId)], total: 1 });
    }
    if (url.includes('/selected-features')) return json({ selected_features: {} });
    return json([]);
  }) as unknown as typeof fetch;
}

const historyEntry = (id: string, minutesAgo: number) => ({
  id, name: id, timestamp: new Date(Date.now() - minutesAgo * 60_000).toISOString() as unknown as Date,
  status: 'completed' as const, duration: 1, numWorkflows: 1, numModels: 1,
  recipes: [], models: [], tuningMethod: 'grid',
});

/**
 * Start hydration and wait until it is blocked on the first outputs request.
 * The pending hydration is returned inside an object: returning the promise
 * itself from an async function would wait for it.
 */
async function hydrationInFlight(): Promise<{ done: Promise<void> }> {
  const done = useResultsStore.getState().hydrateFromHistory();
  await vi.waitFor(() => expect(outputsRequested).toBeGreaterThan(0));
  return { done };
}

describe('hydrateFromHistory keeps results added while it was in flight', () => {
  const realFetch = global.fetch;

  beforeEach(() => {
    _resetHydrationStateForTests();
    useResultsStore.setState({ results: [], hydrated: false, activeResultId: null, restoredJobCount: 0, groupOutliers: {} });
    // "new" is the most recent stored run, "old" an older one.
    useWorkflowStore.setState({ workflowHistory: [historyEntry('new', 1), historyEntry('old', 60)] as never });
    serveHeldRuns();
  });

  afterEach(() => {
    releaseOutputs();
    global.fetch = realFetch;
    vi.restoreAllMocks();
    useWorkflowStore.setState({ workflowHistory: [] });
    useResultsStore.setState({ results: [], hydrated: false, activeResultId: null, restoredJobCount: 0, groupOutliers: {} });
  });

  it('keeps a run added mid-hydration and leaves it the active result', async () => {
    const { done } = await hydrationInFlight();
    useResultsStore.getState().addResult(liveResult('reopened', 'Reopened run'));
    expect(useResultsStore.getState().activeResultId).toBe('reopened');

    releaseOutputs();
    await done;

    const state = useResultsStore.getState();
    expect(state.hydrated).toBe(true);
    expect(state.results.map((r) => r.id).sort()).toEqual(['new', 'old', 'reopened']);
    expect(state.activeResultId).toBe('reopened');
    expect(state.restoredJobCount).toBe(2);
  });

  it('keeps one copy, the one already in the store, when the reopened run is also restored', async () => {
    const { done } = await hydrationInFlight();
    useResultsStore.getState().addResult(liveResult('old', 'Reopened old run'));

    releaseOutputs();
    await done;

    const state = useResultsStore.getState();
    expect(state.results.map((r) => r.id).sort()).toEqual(['new', 'old']);
    expect(state.results.find((r) => r.id === 'old')?.name).toBe('Reopened old run');
    expect(state.activeResultId).toBe('old');
  });

  it('keeps the group outliers of a result added mid-hydration', async () => {
    const { done } = await hydrationInFlight();
    useResultsStore.getState().addResult(liveResult('reopened', 'Reopened run'));

    releaseOutputs();
    await done;

    expect(Object.keys(useResultsStore.getState().groupOutliers).sort()).toEqual(['new', 'old', 'reopened']);
  });

  it('still activates the newest restored run when nothing was added meanwhile', async () => {
    const { done } = await hydrationInFlight();
    releaseOutputs();
    await done;

    const state = useResultsStore.getState();
    expect(state.results.map((r) => r.id)).toEqual(['new', 'old']);
    expect(state.activeResultId).toBe('new');
  });

  it('still keeps a persisted active id whose run was restored', async () => {
    useResultsStore.setState({ activeResultId: 'old' });
    const { done } = await hydrationInFlight();
    releaseOutputs();
    await done;

    expect(useResultsStore.getState().activeResultId).toBe('old');
  });
});
