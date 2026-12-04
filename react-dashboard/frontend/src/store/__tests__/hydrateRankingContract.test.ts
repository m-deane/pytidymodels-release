/**
 * A1: hydrateFromHistory must restore rankingContract='provenance-v1' under the
 * same condition the live run earns it (backend-stored holdout test stats), and
 * must NOT grant it to legacy jobs saved before the contract existed.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { useResultsStore, _resetHydrationStateForTests } from '../resultsStore';
import { useWorkflowStore } from '../workflowStore';

const json = (body: unknown) =>
  Promise.resolve(new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } }));

const output = {
  model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1', split: 'test', actuals: 10, fitted: 9, residuals: 1,
};
const trainStat = { metric: 'rmse', value: 0.5, split: 'train', model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1' };
const testStat = { metric: 'rmse', value: 1.2, split: 'test', model_id: 'm1', model: 'linear_reg', wflow_id: 'wf1' };

function mockFetch(stats: unknown[]) {
  global.fetch = vi.fn((input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes('/outputs')) return json({ data: [output] });
    if (url.includes('/stats')) return json(stats);
    if (url.includes('/selected-features')) return json({ selected_features: {} });
    return json([]);
  }) as unknown as typeof fetch;
}

async function hydrate(stats: unknown[]) {
  mockFetch(stats);
  useWorkflowStore.setState({
    workflowHistory: [
      {
        id: 'J1', name: 'j1', timestamp: new Date().toISOString() as unknown as Date,
        status: 'completed', duration: 1, numWorkflows: 1, numModels: 1,
        recipes: [], models: [], tuningMethod: 'grid',
      },
    ],
  });
  await useResultsStore.getState().hydrateFromHistory();
  return useResultsStore.getState().results.find((r) => r.id === 'J1');
}

describe('A1: hydrated results carry rankingContract', () => {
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

  it("gives 'provenance-v1' when backend holdout test stats are present", async () => {
    const result = await hydrate([trainStat, testStat]);
    expect(result).toBeDefined();
    expect(result!.modelStats[0].test_rmse_provenance).toBe('holdout');
    expect(result!.rankingContract).toBe('provenance-v1');
  });

  it('leaves legacy jobs without holdout test stats unflagged so the rerun banner still shows', async () => {
    const result = await hydrate([trainStat]);
    expect(result).toBeDefined();
    expect(result!.modelStats[0].test_rmse_provenance).not.toBe('holdout');
    expect(result!.rankingContract).toBeUndefined();
  });
});
