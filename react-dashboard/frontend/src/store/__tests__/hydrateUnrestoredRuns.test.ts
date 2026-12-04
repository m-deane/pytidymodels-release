/**
 * A stored run that hydration cannot restore is named to the user.
 *
 * A run whose output pages cannot all be fetched is never shown in part, so
 * `hydrateFromHistory` leaves it out. It used to write one console line and
 * nothing else: the run was simply absent after a reload. Now the run is kept
 * in `unrestoredRuns` with the reason, and an error notification names it and
 * carries a Retry that fetches it again.
 *
 * Only the network is replaced (`fetch`); the results store, the workflow
 * store, the page loader and the toast store are the real ones. Timers are
 * faked so the loaders' retry waits do not slow the test.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { useResultsStore, _resetHydrationStateForTests } from '../resultsStore';
import { useWorkflowStore } from '../workflowStore';
import { useToastStore } from '../../components/ui/toastStore';

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const outputRow = (jobId: string, i: number) => ({
  model_id: `${jobId}-model`, model: 'linear_reg', wflow_id: 'wf1', split: 'test',
  actuals: 10 + i, fitted: 9 + i, residuals: 1,
});

/** How the fake server answers for one job. */
type Behaviour =
  | 'ok' // every page of a 3-row run
  | 'pages_fail' // first page arrives, later pages answer 500
  | 'stats_fail' // the stats request answers 500
  | 'gone'; // every request answers 404

let behaviour: Record<string, Behaviour> = {};
let outputRequests: Record<string, number> = {};

function serve() {
  outputRequests = {};
  global.fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const jobId = /\/results\/([^/]+)\//.exec(url)?.[1] ?? '';
    const mode = behaviour[jobId] ?? 'ok';
    if (mode === 'gone') return json({ detail: 'not found' }, 404);
    if (url.includes('/outputs')) {
      outputRequests[jobId] = (outputRequests[jobId] ?? 0) + 1;
      const offset = Number(/[?&]offset=(\d+)/.exec(url)?.[1] ?? 0);
      // A 3-row run served one row per request, so it needs three pages.
      if (offset > 0 && mode === 'pages_fail') return json({ detail: 'boom' }, 500);
      return json({ data: [outputRow(jobId, offset)], total: 3 });
    }
    if (url.includes('/stats') && mode === 'stats_fail') return json({ detail: 'boom' }, 500);
    if (url.includes('/selected-features')) return json({ selected_features: {} });
    return json([]);
  }) as unknown as typeof fetch;
}

const historyEntry = (id: string, name: string, minutesAgo: number) => ({
  id, name, timestamp: new Date(Date.now() - minutesAgo * 60_000).toISOString() as unknown as Date,
  status: 'completed' as const, duration: 1, numWorkflows: 1, numModels: 1,
  recipes: [], models: [], tuningMethod: 'grid',
});

/** Run a store call to its end, letting the faked retry waits elapse. */
async function settle<T>(pending: Promise<T>): Promise<T> {
  let done = false;
  const tracked = pending.finally(() => {
    done = true;
  });
  while (!done) await vi.advanceTimersByTimeAsync(250);
  return tracked;
}

const hydrate = () => settle(useResultsStore.getState().hydrateFromHistory());
const errorToasts = () => useToastStore.getState().toasts.filter((t) => t.type === 'error');
const resultIds = () => useResultsStore.getState().results.map((r) => r.id).sort();

describe('hydrateFromHistory reports a run it could not restore', () => {
  const realFetch = global.fetch;

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    _resetHydrationStateForTests();
    useToastStore.getState().clearToasts();
    useResultsStore.setState({
      results: [], hydrated: false, activeResultId: null, restoredJobCount: 0, groupOutliers: {}, unrestoredRuns: [],
    });
    useWorkflowStore.setState({
      workflowHistory: [historyEntry('good', 'Good run', 1), historyEntry('bad', 'Bad run', 60)] as never,
    });
    behaviour = { good: 'ok', bad: 'pages_fail' };
    serve();
  });

  afterEach(() => {
    global.fetch = realFetch;
    vi.useRealTimers();
    vi.restoreAllMocks();
    useToastStore.getState().clearToasts();
    useWorkflowStore.setState({ workflowHistory: [] });
    useResultsStore.setState({
      results: [], hydrated: false, activeResultId: null, restoredJobCount: 0, groupOutliers: {}, unrestoredRuns: [],
    });
  });

  it('restores the whole run and lists the incomplete one with its reason', async () => {
    await hydrate();

    const state = useResultsStore.getState();
    expect(resultIds()).toEqual(['good']);
    expect(state.results[0].outputs).toHaveLength(3);
    expect(state.restoredJobCount).toBe(1);

    expect(state.unrestoredRuns).toHaveLength(1);
    const [left] = state.unrestoredRuns;
    expect(left.id).toBe('bad');
    expect(left.name).toBe('Bad run');
    expect(left.reason).toContain('Only 1 of 3 output rows could be loaded');
  });

  it('shows one notification that names the run, gives the reason and offers Retry', async () => {
    await hydrate();

    const toasts = errorToasts();
    expect(toasts).toHaveLength(1);
    expect(toasts[0].title).toBe('Run "Bad run" was not restored');
    expect(toasts[0].message).toBe(useResultsStore.getState().unrestoredRuns[0].reason);
    expect(toasts[0].action?.label).toBe('Retry');
    // An error notification has no lifetime: it stays until dismissed.
    expect(toasts[0].duration).toBeUndefined();
  });

  it('says nothing when every run is restored', async () => {
    behaviour.bad = 'ok';
    await hydrate();

    expect(resultIds()).toEqual(['bad', 'good']);
    expect(useResultsStore.getState().unrestoredRuns).toEqual([]);
    expect(useToastStore.getState().toasts).toEqual([]);
  });

  it('restores the run when Retry is pressed and the server answers', async () => {
    await hydrate();
    const [notice] = errorToasts();

    behaviour.bad = 'ok';
    useToastStore.getState().removeToast(notice.id); // the toast closes itself on its action
    notice.action!.onClick();
    for (let i = 0; i < 200 && resultIds().length < 2; i += 1) await vi.advanceTimersByTimeAsync(250);
    expect(resultIds()).toEqual(['bad', 'good']);

    const state = useResultsStore.getState();
    expect(state.results.find((r) => r.id === 'bad')!.outputs).toHaveLength(3);
    expect(state.results.find((r) => r.id === 'bad')!.name).toBe('Bad run');
    expect(state.unrestoredRuns).toEqual([]);
    expect(state.restoredJobCount).toBe(2);
    // The run that was already active stays active.
    expect(state.activeResultId).toBe('good');
    expect(errorToasts()).toEqual([]);
    expect(useToastStore.getState().toasts.map((t) => [t.type, t.title])).toEqual([['success', 'Run restored']]);
  });

  it('keeps the run listed and reports it again when the retry fails too', async () => {
    await hydrate();
    const [notice] = errorToasts();
    useToastStore.getState().removeToast(notice.id);

    const restored = await settle(useResultsStore.getState().retryRestoreRun('bad'));

    expect(restored).toBe(false);
    expect(resultIds()).toEqual(['good']);
    expect(useResultsStore.getState().unrestoredRuns.map((r) => r.id)).toEqual(['bad']);
    const toasts = errorToasts();
    expect(toasts).toHaveLength(1);
    expect(toasts[0].title).toBe('Run "Bad run" was not restored');
    expect(toasts[0].action?.label).toBe('Retry');
  });

  it('reports a run whose results could not be fetched after every attempt', async () => {
    behaviour.bad = 'stats_fail';
    await hydrate();

    expect(resultIds()).toEqual(['good']);
    const [left] = useResultsStore.getState().unrestoredRuns;
    expect(left.id).toBe('bad');
    expect(left.reason).toContain('HTTP 500');
    expect(errorToasts().map((t) => t.title)).toEqual(['Run "Bad run" was not restored']);
  });

  it('prunes a run that no longer exists without a notification', async () => {
    behaviour.bad = 'gone';
    await hydrate();

    expect(resultIds()).toEqual(['good']);
    expect(useResultsStore.getState().unrestoredRuns).toEqual([]);
    expect(useToastStore.getState().toasts).toEqual([]);
    expect(useWorkflowStore.getState().workflowHistory.map((h) => h.id)).toEqual(['good']);
  });

  it('drops the run from the list and the history when a retry finds it gone', async () => {
    await hydrate();
    useToastStore.getState().clearToasts();
    behaviour.bad = 'gone';

    const restored = await settle(useResultsStore.getState().retryRestoreRun('bad'));

    expect(restored).toBe(false);
    expect(useResultsStore.getState().unrestoredRuns).toEqual([]);
    expect(useWorkflowStore.getState().workflowHistory.map((h) => h.id)).toEqual(['good']);
    const toasts = errorToasts();
    expect(toasts).toHaveLength(1);
    expect(toasts[0].message).toContain('no longer exist on the server');
    expect(toasts[0].action).toBeUndefined();
  });

  it('stops listing a run the user dismisses', async () => {
    await hydrate();
    useResultsStore.getState().dismissUnrestoredRun('bad');
    expect(useResultsStore.getState().unrestoredRuns).toEqual([]);
  });

  it('makes the retried run active when no other run is', async () => {
    useWorkflowStore.setState({ workflowHistory: [historyEntry('bad', 'Bad run', 60)] as never });
    await hydrate();
    expect(useResultsStore.getState().results).toEqual([]);
    expect(useResultsStore.getState().activeResultId).toBeNull();

    behaviour.bad = 'ok';
    expect(await settle(useResultsStore.getState().retryRestoreRun('bad'))).toBe(true);
    expect(useResultsStore.getState().activeResultId).toBe('bad');
  });
});
