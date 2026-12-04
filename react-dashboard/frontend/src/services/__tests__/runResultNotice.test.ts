/**
 * A run whose results `loadJobResult` cannot load whole is shown to the user.
 *
 * `loadJobResult` is what a just-finished run and a reopened run go through.
 * When later output pages fail it throws instead of returning a cut-short
 * run; `loadRunResultOrNotify` turns that into an error notification that
 * names the run, gives the reason and carries a Retry.
 *
 * Only the network is replaced (`fetch`). `loadJobResult`, the API client,
 * the page loader and the toast store are the real ones.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { loadRunResultOrNotify, type RunLoadRequest } from '../runResultNotice';
import { useToastStore } from '../../components/ui/toastStore';
import type { WorkflowResult } from '../../types/modelResults';
import type { ResultLabelConfig } from '../workflowExecutionService';

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const outputRow = (i: number) => ({
  date: `2024-01-0${i + 1}`, model_id: 'm', model: 'linear_reg', wflow_id: 'wf1', split: 'test',
  actuals: 10 + i, fitted: 9 + i, residuals: 1,
});

let laterPagesFail = true;

function serve() {
  global.fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes('/outputs')) {
      const offset = Number(/[?&]offset=(\d+)/.exec(url)?.[1] ?? 0);
      if (offset > 0 && laterPagesFail) return json({ detail: 'page store unavailable' }, 503);
      return json({ file_id: 'job-1', rows: 1, columns: [], data: [outputRow(offset)], total: 2 });
    }
    if (url.includes('/selected-features')) return json({ selected_features: {} });
    return json([]);
  }) as unknown as typeof fetch;
}

async function settle<T>(pending: Promise<T>): Promise<T> {
  let done = false;
  const tracked = pending.finally(() => {
    done = true;
  });
  while (!done) await vi.advanceTimersByTimeAsync(250);
  return tracked;
}

/** Let the faked waits elapse until `ready()` holds. */
async function until(ready: () => boolean): Promise<void> {
  for (let i = 0; i < 200 && !ready(); i += 1) await vi.advanceTimersByTimeAsync(250);
  expect(ready()).toBe(true);
}

const CONFIG = {
  recipes: [],
  models: [],
  workflowSetConfig: { name: 'Night run', tuningMethod: 'none', metrics: ['rmse'], cvFolds: 5 },
} as unknown as ResultLabelConfig;

describe('loadRunResultOrNotify', () => {
  const realFetch = global.fetch;
  let loaded: WorkflowResult[] = [];
  let request: RunLoadRequest;

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    useToastStore.getState().clearToasts();
    laterPagesFail = true;
    loaded = [];
    request = {
      jobId: 'job-1',
      config: CONFIG,
      failureTitle: 'Run "Night run" finished, but its results were not loaded',
      onLoaded: (result) => loaded.push(result),
    };
    serve();
  });

  afterEach(() => {
    global.fetch = realFetch;
    vi.useRealTimers();
    vi.restoreAllMocks();
    useToastStore.getState().clearToasts();
  });

  it('hands over nothing and shows the run, the reason and a Retry when pages fail', async () => {
    const result = await settle(loadRunResultOrNotify(request));

    expect(result).toBeNull();
    expect(loaded).toEqual([]);
    const toasts = useToastStore.getState().toasts;
    expect(toasts).toHaveLength(1);
    expect(toasts[0].type).toBe('error');
    expect(toasts[0].title).toBe('Run "Night run" finished, but its results were not loaded');
    expect(toasts[0].message).toContain('Only 1 of 2 output rows could be loaded');
    expect(toasts[0].message).toContain('page store unavailable');
    expect(toasts[0].action?.label).toBe('Retry');
  });

  it('loads every row when Retry is pressed after the server recovers', async () => {
    await settle(loadRunResultOrNotify(request));
    const [notice] = useToastStore.getState().toasts;

    laterPagesFail = false;
    useToastStore.getState().removeToast(notice.id);
    notice.action!.onClick();
    await until(() => loaded.length === 1);

    expect(loaded[0].jobId).toBe('job-1');
    expect(loaded[0].outputs).toHaveLength(2);
    expect(useToastStore.getState().toasts).toEqual([]);
  });

  it('shows the notification again when the retry fails too', async () => {
    await settle(loadRunResultOrNotify(request));
    const [notice] = useToastStore.getState().toasts;
    useToastStore.getState().removeToast(notice.id);

    notice.action!.onClick();
    await until(() => useToastStore.getState().toasts.length === 1);

    expect(loaded).toEqual([]);
    expect(useToastStore.getState().toasts[0].action?.label).toBe('Retry');
  });

  it('shows nothing when the run loads whole', async () => {
    laterPagesFail = false;
    const result = await settle(loadRunResultOrNotify(request));

    expect(result?.outputs).toHaveLength(2);
    expect(loaded).toHaveLength(1);
    expect(useToastStore.getState().toasts).toEqual([]);
  });
});
