/**
 * A running Feature Selection job shows each method's state as it finishes:
 * the page polls the run's status by run id and the running list is built
 * from what the server reports.
 */

import { describe, it, expect, afterEach, beforeEach, vi } from 'vitest';
import React from 'react';
import { render, screen, cleanup, waitFor, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { MethodProgress, RunStatus } from '../../../api/featureSelection';

vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: () => React.createElement('div', { 'data-testid': 'plotly-chart' }),
}));

import { ResultsTable } from '../ResultsTable';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { formatElapsed, progressRows, runProgressSummary } from '../helpers';
import { useRunProgress } from '../useRunProgress';

function entry(partial: Partial<MethodProgress> & Pick<MethodProgress, 'step' | 'status'>): MethodProgress {
  return { group: null, tasks_total: 1, tasks_done: 0, seconds: null, ...partial };
}

function status(methods: MethodProgress[], extra: Partial<RunStatus> = {}): RunStatus {
  return {
    run_id: 'run-0001-abcd',
    cancelling: false,
    elapsed_seconds: 83.4,
    tasks_total: methods.reduce((n, m) => n + m.tasks_total, 0),
    tasks_done: methods.reduce((n, m) => n + m.tasks_done, 0),
    tasks_running: methods.filter((m) => m.status === 'running').length,
    methods,
    ...extra,
  };
}

const store = useFeatureSelectionStore;

beforeEach(() => store.getState().resetAll());
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('progress helpers', () => {
  it('formats elapsed time as mm:ss, and h:mm:ss from an hour', () => {
    expect(formatElapsed(0)).toBe('00:00');
    expect(formatElapsed(83.9)).toBe('01:23');
    expect(formatElapsed(3725)).toBe('1:02:05');
    expect(formatElapsed(Number.NaN)).toBe('00:00');
  });

  it('every started method is pending until the server reports', () => {
    expect(progressRows(['a', 'b'], null)).toEqual([
      { step: 'a', tone: 'pending', label: 'pending' },
      { step: 'b', tone: 'pending', label: 'pending' },
    ]);
    expect(runProgressSummary(null)).toBeNull();
    expect(runProgressSummary(status([]))).toBe('Preparing the run. Elapsed 01:23.');
  });

  it('a pooled run shows each method running, done, failed, cancelled or skipped', () => {
    const report = status([
      entry({ step: 'a', status: 'ok', tasks_done: 1, seconds: 3.21 }),
      entry({ step: 'b', status: 'running', tasks_total: 3, tasks_done: 1, seconds: 75 }),
      entry({ step: 'c', status: 'error', tasks_done: 1, seconds: 0.5 }),
      entry({ step: 'd', status: 'skipped', tasks_total: 0 }),
      entry({ step: 'e', status: 'cancelled', tasks_done: 1 }),
      entry({ step: 'f', status: 'pending' }),
    ]);
    expect(progressRows(['a', 'b', 'c', 'd', 'e', 'f', 'g'], report)).toEqual([
      { step: 'a', tone: 'done', label: 'done in 3.2 s' },
      { step: 'b', tone: 'running', label: 'running, 01:15, 1 of 3 tasks done' },
      { step: 'c', tone: 'failed', label: 'failed after 0.5 s' },
      { step: 'd', tone: 'skipped', label: 'skipped (cannot run here)' },
      { step: 'e', tone: 'cancelled', label: 'cancelled' },
      { step: 'f', tone: 'pending', label: 'pending' },
      // Not reported by the server (yet): still pending, never dropped.
      { step: 'g', tone: 'pending', label: 'pending' },
    ]);
    expect(runProgressSummary(report)).toBe('4 of 7 tasks finished, 1 running. Elapsed 01:23.');
  });

  it('a per-group run counts the groups in each state for every method', () => {
    const report = status([
      entry({ step: 'a', group: 'North', status: 'ok', tasks_done: 1 }),
      entry({ step: 'a', group: 'South', status: 'running' }),
      entry({ step: 'a', group: 'West', status: 'pending' }),
      entry({ step: 'b', group: 'North', status: 'skipped', tasks_total: 0 }),
      entry({ step: 'b', group: 'South', status: 'skipped', tasks_total: 0 }),
      entry({ step: 'b', group: 'West', status: 'skipped', tasks_total: 0 }),
      entry({ step: 'c', group: 'North', status: 'ok', tasks_done: 1 }),
      entry({ step: 'c', group: 'South', status: 'error', tasks_done: 1 }),
      entry({ step: 'c', group: 'West', status: 'ok', tasks_done: 1 }),
    ]);
    expect(progressRows(['a', 'b', 'c'], report)).toEqual([
      { step: 'a', tone: 'running', label: '1 of 3 groups done, 1 running' },
      { step: 'b', tone: 'skipped', label: 'skipped in every group (cannot run per group)' },
      { step: 'c', tone: 'failed', label: '2 of 3 groups done, 1 failed' },
    ]);
    // One group only is still a per-group entry.
    const single = status([entry({ step: 'a', group: 'North', status: 'ok', tasks_done: 1 })]);
    expect(progressRows(['a'], single)[0].label).toBe('1 of 1 group done');
  });
});

describe('running list', () => {
  it('says pending before the first report, then fills in from the report', () => {
    store.setState({ running: true, runId: 'run-0001-abcd', runStartedMethods: ['step_vif', 'step_boruta'] });
    render(<ResultsTable />);
    expect(screen.queryByTestId('fs-run-progress')).toBeNull();
    expect(screen.getAllByText('pending')).toHaveLength(2);

    act(() =>
      store.getState().setRunProgress(
        'run-0001-abcd',
        status([
          entry({ step: 'step_vif', status: 'ok', tasks_done: 1, seconds: 1.04 }),
          entry({ step: 'step_boruta', status: 'running', seconds: 12.3 }),
        ]),
      ),
    );
    expect(screen.getByTestId('fs-run-progress')).toHaveTextContent('1 of 2 tasks finished, 1 running. Elapsed 01:23.');
    const items = screen.getByTestId('fs-run-progress-list').querySelectorAll('li');
    expect(items[0]).toHaveTextContent('done in 1.0 s');
    expect(items[0]).toHaveAttribute('data-tone', 'done');
    expect(items[1]).toHaveTextContent('running, 12.3 s');
    expect(screen.queryByText('pending')).toBeNull();
  });

  it('keeps finished methods as they are while the rest are cancelling', () => {
    store.setState({
      running: true,
      cancelling: true,
      runId: 'run-0001-abcd',
      runStartedMethods: ['step_vif', 'step_boruta'],
      runProgress: status([
        entry({ step: 'step_vif', status: 'ok', tasks_done: 1, seconds: 1 }),
        entry({ step: 'step_boruta', status: 'running', seconds: 12 }),
      ]),
    });
    render(<ResultsTable />);
    const items = screen.getByTestId('fs-run-progress-list').querySelectorAll('li');
    expect(items[0]).toHaveTextContent('done in 1.0 s');
    expect(items[1]).toHaveTextContent('cancelling');
  });

  it('ignores a report for a run that is not the one in flight, and forgets it when the run ends', () => {
    store.setState({ running: true, runId: 'run-0002-efgh', runStartedMethods: ['step_vif'] });
    store.getState().setRunProgress('run-0001-abcd', status([]));
    expect(store.getState().runProgress).toBeNull();
    store.getState().setRunProgress('run-0002-efgh', status([]));
    expect(store.getState().runProgress).not.toBeNull();
    store.getState().failRun('boom');
    expect(store.getState().runProgress).toBeNull();
    store.getState().setRunProgress('run-0002-efgh', status([]));
    expect(store.getState().runProgress).toBeNull();
  });
});

describe('status polling', () => {
  function Poller() {
    useRunProgress(20);
    return null;
  }

  it('asks for the status of the run in flight by its id until the run ends', async () => {
    const urls: string[] = [];
    const report = status([entry({ step: 'step_vif', status: 'running', seconds: 2 })]);
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        urls.push(String(url));
        return new Response(JSON.stringify(report), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }),
    );
    store.setState({ running: true, runId: 'run-0001-abcd', runStartedMethods: ['step_vif'] });
    render(<Poller />);
    await waitFor(() => expect(store.getState().runProgress).toEqual(report));
    await waitFor(() => expect(urls.length).toBeGreaterThanOrEqual(2));
    expect(urls.every((u) => u.endsWith('/feature-selection/run/run-0001-abcd/status'))).toBe(true);

    act(() => store.getState().failRun('stopped'));
    const calls = urls.length;
    await new Promise((resolve) => setTimeout(resolve, 80));
    // At most the request already in flight lands; no new poll is scheduled.
    expect(urls.length).toBeLessThanOrEqual(calls + 1);
    expect(store.getState().runProgress).toBeNull();
  });

  it('does not poll when no run is in flight, and survives a failed poll', async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ detail: 'gone' }), { status: 404 }));
    vi.stubGlobal('fetch', fetchMock);
    const { unmount } = render(<Poller />);
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(fetchMock).not.toHaveBeenCalled();
    unmount();

    store.setState({ running: true, runId: 'run-0001-abcd', runStartedMethods: ['step_vif'] });
    render(<Poller />);
    await waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThanOrEqual(2));
    expect(store.getState().runProgress).toBeNull();
    expect(store.getState().running).toBe(true);
  });
});
