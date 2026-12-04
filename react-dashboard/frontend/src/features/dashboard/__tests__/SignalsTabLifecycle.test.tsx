/**
 * SignalsTab lifecycle — uses the real api/signals polling code; only the HTTP
 * boundary (global fetch) is stubbed. Pins: leaving the tab stops job polling,
 * and the backtest runs the same model / forecast dates the shown result used.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('react-plotly.js', () => ({ default: () => <div data-testid="plotly" /> }));

import { SignalsTab } from '../SignalsTab';
import { useSignalsRunStore } from '../../../store/signalsRunStore';

const json = (body: unknown, ok = true) =>
  Promise.resolve({ ok, status: ok ? 200 : 500, statusText: 'x', json: () => Promise.resolve(body) } as Response);

let calls: Array<{ url: string; body?: string }>;
let statusBody: unknown;

beforeEach(() => {
  useSignalsRunStore.setState(useSignalsRunStore.getInitialState(), true);
  calls = [];
  statusBody = { status: 'running' };
  vi.stubGlobal('fetch', vi.fn((url: string, init?: RequestInit) => {
    calls.push({ url, body: typeof init?.body === 'string' ? init.body : undefined });
    if (url.endsWith('/data/upload')) return json({ file_id: 'f' });
    if (url.endsWith('/signals/datasets')) return json({ dataset_id: 'ds', label: '', forecast_dates: [], models: [], figure_kinds: [] });
    if (url.endsWith('/signals/run')) return json({ job_id: 'j', status: 'pending' });
    if (url.endsWith('/signals/backtest/run')) return json({ job_id: 'jb', status: 'pending' });
    if (url.endsWith('/signals/status/jb')) return json({ status: 'completed', result: { label: '', model: 'm', n_folds: 3, per_fold: [] } });
    if (url.includes('/signals/status/')) return json(statusBody);
    return json({ detail: 'nope' }, false);
  }));
});
afterEach(() => vi.unstubAllGlobals());

function fillAndRun() {
  for (const key of ['fundamentals', 'forwards', 'settlements']) {
    fireEvent.change(screen.getByTestId(`signals-file-${key}`), {
      target: { files: [new File(['a\n1\n'], `${key}.csv`, { type: 'text/csv' })] },
    });
  }
  fireEvent.change(screen.getByTestId('signals-target'), { target: { value: 't' } });
  fireEvent.change(screen.getByTestId('signals-drivers'), { target: { value: 'a' } });
  fireEvent.click(screen.getByTestId('signals-run'));
}

const statusCalls = () => calls.filter((c) => c.url.includes('/signals/status/')).length;

describe('SignalsTab lifecycle', () => {
  it('stops polling the job when the tab unmounts', async () => {
    const { unmount } = render(<SignalsTab />);
    fillAndRun();
    await waitFor(() => expect(statusCalls()).toBeGreaterThanOrEqual(1));
    unmount();
    const atUnmount = statusCalls();
    await new Promise((r) => setTimeout(r, 2800)); // > two backoff steps (1 s, 1.5 s)
    expect(statusCalls()).toBe(atUnmount);
  }, 15000);

  it('backtests the model and dates of the result on screen, not later form edits', async () => {
    statusBody = {
      status: 'completed',
      result: {
        label: '', model: 'linear_reg', n_forecast_dates: 24, n_rows: 1, n_complete_cohorts: 1,
        uncensored_trials: 1, assessed_period: '2026-11', overall_verdict: 'x', key_findings: [],
        metrics: [], panel: [], assessment: { direction: 'long', warnings: [] },
      },
    };
    render(<SignalsTab />);
    fillAndRun();
    await waitFor(() => expect(screen.getByTestId('signals-summary')).toBeInTheDocument());
    fireEvent.change(screen.getByTestId('signals-model'), { target: { value: 'rand_forest' } });
    fireEvent.change(screen.getByTestId('signals-n-dates'), { target: { value: '60' } });
    fireEvent.click(screen.getByTestId('signals-backtest'));
    await waitFor(() => expect(calls.some((c) => c.url.endsWith('/signals/backtest/run'))).toBe(true));
    const sent = JSON.parse(calls.find((c) => c.url.endsWith('/signals/backtest/run'))!.body as string);
    expect(sent.model).toBe('linear_reg');
    expect(sent.n_forecast_dates).toBe(24);
  }, 15000);
});
