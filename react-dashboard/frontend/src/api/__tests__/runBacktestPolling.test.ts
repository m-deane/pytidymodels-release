import { afterEach, describe, expect, it, vi } from 'vitest';
import { runBacktest } from '../backtest';
import type { BacktestRunRequest } from '../../types';

const request = { data_file_id: 'f1' } as unknown as BacktestRunRequest;

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('runBacktest after a request timeout', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('polls the status route until the backtest completes', async () => {
    const calls: string[] = [];
    const replies = [
      json(504, { detail: 'Request timed out', backtest_id: 'bt1', status: 'running' }),
      json(200, { backtest_id: 'bt1', status: 'running', created_at: 't' }),
      json(200, { backtest_id: 'bt1', status: 'completed', created_at: 't', n_folds: 3 }),
    ];
    vi.stubGlobal('fetch', async (url: string) => {
      calls.push(url);
      return replies.shift() as Response;
    });
    const waits: number[] = [];
    const result = await runBacktest(request, {
      pollIntervalMs: 7,
      wait: async (ms) => {
        waits.push(ms);
      },
    });
    expect(result.status).toBe('completed');
    expect(result.n_folds).toBe(3);
    expect(calls.map((u) => u.replace(/^.*\/backtest/, '/backtest'))).toEqual([
      '/backtest/run',
      '/backtest/status/bt1',
      '/backtest/status/bt1',
    ]);
    expect(waits).toEqual([7]);
  });

  it('returns a failed status with its error', async () => {
    const replies = [
      json(504, { detail: 'Request timed out', backtest_id: 'bt2' }),
      json(200, { backtest_id: 'bt2', status: 'failed', created_at: 't', error: 'every fold failed' }),
    ];
    vi.stubGlobal('fetch', async () => replies.shift() as Response);
    const result = await runBacktest(request, { wait: async () => {} });
    expect(result).toMatchObject({ status: 'failed', error: 'every fold failed' });
  });

  it('rethrows a 504 that names no backtest, and any other error', async () => {
    vi.stubGlobal('fetch', async () => json(504, { detail: 'Request timed out' }));
    await expect(runBacktest(request)).rejects.toMatchObject({ status: 504 });
    vi.stubGlobal('fetch', async () => json(400, { detail: 'Invalid formula: x' }));
    await expect(runBacktest(request)).rejects.toMatchObject({
      status: 400,
      message: 'Invalid formula: x',
    });
  });
});
