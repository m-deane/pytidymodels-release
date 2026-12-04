/**
 * loadAllOutputs pages through a run's output rows until `total` is reached
 * and never returns a partial run.
 */

import { describe, it, expect, vi } from 'vitest';
import { IncompleteOutputsError, OUTPUTS_PAGE_LIMIT, loadAllOutputs } from '../jobOutputs';

const ROWS = Array.from({ length: 7 }, (_, i) => ({ i }));

/** A server holding ROWS that returns at most `cap` rows per request. */
const server = (cap: number) =>
  vi.fn(async (offset: number, limit: number) => ({
    data: ROWS.slice(offset, offset + Math.min(limit, cap)),
    total: ROWS.length,
  }));

describe('loadAllOutputs', () => {
  it('asks for the route cap by default and returns a run that fits one page', async () => {
    const fetchPage = server(1000);
    await expect(loadAllOutputs(fetchPage)).resolves.toEqual(ROWS);
    expect(fetchPage.mock.calls).toEqual([[0, OUTPUTS_PAGE_LIMIT]]);
  });

  it('pages with offset until total rows are loaded, in order', async () => {
    const fetchPage = server(3);
    await expect(loadAllOutputs(fetchPage)).resolves.toEqual(ROWS);
    expect(fetchPage.mock.calls.map(([offset]) => offset)).toEqual([0, 3, 6]);
  });

  it('retries a failed later page and still returns every row', async () => {
    const pages = server(3);
    let failures = 2;
    const fetchPage = vi.fn(async (offset: number, limit: number) => {
      if (offset === 3 && failures > 0) {
        failures -= 1;
        throw new Error('502 Bad Gateway');
      }
      return pages(offset, limit);
    });
    await expect(loadAllOutputs(fetchPage, { retryDelayMs: 0 })).resolves.toEqual(ROWS);
    expect(fetchPage.mock.calls.map(([offset]) => offset)).toEqual([0, 3, 3, 3, 6]);
  });

  it('throws, and returns no rows, when a later page keeps failing', async () => {
    const pages = server(3);
    const fetchPage = vi.fn(async (offset: number, limit: number) => {
      if (offset >= 3) throw new Error('502 Bad Gateway');
      return pages(offset, limit);
    });
    const failure = await loadAllOutputs(fetchPage, { retryDelayMs: 0 }).catch((error) => error);
    expect(failure).toBeInstanceOf(IncompleteOutputsError);
    expect(failure.loaded).toBe(3);
    expect(failure.total).toBe(7);
    expect(failure.message).toContain('Only 3 of 7 output rows');
    expect(failure.message).toContain('502 Bad Gateway');
    expect(fetchPage).toHaveBeenCalledTimes(4);
  });

  it('throws when the server stops sending rows before total', async () => {
    const fetchPage = vi.fn(async (offset: number) => ({
      data: offset === 0 ? ROWS.slice(0, 3) : [],
      total: ROWS.length,
    }));
    await expect(loadAllOutputs(fetchPage, { retryDelayMs: 0 })).rejects.toBeInstanceOf(IncompleteOutputsError);
  });

  it('passes a first-page failure through unchanged', async () => {
    const gone = Object.assign(new Error('404'), { status: 404 });
    const fetchPage = vi.fn(async () => {
      throw gone;
    });
    await expect(loadAllOutputs(fetchPage)).rejects.toBe(gone);
    expect(fetchPage).toHaveBeenCalledTimes(1);
  });

  it('takes a response without total (an older server) as the whole run', async () => {
    await expect(loadAllOutputs(async () => ({ data: ROWS.slice(0, 2) }))).resolves.toEqual(ROWS.slice(0, 2));
    await expect(loadAllOutputs(async () => ROWS.slice(0, 2))).resolves.toEqual(ROWS.slice(0, 2));
  });
});
