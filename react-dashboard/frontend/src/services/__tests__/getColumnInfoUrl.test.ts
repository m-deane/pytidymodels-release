/**
 * L1 regression: apiClient.getColumnInfo must hit the real backend route
 * GET /data/{file_id}/columns (data.py), NOT the drifted /data/columns/{file_id}
 * which 404'd. The method has zero callers today, so the URL is asserted
 * directly by capturing the fetch the client issues.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { apiClient } from '../apiClient';

describe('apiClient.getColumnInfo URL (L1)', () => {
  let fetchMock: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ file_id: 'abc', columns: [] }),
    });
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('requests /data/{file_id}/columns (file_id in the path segment, not a suffix)', async () => {
    await apiClient.getColumnInfo('abc123');

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const calledUrl = String(fetchMock.mock.calls[0][0]);
    expect(calledUrl).toContain('/data/abc123/columns');
    // Guard against a regression back to the broken shape.
    expect(calledUrl).not.toContain('/data/columns/');
  });
});
