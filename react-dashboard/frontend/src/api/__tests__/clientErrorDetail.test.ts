import { describe, it, expect, vi, afterEach } from 'vitest';
import { fetchApi } from '../client';

afterEach(() => vi.unstubAllGlobals());

describe('fetchApi error detail', () => {
  it('flattens a FastAPI 422 detail list instead of "[object Object]"', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.resolve({
      ok: false, status: 422, statusText: 'Unprocessable',
      json: () => Promise.resolve({ detail: [{ loc: ['body', 'n_forecast_dates'], msg: 'Input should be greater than or equal to 6', type: 'greater_than_equal' }] }),
    })));
    const err = await fetchApi('/signals/run').catch((e) => e as Error);
    expect(err.message).toBe('n_forecast_dates: Input should be greater than or equal to 6');
  });

  it('keeps string details unchanged', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.resolve({
      ok: false, status: 404, statusText: 'NF', json: () => Promise.resolve({ detail: 'dataset not found' }),
    })));
    const err = await fetchApi('/x').catch((e) => e as Error);
    expect(err.message).toBe('dataset not found');
  });
});
