/**
 * recipes API client — `recommendRecipeSteps` service.
 *
 * Pins the contract of the typed wrapper around POST /api/recipes/recommend:
 *  1. It POSTs to the correct endpoint with the snake_case body the backend
 *     expects (dataset_id / outcome / model_type / intent), through the shared
 *     fetchApi wrapper (so the VITE_API_URL base + JSON headers apply).
 *  2. Optional args (modelType / intent) default to null in the body.
 *  3. The tiered response is parsed defensively — missing tiers become empty
 *     arrays, malformed entries (no `step`) are dropped, optional fields default.
 *  4. A non-2xx response surfaces as a thrown ApiError (not a silent empty result).
 *
 * fetch is stubbed globally so no network is touched.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { recommendRecipeSteps } from '../recipes';
import { ApiError } from '../client';

/** Build a Response-like ok payload returning the given JSON body. */
function okJson(body: unknown) {
  return { ok: true, status: 200, json: async () => body };
}

/** Build a Response-like error payload with a FastAPI-style `detail`. */
function errJson(status: number, detail: string) {
  return { ok: false, status, statusText: 'Error', json: async () => ({ detail }) };
}

let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  fetchMock = vi.fn();
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('recommendRecipeSteps — request', () => {
  it('POSTs to /api/recipes/recommend with the snake_case body', async () => {
    fetchMock.mockResolvedValueOnce(
      okJson({ essential: [], recommended: [], optional: [] }),
    );

    await recommendRecipeSteps({
      datasetId: 'file-123',
      outcome: 'sales',
      modelType: 'linear_reg',
      intent: 'inference',
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/recipes/recommend');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body as string)).toEqual({
      dataset_id: 'file-123',
      outcome: 'sales',
      model_type: 'linear_reg',
      intent: 'inference',
    });
  });

  it('defaults optional model_type / intent to null in the body', async () => {
    fetchMock.mockResolvedValueOnce(
      okJson({ essential: [], recommended: [], optional: [] }),
    );

    await recommendRecipeSteps({ datasetId: 'file-1', outcome: 'y' });

    const body = JSON.parse(fetchMock.mock.calls[0][1].body as string);
    expect(body.model_type).toBeNull();
    expect(body.intent).toBeNull();
  });
});

describe('recommendRecipeSteps — response parsing', () => {
  it('returns the three tiers parsed from the body', async () => {
    fetchMock.mockResolvedValueOnce(
      okJson({
        essential: [
          { step: 'step_impute_median', reason: 'NaNs present', params: null, columns: null },
        ],
        recommended: [
          {
            step: 'step_lag',
            reason: 'date column detected',
            params: { lags: [1, 7, 14] },
            columns: 'x1, x2',
          },
        ],
        optional: [{ step: 'step_vif', reason: 'inference + many predictors' }],
      }),
    );

    const result = await recommendRecipeSteps({ datasetId: 'd', outcome: 'y' });

    expect(result.essential).toHaveLength(1);
    expect(result.essential[0].step).toBe('step_impute_median');
    expect(result.recommended[0].params).toEqual({ lags: [1, 7, 14] });
    expect(result.recommended[0].columns).toBe('x1, x2');
    // Missing optional fields default rather than being undefined.
    expect(result.optional[0].params).toBeNull();
    expect(result.optional[0].columns).toBeNull();
  });

  it('defaults a missing tier to an empty array', async () => {
    fetchMock.mockResolvedValueOnce(
      okJson({ essential: [{ step: 'step_naomit', reason: 'cleanup' }] }),
    );

    const result = await recommendRecipeSteps({ datasetId: 'd', outcome: 'y' });

    expect(result.essential).toHaveLength(1);
    expect(result.recommended).toEqual([]);
    expect(result.optional).toEqual([]);
  });

  it('drops malformed entries that lack a usable `step`', async () => {
    fetchMock.mockResolvedValueOnce(
      okJson({
        essential: [
          { reason: 'no step field' }, // dropped
          { step: 42, reason: 'non-string step' }, // dropped
          { step: 'step_dummy', reason: 'ok' }, // kept
        ],
        recommended: [],
        optional: [],
      }),
    );

    const result = await recommendRecipeSteps({ datasetId: 'd', outcome: 'y' });

    expect(result.essential).toHaveLength(1);
    expect(result.essential[0].step).toBe('step_dummy');
  });
});

describe('recommendRecipeSteps — errors', () => {
  it('throws an ApiError on a non-2xx response', async () => {
    fetchMock.mockResolvedValueOnce(errJson(400, 'outcome column not found'));

    await expect(
      recommendRecipeSteps({ datasetId: 'd', outcome: 'missing' }),
    ).rejects.toBeInstanceOf(ApiError);
  });

  it('surfaces the backend detail message on the ApiError', async () => {
    fetchMock.mockResolvedValueOnce(errJson(404, 'dataset not found'));

    await expect(
      recommendRecipeSteps({ datasetId: 'gone', outcome: 'y' }),
    ).rejects.toThrow('dataset not found');
  });
});
