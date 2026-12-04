/**
 * The sentence a user sees when a request fails is decided in one place,
 * `api/client.ts`. These run the real helper; only `globalThis.fetch` is
 * replaced.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  NETWORK_ERROR_MESSAGE,
  SERVER_ERROR_MESSAGE,
  SERVER_TIMEOUT_MESSAGE,
  SERVER_UNAVAILABLE_MESSAGE,
  apiFetch,
  errorFromResponse,
  fetchApi,
} from '../client';
import { apiClient } from '../../services/apiClient';
import { uploadFeatureSelectionFile } from '../featureSelection';

afterEach(() => vi.unstubAllGlobals());

const answer = (status: number, body: unknown, statusText = '') =>
  vi.stubGlobal(
    'fetch',
    vi.fn(async () =>
      typeof body === 'string'
        ? new Response(body, { status, statusText })
        : new Response(JSON.stringify(body), {
            status,
            statusText,
            headers: { 'Content-Type': 'application/json' },
          }),
    ),
  );

const failure = async (run: () => Promise<unknown>): Promise<ApiError> => {
  const error = await run().then(
    () => null,
    (e: unknown) => e,
  );
  expect(error).toBeInstanceOf(ApiError);
  return error as ApiError;
};

const TRACEBACK = "Traceback: KeyError 'x' at /srv/app/services/run_history.py line 88";

describe('a request that fails', () => {
  it('says the server could not be reached when fetch rejects', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch'); }));
    const error = await failure(() => fetchApi('/experiments/runs'));
    expect(error.message).toBe(NETWORK_ERROR_MESSAGE);
    expect(error.message).not.toMatch(/fetch/i);
    expect(error.status).toBe(0);
    expect(error.detail).toBe('Failed to fetch');
  });

  it('does not show a 500 JSON detail, and keeps it for the log', async () => {
    answer(500, { detail: TRACEBACK });
    const error = await failure(() => fetchApi('/experiments/runs'));
    expect(error.message).toBe(SERVER_ERROR_MESSAGE);
    expect(error.message).not.toContain('run_history');
    expect(error.status).toBe(500);
    expect(error.body).toEqual({ detail: TRACEBACK });
    expect(error.detail).toBe(TRACEBACK);
  });

  it('does not show a 500 text body or the status phrase', async () => {
    answer(500, 'Internal Server Error', 'Internal Server Error');
    const error = await failure(() => fetchApi('/signals/run'));
    expect(error.message).toBe(SERVER_ERROR_MESSAGE);
    expect(error.status).toBe(500);
    expect(error.detail).toBe('Internal Server Error');
  });

  it('treats 502 like 500', async () => {
    answer(502, '<html>Bad Gateway</html>', 'Bad Gateway');
    const error = await failure(() => fetchApi('/x'));
    expect(error.message).toBe(SERVER_ERROR_MESSAGE);
    expect(error.detail).toBe('<html>Bad Gateway</html>');
  });

  it('keeps the sentence a 503 carries', async () => {
    answer(503, { detail: 'SHAP is switched off on this server.' });
    const error = await failure(() => fetchApi('/x'));
    expect(error.message).toBe('SHAP is switched off on this server.');
    expect(error.status).toBe(503);
  });

  it('gives a 503 with no sentence a plain one', async () => {
    answer(503, 'Service Unavailable', 'Service Unavailable');
    expect((await failure(() => fetchApi('/x'))).message).toBe(SERVER_UNAVAILABLE_MESSAGE);
  });

  it('keeps the body and the sentence of a 504', async () => {
    const body = { detail: 'The backtest is still running.', backtest_id: 'bt-1', status_url: '/api/backtest/status/bt-1' };
    answer(504, body);
    const error = await failure(() => fetchApi('/backtest/run'));
    expect(error.status).toBe(504);
    expect(error.body).toEqual(body);
    expect(error.message).toBe('The backtest is still running.');
  });

  it('gives a 504 with no sentence a plain one', async () => {
    answer(504, { detail: [{ loc: ['x'], msg: 'y' }] });
    expect((await failure(() => fetchApi('/x'))).message).toBe(SERVER_TIMEOUT_MESSAGE);
  });

  it('leaves a 422 list detail as it was', async () => {
    answer(422, { detail: [{ loc: ['body', 'n_forecast_dates'], msg: 'Input should be greater than or equal to 6' }] });
    const error = await failure(() => fetchApi('/signals/run'));
    expect(error.message).toBe('n_forecast_dates: Input should be greater than or equal to 6');
    expect(error.status).toBe(422);
  });

  it('leaves a 404 with a text body as its status phrase', async () => {
    answer(404, 'nope', 'Not Found');
    const error = await failure(() => fetchApi('/x'));
    expect(error.message).toBe('Not Found');
    expect(error.body).toEqual({ detail: 'Not Found' });
  });

  it('passes a cancelled request through untouched', async () => {
    const abort = new DOMException('The operation was aborted.', 'AbortError');
    vi.stubGlobal('fetch', vi.fn(async () => { throw abort; }));
    await expect(apiFetch('/api/x')).rejects.toBe(abort);
    await expect(fetchApi('/x')).rejects.toBe(abort);
  });

  it('reads a response whose body can only be read as JSON', async () => {
    const response = { ok: false, status: 500, statusText: 'ISE', json: async () => ({ detail: TRACEBACK }) };
    const error = await errorFromResponse(response as unknown as Response);
    expect(error.message).toBe(SERVER_ERROR_MESSAGE);
    expect(error.detail).toBe(TRACEBACK);
  });
});

describe('the other request paths use the same rule', () => {
  it('services/apiClient: 500, network failure and 4xx', async () => {
    apiClient.resetAvailabilityCache();
    answer(500, { detail: TRACEBACK });
    expect((await failure(() => apiClient.getJobStatus('j1'))).message).toBe(SERVER_ERROR_MESSAGE);

    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch'); }));
    expect((await failure(() => apiClient.getJobStatus('j1'))).message).toBe(NETWORK_ERROR_MESSAGE);

    answer(404, { detail: 'Job j1 not found' });
    const notFound = await failure(() => apiClient.getJobStatus('j1'));
    expect(notFound.message).toBe('Job j1 not found');
    expect(notFound.status).toBe(404);

    answer(422, { detail: [{ loc: ['body', 'formula'], msg: 'Field required' }] });
    expect((await failure(() => apiClient.getJobStatus('j1'))).message).toBe('formula: Field required');
  });

  it('a direct upload: 500 and network failure', async () => {
    const file = new File(['a,b\n1,2\n'], 'd.csv', { type: 'text/csv' });
    answer(500, { detail: TRACEBACK });
    expect((await failure(() => uploadFeatureSelectionFile(file))).message).toBe(SERVER_ERROR_MESSAGE);

    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch'); }));
    expect((await failure(() => uploadFeatureSelectionFile(file))).message).toBe(NETWORK_ERROR_MESSAGE);

    answer(400, { detail: 'Only .csv and .parquet files can be uploaded.' });
    expect((await failure(() => uploadFeatureSelectionFile(file))).message).toBe('Only .csv and .parquet files can be uploaded.');
  });
});
