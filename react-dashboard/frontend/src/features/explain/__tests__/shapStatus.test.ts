/**
 * The SHAP view's single empty state. Before, a model with no SHAP values got
 * a separate error from each plot and live Observation / Feature controls
 * that could not act on anything.
 */
import { describe, it, expect } from 'vitest';

import { normalizeShapStatus, shapComputeErrorText, shapEmptyCopy } from '../shapStatus';

describe('normalizeShapStatus', () => {
  it('keeps a known state with its message and administrator text', () => {
    expect(
      normalizeShapStatus({ state: 'unavailable', message: 'No SHAP.', admin_detail: 'pip install shap' }),
    ).toEqual({ state: 'unavailable', message: 'No SHAP.', admin_detail: 'pip install shap' });
  });

  it('treats an answer it does not recognise as ready, so the plots load', () => {
    expect(normalizeShapStatus(null).state).toBe('ready');
    expect(normalizeShapStatus({ state: 'something-new' }).state).toBe('ready');
    expect(normalizeShapStatus({ state: 'missing', admin_detail: '  ' }).admin_detail).toBeNull();
  });
});

describe('shapEmptyCopy', () => {
  it('is null when the model has SHAP values', () => {
    expect(shapEmptyCopy({ state: 'ready', message: '' })).toBeNull();
    expect(shapEmptyCopy(null)).toBeNull();
  });

  it('offers the compute action only when the server can compute now', () => {
    const computable = shapEmptyCopy({ state: 'computable', message: 'Not computed for this run.' });
    expect(computable).toMatchObject({
      title: 'No SHAP values for this model yet',
      body: 'Not computed for this run.',
      canCompute: true,
      showAlternatives: false,
    });
    for (const state of ['unavailable', 'unsupported', 'missing'] as const) {
      const copy = shapEmptyCopy({ state, message: '' });
      expect(copy?.canCompute).toBe(false);
      expect(copy?.showAlternatives).toBe(true);
      expect(copy?.body.length).toBeGreaterThan(0);
    }
  });

  it('does not tell the user to turn on a SHAP switch when the fit is missing', () => {
    // The fit is saved whether or not SHAP was requested, so a missing fit is
    // never fixed by a SHAP toggle.
    const fallback = shapEmptyCopy({ state: 'missing', message: '' });
    expect(fallback?.body).not.toMatch(/SHAP turned on/);
    expect(fallback?.body).toMatch(/did not keep the fitted model/);
    const saveFailure =
      'The fitted dynamic_reg model could not be saved when the run finished (PicklingError), so it cannot be used after the run. SHAP values cannot be computed for it.';
    expect(shapEmptyCopy({ state: 'missing', message: saveFailure })?.body).toBe(saveFailure);
  });

  it('does not repeat the title in the body, and keeps the administrator text apart', () => {
    const copy = shapEmptyCopy({
      state: 'unavailable',
      message: 'SHAP is not available on this server. Use Relationships or the Importance view instead.',
      admin_detail: 'pip install shap==0.48.0',
    });
    expect(copy?.title).toBe('SHAP is not available on this server');
    expect(copy?.body).toBe('Use Relationships or the Importance view instead.');
    expect(copy?.body).not.toMatch(/pip/);
    expect(copy?.adminDetail).toBe('pip install shap==0.48.0');
  });
});

describe('shapComputeErrorText', () => {
  const failure = (status: number, message: string) => Object.assign(new Error(message), { status });

  it("passes on the server's plain refusal", () => {
    expect(shapComputeErrorText(failure(422, 'SHAP cannot explain this kind of model.'))).toBe(
      'SHAP cannot explain this kind of model.',
    );
    expect(shapComputeErrorText(failure(503, 'SHAP is not available on this server.'))).toBe(
      'SHAP is not available on this server.',
    );
  });

  it('uses its own words for a time-out or a server that did not answer', () => {
    expect(shapComputeErrorText(failure(504, 'Gateway Timeout'))).toMatch(/taking longer/);
    expect(shapComputeErrorText(failure(500, 'Traceback (most recent call last)'))).toBe(
      'SHAP values could not be computed. Check that the server is running, then try again.',
    );
    expect(shapComputeErrorText(new TypeError('Failed to fetch'))).not.toMatch(/fetch/);
  });
});
