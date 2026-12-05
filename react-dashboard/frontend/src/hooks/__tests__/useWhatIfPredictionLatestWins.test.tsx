/**
 * Regression test: the first prediction (default values) can answer after the
 * prediction for a value the user typed. The late, older answer must not
 * overwrite the newer one, or the panel reads "No change" for a moved input.
 *
 * Fail-before: the hook created an AbortController but never passed its signal
 * to the request, so every response set state in arrival order.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';

vi.mock('../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../api/whatif')>();
  return { ...actual, getFeatureMetadata: vi.fn(), whatIfPredict: vi.fn() };
});

import { useWhatIfPrediction } from '../useWhatIfPrediction';
import { getFeatureMetadata, whatIfPredict, type WhatIfPredictResponse } from '../../api/whatif';

const META = {
  features: [{ name: 'x1', type: 'numeric' as const, min: 0, max: 10, mean: 5, percentiles: { p25: 2, p50: 5, p75: 8 } }],
  outcome: 'sales',
  date_column: null,
  model_id: 'wf | linear_reg',
};

function response(prediction: number, baseline: number): WhatIfPredictResponse {
  return {
    prediction,
    prediction_lower: null,
    prediction_upper: null,
    baseline_prediction: baseline,
    delta: prediction - baseline,
    baseline_error: null,
    features_used: {},
    model_id: 'wf | linear_reg',
  };
}

describe('useWhatIfPrediction: the latest request wins', () => {
  beforeEach(() => {
    vi.mocked(getFeatureMetadata).mockReset();
    vi.mocked(whatIfPredict).mockReset();
  });

  it('keeps the typed value prediction when the defaults prediction answers last', async () => {
    vi.mocked(getFeatureMetadata).mockResolvedValue(META);
    let answerFirst: (r: WhatIfPredictResponse) => void = () => undefined;
    vi.mocked(whatIfPredict)
      .mockImplementationOnce(() => new Promise((resolve) => { answerFirst = resolve; }))
      .mockResolvedValue(response(9, 5));

    const { result } = renderHook(() =>
      useWhatIfPrediction({ workflowId: 'job-1', modelId: 'wf | linear_reg', debounceMs: 0 }),
    );
    await waitFor(() => expect(whatIfPredict).toHaveBeenCalledTimes(1));

    act(() => result.current.setFeature('x1', 9));
    await waitFor(() => expect(result.current.delta).toBe(4));

    // The defaults request answers only now, with no change.
    await act(async () => answerFirst(response(5, 5)));

    expect(result.current.prediction).toBe(9);
    expect(result.current.delta).toBe(4);
    expect(result.current.isLoadingPrediction).toBe(false);
  });
});
