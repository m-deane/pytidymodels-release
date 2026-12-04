/**
 * Regression test: a failed baseline prediction must surface as a distinct
 * `baselineError` state, not be indistinguishable from a genuine delta === 0
 * "no change" result.
 *
 * Fail-before: the hook only ever set `delta`/`baseline` from the response
 * and unconditionally cleared `error`, so a backend response with
 * `baseline_prediction: null, delta: null` (baseline computation failed even
 * though the primary prediction succeeded) rendered identically to the user
 * simply not having touched any sliders yet.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';

vi.mock('../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../api/whatif')>();
  return {
    ...actual,
    getFeatureMetadata: vi.fn(),
    whatIfPredict: vi.fn(),
  };
});

import { useWhatIfPrediction } from '../useWhatIfPrediction';
import { getFeatureMetadata, whatIfPredict } from '../../api/whatif';

const META = {
  features: [
    {
      name: 'x1',
      type: 'numeric' as const,
      min: 0,
      max: 10,
      mean: 5,
      percentiles: { p25: 2, p50: 5, p75: 8 },
    },
  ],
  outcome: 'sales',
  date_column: null,
  model_id: 'wf | linear_reg',
};

describe('useWhatIfPrediction — baseline_error surfacing', () => {
  beforeEach(() => {
    vi.mocked(getFeatureMetadata).mockReset();
    vi.mocked(whatIfPredict).mockReset();
  });

  it('exposes baselineError and nulls delta/baseline when the backend reports a baseline failure', async () => {
    vi.mocked(getFeatureMetadata).mockResolvedValue(META);
    vi.mocked(whatIfPredict).mockResolvedValue({
      prediction: 42,
      prediction_lower: null,
      prediction_upper: null,
      baseline_prediction: null,
      delta: null,
      baseline_error: "Baseline failed: domain check on 'x1_boxcox'",
      features_used: {},
      model_id: 'wf | linear_reg',
    });

    const { result } = renderHook(() =>
      useWhatIfPrediction({ workflowId: 'job-1', modelId: 'wf | linear_reg' }),
    );

    await waitFor(() => expect(whatIfPredict).toHaveBeenCalled());
    await waitFor(() => expect(result.current.prediction).toBe(42));

    // The primary prediction succeeded and must not be swallowed.
    expect(result.current.prediction).toBe(42);
    // Baseline/delta stay null (as before)...
    expect(result.current.baseline).toBeNull();
    expect(result.current.delta).toBeNull();
    // ...but the failure is no longer silent: baselineError distinguishes
    // this from a genuine zero-impact result.
    expect(result.current.baselineError).toBe("Baseline failed: domain check on 'x1_boxcox'");
    // No top-level `error` is raised — the request as a whole succeeded.
    expect(result.current.error).toBeNull();
  });

  it('keeps baselineError null when baseline succeeds (delta genuinely computed)', async () => {
    vi.mocked(getFeatureMetadata).mockResolvedValue(META);
    vi.mocked(whatIfPredict).mockResolvedValue({
      prediction: 42,
      prediction_lower: null,
      prediction_upper: null,
      baseline_prediction: 42,
      delta: 0,
      baseline_error: null,
      features_used: {},
      model_id: 'wf | linear_reg',
    });

    const { result } = renderHook(() =>
      useWhatIfPrediction({ workflowId: 'job-1', modelId: 'wf | linear_reg' }),
    );

    await waitFor(() => expect(whatIfPredict).toHaveBeenCalled());
    await waitFor(() => expect(result.current.delta).toBe(0));

    expect(result.current.baselineError).toBeNull();
    expect(result.current.delta).toBe(0);
  });
});
