/**
 * E5 regression: the What-If predict request must carry the selected group_val
 * for nested / grouped fits.
 *
 * Fail-before: `whatIfPredict` was called without `group_val`, so a nested fit
 * always scored against the default group even after the user picked another
 * one in the group selector (the group was only forwarded on the metadata call).
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';

// Mock the whatif API — the hook drives getFeatureMetadata + whatIfPredict.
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

const PRED = {
  prediction: 42,
  prediction_lower: 40,
  prediction_upper: 44,
  baseline_prediction: 41,
  delta: 1,
  features_used: {},
  model_id: 'wf | linear_reg',
};

describe('useWhatIfPrediction — group_val forwarding (E5)', () => {
  beforeEach(() => {
    vi.mocked(getFeatureMetadata).mockReset();
    vi.mocked(whatIfPredict).mockReset();
  });

  it('sends the selected group_val on the predict request', async () => {
    vi.mocked(getFeatureMetadata).mockResolvedValue(META);
    vi.mocked(whatIfPredict).mockResolvedValue(PRED);

    renderHook(() =>
      useWhatIfPrediction({ workflowId: 'job-1', modelId: 'wf | linear_reg', groupVal: 'Italy' }),
    );

    await waitFor(() => expect(whatIfPredict).toHaveBeenCalled());
    // Metadata is fetched with the group too (pre-existing behaviour).
    expect(vi.mocked(getFeatureMetadata).mock.calls[0]).toEqual([
      'job-1',
      'wf | linear_reg',
      'Italy',
    ]);
    // The predict payload now carries the same group_val.
    expect(vi.mocked(whatIfPredict).mock.calls[0][0].group_val).toBe('Italy');
  });

  it('sends group_val: null when no group is selected', async () => {
    vi.mocked(getFeatureMetadata).mockResolvedValue({ ...META, model_id: 'm' });
    vi.mocked(whatIfPredict).mockResolvedValue({ ...PRED, model_id: 'm' });

    renderHook(() => useWhatIfPrediction({ workflowId: 'job-1' }));

    await waitFor(() => expect(whatIfPredict).toHaveBeenCalled());
    expect(vi.mocked(whatIfPredict).mock.calls[0][0].group_val).toBeNull();
  });
});
