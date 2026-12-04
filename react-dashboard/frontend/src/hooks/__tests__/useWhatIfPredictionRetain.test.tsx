/**
 * What-If values survive leaving the tab: the hook unmounts with the tab, so
 * the values that differ from the baseline are kept per run, model and group
 * and laid back over the baseline when the hook mounts again.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';

vi.mock('../../api/whatif', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../api/whatif')>();
  return { ...actual, getFeatureMetadata: vi.fn(), whatIfPredict: vi.fn() };
});

import { useWhatIfPrediction } from '../useWhatIfPrediction';
import { getFeatureMetadata, whatIfPredict } from '../../api/whatif';
import { resetScenarioSessions } from '../../store/scenarioSessionStore';

const META = {
  features: [
    { name: 'brent', type: 'numeric' as const, min: 30, max: 130, mean: 75, percentiles: { p25: 60, p50: 75.12, p75: 90 } },
    { name: 'wti', type: 'numeric' as const, min: 20, max: 120, mean: 65, percentiles: { p25: 50, p50: 64.5, p75: 80 } },
  ],
  outcome: 'refinery_kbd',
  date_column: null,
  model_id: 'lm',
};
const PRED = {
  prediction: 500,
  prediction_lower: null,
  prediction_upper: null,
  baseline_prediction: 520,
  delta: -20,
  features_used: {},
  model_id: 'lm',
};

function mount(options: Partial<Parameters<typeof useWhatIfPrediction>[0]> = {}) {
  return renderHook(() =>
    useWhatIfPrediction({ workflowId: 'job-1', modelId: 'lm', retain: true, ...options }),
  );
}

describe('useWhatIfPrediction retains changed values', () => {
  beforeEach(() => {
    vi.mocked(getFeatureMetadata).mockReset();
    vi.mocked(whatIfPredict).mockReset();
    vi.mocked(getFeatureMetadata).mockResolvedValue(META);
    vi.mocked(whatIfPredict).mockResolvedValue(PRED);
    resetScenarioSessions();
  });

  it('restores a changed value after the tab was left', async () => {
    const first = mount();
    await waitFor(() => expect(first.result.current.featureValues.brent).toBe(75.12));
    act(() => first.result.current.setFeature('brent', 80.27));
    expect(first.result.current.changedFeatures.has('brent')).toBe(true);
    first.unmount();

    const second = mount();
    await waitFor(() => expect(second.result.current.featureValues.brent).toBe(80.27));
    expect(second.result.current.featureValues.wti).toBe(64.5);
    expect([...second.result.current.changedFeatures]).toEqual(['brent']);
    // The restored values are what gets scored.
    await waitFor(() =>
      expect(vi.mocked(whatIfPredict).mock.calls.at(-1)?.[0].features).toEqual({
        brent: 80.27,
        wti: 64.5,
      }),
    );
  });

  it('forgets a value that was reset', async () => {
    const first = mount();
    await waitFor(() => expect(first.result.current.featureValues.brent).toBe(75.12));
    act(() => first.result.current.setFeature('brent', 80.27));
    act(() => first.result.current.setFeature('wti', 70));
    act(() => first.result.current.resetFeature('brent'));
    first.unmount();

    const second = mount();
    await waitFor(() => expect(second.result.current.featureValues.wti).toBe(70));
    expect(second.result.current.featureValues.brent).toBe(75.12);

    act(() => second.result.current.resetFeatures());
    second.unmount();
    const third = mount();
    await waitFor(() => expect(third.result.current.featureValues.wti).toBe(64.5));
    expect(third.result.current.changedFeatures.size).toBe(0);
  });

  it('keeps one model\'s values away from another model and group', async () => {
    const first = mount();
    await waitFor(() => expect(first.result.current.featureValues.brent).toBe(75.12));
    act(() => first.result.current.setFeature('brent', 80.27));
    first.unmount();

    const other = mount({ modelId: 'tree' });
    await waitFor(() => expect(other.result.current.featureValues.brent).toBe(75.12));
    other.unmount();
    const grouped = mount({ groupVal: 'Italy' });
    await waitFor(() => expect(grouped.result.current.featureValues.brent).toBe(75.12));
  });

  it('keeps nothing unless asked to', async () => {
    const first = mount({ retain: false });
    await waitFor(() => expect(first.result.current.featureValues.brent).toBe(75.12));
    act(() => first.result.current.setFeature('brent', 80.27));
    first.unmount();

    const second = mount({ retain: false });
    await waitFor(() => expect(second.result.current.featureValues.brent).toBe(75.12));
  });
});
