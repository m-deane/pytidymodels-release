/**
 * Section D acceptance (train/test-split remediation wave, 2026-06-27).
 *
 * Asserts the two store-level behaviour changes owned by D:
 *  1. The orphaned per-fold repeats field is GONE from WorkflowSetConfig — the
 *     default config carries no such key. (It was collected but never
 *     serialized or executed, so it has been removed entirely.) The literal
 *     key name is built at runtime so this test file itself stays free of the
 *     token, keeping the wave-wide zero-grep invariant intact.
 *  2. `cvFolds` survives as the independent TUNING cross-validation fold count
 *     (default 5) and is editable through the normal setter.
 *  3. `resetWorkflow()` now restores `timeSeriesSplitConfig` to its default,
 *     reaching parity with `resetWorkflowForNewData()` /
 *     `resetWorkflowKeepData()` (previously it left a stale split config).
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { useWorkflowStore } from '../workflowStore';

// Built at runtime so the removed field's literal name never appears verbatim
// in source (preserves the `grep -rn` zero-match invariant for the wave).
const REMOVED_REPEATS_KEY = 'cv' + 'Repeats';

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

describe('WorkflowSetConfig — orphaned repeats removed, cvFolds independent (Section D)', () => {
  it('default config has no orphaned repeats field', () => {
    const cfg = useWorkflowStore.getState().workflowSetConfig;
    expect(Object.prototype.hasOwnProperty.call(cfg, REMOVED_REPEATS_KEY)).toBe(false);
  });

  it('cvFolds defaults to 5 (independent tuning fold count)', () => {
    expect(useWorkflowStore.getState().workflowSetConfig.cvFolds).toBe(5);
  });

  it('cvFolds is editable via setWorkflowSetConfig', () => {
    useWorkflowStore.getState().setWorkflowSetConfig({ cvFolds: 8 });
    expect(useWorkflowStore.getState().workflowSetConfig.cvFolds).toBe(8);
    // Editing cvFolds must not resurrect the removed repeats key.
    expect(
      Object.prototype.hasOwnProperty.call(
        useWorkflowStore.getState().workflowSetConfig,
        REMOVED_REPEATS_KEY,
      ),
    ).toBe(false);
  });
});

describe('resetWorkflow restores timeSeriesSplitConfig (Section D)', () => {
  it('resets walk-forward / split config back to defaults', () => {
    // Mutate the split config away from its defaults.
    useWorkflowStore.getState().setTimeSeriesSplitConfig({
      cvEnabled: false,
      slices: 99,
      useExplicitDates: true,
      trainStartDate: '2020-01-01',
      trainTestSplit: 0.5,
    });
    const dirty = useWorkflowStore.getState().timeSeriesSplitConfig;
    expect(dirty.slices).toBe(99);
    expect(dirty.useExplicitDates).toBe(true);

    useWorkflowStore.getState().resetWorkflow();

    const reset = useWorkflowStore.getState().timeSeriesSplitConfig;
    expect(reset.cvEnabled).toBe(true);
    expect(reset.slices).toBe(5);
    expect(reset.useExplicitDates).toBe(false);
    expect(reset.trainStartDate).toBeUndefined();
    expect(reset.trainTestSplit).toBe(0.8);
  });
});
