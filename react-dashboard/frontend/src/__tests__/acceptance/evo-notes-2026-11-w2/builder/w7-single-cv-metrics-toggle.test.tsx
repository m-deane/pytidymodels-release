/**
 * W7: one "Include CV metrics" control on the Build page.
 *
 * Today two checkboxes write the same setting: "Include CV metrics in results"
 * in the Split & cross-validation panel (shown only while walk-forward
 * validation is on) and "Include CV metrics" in the Execute section's
 * WorkflowSet panel. The Split one has no effect where it is shown: a
 * walk-forward run already collects fold metrics. Done when the Split panel no
 * longer carries it and the WorkflowSet panel keeps the single control.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, render, screen } from '@testing-library/react';
import { TrainTestSplitPanel } from '../../../../components/workflow/TrainTestSplitPanel';
import { WorkflowSetConfiguration } from '../../../../features/workflow/builder/WorkflowSetConfiguration';
import { useWorkflowStore } from '../../../../store/workflowStore';
import { seedPreemStore } from './preemStore';

beforeEach(() => {
  // The split panel asks the backend for a fold preview; none runs under jsdom.
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => ({}) }));
  seedPreemStore();
  useWorkflowStore.getState().setTimeSeriesSplitConfig({ cvEnabled: true, slices: 5 });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('Include CV metrics', () => {
  it('is not offered in the Split panel while walk-forward validation is on', () => {
    render(<TrainTestSplitPanel />);
    // Walk-forward mode is on, so the panel shows its fold controls.
    expect(screen.getByText('Number of Slices')).toBeInTheDocument();
    expect(screen.queryByRole('checkbox', { name: /include cv metrics/i })).toBeNull();
    expect(screen.queryByText(/include cv metrics/i)).toBeNull();
  });

  it('stays as the one control in the WorkflowSet panel', () => {
    render(<WorkflowSetConfiguration />);
    expect(screen.getAllByRole('checkbox', { name: /include cv metrics/i })).toHaveLength(1);
  });
});
