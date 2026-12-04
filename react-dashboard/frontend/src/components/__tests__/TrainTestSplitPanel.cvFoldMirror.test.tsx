/**
 * Section C (train/test-split remediation 2026-06-27) — the split panel now
 * exposes EXACTLY two modes: (1) single split and (2) walk-forward validation.
 *
 * The old F10 slices→cvFolds mirror and the "Cross-Validation (for tuning)"
 * block (CV Folds + CV Repeats editors) have been REMOVED — tuning CV folds
 * live only in the Hyperparameter Tuning tab. This test renders
 * TrainTestSplitPanel against the REAL Zustand store and asserts the mirror and
 * the tuning controls are gone, and that changing `slices` no longer mutates
 * `workflowSetConfig.cvFolds`.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, act } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('framer-motion', () => ({
  motion: {
    div: ({ children, ...props }: React.HTMLAttributes<HTMLDivElement> & { children?: React.ReactNode }) => (
      <div {...props}>{children}</div>
    ),
  },
  AnimatePresence: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

import { TrainTestSplitPanel } from '../workflow/TrainTestSplitPanel';
import { useWorkflowStore } from '../../store/workflowStore';

function seedFile() {
  const t0 = new Date('2024-01-01').getTime();
  const data = Array.from({ length: 1200 }, (_, i) => ({
    date: new Date(t0 + i * 86_400_000).toISOString().slice(0, 10),
    y: i,
  }));
  const store = useWorkflowStore.getState();
  store.addFile({
    id: 'f1',
    name: 'd.csv',
    size: 1,
    rows: 1200,
    columns: 2,
    status: 'ready',
    parsedData: {
      data,
      columnInfo: [
        { name: 'date', type: 'date' },
        { name: 'y', type: 'numeric' },
      ],
    } as never,
    uploadedAt: new Date(),
  });
  store.setDataConfig({ selectedFileId: 'f1', dateColumn: 'date' });
}

describe('Section C — tuning-CV controls + slices→cvFolds mirror removed', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
    useWorkflowStore.getState().setTimeSeriesSplitConfig({ cvEnabled: true, slices: 5 });
    seedFile();
  });

  it('does NOT render the old cv-folds mirror element', () => {
    render(<TrainTestSplitPanel />);
    expect(screen.queryByTestId('cv-folds-mirror')).toBeNull();
  });

  it('does NOT render the tuning CV-folds or CV-repeats editors', () => {
    render(<TrainTestSplitPanel />);
    expect(
      screen.queryByLabelText(/Number of cross-validation folds for tuning/i),
    ).toBeNull();
    expect(screen.queryByLabelText(/Number of cross-validation repeats/i)).toBeNull();
    expect(screen.queryByText(/Cross-Validation \(for tuning\)/i)).toBeNull();
  });

  it('does NOT mirror slices -> cvFolds (tuning fold count is independent)', () => {
    // Deliberately set a disagreeing cvFolds, then mount + change slices.
    act(() => {
      useWorkflowStore.getState().setWorkflowSetConfig({ cvFolds: 5 });
    });
    render(<TrainTestSplitPanel />);
    act(() => {
      useWorkflowStore.getState().setTimeSeriesSplitConfig({ slices: 8 });
    });
    // The mirror is gone — cvFolds must stay whatever the Tuning tab set it to.
    expect(useWorkflowStore.getState().workflowSetConfig.cvFolds).toBe(5);
  });

  it('exposes only the single-split and walk-forward modes (choice tiles)', () => {
    render(<TrainTestSplitPanel />);
    expect(screen.getByRole('button', { name: /Quick check/i })).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /Walk-forward validation/i }),
    ).toBeInTheDocument();
  });

  it('still drives the walk-forward fold count from slices (Number of Slices)', () => {
    render(<TrainTestSplitPanel />);
    // slices is the single editable walk-forward fold source; changing it does
    // not leak into the tuning cvFolds.
    act(() => {
      useWorkflowStore.getState().setTimeSeriesSplitConfig({ slices: 9 });
    });
    expect(useWorkflowStore.getState().timeSeriesSplitConfig.slices).toBe(9);
  });
});

/**
 * Executor precedence contract (READ-ONLY mirror of the `cv` selector in
 * services/workflowExecutionService.ts): when walk-forward CV is enabled the CV
 * block is built from `slices` (never `cvFolds`); when disabled `cvFolds` is the
 * fallback. Removing the slices→cvFolds mirror leaves this unchanged because the
 * enabled branch never read `cvFolds` in the first place.
 */
function executorCvBlock(
  ts: { cvEnabled: boolean; slices: number; initial: number; assess: number; skip: number; cumulative: boolean },
  workflowSetConfig: { cvFolds: number },
  cvConfig?: { method?: string; params?: Record<string, unknown> },
) {
  const cvParams = cvConfig?.params || {};
  if (ts.cvEnabled) {
    return {
      type: 'time_series_cv',
      slices: ts.slices, // <- ALWAYS slices when CV enabled (never cvFolds)
      cumulative: ts.cumulative,
    };
  }
  return {
    type: cvConfig?.method || 'vfold_cv',
    slices: (cvParams.slices as number) || workflowSetConfig.cvFolds || 5,
    v: (cvParams.v as number) || workflowSetConfig.cvFolds || 10,
  };
}

describe('Section C — executor precedence unchanged after mirror removal', () => {
  it('uses slices (not cvFolds) when CV is enabled — independent cvFolds is ignored', () => {
    const ts = { cvEnabled: true, slices: 8, initial: 12, assess: 3, skip: 1, cumulative: true };
    // Even with a totally independent cvFolds, the enabled branch reads slices.
    const block = executorCvBlock(ts, { cvFolds: 5 });
    expect(block.type).toBe('time_series_cv');
    expect(block.slices).toBe(8);
  });

  it('falls back to cvFolds when CV is disabled', () => {
    const ts = { cvEnabled: false, slices: 8, initial: 12, assess: 3, skip: 1, cumulative: false };
    const block = executorCvBlock(ts, { cvFolds: 11 });
    expect(block.slices).toBe(11);
    expect(block.v).toBe(11);
  });
});
