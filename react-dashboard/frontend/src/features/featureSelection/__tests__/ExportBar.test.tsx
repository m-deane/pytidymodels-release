import { describe, it, expect, afterEach, beforeEach } from 'vitest';
import { act, render, screen, cleanup, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { RunFeatureSelectionResponse } from '../../../api/featureSelection';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { ExportBar } from '../ExportBar';
import { useWorkflowStore } from '../../../store/workflowStore';

const RUN: RunFeatureSelectionResponse = {
  file_id: 'f1',
  outcome: 'y',
  n_rows_used: 10,
  candidate_columns: ['x1'],
  results: [],
  warnings: [],
} as unknown as RunFeatureSelectionResponse;

afterEach(() => {
  cleanup();
  useFeatureSelectionStore.getState().resetAll();
});

describe('ExportBar', () => {
  it('disables Download CSV when there is no run result', () => {
    useFeatureSelectionStore.setState({ runResult: null });
    render(<ExportBar />);
    expect(screen.getByTestId('fs-export-csv')).toBeDisabled();
  });

  it('enables Download CSV once a run result exists', () => {
    useFeatureSelectionStore.setState({ runResult: RUN });
    render(<ExportBar />);
    expect(screen.getByTestId('fs-export-csv')).toBeEnabled();
  });
});

/** Three voting methods: a kept by 3, b by 2, c by 1. */
const VOTED = {
  file_id: 'f1',
  outcome: 'y',
  n_rows_used: 100,
  candidate_columns: ['a', 'b', 'c'],
  results: [
    { step: 'm1', status: 'ok', error: null, kept: ['a', 'b', 'c'], dropped: [], scores: {}, score_label: null, elapsed_seconds: 1, warnings: [], code: '' },
    { step: 'm2', status: 'ok', error: null, kept: ['a', 'b'], dropped: ['c'], scores: {}, score_label: null, elapsed_seconds: 1, warnings: [], code: '' },
    { step: 'm3', status: 'ok', error: null, kept: ['a'], dropped: ['b', 'c'], scores: {}, score_label: null, elapsed_seconds: 1, warnings: [], code: '' },
  ],
  consensus: [
    { column: 'a', n_kept: 3, n_methods: 3, kept_by: ['m1', 'm2', 'm3'] },
    { column: 'b', n_kept: 2, n_methods: 3, kept_by: ['m1', 'm2'] },
    { column: 'c', n_kept: 1, n_methods: 3, kept_by: ['m1'] },
  ],
  warnings: [],
} as unknown as RunFeatureSelectionResponse;

describe('ExportBar Apply', () => {
  const initialWorkflow = useWorkflowStore.getState();
  const HAND_WRITTEN = 'y ~ a + I(b**2)';

  beforeEach(() => {
    useWorkflowStore.setState({
      dataConfig: { ...initialWorkflow.dataConfig, selectedFileId: 'f1', outcomeColumn: 'y', columnRoles: [] },
      recipes: [{ id: 'r1', name: 'R', formula: HAND_WRITTEN, steps: [] }],
    } as never);
    useFeatureSelectionStore.setState({ fileId: 'f1', outcome: 'y' });
    useFeatureSelectionStore.getState().finishRun(VOTED);
  });

  afterEach(() => {
    cleanup();
    useWorkflowStore.setState(initialWorkflow, true);
  });

  const formula = () => useWorkflowStore.getState().recipes[0].formula;

  it('states the count and the rule on the button, a majority by default', () => {
    render(<ExportBar />);
    expect(screen.getByTestId('fs-apply')).toHaveTextContent('Apply 2 columns (kept by at least 2 of 3 methods)');
    act(() => useFeatureSelectionStore.getState().setMinVotes(1));
    expect(screen.getByTestId('fs-apply')).toHaveTextContent('Apply 3 columns (kept by at least 1 of 3 methods)');
  });

  it('shows the formula now and after, and writes nothing until confirmed', () => {
    render(<ExportBar />);
    fireEvent.click(screen.getByTestId('fs-apply'));
    expect(screen.getByTestId('fs-apply-old-formula')).toHaveTextContent(HAND_WRITTEN);
    expect(screen.getByTestId('fs-apply-new-formula')).toHaveTextContent('y ~ a + b');
    expect(formula()).toBe(HAND_WRITTEN);

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByTestId('fs-apply-confirm')).not.toBeInTheDocument();
    expect(formula()).toBe(HAND_WRITTEN);

    fireEvent.click(screen.getByTestId('fs-apply'));
    fireEvent.click(screen.getByTestId('fs-apply-confirm-button'));
    expect(formula()).toBe('y ~ a + b');
    expect(screen.getByRole('status')).toHaveTextContent(
      'Applied 2 columns kept by at least 2 of 3 methods to the first recipe.',
    );
  });

  it('Undo puts the replaced formula back', () => {
    render(<ExportBar />);
    expect(screen.queryByTestId('fs-apply-undo')).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId('fs-apply'));
    fireEvent.click(screen.getByTestId('fs-apply-confirm-button'));
    fireEvent.click(screen.getByTestId('fs-apply-undo'));
    expect(formula()).toBe(HAND_WRITTEN);
    expect(screen.getByRole('status')).toHaveTextContent('Restored the previous formula');
    expect(screen.queryByTestId('fs-apply-undo')).not.toBeInTheDocument();
  });

  it('Undo leaves a formula edited after Apply as it is', () => {
    render(<ExportBar />);
    fireEvent.click(screen.getByTestId('fs-apply'));
    fireEvent.click(screen.getByTestId('fs-apply-confirm-button'));
    act(() => useWorkflowStore.getState().updateRecipe('r1', { formula: 'y ~ c' }));
    fireEvent.click(screen.getByTestId('fs-apply-undo'));
    expect(formula()).toBe('y ~ c');
    expect(screen.getByRole('status')).toHaveTextContent('was edited after Apply');
  });

  it('will not replace a formula with itself', () => {
    act(() => useWorkflowStore.getState().updateRecipe('r1', { formula: 'y ~ a + b' }));
    render(<ExportBar />);
    fireEvent.click(screen.getByTestId('fs-apply'));
    expect(screen.getByText('The first recipe already has this formula.')).toBeInTheDocument();
    expect(screen.getByTestId('fs-apply-confirm-button')).toBeDisabled();
  });
});
