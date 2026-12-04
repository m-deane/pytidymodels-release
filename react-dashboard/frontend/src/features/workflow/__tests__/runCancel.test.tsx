/**
 * E6 regression: the run-progress Cancel affordance.
 *
 * The Cancel button used to only flip local store state to 'cancelled' — it
 * never called the backend, so DELETE /workflow/cancel/{jobId} was never hit and
 * the run kept executing (eventually overwriting the cancelled state). This test
 * drives the real StickyRunBar: Start a run (executeWorkflow is stubbed to hand
 * back a job id and then hang so the run stays in flight), click Cancel, and
 * assert it (1) calls apiClient.cancelJob(jobId) and (2) transitions the UI to a
 * cancelled state.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { useWorkflowStore, type UploadedFile } from '../../../store/workflowStore';

const cancelJobMock = vi.fn().mockResolvedValue({ status: 'cancelled', job_id: 'job-xyz' });

vi.mock('../../../services/apiClient', () => ({
  apiClient: {
    cancelJob: (...args: unknown[]) => cancelJobMock(...args),
    // Permissive stubs so any idle child that grazes the client is harmless.
    resetAvailabilityCache: vi.fn(),
    isBackendAvailable: vi.fn().mockResolvedValue(true),
  },
  APIClient: class {},
}));

// executeWorkflow is stubbed to (a) hand the caller the backend job id via the
// onJobStart callback — the exact wiring E6 relies on — then (b) return a
// promise that never settles, so the run stays 'running' until Cancel fires.
vi.mock('../../../services/workflowExecutionService', () => ({
  WORKFLOW_CANCELLED_MESSAGE: 'Workflow was cancelled',
  executeWorkflow: vi.fn(
    (
      _config: unknown,
      _onProgress?: (p: number, s: string) => void,
      onJobStart?: (jobId: string) => void,
    ) => {
      onJobStart?.('job-xyz');
      return new Promise(() => {
        /* never resolves — the run stays in flight */
      });
    },
  ),
}));

import { StickyRunBar } from '../UnifiedWorkflowBuilder';

function seedValidConfig() {
  const file: UploadedFile = {
    id: 'file-1',
    name: 'sales.csv',
    size: 100,
    rows: 2,
    columns: 2,
    status: 'ready',
    uploadedAt: new Date(),
    parsedData: {
      columns: ['outcome', 'x1'],
      // Non-empty so validateWorkflowConfig treats the file as having data.
      data: [
        { outcome: 1, x1: 2 },
        { outcome: 3, x1: 4 },
      ],
      dtypes: { outcome: 'float64', x1: 'float64' },
      columnInfo: [
        { name: 'outcome', dtype: 'float64', nullCount: 0, uniqueCount: 2, sample: [1, 3] },
        { name: 'x1', dtype: 'float64', nullCount: 0, uniqueCount: 2, sample: [2, 4] },
      ],
      rowCount: 2,
      parseErrors: [],
    },
  };
  const store = useWorkflowStore.getState();
  store.resetWorkflow();
  store.addFile(file);
  // Defaults already provide one enabled linear_reg model + a `outcome ~ .`
  // recipe, so seeding data + outcome makes the config runnable.
  store.setDataConfig({ selectedFileId: 'file-1', outcomeColumn: 'outcome' });
  // The seeded file has no date column, and cvEnabled defaults to true (walk-
  // forward CV), which validateWorkflowConfig blocks without a parseable date
  // column ("Walk-forward validation needs a parseable date column…"). Turn CV
  // off so this test's config is a valid single split — the Cancel affordance
  // being exercised here is orthogonal to CV/split configuration.
  store.setTimeSeriesSplitConfig({ cvEnabled: false });
}

function renderBar() {
  return render(
    <MemoryRouter initialEntries={['/']}>
      <StickyRunBar />
    </MemoryRouter>,
  );
}

describe('E6: run-progress Cancel affordance', () => {
  beforeEach(() => {
    cancelJobMock.mockClear();
    Element.prototype.scrollIntoView = vi.fn();
    seedValidConfig();
  });

  afterEach(() => {
    cleanup();
    useWorkflowStore.getState().resetExecution();
  });

  it('clicking Cancel calls DELETE cancel with the job id and transitions to cancelled', async () => {
    renderBar();

    // Start the run — the seeded config is valid so the CTA is enabled.
    const start = screen.getByLabelText('Start workflow execution');
    expect(start).toBeEnabled();
    fireEvent.click(start);

    // The run is now in flight (status 'running'): the Cancel button appears.
    const cancel = await screen.findByLabelText('Cancel workflow execution');

    fireEvent.click(cancel);

    // (1) it hit the backend cancel route with the captured job id …
    await waitFor(() => expect(cancelJobMock).toHaveBeenCalledWith('job-xyz'));
    // … exactly once.
    expect(cancelJobMock).toHaveBeenCalledTimes(1);

    // (2) the UI transitioned to a cancelled state. Both the status label and
    // the terminal-state badge render the text "Cancelled", so assert on the
    // full set rather than a single findByText (which throws on >1 match).
    await waitFor(() =>
      expect(useWorkflowStore.getState().executionStatus.status).toBe('cancelled'),
    );
    await waitFor(() => expect(screen.getAllByText('Cancelled').length).toBeGreaterThan(0));
  });
});
