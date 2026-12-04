/**
 * A run in which one workflow failed must not end as a clean "Completed".
 *
 * The real StickyRunBar, run hook, stores and Header run here. Only the
 * network call is replaced: executeWorkflow resolves with a result that holds
 * one trained model and one failed workflow, as the backend returns it.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent, waitFor, cleanup, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { useWorkflowStore, type UploadedFile } from '../../../store/workflowStore';
import { useToastStore } from '../../../components/ui/toastStore';

const NO_DATE =
  'No datetime column found in data or original_training_data. Please specify date_col explicitly. Available columns in data: [x1, outcome]';

const runResult = vi.hoisted(() => ({ workflowErrors: [] as Array<Record<string, string>> }));

vi.mock('../../../services/apiClient', () => ({
  apiClient: {
    cancelJob: vi.fn(),
    resetAvailabilityCache: vi.fn(),
    isBackendAvailable: vi.fn().mockResolvedValue(true),
  },
  APIClient: class {},
}));

vi.mock('../../../services/workflowExecutionService', () => ({
  WORKFLOW_CANCELLED_MESSAGE: 'Workflow was cancelled',
  executeWorkflow: vi.fn(async () => ({
    id: 'job-1',
    jobId: 'job-1',
    name: 'run',
    timestamp: new Date(),
    outputs: [],
    coefficients: [],
    stats: [],
    modelStats: [{ model: 'linear_reg', wflow_id: 'formula_1_linear_reg', test_rmse: 1.5 }],
    workflowErrors: runResult.workflowErrors,
  })),
}));

import { StickyRunBar } from '../UnifiedWorkflowBuilder';
import { Header } from '../../../components/layout/Header';

function seedTwoModels() {
  const file: UploadedFile = {
    id: 'file-1',
    name: 'sales.csv',
    size: 100,
    rows: 2,
    columns: 3,
    status: 'ready',
    uploadedAt: new Date(),
    parsedData: {
      // The file has a date-typed column with no date role, so the run is
      // allowed to start: a file with no date column at all is now stopped
      // before the run (dateRequiredModelBlocksRun.test.tsx).
      columns: ['when', 'outcome', 'x1'],
      data: [
        { when: '2024-01-01', outcome: 1, x1: 2 },
        { when: '2024-02-01', outcome: 3, x1: 4 },
      ],
      dtypes: { when: 'datetime64[ns]', outcome: 'float64', x1: 'float64' },
      columnInfo: [
        { name: 'when', dtype: 'datetime64[ns]', nullCount: 0, uniqueCount: 2, sample: ['2024-01-01'] },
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
  store.setDataConfig({ selectedFileId: 'file-1', outcomeColumn: 'outcome' });
  store.setTimeSeriesSplitConfig({ cvEnabled: false });
  store.addModel({
    id: 'model-arima',
    name: 'ARIMA',
    type: 'arima_reg',
    engine: 'statsmodels',
    params: [],
    enabled: true,
  });
}

async function runToEnd() {
  render(
    <MemoryRouter initialEntries={['/']}>
      <StickyRunBar />
    </MemoryRouter>,
  );
  fireEvent.click(screen.getByLabelText('Start workflow execution'));
  await waitFor(() =>
    expect(useWorkflowStore.getState().executionStatus.status).toBe('completed'),
  );
}

describe('run that ends with a failed workflow', () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    Object.defineProperty(window, 'matchMedia', {
      writable: true,
      value: (query: string) => ({
        matches: false,
        media: query,
        onchange: null,
        addListener: () => undefined,
        removeListener: () => undefined,
        addEventListener: () => undefined,
        removeEventListener: () => undefined,
        dispatchEvent: () => false,
      }),
    });
    useToastStore.getState().clearToasts();
    seedTwoModels();
  });

  afterEach(() => {
    cleanup();
    useWorkflowStore.getState().resetExecution();
  });

  it('ends amber, names the model and the reason, and keeps the toast', async () => {
    runResult.workflowErrors = [{ wflow_id: 'formula_1_arima_reg', error: NO_DATE }];
    await runToEnd();

    expect(screen.getAllByText('Completed with 1 failure').length).toBe(2);
    expect(screen.queryByText('Completed')).toBeNull();
    const list = within(screen.getByTestId('run-failures'));
    expect(list.getByText(/^ARIMA: It needs a date column/)).toBeInTheDocument();
    expect(screen.getByTestId('run-failures')).not.toHaveTextContent('formula_1_arima_reg');

    // The pre-run compatibility note is a warning toast too; this is the end-of-run one.
    const warning = useToastStore
      .getState()
      .toasts.find((t) => t.type === 'warning' && t.title === '1 model trained');
    expect(warning).toBeDefined();
    expect(warning?.message).toContain('ARIMA: It needs a date column');
    expect(warning?.message).not.toContain('formula_1_arima_reg');
    expect(warning?.duration).toBe(0);

    render(<Header />);
    expect(
      await screen.findByRole('button', { name: 'Workflow done with 1 failure. Open run detail' }),
    ).toHaveTextContent('Done with 1 failure');
    expect(screen.getByTestId('header-run-done')).toHaveTextContent('Done with 1 failure');
  });

  it('stays a plain Completed when nothing failed', async () => {
    runResult.workflowErrors = [];
    await runToEnd();

    expect(screen.getAllByText('Completed').length).toBe(2);
    expect(screen.queryByTestId('run-failures')).toBeNull();
    const toasts = useToastStore.getState().toasts;
    expect(toasts.some((t) => t.type === 'warning' && /trained/.test(t.title))).toBe(false);
    expect(toasts.find((t) => t.type === 'success')?.message).toContain('1 model trained successfully');

    render(<Header />);
    expect(
      await screen.findByRole('button', { name: 'Workflow done. Open run detail' }),
    ).toHaveTextContent('Done');
    expect(screen.getByTestId('header-run-done')).toHaveTextContent(/^\s*Done$/);
  });
});
