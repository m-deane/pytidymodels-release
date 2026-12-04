/**
 * Example Datasets card when the server's listing cannot be read, and the
 * "Preview data" button in the Column Role Assignment header.
 *
 * The listing itself is not stubbed here: the path where the server answers is
 * covered against the real backend by e2e/example-dataset-roles.spec.ts.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { DataUploadSection } from '../DataUploadSection';
import { useWorkflowStore } from '../../../store/workflowStore';
import { SAMPLE_DATASETS } from '../../../utils/csvParser';

vi.mock('../../../api/datasets', () => ({
  listSavedDatasets: vi.fn(async () => []),
  loadSavedDataset: vi.fn(),
  deleteSavedDataset: vi.fn(),
  saveDataset: vi.fn(),
  deriveDataset: vi.fn(),
}));

describe('Example Datasets without a reachable listing', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('shows the built-in list when the request fails', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new TypeError('network unreachable');
    }));
    render(<DataUploadSection />);

    expect(await screen.findByText('Example Datasets')).toBeInTheDocument();
    expect(screen.getByText('air_passengers.csv')).toBeInTheDocument();
    expect(screen.getByText(`${SAMPLE_DATASETS.length} available`)).toBeInTheDocument();
    expect(screen.queryByText('Loading examples')).not.toBeInTheDocument();
  });

  it('shows the built-in list when the server answers with an error', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{"detail":"down"}', { status: 503 })));
    render(<DataUploadSection />);

    expect(await screen.findByText('air_passengers.csv')).toBeInTheDocument();
  });

  it('shows the built-in list when the answer is not a listing', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{"unexpected":true}', { status: 200 })));
    render(<DataUploadSection />);

    expect(await screen.findByText('air_passengers.csv')).toBeInTheDocument();
  });

  it('holds the heading back until the list is known', async () => {
    let fail: (reason: Error) => void = () => undefined;
    vi.stubGlobal('fetch', vi.fn(() => new Promise<Response>((_resolve, reject) => {
      fail = reject;
    })));
    render(<DataUploadSection />);

    expect(screen.getByText('Loading examples')).toBeInTheDocument();
    expect(screen.queryByText('Example Datasets')).not.toBeInTheDocument();

    fail(new TypeError('network unreachable'));
    expect(await screen.findByText('Example Datasets')).toBeInTheDocument();
  });
});

describe('Preview data from the Column Role Assignment header', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new TypeError('network unreachable');
    }));
    useWorkflowStore.getState().resetWorkflow();
    useWorkflowStore.setState({
      files: [
        {
          id: 'file-1',
          name: 'panel.csv',
          size: 40,
          rows: 1,
          columns: 2,
          status: 'ready',
          uploadedAt: new Date('2026-01-01T00:00:00.000Z'),
          parsedData: {
            columns: ['date', 'sales'],
            data: [{ date: '2024-01-01', sales: 10 }],
            dtypes: { date: 'object', sales: 'float64' },
            columnInfo: [
              { name: 'date', dtype: 'object', nullCount: 0, uniqueCount: 1, sample: ['2024-01-01'] },
              { name: 'sales', dtype: 'float64', nullCount: 0, uniqueCount: 1, sample: [10] },
            ],
            rowCount: 1,
            parseErrors: [],
          },
        },
      ],
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        selectedFileId: 'file-1',
        columnRoles: [
          { column: 'date', role: 'date' },
          { column: 'sales', role: 'outcome' },
        ],
        dateColumn: 'date',
        outcomeColumn: 'sales',
      },
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('opens the full-screen preview, and comes before the Target select in the page', async () => {
    render(<DataUploadSection />);
    const button = screen.getByRole('button', { name: 'Preview data' });
    const target = screen.getByLabelText('Target variable (required)');
    expect(button.compareDocumentPosition(target) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    expect(screen.queryByRole('dialog', { name: 'Data preview' })).not.toBeInTheDocument();
    fireEvent.click(button);
    const dialog = await screen.findByRole('dialog', { name: 'Data preview' });
    expect(within(dialog).getByText('2024-01-01')).toBeInTheDocument();

    fireEvent.keyDown(document, { key: 'Escape' });
    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: 'Data preview' })).not.toBeInTheDocument();
    });
  });
});
