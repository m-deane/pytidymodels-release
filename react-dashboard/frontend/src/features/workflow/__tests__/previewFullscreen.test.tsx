/**
 * R4: the data preview opens in the existing fullscreen modal and Escape closes it.
 * The inline table (max-height scroll window) stays mounted.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { DataUploadSection } from '../DataUploadSection';
import { useWorkflowStore } from '../../../store/workflowStore';

vi.mock('../../../api/datasets', () => ({
  listSavedDatasets: vi.fn(async () => []),
  loadSavedDataset: vi.fn(),
  deleteSavedDataset: vi.fn(),
  saveDataset: vi.fn(),
  deriveDataset: vi.fn(),
}));

describe('data preview fullscreen', () => {
  beforeEach(() => {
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

  it('opens a fullscreen dialog and Escape closes it without removing the inline table', async () => {
    render(<DataUploadSection />);
    expect(screen.queryByRole('dialog', { name: 'Data preview' })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Expand data preview' }));
    const dialog = await screen.findByRole('dialog', { name: 'Data preview' });
    expect(dialog).toBeInTheDocument();
    expect(dialog.className).toContain('max-w-[95vw]');
    expect(dialog.querySelector('[style*="max-height"]')).toBeTruthy();

    fireEvent.keyDown(document, { key: 'Escape' });
    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: 'Data preview' })).not.toBeInTheDocument();
    });
    expect(screen.getAllByText('2024-01-01').length).toBeGreaterThan(0);
  });
});
