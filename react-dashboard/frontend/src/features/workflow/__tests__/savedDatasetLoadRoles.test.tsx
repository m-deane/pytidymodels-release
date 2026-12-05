/**
 * Loading a saved dataset that carries stored roles.
 *
 * The roles used to go in through a bare setDataConfig, so the recipe kept the
 * "outcome ~ ." placeholder (Build refused to start: "Outcome variable
 * 'outcome' not found") and a saved vintage role was never linked to the
 * as-of snapshot's vintage column. Bundled examples also carried no marker.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { DataUploadSection } from '../DataUploadSection';
import { useWorkflowStore } from '../../../store/workflowStore';

const COLUMNS = ['date', 'as_of_date', 'price', 'sales'];

vi.mock('../../../api/datasets', () => {
  const roles = [
    { column: 'date', role: 'date' },
    { column: 'as_of_date', role: 'vintage' },
    { column: 'price', role: 'predictor' },
    { column: 'sales', role: 'outcome' },
  ];
  const saved = (file_id: string, name: string, withRoles: boolean) => ({
    file_id,
    name,
    original_filename: name,
    saved_at: new Date('2026-01-01T00:00:00.000Z').toISOString(),
    rows: 18,
    columns: 4,
    column_names: ['date', 'as_of_date', 'price', 'sales'],
    file_size_bytes: 1024,
    column_roles: withRoles ? roles : null,
  });
  return {
    listSavedDatasets: vi.fn(async () => [
      saved('example-sales_vintage', 'sales_vintage.csv', true),
      saved('3f2c9a10-upload', 'sales_vintage.csv', false),
    ]),
    loadSavedDataset: vi.fn(async (fileId: string) => ({
      file_id: fileId,
      filename: 'sales_vintage.csv',
      rows: 18,
      columns: ['date', 'as_of_date', 'price', 'sales'].map((name) => ({
        name,
        dtype: name === 'price' || name === 'sales' ? 'float64' : 'object',
        nullable: false,
        unique_count: 6,
        sample_values: [],
        suggested_role: null,
      })),
      preview: [{ date: '2024-01-01', as_of_date: '2024-02-01', price: 1, sales: 10 }],
      column_roles: null,
    })),
    deleteSavedDataset: vi.fn(),
    saveDataset: vi.fn(),
    deriveDataset: vi.fn(),
  };
});

describe('Saved dataset Load with stored roles', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new TypeError('network unreachable');
    }));
    useWorkflowStore.getState().resetWorkflow();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('rewrites the recipe formula and links the vintage role to the as-of snapshot', async () => {
    render(<DataUploadSection />);
    // The first row is the bundled example, which carries the stored roles.
    const rows = await screen.findAllByTestId('saved-dataset-row');
    fireEvent.click(within(rows[0]).getByRole('button', { name: 'Load "sales_vintage.csv"' }));

    await waitFor(() => {
      expect(useWorkflowStore.getState().dataConfig.selectedFileId).toBe('example-sales_vintage');
    });
    const state = useWorkflowStore.getState();
    expect(state.dataConfig.outcomeColumn).toBe('sales');
    expect(state.dataConfig.dateColumn).toBe('date');
    expect(state.recipes.map((recipe) => recipe.formula)).toEqual(['sales ~ .']);
    expect(state.dataConfig.asOf?.vintageColumn).toBe('as_of_date');
    expect(state.dataConfig.columnRoles.map((entry) => entry.column)).toEqual(COLUMNS);
  });

  it('marks the bundled example and not the upload that shares its name', async () => {
    render(<DataUploadSection />);
    const rows = await screen.findAllByTestId('saved-dataset-row');
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent('Example');
    expect(rows[1]).not.toHaveTextContent('Example');
    expect(screen.getAllByTestId('saved-dataset-example')).toHaveLength(1);
  });
});
