/**
 * R1 + R5: a filtered dataset keeps the parent's column roles, and Save as
 * bookmarks that copy under a new name in the sidebar.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent } from '@testing-library/react';
import { DataUploadSection } from '../DataUploadSection';
import { useWorkflowStore } from '../../../store/workflowStore';
import { useToastStore } from '../../../components/ui/toastStore';
import { deriveDataset, saveDataset, type SavedDataset } from '../../../api/datasets';

const saved: SavedDataset[] = [];

vi.mock('../../../api/datasets', () => ({
  listSavedDatasets: vi.fn(async () => saved),
  loadSavedDataset: vi.fn(),
  deleteSavedDataset: vi.fn(),
  saveDataset: vi.fn(async (_fileId: string, name: string, options?: { columnRoles?: unknown }) => {
    const created: SavedDataset = {
      file_id: 'saved-copy',
      name,
      original_filename: `${name}.csv`,
      saved_at: '2026-10-17T00:00:00.000Z',
      rows: 4,
      columns: 4,
      column_names: ['date', 'region', 'sales', 'price'],
      file_size_bytes: 128,
      column_roles: options?.columnRoles as SavedDataset['column_roles'],
    };
    saved.splice(0, saved.length, created);
    return created;
  }),
  deriveDataset: vi.fn(async () => ({
    file_id: 'child-1',
    filename: 'panel.csv (filtered)',
    rows: 4,
    columns: [
      { name: 'date', dtype: 'object', nullable: false, unique_count: 2, sample_values: ['2024-01-01'], suggested_role: 'date' },
      { name: 'region', dtype: 'object', nullable: false, unique_count: 2, sample_values: ['North'], suggested_role: 'group' },
      { name: 'sales', dtype: 'float64', nullable: false, unique_count: 4, sample_values: [10], suggested_role: 'outcome' },
      { name: 'price', dtype: 'float64', nullable: false, unique_count: 2, sample_values: [1.2], suggested_role: 'predictor' },
    ],
    preview: [
      { date: '2024-01-01', region: 'North', sales: 10, price: 1.2 },
      { date: '2024-01-01', region: 'South', sales: 12, price: 1.3 },
    ],
  })),
}));

const rows = [
  { date: '2024-01-01', region: 'North', sales: 10, price: 1.2, promo: 0 },
  { date: '2024-01-01', region: 'South', sales: 12, price: 1.3, promo: 1 },
  { date: '2024-01-01', region: 'West', sales: 9, price: 1.1, promo: 0 },
  { date: '2024-01-08', region: 'North', sales: 11, price: 1.2, promo: 0 },
  { date: '2024-01-08', region: 'South', sales: 13, price: 1.4, promo: 1 },
  { date: '2024-01-08', region: 'West', sales: 8, price: 1.0, promo: 0 },
];

function seedStore() {
  saved.splice(0, saved.length);
  useWorkflowStore.getState().resetWorkflow();
  useToastStore.getState().clearToasts();
  useWorkflowStore.setState({
    files: [
      {
        id: 'file-1',
        name: 'panel.csv',
        size: 200,
        rows: rows.length,
        columns: 5,
        status: 'ready',
        uploadedAt: new Date('2026-01-01T00:00:00.000Z'),
        parsedData: {
          columns: ['date', 'region', 'sales', 'price', 'promo'],
          data: rows,
          dtypes: {
            date: 'object',
            region: 'object',
            sales: 'float64',
            price: 'float64',
            promo: 'int64',
          },
          columnInfo: [
            { name: 'date', dtype: 'object', nullCount: 0, uniqueCount: 2, sample: ['2024-01-01'] },
            { name: 'region', dtype: 'object', nullCount: 0, uniqueCount: 3, sample: ['North'] },
            { name: 'sales', dtype: 'float64', nullCount: 0, uniqueCount: 6, sample: [10] },
            { name: 'price', dtype: 'float64', nullCount: 0, uniqueCount: 4, sample: [1.2] },
            { name: 'promo', dtype: 'int64', nullCount: 0, uniqueCount: 2, sample: [0] },
          ],
          rowCount: rows.length,
          parseErrors: [],
        },
      },
    ],
    dataConfig: {
      selectedFileId: 'file-1',
      columnRoles: [
        { column: 'date', role: 'date' },
        { column: 'region', role: 'group' },
        { column: 'sales', role: 'outcome' },
        { column: 'price', role: 'predictor' },
        { column: 'promo', role: 'exclude' },
      ],
      dateColumn: 'date',
      outcomeColumn: 'sales',
      groupColumn: 'region',
      excludedGroups: ['West'],
      trainTestSplit: 0.8,
      splitType: 'time',
      nanHandling: {
        enabled: false,
        strategy: 'none',
        targetNanCount: 0,
        targetNanPercent: 0,
        trailingNanCount: 0,
        scatteredNanCount: 0,
        maxActualDate: null,
        affectedGroups: [],
      },
    },
  });
}

describe('filtered dataset roles and save as', () => {
  beforeEach(() => {
    seedStore();
    vi.mocked(deriveDataset).mockClear();
    vi.mocked(saveDataset).mockClear();
  });

  it('keeps parent roles for surviving columns and does not auto-detect', async () => {
    render(<DataUploadSection />);

    expect(screen.getByRole('checkbox', { name: 'Drop promo' })).toBeChecked();
    fireEvent.click(screen.getByRole('button', { name: 'Create filtered dataset' }));

    expect(await screen.findByRole('combobox', { name: 'Role for column price' })).toHaveValue('predictor');
    expect(screen.getByRole('combobox', { name: 'Role for column sales' })).toHaveValue('outcome');
    expect(screen.getByRole('combobox', { name: 'Role for column date' })).toHaveValue('date');
    expect(screen.getByRole('combobox', { name: 'Role for column region' })).toHaveValue('group');
    expect(screen.queryByRole('combobox', { name: 'Role for column promo' })).not.toBeInTheDocument();

    const roles = useWorkflowStore.getState().dataConfig.columnRoles;
    expect(roles).toEqual([
      { column: 'date', role: 'date' },
      { column: 'region', role: 'group' },
      { column: 'sales', role: 'outcome' },
      { column: 'price', role: 'predictor' },
    ]);
    expect(vi.mocked(deriveDataset)).toHaveBeenCalledWith({
      file_id: 'file-1',
      drop_columns: ['promo'],
      group_column: 'region',
      drop_groups: ['West'],
    });
    const titles = useToastStore.getState().toasts.map((item) => item.title);
    expect(titles).toContain('Filtered dataset created');
    expect(titles).not.toContain('Grouped data detected');
  });

  it('Save as adds a named copy with those roles to the sidebar', async () => {
    render(<DataUploadSection />);
    fireEvent.click(screen.getByRole('button', { name: 'Create filtered dataset' }));
    await screen.findByRole('combobox', { name: 'Role for column price' });

    fireEvent.click(screen.getByRole('button', { name: 'Save as…' }));
    fireEvent.change(screen.getByLabelText('Saved dataset name'), {
      target: { value: 'sales_north_south' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save copy' }));

    expect(await screen.findByText('sales_north_south', {}, { hidden: true })).toBeInTheDocument();
    expect(
      screen.getByText('date=date · group=region · outcome=sales · predictor=price', { hidden: true }),
    ).toBeInTheDocument();
    expect(vi.mocked(saveDataset)).toHaveBeenCalledWith(
      'child-1',
      'sales_north_south',
      expect.objectContaining({
        saveAs: true,
        columnRoles: [
          { column: 'date', role: 'date' },
          { column: 'region', role: 'group' },
          { column: 'sales', role: 'outcome' },
          { column: 'price', role: 'predictor' },
        ],
      }),
    );
  });

  it('rejects a Save as name that is already used', async () => {
    saved.push({
      file_id: 'existing',
      name: 'sales_north_south',
      original_filename: 'sales_north_south.csv',
      saved_at: '2026-01-01T00:00:00.000Z',
      rows: 1,
      columns: 1,
      column_names: ['sales'],
      file_size_bytes: 10,
    });
    render(<DataUploadSection />);
    await screen.findByText('sales_north_south', {}, { hidden: true });
    fireEvent.click(screen.getByRole('button', { name: 'Save as…' }));
    fireEvent.change(screen.getByLabelText('Saved dataset name'), {
      target: { value: 'sales_north_south' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save copy' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('A saved dataset already uses that name');
    expect(vi.mocked(saveDataset)).not.toHaveBeenCalled();
  });
});
