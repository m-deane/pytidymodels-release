/**
 * Names on the Data tab are shown in full.
 *
 * - "Advanced: All Column Roles": the column name wraps and, in a narrow card,
 *   sits above its role select, so look-alike names are not cut to the same
 *   text.
 * - Saved Datasets: the name wraps, the full name is on hover (title) and on
 *   focus (the Load button's name), and with no file loaded the library column
 *   is wider.
 * - Grouping Column: likely columns first, unlikely ones marked.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, within } from '@testing-library/react';
import { DataUploadSection } from '../DataUploadSection';
import { dataTabColumnsClass } from '../dataTabLayout';
import { useWorkflowStore } from '../../../store/workflowStore';

const LONG_A = 'refinery_algeria_denmark_margins_2019_2024_monthly.csv';
const LONG_B = 'refinery_algeria_denmark_margins_2019_2024_weekly.csv';

vi.mock('../../../api/datasets', () => {
  const saved = (file_id: string, name: string) => ({
    file_id,
    name,
    original_filename: name,
    saved_at: new Date('2026-01-01T00:00:00.000Z').toISOString(),
    rows: 384,
    columns: 20,
    column_names: ['date', 'country'],
    file_size_bytes: 4096,
  });
  return {
    listSavedDatasets: vi.fn(async () => [
      saved('saved-a', 'refinery_algeria_denmark_margins_2019_2024_monthly.csv'),
      saved('saved-b', 'refinery_algeria_denmark_margins_2019_2024_weekly.csv'),
    ]),
    loadSavedDataset: vi.fn(),
    deleteSavedDataset: vi.fn(),
    saveDataset: vi.fn(),
    deriveDataset: vi.fn(),
  };
});

const COLUMNS = [
  { name: 'date', dtype: 'datetime64[ns]', uniqueCount: 48 },
  { name: 'country', dtype: 'object', uniqueCount: 2 },
  { name: 'brent_cracking_nw_europe', dtype: 'float64', uniqueCount: 96 },
  { name: 'brent_hydroskimming_nw_europe', dtype: 'float64', uniqueCount: 96 },
  { name: 'margin', dtype: 'float64', uniqueCount: 30 },
];

function seedFile() {
  const data = Array.from({ length: 96 }, (_, i) => ({
    date: `20${20 + Math.floor(i / 24)}-${String((Math.floor(i / 2) % 12) + 1).padStart(2, '0')}-01`,
    country: i % 2 ? 'Algeria' : 'Denmark',
    brent_cracking_nw_europe: i * 0.37,
    brent_hydroskimming_nw_europe: i * 0.11,
    margin: i % 30,
  }));
  useWorkflowStore.getState().resetWorkflow();
  const store = useWorkflowStore.getState();
  store.addFile({
    id: 'file-1',
    name: 'refinery.csv',
    size: 4096,
    rows: data.length,
    columns: COLUMNS.length,
    status: 'ready',
    uploadedAt: new Date('2026-01-01T00:00:00.000Z'),
    parsedData: {
      columns: COLUMNS.map((c) => c.name),
      data,
      dtypes: Object.fromEntries(COLUMNS.map((c) => [c.name, c.dtype])),
      columnInfo: COLUMNS.map((c) => ({ ...c, nullCount: 0, sample: [] })),
      rowCount: data.length,
      parseErrors: [],
    },
  });
  store.setDataConfig({ selectedFileId: 'file-1' });
  store.setColumnRole('date', 'date');
  store.setColumnRole('margin', 'outcome');
}

describe('Data tab: names shown in full', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
  });

  it('wraps each column name in the role list and stacks it above its select when narrow', async () => {
    seedFile();
    render(<DataUploadSection />);
    const rows = await screen.findAllByTestId('column-role-row');
    expect(rows).toHaveLength(COLUMNS.length);
    for (const row of rows) {
      const classes = row.className.split(/\s+/);
      // Stacked by default; side by side only in a wide card.
      expect(classes).toContain('flex-col');
      expect(classes).not.toContain('grid');
      expect(classes).toContain('@min-[720px]:grid');
      const name = within(row).getByTestId('column-role-name');
      expect(name.className.split(/\s+/)).not.toContain('truncate');
      expect(name.className).toContain('[overflow-wrap:anywhere]');
    }
    const names = rows.map((row) => within(row).getByTestId('column-role-name').textContent);
    expect(names).toContain('brent_cracking_nw_europe');
    expect(names).toContain('brent_hydroskimming_nw_europe');
  });

  it('wraps saved dataset names and gives the full name on hover and focus', async () => {
    render(<DataUploadSection />);
    const names = await screen.findAllByTestId('saved-dataset-name');
    expect(names.map((n) => n.textContent)).toEqual([LONG_A, LONG_B]);
    for (const name of names) {
      expect(name.className.split(/\s+/)).not.toContain('truncate');
      expect(name.className).toContain('[overflow-wrap:anywhere]');
      expect(name).toHaveAttribute('title', name.textContent ?? '');
    }
    expect(screen.getByRole('button', { name: `Load "${LONG_A}"` })).toHaveAttribute(
      'title',
      `Load ${LONG_A}`,
    );
    expect(screen.getByRole('button', { name: `Load "${LONG_B}"` })).toBeInTheDocument();
  });

  it('gives the library column more room until a file is loaded', async () => {
    const { unmount } = render(<DataUploadSection />);
    await screen.findAllByTestId('saved-dataset-name');
    const wide = screen.getByTestId('data-tab-grid').className;
    expect(wide).toContain(dataTabColumnsClass(false));
    expect(wide).not.toContain('grid-cols-[280px');
    unmount();

    seedFile();
    render(<DataUploadSection />);
    await screen.findAllByTestId('saved-dataset-name');
    expect(screen.getByTestId('data-tab-grid').className).toContain('grid-cols-[280px_minmax(0,1fr)]');
  });

  it('lists the likely grouping column first and marks the target and continuous columns', async () => {
    seedFile();
    render(<DataUploadSection />);
    const select = (await screen.findByLabelText('Grouping column')) as HTMLSelectElement;
    const labels = Array.from(select.options).map((o) => o.textContent);
    expect(labels).toEqual([
      'No grouping (single model)',
      'country (2 groups)',
      'date (48 groups) · unlikely: the date column',
      'margin (30 groups) · unlikely: the target',
    ]);
  });
});
