/**
 * E8 a11y regression — dataset list icon-only buttons.
 *
 * The Data page's dataset list rendered ~12 icon-only buttons (Save current
 * dataset, Load/Delete saved dataset, Remove file, preset menu toggle,
 * Save/Delete preset, Advanced column config toggle) with no accessible
 * name — a Playwright role dump reported them as `BUTTON:submit ""`. Every
 * such button now carries an `aria-label` (many also keep a matching
 * `title`). This test renders the dataset list with a saved dataset, an
 * uploaded file, and a column-role preset — populating every icon-only
 * button — then asserts every rendered button has a non-empty accessible
 * name.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent } from '@testing-library/react';
import { DataUploadSection } from '../DataUploadSection';
import { useWorkflowStore } from '../../../store/workflowStore';
import type { SavedDataset } from '../../../api/datasets';

const fixtureDataset: SavedDataset = {
  file_id: 'saved-1',
  name: 'Sales history',
  original_filename: 'sales.csv',
  saved_at: new Date('2026-01-01T00:00:00.000Z').toISOString(),
  rows: 100,
  columns: 2,
  column_names: ['date', 'sales'],
  file_size_bytes: 4096,
};

vi.mock('../../../api/datasets', () => ({
  listSavedDatasets: vi.fn(async () => [
    {
      file_id: 'saved-1',
      name: 'Sales history',
      original_filename: 'sales.csv',
      saved_at: new Date('2026-01-01T00:00:00.000Z').toISOString(),
      rows: 100,
      columns: 2,
      column_names: ['date', 'sales'],
      file_size_bytes: 4096,
    },
  ]),
  loadSavedDataset: vi.fn(),
  deleteSavedDataset: vi.fn(),
  saveDataset: vi.fn(async () => fixtureDataset),
  deriveDataset: vi.fn(),
}));

describe('E8 a11y: dataset list icon-only buttons', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
    useWorkflowStore.setState({
      files: [
        {
          id: 'file-1',
          name: 'sales.csv',
          size: 4096,
          rows: 2,
          columns: 2,
          status: 'ready',
          uploadedAt: new Date('2026-01-01T00:00:00.000Z'),
          parsedData: {
            columns: ['date', 'sales'],
            data: [
              { date: '2024-01-01', sales: 1 },
              { date: '2024-01-02', sales: 2 },
            ],
            dtypes: { date: 'datetime64[ns]', sales: 'float64' },
            columnInfo: [
              { name: 'date', dtype: 'datetime64[ns]', nullCount: 0, uniqueCount: 2, sample: ['2024-01-01'] },
              { name: 'sales', dtype: 'float64', nullCount: 0, uniqueCount: 2, sample: [1] },
            ],
            rowCount: 2,
            parseErrors: [],
          },
        },
      ],
      dataConfig: {
        selectedFileId: 'file-1',
        columnRoles: [
          { column: 'date', role: 'date' },
          { column: 'sales', role: 'outcome' },
        ],
        dateColumn: 'date',
        outcomeColumn: 'sales',
        groupColumn: null,
        excludedGroups: [],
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
      columnPresets: [
        {
          id: 'preset-1',
          name: 'Preset A',
          datasetName: 'sales.csv',
          columnRoles: [
            { column: 'date', role: 'date' },
            { column: 'sales', role: 'outcome' },
          ],
          dateColumn: 'date',
          outcomeColumn: 'sales',
          groupColumn: null,
          excludedGroups: [],
          createdAt: new Date('2026-01-01T00:00:00.000Z').toISOString(),
        },
      ],
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('every button in the dataset list has a non-empty accessible name', async () => {
    render(<DataUploadSection />);

    // Wait for the saved-datasets list (fetched on mount) to render, so its
    // Load/Delete buttons are present.
    await screen.findByText('Sales history');

    // Open the column-role preset menu to reveal the Save/Delete preset
    // buttons (hidden behind a toggle by default).
    const presetToggle = screen.getByRole('button', { name: 'Save / load column role presets' });
    fireEvent.click(presetToggle);
    await screen.findByText('Preset A');

    const buttons = screen.getAllByRole('button');
    expect(buttons.length).toBeGreaterThan(5);
    for (const button of buttons) {
      expect(button, `button with outerHTML: ${button.outerHTML}`).toHaveAccessibleName();
    }
  });

  it('the Remove file and Delete saved dataset buttons name the specific item', async () => {
    render(<DataUploadSection />);
    await screen.findByText('Sales history');

    // Remove-file button (X icon only — previously had neither title nor
    // aria-label).
    const removeFile = screen.getByRole('button', { name: 'Remove sales.csv' });
    expect(removeFile).toBeInTheDocument();

    // Delete saved-dataset button (Trash2 icon only).
    const deleteSaved = screen.getByRole('button', {
      name: 'Remove "Sales history" from saved datasets',
    });
    expect(deleteSaved).toBeInTheDocument();
  });
});
