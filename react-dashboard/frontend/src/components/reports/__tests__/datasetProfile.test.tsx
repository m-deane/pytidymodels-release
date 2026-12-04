/**
 * The dataset profile behind the Data Quality report tiles (datasetProfile.ts).
 *
 * Rows come from the repo's `_md/__data/refinery_margins.csv` (1920 rows,
 * 20 columns: date, country and 18 numeric columns), read from disk.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  columnKind,
  defaultDistributionColumn,
  profileRows,
  resetDatasetProfiles,
  useDatasetProfile,
} from '../datasetProfile';
import { useWorkflowStore } from '../../../store/workflowStore';
import type { ParsedCSV } from '../../../utils/csvParser';

const REFINERY = path.resolve(process.cwd(), '../../_md/__data/refinery_margins.csv');

function readRefinery(): { header: string[]; rows: Record<string, unknown>[] } {
  const lines = readFileSync(REFINERY, 'utf8').trim().split(/\r?\n/);
  const header = lines[0].split(',');
  const rows = lines.slice(1).map((line) => {
    const cells = line.split(',');
    const row: Record<string, unknown> = {};
    header.forEach((name, i) => {
      const cell = cells[i];
      if (name === 'date' || name === 'country') row[name] = cell;
      else row[name] = cell === '' || cell === undefined ? null : Number(cell);
    });
    return row;
  });
  return { header, rows };
}

const refinery = readRefinery();

/** The file as an upload describes it: pandas dtypes and a 100-row preview. */
function refineryParsed(previewRows: number): ParsedCSV {
  const dtypes: Record<string, string> = {};
  for (const name of refinery.header) {
    dtypes[name] = name === 'date' ? 'datetime64[ns]' : name === 'country' ? 'object' : 'float64';
  }
  return {
    columns: refinery.header,
    data: refinery.rows.slice(0, previewRows),
    dtypes,
    // An upload reports `nullable ? 1 : 0`, not a count.
    columnInfo: refinery.header.map((name) => ({ name, dtype: dtypes[name], nullCount: 0, uniqueCount: 0, sample: [] })),
    rowCount: refinery.rows.length,
    parseErrors: [],
  };
}

describe('columnKind', () => {
  it('reads pandas dtype names', () => {
    for (const dtype of ['int64', 'Int64', 'float32', 'float64', 'uint8']) expect(columnKind(dtype)).toBe('numeric');
    for (const dtype of ['datetime64[ns]', 'datetime64[ns, UTC]']) expect(columnKind(dtype)).toBe('datetime');
    for (const dtype of ['object', 'category', 'string']) expect(columnKind(dtype)).toBe('text');
    expect(columnKind('bool')).toBe('other');
  });

  it('reads the names files parsed in the browser carry', () => {
    for (const dtype of ['number', 'float', 'int']) expect(columnKind(dtype)).toBe('numeric');
    for (const dtype of ['date', 'datetime']) expect(columnKind(dtype)).toBe('datetime');
    for (const dtype of ['string', 'text']) expect(columnKind(dtype)).toBe('text');
    expect(columnKind(undefined)).toBe('other');
    expect(columnKind('unknown')).toBe('other');
  });
});

describe('profileRows on refinery_margins.csv', () => {
  const parsed = refineryParsed(100);
  const full = profileRows(parsed, refinery.rows);

  it('counts 18 numeric columns, one text column and the date range', () => {
    expect(refinery.rows).toHaveLength(1920);
    expect(full.rowsTotal).toBe(1920);
    expect(full.rowsUsed).toBe(1920);
    expect(full.columns.filter((c) => c.kind === 'numeric')).toHaveLength(18);
    expect(full.columns.filter((c) => c.kind === 'text').map((c) => c.name)).toEqual(['country']);
    expect(full.dateRange).toMatch(/^2006-\d{2}-\d{2} to \d{4}-\d{2}-\d{2}$/);
    expect(full.sampleNote).toBeNull();
  });

  it('gives the mean of every row of a column', () => {
    const values = refinery.rows.map((r) => r.refinery_kbd as number);
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const kbd = full.columns.find((c) => c.name === 'refinery_kbd')!;
    expect(kbd.mean).toBeCloseTo(mean, 8);
    expect(kbd.min).toBe(Math.min(...values));
    expect(kbd.max).toBe(Math.max(...values));
    expect(kbd.unique).toBe(new Set(values).size);
    expect(kbd.histogram?.counts.reduce((a, b) => a + b, 0)).toBe(1920);
  });

  it('counts missing values from the rows, whatever the upload reported', () => {
    for (const column of full.columns) {
      const expected = refinery.rows.filter((r) => r[column.name] === null || r[column.name] === '').length;
      expect(column.missing, column.name).toBe(expected);
    }
    const holed = refinery.rows.map((row, i) => (i % 4 === 0 ? { ...row, brent: null } : row));
    expect(profileRows(parsed, holed).columns.find((c) => c.name === 'brent')?.missing).toBe(480);
  });

  it('says so when it covers fewer rows than the dataset has', () => {
    const sample = profileRows(parsed, refinery.rows.slice(0, 100));
    expect(sample.rowsUsed).toBe(100);
    expect(sample.rowsTotal).toBe(1920);
    expect(sample.sampleNote).toBe('Sample: first 100 rows of 1920.');
    expect(sample.sampleNote).toMatch(/first \d+ rows/);
  });

  it('correlates the numeric columns over the rows both have', () => {
    const correlation = full.correlation!;
    expect(correlation.columns.length + correlation.omitted.length).toBe(18);
    const brent = correlation.columns.indexOf('brent');
    const dubai = correlation.columns.indexOf('dubai');
    expect(correlation.matrix[brent][brent]).toBeCloseTo(1, 12);
    expect(correlation.matrix[brent][dubai]).toBe(correlation.matrix[dubai][brent]);
    expect(correlation.matrix[brent][dubai]).toBeGreaterThan(0.9);
    expect(correlation.matrix.flat().every((r) => Number.isFinite(r) && Math.abs(r) <= 1)).toBe(true);
  });

  it('suggests the outcome, or the first numeric column, for the distribution tile', () => {
    expect(defaultDistributionColumn(parsed, 'refinery_kbd')).toBe('refinery_kbd');
    expect(defaultDistributionColumn(parsed, 'country')).toBe(refinery.header.find((h) => h !== 'date' && h !== 'country'));
    expect(defaultDistributionColumn(parsed, null)).toBe(refinery.header.find((h) => h !== 'date' && h !== 'country'));
    expect(defaultDistributionColumn(null, 'refinery_kbd')).toBeUndefined();
  });
});

// ---------------------------------------------------------------------------
// Where the rows come from
// ---------------------------------------------------------------------------

function Probe() {
  const { status, profile } = useDatasetProfile();
  return (
    <div>
      <span data-testid="status">{status}</span>
      <span data-testid="rows">{profile ? `${profile.rowsUsed}/${profile.rowsTotal}` : ''}</span>
      <span data-testid="note">{profile?.sampleNote ?? ''}</span>
    </div>
  );
}

function selectFile(id: string, parsedData: ParsedCSV, asOf?: { vintageColumn: string; asOfDate: string }) {
  const store = useWorkflowStore.getState();
  store.addFile({
    id,
    name: `${id}.csv`,
    size: 1,
    rows: parsedData.rowCount,
    columns: parsedData.columns.length,
    status: 'ready',
    parsedData,
    uploadedAt: new Date(),
  });
  store.setDataConfig({
    ...store.dataConfig,
    selectedFileId: id,
    dateColumn: 'date',
    groupColumn: null,
    asOf: asOf
      ? { vintageColumn: asOf.vintageColumn, asOfDate: asOf.asOfDate, selection: 'latest' }
      : { vintageColumn: null, asOfDate: null, selection: 'latest' },
  });
}

const jsonResponse = (body: unknown) =>
  new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });

describe('useDatasetProfile', () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    resetDatasetProfiles();
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('reads nothing when no dataset is selected', () => {
    const store = useWorkflowStore.getState();
    store.setDataConfig({ ...store.dataConfig, selectedFileId: null });
    render(<Probe />);
    expect(screen.getByTestId('status')).toHaveTextContent('none');
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('makes no request when the browser holds every row', () => {
    selectFile('whole', refineryParsed(1920));
    render(<Probe />);
    expect(screen.getByTestId('status')).toHaveTextContent('ready');
    expect(screen.getByTestId('rows')).toHaveTextContent('1920/1920');
    expect(screen.getByTestId('note')).toHaveTextContent('');
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('asks the explore route for every row when it holds a preview, once for all tiles', async () => {
    fetchMock.mockResolvedValue(jsonResponse({ rows: 1920, data: refinery.rows }));
    selectFile('preview', refineryParsed(100));
    render(
      <>
        <Probe />
        <Probe />
      </>,
    );
    expect(screen.getAllByTestId('status')[0]).toHaveTextContent('loading');
    await waitFor(() => expect(screen.getAllByTestId('status')[0]).toHaveTextContent('ready'));
    expect(screen.getAllByTestId('rows').map((el) => el.textContent)).toEqual(['1920/1920', '1920/1920']);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const url = String(fetchMock.mock.calls[0][0]);
    expect(url).toContain('/data/explore/preview?');
    expect(url).toContain('max_rows=1920');
    expect(url).not.toContain('as_of_date');
  });

  it('sends the as-of settings and describes the snapshot it gets back', async () => {
    const snapshot = refinery.rows.slice(0, 640);
    fetchMock.mockResolvedValue(jsonResponse({ rows: 640, data: snapshot }));
    selectFile('vintaged', refineryParsed(100), { vintageColumn: 'as_of_date', asOfDate: '2020-06-30' });
    render(<Probe />);
    await waitFor(() => expect(screen.getByTestId('status')).toHaveTextContent('ready'));
    const url = String(fetchMock.mock.calls[0][0]);
    expect(url).toContain('vintage_column=as_of_date');
    expect(url).toContain('as_of_date=2020-06-30');
    expect(url).toContain('date_column=date');
    // The snapshot came back whole, so it is described whole.
    expect(screen.getByTestId('rows')).toHaveTextContent('640/640');
    expect(screen.getByTestId('note')).toHaveTextContent('');
  });

  it('asks again when the as-of date changes', async () => {
    fetchMock.mockImplementation(() => Promise.resolve(jsonResponse({ rows: 640, data: refinery.rows.slice(0, 640) })));
    selectFile('vintaged2', refineryParsed(100), { vintageColumn: 'as_of_date', asOfDate: '2020-06-30' });
    render(<Probe />);
    await waitFor(() => expect(screen.getByTestId('status')).toHaveTextContent('ready'));
    act(() => {
      const store = useWorkflowStore.getState();
      store.setDataConfig({
        ...store.dataConfig,
        asOf: { vintageColumn: 'as_of_date', asOfDate: '2021-06-30', selection: 'latest' },
      });
    });
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    expect(String(fetchMock.mock.calls[1][0])).toContain('as_of_date=2021-06-30');
  });

  it('falls back to a labelled sample of the preview when the request fails', async () => {
    fetchMock.mockRejectedValue(new Error('offline'));
    selectFile('offline', refineryParsed(100));
    render(<Probe />);
    await waitFor(() => expect(screen.getByTestId('status')).toHaveTextContent('ready'));
    expect(screen.getByTestId('rows')).toHaveTextContent('100/1920');
    expect(screen.getByTestId('note')).toHaveTextContent('Sample: first 100 rows of 1920.');
  });
});
