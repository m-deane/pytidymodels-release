/**
 * R9: the Data tab suggests a vintage column and shows the filtered row count.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { AsOfCard } from '../AsOfCard';
import { useWorkflowStore } from '../../../store/workflowStore';

vi.mock('../../../api/client', async (orig) => ({
  ...(await orig<typeof import('../../../api/client')>()),
  API_BASE_URL: '/api',
}));

describe('AsOfCard', () => {
  beforeEach(() => {
    useWorkflowStore.setState({
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        selectedFileId: 'file-1',
        dateColumn: 'date',
        groupColumn: null,
        columnRoles: [
          { column: 'date', role: 'date' },
          { column: 'as_of_date', role: 'predictor' },
          { column: 'sales', role: 'outcome' },
        ],
        asOf: { vintageColumn: null, asOfDate: null, selection: 'latest' },
      },
    });
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => ({
        ok: true,
        json: async () => ({
          preview: [{ as_of_date: '2024-01-01' }, { as_of_date: '2024-08-01' }],
          date_ranges: { as_of_date: { minDate: '2024-01-01', maxDate: '2024-08-01' } },
          as_of: String(url).includes('as_of_date=2024-06-30')
            ? { rows_before: 18, rows_after: 6 }
            : undefined,
        }),
      })),
    );
  });

  it('suggests as_of_date and reports rows before and after the cutoff', async () => {
    render(<AsOfCard fileId="file-1" />);

    await waitFor(() => {
      expect(useWorkflowStore.getState().dataConfig.asOf?.vintageColumn).toBe('as_of_date');
    });
    expect(
      useWorkflowStore.getState().dataConfig.columnRoles.find((entry) => entry.column === 'as_of_date')
        ?.role,
    ).toBe('vintage');

    const dateInput = screen.getByLabelText('As-of date') as HTMLInputElement;
    await waitFor(() => {
      expect(dateInput.min).toBe('2024-01-01');
      expect(dateInput.max).toBe('2024-08-01');
    });
    fireEvent.change(dateInput, { target: { value: '2024-06-30' } });

    await waitFor(() => {
      expect(screen.getByTestId('as-of-summary')).toHaveTextContent('Rows 18 → 6');
    });
    expect(useWorkflowStore.getState().dataConfig.asOf?.asOfDate).toBe('2024-06-30');
    const urls = (fetch as unknown as { mock: { calls: string[][] } }).mock.calls.map((call) =>
      String(call[0]),
    );
    expect(urls.some((url) => url.includes('as_of_date=2024-06-30'))).toBe(true);
    expect(urls.some((url) => url.includes('vintage_column=as_of_date'))).toBe(true);
  });

  /** A file whose upload gave the date role to the vintage column (it comes first). */
  function seedVintageFirst(columnInfo: Array<{ name: string; dtype: string }>) {
    useWorkflowStore.setState({
      files: [
        {
          id: 'file-1',
          name: 'vintages.csv',
          size: 1,
          type: 'text/csv',
          status: 'ready',
          parsedData: { columnInfo, columns: columnInfo.map((c) => c.name), data: [], dtypes: {}, rowCount: 0, parseErrors: [] },
        },
      ] as unknown as ReturnType<typeof useWorkflowStore.getState>['files'],
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        selectedFileId: 'file-1',
        dateColumn: 'as_of_date',
        groupColumn: null,
        columnRoles: columnInfo.map((c) => ({
          column: c.name,
          role: c.name === 'as_of_date' ? 'date' : c.name === 'sales' ? 'outcome' : 'predictor',
        })) as ReturnType<typeof useWorkflowStore.getState>['dataConfig']['columnRoles'],
        asOf: { vintageColumn: null, asOfDate: null, selection: 'latest' },
      },
    });
  }

  it('moves the date role to the observation-date column when it takes the vintage column', async () => {
    seedVintageFirst([
      { name: 'as_of_date', dtype: 'datetime64[ns]' },
      { name: 'date', dtype: 'datetime64[ns]' },
      { name: 'sales', dtype: 'float64' },
    ]);
    render(<AsOfCard fileId="file-1" />);

    await waitFor(() => {
      expect(useWorkflowStore.getState().dataConfig.asOf?.vintageColumn).toBe('as_of_date');
    });
    const config = useWorkflowStore.getState().dataConfig;
    expect(config.dateColumn).toBe('date');
    expect(config.columnRoles.find((entry) => entry.column === 'date')?.role).toBe('date');
    expect(config.columnRoles.find((entry) => entry.column === 'as_of_date')?.role).toBe('vintage');
    expect(config.columnRoles.find((entry) => entry.column === 'sales')?.role).toBe('outcome');
  });

  it('leaves the roles alone when the vintage-named column is the only date', async () => {
    seedVintageFirst([
      { name: 'as_of_date', dtype: 'datetime64[ns]' },
      { name: 'sales', dtype: 'float64' },
    ]);
    render(<AsOfCard fileId="file-1" />);

    await screen.findByLabelText('Vintage column');
    await new Promise((resolve) => setTimeout(resolve, 50));
    const config = useWorkflowStore.getState().dataConfig;
    expect(config.asOf?.vintageColumn).toBeNull();
    expect(config.dateColumn).toBe('as_of_date');
    expect(config.columnRoles.find((entry) => entry.column === 'as_of_date')?.role).toBe('date');
  });

  it('lists and suggests a vintage column that has no stored role', async () => {
    // What a plain upload of date, as_of_date, region, sales, price stores:
    // roles for the date, the outcome and the numeric predictor only.
    const columnInfo = [
      { name: 'date', dtype: 'datetime64[ns]' },
      { name: 'as_of_date', dtype: 'object' },
      { name: 'region', dtype: 'object' },
      { name: 'sales', dtype: 'float64' },
      { name: 'price', dtype: 'float64' },
    ];
    seedVintageFirst(columnInfo);
    useWorkflowStore.setState({
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        dateColumn: 'date',
        columnRoles: [
          { column: 'date', role: 'date' },
          { column: 'sales', role: 'outcome' },
          { column: 'price', role: 'predictor' },
        ],
      },
    });
    render(<AsOfCard fileId="file-1" />);

    const select = screen.getByLabelText('Vintage column') as HTMLSelectElement;
    expect(Array.from(select.options).map((option) => option.value)).toEqual([
      '',
      'date',
      'as_of_date',
      'region',
      'sales',
      'price',
    ]);
    await waitFor(() => {
      expect(useWorkflowStore.getState().dataConfig.asOf?.vintageColumn).toBe('as_of_date');
    });
    expect(select.value).toBe('as_of_date');
    const config = useWorkflowStore.getState().dataConfig;
    expect(config.dateColumn).toBe('date');
    expect(config.columnRoles.find((entry) => entry.column === 'as_of_date')?.role).toBe('vintage');
  });

  it('links a vintage role that is not yet the snapshot vintage column', async () => {
    // Roles restored from a saved dataset arrive without asOf.vintageColumn.
    useWorkflowStore.setState({
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        columnRoles: [
          { column: 'date', role: 'date' },
          { column: 'as_of_date', role: 'vintage' },
          { column: 'sales', role: 'outcome' },
        ],
        asOf: { vintageColumn: null, asOfDate: null, selection: 'latest' },
      },
    });
    render(<AsOfCard fileId="file-1" />);

    await waitFor(() => {
      expect(useWorkflowStore.getState().dataConfig.asOf?.vintageColumn).toBe('as_of_date');
    });
    expect(useWorkflowStore.getState().dataConfig.asOf?.asOfDate).toBeNull();
  });
});
