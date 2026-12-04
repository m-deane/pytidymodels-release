/**
 * The HTML export is the report on screen: the file is built in the browser
 * from the report's own tiles, in the report's order, and never asks the
 * server for its generic job report. The real tab, tile grid and tiles run;
 * only the chart drawing (jsdom cannot draw), the download and `fetch` are
 * replaced.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

// A drawn chart, as the chart library leaves it on the page.
vi.mock('../../../components/charts/SafePlot', () => {
  const SafePlot = () => <div className="js-plotly-plot" data-testid="drawn-chart" />;
  return { SafePlot, default: SafePlot };
});

const toastError = vi.fn();
const toastSuccess = vi.fn();
vi.mock('../../../components/ui/toastStore', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../../components/ui/toastStore')>()),
  toast: {
    error: (...a: unknown[]) => toastError(...a),
    success: (...a: unknown[]) => toastSuccess(...a),
    warning: vi.fn(),
    info: vi.fn(),
  },
}));

import { ReportsTab } from '../ReportsTab';
import { forecastBlock } from '../../../components/reports/scenarioBlocks';
import { useResultsStore } from '../../../store/resultsStore';
import { useReportTileStore } from '../../../store/reportTileStore';
import { REPORTS_GROUP_FILTER_ID, useReportFilterStore } from '../../../store/reportFilterStore';
import { resetRunIdentities, useRunIdentityStore } from '../../../store/runIdentityStore';
import { DEFAULT_FORECAST_SESSION } from '../../../store/scenarioSessionStore';
import type { OutputRow, WorkflowResult } from '../../../types/modelResults';

const IMAGE = 'data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%2F%3E';
const fetchSpy = vi.fn(() => Promise.reject(new Error('the export must not use the network')));
const toImage = vi.fn(() => Promise.resolve(IMAGE));
let downloads: Array<{ name: string; blob: Blob }> = [];

/** jsdom's Blob has no text(). */
const textOf = (blob: Blob): Promise<string> =>
  new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsText(blob);
  });

function result(over: Partial<WorkflowResult> & { id: string }): WorkflowResult {
  const outputs: OutputRow[] = [];
  for (const group of over.filterOptions?.groups?.length ? over.filterOptions.groups : ['global']) {
    for (let d = 0; d < 6; d += 1) {
      outputs.push({
        date: `2024-01-0${d + 1}`,
        actuals: 100 + d,
        fitted: 99 + d,
        residuals: 1,
        model_id: 'w1 | linear_reg',
        model: 'linear_reg',
        wflow_id: 'w1',
        group,
        split: d < 4 ? 'train' : 'test',
      });
    }
  }
  return {
    name: 'Imported run',
    timestamp: new Date(2026, 11, 3, 10, 15),
    outputs,
    coefficients: [],
    stats: [],
    modelStats: [{ model_id: 'w1 | linear_reg', model: 'linear_reg', wflow_id: 'w1', test_rmse: 12.4, test_rsq: 0.9 }],
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: { workflows: ['w1'], groups: [], models: ['w1 | linear_reg'], modelTypes: [], modelGroups: [], splits: ['train', 'test'] },
    ...over,
  } as WorkflowResult;
}

function open(run: WorkflowResult) {
  act(() => {
    const store = useResultsStore.getState();
    store.addResult(run);
    store.setActiveResult(run.id);
  });
}

async function exportHtml() {
  fireEvent.click(screen.getByRole('button', { name: /Export report/ }));
  const item = (await screen.findByText('HTML')).closest('button')!;
  expect(item).toBeEnabled();
  await act(async () => {
    fireEvent.click(item);
  });
}

beforeEach(() => {
  downloads = [];
  fetchSpy.mockClear();
  toImage.mockClear().mockImplementation(() => Promise.resolve(IMAGE));
  toastError.mockClear();
  toastSuccess.mockClear();
  vi.stubGlobal('fetch', fetchSpy);
  (window as unknown as { Plotly: unknown }).Plotly = { toImage };
  let last: Blob | null = null;
  URL.createObjectURL = vi.fn((blob: Blob) => {
    last = blob;
    return 'blob:report';
  });
  URL.revokeObjectURL = vi.fn();
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    if (last) downloads.push({ name: this.download, blob: last });
  });
  act(() => {
    useResultsStore.getState().clearResults();
    useReportTileStore.getState().applyTemplate('blank');
    useReportFilterStore.getState().clearAllFilters();
    resetRunIdentities();
  });
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('Reports tab: HTML export', () => {
  it('writes the report\'s own tiles in the report\'s order, without asking the server', async () => {
    useRunIdentityStore.getState().setIdentity('job_html', { name: 'Baseline linear', dataFileId: 'f1', dataFileName: 'preem.csv' });
    open(result({ id: 'job_html', jobId: 'job_html' }));
    const block = forecastBlock(
      'job_html',
      {
        ...DEFAULT_FORECAST_SESSION,
        result: {
          dates: ['2026-01-01', '2026-02-01'],
          predictions: [101.5, 102.25],
          model_id: 'w1 | linear_reg',
          horizon: 2,
          frequency: 'MS',
          outcome: 'refinery_kbd',
        },
      },
      new Date(2026, 11, 3, 10, 0),
    );
    act(() => {
      const tiles = useReportTileStore.getState();
      tiles.addTile({ type: 'text', title: 'Desk note <b>', config: { content: 'Reviewed with the desk & signed off.' }, size: 'full' });
      tiles.addTile({ type: 'scenario', title: 'Forecast', config: { scenario: block }, size: 'large' });
      tiles.addTile({ type: 'chart', title: 'Forecast vs Actuals', config: { chartVariant: 'forecast' as never }, size: 'large' });
      tiles.addTile({ type: 'table', title: 'Model Comparison', config: { tableVariant: 'model_comparison' as never }, size: 'full' });
    });
    render(<ReportsTab />);
    await waitFor(() => expect(screen.getAllByTestId('drawn-chart').length).toBeGreaterThanOrEqual(2));

    await exportHtml();
    await waitFor(() => expect(downloads).toHaveLength(1));
    expect(fetchSpy).not.toHaveBeenCalled();

    const html = await textOf(downloads[0].blob);
    expect(downloads[0].name).toMatch(/^custom-report-\d{4}-\d{2}-\d{2}\.html$/);
    const at = (text: string) => html.indexOf(text);
    expect(at('<h2>Desk note &lt;b&gt;</h2>')).toBeGreaterThan(0);
    expect(at('<h2>Desk note &lt;b&gt;</h2>')).toBeLessThan(at('<h2>Forecast</h2>'));
    expect(at('<h2>Forecast</h2>')).toBeLessThan(at('<h2>Forecast vs Actuals</h2>'));
    expect(at('<h2>Forecast vs Actuals</h2>')).toBeLessThan(at('<h2>Model Comparison</h2>'));
    expect((html.match(/<section /g) ?? []).length).toBe(4);
    // Each tile's own content: the note, the forecast block's rows, a chart image per drawn chart, the table.
    expect(html).toContain('Reviewed with the desk &amp; signed off.');
    expect(html).toContain('<td>2026-02-01</td>');
    expect(html).toContain('refinery_kbd');
    expect((html.match(/<img /g) ?? []).length).toBe(screen.getAllByTestId('drawn-chart').length);
    expect(html).toContain(`src="${IMAGE}"`);
    expect(html).toContain('linear_reg');
    // The run it describes, as the run label names it.
    expect(html).toContain('Run: Baseline linear');
    expect(html).toContain('preem.csv');
    // The dashboard is dark unless the page says light; the file follows it.
    expect(html).toContain('<html lang="en" data-theme="dark">');
    // No tile controls in the file.
    expect(html).not.toMatch(/<button|Remove tile|Add Tile/);
    expect(toastSuccess.mock.calls[0].join(' ')).toContain("The file holds this report's 4 tiles");
  });

  it('exports an imported result too, since nothing is asked of the server', async () => {
    open(result({ id: 'import_1', isImported: true }));
    act(() => useReportTileStore.getState().addTile({ type: 'text', title: 'Note', config: { content: 'Imported numbers.' }, size: 'medium' }));
    document.documentElement.setAttribute('data-theme', 'light');
    render(<ReportsTab />);

    await exportHtml();
    document.documentElement.removeAttribute('data-theme');
    await waitFor(() => expect(downloads).toHaveLength(1));
    const html = await textOf(downloads[0].blob);
    expect(html).toContain('<html lang="en" data-theme="light">');
    expect(html).toContain('Imported numbers.');
    expect(html).toContain('Run: Imported run');
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(toastError).not.toHaveBeenCalled();
  });

  it('names the group the report is filtered to', async () => {
    open(
      result({
        id: 'job_grouped',
        jobId: 'job_grouped',
        filterOptions: { workflows: ['w1'], groups: ['Algeria', 'Denmark'], models: ['w1 | linear_reg'], modelTypes: [], modelGroups: [], splits: ['train', 'test'] },
      }),
    );
    useRunIdentityStore.getState().setIdentity('job_grouped', { name: null, dataFileId: null, dataFileName: null });
    act(() => useReportTileStore.getState().addTile({ type: 'text', title: 'Note', config: { content: 'x' }, size: 'small' }));
    render(<ReportsTab />);

    await exportHtml();
    await waitFor(() => expect(downloads).toHaveLength(1));
    expect(await textOf(downloads[0].blob)).toContain('All groups');

    act(() => {
      useReportFilterStore.getState().setFilter(REPORTS_GROUP_FILTER_ID, {
        tileId: REPORTS_GROUP_FILTER_ID,
        filterType: 'group',
        selectedValues: ['Denmark'],
      });
    });
    await exportHtml();
    await waitFor(() => expect(downloads).toHaveLength(2));
    expect(await textOf(downloads[1].blob)).toContain('Group: Denmark');
  });

  it('says a chart could not be drawn instead of dropping its tile', async () => {
    toImage.mockImplementation(() => Promise.reject(new Error('webgl context lost')));
    open(result({ id: 'job_chart', jobId: 'job_chart' }));
    useRunIdentityStore.getState().setIdentity('job_chart', { name: null, dataFileId: null, dataFileName: null });
    act(() =>
      useReportTileStore.getState().addTile({ type: 'chart', title: 'Forecast vs Actuals', config: { chartVariant: 'forecast' as never }, size: 'large' }),
    );
    render(<ReportsTab />);
    await waitFor(() => expect(screen.getAllByTestId('drawn-chart').length).toBeGreaterThan(0));

    await exportHtml();
    await waitFor(() => expect(downloads).toHaveLength(1));
    const html = await textOf(downloads[0].blob);
    expect(html).toContain('<h2>Forecast vs Actuals</h2>');
    expect(html).toContain('(the chart could not be captured)');
    expect(html).not.toContain('webgl');
    expect(toastSuccess.mock.calls[0].join(' ')).toMatch(/could not be drawn/);
  });

  it('downloads nothing for a report with no tiles and says what to do', async () => {
    open(result({ id: 'job_empty', jobId: 'job_empty' }));
    useRunIdentityStore.getState().setIdentity('job_empty', { name: null, dataFileId: null, dataFileName: null });
    render(<ReportsTab />);

    await exportHtml();
    expect(toastError).toHaveBeenCalledWith('This report has no tiles yet', expect.stringMatching(/add a tile/));
    expect(downloads).toHaveLength(0);
  });

  it('shows a plain sentence, not the error text, when the file cannot be built', async () => {
    open(result({ id: 'job_fail', jobId: 'job_fail' }));
    useRunIdentityStore.getState().setIdentity('job_fail', { name: null, dataFileId: null, dataFileName: null });
    act(() => useReportTileStore.getState().addTile({ type: 'text', title: 'Note', config: { content: 'x' }, size: 'small' }));
    URL.createObjectURL = vi.fn(() => {
      throw new Error('boom');
    });
    render(<ReportsTab />);

    await exportHtml();
    await waitFor(() => expect(toastError).toHaveBeenCalled());
    expect(toastError.mock.calls[0][0]).toBe('The HTML report could not be built for this run.');
    expect(toastError.mock.calls[0].join(' ')).not.toMatch(/boom/);
  });
});
