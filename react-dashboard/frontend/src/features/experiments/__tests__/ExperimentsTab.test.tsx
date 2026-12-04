/**
 * Experiments tab: lists the runs of a list response newest first, reports
 * the total and the unreadable files, pages, searches, filters, sorts, names
 * a run, compares two runs, reopens a run through the same loader a finished
 * run uses (and puts its dataset back on the Data tab), loads a run's
 * settings into the builder, and shows an empty state with no stored run.
 *
 * The stores are real. Only the network is replaced (`fetch`).
 */

import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

import { ExperimentsTab } from '../ExperimentsTab';
import type { RunComparison, RunConfigResponse, RunListResponse, RunSummary } from '../../../api/experiments';
import { formatRunTime } from '../runIdentity';
import { RunLabel } from '../../../components/common/RunLabel';
import { resetRunIdentities, useRunIdentityStore } from '../../../store/runIdentityStore';
import { useNavigationStore } from '../../../store/navigationStore';
import { useResultsStore } from '../../../store/resultsStore';
import { useWorkflowStore } from '../../../store/workflowStore';

function run(overrides: Partial<RunSummary> & { job_id: string }): RunSummary {
  return {
    ran_at: '2026-11-15T14:43:24+00:00',
    data_file_id: 'file-1',
    data_file_name: 'margins.csv',
    models: ['linear_reg', 'rand_forest'],
    n_models: 2,
    primary_metric: 'rmse',
    primary_metric_source: 'run',
    primary_value: 12.3456,
    primary_split: 'test',
    primary_scope: 'model',
    best_model: 'base_linear_reg',
    status: 'completed',
    fit_mode: 'standard',
    tuning_method: 'none',
    ...overrides,
  };
}

const NEWEST = run({ job_id: 'job-new', ran_at: '2026-11-15T14:43:24+00:00' });
const OLDER = run({
  job_id: 'job-old',
  ran_at: '2026-11-10T09:00:00+00:00',
  data_file_id: null,
  data_file_name: null,
  models: ['arima_reg'],
  n_models: 1,
  primary_metric_source: 'default',
  primary_value: null,
  primary_split: null,
  primary_scope: null,
  best_model: null,
  status: 'completed_with_errors',
});

function listResponse(overrides: Partial<RunListResponse> = {}): RunListResponse {
  return { runs: [NEWEST, OLDER], total: 2, stored: 2, limit: 25, offset: 0, skipped: 0, has_more: false, ...overrides };
}

const OUTPUTS = [
  { model_id: 'base_linear_reg', wflow_id: 'base_linear_reg', model: 'linear_reg', date: '2024-01-01', actuals: 1, fitted: 1.1, residuals: -0.1, split: 'train' },
  { model_id: 'base_linear_reg', wflow_id: 'base_linear_reg', model: 'linear_reg', date: '2024-02-01', actuals: 2, fitted: 1.8, residuals: 0.2, split: 'test' },
];
const STATS = [
  { model_id: 'base_linear_reg', wflow_id: 'base_linear_reg', model: 'linear_reg', metric: 'rmse', value: 0.2, split: 'test' },
];

/** The builder a run was submitted from, as the server stores it. */
const BUILDER_STATE = {
  dataConfig: { selectedFileId: 'file-1', outcomeColumn: 'y', dateColumn: 'date', groupColumn: null, trainTestSplit: 0.7 },
  recipes: [{ id: 'recipe-run', name: 'Lagged', formula: 'y ~ x1', steps: [] }],
  models: [{ id: 'model-run', name: 'Ridge', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true }],
  workflowSetConfig: { fitMode: 'standard', tuningMethod: 'none', metrics: ['mae'] },
};

function runConfig(overrides: Partial<RunConfigResponse> = {}): RunConfigResponse {
  return {
    job_id: 'job-new',
    data_file_id: 'file-1',
    data_file_name: 'margins.csv',
    data_file_available: true,
    config: { column_roles: { target: 'y', date: 'date', group: null } },
    builder_state: BUILDER_STATE,
    ...overrides,
  };
}

const PREVIEW = {
  columns: [
    { name: 'date', dtype: 'datetime64[ns]', nullable: false, unique_count: 2, sample_values: ['2024-01-01'] },
    { name: 'y', dtype: 'float64', nullable: false, unique_count: 2, sample_values: [1] },
    { name: 'x1', dtype: 'float64', nullable: false, unique_count: 2, sample_values: [3] },
  ],
  preview: [
    { date: '2024-01-01', y: 1, x1: 3 },
    { date: '2024-02-01', y: 2, x1: 4 },
  ],
  rows: 2,
};

/** Requests made, as `path?query` without the API prefix. */
let requests: string[] = [];
let runsResponder: (url: URL) => { status: number; body: unknown };
let configResponder: (jobId: string) => { status: number; body: unknown };
let nameBodies: unknown[] = [];

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

beforeEach(() => {
  cleanup();
  requests = [];
  nameBodies = [];
  runsResponder = () => ({ status: 200, body: listResponse() });
  configResponder = (jobId) => ({ status: 200, body: runConfig({ job_id: jobId }) });
  resetRunIdentities();
  useResultsStore.setState({ results: [], activeResultId: null, hydrated: true });
  useWorkflowStore.getState().resetWorkflowForNewData(true);
  useWorkflowStore.setState({ workflowHistory: [], files: [] });
  useNavigationStore.setState({ mainSection: 'dashboard', dashboardTab: 'experiments' });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const path = url.pathname.replace(/^\/api/, '');
      requests.push(`${path}${url.search}`);
      const named = path.match(/^\/experiments\/runs\/([^/]+)\/name$/);
      if (named) {
        const body = JSON.parse(String(init?.body ?? '{}')) as { name?: string | null };
        nameBodies.push(body);
        const name = typeof body.name === 'string' && body.name.trim() ? body.name.trim() : null;
        return json(200, { job_id: named[1], name });
      }
      const configured = path.match(/^\/experiments\/runs\/([^/]+)\/config$/);
      if (configured) {
        const { status, body } = configResponder(configured[1]);
        return json(status, body);
      }
      const single = path.match(/^\/experiments\/runs\/([^/]+)$/);
      if (single) {
        const found = [NEWEST, OLDER].find((r) => r.job_id === single[1]);
        return found ? json(200, { ...found, name: 'Stored name' }) : json(404, { detail: 'This run is no longer stored.' });
      }
      if (path === '/experiments/compare') {
        const comparison: RunComparison = {
          a: NEWEST,
          b: OLDER,
          differences: ['data_file_id'],
          metrics: [
            {
              metric: 'rmse',
              minimize: true,
              a: { value: 12.3456, split: 'test', model: 'base_linear_reg', scope: 'model' },
              b: { value: 15.5, split: 'test', model: 'base_arima_reg', scope: 'model' },
              better: 'a',
              not_ranked_reason: null,
            },
            {
              metric: 'r_squared',
              minimize: false,
              a: { value: 0.9, split: 'test', model: 'base_linear_reg', scope: 'model' },
              b: { value: null, split: null, model: null, scope: null },
              better: null,
              not_ranked_reason: 'missing',
            },
          ],
        };
        return json(200, comparison);
      }
      if (path === '/data/preview/file-1') return json(200, PREVIEW);
      if (path === '/experiments/runs') {
        const { status, body } = runsResponder(url);
        return json(status, body);
      }
      if (path === '/health') return json(200, { status: 'ok' });
      const match = path.match(/^\/results\/([^/]+)\/(outputs|coefficients|stats|errors|selected-features)$/);
      if (match) {
        if (match[1] === 'job-gone') return json(404, { detail: 'Results not found for job job-gone.' });
        if (match[2] === 'outputs') return json(200, { data: OUTPUTS, total: OUTPUTS.length });
        if (match[2] === 'stats') return json(200, STATS);
        if (match[2] === 'selected-features') return json(200, { selected_features: {} });
        return json(200, []);
      }
      return json(404, { detail: `unexpected request ${path}` });
    }),
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('Experiments tab', () => {
  it('lists the runs of the response in order with their fields', async () => {
    render(<ExperimentsTab />);
    const table = await screen.findByTestId('experiments-table');
    expect(requests[0]).toBe('/experiments/runs?limit=25&offset=0');

    const rows = within(table).getAllByTestId('experiments-row');
    expect(rows.map((row) => row.getAttribute('data-job-id'))).toEqual(['job-new', 'job-old']);
    expect(within(table).getAllByRole('columnheader').map((th) => th.textContent)).toEqual([
      'Compare',
      'Name',
      'When',
      'Data file',
      'Models',
      'Set-up',
      'Primary metric',
      'Status',
      'Actions',
    ]);

    const newest = within(rows[0]);
    expect(newest.getByText(new Date(NEWEST.ran_at).toLocaleString())).toBeInTheDocument();
    expect(newest.getByText('margins.csv')).toBeInTheDocument();
    expect(newest.getByText(/linear_reg, rand_forest/)).toBeInTheDocument();
    expect(newest.getByText('(2)')).toBeInTheDocument();
    expect(newest.getByText('rmse')).toBeInTheDocument();
    expect(newest.getByTestId('experiments-name')).toHaveTextContent('Unnamed');
    expect(newest.getByTestId('experiments-best-model')).toHaveTextContent('Best: base_linear_reg');
    expect(newest.getByTestId('experiments-setup')).toHaveTextContent('Standard fit, not tuned');
    expect(newest.getByTestId('experiments-metric-value').textContent).toMatch(/^12\.3/);
    expect(newest.getByText('Completed')).toBeInTheDocument();
    expect(newest.getByRole('button', { name: `Reopen run of ${new Date(NEWEST.ran_at).toLocaleString()}` })).toBeEnabled();

    // A run that recorded neither its data file nor a score says so; nothing is filled in.
    const older = within(rows[1]);
    expect(older.getByText('Not recorded')).toBeInTheDocument();
    expect(older.getByTestId('experiments-metric-value')).toHaveTextContent('No score');
    expect(older.getByText('(default)')).toBeInTheDocument();
    expect(older.getByText('Completed with errors')).toBeInTheDocument();

    expect(screen.getByTestId('experiments-count')).toHaveTextContent('Runs 1 to 2 of 2 stored, newest first.');
    expect(screen.queryByRole('navigation', { name: 'Run history pages' })).not.toBeInTheDocument();
  });

  it('reports unreadable files and pages through a bounded list', async () => {
    runsResponder = (url) => {
      const offset = Number(url.searchParams.get('offset'));
      return offset === 0
        ? { status: 200, body: listResponse({ runs: [NEWEST], total: 40, stored: 40, skipped: 2, has_more: true }) }
        : { status: 200, body: listResponse({ runs: [OLDER], total: 40, stored: 40, offset: 25, has_more: false }) };
    };
    render(<ExperimentsTab />);
    expect(await screen.findByTestId('experiments-count')).toHaveTextContent(
      'Runs 1 to 25 of 40 stored, newest first. 2 result files on this page could not be read and are not shown.',
    );
    const pages = screen.getByRole('navigation', { name: 'Run history pages' });
    expect(within(pages).getByRole('button', { name: 'Previous' })).toBeDisabled();

    fireEvent.click(within(pages).getByRole('button', { name: 'Next' }));
    await waitFor(() => expect(requests).toContain('/experiments/runs?limit=25&offset=25'));
    await waitFor(() =>
      expect(screen.getByTestId('experiments-count')).toHaveTextContent('Runs 26 to 40 of 40 stored'),
    );
    expect(screen.getAllByTestId('experiments-row').map((row) => row.getAttribute('data-job-id'))).toEqual(['job-old']);
    expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Previous' })).toBeEnabled();
  });

  it('reopens a run: loads its results, makes it active and opens Model Comparison', async () => {
    render(<ExperimentsTab />);
    const table = await screen.findByTestId('experiments-table');
    const row = within(table).getAllByTestId('experiments-row')[0];
    fireEvent.click(within(row).getByRole('button', { name: /^Reopen run of/ }));

    await waitFor(() => expect(useResultsStore.getState().activeResultId).toBe('job-new'));
    // The same five requests a just-finished run makes for its results.
    expect(requests.filter((r) => r.startsWith('/results/job-new/')).map((r) => r.split('?')[0]).sort()).toEqual([
      '/results/job-new/coefficients',
      '/results/job-new/errors',
      '/results/job-new/outputs',
      '/results/job-new/selected-features',
      '/results/job-new/stats',
    ]);
    const result = useResultsStore.getState().results[0];
    expect(result.id).toBe('job-new');
    expect(result.jobId).toBe('job-new');
    expect(result.outputs).toHaveLength(2);
    expect(result.modelStats.map((m) => m.model_id)).toEqual(['base_linear_reg']);
    expect(result.timestamp.toISOString()).toBe('2026-11-15T14:43:24.000Z');
    expect(result.config.metrics).toEqual(['rmse']);
    expect(useNavigationStore.getState().mainSection).toBe('dashboard');
    expect(useNavigationStore.getState().dashboardTab).toBe('comparison');
    expect(useWorkflowStore.getState().workflowHistory.map((h) => h.id)).toEqual(['job-new']);

    // The open run is marked, and reopening it again fetches no results.
    await waitFor(() => expect(row).toHaveAttribute('aria-current', 'true'));
    const resultRequests = () => requests.filter((r) => r.startsWith('/results/')).length;
    const before = resultRequests();
    fireEvent.click(within(row).getByRole('button', { name: /^Reopen run of/ }));
    await waitFor(() => expect(within(row).getByRole('button', { name: /^Reopen run of/ })).toBeEnabled());
    expect(resultRequests()).toBe(before);
    expect(useResultsStore.getState().results).toHaveLength(1);
  });

  it('keeps the list and loads nothing when a run cannot be reopened', async () => {
    runsResponder = () => ({ status: 200, body: listResponse({ runs: [run({ job_id: 'job-gone' })], total: 1, stored: 1 }) });
    render(<ExperimentsTab />);
    const row = (await screen.findAllByTestId('experiments-row'))[0];
    fireEvent.click(within(row).getByRole('button', { name: /^Reopen run of/ }));
    await waitFor(() => expect(requests.some((r) => r.startsWith('/results/job-gone/'))).toBe(true));
    await waitFor(() => expect(within(row).getByRole('button', { name: /^Reopen run of/ })).toBeEnabled());
    expect(useResultsStore.getState().results).toEqual([]);
    expect(useNavigationStore.getState().dashboardTab).toBe('experiments');
    expect(screen.getByTestId('experiments-table')).toBeInTheDocument();
  });

  it('shows the empty state with no stored run', async () => {
    runsResponder = () => ({ status: 200, body: listResponse({ runs: [], total: 0, stored: 0 }) });
    render(<ExperimentsTab />);
    expect(await screen.findByText('No Runs Yet')).toBeInTheDocument();
    expect(screen.getByText(/Run a workflow on the Build & Execute page/)).toBeInTheDocument();
    expect(screen.queryByTestId('experiments-table')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Go to Build & Execute' }));
    expect(useNavigationStore.getState().mainSection).toBe('workflow');
    expect(useNavigationStore.getState().workflowTab).toBe('build');
  });

  it('shows the error and retries', async () => {
    let fail = true;
    runsResponder = () =>
      fail ? { status: 500, body: { detail: 'results folder unavailable' } } : { status: 200, body: listResponse() };
    render(<ExperimentsTab />);
    // A server fault shows a plain sentence, never the server's own text.
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('The server ran into a problem and could not finish this request.');
    expect(alert).not.toHaveTextContent('results folder unavailable');
    fail = false;
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByTestId('experiments-table')).toBeInTheDocument();
  });
  it('searches, filters and sorts through the list request', async () => {
    render(<ExperimentsTab />);
    await screen.findByTestId('experiments-table');

    runsResponder = () => ({ status: 200, body: listResponse({ runs: [NEWEST], total: 1, stored: 2 }) });
    fireEvent.change(screen.getByTestId('experiments-search'), { target: { value: 'margins' } });
    await waitFor(() => expect(requests).toContain('/experiments/runs?limit=25&offset=0&q=margins'));
    await waitFor(() =>
      expect(screen.getByTestId('experiments-count')).toHaveTextContent('Runs 1 to 1 of 1 matching (2 stored), newest first.'),
    );

    fireEvent.change(screen.getByTestId('experiments-status'), { target: { value: 'failed' } });
    await waitFor(() => expect(requests).toContain('/experiments/runs?limit=25&offset=0&q=margins&status=failed'));
    fireEvent.change(screen.getByTestId('experiments-fit-mode'), { target: { value: 'nested' } });
    await waitFor(() =>
      expect(requests).toContain('/experiments/runs?limit=25&offset=0&q=margins&status=failed&fit_mode=nested'),
    );

    // A column header sorts; a second click reverses it; the header says which.
    const models = screen.getByRole('columnheader', { name: /Models/ });
    expect(models).toHaveAttribute('aria-sort', 'none');
    expect(screen.getByRole('columnheader', { name: /When/ })).toHaveAttribute('aria-sort', 'descending');
    fireEvent.click(within(models).getByRole('button'));
    await waitFor(() => expect(requests.at(-1)).toMatch(/&sort=n_models$/));
    await waitFor(() => expect(screen.getByRole('columnheader', { name: /Models/ })).toHaveAttribute('aria-sort', 'descending'));
    fireEvent.click(within(screen.getByRole('columnheader', { name: /Models/ })).getByRole('button'));
    await waitFor(() => expect(requests.at(-1)).toMatch(/&sort=n_models&order=asc$/));

    // Nothing matching is said in words, with a way back.
    runsResponder = (url) =>
      url.searchParams.get('q')
        ? { status: 200, body: listResponse({ runs: [], total: 0, stored: 2 }) }
        : { status: 200, body: listResponse() };
    fireEvent.change(screen.getByTestId('experiments-search'), { target: { value: 'zzz' } });
    expect(await screen.findByText('No run matches the search and filters.')).toBeInTheDocument();
    expect(screen.queryByText('No Runs Yet')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Clear search and filters' }));
    await waitFor(() => expect(screen.getAllByTestId('experiments-row')).toHaveLength(2));
    expect(screen.getByTestId('experiments-search')).toHaveValue('');
  });

  it('names a run on the server and shows the stored name', async () => {
    render(<ExperimentsTab />);
    const row = (await screen.findAllByTestId('experiments-row'))[0];
    const when = new Date(NEWEST.ran_at).toLocaleString();
    fireEvent.click(within(row).getByRole('button', { name: `Name run of ${when}` }));
    const field = within(row).getByRole('textbox', { name: `Name for run of ${when}` });
    expect(field).toHaveAttribute('maxlength', '80');
    fireEvent.change(field, { target: { value: '  Baseline  ' } });
    fireEvent.click(within(row).getByRole('button', { name: 'Save the name' }));

    await waitFor(() => expect(within(row).getByTestId('experiments-name')).toHaveTextContent('Baseline'));
    expect(requests).toContain('/experiments/runs/job-new/name');
    expect(nameBodies).toEqual([{ name: '  Baseline  ' }]);
    // The shared label reads the same name.
    expect(useRunIdentityStore.getState().identities['job-new'].name).toBe('Baseline');
    expect(within(row).getByRole('button', { name: `Rename run of ${when}` })).toBeInTheDocument();
  });

  it('compares the two ticked runs side by side', async () => {
    render(<ExperimentsTab />);
    const rows = await screen.findAllByTestId('experiments-row');
    const compare = screen.getByTestId('experiments-compare');
    expect(compare).toBeDisabled();
    expect(compare).toHaveTextContent('Compare selected (0 of 2)');
    fireEvent.click(within(rows[0]).getByRole('checkbox'));
    expect(compare).toBeDisabled();
    fireEvent.click(within(rows[1]).getByRole('checkbox'));
    expect(compare).toBeEnabled();
    expect(screen.queryByTestId('run-compare')).not.toBeInTheDocument();
    fireEvent.click(compare);

    const panel = await screen.findByTestId('run-compare');
    await waitFor(() => expect(requests).toContain('/experiments/compare?a=job-new&b=job-old'));
    const metrics = await within(panel).findByTestId('run-compare-metrics');
    const rmse = within(metrics).getAllByRole('row').find((r) => r.getAttribute('data-metric') === 'rmse')!;
    expect(rmse).toHaveTextContent('lower is better');
    expect(rmse).toHaveTextContent('base_linear_reg, holdout');
    expect(rmse).toHaveTextContent('Run A is better');
    const r2 = within(metrics).getAllByRole('row').find((r) => r.getAttribute('data-metric') === 'r_squared')!;
    expect(r2).toHaveTextContent('No score');
    expect(r2).toHaveTextContent('Not ranked: one run has no score');
    expect(within(panel).getByTestId('run-compare-note')).toHaveTextContent(
      'These runs differ in data file. Scores on different data or outcomes are not like for like.',
    );
    const setup = within(panel).getByTestId('run-compare-setup');
    expect(within(setup).getByRole('row', { name: /^Data file/ })).toHaveTextContent('margins.csvNot recorded');

    fireEvent.click(within(panel).getByRole('button', { name: 'Close the comparison' }));
    expect(screen.queryByTestId('run-compare')).not.toBeInTheDocument();
  });

  it('puts the dataset of a reopened run on the Data tab', async () => {
    useWorkflowStore.getState().setDataConfig({ selectedFileId: 'another-file' });
    render(<ExperimentsTab />);
    const row = (await screen.findAllByTestId('experiments-row'))[0];
    fireEvent.click(within(row).getByRole('button', { name: /^Reopen run of/ }));

    await waitFor(() => expect(useNavigationStore.getState().dashboardTab).toBe('comparison'));
    expect(requests).toContain('/experiments/runs/job-new/config');
    const workflow = useWorkflowStore.getState();
    expect(workflow.dataConfig.selectedFileId).toBe('file-1');
    expect(workflow.getSelectedFile()?.name).toBe('margins.csv');
    expect(workflow.getSelectedFile()?.parsedData?.columns).toEqual(['date', 'y', 'x1']);
    // The roles the run stored are set on the freshly loaded dataset.
    expect(workflow.dataConfig.outcomeColumn).toBe('y');
    expect(workflow.dataConfig.dateColumn).toBe('date');
  });

  it('leaves the Data tab alone when the run did not record its data file', async () => {
    configResponder = (jobId) => ({
      status: 200,
      body: runConfig({ job_id: jobId, data_file_id: null, data_file_name: null, data_file_available: false, builder_state: null, config: null }),
    });
    useWorkflowStore.getState().setDataConfig({ selectedFileId: 'another-file' });
    render(<ExperimentsTab />);
    const row = (await screen.findAllByTestId('experiments-row'))[0];
    fireEvent.click(within(row).getByRole('button', { name: /^Reopen run of/ }));
    await waitFor(() => expect(useNavigationStore.getState().dashboardTab).toBe('comparison'));
    expect(useWorkflowStore.getState().dataConfig.selectedFileId).toBe('another-file');
    expect(requests.some((r) => r.startsWith('/data/preview/'))).toBe(false);
  });

  it('loads a run\'s settings into the builder after a confirmation', async () => {
    render(<ExperimentsTab />);
    const row = (await screen.findAllByTestId('experiments-row'))[0];
    fireEvent.click(within(row).getByRole('button', { name: /^Load settings of run of/ }));
    // Nothing is replaced until the user says so.
    const confirm = within(row).getByRole('group', { name: "Replace the builder's settings?" });
    expect(requests.some((r) => r.endsWith('/config'))).toBe(false);
    fireEvent.click(within(confirm).getByRole('button', { name: 'Cancel' }));
    expect(useWorkflowStore.getState().recipes.map((r) => r.formula)).not.toContain('y ~ x1');

    fireEvent.click(within(row).getByRole('button', { name: /^Load settings of run of/ }));
    fireEvent.click(within(row).getByRole('button', { name: 'Replace' }));
    await waitFor(() => expect(useNavigationStore.getState().mainSection).toBe('workflow'));
    expect(useNavigationStore.getState().workflowTab).toBe('build');

    const workflow = useWorkflowStore.getState();
    expect(workflow.dataConfig.selectedFileId).toBe('file-1');
    expect(workflow.dataConfig.outcomeColumn).toBe('y');
    expect(workflow.dataConfig.trainTestSplit).toBe(0.7);
    expect(workflow.recipes.map((r) => [r.name, r.formula])).toEqual([['Lagged', 'y ~ x1']]);
    expect(workflow.models.map((m) => [m.name, m.type])).toEqual([['Ridge', 'linear_reg']]);
    expect(workflow.workflowSetConfig.metrics).toEqual(['mae']);
    // The run's results were not opened by loading its settings.
    expect(useResultsStore.getState().results).toEqual([]);
  });

  it('restores only the dataset of a run saved without its settings', async () => {
    configResponder = (jobId) => ({ status: 200, body: runConfig({ job_id: jobId, builder_state: null }) });
    render(<ExperimentsTab />);
    const row = (await screen.findAllByTestId('experiments-row'))[0];
    const recipesBefore = useWorkflowStore.getState().recipes;
    fireEvent.click(within(row).getByRole('button', { name: /^Load settings of run of/ }));
    fireEvent.click(within(row).getByRole('button', { name: 'Replace' }));
    await waitFor(() => expect(useWorkflowStore.getState().dataConfig.selectedFileId).toBe('file-1'));
    await waitFor(() => expect(within(row).getByRole('button', { name: /^Load settings of run of/ })).toBeEnabled());
    expect(useWorkflowStore.getState().recipes.map((r) => r.formula)).toEqual(recipesBefore.map((r) => r.formula));
    expect(useNavigationStore.getState().mainSection).toBe('dashboard');
  });

  it('leaves the builder unchanged when the run\'s dataset is gone', async () => {
    configResponder = (jobId) => ({ status: 200, body: runConfig({ job_id: jobId, data_file_available: false }) });
    useWorkflowStore.getState().setDataConfig({ selectedFileId: 'another-file' });
    render(<ExperimentsTab />);
    const row = (await screen.findAllByTestId('experiments-row'))[0];
    fireEvent.click(within(row).getByRole('button', { name: /^Load settings of run of/ }));
    fireEvent.click(within(row).getByRole('button', { name: 'Replace' }));
    await waitFor(() => expect(requests).toContain('/experiments/runs/job-new/config'));
    await waitFor(() => expect(within(row).getByRole('button', { name: /^Load settings of run of/ })).toBeEnabled());
    expect(useWorkflowStore.getState().dataConfig.selectedFileId).toBe('another-file');
    expect(useWorkflowStore.getState().recipes.map((r) => r.formula)).not.toContain('y ~ x1');
  });
});

describe('Run label', () => {
  it('shows nothing with no open run', () => {
    const { container } = render(<RunLabel />);
    expect(container).toBeEmptyDOMElement();
  });

  it('names the open run by its name, data file and time, the same wording as the run history', async () => {
    render(<ExperimentsTab />);
    const row = (await screen.findAllByTestId('experiments-row'))[0];
    fireEvent.click(within(row).getByRole('button', { name: /^Reopen run of/ }));
    await waitFor(() => expect(useResultsStore.getState().activeResultId).toBe('job-new'));
    cleanup();

    useRunIdentityStore.getState().setName('job-new', 'Baseline');
    render(<RunLabel />);
    const time = formatRunTime(NEWEST.ran_at);
    expect(screen.getByTestId('run-label-text')).toHaveTextContent(`Baseline · margins.csv · ${time}`);
    expect(screen.getByTestId('run-label')).toHaveTextContent('1 model');
    // Known from the list: the label asked the server for nothing.
    expect(requests).not.toContain('/experiments/runs/job-new');
  });

  it('looks a run up once when the run history has not listed it', async () => {
    render(<ExperimentsTab />);
    const row = (await screen.findAllByTestId('experiments-row'))[0];
    fireEvent.click(within(row).getByRole('button', { name: /^Reopen run of/ }));
    await waitFor(() => expect(useResultsStore.getState().activeResultId).toBe('job-new'));
    cleanup();
    resetRunIdentities();

    const first = render(<RunLabel />);
    await waitFor(() => expect(screen.getByTestId('run-label-text')).toHaveTextContent(/^Stored name · margins.csv/));
    first.unmount();
    render(<RunLabel />);
    expect(requests.filter((r) => r === '/experiments/runs/job-new')).toHaveLength(1);
  });
});
