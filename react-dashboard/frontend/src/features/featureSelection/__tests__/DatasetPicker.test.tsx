import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { EdaResponse } from '../../../api/featureSelection';
import type { SavedDataset } from '../../../api/datasets';
import { useWorkflowStore, type UploadedFile } from '../../../store/workflowStore';
import { DatasetPicker } from '../DatasetPicker';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { WORKFLOW_SOURCE_LABEL, applicableRoles, buildDatasetSources } from '../helpers';

const SAVED: SavedDataset[] = [
  {
    file_id: 'saved-1',
    name: 'margins',
    original_filename: 'margins.csv',
    saved_at: '2026-11-01T10:00:00Z',
    rows: 500,
    columns: 6,
    column_names: ['date', 'y', 'x1'],
    file_size_bytes: 1000,
    column_roles: [
      { column: 'y', role: 'outcome' },
      { column: 'date', role: 'date' },
    ],
  },
];

const EXAMPLES = [
  {
    name: 'preem',
    display_name: 'Preem',
    description: 'Monthly refinery margin drivers',
    rows: 57,
    columns: 20,
    difficulty: 'intermediate',
    use_case: 'margin forecasting',
    has_groups: false,
    default_outcome: 'target',
    default_date: 'date',
    default_group: null,
  },
];

function file(id: string, name: string, extra: Partial<UploadedFile> = {}): UploadedFile {
  return { id, name, size: 10, rows: 40, columns: 3, status: 'ready', uploadedAt: new Date(0), ...extra };
}

function eda(columns: Array<[string, 'numeric' | 'datetime' | 'categorical']>): EdaResponse {
  return {
    rows: 40,
    columns: columns.map(([name, role]) => ({
      name,
      dtype: role,
      role,
      n_missing: 0,
      pct_missing: 0,
      n_unique: 40,
      mean: null,
      std: null,
      min: null,
      max: null,
      skew: null,
      histogram: null,
    })),
    correlation: null,
    vif: null,
    warnings: [],
  };
}

interface Call {
  url: string;
  method: string;
}

function installFetch() {
  const calls: Call[] = [];
  const json = (body: unknown) =>
    Promise.resolve(new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } }));
  vi.stubGlobal(
    'fetch',
    vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, method: init?.method ?? 'GET' });
      if (url.endsWith('/data/datasets')) return json(SAVED);
      if (url.endsWith('/data/sample-datasets')) return json(EXAMPLES);
      if (url.endsWith('/data/samples/preem/load')) return json({ file_id: 'example-file', filename: 'preem.csv', rows: 57, columns: [], preview: [] });
      if (url.endsWith('/data/datasets/saved-1/load')) return json({ file_id: 'saved-1', filename: 'margins.csv', rows: 500, columns: [], preview: [] });
      return Promise.resolve(new Response('{}', { status: 404 }));
    }),
  );
  return calls;
}

function setWorkflow(files: UploadedFile[], selectedFileId: string | null, roles: Array<{ column: string; role: 'outcome' | 'date' | 'group' }> = []) {
  useWorkflowStore.setState((s) => ({
    files,
    dataConfig: {
      ...s.dataConfig,
      selectedFileId,
      columnRoles: roles,
      outcomeColumn: roles.find((r) => r.role === 'outcome')?.column ?? null,
      dateColumn: roles.find((r) => r.role === 'date')?.column ?? null,
      groupColumn: roles.find((r) => r.role === 'group')?.column ?? null,
    },
  }));
}

const picker = () => screen.getByTestId('fs-source-select') as HTMLSelectElement;
const groupLabels = () => Array.from(picker().querySelectorAll('optgroup')).map((g) => g.label);

describe('DatasetPicker sources', () => {
  let calls: Call[];
  beforeEach(() => {
    useFeatureSelectionStore.getState().resetAll();
    useFeatureSelectionStore.setState({ pageUploads: [], defaultSourceTried: false });
    setWorkflow([], null);
    calls = installFetch();
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('lists the Data tab dataset, uploads, examples and saved datasets, in that order', async () => {
    setWorkflow([file('wf-1', 'loaded.csv'), file('wf-2', 'other.csv'), file('file-123-local', 'offline.csv')], 'wf-1');
    render(<DatasetPicker />);
    await waitFor(() => expect(groupLabels()).toEqual(['Data tab', 'Uploaded this session', 'Example datasets', 'Saved datasets']));
    const labels = Array.from(picker().options).map((o) => o.textContent);
    expect(labels).toEqual([
      'Choose a dataset...',
      `${WORKFLOW_SOURCE_LABEL}: loaded.csv (40 rows)`,
      'other.csv (40 rows)',
      'preem.csv (57 rows)',
      'margins (500 rows)',
    ]);
    expect(screen.getByLabelText(/upload csv or parquet/i)).toBeInTheDocument();
  });

  it('starts from the Data tab dataset on a first visit and prefills its roles, leaving the workflow alone', async () => {
    setWorkflow([file('wf-1', 'loaded.csv')], 'wf-1', [
      { column: 'sales', role: 'outcome' },
      { column: 'day', role: 'date' },
      { column: 'store', role: 'group' },
    ]);
    const before = useWorkflowStore.getState().dataConfig;
    render(<DatasetPicker />);
    await waitFor(() => expect(useFeatureSelectionStore.getState().fileId).toBe('wf-1'));
    expect(picker().value).toBe('workflow');
    useFeatureSelectionStore.getState().setEda(eda([['day', 'datetime'], ['sales', 'numeric'], ['x', 'numeric'], ['store', 'categorical']]));
    const s = useFeatureSelectionStore.getState();
    expect([s.outcome, s.dateColumn, s.groupColumn]).toEqual(['sales', 'day', 'store']);
    await waitFor(() => expect((screen.getByTestId('fs-outcome-select') as HTMLSelectElement).value).toBe('sales'));
    expect(useWorkflowStore.getState().dataConfig).toBe(before);
    expect(useWorkflowStore.getState().files.map((f) => f.id)).toEqual(['wf-1']);
  });

  it('does not replace a dataset the page already has, nor re-apply the default after a reset', async () => {
    setWorkflow([file('wf-1', 'loaded.csv')], 'wf-1');
    useFeatureSelectionStore.getState().setDataset({ fileId: 'mine', fileName: 'mine.csv' });
    const first = render(<DatasetPicker />);
    await waitFor(() => expect(picker().options.length).toBeGreaterThan(2));
    expect(useFeatureSelectionStore.getState().fileId).toBe('mine');
    first.unmount();
    useFeatureSelectionStore.getState().resetAll();
    render(<DatasetPicker />);
    await waitFor(() => expect(picker().options.length).toBeGreaterThan(2));
    expect(useFeatureSelectionStore.getState().fileId).toBeNull();
    expect(picker().value).toBe('');
  });

  it('has no Data tab entry and no default when nothing is loaded there', async () => {
    render(<DatasetPicker />);
    await waitFor(() => expect(groupLabels()).toEqual(['Example datasets', 'Saved datasets']));
    expect(useFeatureSelectionStore.getState().fileId).toBeNull();
  });

  it('loads a bundled example through the Data tab route and takes its declared roles', async () => {
    render(<DatasetPicker />);
    await waitFor(() => expect(groupLabels()).toContain('Example datasets'));
    fireEvent.change(picker(), { target: { value: 'example:preem.csv' } });
    await waitFor(() => expect(useFeatureSelectionStore.getState().fileId).toBe('example-file'));
    expect(calls.some((c) => c.method === 'POST' && c.url.endsWith('/data/samples/preem/load'))).toBe(true);
    expect(useFeatureSelectionStore.getState().fileName).toBe('preem.csv');
    useFeatureSelectionStore.getState().setEda(eda([['date', 'datetime'], ['target', 'numeric'], ['x', 'numeric']]));
    const s = useFeatureSelectionStore.getState();
    expect([s.outcome, s.dateColumn, s.groupColumn]).toEqual(['target', 'date', null]);
    expect(useWorkflowStore.getState().files).toEqual([]);
    expect(useWorkflowStore.getState().dataConfig.selectedFileId).toBeNull();
  });

  it('uses another uploaded file by its id without a server call, and a saved dataset after loading it', async () => {
    setWorkflow([file('wf-1', 'loaded.csv'), file('wf-2', 'other.csv')], 'wf-1');
    render(<DatasetPicker />);
    await waitFor(() => expect(groupLabels()).toContain('Saved datasets'));
    const posts = () => calls.filter((c) => c.method === 'POST').length;
    fireEvent.change(picker(), { target: { value: 'upload:wf-2' } });
    await waitFor(() => expect(useFeatureSelectionStore.getState().fileId).toBe('wf-2'));
    expect(posts()).toBe(0);
    fireEvent.change(picker(), { target: { value: 'saved-1' } });
    expect(picker().value).toBe('saved-1');
    await waitFor(() => expect(useFeatureSelectionStore.getState().fileId).toBe('saved-1'));
    expect(calls.some((c) => c.url.endsWith('/data/datasets/saved-1/load'))).toBe(true);
    expect(picker().value).toBe('saved-1');
    useFeatureSelectionStore.getState().setEda(eda([['date', 'datetime'], ['y', 'numeric']]));
    expect(useFeatureSelectionStore.getState().outcome).toBe('y');
    expect(useWorkflowStore.getState().dataConfig.selectedFileId).toBe('wf-1');
  });
});

describe('dataset source helpers', () => {
  it('lists a page upload once, even when the Data tab holds the same file', () => {
    const sources = buildDatasetSources({
      files: [file('a', 'a.csv'), file('b', 'b.csv', { status: 'processing' })],
      selectedFileId: null,
      workflowRoles: {},
      pageUploads: [
        { id: 'a', name: 'a.csv', rows: 40 },
        { id: 'c', name: 'c.csv', rows: null },
      ],
      examples: [],
      saved: [],
    });
    expect(sources.workflow).toBeNull();
    expect(sources.uploads.map((o) => [o.key, o.label])).toEqual([
      ['upload:a', 'a.csv (40 rows)'],
      ['upload:c', 'c.csv'],
    ]);
  });

  it('drops role hints the profiled columns cannot take', () => {
    const profile = eda([['date', 'datetime'], ['y', 'numeric'], ['region', 'categorical']]);
    expect(applicableRoles(profile, { outcome: 'region', date: 'y', group: 'region' })).toEqual({
      outcome: null,
      dateColumn: null,
      groupColumn: 'region',
    });
    expect(applicableRoles(profile, { outcome: 'missing', date: 'date' })).toEqual({
      outcome: null,
      dateColumn: 'date',
      groupColumn: null,
    });
    expect(applicableRoles(profile, null)).toEqual({ outcome: null, dateColumn: null, groupColumn: null });
  });
});
