/**
 * C11 regression — reload rehydration.
 *
 * After a page reload, `persist` restores `dataConfig.selectedFileId` and
 * `files` metadata from localStorage, but `parsedData` is deliberately
 * stripped (see `partialize` in workflowStore.ts — it's too large for
 * localStorage). Previously nothing automatically re-fetched it unless the
 * user happened to land on the Data tab (whose own hydration effect lives in
 * DataUploadSection.tsx) or clicked the manual "Reload data" button on the
 * Build tab — so a reload landing on any other tab showed a dead "No data
 * loaded" state with no recovery path.
 *
 * `rehydrateDataset` (wired into `onRehydrateStorage`) fixes this at the
 * store level: it fires once, automatically, right after the persisted
 * store finishes hydrating — independent of which tab is mounted.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { useWorkflowStore, type UploadedFile } from '../workflowStore';

const STORAGE_KEY = 'workflow-storage';

function staleFile(id: string): UploadedFile {
  return {
    id,
    name: 'sales.csv',
    size: 2048,
    rows: 100,
    columns: 2,
    status: 'ready',
    uploadedAt: new Date('2026-01-01T00:00:00.000Z'),
    // parsedData intentionally absent — mirrors what `partialize` persists.
  };
}

describe('C11: rehydrateDataset action', () => {
  const realFetch = global.fetch;

  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
  });

  afterEach(() => {
    global.fetch = realFetch;
    vi.restoreAllMocks();
    localStorage.clear();
  });

  it('does nothing when there is no selected file id', async () => {
    const fetchMock = vi.fn();
    global.fetch = fetchMock as unknown as typeof fetch;

    await useWorkflowStore.getState().rehydrateDataset();

    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('does nothing when the selected file already has parsedData', async () => {
    const fetchMock = vi.fn();
    global.fetch = fetchMock as unknown as typeof fetch;

    useWorkflowStore.setState({
      files: [{
        ...staleFile('file-loaded'),
        parsedData: { columns: ['x'], data: [], dtypes: {}, columnInfo: [], rowCount: 0, parseErrors: [] },
      }],
      dataConfig: { ...useWorkflowStore.getState().dataConfig, selectedFileId: 'file-loaded' },
    });

    await useWorkflowStore.getState().rehydrateDataset();

    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('re-fetches columns/preview for a persisted file id whose parsedData was stripped', async () => {
    useWorkflowStore.setState({
      files: [staleFile('file-abc')],
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        selectedFileId: 'file-abc',
        outcomeColumn: 'sales',
        dateColumn: 'date',
        columnRoles: [{ column: 'date', role: 'date' }, { column: 'sales', role: 'outcome' }],
      },
    });

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      expect(String(input)).toContain('/data/preview/file-abc');
      return new Response(
        JSON.stringify({
          rows: 2,
          columns: [
            { name: 'date', dtype: 'datetime64[ns]', nullable: false, unique_count: 2, sample_values: ['2024-01-01'] },
            { name: 'sales', dtype: 'float64', nullable: false, unique_count: 2, sample_values: [1.5] },
          ],
          preview: [{ date: '2024-01-01', sales: 1.5 }],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    await useWorkflowStore.getState().rehydrateDataset();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const state = useWorkflowStore.getState();
    const file = state.files.find((f) => f.id === 'file-abc');
    expect(file?.parsedData).toBeDefined();
    expect(file?.parsedData?.columns).toEqual(['date', 'sales']);
    expect(file?.parsedData?.rowCount).toBe(2);
    // Roles/config are left untouched on a successful rehydrate.
    expect(state.dataConfig.selectedFileId).toBe('file-abc');
    expect(state.dataConfig.outcomeColumn).toBe('sales');
  });

  it('clears the stale dataset/roles config when the backend 404s the persisted file', async () => {
    useWorkflowStore.setState({
      files: [staleFile('file-gone')],
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        selectedFileId: 'file-gone',
        outcomeColumn: 'sales',
      },
    });

    global.fetch = vi.fn(async () => new Response('not found', { status: 404 })) as unknown as typeof fetch;

    await useWorkflowStore.getState().rehydrateDataset();

    const state = useWorkflowStore.getState();
    expect(state.files.find((f) => f.id === 'file-gone')).toBeUndefined();
    expect(state.dataConfig.selectedFileId).toBeNull();
    expect(state.dataConfig.outcomeColumn).toBeNull();
  });

  it('leaves state untouched on a transient (non-404) fetch failure', async () => {
    useWorkflowStore.setState({
      files: [staleFile('file-transient')],
      dataConfig: { ...useWorkflowStore.getState().dataConfig, selectedFileId: 'file-transient' },
    });

    global.fetch = vi.fn(async () => new Response('boom', { status: 500 })) as unknown as typeof fetch;

    await useWorkflowStore.getState().rehydrateDataset();

    const state = useWorkflowStore.getState();
    // Still there, still selected, still no parsedData — untouched so the
    // manual "Reload data" button / per-tab effect can retry later.
    expect(state.dataConfig.selectedFileId).toBe('file-transient');
    expect(state.files.find((f) => f.id === 'file-transient')?.parsedData).toBeUndefined();
  });
});

describe('C11: onRehydrateStorage wiring (simulated app-mount reload)', () => {
  const realFetch = global.fetch;

  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
    localStorage.clear();
  });

  afterEach(() => {
    global.fetch = realFetch;
    vi.restoreAllMocks();
    localStorage.clear();
  });

  it('automatically triggers rehydrateDataset when the persisted store rehydrates', async () => {
    // Seed localStorage exactly as `persist` would have written it before a
    // reload: file metadata present, parsedData absent.
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        state: {
          files: [staleFile('file-reload')],
          dataConfig: {
            selectedFileId: 'file-reload',
            columnRoles: [],
            dateColumn: null,
            outcomeColumn: 'sales',
            groupColumn: null,
            excludedGroups: [],
            trainTestSplit: 0.8,
            splitType: 'time',
            nanHandling: {
              enabled: false, strategy: 'none', targetNanCount: 0, targetNanPercent: 0,
              trailingNanCount: 0, scatteredNanCount: 0, maxActualDate: null, affectedGroups: [],
            },
          },
        },
        version: 0,
      })
    );

    global.fetch = vi.fn(async () =>
      new Response(
        JSON.stringify({
          rows: 1,
          columns: [{ name: 'sales', dtype: 'float64', nullable: false, unique_count: 1, sample_values: [1] }],
          preview: [{ sales: 1 }],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    ) as unknown as typeof fetch;

    // Simulates the browser reload: `persist` reads localStorage and restores
    // the store — this is what runs automatically on app mount.
    await useWorkflowStore.persist.rehydrate();

    // `onRehydrateStorage` kicks off `rehydrateDataset()` without awaiting it
    // (fire-and-forget), so poll briefly for the async fetch to land.
    await vi.waitFor(() => {
      const file = useWorkflowStore.getState().files.find((f) => f.id === 'file-reload');
      expect(file?.parsedData).toBeDefined();
    });

    const file = useWorkflowStore.getState().files.find((f) => f.id === 'file-reload');
    expect(file?.parsedData?.columns).toEqual(['sales']);
  });
});
