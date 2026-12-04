/**
 * ReportsTab tests: export gating, the PDF print flow, print mode, template
 * wiring and the group selector.
 *
 * The HTML export, which is built in the browser from the report's tiles, is
 * covered with the real tile grid in ReportsTabHtmlExport.test.tsx.
 *
 * Only the network (`fetch`) and the toast helper are replaced. The real
 * resultsStore and reportTileStore run. Child tile components are stubbed so
 * the test targets the tab's own wiring, not the grid internals.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, fireEvent, act } from '@testing-library/react';
import '@testing-library/jest-dom';

// No export on this tab talks to the server: every test asserts that.
const exportDashboardSnapshot = vi.fn(() => Promise.reject(new Error('no network in this test')));
vi.stubGlobal('fetch', exportDashboardSnapshot);

// Toast helper — assert the user-facing messaging without rendering toasts.
const toastError = vi.fn();
const toastSuccess = vi.fn();
vi.mock('../../../components/ui/toastStore', () => ({
  toast: {
    error: (...a: unknown[]) => toastError(...a),
    success: (...a: unknown[]) => toastSuccess(...a),
    warning: vi.fn(),
    info: vi.fn(),
  },
}));

// Stub the heavy tile children so the tab renders without the workflow store /
// chart machinery. Their behaviour is covered by their own suites.
vi.mock('../../../components/reports/TileGrid', () => ({
  TileGrid: () => <div data-testid="tile-grid" />,
}));
vi.mock('../../../components/reports/TemplateGallery', () => ({
  TemplateGallery: ({ onSelect }: { onSelect: (n: string) => void }) => (
    <button data-testid="pick-executive" onClick={() => onSelect('executive_summary')}>
      pick executive
    </button>
  ),
}));

import { ReportsTab } from '../ReportsTab';
import { useResultsStore } from '../../../store/resultsStore';
import { useReportTileStore } from '../../../store/reportTileStore';
import { REPORTS_GROUP_FILTER_ID, useReportFilterStore } from '../../../store/reportFilterStore';
import type { WorkflowResult } from '../../../types/modelResults';

// ---------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------
function baseResult(overrides: Partial<WorkflowResult> & { id: string }): WorkflowResult {
  return {
    name: 'Run',
    timestamp: new Date(),
    outputs: [],
    coefficients: [],
    stats: [],
    modelStats: [
      { model_id: 'm1', model: 'linear', wflow_id: 'w1', test_rmse: 0.5, test_rsq: 0.9 },
    ],
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: { workflows: ['w1'], groups: [], models: ['m1'], modelTypes: [], modelGroups: [], splits: ['test'] },
    ...overrides,
  } as WorkflowResult;
}

function seedResult(result: WorkflowResult) {
  act(() => {
    const store = useResultsStore.getState();
    store.addResult(result);
    store.setActiveResult(result.id);
  });
}

function resetStores() {
  act(() => {
    useResultsStore.getState().clearResults();
    useReportTileStore.getState().applyTemplate('blank');
    useReportTileStore.getState().setPrintMode(false);
  });
}

function openExportMenu() {
  // The top-level Export dropdown trigger has the chevron; it's the button
  // whose text content includes "Export".
  const triggers = screen.getAllByRole('button');
  const exportBtn = triggers.find((b) => /Export/.test(b.textContent || '') && !/HTML|PDF|PowerPoint/.test(b.textContent || ''));
  expect(exportBtn).toBeTruthy();
  act(() => {
    fireEvent.click(exportBtn!);
  });
}

beforeEach(() => {
  resetStores();
  exportDashboardSnapshot.mockClear();
  toastError.mockClear();
  toastSuccess.mockClear();
});

describe('ReportsTab — export gating', () => {
  it('use-case (7): no active result → Export button disabled, no network on click', () => {
    render(<ReportsTab />);

    const triggers = screen.getAllByRole('button');
    const exportBtn = triggers.find((b) => /Export/.test(b.textContent || ''));
    expect(exportBtn).toBeTruthy();
    expect(exportBtn).toBeDisabled();

    // The "Run a workflow" warning banner is shown.
    expect(screen.getByText(/Run a workflow to populate tiles/i)).toBeInTheDocument();

    // Force-click (disabled buttons ignore real clicks, but assert no fetch fired).
    fireEvent.click(exportBtn!);
    expect(exportDashboardSnapshot).not.toHaveBeenCalled();
  });

  it('use-case (8): imported result can STILL produce a PDF via the print flow (no backend, no error)', () => {
    vi.useFakeTimers();
    seedResult(baseResult({ id: 'import_2', isImported: true }));
    const printSpy = vi.spyOn(window, 'print').mockImplementation(() => {});
    render(<ReportsTab />);

    openExportMenu();
    act(() => {
      fireEvent.click(screen.getByText('PDF (Print)'));
    });

    // Print mode engages immediately; the deferred print fires on the timer.
    expect(useReportTileStore.getState().printMode).toBe(true);
    act(() => {
      vi.runAllTimers();
    });

    expect(printSpy).toHaveBeenCalledTimes(1);
    // No server-side export, and no "unavailable" error toast for the PDF path.
    expect(exportDashboardSnapshot).not.toHaveBeenCalled();
    expect(toastError).not.toHaveBeenCalled();
    expect(useReportTileStore.getState().printMode).toBe(false);

    printSpy.mockRestore();
    vi.useRealTimers();
  });

  it('use-case (9): the export menu offers HTML and PDF only — PowerPoint was removed', () => {
    seedResult(baseResult({ id: 'menu_1', jobId: 'menu_1' }));
    render(<ReportsTab />);

    openExportMenu();

    expect(screen.getByText('HTML')).toBeInTheDocument();
    expect(screen.getByText('PDF (Print)')).toBeInTheDocument();
    expect(screen.queryByText('PowerPoint')).not.toBeInTheDocument();
  });

});

describe('ReportsTab — PDF export', () => {
  it('use-case (9): PDF goes through the client-side print flow, not a network export', () => {
    vi.useFakeTimers();
    seedResult(baseResult({ id: 'job_pdf', jobId: 'job_pdf' }));
    const printSpy = vi.spyOn(window, 'print').mockImplementation(() => {});
    render(<ReportsTab />);

    openExportMenu();
    act(() => {
      fireEvent.click(screen.getByText('PDF (Print)'));
    });
    act(() => {
      vi.runAllTimers();
    });

    expect(printSpy).toHaveBeenCalledTimes(1);
    // PDF never touches the server-side export endpoint.
    expect(exportDashboardSnapshot).not.toHaveBeenCalled();

    printSpy.mockRestore();
    vi.useRealTimers();
  });

});

describe('ReportsTab — print mode', () => {
  it('use-case (9): print sets printMode true then resets to false after print()', async () => {
    vi.useFakeTimers();
    seedResult(baseResult({ id: 'job_print', jobId: 'job_print' }));
    const printSpy = vi.spyOn(window, 'print').mockImplementation(() => {});

    render(<ReportsTab />);
    const printBtn = screen.getByTitle('Print-friendly view');

    act(() => {
      fireEvent.click(printBtn);
    });
    // Immediately after click, printMode is true.
    expect(useReportTileStore.getState().printMode).toBe(true);

    // Run the deferred print + reset.
    act(() => {
      vi.runAllTimers();
    });
    expect(printSpy).toHaveBeenCalledTimes(1);
    expect(useReportTileStore.getState().printMode).toBe(false);

    printSpy.mockRestore();
    vi.useRealTimers();
  });

  it('resets printMode even if window.print() throws (try/finally guard)', () => {
    vi.useFakeTimers();
    seedResult(baseResult({ id: 'job_print2', jobId: 'job_print2' }));
    const printSpy = vi.spyOn(window, 'print').mockImplementation(() => {
      throw new Error('print unavailable');
    });

    render(<ReportsTab />);
    fireEvent.click(screen.getByTitle('Print-friendly view'));
    expect(useReportTileStore.getState().printMode).toBe(true);

    // The throw inside the timer callback must not leave printMode stuck true.
    act(() => {
      // The callback throws; assert it propagates but the finally still ran.
      expect(() => vi.runAllTimers()).toThrow(/print unavailable/);
    });
    expect(useReportTileStore.getState().printMode).toBe(false);

    printSpy.mockRestore();
    vi.useRealTimers();
  });
});

describe('ReportsTab — template wiring', () => {
  it('selecting a template via the gallery applies it to the store', () => {
    seedResult(baseResult({ id: 'job_tmpl', jobId: 'job_tmpl' }));
    render(<ReportsTab />);

    fireEvent.click(screen.getByTestId('pick-executive'));

    expect(useReportTileStore.getState().activeTemplate).toBe('executive_summary');
    expect(useReportTileStore.getState().tiles.length).toBeGreaterThan(0);
  });
});

describe('ReportsTab — group selector', () => {
  const grouped = (id: string, groups: string[]) =>
    baseResult({
      id,
      jobId: id,
      filterOptions: { workflows: ['w1'], groups, models: ['m1'], modelTypes: [], modelGroups: [], splits: ['test'] },
    });
  const selector = () => screen.queryByLabelText('Filter report by group') as HTMLSelectElement | null;
  const selectGroups = (values: string[]) =>
    act(() => {
      useReportFilterStore.getState().setFilter(REPORTS_GROUP_FILTER_ID, {
        tileId: REPORTS_GROUP_FILTER_ID,
        filterType: 'group',
        selectedValues: values,
      });
    });

  beforeEach(() => {
    act(() => {
      useReportFilterStore.getState().clearAllFilters();
    });
  });

  it('is absent on a run without groups ("global" is not a group)', () => {
    seedResult(grouped('job_single', ['global']));
    const { unmount } = render(<ReportsTab />);
    expect(selector()).toBeNull();
    unmount();

    resetStores();
    seedResult(grouped('job_none', []));
    render(<ReportsTab />);
    expect(selector()).toBeNull();
  });

  it('lists the real groups of a grouped run', () => {
    seedResult(grouped('job_grouped', ['Algeria', 'Denmark', 'global']));
    render(<ReportsTab />);
    const options = Array.from(selector()!.options).map((o) => o.textContent);
    expect(options).toEqual(['All Groups', 'Algeria', 'Denmark']);
    expect(selector()!.value).toBe('');
  });

  it('shows "N groups" while a group filter tile holds several', () => {
    seedResult(grouped('job_multi', ['Algeria', 'Denmark', 'Italy']));
    render(<ReportsTab />);
    selectGroups(['Algeria', 'Italy']);
    expect(selector()!.selectedOptions[0].textContent).toBe('2 groups');
    expect(selector()!.selectedOptions[0]).toBeDisabled();
  });

  it('drops a selected group the run does not have and keeps the ones it has', () => {
    seedResult(grouped('job_stale', ['Algeria', 'Denmark']));
    selectGroups(['Denmark', 'Norway']);
    render(<ReportsTab />);
    expect(useReportFilterStore.getState().filters[REPORTS_GROUP_FILTER_ID].selectedValues).toEqual(['Denmark']);
    expect(selector()!.value).toBe('Denmark');
  });

  it('drops tile filters when the active run changes and keeps them on the first run', () => {
    act(() => {
      useReportFilterStore.setState({ resultId: null });
    });
    seedResult(grouped('job_a', []));
    act(() => {
      useReportFilterStore.getState().setFilter('tile_1', { tileId: 'tile_1', filterType: 'model', selectedValues: ['m1'] });
    });
    render(<ReportsTab />);
    expect(useReportFilterStore.getState().filters.tile_1).toBeDefined();

    seedResult(grouped('job_b', []));
    expect(useReportFilterStore.getState().filters.tile_1).toBeUndefined();
  });
});
