import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import React from 'react';
import { render, screen, fireEvent, cleanup, waitFor, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { RunFeatureSelectionResponse } from '../../../api/featureSelection';

vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: () => React.createElement('div', { 'data-testid': 'plotly-chart' }),
}));

import FeatureSelectionPage from '../FeatureSelectionPage';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { buildRunRequest, runSettingsKey } from '../helpers';
import { readFileConfig, readLastRun, runTimeText, writeFileConfig, writeLastRun } from '../persistence';

/**
 * After a reload the page shows the tab's last run again, says it is a
 * restored result and when it finished, and offers to run it again.
 */
const RUN = {
  file_id: 'f1',
  outcome: 'y',
  n_rows_used: 300,
  candidate_columns: ['x1', 'x2'],
  results: [
    { step: 'step_fast', status: 'ok', error: null, kept: ['x1'], dropped: ['x2'], scores: {}, score_label: null, elapsed_seconds: 1, warnings: [], code: '' },
  ],
  consensus: [
    { column: 'x1', n_kept: 1, n_methods: 1, kept_by: ['step_fast'] },
    { column: 'x2', n_kept: 0, n_methods: 1, kept_by: [] },
  ],
  warnings: [],
} as unknown as RunFeatureSelectionResponse;

const EDA_COLUMNS = ['y', 'x1', 'x2'].map((name) => ({
  name, dtype: 'float64', role: 'numeric', n_missing: 0, pct_missing: 0, n_unique: 300,
  mean: 0, std: 1, min: -2, max: 2, skew: 0, histogram: null,
}));

const METHODS = [{ step: 'step_fast', params: {} }];
const SETTINGS = {
  selectedMethods: METHODS, stabilityFolds: 0, perGroup: false, minGroupRows: 30, selectedGroups: null,
  roles: { outcome: 'y' },
};
const FINISHED = Date.now() - 600_000;

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function installFetch(edaStatus = 200) {
  const runs: Array<Record<string, unknown>> = [];
  vi.stubGlobal(
    'fetch',
    vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/feature-selection/run')) {
        runs.push(JSON.parse(String(init?.body)));
        return Promise.resolve(json(200, RUN));
      }
      if (url.includes('/feature-selection/eda/')) {
        return Promise.resolve(
          edaStatus === 200
            ? json(200, { rows: 300, columns: EDA_COLUMNS, correlation: null, vif: null, warnings: [] })
            : json(edaStatus, { detail: 'Data not found: f1' }),
        );
      }
      return Promise.resolve(json(200, []));
    }),
  );
  return runs;
}

/** What the earlier page load left behind: the file's settings and its finished run. */
function leaveSavedState(): void {
  writeFileConfig(localStorage, 'f1', SETTINGS);
  const request = buildRunRequest({ fileId: 'f1', outcome: 'y', dateColumn: null, groupColumn: null, methods: METHODS });
  writeLastRun(sessionStorage, {
    fileId: 'f1', outcome: 'y', dateColumn: null, groupColumn: null,
    settingsKey: runSettingsKey(request), finishedAt: FINISHED, result: RUN,
  });
}

beforeEach(() => {
  useFeatureSelectionStore.getState().resetAll();
  useFeatureSelectionStore.getState().clearMethods();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('Feature Selection page after a reload', () => {
  it('shows the last run as a restored result with its time, and runs it again on request', async () => {
    const runs = installFetch();
    leaveSavedState();
    // The reloaded page takes the Data tab's dataset; nothing else is in memory.
    useFeatureSelectionStore.getState().setDataset({ fileId: 'f1', fileName: 'panel.csv', roles: { outcome: 'y' } });
    render(<FeatureSelectionPage />);

    const label = await screen.findByTestId('fs-restored-run');
    expect(label).toHaveTextContent(`Restored result from ${runTimeText(FINISHED)}.`);
    expect(screen.getByTestId('fs-results-table')).toBeInTheDocument();
    expect(useFeatureSelectionStore.getState().selectedMethods).toEqual(METHODS);
    // The restored settings match the restored result, so nothing reads as changed.
    expect(screen.queryByTestId('fs-settings-changed')).not.toBeInTheDocument();
    expect(runs).toHaveLength(0);

    await act(async () => {
      fireEvent.click(screen.getByTestId('fs-rerun'));
    });
    await waitFor(() => expect(runs).toHaveLength(1));
    expect(runs[0]).toMatchObject({ file_id: 'f1', outcome: 'y', methods: METHODS });
    await waitFor(() => expect(screen.queryByTestId('fs-restored-run')).not.toBeInTheDocument());
    expect(screen.getByTestId('fs-results-table')).toBeInTheDocument();
    expect(readLastRun(sessionStorage)!.finishedAt).toBeGreaterThan(FINISHED);
  });

  it('a fresh run carries no restored label', async () => {
    installFetch();
    useFeatureSelectionStore.getState().setDataset({ fileId: 'f1', fileName: 'panel.csv', roles: { outcome: 'y' } });
    render(<FeatureSelectionPage />);
    await waitFor(() => expect(useFeatureSelectionStore.getState().outcome).toBe('y'));
    act(() => useFeatureSelectionStore.getState().toggleMethod('step_fast'));
    await act(async () => {
      fireEvent.click(screen.getByTestId('fs-run'));
    });
    await screen.findByTestId('fs-results-table');
    expect(screen.queryByTestId('fs-restored-run')).not.toBeInTheDocument();
  });

  it('drops the saved settings and run of a file that no longer resolves', async () => {
    installFetch(404);
    leaveSavedState();
    useFeatureSelectionStore.getState().setDataset({ fileId: 'f1', fileName: 'panel.csv' });
    render(<FeatureSelectionPage />);
    await waitFor(() => expect(readFileConfig(localStorage, 'f1')).toBeNull());
    expect(readLastRun(sessionStorage)).toBeNull();
    expect(screen.queryByTestId('fs-restored-run')).not.toBeInTheDocument();
  });
});
