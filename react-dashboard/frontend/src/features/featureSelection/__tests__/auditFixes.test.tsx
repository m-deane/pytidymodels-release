/**
 * Regressions from the Feature Selection audit (2026-11): Apply follows the
 * consensus threshold and refuses a dataset or outcome the workflow does not
 * have, the vote filter resets per group, a stale run cannot leave the page
 * stuck on "Running...", changed settings are flagged over old results, and
 * a dataset with no candidate predictors cannot be run.
 */

import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import React from 'react';
import { render, screen, fireEvent, cleanup, act, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { MethodResult, PerGroupRunResponse, RunFeatureSelectionResponse } from '../../../api/featureSelection';

vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: () => React.createElement('div', { 'data-testid': 'plotly-chart' }),
}));

import FeatureSelectionPage from '../FeatureSelectionPage';
import { ExportBar } from '../ExportBar';
import { ResultsTable } from '../ResultsTable';
import { ConsensusPanel } from '../ConsensusPanel';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { useWorkflowStore } from '../../../store/workflowStore';
import {
  applyBlockReason,
  buildDatasetSources,
  buildRunRequest,
  changedRunSettings,
  defaultCrossGroupK,
  defaultMinVotes,
  resolveMinVotes,
  filterDatasetSources,
  runSettingsKey,
  validateRunInput,
  type RunInput,
} from '../helpers';

function mk(partial: Partial<MethodResult> & Pick<MethodResult, 'step' | 'status'>): MethodResult {
  return {
    error: null,
    kept: [],
    dropped: [],
    scores: {},
    score_label: null,
    elapsed_seconds: 0.5,
    warnings: [],
    code: '',
    ...partial,
  };
}

/** Three ok methods; a kept by 3, b by 2, c by 1. */
const POOLED: RunFeatureSelectionResponse = {
  file_id: 'f1',
  outcome: 'y',
  n_rows_used: 100,
  candidate_columns: ['a', 'b', 'c'],
  results: [
    mk({ step: 'm1', status: 'ok', kept: ['a', 'b', 'c'] }),
    mk({ step: 'm2', status: 'ok', kept: ['a', 'b'], dropped: ['c'] }),
    mk({ step: 'm3', status: 'ok', kept: ['a'], dropped: ['b', 'c'] }),
  ],
  consensus: [
    { column: 'a', n_kept: 3, n_methods: 3, kept_by: ['m1', 'm2', 'm3'] },
    { column: 'b', n_kept: 2, n_methods: 3, kept_by: ['m1', 'm2'] },
    { column: 'c', n_kept: 1, n_methods: 3, kept_by: ['m1'] },
  ],
  warnings: [],
} as unknown as RunFeatureSelectionResponse;

const EDA_COLUMNS = ['y', 'a', 'b', 'c'].map((name) => ({
  name,
  dtype: 'float64',
  role: 'numeric',
  n_missing: 0,
  pct_missing: 0,
  n_unique: 100,
  mean: 0,
  std: 1,
  min: -1,
  max: 1,
  skew: 0,
  histogram: null,
}));

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

const initialWorkflow = useWorkflowStore.getState();

function setWorkflow(fileId: string | null, outcome: string | null, recipes = [{ id: 'r1', name: 'R', formula: 'y ~ .', steps: [] }]) {
  useWorkflowStore.setState({
    dataConfig: { ...initialWorkflow.dataConfig, selectedFileId: fileId, outcomeColumn: outcome, columnRoles: [] },
    recipes,
  } as never);
}

beforeEach(() => {
  useFeatureSelectionStore.getState().resetAll();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  useWorkflowStore.setState(initialWorkflow, true);
});

describe('pooled Apply', () => {
  it('applies the columns kept by at least the chosen number of methods, and says so', () => {
    setWorkflow('f1', 'y');
    useFeatureSelectionStore.setState({ fileId: 'f1', outcome: 'y', runResult: POOLED });
    render(
      <>
        <ConsensusPanel />
        <ExportBar />
      </>,
    );
    fireEvent.change(screen.getByLabelText('Kept by at least'), { target: { value: '2' } });
    expect(screen.getByText('2 of 3 columns')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('fs-apply'));
    fireEvent.click(screen.getByTestId('fs-apply-confirm-button'));
    expect(useWorkflowStore.getState().recipes[0].formula).toBe('y ~ a + b');
    expect(screen.getByRole('status')).toHaveTextContent('Applied 2 columns kept by at least 2 of 3 methods');

    fireEvent.change(screen.getByLabelText('Kept by at least'), { target: { value: '3' } });
    fireEvent.click(screen.getByTestId('fs-apply'));
    fireEvent.click(screen.getByTestId('fs-apply-confirm-button'));
    expect(useWorkflowStore.getState().recipes[0].formula).toBe('y ~ a');
    expect(screen.getByRole('status')).toHaveTextContent('Applied 1 column kept by at least 3 of 3 methods');
  });

  it('is disabled with the reason when the page dataset is not the Data tab dataset', () => {
    setWorkflow('other-file', 'y');
    useFeatureSelectionStore.setState({ fileId: 'f1', outcome: 'y', runResult: POOLED });
    render(<ExportBar />);
    expect(screen.getByTestId('fs-apply')).toBeDisabled();
    expect(screen.getByTestId('fs-apply-blocked')).toHaveTextContent('Apply works on the dataset loaded on the Data tab');
    expect(screen.getByTestId('fs-apply')).toHaveAttribute('aria-describedby', 'fs-apply-blocked');
  });

  it("is disabled when the workflow's outcome differs, so that outcome never lands among the predictors", () => {
    setWorkflow('f1', 'a');
    useFeatureSelectionStore.setState({ fileId: 'f1', outcome: 'y', runResult: POOLED });
    render(<ExportBar />);
    expect(screen.getByTestId('fs-apply')).toBeDisabled();
    expect(screen.getByTestId('fs-apply-blocked')).toHaveTextContent("The workflow's outcome is a; feature selection ran on y.");
    expect(useWorkflowStore.getState().recipes[0].formula).toBe('y ~ .');
  });

  it('names each reason', () => {
    const base = { fileId: 'f1', outcome: 'y', workflowFileId: 'f1', workflowOutcome: 'y' };
    expect(applyBlockReason(base)).toBeNull();
    expect(applyBlockReason({ ...base, workflowOutcome: null })).toBeNull();
    expect(applyBlockReason({ ...base, workflowFileId: null })).toMatch(/none is loaded/);
    expect(applyBlockReason({ ...base, workflowFileId: 'g', workflowFileName: 'boston.csv' })).toMatch(
      /\(currently boston\.csv\)/,
    );
    expect(applyBlockReason({ ...base, fileId: null })).toBeNull();
  });
});

describe('consensus vote filter', () => {
  it('returns to the majority default when another group is viewed, and when a run finishes', () => {
    const s = useFeatureSelectionStore.getState();
    s.setMinVotes(3);
    s.setViewGroup('Germany');
    expect(useFeatureSelectionStore.getState().minVotes).toBeNull();
    s.setMinVotes(1);
    s.finishRun(POOLED);
    expect(useFeatureSelectionStore.getState().minVotes).toBeNull();
  });

  it('defaults to a majority of the voting methods, as the per-group rule does', () => {
    expect(defaultMinVotes(3)).toBe(2);
    expect(defaultMinVotes(4)).toBe(2);
    expect(defaultMinVotes(5)).toBe(3);
    expect(defaultMinVotes(1)).toBe(1);
    expect(defaultMinVotes(0)).toBe(1);
    expect(resolveMinVotes(null, 3)).toBe(2);
    expect(resolveMinVotes(1, 3)).toBe(1);
    expect(resolveMinVotes(9, 3)).toBe(3);
    for (const n of [1, 2, 3, 7, 10]) expect(defaultMinVotes(n)).toBe(defaultCrossGroupK(n));
  });

  it('the consensus table opens on the majority threshold', () => {
    useFeatureSelectionStore.getState().finishRun(POOLED);
    render(<ConsensusPanel />);
    expect((screen.getByLabelText('Kept by at least') as HTMLSelectElement).value).toBe('2');
    expect(screen.getByText('2 of 3 columns')).toBeInTheDocument();
  });

  it('per-group Apply feedback agrees in number', () => {
    setWorkflow('f1', 'y');
    const perGroup = {
      per_group: true,
      group_column: 'region',
      min_group_rows: 30,
      n_rows_used: 48,
      candidate_columns: ['a', 'b'],
      groups_run: ['North'],
      groups_skipped: [],
      groups: [{ group: 'North', n_rows_used: 48, results: [mk({ step: 'm1', status: 'ok', kept: ['a'] })], consensus: [{ column: 'a', n_kept: 1, n_methods: 1, kept_by: ['m1'] }, { column: 'b', n_kept: 0, n_methods: 1, kept_by: [] }], stability: null, stability_note: null }],
      cross_group_consensus: [
        { column: 'a', n_groups_kept: 1, n_groups: 1, kept_in: ['North'] },
        { column: 'b', n_groups_kept: 0, n_groups: 1, kept_in: [] },
      ],
      cancelled: false,
      timed_out: false,
      warnings: [],
    } as unknown as PerGroupRunResponse;
    useFeatureSelectionStore.setState({ fileId: 'f1', outcome: 'y', runResult: perGroup, viewGroup: 'North' });
    render(<ExportBar />);
    fireEvent.click(screen.getByTestId('fs-apply'));
    fireEvent.click(screen.getByTestId('fs-apply-confirm-button'));
    expect(screen.getByRole('status')).toHaveTextContent('Applied 1 column kept by a majority of the methods in at least 1 of 1 group to the first recipe.');
  });
});

describe('results table', () => {
  it('marks an ok row that carries warnings, and the badge opens its detail', () => {
    const run = {
      ...POOLED,
      candidate_columns: ['a'],
      results: [
        mk({
          step: 'step_select_for_model',
          status: 'ok',
          kept: ['a'],
          warnings: ["StepSelectForModel: unknown model_type 'rand_forst', passing through all features."],
        }),
      ],
    } as RunFeatureSelectionResponse;
    useFeatureSelectionStore.setState({ runResult: run });
    render(<ResultsTable />);
    const badge = screen.getByTestId('fs-warning-badge-step_select_for_model');
    expect(badge).toHaveTextContent('1 warning');
    expect(screen.queryByText(/unknown model_type/)).toBeNull();
    fireEvent.click(badge);
    expect(screen.getByText(/unknown model_type 'rand_forst'/)).toBeInTheDocument();
    // One candidate column reads in the singular.
    expect(screen.getByText(/candidate column$/)).toBeInTheDocument();
  });

  it('lets a long method name wrap inside its cell', () => {
    useFeatureSelectionStore.setState({ runResult: POOLED });
    render(<ResultsTable />);
    const code = within(screen.getByTestId('fs-results-table')).getByText('m1');
    expect(code.className).toContain('[overflow-wrap:anywhere]');
  });
});

describe('run settings on screen', () => {
  const input: RunInput = {
    fileId: 'f1',
    outcome: 'y',
    dateColumn: null,
    groupColumn: 'region',
    methods: [{ step: 'm1', params: {} }],
    stabilityFolds: 0,
    perGroup: true,
    minGroupRows: 30,
    selectedGroups: null,
  };

  it('names what changed since the run, and nothing when only n_jobs differs', () => {
    const key = runSettingsKey(buildRunRequest(input));
    expect(changedRunSettings(key, buildRunRequest({ ...input, nJobs: 4 }))).toEqual([]);
    expect(changedRunSettings(key, buildRunRequest({ ...input, minGroupRows: 500 }))).toEqual(['minimum rows per group']);
    expect(changedRunSettings(key, buildRunRequest({ ...input, selectedGroups: ['North'] }))).toEqual(['picked groups']);
    expect(changedRunSettings(key, buildRunRequest({ ...input, stabilityFolds: 3 }))).toEqual(['stability folds']);
    expect(
      changedRunSettings(key, buildRunRequest({ ...input, methods: [{ step: 'm1', params: { threshold: 2 } }] })),
    ).toEqual(['methods or their parameters']);
    // Order of the methods does not matter.
    const two = runSettingsKey(buildRunRequest({ ...input, methods: [{ step: 'a', params: {} }, { step: 'b', params: {} }] }));
    expect(changedRunSettings(two, buildRunRequest({ ...input, methods: [{ step: 'b', params: {} }, { step: 'a', params: {} }] }))).toEqual([]);
  });

  it('refuses a dataset with no candidate predictors before the run', () => {
    const errors = validateRunInput({ ...input, perGroup: false, candidateCount: 0 });
    expect(errors).toContain(
      'No candidate predictors: the dataset has no numeric columns besides the outcome, date and group.',
    );
    expect(validateRunInput({ ...input, perGroup: false, candidateCount: 3 })).toEqual([]);
    expect(validateRunInput({ ...input, perGroup: false, candidateCount: null })).toEqual([]);
  });
});

describe('page', () => {
  function installFetch() {
    let settleRun: (response: Response) => void = () => {};
    vi.stubGlobal(
      'fetch',
      vi.fn((url: RequestInfo | URL) => {
        const u = String(url);
        if (u.endsWith('/feature-selection/run')) {
          return new Promise<Response>((resolve) => {
            settleRun = resolve;
          });
        }
        if (u.includes('/feature-selection/eda/')) {
          return Promise.resolve(json(200, { rows: 100, columns: EDA_COLUMNS, correlation: null, vif: null, warnings: [] }));
        }
        return Promise.resolve(json(200, []));
      }),
    );
    return { settle: (r: Response) => settleRun(r) };
  }

  it('ends the run when the outcome changed while it was in flight, instead of staying on Running...', async () => {
    const api = installFetch();
    useFeatureSelectionStore.setState({
      fileId: 'f1',
      outcome: 'y',
      edaLoading: false,
      selectedMethods: [{ step: 'm1', params: {} }],
    });
    render(<FeatureSelectionPage />);
    await waitFor(() => expect(screen.getByTestId('fs-run')).not.toBeDisabled());
    await act(async () => {
      fireEvent.click(screen.getByTestId('fs-run'));
    });
    expect(screen.getByTestId('fs-run')).toHaveTextContent('Running...');
    act(() => useFeatureSelectionStore.getState().setOutcome('a'));
    await act(async () => {
      api.settle(json(200, POOLED));
    });
    await waitFor(() => expect(useFeatureSelectionStore.getState().running).toBe(false));
    expect(screen.getByTestId('fs-run')).toHaveTextContent('Run 1 method');
    expect(screen.queryByTestId('fs-cancel')).toBeNull();
    expect(useFeatureSelectionStore.getState().runResult).toBeNull();
    expect(useFeatureSelectionStore.getState().runId).toBeNull();
  });

  it('flags results whose settings have changed since the run', async () => {
    const api = installFetch();
    useFeatureSelectionStore.setState({
      fileId: 'f1',
      outcome: 'y',
      edaLoading: false,
      selectedMethods: [{ step: 'm1', params: {} }],
    });
    render(<FeatureSelectionPage />);
    await waitFor(() => expect(screen.getByTestId('fs-run')).not.toBeDisabled());
    await act(async () => {
      fireEvent.click(screen.getByTestId('fs-run'));
    });
    await act(async () => {
      api.settle(json(200, POOLED));
    });
    await waitFor(() => expect(screen.getByTestId('fs-results-table')).toBeInTheDocument());
    expect(screen.queryByTestId('fs-settings-changed')).toBeNull();
    act(() => useFeatureSelectionStore.getState().setStabilityFolds(3));
    expect(screen.getByTestId('fs-settings-changed')).toHaveTextContent('Settings changed since this run (stability folds)');
    act(() => useFeatureSelectionStore.getState().setStabilityFolds(0));
    expect(screen.queryByTestId('fs-settings-changed')).toBeNull();
  });

  it('offers stability folds as Off or 2 to 10, and shows why Run is off even with no dataset', () => {
    installFetch();
    render(<FeatureSelectionPage />);
    const folds = screen.getByLabelText('Stability folds') as HTMLSelectElement;
    expect(folds.tagName).toBe('SELECT');
    expect(Array.from(folds.options).map((o) => o.value)).toEqual(['0', '2', '3', '4', '5', '6', '7', '8', '9', '10']);
    const blocked = screen.getByTestId('fs-run-blocked');
    expect(blocked).toHaveTextContent('Choose a dataset first.');
    expect(blocked.className).toContain('text-[var(--warning-text)]');
    expect(screen.getByTestId('feature-selection-page').className).toContain('fs-touch');
  });
});

describe('dataset picker sources', () => {
  const saved = (file_id: string, name: string) => ({
    file_id,
    name,
    original_filename: `${name}.csv`,
    saved_at: '2026-11-21T12:00:00Z',
    rows: 68,
    columns: 3,
    column_names: [],
    file_size_bytes: 1,
  });

  it('lists a file uploaded this session once, as the upload, not again as saved', () => {
    const sources = buildDatasetSources({
      files: [],
      selectedFileId: null,
      workflowRoles: {},
      pageUploads: [{ id: 'u1', name: 'closure_panel.csv', rows: 68 }],
      examples: [],
      saved: [saved('u1', 'closure_panel'), saved('s2', 'boston')],
    });
    expect(sources.uploads.map((o) => o.fileId)).toEqual(['u1']);
    expect(sources.saved.map((o) => o.fileId)).toEqual(['s2']);
  });

  it('filters entries by every word of the query and keeps the shown entry', () => {
    const sources = buildDatasetSources({
      files: [],
      selectedFileId: null,
      workflowRoles: {},
      pageUploads: [],
      examples: [{ name: 'airpassengers.csv', rows: 144 }],
      saved: [saved('s1', 'closure_panel'), saved('s2', 'boston housing')],
    });
    const filtered = filterDatasetSources(sources, 'BOSTON hous', 's1');
    expect(filtered.saved.map((o) => o.fileId)).toEqual(['s1', 's2']);
    expect(filtered.examples).toEqual([]);
    expect(filterDatasetSources(sources, '  ').saved).toHaveLength(2);
  });
});
