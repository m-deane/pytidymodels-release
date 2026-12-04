import { describe, it, expect, afterEach, vi } from 'vitest';
import React from 'react';
import { act, render, screen, fireEvent, cleanup, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { MethodResult, PerGroupRunResponse } from '../../../api/featureSelection';

vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: () => React.createElement('div', { 'data-testid': 'plotly-chart' }),
}));

import { ExportBar } from '../ExportBar';
import { PerGroupControls } from '../PerGroupControls';
import { AcrossGroupsPanel, GroupViewPicker } from '../PerGroupResults';
import { ResultsTable } from '../ResultsTable';
import { useFeatureSelectionStore, viewResultOf } from '../featureSelectionStore';
import {
  buildRunRequest,
  crossGroupCsv,
  crossGroupKept,
  crossGroupRows,
  groupVoteThresholds,
  planApply,
  defaultCrossGroupK,
  eligibleGroups,
  groupFeatureMatrix,
  groupMatrixCsv,
  groupViewResult,
  perGroupLongCsv,
  perGroupTaskCount,
  validateRunInput,
  pooledGroupsNote,
} from '../helpers';
import { useWorkflowStore } from '../../../store/workflowStore';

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

function consensus(results: MethodResult[], candidates: string[]) {
  const ok = results.filter((r) => r.status === 'ok');
  return candidates.map((column) => {
    const keptBy = ok.filter((r) => r.kept.includes(column)).map((r) => r.step);
    return { column, n_kept: keptBy.length, n_methods: ok.length, kept_by: keptBy };
  });
}

const CANDIDATES = ['a', 'b', 'c'];
const NORTH = [
  mk({ step: 'step_pvalue', status: 'ok', kept: ['a', 'c'], dropped: ['b'], scores: { a: 0.001, b: 0.8, c: 0.04 } }),
  mk({ step: 'step_vip', status: 'ok', kept: ['a'], dropped: ['b', 'c'], code: 'rec.step_vip()' }),
];
const EAST = [
  mk({ step: 'step_pvalue', status: 'ok', kept: ['b'], dropped: ['a', 'c'] }),
  mk({ step: 'step_vip', status: 'ok', kept: ['a', 'b'], dropped: ['c'] }),
];
const WEST = [
  mk({ step: 'step_pvalue', status: 'ok', kept: ['a'], dropped: ['b', 'c'] }),
  mk({ step: 'step_vip', status: 'error', error: 'boom' }),
];

const RESULT: PerGroupRunResponse = {
  file_id: 'f1',
  outcome: 'y',
  per_group: true,
  group_column: 'region',
  min_group_rows: 30,
  n_rows_used: 150,
  candidate_columns: CANDIDATES,
  groups_run: ['East', 'North', 'West'],
  groups_skipped: [{ group: 'South', n_rows: 20, reason: '20 usable rows, fewer than the minimum of 30 per group' }],
  groups: [
    { group: 'East', n_rows_used: 50, results: EAST, consensus: consensus(EAST, CANDIDATES), stability: null },
    {
      group: 'North',
      n_rows_used: 60,
      results: NORTH,
      consensus: consensus(NORTH, CANDIDATES),
      stability: null,
      stability_note: 'Stability unavailable: this group has 60 usable rows, fewer than the 99 stability folds.',
    },
    { group: 'West', n_rows_used: 40, results: WEST, consensus: consensus(WEST, CANDIDATES), stability: null },
  ],
  cross_group_consensus: [
    { column: 'a', n_groups_kept: 3, n_groups: 3, kept_in: ['East', 'North', 'West'] },
    { column: 'b', n_groups_kept: 1, n_groups: 3, kept_in: ['East'] },
    { column: 'c', n_groups_kept: 1, n_groups: 3, kept_in: ['North'] },
  ],
  cancelled: false,
  timed_out: false,
  warnings: ['Dropped 2 rows with a missing outcome.'],
};

const COUNTS = [
  { group: 'North', n_rows: 48 },
  { group: 'South', n_rows: 20 },
];

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  useFeatureSelectionStore.getState().resetAll();
});

describe('per-group helpers', () => {
  it('counts tasks as methods x groups x (1 + folds)', () => {
    expect(perGroupTaskCount(3, 2, 0)).toBe(6);
    expect(perGroupTaskCount(3, 2, 5)).toBe(36);
    // Folds below 2 are off.
    expect(perGroupTaskCount(2, 4, 1)).toBe(8);
  });

  it('keeps picked groups that reach the minimum rows', () => {
    expect(eligibleGroups(COUNTS, null, 30)).toEqual(['North']);
    expect(eligibleGroups(COUNTS, null, 10)).toEqual(['North', 'South']);
    expect(eligibleGroups(COUNTS, ['South'], 10)).toEqual(['South']);
  });

  it('validates the per-group settings', () => {
    const base = {
      fileId: 'f1',
      outcome: 'y',
      dateColumn: null,
      groupColumn: 'region',
      methods: [{ step: 'step_pvalue', params: {} }],
      perGroup: true,
      minGroupRows: 30,
      groupCounts: COUNTS,
    };
    expect(validateRunInput(base)).toEqual([]);
    expect(validateRunInput({ ...base, groupColumn: null })).toContain('Running per group needs a group column.');
    expect(validateRunInput({ ...base, minGroupRows: 0 })).toContain(
      'Minimum rows per group must be a whole number of at least 1.',
    );
    expect(validateRunInput({ ...base, selectedGroups: [] })).toContain('Pick at least one group.');
    expect(validateRunInput({ ...base, selectedGroups: ['South'] })).toContain(
      'No picked group has at least 30 usable rows.',
    );
  });

  it('refuses a run above the server task limit, counting only eligible groups', () => {
    const base = {
      fileId: 'f1',
      outcome: 'y',
      dateColumn: null,
      groupColumn: 'region',
      methods: [
        { step: 'step_pvalue', params: {} },
        { step: 'step_select_variance_threshold', params: {} },
      ],
      perGroup: true,
      minGroupRows: 10,
      groupCounts: COUNTS,
      stabilityFolds: 2,
    };
    // 2 methods x 2 groups x (1 + 2 folds) = 12 tasks.
    expect(validateRunInput({ ...base, maxTasks: 12 })).toEqual([]);
    const errors = validateRunInput({ ...base, maxTasks: 11 });
    expect(errors.some((e) => e.includes('12 tasks') && e.includes('limit of 11'))).toBe(true);
    // No limit from the server: nothing to refuse.
    expect(validateRunInput({ ...base, maxTasks: null })).toEqual([]);
    // South (under 30 rows) is skipped, so 2 x 1 x 3 = 6 fits a limit of 6.
    expect(validateRunInput({ ...base, minGroupRows: 30, maxTasks: 6 })).toEqual([]);
  });

  it('sends per_group, min_group_rows and groups only when per-group is on', () => {
    const input = {
      fileId: 'f1',
      outcome: 'y',
      dateColumn: null,
      groupColumn: 'region',
      methods: [{ step: 'step_pvalue', params: {} }],
    };
    const pooled = buildRunRequest(input);
    expect(pooled).not.toHaveProperty('per_group');
    expect(pooled).not.toHaveProperty('groups');
    expect(buildRunRequest({ ...input, perGroup: true, minGroupRows: 25 })).toMatchObject({
      per_group: true,
      min_group_rows: 25,
      groups: null,
    });
    expect(buildRunRequest({ ...input, perGroup: true, selectedGroups: ['North'] }).groups).toEqual(['North']);
  });

  it('shows one group in the pooled shape with its stability note', () => {
    const view = groupViewResult(RESULT, 'North');
    expect(view?.n_rows_used).toBe(60);
    expect(view?.results).toBe(NORTH);
    expect(view?.warnings).toEqual([
      'Dropped 2 rows with a missing outcome.',
      'Stability unavailable: this group has 60 usable rows, fewer than the 99 stability folds.',
    ]);
    expect(groupViewResult(RESULT, 'nope')?.results).toBe(EAST);
    expect(viewResultOf({ runResult: RESULT, viewGroup: 'West' })?.results).toBe(WEST);
  });

  it('builds the group x feature matrix from each group consensus', () => {
    const matrix = groupFeatureMatrix(RESULT);
    expect(matrix.groups).toEqual(['East', 'North', 'West']);
    expect(matrix.columns).toEqual(['a', 'b', 'c']);
    expect(matrix.counts).toEqual([
      [1, 2, 1],
      [2, 0, 0],
      [0, 1, 0],
    ]);
    expect(matrix.okMethods).toEqual([2, 2, 1]);
  });

  it('applies k to the cross-group consensus, a majority by default', () => {
    expect(defaultCrossGroupK(3)).toBe(2);
    expect(defaultCrossGroupK(4)).toBe(2);
    expect(defaultCrossGroupK(0)).toBe(1);
    expect(crossGroupKept(RESULT.cross_group_consensus, 2)).toEqual(['a']);
    expect(crossGroupKept(RESULT.cross_group_consensus, 1)).toEqual(['a', 'b', 'c']);
  });

  it('writes the long, matrix and cross-group CSVs', () => {
    const long = perGroupLongCsv(RESULT).trim().split('\n');
    expect(long[0]).toBe('group,method,feature,selection,score');
    expect(long).toContain('North,step_pvalue,a,kept,0.001');
    expect(long).toContain('North,step_pvalue,b,dropped,0.8');
    expect(long).toContain('North,step_vip,c,dropped,');
    // The errored method in West has no rows.
    expect(long.filter((l) => l.startsWith('West,step_vip'))).toEqual([]);
    expect(long).toHaveLength(1 + 3 * 2 + 3 * 2 + 3);

    expect(groupMatrixCsv(RESULT)).toBe('feature,East,North,West\na,1,2,1\nb,2,0,0\nc,0,1,0\n');
    expect(crossGroupCsv(RESULT)).toBe(
      'feature,n_groups_kept,n_groups,kept_in,methods_needed_per_group\n' +
        'a,3,3,East; North; West,majority\nb,1,3,East,majority\nc,1,3,North,majority\n',
    );
    expect(crossGroupCsv(RESULT, 2)).toBe(
      'feature,n_groups_kept,n_groups,kept_in,methods_needed_per_group\n' +
        'a,2,3,North; West,2\nb,1,3,East,2\nc,0,3,,2\n',
    );
  });

  it('counts a feature as kept in a group only when enough of its methods kept it', () => {
    // The default (a majority of each group's voting methods) is the server's rule.
    expect(crossGroupRows(RESULT, null)).toEqual(RESULT.cross_group_consensus);
    expect(groupVoteThresholds(RESULT, null)).toEqual([1, 1, 1]);
    // Two methods: West has one voting method, so its threshold is held to 1.
    expect(groupVoteThresholds(RESULT, 2)).toEqual([2, 2, 1]);
    expect(crossGroupRows(RESULT, 2)).toEqual([
      { column: 'a', n_groups_kept: 2, n_groups: 3, kept_in: ['North', 'West'] },
      { column: 'b', n_groups_kept: 1, n_groups: 3, kept_in: ['East'] },
      { column: 'c', n_groups_kept: 0, n_groups: 3, kept_in: [] },
    ]);
    // With three voting methods a majority is two: one method alone keeps nothing.
    const three = [
      mk({ step: 'm1', status: 'ok', kept: ['a', 'b'] }),
      mk({ step: 'm2', status: 'ok', kept: ['a'] }),
      mk({ step: 'm3', status: 'ok', kept: ['a', 'c'] }),
    ];
    const wide: PerGroupRunResponse = {
      ...RESULT,
      groups: [{ group: 'East', n_rows_used: 50, results: three, consensus: consensus(three, CANDIDATES) }],
    };
    expect(groupVoteThresholds(wide, null)).toEqual([2]);
    expect(crossGroupKept(crossGroupRows(wide, null), 1)).toEqual(['a']);
    expect(crossGroupKept(crossGroupRows(wide, 1), 1)).toEqual(['a', 'b', 'c']);
  });

  it('Apply follows the per-group methods rule and names it', () => {
    const base = { pooled: null, perGroup: RESULT, votes: 1, crossK: 1 };
    expect(planApply(base)).toEqual({
      kept: ['a', 'b', 'c'],
      rule: 'kept by a majority of the methods in at least 1 of 3 groups',
    });
    expect(planApply({ ...base, groupMinVotes: 2 })).toEqual({
      kept: ['a', 'b'],
      rule: 'kept by at least 2 methods in at least 1 of 3 groups',
    });
  });
});

describe('per-group controls', () => {
  it('toggle is off by default, needs a group column, and loads the group picker', async () => {
    const calls: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        calls.push(url);
        return new Response(JSON.stringify({ group_column: 'region', groups: COUNTS, n_missing_group: 0 }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }),
    );
    useFeatureSelectionStore.setState({ fileId: 'f1', outcome: 'y' });
    const { rerender } = render(<PerGroupControls />);
    const toggle = screen.getByTestId('fs-per-group-toggle') as HTMLInputElement;
    expect(toggle.checked).toBe(false);
    expect(toggle).toBeDisabled();

    useFeatureSelectionStore.getState().setGroupColumn('region');
    rerender(<PerGroupControls />);
    expect(toggle).toBeEnabled();
    fireEvent.click(toggle);
    expect(useFeatureSelectionStore.getState().perGroup).toBe(true);
    expect((screen.getByTestId('fs-min-group-rows') as HTMLInputElement).value).toBe('30');

    const picker = await screen.findByTestId('fs-group-picker');
    expect(calls[0]).toContain('/feature-selection/groups/f1?group_column=region&outcome=y');
    expect(within(picker).getByText('20 rows, will be skipped')).toBeInTheDocument();
    expect(within(picker).getByText('48 rows')).toBeInTheDocument();

    // Narrowing to North stores the list; picking South back stores null (all).
    fireEvent.click(within(picker).getByLabelText('Group South'));
    expect(useFeatureSelectionStore.getState().selectedGroups).toEqual(['North']);
    fireEvent.click(within(picker).getByLabelText('Group South'));
    expect(useFeatureSelectionStore.getState().selectedGroups).toBeNull();

    // Clearing the group column turns per-group off.
    useFeatureSelectionStore.getState().setGroupColumn(null);
    expect(useFeatureSelectionStore.getState().perGroup).toBe(false);
  });
});

describe('per-group results', () => {
  it('drives the per-method table from the picked group and lists skipped groups', () => {
    useFeatureSelectionStore.getState().finishRun(RESULT);
    expect(useFeatureSelectionStore.getState().viewGroup).toBe('East');
    render(
      <>
        <GroupViewPicker />
        <ResultsTable />
      </>,
    );
    expect(screen.getByTestId('fs-groups-skipped')).toHaveTextContent(
      'South: 20 usable rows, fewer than the minimum of 30 per group',
    );
    expect(screen.getByText('50')).toBeInTheDocument();
    fireEvent.change(screen.getByTestId('fs-view-group'), { target: { value: 'West' } });
    expect(useFeatureSelectionStore.getState().viewGroup).toBe('West');
    expect(screen.getByText('40')).toBeInTheDocument();
    expect(screen.getAllByText('boom').length).toBeGreaterThan(0);
  });

  it('renders the matrix and the cross-group table with k', () => {
    useFeatureSelectionStore.getState().finishRun(RESULT);
    render(<AcrossGroupsPanel />);
    const matrix = screen.getByTestId('fs-group-matrix');
    const rowA = within(matrix).getByText('a').closest('tr') as HTMLElement;
    expect(Array.from(rowA.querySelectorAll('th,td')).map((td) => td.textContent)).toEqual(['a', '1', '2', '1']);
    // The feature column stays in view while the group columns scroll.
    expect(rowA.querySelector('th')?.className).toContain('sticky');

    const table = screen.getByTestId('fs-cross-group-table');
    const kept = () => Array.from(table.querySelectorAll('tr[data-kept="true"]')).length;
    expect((screen.getByTestId('fs-cross-k') as HTMLSelectElement).value).toBe('2');
    expect(kept()).toBe(1);
    fireEvent.change(screen.getByTestId('fs-cross-k'), { target: { value: '1' } });
    expect(kept()).toBe(3);
    expect(within(table).getAllByText('Kept')).toHaveLength(3);
    expect(table).not.toHaveTextContent('meets k');

    // Asking for two methods in a group: c (one method in North) is no longer kept anywhere.
    expect((screen.getByTestId('fs-cross-m') as HTMLSelectElement).value).toBe('majority');
    fireEvent.change(screen.getByTestId('fs-cross-m'), { target: { value: '2' } });
    expect(kept()).toBe(2);
    expect(screen.getByTestId('fs-cross-summary')).toHaveTextContent('2 of 3 features meet it');
    const rowC = within(matrix).getByText('c').closest('tr') as HTMLElement;
    expect(Array.from(rowC.querySelectorAll('td')).map((td) => td.dataset.keptHere)).toEqual([
      'false',
      'false',
      'false',
    ]);
  });

  it('applies the features kept in at least k groups to the first recipe', async () => {
    useFeatureSelectionStore.setState({ fileId: 'f1', outcome: 'y' });
    useFeatureSelectionStore.getState().finishRun(RESULT);
    useWorkflowStore.setState((s) => ({
      dataConfig: { ...s.dataConfig, selectedFileId: 'f1' },
      recipes: [{ id: 'r1', name: 'Recipe 1', formula: 'y ~ .', steps: [] }],
    }));
    render(<ExportBar />);
    expect(screen.getByTestId('fs-export-long-csv')).toBeInTheDocument();
    expect(screen.getByTestId('fs-export-matrix-csv')).toBeInTheDocument();
    expect(screen.getByTestId('fs-export-cross-csv')).toBeInTheDocument();
    expect(screen.queryByTestId('fs-export-csv')).toBeNull();

    fireEvent.click(screen.getByTestId('fs-apply'));
    fireEvent.click(screen.getByTestId('fs-apply-confirm-button'));
    expect(useWorkflowStore.getState().recipes[0].formula).toBe('y ~ a');
    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent('kept by a majority of the methods in at least 2 of 3 groups'));

    act(() => useFeatureSelectionStore.getState().setCrossGroupK(1));
    fireEvent.click(screen.getByTestId('fs-apply'));
    fireEvent.click(screen.getByTestId('fs-apply-confirm-button'));
    expect(useWorkflowStore.getState().recipes[0].formula).toBe('y ~ a + b + c');
  });
});

describe('pooled run on a panel', () => {
  it('the unticked box says the groups are stacked; ticking it removes the note', () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify({ group_column: 'region', groups: COUNTS, n_missing_group: 0 }), { status: 200 })),
    );
    useFeatureSelectionStore.setState({
      fileId: 'f1',
      outcome: 'y',
      groupColumn: 'region',
      eda: { rows: 68, columns: [], correlation: null, vif: null, warnings: [], n_groups: 2 },
    });
    render(<PerGroupControls />);
    expect((screen.getByTestId('fs-per-group-toggle') as HTMLInputElement).checked).toBe(false);
    expect(screen.getByTestId('fs-pooled-note')).toHaveTextContent('Off: every method runs on all 2 groups stacked together.');
    fireEvent.click(screen.getByTestId('fs-per-group-toggle'));
    expect(screen.queryByTestId('fs-pooled-note')).not.toBeInTheDocument();
  });

  it('no note without a group column', () => {
    useFeatureSelectionStore.setState({ fileId: 'f1', outcome: 'y', groupColumn: null });
    render(<PerGroupControls />);
    expect(screen.queryByTestId('fs-pooled-note')).not.toBeInTheDocument();
  });

  it('pooledGroupsNote says the groups are stacked, only when there is more than one', () => {
    expect(pooledGroupsNote('country', 10)).toMatch(/^Off: every method runs on all 10 groups stacked together\./);
    expect(pooledGroupsNote('country', null)).toMatch(/^Off: every method runs on every group stacked together\./);
    expect(pooledGroupsNote('country', 1)).toBeNull();
    expect(pooledGroupsNote(null, 10)).toBeNull();
  });
});
