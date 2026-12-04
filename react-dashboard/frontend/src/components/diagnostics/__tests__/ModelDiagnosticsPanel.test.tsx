/**
 * ModelDiagnosticsPanel: tab gating from capabilities, request wiring and
 * rendering of server responses. The API module is stubbed with response
 * shapes copied from the backend route tests; Plotly is replaced by a probe.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, cleanup, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('../../charts/SafePlot', () => ({
  SafePlot: (props: { layout?: { title?: { text?: string } } }) => (
    <div data-testid="plot">{props.layout?.title?.text}</div>
  ),
}));

const api = vi.hoisted(() => ({
  getDiagnosticsCapabilities: vi.fn(),
  getInfluence: vi.fn(),
  getCurves: vi.fn(),
  getRules: vi.fn(),
}));
vi.mock('../../../api/diagnostics', async () => {
  const actual = await vi.importActual<typeof import('../../../api/diagnostics')>('../../../api/diagnostics');
  return { ...actual, ...api };
});
const sensitivity = vi.hoisted(() => vi.fn());
vi.mock('../../../api/whatif', () => ({ whatIfSensitivity: sensitivity }));

import { ModelDiagnosticsPanel } from '../ModelDiagnosticsPanel';
import { parseThreshold, column } from '../../../api/diagnostics';

const linearCaps = {
  model_id: 'lin',
  model_type: 'linear_reg',
  engine: 'sklearn',
  mode: 'regression',
  has_influence: true,
  supports_rules: false,
  n_trees: 0,
  splits: ['test', 'train'],
};

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset());
  sensitivity.mockReset();
  api.getInfluence.mockResolvedValue({
    model_id: 'lin',
    n: 3,
    n_flagged: 1,
    thresholds: { cooks: '4/n', resid: 3, leverage: null },
    points: [
      { row: 0, leverage: 0.1, student_resid: 0.2, cooks_d: 0.01, flagged: false },
      { row: 1, leverage: 0.2, student_resid: 4.1, cooks_d: 0.9, flagged: true },
      { row: 2, leverage: 0.1, student_resid: -0.4, cooks_d: 0.02, flagged: false },
    ],
    flagged: [{ row: 1, cooks_d: 0.9, student_resid: 4.1, flag_cooks: true, flag_resid: true }],
  });
  api.getCurves.mockResolvedValue({
    model_id: 'lin',
    split: 'test',
    n: 20,
    mode: 'regression',
    curves: {
      rec: { points: [{ tolerance: 0, accuracy: 0 }, { tolerance: 1, accuracy: 1 }], attrs: { aoc: 0.42 } },
      halfnormal: { points: [{ theoretical: 0.1, residual: 0.2, lower: 0, median: 0.1, upper: 0.3 }], attrs: { coverage: 1 } },
    },
    errors: {},
    trend_score: [
      { metric: 'trend_score', value: 0.05 },
      { metric: 'trend_score_p', value: 0.653 },
    ],
  });
});

afterEach(cleanup);

describe('ModelDiagnosticsPanel', () => {
  it('opens on Influence for a linear fit and shows flagged rows', async () => {
    api.getDiagnosticsCapabilities.mockResolvedValue(linearCaps);
    render(<ModelDiagnosticsPanel jobId="job1" modelId="lin" group={null} />);

    expect(await screen.findByText('1 of 3 training rows flagged as influential or outlying.')).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Influence' })).toHaveAttribute('aria-selected', 'true');
    expect(screen.queryByRole('tab', { name: 'Rules' })).not.toBeInTheDocument();
    expect(api.getInfluence).toHaveBeenCalledWith(
      expect.objectContaining({ workflow_id: 'job1', model_id: 'lin', cooks_threshold: '4/n', resid_threshold: 3, leverage_threshold: null }),
    );
    expect(screen.getByRole('table', { name: 'Flagged rows' })).toHaveTextContent('0.9000');
  });

  it('re-requests influence with edited thresholds', async () => {
    api.getDiagnosticsCapabilities.mockResolvedValue(linearCaps);
    render(<ModelDiagnosticsPanel jobId="job1" modelId="lin" />);
    await screen.findByText(/training rows flagged/);
    fireEvent.change(screen.getByLabelText('Leverage >'), { target: { value: '2p/n' } });
    fireEvent.change(screen.getByLabelText("Cook's D >"), { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
    await waitFor(() =>
      expect(api.getInfluence).toHaveBeenLastCalledWith(
        expect.objectContaining({ cooks_threshold: null, leverage_threshold: '2p/n' }),
      ),
    );
  });

  it('renders curves with their summary statistics', async () => {
    api.getDiagnosticsCapabilities.mockResolvedValue({ ...linearCaps, has_influence: false });
    render(<ModelDiagnosticsPanel jobId="job1" modelId="lin" />);
    expect(await screen.findByTestId('curve-rec')).toHaveTextContent('REC curve');
    expect(screen.getByTestId('curve-halfnormal')).toHaveTextContent('Half-normal plot with envelope');
    expect(screen.getByTestId('curve-stat-rec_aoc')).toHaveTextContent('REC area over curve 0.4200');
    // Statistics are named in words, never by the library's column name.
    expect(screen.getByTestId('curve-stat-trend_score')).toHaveTextContent('Residual trend 0.0500');
    expect(screen.getByTestId('curve-stat-trend_score_p')).toHaveTextContent(
      'Residual trend p-value 0.6530',
    );
    expect(screen.getByTestId('curve-stat-trend_score')).toHaveAttribute(
      'title',
      expect.stringContaining('Near 0 means no trend'),
    );
    expect(screen.queryByText(/trend_score/)).toBeNull();
    expect(screen.getByTestId('curve-stat-envelope_coverage')).toHaveTextContent(
      'Share of points inside the envelope 1',
    );
    expect(api.getCurves).toHaveBeenCalledWith(expect.objectContaining({ split: 'test' }));
  });

  it('shows the Rules tab only for tree models and lets the user pick a tree', async () => {
    api.getDiagnosticsCapabilities.mockResolvedValue({
      ...linearCaps,
      model_type: 'rand_forest',
      has_influence: false,
      supports_rules: true,
      n_trees: 7,
    });
    api.getRules.mockResolvedValue({
      model_id: 'forest',
      model_type: 'rand_forest',
      engine: 'sklearn',
      tree: 0,
      n_trees: 7,
      n_rules: 1,
      rules: [{ tree: 0, rule_id: 3, rule: 'x1 <= 0.5', value: 1.2, n: 10, support: 0.2 }],
      active_predictors_tree: ['x1'],
      active_predictors: ['x1', 'x2'],
    });
    render(<ModelDiagnosticsPanel jobId="job1" modelId="forest" />);
    fireEvent.click(await screen.findByRole('tab', { name: 'Rules' }));
    expect(await screen.findByRole('table', { name: 'Leaf rules' })).toHaveTextContent('x1 <= 0.5');
    expect(screen.getByText(/across all trees/)).toHaveTextContent('x1, x2');
    fireEvent.change(screen.getByLabelText('Tree index'), { target: { value: '4' } });
    await waitFor(() => expect(api.getRules).toHaveBeenLastCalledWith(expect.objectContaining({ tree: 4 })));
  });

  it('requests PFI at the chosen feature level', async () => {
    api.getDiagnosticsCapabilities.mockResolvedValue(linearCaps);
    sensitivity.mockResolvedValue({
      model_id: 'lin',
      method: 'pfi',
      kind: 'scores',
      feature_level: 'original',
      scores: [{ feature: 'region', importance: 0.5, importance_std: 0.1 }],
    });
    render(<ModelDiagnosticsPanel jobId="job1" modelId="lin" />);
    fireEvent.click(await screen.findByRole('tab', { name: 'Importance' }));
    expect(await screen.findByText('Permutation importance (original)')).toBeInTheDocument();
    expect(sensitivity).toHaveBeenCalledWith(expect.objectContaining({ method: 'pfi', feature_level: 'original' }));
    fireEvent.change(screen.getByLabelText('PFI feature level'), { target: { value: 'derived' } });
    await waitFor(() =>
      expect(sensitivity).toHaveBeenLastCalledWith(expect.objectContaining({ feature_level: 'derived', rollup: true })),
    );
  });

  it('says which rows of the pooled model a group without its own fit is shown', async () => {
    api.getDiagnosticsCapabilities.mockResolvedValue({ ...linearCaps, pooled: true, pooled_scope: 'group' });
    api.getInfluence.mockResolvedValue({
      model_id: 'lin',
      pooled: true,
      pooled_scope: 'group',
      n: 2,
      n_flagged: 0,
      thresholds: { cooks: '4/n', resid: 3, leverage: null },
      points: [
        { row: 0, leverage: 0.1, student_resid: 0.2, cooks_d: 0.01, flagged: false },
        { row: 1, leverage: 0.2, student_resid: 0.1, cooks_d: 0.02, flagged: false },
      ],
      flagged: [],
    });
    sensitivity.mockResolvedValue({
      model_id: 'lin',
      method: 'pfi',
      kind: 'scores',
      feature_level: 'original',
      scores: [{ feature: 'brent', importance: 0.5, importance_std: 0.1 }],
    });
    render(<ModelDiagnosticsPanel jobId="job1" modelId="lin" group="Denmark" />);

    expect(await screen.findByTestId('diagnostics-scope')).toHaveTextContent(
      'pooled · all groupsDenmark has no model of its own: these diagnostics come from the pooled model fitted on all groups.',
    );
    expect(api.getInfluence).toHaveBeenCalledWith(expect.objectContaining({ group_val: 'Denmark' }));
    expect(await screen.findByTestId('diagnostics-rows-scope')).toHaveTextContent(
      "Computed on Denmark's training rows of the pooled model.",
    );
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('tab', { name: 'Importance' }));
    await screen.findByText('Permutation importance (original)');
    expect(sensitivity).toHaveBeenCalledWith(expect.objectContaining({ group_val: 'Denmark', method: 'pfi' }));
    expect(screen.getByTestId('diagnostics-rows-scope')).toHaveTextContent(
      "Computed on Denmark's training rows of the pooled model.",
    );
  });

  it('names a global fit and flags rows the fit cannot tell apart', async () => {
    api.getDiagnosticsCapabilities.mockResolvedValue({
      ...linearCaps,
      has_influence: false,
      pooled: true,
      pooled_scope: 'all_groups',
    });
    api.getCurves.mockResolvedValue({
      model_id: 'lin',
      pooled: true,
      pooled_scope: 'all_groups',
      split: 'test',
      n: 20,
      mode: 'regression',
      curves: {},
      errors: {},
    });
    render(<ModelDiagnosticsPanel jobId="job1" modelId="lin" group="Denmark" pooledModelName="global" />);
    expect(await screen.findByTestId('diagnostics-scope')).toHaveTextContent(
      'global · all groupsDenmark has no model of its own: these diagnostics come from the global model fitted on all groups.',
    );
    expect(await screen.findByTestId('diagnostics-rows-scope')).toHaveTextContent(
      "Computed on every group's test rows of the global model: this fit does not record which group each row belongs to.",
    );
  });

  it("marks a pooled tree's rules as shared by every group, and stays silent for a group's own fit", async () => {
    const treeCaps = { ...linearCaps, model_type: 'decision_tree', has_influence: false, supports_rules: true, n_trees: 1 };
    const rules = {
      model_id: 'tree',
      model_type: 'decision_tree',
      engine: 'sklearn',
      tree: 0,
      n_trees: 1,
      n_rules: 1,
      rules: [{ tree: 0, rule_id: 3, rule: 'brent <= 60.5', value: 1.2, n: 10, support: 0.2 }],
      active_predictors_tree: ['brent'],
      active_predictors: ['brent'],
    };
    api.getDiagnosticsCapabilities.mockResolvedValue({ ...treeCaps, pooled: true, pooled_scope: 'group' });
    api.getRules.mockResolvedValue({ ...rules, pooled: true });
    const { unmount } = render(<ModelDiagnosticsPanel jobId="job1" modelId="tree" group="Denmark" />);
    fireEvent.click(await screen.findByRole('tab', { name: 'Rules' }));
    expect(await screen.findByText("The pooled model's rules: they are the same for every group.")).toBeInTheDocument();
    unmount();

    // A nested group has its own fit: no pooled wording anywhere.
    api.getDiagnosticsCapabilities.mockResolvedValue({ ...treeCaps, pooled: false, pooled_scope: null });
    api.getRules.mockResolvedValue({ ...rules, pooled: false });
    render(<ModelDiagnosticsPanel jobId="job1" modelId="tree" group="Italy" />);
    fireEvent.click(await screen.findByRole('tab', { name: 'Rules' }));
    await screen.findByRole('table', { name: 'Leaf rules' });
    expect(screen.queryByTestId('diagnostics-scope')).not.toBeInTheDocument();
    expect(screen.queryByTestId('diagnostics-rows-scope')).not.toBeInTheDocument();
  });

  it('surfaces a capabilities error', async () => {
    api.getDiagnosticsCapabilities.mockRejectedValueOnce(new Error('No fitted workflow found'));
    render(<ModelDiagnosticsPanel jobId="job1" modelId="lin" />);
    expect(await screen.findByRole('alert')).toHaveTextContent('No fitted workflow found');
  });
});

describe('diagnostics helpers', () => {
  it('parses thresholds', () => {
    expect(parseThreshold('')).toBeNull();
    expect(parseThreshold(' 0.5 ')).toBe(0.5);
    expect(parseThreshold('4/n')).toBe('4/n');
  });

  it('keeps x/y alignment by mapping missing values to null', () => {
    expect(column([{ a: 1 }, { a: null }, { a: 'x' }], 'a')).toEqual([1, null, null]);
  });
});
