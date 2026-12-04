/**
 * E4ui: Leaderboard scoring controls — component-render coverage.
 *
 * `leaderboardScoring.test.ts` locks the API client + `applyScoring` overlay
 * at the unit level; this file confirms the Pareto front / Desirability
 * toggle Buttons actually appear in `<ModelLeaderboard>`, wire to the
 * `getPareto`/`getDesirability` client (agent B2's fixed contract), and
 * degrade gracefully (hide) on a 404 — the live-UI behavior a pure helper
 * test can't see.
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, waitFor, within, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ModelLeaderboard } from '../ModelLeaderboard';
import type { ModelStats, WorkflowResult } from '../../../types/modelResults';

// Stub the server-side /leaderboard (per-fold trajectory) call — this
// component's OTHER server dependency — so it never touches the network.
vi.mock('../../../services/apiClient', () => ({
  apiClient: {
    getLeaderboard: vi.fn().mockResolvedValue({ rows: [] }),
  },
}));

function mkStat(partial: Partial<ModelStats>): ModelStats {
  return { model_id: 'm', model: 'linear_reg', wflow_id: 'wf', ...partial };
}

let activeResult: Partial<WorkflowResult> | null = null;

vi.mock('../../../store/resultsStore', async () => {
  const actual = await vi.importActual<typeof import('../../../store/resultsStore')>(
    '../../../store/resultsStore'
  );
  return {
    ...actual,
    useResultsStore: () => ({ getActiveResult: () => activeResult }),
  };
});

function okJson(body: unknown) {
  return Promise.resolve({ ok: true, status: 200, json: async () => body });
}
function errJson(status: number, detail: string) {
  return Promise.resolve({ ok: false, status, statusText: 'Error', json: async () => ({ detail }) });
}

// determ's ModelLeaderboard probes GET /pareto unconditionally on mount (not
// gated by the toggle) purely to derive `scoringAvailable` — a 404 there
// hides BOTH controls (single shared flag, not per-control). Every test that
// expects either control to be usable must give this probe a real response.
function defaultParetoOkResponse() {
  return okJson({
    rows: [
      { model_id: 'A', wflow_id: 'wfA', model: 'linear_reg', group: null, split: 'test', pareto_rank: 1 },
      { model_id: 'B', wflow_id: 'wfB', model: 'rand_forest', group: null, split: 'test', pareto_rank: 0 },
      { model_id: 'C', wflow_id: 'wfC', model: 'boost_tree', group: null, split: 'test', pareto_rank: 0 },
    ],
  });
}

const THREE_MODELS: ModelStats[] = [
  mkStat({ model_id: 'A', wflow_id: 'wfA', model: 'linear_reg', test_rmse: 5, test_mae: 4, test_rsq: 0.7 }),
  mkStat({ model_id: 'B', wflow_id: 'wfB', model: 'rand_forest', test_rmse: 3, test_mae: 2, test_rsq: 0.85 }),
  mkStat({ model_id: 'C', wflow_id: 'wfC', model: 'boost_tree', test_rmse: 4, test_mae: 3, test_rsq: 0.6 }),
];

function serverBackedResult(modelStats: ModelStats[]): Partial<WorkflowResult> {
  return {
    id: 'job-1',
    jobId: 'job-1',
    outputs: [],
    stats: [],
    coefficients: [],
    modelStats,
    filterOptions: {
      workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [],
    },
  };
}

let fetchMock: ReturnType<typeof vi.fn>;

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('ModelLeaderboard ranking contract', () => {
  it('ranks a fresh holdout run and withholds ranks until the result is rerun', async () => {
    const stats = [
      mkStat({ model_id: 'A', model: 'linear_reg', wflow_id: 'wfA', test_rmse: 5, test_rmse_provenance: 'holdout' }),
      mkStat({ model_id: 'B', model: 'rand_forest', wflow_id: 'wfB', test_rmse: 1, test_rmse_provenance: 'holdout' }),
    ];
    fetchMock = vi.fn().mockImplementation((url: string) => {
      if (typeof url === 'string' && url.includes('/pareto')) return defaultParetoOkResponse();
      return errJson(404, 'unhandled route in test');
    });
    vi.stubGlobal('fetch', fetchMock);

    activeResult = { ...serverBackedResult(stats), rankingContract: 'provenance-v1' };
    const { unmount } = render(<ModelLeaderboard />);
    expect(await screen.findByTitle('1. rand_forest')).toBeInTheDocument();
    expect(screen.getByTitle('2. linear_reg')).toBeInTheDocument();
    unmount();

    activeResult = serverBackedResult(stats);
    render(<ModelLeaderboard />);
    expect(await screen.findByText(/excluded from rankings until you rerun/i)).toBeInTheDocument();
    expect(screen.queryByTitle('1. rand_forest')).not.toBeInTheDocument();
    expect(screen.getByTitle('—. rand_forest')).toBeInTheDocument();
  });
});

describe('ModelLeaderboard — E4ui scoring controls (render)', () => {
  it('shows the Pareto front and Desirability toggle buttons for a server-backed job', async () => {
    activeResult = serverBackedResult(THREE_MODELS);
    fetchMock = vi.fn().mockImplementation((url: string) => {
      if (typeof url === 'string' && url.includes('/pareto')) return defaultParetoOkResponse();
      return errJson(404, 'unhandled route in test');
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<ModelLeaderboard />);
    expect(screen.getByRole('list', { name: 'Model ranks' })).toBeInTheDocument();
    expect(await screen.findByRole('button', { name: /pareto front/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /desirability/i })).toBeInTheDocument();
  });

  it('hides both controls for an imported (non-server-backed) result', async () => {
    activeResult = { ...serverBackedResult(THREE_MODELS), jobId: undefined, isImported: true };
    fetchMock = vi.fn().mockImplementation(() => errJson(404, 'unhandled route in test'));
    vi.stubGlobal('fetch', fetchMock);

    render(<ModelLeaderboard />);
    await waitFor(() => expect(screen.getByText('3 models')).toBeInTheDocument());
    expect(screen.queryByRole('button', { name: /pareto front/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /desirability/i })).not.toBeInTheDocument();
  });

  it('enabling Pareto GETs /pareto with minimize/maximize goals and filters to rank-0 rows', async () => {
    activeResult = serverBackedResult(THREE_MODELS);
    fetchMock = vi.fn().mockImplementation((url: string) => {
      if (typeof url === 'string' && url.includes('/pareto')) {
        const decoded = decodeURIComponent(url);
        expect(decoded).toContain('rmse:minimize');
        expect(decoded).toContain('mae:minimize');
        expect(decoded).toContain('r_squared:maximize');
        return okJson({
          rows: [
            { model_id: 'A', wflow_id: 'wfA', model: 'linear_reg', group: null, split: 'test', pareto_rank: 1 },
            { model_id: 'B', wflow_id: 'wfB', model: 'rand_forest', group: null, split: 'test', pareto_rank: 0 },
            { model_id: 'C', wflow_id: 'wfC', model: 'boost_tree', group: null, split: 'test', pareto_rank: 0 },
          ],
        });
      }
      return errJson(404, 'unexpected route');
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<ModelLeaderboard />);
    expect(screen.getByText('3 models')).toBeInTheDocument();
    fireEvent.click(await screen.findByRole('button', { name: /pareto front/i }));

    await waitFor(() => expect(screen.getByText('2 models')).toBeInTheDocument());
    const table = screen.getByRole('table');
    expect(within(table).queryByText('A')).not.toBeInTheDocument();
    expect(within(table).getByText('B')).toBeInTheDocument();
    expect(within(table).getByText('C')).toBeInTheDocument();
  });

  it('enabling Desirability POSTs targets derived from observed min/max and renders scores', async () => {
    activeResult = serverBackedResult(THREE_MODELS);
    let capturedBody: Record<string, unknown> | null = null;
    fetchMock = vi.fn().mockImplementation((url: string, init?: RequestInit) => {
      if (typeof url === 'string' && url.includes('/desirability')) {
        expect(init?.method).toBe('POST');
        capturedBody = JSON.parse(init!.body as string);
        return okJson({
          rows: [
            { model_id: 'B', wflow_id: 'wfB', model: 'rand_forest', group: null, split: 'test', desirability: 0.9, rank: 1 },
            { model_id: 'C', wflow_id: 'wfC', model: 'boost_tree', group: null, split: 'test', desirability: 0.4, rank: 2 },
            { model_id: 'A', wflow_id: 'wfA', model: 'linear_reg', group: null, split: 'test', desirability: 0.1, rank: 3 },
          ],
        });
      }
      if (typeof url === 'string' && url.includes('/pareto')) return defaultParetoOkResponse();
      return errJson(404, 'unexpected route');
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<ModelLeaderboard />);
    fireEvent.click(await screen.findByRole('button', { name: /desirability/i }));

    // H-P1-57: the rank card now repeats the desirability score the table shows, so each
    // value appears twice (card + table cell); assert on presence, not uniqueness.
    await waitFor(() => expect(screen.getAllByText('0.900').length).toBeGreaterThan(0));

    expect(capturedBody).not.toBeNull();
    const targets = (capturedBody as { targets: Record<string, { goal: string; low: number; high: number }> }).targets;
    expect(targets.rmse).toEqual({ goal: 'minimize', low: 3, high: 5 });
    expect(targets.mae).toEqual({ goal: 'minimize', low: 2, high: 4 });
    expect(targets.r_squared).toEqual({ goal: 'maximize', low: 0.6, high: 0.85 });

    expect(screen.getAllByText('0.900').length).toBeGreaterThan(0);
    expect(screen.getAllByText('0.400').length).toBeGreaterThan(0);
    expect(screen.getAllByText('0.100').length).toBeGreaterThan(0);
  });

  it('hides the Pareto control after a 404 (old job / no scorable metrics)', async () => {
    activeResult = serverBackedResult(THREE_MODELS);
    fetchMock = vi.fn().mockImplementation((url: string) => {
      if (typeof url === 'string' && url.includes('/pareto')) {
        return errJson(404, "None of the requested pareto metrics are present in job job-1's stats.");
      }
      return errJson(404, 'unexpected route');
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<ModelLeaderboard />);
    await waitFor(() =>
      expect(screen.queryByRole('button', { name: /pareto front/i })).not.toBeInTheDocument()
    );
    // Desirability is unaffected by the Pareto 404 (independent controls) —
    // but note: showScoringControls also gates on scoringAvailable, which the
    // Pareto probe effect flips off on 404, so BOTH hide together by design
    // ("force both controls off so no stale state lingers").
    expect(screen.queryByRole('button', { name: /desirability/i })).not.toBeInTheDocument();
  });
  it('counts the Pareto front rows in view, so the count follows the group filter', async () => {
    // Two series, each with one front model: the front has two rows over all
    // groups and one once a group is picked.
    const nested = [
      mkStat({ model_id: 'lm', wflow_id: 'lm', model: 'linear_reg', group: 'Algeria', test_rmse: 150, test_mae: 80, test_rsq: 0.1 }),
      mkStat({ model_id: 'rf', wflow_id: 'rf', model: 'rand_forest', group: 'Algeria', test_rmse: 170, test_mae: 90, test_rsq: 0.0 }),
      mkStat({ model_id: 'lm', wflow_id: 'lm', model: 'linear_reg', group: 'Denmark', test_rmse: 17, test_mae: 12, test_rsq: 0.4 }),
      mkStat({ model_id: 'rf', wflow_id: 'rf', model: 'rand_forest', group: 'Denmark', test_rmse: 10, test_mae: 7, test_rsq: 0.6 }),
    ];
    activeResult = serverBackedResult(nested);
    fetchMock = vi.fn().mockImplementation((url: string) => {
      if (typeof url === 'string' && url.includes('/pareto')) {
        return okJson({
          rows: [
            { model_id: 'lm', wflow_id: 'lm', model: 'linear_reg', group: 'Algeria', split: 'test', pareto_rank: 0 },
            { model_id: 'rf', wflow_id: 'rf', model: 'rand_forest', group: 'Algeria', split: 'test', pareto_rank: 1 },
            { model_id: 'lm', wflow_id: 'lm', model: 'linear_reg', group: 'Denmark', split: 'test', pareto_rank: 1 },
            { model_id: 'rf', wflow_id: 'rf', model: 'rand_forest', group: 'Denmark', split: 'test', pareto_rank: 0 },
          ],
        });
      }
      return errJson(404, 'unexpected route');
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<ModelLeaderboard />);
    const toggle = await screen.findByRole('button', { name: /pareto front/i });
    expect(screen.queryByTestId('pareto-front-count')).not.toBeInTheDocument();
    fireEvent.click(toggle);

    await waitFor(() => expect(screen.getByTestId('pareto-front-count')).toHaveTextContent('2'));
    expect(screen.getByText('2 models')).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Filter by group'), { target: { value: 'Algeria' } });
    await waitFor(() => expect(screen.getByTestId('pareto-front-count')).toHaveTextContent('1'));
    expect(screen.getByText('1 models')).toBeInTheDocument();
    // The count is drawn in the button's own ink pair, not as a tinted badge.
    expect(screen.getByTestId('pareto-front-count').className).toContain('bg-[var(--on-primary)]');
    expect(screen.getByTestId('pareto-front-count').className).toContain('text-[var(--primary)]');
  });

  it('re-ranks by the desirability the server returns, ahead of the primary metric', async () => {
    const holdout = THREE_MODELS.map((stat) => ({ ...stat, test_rmse_provenance: 'holdout' as const }));
    activeResult = { ...serverBackedResult(holdout), rankingContract: 'provenance-v1' };
    fetchMock = vi.fn().mockImplementation((url: string) => {
      if (typeof url === 'string' && url.includes('/desirability')) {
        return okJson({
          rows: [
            { model_id: 'A', wflow_id: 'wfA', group: null, split: 'test', desirability: 0.95 },
            { model_id: 'C', wflow_id: 'wfC', group: null, split: 'test', desirability: 0.4 },
            { model_id: 'B', wflow_id: 'wfB', group: null, split: 'test', desirability: 0.1 },
          ],
        });
      }
      if (typeof url === 'string' && url.includes('/pareto')) return defaultParetoOkResponse();
      return errJson(404, 'unexpected route');
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<ModelLeaderboard />);
    expect(await screen.findByTitle('1. rand_forest')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /desirability/i }));
    expect(await screen.findByTitle('1. linear_reg')).toBeInTheDocument();
    expect(screen.getByTitle('2. boost_tree')).toBeInTheDocument();
    expect(screen.getByTitle('3. rand_forest')).toBeInTheDocument();
    expect(screen.getByTestId('desirability-rank-note')).toHaveTextContent(/ranked by desirability/i);
  });

  it('posts edited bounds and weights, and drops per-group bounds once the user edits', async () => {
    const nested = [
      mkStat({ model_id: 'lm', wflow_id: 'lm', model: 'linear_reg', group: 'Algeria', test_rmse: 150, test_mae: 80, test_rsq: 0.1 }),
      mkStat({ model_id: 'rf', wflow_id: 'rf', model: 'rand_forest', group: 'Algeria', test_rmse: 170, test_mae: 90, test_rsq: 0.2 }),
      mkStat({ model_id: 'lm', wflow_id: 'lm', model: 'linear_reg', group: 'Denmark', test_rmse: 10, test_mae: 7, test_rsq: 0.4 }),
      mkStat({ model_id: 'rf', wflow_id: 'rf', model: 'rand_forest', group: 'Denmark', test_rmse: 14, test_mae: 9, test_rsq: 0.6 }),
    ];
    activeResult = serverBackedResult(nested);
    const bodies: Array<Record<string, unknown>> = [];
    fetchMock = vi.fn().mockImplementation((url: string, init?: RequestInit) => {
      if (typeof url === 'string' && url.includes('/desirability')) {
        bodies.push(JSON.parse((init?.body as string) ?? '{}'));
        return okJson({
          rows: nested.map((stat) => ({
            model_id: stat.model_id,
            wflow_id: stat.wflow_id,
            group: stat.group,
            split: 'test',
            desirability: stat.model_id === 'rf' ? 0.8 : 0.2,
          })),
        });
      }
      if (typeof url === 'string' && url.includes('/pareto')) return defaultParetoOkResponse();
      return errJson(404, 'unexpected route');
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<ModelLeaderboard />);
    fireEvent.click(await screen.findByRole('button', { name: /desirability/i }));
    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(Object.keys(bodies[0].group_targets as Record<string, unknown>).sort()).toEqual([
      'Algeria',
      'Denmark',
    ]);
    expect(bodies[0].weights).toBeUndefined();

    fireEvent.change(screen.getByRole('spinbutton', { name: 'RMSE weight' }), { target: { value: '3' } });
    await waitFor(() => expect(bodies.length).toBeGreaterThan(1));
    const edited = bodies[bodies.length - 1];
    expect(edited.group_targets).toBeUndefined();
    expect(edited.weights).toMatchObject({ rmse: 3, mae: 1, r_squared: 1 });
    expect((edited.targets as { rmse: { low: number; exponent: number } }).rmse).toMatchObject({
      goal: 'minimize',
      low: 10,
      high: 170,
      exponent: 1,
    });

    fireEvent.click(screen.getByRole('button', { name: 'Use observed bounds' }));
    await waitFor(() => expect(bodies[bodies.length - 1].group_targets).toBeTruthy());
    expect(bodies[bodies.length - 1].weights).toBeUndefined();
  });

  it('scores a target goal in the browser and does not post that goal', async () => {
    activeResult = serverBackedResult(THREE_MODELS);
    fetchMock = vi.fn().mockImplementation((url: string) => {
      if (typeof url === 'string' && url.includes('/desirability')) {
        return okJson({
          rows: THREE_MODELS.map((stat) => ({
            model_id: stat.model_id,
            wflow_id: stat.wflow_id,
            group: null,
            split: 'test',
            desirability: 0.5,
          })),
        });
      }
      if (typeof url === 'string' && url.includes('/pareto')) return defaultParetoOkResponse();
      return errJson(404, 'unexpected route');
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<ModelLeaderboard />);
    fireEvent.click(await screen.findByRole('button', { name: /desirability/i }));
    await waitFor(() => expect(screen.getAllByText('0.500').length).toBeGreaterThan(0));

    fireEvent.click(screen.getByRole('checkbox', { name: 'MAE included' }));
    fireEvent.click(screen.getByRole('checkbox', { name: 'R² included' }));
    await waitFor(() => {
      const posts = fetchMock.mock.calls.filter((call) => String(call[0]).includes('/desirability'));
      const last = JSON.parse((posts[posts.length - 1][1] as RequestInit).body as string) as {
        targets: Record<string, { goal: string }>;
      };
      expect(Object.keys(last.targets)).toEqual(['rmse']);
    });
    const postsBeforeGoal = fetchMock.mock.calls.filter((call) =>
      String(call[0]).includes('/desirability'),
    ).length;

    fireEvent.change(screen.getByRole('combobox', { name: 'RMSE goal' }), { target: { value: 'target' } });

    expect(await screen.findByTitle('1. boost_tree')).toBeInTheDocument();
    expect(screen.getAllByText('1.000').length).toBeGreaterThan(0);
    expect(screen.getByTestId('desirability-rank-note')).toHaveTextContent(/browser/i);
    const posts = fetchMock.mock.calls.filter((call) => String(call[0]).includes('/desirability'));
    expect(posts.length).toBe(postsBeforeGoal);
    for (const call of posts) {
      expect(JSON.stringify(call[1])).not.toContain('"goal":"target"');
    }
  });
});
