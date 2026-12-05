/**
 * StackingPanel picks the ensemble kind from the run's recorded fit mode.
 *
 * - A global (pooled) run has groups in its outputs but one pooled fit per
 *   workflow: Create Stack posts kind 'stack' directly, with the pooled
 *   header and no per-group warning.
 * - A nested run posts kind 'nested' and labels each member's group on its
 *   own line; the per-group accuracy says which test rows chose the weights.
 *   When per-group stacking is refused, nothing is blended (the fit saved
 *   under a workflow's own name is one group's) and the reason is shown.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, cleanup, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

const build = vi.hoisted(() => vi.fn());
const runMode = vi.hoisted(() => vi.fn());
vi.mock('../../../api/diagnostics', () => ({
  buildEnsemble: build,
  getEnsembleRunMode: runMode,
}));
vi.mock('../../../components/charts/SafePlot', () => ({ SafePlot: () => <div /> }));
vi.mock('../EnsembleBuilder', () => ({ EnsembleBuilder: () => <div /> }));
vi.mock('../../../hooks/useChartTheme', () => ({
  useChartTheme: () => ({ baseLayout: { xaxis: {}, yaxis: {} }, colors: {} }),
}));

const activeResult = {
  jobId: 'job-1',
  filterOptions: {
    workflows: ['formula_1_linear_reg', 'formula_1_rand_forest'],
    groups: ['Algeria', 'Denmark'],
    models: [],
    modelTypes: [],
    modelGroups: [],
    splits: [],
  },
};
vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: () => ({ getActiveResult: () => activeResult }),
}));

import { StackingPanel } from '../StackingPanel';

const STACK_RESPONSE = {
  kind: 'stack',
  eval_split: 'test',
  member_metrics: [
    { model: 'formula_1_linear_reg', rmse: 109.1, mae: 80.2, r_squared: 0.4, n: 77 },
    { model: 'formula_1_rand_forest', rmse: 112.3, mae: 82.0, r_squared: 0.35, n: 77 },
  ],
  ensemble_metrics: { rmse: 108.0, mae: 79.0, r_squared: 0.42, n: 77 },
  weights: [
    { model: '(Intercept)', weight: 1.5 },
    { model: 'formula_1_linear_reg', weight: 0.7 },
    { model: 'formula_1_rand_forest', weight: 0.3 },
  ],
  warnings: [],
};

beforeEach(() => {
  build.mockReset();
  runMode.mockReset();
});
afterEach(cleanup);

describe('StackingPanel run mode', () => {
  it('blends a global run with kind stack and no per-group warning', async () => {
    runMode.mockResolvedValue({ fit_mode: 'global', per_group_fits: false });
    build.mockResolvedValue(STACK_RESPONSE);
    render(<StackingPanel />);

    await waitFor(() =>
      expect(screen.getByTestId('stacking-mode-text')).toHaveTextContent(/pooled \(global\) fits/),
    );
    fireEvent.click(screen.getByRole('button', { name: /Create Stack/ }));
    expect(await screen.findByText('Member Weights')).toBeInTheDocument();

    expect(build).toHaveBeenCalledTimes(1);
    expect(build).toHaveBeenCalledWith(expect.objectContaining({ kind: 'stack' }));
    expect(screen.queryByText(/Per-group stacking is not available/)).not.toBeInTheDocument();
    expect(screen.queryByText(/one group/)).not.toBeInTheDocument();
    expect(screen.queryByText(/within each group/)).not.toBeInTheDocument();
    expect(screen.queryByText(/apply only if per-group stacking is unavailable/)).not.toBeInTheDocument();
  });

  it('builds a nested ensemble on a nested run and says which rows chose the weights', async () => {
    runMode.mockResolvedValue({ fit_mode: 'nested', per_group_fits: true });
    build.mockResolvedValue({
      kind: 'nested',
      eval_split: 'test',
      nested_type: 'weighted',
      weights: [
        { country: 'Algeria', model: 'formula_1_linear_reg', rank: 1, rmse: 150.8, weight: 0.67 },
        { country: 'Algeria', model: 'formula_1_rand_forest', rank: 2, rmse: 159.4, weight: 0.33 },
      ],
      accuracy: [
        { country: 'Algeria', model: 'formula_1_linear_reg', rmse: 150.0, mae: 90, r_squared: 0.1, n: 20 },
        { country: 'Algeria', model: 'ensemble', rmse: 149.0, mae: 89, r_squared: 0.12, n: 20 },
      ],
      selection: { ranked_on: 'earlier_half', n_ranking_rows: 19, n_scored_rows: 20 },
      warnings: [],
    });
    render(<StackingPanel />);

    await waitFor(() =>
      expect(screen.getByTestId('stacking-mode-text')).toHaveTextContent(/within each group/),
    );
    fireEvent.click(screen.getByRole('button', { name: /Create Stack/ }));
    expect(await screen.findByText('Member Weights')).toBeInTheDocument();
    expect(build).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'nested', nested_type: 'weighted' }),
    );

    // Group on its own line above the model; nothing truncated.
    const labels = screen.getAllByTestId('member-weight-label');
    expect(labels).toHaveLength(2);
    for (const label of labels) {
      expect(label.className).not.toMatch(/\btruncate\b/);
      const lines = label.querySelectorAll(':scope > span.block');
      expect(lines).toHaveLength(2);
      expect(lines[0]).toHaveTextContent('Algeria');
      expect(lines[1].textContent).toMatch(/^formula_1_/);
    }

    expect(screen.getByText('Per-Group Accuracy (later test rows)')).toBeInTheDocument();
    expect(screen.getByTestId('nested-selection-note')).toHaveTextContent(
      /earlier half of each group's test rows \(19 rows\).*later half \(20 rows\)/,
    );
  });

  it('reports why per-group stacking is unavailable and blends no single group fit', async () => {
    const { ApiError } = await import('../../../api/client');
    runMode.mockResolvedValue({ fit_mode: 'nested', per_group_fits: false });
    build
      .mockRejectedValueOnce(new ApiError(422, 'No nested (per-group) fits were saved for this job.'))
      .mockResolvedValueOnce(STACK_RESPONSE);
    render(<StackingPanel />);
    await waitFor(() =>
      expect(screen.getByTestId('stacking-mode-text')).toHaveTextContent(/within each group/),
    );
    fireEvent.click(screen.getByRole('button', { name: /Create Stack/ }));
    expect(
      await screen.findByText(/Per-group stacking is not available for this nested run/),
    ).toBeInTheDocument();
    expect(screen.getByText(/fitted once per group, so they cannot be blended/)).toBeInTheDocument();
    expect(build).toHaveBeenCalledTimes(1);
    expect(screen.queryByText('Member Weights')).not.toBeInTheDocument();
  });
});
