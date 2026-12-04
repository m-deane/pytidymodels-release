/**
 * Member Weights card with negative weights (an Elastic Net stack): the badge
 * counts every non-zero member, and a negative member has a bar left of zero
 * and is not greyed out.
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, cleanup, fireEvent, within } from '@testing-library/react';
import '@testing-library/jest-dom';

const build = vi.hoisted(() => vi.fn());
const runMode = vi.hoisted(() => vi.fn());
vi.mock('../../../api/diagnostics', () => ({ buildEnsemble: build, getEnsembleRunMode: runMode }));
vi.mock('../../../components/charts/SafePlot', () => ({ SafePlot: () => <div /> }));
vi.mock('../EnsembleBuilder', () => ({ EnsembleBuilder: () => <div /> }));
vi.mock('../../../hooks/useChartTheme', () => ({
  useChartTheme: () => ({ baseLayout: { xaxis: {}, yaxis: {} }, colors: {} }),
}));
vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: () => ({
    getActiveResult: () => ({
      jobId: 'job-neg',
      filterOptions: {
        workflows: ['boost_tree', 'decision_tree', 'rand_forest', 'linear_reg', 'null_model'],
        groups: [],
        models: [],
        modelTypes: [],
        modelGroups: [],
        splits: [],
      },
    }),
  }),
}));

import { StackingPanel } from '../StackingPanel';

afterEach(cleanup);

describe('Member Weights with negative weights', () => {
  it('counts negative members as active and draws them left of zero', async () => {
    runMode.mockResolvedValue({ fit_mode: 'standard', per_group_fits: false });
    build.mockResolvedValue({
      kind: 'stack',
      eval_split: 'test',
      member_metrics: [],
      ensemble_metrics: { rmse: 46.03, mae: 30, r_squared: 0.1, n: 39 },
      weights: [
        { model: '(Intercept)', weight: 425.5083 },
        { model: 'boost_tree', weight: 0.11 },
        { model: 'decision_tree', weight: -0.02 },
        { model: 'rand_forest', weight: -0.09 },
        { model: 'linear_reg', weight: -0.45 },
        { model: 'null_model', weight: 0 },
      ],
      warnings: [],
    });
    render(<StackingPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /Create Stack/ }));

    expect(await screen.findByText('4 of 5 active')).toBeInTheDocument();
    expect(screen.getByTestId('member-weight-legend')).toHaveTextContent('negative weight to the left');

    const rows = screen.getAllByTestId('member-weight-row');
    const rowOf = (model: string) => rows.find((r) => within(r).queryByText(model))!;

    const linear = rowOf('linear_reg');
    const linearBar = within(linear).getByTestId('member-weight-bar');
    expect(linearBar).toHaveAttribute('data-side', 'negative');
    expect(parseFloat(linearBar.style.width)).toBeGreaterThan(0);
    expect(parseFloat(linearBar.style.left) + parseFloat(linearBar.style.width)).toBeCloseTo(50);
    expect(within(linear).getByTestId('member-weight-label').className).toContain('text-[var(--text-primary)]');
    expect(within(linear).getByText('-0.45')).toBeInTheDocument();

    const boost = within(rowOf('boost_tree')).getByTestId('member-weight-bar');
    expect(boost).toHaveAttribute('data-side', 'positive');
    expect(boost.style.left).toBe('50%');
    // The largest coefficient has the longest bar.
    expect(parseFloat(linearBar.style.width)).toBeGreaterThan(parseFloat(boost.style.width));

    const unused = rowOf('null_model');
    expect(within(unused).getByTestId('member-weight-bar')).toHaveAttribute('data-side', 'zero');
    expect(within(unused).getByTestId('member-weight-label').className).toContain('text-[var(--text-muted)]');
  });
});
