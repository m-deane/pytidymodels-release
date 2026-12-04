/**
 * Summary Statistics table on a nested run: a Group column names each row's
 * series (shown only when rows carry groups), and an expanded row's Top
 * Features lists only that group's coefficients.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ModelSummaryTable } from '../ModelSummaryTable';
import { useResultsStore } from '../../../../store/resultsStore';
import type { CoefficientRow, RankedModel, WorkflowResult } from '../../../../types/modelResults';

const LINEAR = 'formula_1_linear_reg | linear_reg';
const FOREST = 'formula_1_rand_forest | rand_forest';

function ranked(model_id: string, group: string | undefined, rank: number, test_rmse: number): RankedModel {
  return {
    model_id,
    model: model_id.split(' | ')[1],
    wflow_id: model_id.split(' | ')[0],
    group,
    rank,
    rank_score: test_rmse,
    rank_metric: 'composite_test',
    test_rmse,
    test_rmse_provenance: 'holdout',
  };
}

function coef(group: string, variable: string, coefficient: number): CoefficientRow {
  return {
    variable,
    coefficient,
    model_id: LINEAR,
    model: 'linear_reg',
    wflow_id: 'formula_1_linear_reg',
    group,
  };
}

function renderTable(models: RankedModel[]) {
  return render(
    <ModelSummaryTable
      modelStats={models}
      showTrainMetrics={false}
      showFormula={false}
      showDiagnostics={false}
      showCVMetrics={false}
      selectedModels={[]}
      onSelectModel={() => {}}
      isDark={false}
      searchQuery=""
    />,
  );
}

function tableBody(): HTMLElement {
  const table = screen.getByRole('grid', { name: 'Model comparison results' });
  return within(table).getAllByRole('rowgroup')[1];
}

describe('ModelSummaryTable groups', () => {
  beforeEach(() => {
    const result = {
      id: 'nested-run',
      name: 'nested run',
      timestamp: new Date(),
      jobId: 'nested-job',
      outputs: [],
      stats: [],
      modelStats: [],
      coefficients: [
        coef('Algeria', 'brent', 0.5),
        coef('Algeria', 'wti', -0.2),
        coef('Denmark', 'dubai', 3.1),
        coef('Denmark', 'brent_cracking_nw_europe', -1.4),
      ],
      config: { cvFolds: 0, tuningMethod: 'none', metrics: ['rmse'] },
      filterOptions: {
        workflows: [], groups: ['Algeria', 'Denmark'], models: [], modelTypes: [], modelGroups: [],
        splits: ['train', 'test'], years: [], months: [],
      },
    } as unknown as WorkflowResult;
    useResultsStore.setState({ results: [result], activeResultId: 'nested-run' });
  });

  afterEach(() => {
    useResultsStore.setState({ results: [], activeResultId: null });
  });

  it('shows a Group column naming each row when the rows carry groups', () => {
    renderTable([
      ranked(LINEAR, 'Algeria', 1, 2),
      ranked(FOREST, 'Algeria', 2, 3),
      ranked(FOREST, 'Denmark', 3, 20),
      ranked(LINEAR, 'Denmark', 4, 25),
    ]);
    expect(screen.getByRole('columnheader', { name: /Group/ })).toBeInTheDocument();
    const rows = within(tableBody()).getAllByRole('row');
    for (const country of ['Algeria', 'Denmark']) {
      expect(rows.filter((r) => within(r).queryByText(country, { exact: true }))).toHaveLength(2);
    }
  });

  it('shows no Group column when no row has a group', () => {
    renderTable([ranked(LINEAR, undefined, 1, 2), ranked(FOREST, undefined, 2, 3)]);
    expect(screen.queryByRole('columnheader', { name: /Group/ })).not.toBeInTheDocument();
  });

  it("lists only the expanded row's group coefficients under Top Features", () => {
    renderTable([ranked(LINEAR, 'Algeria', 1, 2), ranked(LINEAR, 'Denmark', 2, 25)]);
    const denmarkRow = within(tableBody())
      .getAllByRole('row')
      .find((r) => within(r).queryByText('Denmark', { exact: true }))!;
    fireEvent.click(within(denmarkRow).getByRole('button', { name: 'Expand row' }));

    expect(screen.getByText('Top Features')).toBeInTheDocument();
    expect(screen.getByTitle('dubai')).toBeInTheDocument();
    expect(screen.getByTitle('brent_cracking_nw_europe')).toBeInTheDocument();
    expect(screen.queryByTitle('brent')).not.toBeInTheDocument();
    expect(screen.queryByTitle('wti')).not.toBeInTheDocument();
  });

  it("marks the best model of each group as 'Best'", () => {
    renderTable([
      ranked(LINEAR, 'Algeria', 1, 2),
      ranked(FOREST, 'Algeria', 2, 3),
      ranked(FOREST, 'Denmark', 3, 20),
      ranked(LINEAR, 'Denmark', 4, 25),
    ]);
    // The rows are ranked on test RMSE, so the lowest RMSE of each group is
    // that group's best.
    const rows = within(tableBody()).getAllByRole('row');
    const best = rows.filter((r) => within(r).queryByText('Best', { exact: true }));
    expect(best).toHaveLength(2);
    expect(best.map((r) => (within(r).queryByText('Algeria') ? 'Algeria' : 'Denmark')).sort()).toEqual([
      'Algeria',
      'Denmark',
    ]);
  });

  it("gives 'Best' to the lowest test RMSE in each group and marks higher ones as worse", () => {
    renderTable([
      ranked(LINEAR, 'Algeria', 1, 2),
      ranked(FOREST, 'Algeria', 2, 3),
      ranked(FOREST, 'Denmark', 3, 20),
      ranked(LINEAR, 'Denmark', 4, 25),
    ]);
    const rows = within(tableBody()).getAllByRole('row');
    const rowFor = (model: string, group: string) =>
      rows.find(
        (r) =>
          within(r).queryByText(group, { exact: true }) &&
          (r.textContent ?? '').includes(model.split(' | ')[0]),
      )!;
    // Test RMSE 2 leads Algeria, 20 leads Denmark.
    expect(within(rowFor(LINEAR, 'Algeria')).queryByText('Best', { exact: true })).toBeInTheDocument();
    expect(within(rowFor(FOREST, 'Denmark')).queryByText('Best', { exact: true })).toBeInTheDocument();
    expect(within(rowFor(FOREST, 'Algeria')).queryByText('Best', { exact: true })).not.toBeInTheDocument();
    // The runner-up's delta is positive (a higher error) and coloured as worse.
    const delta = within(rowFor(FOREST, 'Algeria')).getByText('+1.00');
    expect(delta.className).toContain('text-[var(--destructive-text)]');
  });
});
