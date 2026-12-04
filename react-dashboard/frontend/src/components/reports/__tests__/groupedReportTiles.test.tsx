/**
 * Report tiles on a grouped run (2 models x 3 groups), and filters reaching
 * tiles that are already on screen.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ReportTile } from '../ReportTile';
import { useReportTileStore, type ReportTile as ReportTileType } from '../../../store/reportTileStore';
import { useResultsStore } from '../../../store/resultsStore';
import { REPORTS_GROUP_FILTER_ID, useReportFilterStore } from '../../../store/reportFilterStore';
import type { CoefficientRow, ModelStats, OutputRow, WorkflowResult } from '../../../types/modelResults';
import { drawnPlots } from './plotMock';

vi.mock('../../charts/SafePlot', async () => (await import('./plotMock')).safePlotModule());

const GROUPS = ['Algeria', 'Denmark', 'Italy'];
const MODELS = ['linear_reg', 'decision_tree'];
const idOf = (model: string) => `formula_1_${model} | ${model}`;

function groupedResult(id = 'grouped'): WorkflowResult {
  const outputs: OutputRow[] = [];
  const modelStats: ModelStats[] = [];
  const coefficients: CoefficientRow[] = [];
  MODELS.forEach((model, mi) => {
    GROUPS.forEach((group, gi) => {
      modelStats.push({
        model_id: idOf(model),
        model,
        wflow_id: `formula_1_${model}`,
        group,
        // decision_tree wins in Denmark only.
        test_rmse: group === 'Denmark' ? 20 - mi : 10 * (gi + 1) + mi,
        test_rsq: 0.9 - 0.1 * gi - 0.05 * mi,
        train_rmse: 5 + gi + mi,
        // The second model is the more autocorrelated one in every group.
        durbin_watson: 1.2 + 0.1 * gi - 0.5 * mi,
      });
      for (let d = 0; d < 6; d += 1) {
        outputs.push({
          date: `2024-01-0${d + 1}`,
          actuals: 100 * (gi + 1) + d,
          fitted: 100 * (gi + 1) + d - 1 - mi,
          residuals: (d % 2 === 0 ? 1 : -1) * (1 + mi + gi),
          model_id: idOf(model),
          model,
          wflow_id: `formula_1_${model}`,
          group,
          split: d < 4 ? 'train' : 'test',
        });
      }
      for (const variable of ['Intercept', 'brent', 'wti']) {
        coefficients.push({
          variable,
          coefficient: variable === 'Intercept' ? 500 : (gi + 1) * (variable === 'brent' ? -2 : 3) + mi,
          std_error: model === 'linear_reg' ? 0.5 : undefined,
          model_id: idOf(model),
          model,
          wflow_id: `formula_1_${model}`,
          group,
        });
      }
    });
  });
  return {
    id,
    name: 'Grouped run',
    timestamp: new Date(),
    outputs,
    coefficients,
    stats: [],
    modelStats,
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: {
      workflows: [],
      groups: GROUPS,
      models: MODELS.map(idOf),
      modelTypes: [],
      modelGroups: [],
      splits: ['train', 'test'],
    },
  } as WorkflowResult;
}

function activate(result: WorkflowResult) {
  act(() => {
    const store = useResultsStore.getState();
    store.addResult(result);
    store.setActiveResult(result.id);
  });
}

const handlers = { onRemove: vi.fn(), onResize: vi.fn(), onEdit: vi.fn() };
const renderTile = (tile: ReportTileType) => render(<ReportTile tile={tile} {...handlers} />);

const table = (tableVariant: string, columns?: string[]): ReportTileType => ({
  id: `table-${tableVariant}`,
  type: 'table',
  title: 'Table',
  config: { tableVariant: tableVariant as never, columns },
  size: 'large',
});
const chart = (chartVariant: string, config: Record<string, unknown> = {}): ReportTileType => ({
  id: `chart-${chartVariant}`,
  type: 'chart',
  title: 'Chart',
  config: { chartVariant: chartVariant as never, ...config },
  size: 'medium',
});
const filterTile = (filterType: string, displayAs = 'checkbox_list'): ReportTileType => ({
  id: `filter-${filterType}`,
  type: 'filter',
  title: 'Filter',
  config: { filterType: filterType as never, displayAs: displayAs as never, label: filterType },
  size: 'small',
});

const setFilter = (id: string, filterType: 'model' | 'group' | 'split', selectedValues: string[]) =>
  act(() => {
    useReportFilterStore.getState().setFilter(id, { tileId: id, filterType, selectedValues });
  });

const headers = (container: HTMLElement) => Array.from(container.querySelectorAll('th')).map((th) => th.textContent);
const bodyRows = (container: HTMLElement) =>
  Array.from(container.querySelectorAll('tbody tr')).map((tr) =>
    Array.from(tr.querySelectorAll('td')).map((td) => td.textContent ?? ''),
  );
const note = (container: HTMLElement) => container.querySelector('[data-testid="tile-note"]')?.textContent ?? '';

beforeEach(() => {
  act(() => {
    useReportTileStore.getState().applyTemplate('blank');
    useReportFilterStore.getState().clearAllFilters();
    useReportFilterStore.setState({ resultId: null });
    const store = useResultsStore.getState();
    for (const r of store.results ?? []) store.removeResult(r.id);
  });
  activate(groupedResult());
});

describe('filters reach tiles already on screen', () => {
  it('a model filter set after render narrows a table', () => {
    const { container } = renderTile(table('metrics_summary', ['model', 'test_rmse']));
    expect(bodyRows(container)).toHaveLength(6);

    setFilter('f1', 'model', [idOf('decision_tree')]);
    const rows = bodyRows(container);
    expect(rows).toHaveLength(3);
    expect(rows.every((r) => r[0] === 'decision_tree')).toBe(true);

    act(() => useReportFilterStore.getState().clearFilter('f1'));
    expect(bodyRows(container)).toHaveLength(6);
  });

  it('a group filter set after render narrows a chart', () => {
    const { container } = renderTile(chart('model_comparison_bar', { dataField: 'test_rmse' }));
    expect(drawnPlots(container)[0].data.map((t) => t.name)).toEqual(GROUPS);

    setFilter(REPORTS_GROUP_FILTER_ID, 'group', ['Denmark']);
    const traces = drawnPlots(container)[0].data;
    expect(traces.map((t) => t.name)).toEqual(['Denmark']);
    expect(traces[0].x).toEqual(MODELS);
    expect(traces[0].y).toEqual([20, 19]);
  });

  it('a split filter narrows the residuals of the fit a chart draws', () => {
    const { container } = renderTile(chart('residuals_vs_fitted'));
    expect(drawnPlots(container)[0].data[0].x).toHaveLength(6);
    setFilter('f1', 'split', ['test']);
    expect(drawnPlots(container)[0].data[0].x).toHaveLength(2);
  });

  it('says so when the filters leave nothing', () => {
    const { container } = renderTile(chart('model_comparison_bar'));
    setFilter('f1', 'model', ['no such model']);
    expect(container.textContent).toContain('No data for Model Comparison with the current filters');
  });
});

describe('tiles that list fits name the group', () => {
  it('the metrics table has a group column with all groups and a note with one', () => {
    const { container } = renderTile(table('metrics_summary', ['model', 'test_rmse']));
    expect(headers(container)).toEqual(['model', 'group', 'test rmse']);
    expect(new Set(bodyRows(container).map((r) => r[1]))).toEqual(new Set(GROUPS));
    expect(note(container)).toBe('');

    setFilter(REPORTS_GROUP_FILTER_ID, 'group', ['Italy']);
    expect(headers(container)).toEqual(['model', 'test rmse']);
    expect(bodyRows(container)).toEqual([
      ['linear_reg', '30.0000'],
      ['decision_tree', '31.0000'],
    ]);
    expect(note(container)).toBe('Italy');
  });

  it('the coefficients table shows every row with its model and group', () => {
    const { container } = renderTile(table('coefficients', ['variable', 'coefficient']));
    expect(headers(container)).toEqual(['model', 'group', 'variable', 'coefficient']);
    const rows = bodyRows(container);
    expect(rows).toHaveLength(18);
    expect(rows[0]).toEqual(['linear_reg', 'Algeria', 'Intercept', '500.0000']);
    expect(new Set(rows.map((r) => `${r[0]}|${r[1]}`)).size).toBe(6);
  });

  it('the model filter narrows the coefficient rows', () => {
    const { container } = renderTile(table('coefficients', ['variable', 'coefficient']));
    setFilter('f1', 'model', [idOf('linear_reg')]);
    const rows = bodyRows(container);
    expect(rows).toHaveLength(9);
    // One model left: no model column.
    expect(headers(container)).toEqual(['group', 'variable', 'coefficient']);
  });

  it('keeps the rows of a pooled fit when a group is chosen', () => {
    const result = groupedResult('pooled');
    result.coefficients = [
      ...result.coefficients,
      { variable: 'brent', coefficient: 7, model_id: 'pooled_lm', model: 'pooled_lm', wflow_id: 'pooled_lm', group: 'global' },
    ];
    activate(result);
    const { container } = renderTile(table('coefficients', ['variable', 'coefficient']));
    setFilter(REPORTS_GROUP_FILTER_ID, 'group', ['Denmark']);
    const rows = bodyRows(container);
    expect(rows).toHaveLength(7);
    expect(rows[rows.length - 1]).toEqual(['pooled_lm', 'pooled · all groups', 'brent', '7.0000']);
    expect(rows.filter((r) => r[1] === 'Denmark')).toHaveLength(6);
  });

  it('states the total when a table is cut', () => {
    const result = groupedResult('many');
    result.modelStats = Array.from({ length: 250 }, (_, i) => ({
      model_id: `m${i}`,
      model: `model_${i}`,
      wflow_id: `m${i}`,
      test_rmse: i,
    }));
    result.outputs = [];
    activate(result);
    const { container } = renderTile(table('metrics_summary', ['model', 'test_rmse']));
    expect(bodyRows(container)).toHaveLength(200);
    expect(note(container)).toBe('Showing first 200 of 250 fits');
  });
});

describe('single-fit and ranking tiles say which group they describe', () => {
  it('the best-model card ranks inside the first group and names it', () => {
    const { container } = renderTile({
      id: 'card',
      type: 'metric_card',
      title: 'Best',
      config: { metric: 'best_model' },
      size: 'small',
    });
    expect(container.textContent).toContain('linear_reg');
    expect(note(container)).toBe('lowest test RMSE · Algeria · 1 of 3 groups');

    // In Denmark the other model wins.
    setFilter(REPORTS_GROUP_FILTER_ID, 'group', ['Denmark']);
    expect(container.textContent).toContain('decision_tree');
    expect(note(container)).toBe('lowest test RMSE · Denmark');
  });

  it('a numeric card names the model and group whose value it shows', () => {
    const { container } = renderTile({
      id: 'card',
      type: 'metric_card',
      title: 'RMSE',
      config: { metric: 'test_rmse', higherIsBetter: false },
      size: 'small',
    });
    expect(container.textContent).toContain('10.0000');
    expect(note(container)).toBe('linear_reg · lowest of 2 models · Algeria · 1 of 3 groups');
  });

  it('a Durbin-Watson card shows the fit the residual tiles describe, not the lowest value', () => {
    const { container } = renderTile({
      id: 'dw',
      type: 'metric_card',
      title: 'Durbin-Watson',
      config: { metric: 'durbin_watson', format: 'number' },
      size: 'small',
    });
    // linear_reg in Algeria is 1.2; decision_tree, at 0.7, is lower and further from 2.
    expect(container.textContent).toContain('1.2000');
    expect(container.textContent).not.toContain('0.7000');
    expect(note(container)).toBe('linear_reg · 1 of 2 models · Algeria · 1 of 3 groups');
    expect(note(container)).not.toMatch(/lowest|highest/);

    // The same fit a residual chart draws.
    const residuals = renderTile(chart('residual_histogram'));
    expect(note(residuals.container)).toBe(note(container));

    // Filtered to the other model, the card follows.
    setFilter('f', 'model', [idOf('decision_tree')]);
    expect(container.textContent).toContain('0.7000');
    expect(note(container)).toBe('decision_tree · Algeria · 1 of 3 groups');
  });

  it('the model summary prints the scope', () => {
    const { container } = renderTile({ id: 'sum', type: 'model_summary', title: 'Summary', config: {}, size: 'large' });
    expect(container.textContent).toContain('linear_reg');
    expect(note(container)).toBe('lowest test RMSE of 2 models · Algeria · 1 of 3 groups');
  });

  it('forecast vs actuals gets one group, so each series has one point per date', () => {
    const { container } = renderTile(chart('forecast_vs_actuals'));
    const traces = drawnPlots(container)[0].data;
    expect(traces.length).toBeGreaterThan(0);
    for (const trace of traces) {
      const x = trace.x as string[];
      expect(x).toHaveLength(6);
      expect(new Set(x).size).toBe(6);
    }
    expect(note(container)).toBe('Algeria · 1 of 3 groups');
  });

  it('a residual chart draws one fit and names it', () => {
    const { container } = renderTile(chart('residual_histogram'));
    expect(drawnPlots(container)[0].data[0].x).toHaveLength(6);
    expect(note(container)).toBe('linear_reg · 1 of 2 models · Algeria · 1 of 3 groups');
  });

  it('the coefficient forest plot draws one fit of one group', () => {
    const { container } = renderTile(chart('coefficient_forest'));
    const plotted = drawnPlots(container)[0].data.find((t) => Array.isArray(t.y) && (t.y as unknown[]).length > 0);
    expect(new Set(plotted?.y as string[])).toEqual(new Set(['brent', 'wti']));
    expect(note(container)).toBe('linear_reg · 1 of 2 models · Algeria · 1 of 3 groups');
  });
});

describe('charts are drawn by the shared components at a fixed height', () => {
  it('gives every tile-scoped plot a numeric height by tile size', () => {
    for (const [size, height] of [['small', '220'], ['medium', '260'], ['large', '340']] as const) {
      const { container, unmount } = renderTile({ ...chart('model_comparison_bar'), size });
      expect(drawnPlots(container)[0].height).toBe(height);
      unmount();
    }
  });

  it('draws the Q-Q tile with the shared chart: normal quantiles first, reference line second', () => {
    const result = groupedResult('qq');
    result.outputs = Array.from({ length: 200 }, (_, i) => ({
      date: new Date(2020, 0, i + 1).toISOString(),
      actuals: 1,
      fitted: 1,
      residuals: Math.sin(i * 12.9898) * 43758.5453 - Math.floor(Math.sin(i * 12.9898) * 43758.5453) - 0.5,
      model_id: 'm',
      model: 'lm',
      wflow_id: 'm',
      split: 'test' as const,
    }));
    result.modelStats = [{ model_id: 'm', model: 'lm', wflow_id: 'm', test_rmse: 1 }];
    result.filterOptions = { ...result.filterOptions, groups: [] };
    activate(result);

    const { container } = renderTile(chart('residual_qq'));
    const [plot] = drawnPlots(container);
    const xs = plot.data[0].x as number[];
    expect(xs).toHaveLength(200);
    expect(plot.data[1].x).toHaveLength(2);
    // Normal quantiles are densest in the middle: no gap around zero.
    const lo = Math.min(...xs);
    const hi = Math.max(...xs);
    const central = xs.filter((x) => Math.abs((x - lo) / (hi - lo) - 0.5) < 1 / 12).length;
    expect(central / xs.length).toBeGreaterThan(0.2);
    expect(xs.some((x) => Math.abs(x) < 0.05)).toBe(true);
  });
});

describe('filter tiles', () => {
  it('lists each model once, by name', () => {
    renderTile(filterTile('model'));
    const boxes = screen.getAllByRole('checkbox');
    expect(boxes).toHaveLength(2);
    expect(screen.getByRole('checkbox', { name: 'linear_reg' })).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: 'decision_tree' })).toBeInTheDocument();
  });

  it('stores the model id when a model is ticked', () => {
    const tile = filterTile('model');
    renderTile(tile);
    fireEvent.click(screen.getByRole('checkbox', { name: 'decision_tree' }));
    expect(useReportFilterStore.getState().filters[tile.id].selectedValues).toEqual([idOf('decision_tree')]);
  });

  it('a group filter tile and the report group selection are one value', () => {
    const tile = filterTile('group', 'dropdown');
    const { container } = renderTile(tile);
    const select = container.querySelector('select')!;
    expect(Array.from(select.options).map((o) => o.textContent)).toEqual(['All', ...GROUPS]);

    fireEvent.change(select, { target: { value: 'Denmark' } });
    const filters = useReportFilterStore.getState().filters;
    expect(filters[REPORTS_GROUP_FILTER_ID].selectedValues).toEqual(['Denmark']);
    expect(filters[tile.id]).toBeUndefined();

    // Set from the header selector: the tile shows it.
    setFilter(REPORTS_GROUP_FILTER_ID, 'group', ['Italy']);
    expect(select.value).toBe('Italy');
  });

  it('says a run has no groups instead of offering "global"', () => {
    const result = groupedResult('ungrouped');
    result.outputs = result.outputs.map((o) => ({ ...o, group: 'global' }));
    result.modelStats = result.modelStats.map((s) => ({ ...s, group: undefined }));
    result.filterOptions = { ...result.filterOptions, groups: ['global'] };
    activate(result);
    const { container } = renderTile(filterTile('group', 'dropdown'));
    expect(container.querySelector('select')).toBeNull();
    expect(container.textContent).toContain('This run has no groups.');
  });

  it('drops a selection the active run cannot match', () => {
    const tile = filterTile('model');
    setFilter(tile.id, 'model', [idOf('linear_reg'), 'model of another run']);
    renderTile(tile);
    expect(useReportFilterStore.getState().filters[tile.id].selectedValues).toEqual([idOf('linear_reg')]);

    // A run with other models: nothing of the selection is left.
    const other = groupedResult('other');
    other.modelStats = [{ model_id: 'x', model: 'xgb', wflow_id: 'x', test_rmse: 1 }];
    activate(other);
    expect(useReportFilterStore.getState().filters[tile.id]).toBeUndefined();
    expect(within(document.body).getAllByRole('checkbox')).toHaveLength(1);
  });

  it('applying a template clears tile filters and keeps the group selection', () => {
    setFilter('some-tile', 'model', [idOf('linear_reg')]);
    setFilter(REPORTS_GROUP_FILTER_ID, 'group', ['Denmark']);
    act(() => useReportTileStore.getState().applyTemplate('model_comparison'));
    const filters = useReportFilterStore.getState().filters;
    expect(Object.keys(filters)).toEqual([REPORTS_GROUP_FILTER_ID]);
  });
});
