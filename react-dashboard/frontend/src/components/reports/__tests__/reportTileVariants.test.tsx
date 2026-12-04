/**
 * Tests for new report tile chart and table variants.
 * Covers: 11 new chart variants, 4 new table variants, 2 new templates,
 * and correlation computation edge cases.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ReportTile } from '../ReportTile';
import { useReportTileStore, type ReportTile as ReportTileType } from '../../../store/reportTileStore';
import { useResultsStore } from '../../../store/resultsStore';
import { useWorkflowStore } from '../../../store/workflowStore';
import { drawnPlots, drawnText } from './plotMock';

// jsdom cannot draw Plotly charts; the figure each tile hands to Plotly is
// written into the DOM instead, so the tests below read what would be drawn.
vi.mock('../../charts/SafePlot', async () => (await import('./plotMock')).safePlotModule());

// ============================================
// Mock data
// ============================================

const mockOutputs = [
  { date: '2024-01-01', actuals: 10, fitted: 9.5, residuals: 0.5, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'train' as const },
  { date: '2024-01-02', actuals: 12, fitted: 11.8, residuals: 0.2, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'train' as const },
  { date: '2024-01-03', actuals: 11, fitted: 11.2, residuals: -0.2, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test' as const },
  { date: '2024-01-04', actuals: 13, fitted: 12.7, residuals: 0.3, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test' as const },
  { date: '2024-01-05', actuals: 14, fitted: 13.1, residuals: 0.9, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test' as const },
  { date: '2024-01-06', actuals: 15, fitted: 14.5, residuals: 0.5, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test' as const },
  { date: '2024-01-07', actuals: 16, fitted: 15.2, residuals: 0.8, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test' as const },
  { date: '2024-01-08', actuals: 17, fitted: 16.8, residuals: 0.2, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test' as const },
];

const mockCoefficients = [
  { variable: 'x1', coefficient: 2.5, std_error: 0.3, p_value: 0.001, vif: 1.2, model_id: 'm1', model: 'linear', wflow_id: 'w1' },
  { variable: 'x2', coefficient: -1.3, std_error: 0.5, p_value: 0.05, vif: 1.5, model_id: 'm1', model: 'linear', wflow_id: 'w1' },
  { variable: '(Intercept)', coefficient: 5.0, std_error: 0.1, p_value: 0.0001, vif: undefined, model_id: 'm1', model: 'linear', wflow_id: 'w1' },
];

const mockModelStats = [
  { model_id: 'm1', model: 'linear', wflow_id: 'w1', test_rmse: 0.5, test_mae: 0.4, test_mape: 0.03, test_smape: 0.03, test_rsq: 0.95, train_rmse: 0.3, train_mae: 0.2, train_rsq: 0.97, n_obs_train: 100, n_obs_test: 20, n_params: 3, aic: 120, bic: 130, durbin_watson: 1.95 },
  { model_id: 'm2', model: 'rf', wflow_id: 'w2', test_rmse: 0.6, test_mae: 0.5, test_mape: 0.04, test_smape: 0.04, test_rsq: 0.90, train_rmse: 0.2, train_mae: 0.15, train_rsq: 0.99, n_obs_train: 100, n_obs_test: 20, n_params: 10 },
  { model_id: 'm3', model: 'xgboost', wflow_id: 'w3', test_rmse: 0.55, test_mae: 0.45, test_mape: 0.035, test_smape: 0.035, test_rsq: 0.92, train_rmse: 0.1, train_mae: 0.08, train_rsq: 0.995, n_obs_train: 100, n_obs_test: 20, n_params: 50 },
];

const mockParsedData = {
  columns: ['date', 'x1', 'x2', 'x3', 'target'],
  data: [
    { date: '2024-01-01', x1: 1.0, x2: 2.0, x3: null, target: 10 },
    { date: '2024-01-02', x1: 2.0, x2: 4.0, x3: 3.0, target: 12 },
    { date: '2024-01-03', x1: 3.0, x2: 6.0, x3: null, target: 14 },
    { date: '2024-01-04', x1: 4.0, x2: 8.0, x3: 5.0, target: 16 },
    { date: '2024-01-05', x1: 5.0, x2: 10.0, x3: 7.0, target: 18 },
  ],
  dtypes: { date: 'date', x1: 'number', x2: 'number', x3: 'number', target: 'number' } as Record<string, string>,
  columnInfo: [
    { name: 'date', dtype: 'date', nullCount: 0, uniqueCount: 5, sample: [] },
    { name: 'x1', dtype: 'number', nullCount: 0, uniqueCount: 5, sample: [] },
    { name: 'x2', dtype: 'number', nullCount: 0, uniqueCount: 5, sample: [] },
    { name: 'x3', dtype: 'number', nullCount: 2, uniqueCount: 3, sample: [] },
    { name: 'target', dtype: 'number', nullCount: 0, uniqueCount: 5, sample: [] },
  ],
  rowCount: 5,
  parseErrors: [],
};

// ============================================
// Setup helpers
// ============================================

function setMockActiveResult() {
  const store = useResultsStore.getState();
  // Add a result with our mock data
  store.addResult({
    id: 'test-result',
    name: 'Test Run',
    timestamp: new Date(),
    outputs: mockOutputs,
    coefficients: mockCoefficients,
    stats: [],
    modelStats: mockModelStats,
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: { workflows: ['w1'], groups: [], models: ['m1'], modelTypes: [], modelGroups: [], splits: ['train', 'test'] },
  });
  store.setActiveResult('test-result');
}

/**
 * Install an arbitrary active result. Used by the robustness tests below to
 * exercise rank-only, classification, empty and null-field shapes that the
 * standard mock data does not cover.
 */
function setActiveResult(partial: {
  outputs?: typeof mockOutputs | Record<string, unknown>[];
  coefficients?: typeof mockCoefficients | Record<string, unknown>[];
  modelStats?: typeof mockModelStats | Record<string, unknown>[];
}) {
  const store = useResultsStore.getState();
  store.addResult({
    id: 'custom-result',
    name: 'Custom Run',
    timestamp: new Date(),
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    outputs: (partial.outputs ?? []) as any,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    coefficients: (partial.coefficients ?? []) as any,
    stats: [],
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    modelStats: (partial.modelStats ?? []) as any,
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: { workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [] },
  });
  store.setActiveResult('custom-result');
}

function setMockParsedData() {
  const store = useWorkflowStore.getState();
  const fileId = 'test-file';
  store.addFile({
    id: fileId,
    name: 'test.csv',
    size: 1000,
    rows: 5,
    columns: 5,
    status: 'ready',
    parsedData: mockParsedData,
    uploadedAt: new Date(),
  });
  store.setDataConfig({ ...store.dataConfig, selectedFileId: fileId });
}

const defaultHandlers = {
  onRemove: vi.fn(),
  onResize: vi.fn(),
  onEdit: vi.fn(),
};

function renderTile(tile: ReportTileType) {
  return render(<ReportTile tile={tile} {...defaultHandlers} />);
}

function makeChartTile(chartVariant: string, config: Record<string, unknown> = {}): ReportTileType {
  return {
    id: 'test-tile',
    type: 'chart',
    title: `Test ${chartVariant}`,
    config: { chartVariant: chartVariant as ReportTileType['config']['chartVariant'], ...config },
    size: 'medium',
  };
}

function makeTableTile(tableVariant: string): ReportTileType {
  return {
    id: 'test-tile',
    type: 'table',
    title: `Test ${tableVariant}`,
    config: { tableVariant: tableVariant as ReportTileType['config']['tableVariant'] },
    size: 'medium',
  };
}

// ============================================
// Tests
// ============================================

beforeEach(() => {
  useReportTileStore.getState().applyTemplate('blank');
  // Clear results
  const resultsStore = useResultsStore.getState();
  if (resultsStore.results) {
    for (const r of resultsStore.results) {
      resultsStore.removeResult(r.id);
    }
  }
});

describe('New Chart Variants', () => {
  describe('Data Exploration charts', () => {
    it('distribution_histogram renders without error with data', () => {
      setMockParsedData();
      const { container } = renderTile(makeChartTile('distribution_histogram', { columnName: 'x1' }));
      expect(container.querySelector('svg')).toBeTruthy();
      const [plot] = drawnPlots(container);
      const counts = plot.data[0].y as number[];
      expect(counts.reduce((a, b) => a + b, 0)).toBe(5);
    });

    it('distribution_histogram shows placeholder without column name', () => {
      setMockParsedData();
      const { container } = renderTile(makeChartTile('distribution_histogram'));
      expect(container.textContent).toContain('No data for');
    });

    it('time_series_overview renders without error with data', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('time_series_overview'));
      expect(container.querySelector('svg')).toBeTruthy();
      // One line through the eight actual values, in date order.
      const [plot] = drawnPlots(container);
      expect(plot.data[0].mode).toBe('lines');
      expect(plot.data[0].y).toEqual([10, 12, 11, 13, 14, 15, 16, 17]);
    });

    it('time_series_overview shows placeholder without data', () => {
      const { container } = renderTile(makeChartTile('time_series_overview'));
      expect(container.textContent).toContain('No data for');
    });

    it('correlation_heatmap renders without error with data', () => {
      setMockParsedData();
      const { container } = renderTile(makeChartTile('correlation_heatmap'));
      expect(container.querySelector('svg')).toBeTruthy();
      // A heatmap with one cell per pair of numeric columns
      const [plot] = drawnPlots(container);
      expect(plot.data[0].type).toBe('heatmap');
      const z = plot.data[0].z as number[][];
      expect(z).toHaveLength(4);
      expect(z.every((row) => row.length === 4)).toBe(true);
    });

    it('correlation_heatmap shows placeholder when no file selected', () => {
      // Clear the selected file to ensure no parsed data
      const store = useWorkflowStore.getState();
      store.setDataConfig({ ...store.dataConfig, selectedFileId: null });
      const { container } = renderTile(makeChartTile('correlation_heatmap'));
      expect(container.textContent).toContain('No data for');
    });

    it('top_correlations renders without error with data', () => {
      setMockParsedData();
      const { container } = renderTile(makeChartTile('top_correlations'));
      expect(container.querySelector('svg')).toBeTruthy();
      const [plot] = drawnPlots(container);
      // x1, x2 and target move together exactly; pairs carry the full names.
      expect(plot.data[0].y).toContain('x1 / x2');
      expect((plot.data[0].x as number[]).every((r) => Math.abs(r) <= 1)).toBe(true);
    });

    it('missing_values renders without error with data', () => {
      setMockParsedData();
      const { container } = renderTile(makeChartTile('missing_values'));
      // x3 has 2 missing values, so we should see the chart
      expect(container.querySelector('svg')).toBeTruthy();
      const [plot] = drawnPlots(container);
      expect(plot.data[0].y).toEqual(['x3']);
      expect(plot.data[0].customdata).toEqual([2]);
    });

    it('missing_values shows message when no missing values', () => {
      // Use data with no missing values
      const store = useWorkflowStore.getState();
      const noMissingData = {
        ...mockParsedData,
        // Missing values are counted from the rows, so the rows carry none.
        data: mockParsedData.data.map((row, i) => ({ ...row, x3: i + 1 })),
        columnInfo: mockParsedData.columnInfo.map((c) => ({ ...c, nullCount: 0 })),
      };
      store.addFile({
        id: 'no-missing',
        name: 'no-missing.csv',
        size: 100,
        rows: 5,
        columns: 5,
        status: 'ready' as const,
        parsedData: noMissingData,
        uploadedAt: new Date(),
      });
      store.setDataConfig({ ...store.dataConfig, selectedFileId: 'no-missing' });

      const { container } = renderTile(makeChartTile('missing_values'));
      expect(container.textContent).toContain('No missing values');
    });
  });

  describe('Model Details charts', () => {
    it('actual_vs_fitted_scatter renders without error', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('actual_vs_fitted_scatter'));
      expect(container.querySelector('svg')).toBeTruthy();
      // One marker per output row
      const [plot] = drawnPlots(container);
      expect(plot.data[0].mode).toBe('markers');
      expect(plot.data[0].x).toHaveLength(8);
    });

    it('actual_vs_fitted_scatter includes reference line', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('actual_vs_fitted_scatter'));
      // The second trace is the dashed line where fitted equals actual
      const [plot] = drawnPlots(container);
      expect(plot.data[1].mode).toBe('lines');
      expect(plot.data[1].x).toEqual(plot.data[1].y);
    });

    it('residuals_vs_fitted renders without error', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('residuals_vs_fitted'));
      expect(container.querySelector('svg')).toBeTruthy();
      const [plot] = drawnPlots(container);
      expect(plot.data[0].mode).toBe('markers');
      expect(plot.data[0].y).toHaveLength(8);
    });

    it('residuals_vs_fitted includes zero line', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('residuals_vs_fitted'));
      const [plot] = drawnPlots(container);
      expect(plot.data[1].mode).toBe('lines');
      expect(plot.data[1].y).toEqual([0, 0]);
    });

    it('acf_plot renders without error', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('acf_plot'));
      expect(container.querySelector('svg')).toBeTruthy();
      // The shared ACF/PACF chart: one bar chart for each.
      const plots = drawnPlots(container);
      expect(plots).toHaveLength(2);
      expect(plots[0].data[0].type).toBe('bar');
    });

    it('acf_plot shows placeholder with insufficient data', () => {
      const { container } = renderTile(makeChartTile('acf_plot'));
      expect(container.textContent).toContain('No data for');
    });

    it('coefficient_forest renders without error', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('coefficient_forest'));
      expect(container.querySelector('svg')).toBeTruthy();
      // One point estimate per predictor (x1, x2)
      const [plot] = drawnPlots(container);
      expect(plot.data.some((trace) => (trace.x as unknown[] | undefined)?.length === 2)).toBe(true);
    });

    it('coefficient_forest excludes intercept', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('coefficient_forest'));
      // Should not show "(Intercept)" label
      expect(container.textContent).not.toContain('(Intercept)');
      expect(drawnText(container)).not.toContain('Intercept');
    });
  });

  describe('Model Comparison charts', () => {
    it('metric_comparison_grouped renders without error', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('metric_comparison_grouped', {
        selectedMetrics: ['test_rmse', 'test_mae'],
      }));
      expect(container.querySelector('svg')).toBeTruthy();
      // One series per metric, one bar per model
      const [plot] = drawnPlots(container);
      expect(plot.data.map((trace) => trace.name)).toEqual(['RMSE', 'MAE']);
      expect(plot.data[0].x).toEqual(['linear', 'rf', 'xgboost']);
    });

    it('metric_comparison_grouped uses default metrics when none specified', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('metric_comparison_grouped'));
      expect(container.querySelector('svg')).toBeTruthy();
      expect(drawnPlots(container)[0].data.map((trace) => trace.name)).toEqual(['RMSE', 'MAE', 'R2']);
    });

    it('winner_podium renders without error', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('winner_podium'));
      expect(container.querySelector('svg')).toBeTruthy();
      // Three steps, drawn 2nd, 1st, 3rd
      const [plot] = drawnPlots(container);
      expect(plot.data[0].x).toEqual(['2nd', '1st', '3rd']);
      expect(plot.data[0].y).toEqual([2, 3, 1]);
    });

    it('winner_podium shows models sorted by RMSE', () => {
      setMockActiveResult();
      const { container } = renderTile(makeChartTile('winner_podium'));
      const text = container.textContent || '';
      // linear (0.5) should appear first, then xgboost (0.55), then rf (0.6)
      expect(text).toContain('linear');
      expect(text).toContain('xgboost');
      expect(text).toContain('rf');
      const labels = drawnPlots(container)[0].data[0].text as string[];
      expect(labels[1]).toContain('linear');
      expect(labels[0]).toContain('xgboost');
      expect(labels[2]).toContain('rf');
    });
  });
});

describe('New Table Variants', () => {
  it('dataset_overview renders correct properties', () => {
    setMockParsedData();
    const { container } = renderTile(makeTableTile('dataset_overview'));
    const text = container.textContent || '';
    expect(text).toContain('Total Rows');
    expect(text).toContain('Total Columns');
    expect(text).toContain('5'); // row count
  });

  it('column_statistics renders correct columns', () => {
    setMockParsedData();
    const { container } = renderTile(makeTableTile('column_statistics'));
    const headers = container.querySelectorAll('th');
    const headerTexts = Array.from(headers).map((h) => h.textContent);
    expect(headerTexts).toContain('name');
    expect(headerTexts).toContain('type');
    expect(headerTexts).toContain('mean');
    expect(headerTexts).toContain('std');
    expect(headerTexts).toContain('min');
    expect(headerTexts).toContain('max');
  });

  it('column_statistics handles mixed types', () => {
    setMockParsedData();
    const { container } = renderTile(makeTableTile('column_statistics'));
    const text = container.textContent || '';
    // date column should show type "date" with -- for mean/std
    expect(text).toContain('date');
    // numeric columns should show computed stats
    expect(text).toContain('x1');
  });

  it('residuals_table renders date/actuals/fitted/residuals', () => {
    setMockActiveResult();
    const { container } = renderTile(makeTableTile('residuals_table'));
    const headers = container.querySelectorAll('th');
    const headerTexts = Array.from(headers).map((h) => h.textContent);
    expect(headerTexts).toContain('date');
    expect(headerTexts).toContain('actuals');
    expect(headerTexts).toContain('fitted');
    expect(headerTexts).toContain('residuals');
  });

  it('residuals_table limits to first 20 rows', () => {
    setMockActiveResult();
    const { container } = renderTile(makeTableTile('residuals_table'));
    const rows = container.querySelectorAll('tbody tr');
    expect(rows.length).toBeLessThanOrEqual(20);
    expect(rows.length).toBeGreaterThan(0);
  });

  it('model_comparison_full renders all available metric columns', () => {
    setMockActiveResult();
    const { container } = renderTile(makeTableTile('model_comparison_full'));
    const headers = container.querySelectorAll('th');
    const headerTexts = Array.from(headers).map((h) => h.textContent?.toLowerCase().replace(/\s/g, '_'));
    // Should have model + various metrics
    expect(headerTexts).toContain('model');
    expect(headerTexts).toContain('test_rmse');
    expect(headerTexts).toContain('test_rsq');
  });

  it('model_comparison_full excludes columns with no data', () => {
    setMockActiveResult();
    const { container } = renderTile(makeTableTile('model_comparison_full'));
    const headers = container.querySelectorAll('th');
    const headerTexts = Array.from(headers).map((h) => h.textContent?.toLowerCase().replace(/\s/g, '_'));
    // cv_rmse should not appear since our mock data has no cv metrics
    expect(headerTexts).not.toContain('cv_rmse');
  });
});

describe('New Templates', () => {
  it('data_quality_report template produces 6 tiles', () => {
    useReportTileStore.getState().applyTemplate('data_quality_report');
    const { tiles, activeTemplate } = useReportTileStore.getState();
    expect(activeTemplate).toBe('data_quality_report');
    expect(tiles).toHaveLength(6);
  });

  it('data_quality_report template contains expected variants', () => {
    useReportTileStore.getState().applyTemplate('data_quality_report');
    const { tiles } = useReportTileStore.getState();
    const chartVariants = tiles.filter((t) => t.type === 'chart').map((t) => t.config.chartVariant);
    const tableVariants = tiles.filter((t) => t.type === 'table').map((t) => t.config.tableVariant);
    expect(chartVariants).toContain('distribution_histogram');
    expect(chartVariants).toContain('correlation_heatmap');
    expect(chartVariants).toContain('top_correlations');
    expect(chartVariants).toContain('missing_values');
    expect(tableVariants).toContain('dataset_overview');
    expect(tableVariants).toContain('column_statistics');
  });

  it('full_analysis template produces 7 tiles', () => {
    useReportTileStore.getState().applyTemplate('full_analysis');
    const { tiles, activeTemplate } = useReportTileStore.getState();
    expect(activeTemplate).toBe('full_analysis');
    expect(tiles).toHaveLength(7);
  });

  it('full_analysis template contains expected variants', () => {
    useReportTileStore.getState().applyTemplate('full_analysis');
    const { tiles } = useReportTileStore.getState();
    const chartVariants = tiles.filter((t) => t.type === 'chart').map((t) => t.config.chartVariant);
    const tableVariants = tiles.filter((t) => t.type === 'table').map((t) => t.config.tableVariant);
    expect(chartVariants).toContain('forecast_vs_actuals');
    expect(chartVariants).toContain('actual_vs_fitted_scatter');
    expect(chartVariants).toContain('residual_histogram');
    expect(chartVariants).toContain('coefficient_forest');
    expect(chartVariants).toContain('winner_podium');
    expect(chartVariants).toContain('metric_comparison_grouped');
    expect(tableVariants).toContain('model_comparison_full');
  });
});

describe('Correlation computation edge cases', () => {
  it('handles all-same-value columns (zero variance)', () => {
    const store = useWorkflowStore.getState();
    const sameValueData = {
      columns: ['a', 'b'],
      data: [
        { a: 5, b: 1 },
        { a: 5, b: 2 },
        { a: 5, b: 3 },
      ],
      dtypes: { a: 'number', b: 'number' } as Record<string, string>,
      columnInfo: [
        { name: 'a', dtype: 'number', nullCount: 0, uniqueCount: 1, sample: [] },
        { name: 'b', dtype: 'number', nullCount: 0, uniqueCount: 3, sample: [] },
      ],
      rowCount: 3,
      parseErrors: [],
    };
    store.addFile({
      id: 'same-val',
      name: 'same.csv',
      size: 100,
      rows: 3,
      columns: 2,
      status: 'ready' as const,
      parsedData: sameValueData,
      uploadedAt: new Date(),
    });
    store.setDataConfig({ ...store.dataConfig, selectedFileId: 'same-val' });

    // Should render without crashing (correlation = 0 for zero-variance)
    const { container } = renderTile(makeChartTile('correlation_heatmap'));
    expect(container.querySelector('svg')).toBeTruthy();
  });

  it('handles NaN values in columns', () => {
    const store = useWorkflowStore.getState();
    const nanData = {
      columns: ['a', 'b'],
      data: [
        { a: 1, b: NaN },
        { a: NaN, b: 2 },
        { a: 3, b: 4 },
        { a: 5, b: 6 },
      ],
      dtypes: { a: 'number', b: 'number' } as Record<string, string>,
      columnInfo: [
        { name: 'a', dtype: 'number', nullCount: 1, uniqueCount: 3, sample: [] },
        { name: 'b', dtype: 'number', nullCount: 1, uniqueCount: 3, sample: [] },
      ],
      rowCount: 4,
      parseErrors: [],
    };
    store.addFile({
      id: 'nan-data',
      name: 'nan.csv',
      size: 100,
      rows: 4,
      columns: 2,
      status: 'ready' as const,
      parsedData: nanData,
      uploadedAt: new Date(),
    });
    store.setDataConfig({ ...store.dataConfig, selectedFileId: 'nan-data' });

    const { container } = renderTile(makeChartTile('correlation_heatmap'));
    expect(container.querySelector('svg')).toBeTruthy();
  });

  it('top_correlations handles fewer than 2 numeric columns', () => {
    const store = useWorkflowStore.getState();
    const oneColData = {
      columns: ['a'],
      data: [{ a: 1 }, { a: 2 }],
      dtypes: { a: 'number' } as Record<string, string>,
      columnInfo: [{ name: 'a', dtype: 'number', nullCount: 0, uniqueCount: 2, sample: [] }],
      rowCount: 2,
      parseErrors: [],
    };
    store.addFile({
      id: 'one-col',
      name: 'one.csv',
      size: 50,
      rows: 2,
      columns: 1,
      status: 'ready' as const,
      parsedData: oneColData,
      uploadedAt: new Date(),
    });
    store.setDataConfig({ ...store.dataConfig, selectedFileId: 'one-col' });

    const { container } = renderTile(makeChartTile('top_correlations'));
    expect(container.textContent).toContain('No data for');
  });
});

// ============================================
// Tile renderer robustness (Agent B surface)
// Use cases: (1) single regression, (2) comparison [1/5/8+],
// (4) rank-only / no coefficients, (5) forecast, (6) classification,
// (7) empty / null fields.
// ============================================

describe('Coefficient charts: rank-only / classification / null fields', () => {
  it('coefficient_forest shows placeholder when there are no coefficients (rank-only)', () => {
    setActiveResult({ coefficients: [] });
    const { container } = renderTile(makeChartTile('coefficient_forest'));
    // Placeholder text is the contract; the lucide icons render <svg>/<circle>
    // of their own, so the placeholder string is the reliable signal.
    expect(container.textContent).toContain('No data for Coefficient Forest Plot');
  });

  it('coefficient_forest never emits NaN coordinates when coefficient is null/undefined', () => {
    // RP-B/CD-9: the tile now renders the shared <CoefficientForestPlot>.
    // Rank-only/classification rows that lack a numeric estimate are dropped, so
    // with no usable coefficients the tile shows the placeholder — no NaN markup.
    setActiveResult({
      coefficients: [
        { variable: 'x1', coefficient: undefined, std_error: undefined, model_id: 'm1', model: 'lin', wflow_id: 'w1' },
        { variable: 'x2', coefficient: null, std_error: 0.2, model_id: 'm1', model: 'lin', wflow_id: 'w1' },
      ],
    });
    const { container } = renderTile(makeChartTile('coefficient_forest'));
    // No usable coefficients -> placeholder, no NaN-laden DOM.
    expect(container.textContent).toContain('No data for');
    expect(container.innerHTML).not.toContain('NaN');
  });

  it('coefficient_forest renders the chart when finite coefficients exist (drops null rows)', () => {
    setActiveResult({
      coefficients: [
        { variable: 'good', coefficient: 1.5, std_error: 0.3, model_id: 'm1', model: 'lin', wflow_id: 'w1' },
        { variable: 'bad', coefficient: null, std_error: 0.2, model_id: 'm1', model: 'lin', wflow_id: 'w1' },
      ],
    });
    const { container } = renderTile(makeChartTile('coefficient_forest'));
    // At least one finite coefficient -> the shared Plotly chart renders (not the
    // placeholder), and nothing emits NaN markup.
    expect(container.textContent).not.toContain('No data for');
    expect(container.innerHTML).not.toContain('NaN');
  });

  it('coefficient_forest tolerates null std_error (CI collapses, no NaN markup)', () => {
    setActiveResult({
      coefficients: [
        { variable: 'x1', coefficient: 2.0, std_error: null, model_id: 'm1', model: 'lin', wflow_id: 'w1' },
      ],
    });
    const { container } = renderTile(makeChartTile('coefficient_forest'));
    expect(container.textContent).not.toContain('No data for');
    expect(container.innerHTML).not.toContain('NaN');
  });

  it('feature_importance shows placeholder when there are no coefficients (classification)', () => {
    setActiveResult({ coefficients: [] });
    const { container } = renderTile(makeChartTile('feature_importance'));
    expect(container.textContent).toContain('No data for');
  });

  it('feature_importance shows placeholder when all coefficients are non-finite', () => {
    setActiveResult({
      coefficients: [
        { variable: 'x1', coefficient: undefined, model_id: 'm1', model: 'lin', wflow_id: 'w1' },
        { variable: 'x2', coefficient: null, model_id: 'm1', model: 'lin', wflow_id: 'w1' },
      ],
    });
    const { container } = renderTile(makeChartTile('feature_importance'));
    expect(container.textContent).toContain('No data for');
    expect(container.innerHTML).not.toContain('NaN');
  });
});

describe('ACF plot: time ordering', () => {
  // Lag-1 autocorrelation computed the same way AcfPlotChart does, for a given
  // residual ordering. Used to verify the chart sorts by date rather than
  // consuming rows in arrival order.
  function lag1Acf(residuals: number[]): number {
    const n = residuals.length;
    const mean = residuals.reduce((a, b) => a + b, 0) / n;
    const demeaned = residuals.map((r) => r - mean);
    const variance = demeaned.reduce((a, b) => a + b * b, 0) / n;
    let sum = 0;
    for (let i = 0; i < n - 1; i++) sum += demeaned[i] * demeaned[i + 1];
    return sum / (n * variance);
  }

  it('sorts residuals by date before computing autocorrelation (scrambled rows)', () => {
    const mk = (d: string, r: number) => ({
      date: d, actuals: 1, fitted: 1, residuals: r,
      model_id: 'm1', model: 'lin', wflow_id: 'w1', split: 'test' as const,
    });
    // A trending residual series: date-ordered it has a strong POSITIVE lag-1
    // ACF; in scrambled order the lag-1 ACF is materially different. This
    // discriminates a date-sorting implementation from an arrival-order one
    // (a plain alternating series is reversal-invariant and would not).
    const dateOrdered = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5].map((r, i) =>
      mk(`2024-01-${String(i + 1).padStart(2, '0')}`, r)
    );
    const expectedSortedAcf = lag1Acf(dateOrdered.map((o) => o.residuals));

    // Scramble the row order; the chart must re-sort by date.
    const scrambled = [
      dateOrdered[7], dateOrdered[0], dateOrdered[4], dateOrdered[9], dateOrdered[2],
      dateOrdered[6], dateOrdered[1], dateOrdered[8], dateOrdered[3], dateOrdered[5],
    ];
    const scrambledAcf = lag1Acf(scrambled.map((o) => o.residuals));
    // Guard: the scenario is only meaningful if the orderings disagree.
    expect(Math.abs(expectedSortedAcf - scrambledAcf)).toBeGreaterThan(0.1);

    setActiveResult({ outputs: scrambled });
    const { container } = renderTile(makeChartTile('acf_plot'));
    // The first chart is the ACF; its first bar is lag 1.
    const [acf] = drawnPlots(container);
    expect(acf.data[0].type).toBe('bar');
    const lag1 = (acf.data[0].y as number[])[0];
    expect(expectedSortedAcf).toBeGreaterThan(0.5);
    // The date-ordered value, not the arrival-order one.
    expect(lag1).toBeCloseTo(expectedSortedAcf, 10);
    expect(Math.abs(lag1 - scrambledAcf)).toBeGreaterThan(0.1);
  });

  it('restricts ACF to the first model in multi-model results', () => {
    // Two models with different residual patterns; the chart should only use m1.
    const m1 = Array.from({ length: 8 }, (_, i) => ({
      date: `2024-01-0${i + 1}`, actuals: 1, fitted: 1, residuals: i % 2 === 0 ? 1 : -1,
      model_id: 'm1', model: 'lin', wflow_id: 'w1', split: 'test' as const,
    }));
    const m2 = Array.from({ length: 8 }, (_, i) => ({
      date: `2024-01-0${i + 1}`, actuals: 1, fitted: 1, residuals: 5,
      model_id: 'm2', model: 'rf', wflow_id: 'w2', split: 'test' as const,
    }));
    setActiveResult({ outputs: [...m1, ...m2] });
    const { container } = renderTile(makeChartTile('acf_plot'));
    expect(container.querySelector('svg')).toBeTruthy();
    const html = container.innerHTML;
    expect(html).not.toContain('NaN');
    // m1 alternates +1/-1, so its lag-1 autocorrelation is strongly negative;
    // m2's constant residuals would not give that.
    const lag1 = (drawnPlots(container)[0].data[0].y as number[])[0];
    expect(lag1).toBeLessThan(-0.5);
  });
});

describe('Empty / null result handling', () => {
  it('all chart variants render a placeholder (no crash) with empty outputs and stats', () => {
    setActiveResult({ outputs: [], coefficients: [], modelStats: [] });
    const variants = [
      'forecast_vs_actuals', 'residual_histogram', 'residual_qq', 'model_comparison_bar',
      'metric_heatmap', 'feature_importance', 'time_series_overview',
      'actual_vs_fitted_scatter', 'residuals_vs_fitted', 'acf_plot', 'coefficient_forest',
      'metric_comparison_grouped', 'winner_podium',
    ];
    for (const v of variants) {
      const { container, unmount } = renderTile(makeChartTile(v));
      expect(container.textContent).toContain('No data for');
      expect(container.innerHTML).not.toContain('NaN');
      unmount();
    }
  });

  it('metric_card best_model renders -- with empty stats and never NaN', () => {
    setActiveResult({ modelStats: [] });
    const { container } = renderTile({
      id: 't', type: 'metric_card', title: 'Best', config: { metric: 'best_model' }, size: 'small',
    });
    expect(container.textContent).toContain('--');
    expect(container.innerHTML).not.toContain('NaN');
  });
});

describe('Classification results (no regression metrics / residuals)', () => {
  const classificationOutputs = [
    { date: '2024-01-01', actuals: 1, fitted: 1, residuals: NaN, model_id: 'm1', model: 'logit', wflow_id: 'w1', split: 'test' as const },
    { date: '2024-01-02', actuals: 0, fitted: 0, residuals: NaN, model_id: 'm1', model: 'logit', wflow_id: 'w1', split: 'test' as const },
  ];
  const classificationStats = [
    { model_id: 'm1', model: 'logit', wflow_id: 'w1' }, // no test_rmse / test_rsq
  ];

  it('residual_histogram shows placeholder when residuals are all NaN', () => {
    setActiveResult({ outputs: classificationOutputs, modelStats: classificationStats });
    const { container } = renderTile(makeChartTile('residual_histogram'));
    expect(container.textContent).toContain('No data for');
  });

  it('residuals_vs_fitted shows placeholder when residuals are all NaN', () => {
    setActiveResult({ outputs: classificationOutputs, modelStats: classificationStats });
    const { container } = renderTile(makeChartTile('residuals_vs_fitted'));
    expect(container.textContent).toContain('No data for');
  });

  it('acf_plot shows placeholder when residuals are all NaN', () => {
    setActiveResult({ outputs: classificationOutputs, modelStats: classificationStats });
    const { container } = renderTile(makeChartTile('acf_plot'));
    expect(container.textContent).toContain('No data for');
  });

  it('winner_podium renders without test_rmse (shows -- for RMSE/R2, no NaN)', () => {
    setActiveResult({ modelStats: classificationStats });
    const { container } = renderTile(makeChartTile('winner_podium'));
    expect(container.querySelector('svg')).toBeTruthy();
    expect(container.innerHTML).not.toContain('NaN');
  });

  it('metric_heatmap renders without regression metrics and emits no NaN colors', () => {
    setActiveResult({ modelStats: classificationStats });
    const { container } = renderTile(makeChartTile('metric_heatmap'));
    expect(container.querySelector('svg')).toBeTruthy();
    // No test metric has a value, so there is nothing to colour: the tile
    // says so and draws no cell.
    expect(container.textContent).toContain('No data for Metric Heatmap');
    expect(drawnPlots(container)).toHaveLength(0);
    expect(container.innerHTML).not.toContain('NaN');
  });
});

describe('Comparison scale: 1, 5 and 8+ models', () => {
  function manyModelStats(n: number) {
    return Array.from({ length: n }, (_, i) => ({
      model_id: `m${i}`, model: `model_${i}`, wflow_id: `w${i}`,
      test_rmse: 0.5 + i * 0.01, test_mae: 0.4 + i * 0.01, test_rsq: 0.9 - i * 0.01,
    }));
  }

  it.each([1, 5, 8, 12])('metric_heatmap renders for %i models without NaN', (n) => {
    setActiveResult({ modelStats: manyModelStats(n) });
    const { container } = renderTile(makeChartTile('metric_heatmap'));
    expect(container.querySelector('svg')).toBeTruthy();
    const [plot] = drawnPlots(container);
    expect(plot.data[0].y).toHaveLength(n);
    expect(drawnText(container)).not.toContain('NaN');
  });

  it('metric_heatmap with a single model (range==0) does not divide by zero', () => {
    setActiveResult({ modelStats: manyModelStats(1) });
    const { container } = renderTile(makeChartTile('metric_heatmap'));
    expect(container.querySelector('svg')).toBeTruthy();
    // A lone fit has no peer to rank against: every cell sits mid-scale.
    const [plot] = drawnPlots(container);
    expect(plot.data[0].z).toEqual([[0.5, 0.5, 0.5]]);
    expect(drawnText(container)).not.toContain('NaN');
  });

  it('model_comparison_bar renders for 8 models', () => {
    setActiveResult({ modelStats: manyModelStats(8) });
    const { container } = renderTile(makeChartTile('model_comparison_bar', { dataField: 'test_rmse' }));
    expect(container.querySelector('svg')).toBeTruthy();
    const [plot] = drawnPlots(container);
    expect(plot.data).toHaveLength(1);
    expect(plot.data[0].x).toHaveLength(8);
  });

  it('winner_podium with a single model still renders (no crash)', () => {
    setActiveResult({ modelStats: manyModelStats(1) });
    const { container } = renderTile(makeChartTile('winner_podium'));
    expect(container.querySelector('svg')).toBeTruthy();
    expect(container.innerHTML).not.toContain('NaN');
  });
});
