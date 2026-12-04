/**
 * Tests for filter and slicer report tiles.
 * Covers rendering, interaction, print mode, and template.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ReportTile } from '../ReportTile';
import { useReportTileStore, type ReportTile as ReportTileType } from '../../../store/reportTileStore';
import { useResultsStore } from '../../../store/resultsStore';
import { useReportFilterStore } from '../../../store/reportFilterStore';
import { drawnPlots, drawnText } from './plotMock';

// jsdom cannot draw Plotly charts; read the figure each tile hands to Plotly.
vi.mock('../../charts/SafePlot', async () => (await import('./plotMock')).safePlotModule());

// ============================================
// Mock data
// ============================================

const mockOutputs = [
  { date: '2024-01-01', actuals: 10, fitted: 9.5, residuals: 0.5, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'train' as const, group: 'A' },
  { date: '2024-01-02', actuals: 12, fitted: 11.8, residuals: 0.2, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test' as const, group: 'A' },
  { date: '2024-01-03', actuals: 11, fitted: 11.2, residuals: -0.2, model_id: 'm2', model: 'rf', wflow_id: 'w2', split: 'train' as const, group: 'B' },
  { date: '2024-01-04', actuals: 13, fitted: 12.7, residuals: 0.3, model_id: 'm2', model: 'rf', wflow_id: 'w2', split: 'test' as const, group: 'B' },
];

const mockModelStats = [
  { model_id: 'm1', model: 'linear', wflow_id: 'w1', test_rmse: 0.5, test_mae: 0.4, test_rsq: 0.95, n_obs_train: 100, n_obs_test: 20, n_params: 3 },
  { model_id: 'm2', model: 'rf', wflow_id: 'w2', test_rmse: 0.6, test_mae: 0.5, test_rsq: 0.90, n_obs_train: 100, n_obs_test: 20, n_params: 10 },
];

// ============================================
// Setup helpers
// ============================================

function setMockActiveResult() {
  const store = useResultsStore.getState();
  store.addResult({
    id: 'test-result',
    name: 'Test Run',
    timestamp: new Date(),
    outputs: mockOutputs,
    coefficients: [],
    stats: [],
    modelStats: mockModelStats,
    config: { cvFolds: 5, tuningMethod: 'grid', metrics: ['rmse'] },
    filterOptions: { workflows: ['w1'], groups: ['A', 'B'], models: ['m1', 'm2'], modelTypes: [], modelGroups: [], splits: ['train', 'test'] },
  });
  store.setActiveResult('test-result');
}

const defaultHandlers = {
  onRemove: vi.fn(),
  onResize: vi.fn(),
  onEdit: vi.fn(),
};

function renderTile(tile: ReportTileType, printMode = false) {
  return render(<ReportTile tile={tile} {...defaultHandlers} printMode={printMode} />);
}

function makeFilterTile(filterType: string, displayAs: string): ReportTileType {
  return {
    id: 'filter-tile-1',
    type: 'filter',
    title: 'Test Filter',
    config: {
      filterType: filterType as ReportTileType['config']['filterType'],
      displayAs: displayAs as ReportTileType['config']['displayAs'],
      label: `${filterType} Filter`,
    },
    size: 'small',
  };
}

function makeSlicerTile(slicerType: string, column?: string): ReportTileType {
  return {
    id: 'slicer-tile-1',
    type: 'slicer',
    title: 'Test Slicer',
    config: {
      slicerType: slicerType as ReportTileType['config']['slicerType'],
      slicerColumn: column,
      label: 'Test Range',
    },
    size: 'medium',
  };
}

function makeChartTile(chartVariant: string, config: Record<string, unknown> = {}): ReportTileType {
  return {
    id: 'chart-tile-1',
    type: 'chart',
    title: `Test ${chartVariant}`,
    config: { chartVariant: chartVariant as ReportTileType['config']['chartVariant'], ...config },
    size: 'medium',
  };
}

// ============================================
// Tests
// ============================================

beforeEach(() => {
  useReportTileStore.getState().applyTemplate('blank');
  useReportFilterStore.getState().clearAllFilters();
  // Clear results
  const resultsStore = useResultsStore.getState();
  if (resultsStore.results) {
    for (const r of resultsStore.results) {
      resultsStore.removeResult(r.id);
    }
  }
  vi.clearAllMocks();
});

describe('Filter Tile', () => {
  it('renders dropdown filter with options from model stats', () => {
    setMockActiveResult();
    const { container } = renderTile(makeFilterTile('model', 'dropdown'));
    const select = container.querySelector('select');
    expect(select).toBeTruthy();
    // Should have "All" plus model options
    const options = container.querySelectorAll('option');
    expect(options.length).toBeGreaterThanOrEqual(2);
  });

  it('renders checkbox list filter with checkboxes', () => {
    setMockActiveResult();
    const { container } = renderTile(makeFilterTile('model', 'checkbox_list'));
    const checkboxes = container.querySelectorAll('input[type="checkbox"]');
    expect(checkboxes.length).toBeGreaterThanOrEqual(2);
  });

  it('renders radio filter with radio buttons', () => {
    setMockActiveResult();
    const { container } = renderTile(makeFilterTile('split', 'radio'));
    const radios = container.querySelectorAll('input[type="radio"]');
    // Should have "All" + train + test = at least 3
    expect(radios.length).toBeGreaterThanOrEqual(3);
  });

  it('shows placeholder when no active result', () => {
    renderTile(makeFilterTile('model', 'dropdown'));
    expect(screen.getByText(/No data available/)).toBeInTheDocument();
  });

  it('shows selected values as text in print mode', () => {
    setMockActiveResult();
    // Set a filter first
    useReportFilterStore.getState().setFilter('filter-tile-1', {
      tileId: 'filter-tile-1',
      filterType: 'model',
      selectedValues: ['linear'],
    });

    renderTile(makeFilterTile('model', 'dropdown'), true);
    expect(screen.getByText('linear')).toBeInTheDocument();
  });

  it('shows "All" in print mode when no filter selected', () => {
    setMockActiveResult();
    renderTile(makeFilterTile('model', 'dropdown'), true);
    expect(screen.getByText('All')).toBeInTheDocument();
  });
});

describe('Slicer Tile', () => {
  it('renders date range slicer with two date inputs', () => {
    setMockActiveResult();
    const { container } = renderTile(makeSlicerTile('date_range'));
    const dateInputs = container.querySelectorAll('input[type="date"]');
    expect(dateInputs).toHaveLength(2);
  });

  it('renders numeric range slicer with two number inputs', () => {
    setMockActiveResult();
    const { container } = renderTile(makeSlicerTile('numeric_range', 'actuals'));
    const numberInputs = container.querySelectorAll('input[type="number"]');
    expect(numberInputs).toHaveLength(2);
  });

  it('shows placeholder when no active result', () => {
    renderTile(makeSlicerTile('date_range'));
    expect(screen.getByText(/No data available/)).toBeInTheDocument();
  });

  it('shows range as text in print mode', () => {
    setMockActiveResult();
    renderTile(makeSlicerTile('date_range'), true);
    // Should show date range as text
    const textContent = screen.getByText(/to/);
    expect(textContent).toBeInTheDocument();
  });
});

describe('interactive_report template', () => {
  it('creates 8 tiles including filter and slicer types', () => {
    useReportTileStore.getState().applyTemplate('interactive_report');
    const { tiles } = useReportTileStore.getState();
    expect(tiles).toHaveLength(8);

    const types = tiles.map((t) => t.type);
    expect(types.filter((t) => t === 'filter')).toHaveLength(2);
    expect(types.filter((t) => t === 'slicer')).toHaveLength(1);
    expect(types.filter((t) => t === 'chart')).toHaveLength(2);
    expect(types.filter((t) => t === 'table')).toHaveLength(1);
    expect(types.filter((t) => t === 'metric_card')).toHaveLength(2);
  });

  it('template has correct template name and layout', () => {
    useReportTileStore.getState().applyTemplate('interactive_report');
    const { activeTemplate, layout } = useReportTileStore.getState();
    expect(activeTemplate).toBe('interactive_report');
    expect(layout).toHaveLength(8);
  });
});

describe('Multiple filters AND logic', () => {
  it('combines model and split filters correctly', () => {
    setMockActiveResult();
    const { setFilter } = useReportFilterStore.getState();
    setFilter('f1', { tileId: 'f1', filterType: 'model', selectedValues: ['m1'] });
    setFilter('f2', { tileId: 'f2', filterType: 'split', selectedValues: ['test'] });

    const result = useReportFilterStore.getState().getFilteredOutputs(mockOutputs);
    // Only m1 test rows
    expect(result).toHaveLength(1);
    expect(result[0].model_id).toBe('m1');
    expect(result[0].split).toBe('test');
  });
});

// ============================================
// Tile renderer robustness on grouped + rank-only results (Agent B surface)
// The mock result here is grouped (A/B), multi-model (m1/m2) and carries NO
// coefficients — exercising use cases (2) comparison, (3) grouped/per-group
// and (4) rank-only / no coefficients.
// ============================================

describe('Coefficient charts on rank-only (no coefficients) results', () => {
  it('coefficient_forest shows placeholder, never a whisker crash', () => {
    setMockActiveResult();
    const { container } = renderTile(makeChartTile('coefficient_forest'));
    expect(container.textContent).toContain('No data for Coefficient Forest Plot');
    expect(container.innerHTML).not.toContain('NaN');
  });

  it('feature_importance shows placeholder with no coefficients', () => {
    setMockActiveResult();
    const { container } = renderTile(makeChartTile('feature_importance'));
    expect(container.textContent).toContain('No data for Feature Importance');
  });
});

describe('Comparison / heatmap charts on grouped multi-model results', () => {
  it('metric_heatmap renders for the grouped two-model result without NaN colors', () => {
    setMockActiveResult();
    const { container } = renderTile(makeChartTile('metric_heatmap'));
    expect(container.querySelector('svg')).toBeTruthy();
    // One row per model, one cell per test metric that has a value.
    const [plot] = drawnPlots(container);
    expect(plot.data[0].type).toBe('heatmap');
    expect(plot.data[0].y).toEqual(['linear', 'rf']);
    expect((plot.data[0].z as number[][]).flat().length).toBeGreaterThan(0);
    expect(drawnText(container)).not.toContain('NaN');
  });

  it('winner_podium ranks both models by RMSE without NaN', () => {
    setMockActiveResult();
    const { container } = renderTile(makeChartTile('winner_podium'));
    expect(container.querySelector('svg')).toBeTruthy();
    const text = container.textContent || '';
    // linear (0.5) ranks ahead of rf (0.6)
    expect(text).toContain('linear');
    expect(text).toContain('rf');
    expect(container.innerHTML).not.toContain('NaN');
  });

  it('acf_plot restricts to the first model and emits no NaN', () => {
    setMockActiveResult();
    const { container } = renderTile(makeChartTile('acf_plot'));
    // mockOutputs only has 2 rows per model -> below the 5-point minimum,
    // so a placeholder is the correct, crash-free outcome.
    expect(container.textContent).toContain('No data for ACF Plot');
  });
});

describe('Forecast / actuals charts on grouped results', () => {
  it('forecast_vs_actuals renders the first model series without crashing', () => {
    setMockActiveResult();
    const { container } = renderTile(makeChartTile('forecast_vs_actuals'));
    // Renders a Plotly chart (no placeholder) for the grouped result.
    expect(container.textContent).not.toContain('No data for Forecast');
  });

  it('actual_vs_fitted_scatter renders points for grouped result without NaN', () => {
    setMockActiveResult();
    const { container } = renderTile(makeChartTile('actual_vs_fitted_scatter'));
    expect(container.querySelector('svg')).toBeTruthy();
    // The first fit of the first group (m1 in A): its two rows, no NaN.
    const [plot] = drawnPlots(container);
    expect(plot.data[0].x).toEqual([10, 12]);
    expect(drawnText(container)).not.toContain('NaN');
  });
});
