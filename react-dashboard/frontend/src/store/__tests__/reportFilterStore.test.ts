/**
 * Tests for reportFilterStore
 */
import { describe, it, expect, beforeEach } from 'vitest';
import {
  REPORTS_GROUP_FILTER_ID,
  applyFiltersToCoefficients,
  applyFiltersToModelStats,
  applyFiltersToOutputs,
  useReportFilterStore,
  type ReportFilter,
} from '../reportFilterStore';
import type { CoefficientRow, OutputRow, ModelStats } from '../../types/modelResults';

// Reset store state before each test
beforeEach(() => {
  useReportFilterStore.getState().clearAllFilters();
});

// Mock data
const mockOutputs: OutputRow[] = [
  { date: '2024-01-01', actuals: 10, fitted: 9.5, residuals: 0.5, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'train', group: 'A' },
  { date: '2024-01-02', actuals: 12, fitted: 11.8, residuals: 0.2, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test', group: 'A' },
  { date: '2024-01-03', actuals: 11, fitted: 11.2, residuals: -0.2, model_id: 'm2', model: 'rf', wflow_id: 'w2', split: 'train', group: 'B' },
  { date: '2024-01-04', actuals: 13, fitted: 12.7, residuals: 0.3, model_id: 'm2', model: 'rf', wflow_id: 'w2', split: 'test', group: 'B' },
  { date: '2024-02-01', actuals: 15, fitted: 14.5, residuals: 0.5, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test', group: 'A' },
];

const mockModelStats: ModelStats[] = [
  { model_id: 'm1', model: 'linear', wflow_id: 'w1', test_rmse: 0.5, test_mae: 0.4, test_rsq: 0.95, n_obs_train: 100, n_obs_test: 20, n_params: 3 },
  { model_id: 'm2', model: 'rf', wflow_id: 'w2', test_rmse: 0.6, test_mae: 0.5, test_rsq: 0.90, n_obs_train: 100, n_obs_test: 20, n_params: 10 },
  { model_id: 'm3', model: 'xgboost', wflow_id: 'w3', test_rmse: 0.55, test_mae: 0.45, test_rsq: 0.92, n_obs_train: 100, n_obs_test: 20, n_params: 50 },
];

// Grouped per-group stats (use case 3): each model has a stat row per group, plus
// one group-agnostic (whole-series) aggregate with no `group`.
const mockGroupedModelStats: ModelStats[] = [
  { model_id: 'm1', model: 'linear', wflow_id: 'w1', group: 'A', test_rmse: 0.5 },
  { model_id: 'm1', model: 'linear', wflow_id: 'w1', group: 'B', test_rmse: 0.7 },
  { model_id: 'm2', model: 'rf', wflow_id: 'w2', group: 'A', test_rmse: 0.6 },
  { model_id: 'm2', model: 'rf', wflow_id: 'w2', group: 'B', test_rmse: 0.4 },
  // group-agnostic per-model aggregate (no `group` field)
  { model_id: 'm1', model: 'linear', wflow_id: 'w1', test_rmse: 0.6 },
];

describe('reportFilterStore', () => {
  describe('setFilter', () => {
    it('adds a filter to the store', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', {
        tileId: 'tile1',
        filterType: 'model',
        selectedValues: ['m1'],
      });

      const { filters } = useReportFilterStore.getState();
      expect(filters['tile1']).toBeDefined();
      expect(filters['tile1'].filterType).toBe('model');
      expect(filters['tile1'].selectedValues).toEqual(['m1']);
    });

    it('overwrites existing filter for same tileId', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'model', selectedValues: ['m1'] });
      setFilter('tile1', { tileId: 'tile1', filterType: 'model', selectedValues: ['m2'] });

      const { filters } = useReportFilterStore.getState();
      expect(filters['tile1'].selectedValues).toEqual(['m2']);
    });
  });

  describe('clearFilter', () => {
    it('removes a specific filter', () => {
      const { setFilter, clearFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'model', selectedValues: ['m1'] });
      setFilter('tile2', { tileId: 'tile2', filterType: 'split', selectedValues: ['test'] });

      clearFilter('tile1');

      const { filters } = useReportFilterStore.getState();
      expect(filters['tile1']).toBeUndefined();
      expect(filters['tile2']).toBeDefined();
    });
  });

  describe('clearAllFilters', () => {
    it('removes all filters', () => {
      const { setFilter, clearAllFilters } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'model', selectedValues: ['m1'] });
      setFilter('tile2', { tileId: 'tile2', filterType: 'split', selectedValues: ['test'] });

      clearAllFilters();

      const { filters } = useReportFilterStore.getState();
      expect(Object.keys(filters)).toHaveLength(0);
    });
  });

  describe('getFilteredOutputs', () => {
    it('returns all outputs when no filters active', () => {
      const { getFilteredOutputs } = useReportFilterStore.getState();
      const result = getFilteredOutputs(mockOutputs);
      expect(result).toHaveLength(mockOutputs.length);
    });

    it('filters outputs by model', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'model', selectedValues: ['m1'] });

      const result = useReportFilterStore.getState().getFilteredOutputs(mockOutputs);
      expect(result.every((o) => o.model_id === 'm1')).toBe(true);
      expect(result).toHaveLength(3);
    });

    it('filters outputs by group', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'group', selectedValues: ['B'] });

      const result = useReportFilterStore.getState().getFilteredOutputs(mockOutputs);
      expect(result.every((o) => o.group === 'B')).toBe(true);
      expect(result).toHaveLength(2);
    });

    it('filters outputs by split', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'split', selectedValues: ['test'] });

      const result = useReportFilterStore.getState().getFilteredOutputs(mockOutputs);
      expect(result.every((o) => o.split === 'test')).toBe(true);
      expect(result).toHaveLength(3);
    });

    it('filters outputs by date range', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', {
        tileId: 'tile1',
        filterType: 'date_range',
        rangeMin: '2024-01-02',
        rangeMax: '2024-01-04',
      });

      const result = useReportFilterStore.getState().getFilteredOutputs(mockOutputs);
      expect(result).toHaveLength(3); // Jan 2, 3, 4
    });

    it('combines multiple filters with AND logic', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'model', selectedValues: ['m1'] });
      setFilter('tile2', { tileId: 'tile2', filterType: 'split', selectedValues: ['test'] });

      const result = useReportFilterStore.getState().getFilteredOutputs(mockOutputs);
      expect(result.every((o) => o.model_id === 'm1' && o.split === 'test')).toBe(true);
      expect(result).toHaveLength(2);
    });

    it('empty / no-op filter leaves outputs unchanged', () => {
      const { setFilter } = useReportFilterStore.getState();
      // empty selectedValues is inactive and must not drop any rows
      setFilter('tile1', { tileId: 'tile1', filterType: 'group', selectedValues: [] });

      const result = useReportFilterStore.getState().getFilteredOutputs(mockOutputs);
      expect(result).toHaveLength(mockOutputs.length);
    });
  });

  describe('getFilteredModelStats', () => {
    it('returns all stats when no filters active', () => {
      const result = useReportFilterStore.getState().getFilteredModelStats(mockModelStats);
      expect(result).toHaveLength(mockModelStats.length);
    });

    it('filters modelStats by model', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'model', selectedValues: ['m1', 'm3'] });

      const result = useReportFilterStore.getState().getFilteredModelStats(mockModelStats);
      expect(result).toHaveLength(2);
      expect(result.map((s) => s.model_id)).toEqual(['m1', 'm3']);
    });

    // Regression: a 'group' slicer must filter ModelStats by `group` (it previously
    // only honoured the 'model' filter, so charts narrowed to one group while the
    // metrics table still showed every group — a self-contradicting report).
    it('filters grouped modelStats by group, keeping group-agnostic aggregates', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'group', selectedValues: ['A'] });

      const result = useReportFilterStore.getState().getFilteredModelStats(mockGroupedModelStats);
      // group-A rows (m1/A, m2/A) + the group-agnostic m1 aggregate (no group) = 3
      expect(result).toHaveLength(3);
      // every row with a group is group 'A'; rows without a group are kept
      expect(result.every((s) => s.group == null || s.group === 'A')).toBe(true);
      // group 'B' per-group rows are dropped
      expect(result.some((s) => s.group === 'B')).toBe(false);
    });

    it('group filter on stats supports multiple selected groups', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'group', selectedValues: ['A', 'B'] });

      const result = useReportFilterStore.getState().getFilteredModelStats(mockGroupedModelStats);
      // all 4 per-group rows + the 1 group-agnostic aggregate = all 5
      expect(result).toHaveLength(5);
    });

    // Consistency contract: the model_ids surfaced by getFilteredModelStats must
    // be a subset of (and not contradict) those surfaced by getFilteredOutputs for
    // the SAME group filter. The metrics table cannot show a group the charts hide.
    it('group filter keeps outputs and stats internally consistent', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'group', selectedValues: ['B'] });

      const store = useReportFilterStore.getState();
      const filteredOutputs = store.getFilteredOutputs(mockOutputs);
      const filteredStats = store.getFilteredModelStats(mockGroupedModelStats);

      // No stat row may surface a *different* group than the outputs do.
      const outputGroups = new Set(filteredOutputs.map((o) => String(o.group)));
      const statGroups = filteredStats
        .map((s) => s.group)
        .filter((g): g is string => g != null);
      expect(statGroups.every((g) => outputGroups.has(g))).toBe(true);
      // group 'B' (the selected group) is represented in both
      expect(outputGroups.has('B')).toBe(true);
      expect(filteredStats.some((s) => s.group === 'B')).toBe(true);
    });

    // Documented intentional behavior: 'split', 'date_range', and 'numeric_range'
    // slicers operate on observation-level rows and have no consistent per-model
    // aggregate to drop, so they leave ModelStats untouched (not silently — see
    // the function comment). These assert the *intended* no-op explicitly.
    it('split filter does not drop modelStats rows (aggregate has per-split columns)', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'split', selectedValues: ['test'] });

      const result = useReportFilterStore.getState().getFilteredModelStats(mockModelStats);
      expect(result).toHaveLength(mockModelStats.length);
    });

    it('date_range filter does not drop modelStats rows (aggregates have no obs date)', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', {
        tileId: 'tile1',
        filterType: 'date_range',
        rangeMin: '2024-01-02',
        rangeMax: '2024-01-04',
      });

      const result = useReportFilterStore.getState().getFilteredModelStats(mockModelStats);
      expect(result).toHaveLength(mockModelStats.length);
    });

    it('numeric_range filter does not drop modelStats rows (per-obs column)', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', {
        tileId: 'tile1',
        filterType: 'numeric_range',
        column: 'actuals',
        rangeMin: 0,
        rangeMax: 100,
      });

      const result = useReportFilterStore.getState().getFilteredModelStats(mockModelStats);
      expect(result).toHaveLength(mockModelStats.length);
    });

    it('empty / no-op group filter returns all modelStats unchanged', () => {
      const { setFilter } = useReportFilterStore.getState();
      // selectedValues empty → not active → no rows dropped
      setFilter('tile1', { tileId: 'tile1', filterType: 'group', selectedValues: [] });

      const result = useReportFilterStore.getState().getFilteredModelStats(mockGroupedModelStats);
      expect(result).toHaveLength(mockGroupedModelStats.length);
    });

    it('combines model + group filters on stats with AND logic', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'model', selectedValues: ['m2'] });
      setFilter('tile2', { tileId: 'tile2', filterType: 'group', selectedValues: ['A'] });

      const result = useReportFilterStore.getState().getFilteredModelStats(mockGroupedModelStats);
      // only m2/A survives both filters (m2 has no group-agnostic row in the fixture)
      expect(result).toHaveLength(1);
      expect(result[0].model_id).toBe('m2');
      expect(result[0].group).toBe('A');
    });
  });

  describe('hasActiveFilters', () => {
    it('returns false when no filters', () => {
      expect(useReportFilterStore.getState().hasActiveFilters()).toBe(false);
    });

    it('returns true when filter has selectedValues', () => {
      useReportFilterStore.getState().setFilter('tile1', {
        tileId: 'tile1',
        filterType: 'model',
        selectedValues: ['m1'],
      });
      expect(useReportFilterStore.getState().hasActiveFilters()).toBe(true);
    });

    it('returns true when filter has range values', () => {
      useReportFilterStore.getState().setFilter('tile1', {
        tileId: 'tile1',
        filterType: 'date_range',
        rangeMin: '2024-01-01',
      });
      expect(useReportFilterStore.getState().hasActiveFilters()).toBe(true);
    });

    it('returns false when filter has empty selectedValues', () => {
      useReportFilterStore.getState().setFilter('tile1', {
        tileId: 'tile1',
        filterType: 'model',
        selectedValues: [],
      });
      expect(useReportFilterStore.getState().hasActiveFilters()).toBe(false);
    });
  });

  describe('activeFilterCount', () => {
    it('returns 0 when no active filters', () => {
      expect(useReportFilterStore.getState().activeFilterCount()).toBe(0);
    });

    it('counts only filters with actual selections', () => {
      const { setFilter } = useReportFilterStore.getState();
      setFilter('tile1', { tileId: 'tile1', filterType: 'model', selectedValues: ['m1'] });
      setFilter('tile2', { tileId: 'tile2', filterType: 'split', selectedValues: [] }); // empty, not active
      setFilter('tile3', { tileId: 'tile3', filterType: 'date_range', rangeMin: '2024-01-01' });

      expect(useReportFilterStore.getState().activeFilterCount()).toBe(2);
    });
  });
});

describe('coefficient rows under the report filters', () => {
  const coef = (model_id: string, model: string, group: string | undefined, variable: string): CoefficientRow => ({
    variable,
    coefficient: 1,
    model_id,
    model,
    wflow_id: model_id,
    group,
  });
  const rows: CoefficientRow[] = [
    coef('m1', 'linear', 'A', 'x1'),
    coef('m1', 'linear', 'B', 'x1'),
    coef('m2', 'rf', 'A', 'x1'),
    // A pooled fit: one coefficient set for every group.
    coef('m3', 'pooled_lm', 'global', 'x1'),
    coef('m4', 'pooled_lm2', undefined, 'x1'),
  ];
  const filter = (filterType: ReportFilter['filterType'], selectedValues: string[]): Record<string, ReportFilter> => ({
    f: { tileId: 'f', filterType, selectedValues },
  });

  it('keeps every row without a filter', () => {
    expect(applyFiltersToCoefficients({}, rows)).toEqual(rows);
  });

  it('filters by model id and by model name', () => {
    expect(applyFiltersToCoefficients(filter('model', ['m1']), rows).map((r) => r.model_id)).toEqual(['m1', 'm1']);
    expect(applyFiltersToCoefficients(filter('model', ['rf']), rows).map((r) => r.model_id)).toEqual(['m2']);
  });

  it('filters by group and keeps the rows of pooled fits', () => {
    const left = applyFiltersToCoefficients(filter('group', ['B']), rows);
    expect(left.map((r) => `${r.model_id}:${r.group ?? ''}`)).toEqual(['m1:B', 'm3:global', 'm4:']);
  });

  it('ignores split, date and metric filters', () => {
    expect(applyFiltersToCoefficients(filter('split', ['test']), rows)).toEqual(rows);
    expect(applyFiltersToCoefficients(filter('metric', ['test_rmse']), rows)).toEqual(rows);
  });
});

describe('shared filter passes', () => {
  it('returns the same rows for the same filters and a fresh result when the filters change', () => {
    const none: Record<string, ReportFilter> = {};
    const first = applyFiltersToOutputs(none, mockOutputs);
    expect(applyFiltersToOutputs(none, mockOutputs)).toBe(first);

    const onlyM1: Record<string, ReportFilter> = {
      f: { tileId: 'f', filterType: 'model', selectedValues: ['m1'] },
    };
    const narrowed = applyFiltersToOutputs(onlyM1, mockOutputs);
    expect(narrowed).not.toBe(first);
    expect(narrowed.every((o) => o.model_id === 'm1')).toBe(true);
    expect(applyFiltersToModelStats(onlyM1, mockModelStats).map((s) => s.model_id)).toEqual(['m1']);
    // Back to no filter: every row again, not the narrowed ones.
    expect(applyFiltersToOutputs(none, mockOutputs)).toHaveLength(mockOutputs.length);
  });
});

describe('tile filters and the report group selection', () => {
  const group = { tileId: REPORTS_GROUP_FILTER_ID, filterType: 'group' as const, selectedValues: ['A'] };
  const model = { tileId: 't1', filterType: 'model' as const, selectedValues: ['m1'] };

  it('clearTileFilters drops tile filters and keeps the group selection', () => {
    const store = useReportFilterStore.getState();
    store.setFilter('t1', model);
    store.setFilter(REPORTS_GROUP_FILTER_ID, group);
    store.clearTileFilters();
    expect(useReportFilterStore.getState().filters).toEqual({ [REPORTS_GROUP_FILTER_ID]: group });
  });

  it('clearTileFilters leaves the filters object alone when there is nothing to drop', () => {
    useReportFilterStore.getState().setFilter(REPORTS_GROUP_FILTER_ID, group);
    const before = useReportFilterStore.getState().filters;
    useReportFilterStore.getState().clearTileFilters();
    expect(useReportFilterStore.getState().filters).toBe(before);
  });

  it('bindResult drops tile filters set on another run, not on the first bind', () => {
    useReportFilterStore.setState({ resultId: null });
    const store = useReportFilterStore.getState();
    store.setFilter('t1', model);
    store.bindResult('run-1');
    expect(useReportFilterStore.getState().filters.t1).toBeDefined();
    store.bindResult('run-1');
    expect(useReportFilterStore.getState().filters.t1).toBeDefined();
    store.bindResult('run-2');
    expect(useReportFilterStore.getState().filters.t1).toBeUndefined();
  });
});
