/**
 * Tests for dashboardFilterStore - global dashboard filters.
 * Verifies state management, actions, computed properties, and reset behavior.
 */

import { describe, it, expect, beforeEach } from 'vitest';
import { useDashboardFilterStore } from '../dashboardFilterStore';

// Reset the store before each test
beforeEach(() => {
  useDashboardFilterStore.setState({
    selectedModels: [],
    dateRange: { start: null, end: null },
    metricFilter: '',
    groupFilter: [],
    sourceChartId: null,
  });
});

describe('dashboardFilterStore', () => {
  describe('initial state', () => {
    it('should have empty default values', () => {
      const state = useDashboardFilterStore.getState();
      expect(state.selectedModels).toEqual([]);
      expect(state.dateRange).toEqual({ start: null, end: null });
      expect(state.metricFilter).toBe('');
      expect(state.groupFilter).toEqual([]);
    });

    it('should report no active filters initially', () => {
      const state = useDashboardFilterStore.getState();
      expect(state.hasActiveFilters()).toBe(false);
      expect(state.activeFilterCount()).toBe(0);
    });
  });

  describe('setSelectedModels', () => {
    it('should update selected models', () => {
      useDashboardFilterStore.getState().setSelectedModels(['linear_reg', 'boost_tree']);
      const state = useDashboardFilterStore.getState();
      expect(state.selectedModels).toEqual(['linear_reg', 'boost_tree']);
    });

    it('should report active filter when models are selected', () => {
      useDashboardFilterStore.getState().setSelectedModels(['linear_reg']);
      const state = useDashboardFilterStore.getState();
      expect(state.hasActiveFilters()).toBe(true);
      expect(state.activeFilterCount()).toBe(1);
    });

    it('should clear models with empty array', () => {
      useDashboardFilterStore.getState().setSelectedModels(['linear_reg']);
      useDashboardFilterStore.getState().setSelectedModels([]);
      const state = useDashboardFilterStore.getState();
      expect(state.selectedModels).toEqual([]);
      expect(state.hasActiveFilters()).toBe(false);
    });
  });

  describe('setDateRange', () => {
    it('should update start date', () => {
      useDashboardFilterStore.getState().setDateRange({ start: '2024-01-01' });
      const state = useDashboardFilterStore.getState();
      expect(state.dateRange.start).toBe('2024-01-01');
      expect(state.dateRange.end).toBeNull();
    });

    it('should update end date', () => {
      useDashboardFilterStore.getState().setDateRange({ end: '2024-12-31' });
      const state = useDashboardFilterStore.getState();
      expect(state.dateRange.start).toBeNull();
      expect(state.dateRange.end).toBe('2024-12-31');
    });

    it('should support partial updates', () => {
      useDashboardFilterStore.getState().setDateRange({ start: '2024-01-01' });
      useDashboardFilterStore.getState().setDateRange({ end: '2024-12-31' });
      const state = useDashboardFilterStore.getState();
      expect(state.dateRange).toEqual({ start: '2024-01-01', end: '2024-12-31' });
    });

    it('should report active filter when date range is set', () => {
      useDashboardFilterStore.getState().setDateRange({ start: '2024-01-01' });
      expect(useDashboardFilterStore.getState().hasActiveFilters()).toBe(true);
      expect(useDashboardFilterStore.getState().activeFilterCount()).toBe(1);
    });
  });

  describe('setMetricFilter', () => {
    it('should update metric filter', () => {
      useDashboardFilterStore.getState().setMetricFilter('rmse');
      expect(useDashboardFilterStore.getState().metricFilter).toBe('rmse');
    });

    it('should report active filter when metric is set', () => {
      useDashboardFilterStore.getState().setMetricFilter('mae');
      expect(useDashboardFilterStore.getState().hasActiveFilters()).toBe(true);
      expect(useDashboardFilterStore.getState().activeFilterCount()).toBe(1);
    });

    it('should not report active for empty string', () => {
      useDashboardFilterStore.getState().setMetricFilter('');
      expect(useDashboardFilterStore.getState().hasActiveFilters()).toBe(false);
    });
  });

  describe('setGroupFilter', () => {
    it('should update group filter', () => {
      useDashboardFilterStore.getState().setGroupFilter(['US', 'UK']);
      expect(useDashboardFilterStore.getState().groupFilter).toEqual(['US', 'UK']);
    });

    it('should report active filter when groups are set', () => {
      useDashboardFilterStore.getState().setGroupFilter(['US']);
      expect(useDashboardFilterStore.getState().hasActiveFilters()).toBe(true);
      expect(useDashboardFilterStore.getState().activeFilterCount()).toBe(1);
    });
  });

  describe('resetFilters', () => {
    it('should reset all filters to defaults', () => {
      // Set various filters
      const store = useDashboardFilterStore.getState();
      store.setSelectedModels(['linear_reg', 'boost_tree']);
      store.setDateRange({ start: '2024-01-01', end: '2024-12-31' });
      store.setMetricFilter('rmse');
      store.setGroupFilter(['US', 'UK']);

      // Verify they're all set
      expect(useDashboardFilterStore.getState().hasActiveFilters()).toBe(true);
      expect(useDashboardFilterStore.getState().activeFilterCount()).toBe(4);

      // Reset
      useDashboardFilterStore.getState().resetFilters();

      const state = useDashboardFilterStore.getState();
      expect(state.selectedModels).toEqual([]);
      expect(state.dateRange).toEqual({ start: null, end: null });
      expect(state.metricFilter).toBe('');
      expect(state.groupFilter).toEqual([]);
      expect(state.hasActiveFilters()).toBe(false);
      expect(state.activeFilterCount()).toBe(0);
    });
  });

  describe('activeFilterCount', () => {
    it('should count each filter category as one', () => {
      const store = useDashboardFilterStore.getState();

      store.setSelectedModels(['a', 'b', 'c']);
      expect(useDashboardFilterStore.getState().activeFilterCount()).toBe(1);

      store.setGroupFilter(['US']);
      expect(useDashboardFilterStore.getState().activeFilterCount()).toBe(2);

      store.setDateRange({ start: '2024-01-01' });
      expect(useDashboardFilterStore.getState().activeFilterCount()).toBe(3);

      store.setMetricFilter('rmse');
      expect(useDashboardFilterStore.getState().activeFilterCount()).toBe(4);
    });
  });

  describe('setFilterFromChart', () => {
    it('should add a model filter from a chart click', () => {
      useDashboardFilterStore.getState().setFilterFromChart('ts-chart', 'model', 'linear_reg');
      const state = useDashboardFilterStore.getState();
      expect(state.selectedModels).toEqual(['linear_reg']);
      expect(state.sourceChartId).toBe('ts-chart');
    });

    it('should toggle model off if already selected', () => {
      useDashboardFilterStore.getState().setSelectedModels(['linear_reg', 'boost_tree']);
      useDashboardFilterStore.getState().setFilterFromChart('ts-chart', 'model', 'linear_reg');
      const state = useDashboardFilterStore.getState();
      expect(state.selectedModels).toEqual(['boost_tree']);
      expect(state.sourceChartId).toBe('ts-chart');
    });

    it('should set date range from a chart click', () => {
      useDashboardFilterStore.getState().setFilterFromChart('ts-chart', 'date', '2024-06-15');
      const state = useDashboardFilterStore.getState();
      expect(state.dateRange).toEqual({ start: '2024-06-15', end: '2024-06-15' });
      expect(state.sourceChartId).toBe('ts-chart');
    });

    it('should add a group filter from a chart click', () => {
      useDashboardFilterStore.getState().setFilterFromChart('bar-chart', 'group', 'US');
      const state = useDashboardFilterStore.getState();
      expect(state.groupFilter).toEqual(['US']);
      expect(state.sourceChartId).toBe('bar-chart');
    });

    it('should toggle group off if already selected', () => {
      useDashboardFilterStore.getState().setGroupFilter(['US', 'UK']);
      useDashboardFilterStore.getState().setFilterFromChart('bar-chart', 'group', 'US');
      const state = useDashboardFilterStore.getState();
      expect(state.groupFilter).toEqual(['UK']);
    });

    it('should set metric filter from a chart click', () => {
      useDashboardFilterStore.getState().setFilterFromChart('metric-chart', 'metric', 'rmse');
      const state = useDashboardFilterStore.getState();
      expect(state.metricFilter).toBe('rmse');
      expect(state.sourceChartId).toBe('metric-chart');
    });

    it('should clear sourceChartId when setting filters directly', () => {
      useDashboardFilterStore.getState().setFilterFromChart('ts-chart', 'model', 'linear_reg');
      expect(useDashboardFilterStore.getState().sourceChartId).toBe('ts-chart');

      useDashboardFilterStore.getState().setSelectedModels(['boost_tree']);
      expect(useDashboardFilterStore.getState().sourceChartId).toBeNull();
    });

    it('should clear sourceChartId on reset', () => {
      useDashboardFilterStore.getState().setFilterFromChart('ts-chart', 'model', 'linear_reg');
      useDashboardFilterStore.getState().resetFilters();
      expect(useDashboardFilterStore.getState().sourceChartId).toBeNull();
    });
  });
});
