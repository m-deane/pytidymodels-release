/**
 * Dashboard Filter Store
 * Global filter state shared across all dashboard tabs (details, comparison, exploration).
 * Persisted to localStorage so filters survive page refreshes.
 */

import { create } from 'zustand';
import { persist } from 'zustand/middleware';

// ============================================
// Type Definitions
// ============================================

export interface DateRange {
  start: string | null; // ISO date string
  end: string | null;
}

export type ChartFilterType = 'model' | 'date' | 'group' | 'metric';

export interface DashboardFilterState {
  // Filter values
  selectedModels: string[];
  dateRange: DateRange;
  metricFilter: string;
  groupFilter: string[];

  /** Tracks which chart last triggered a cross-tile filter, or null if set manually */
  sourceChartId: string | null;

  // Actions
  setSelectedModels: (models: string[]) => void;
  setDateRange: (range: Partial<DateRange>) => void;
  setMetricFilter: (metric: string) => void;
  setGroupFilter: (groups: string[]) => void;
  resetFilters: () => void;

  /**
   * Set a filter from a chart click event (cross-tile interaction).
   * @param chartId - Identifier of the chart that emitted the event
   * @param filterType - Which filter dimension to update
   * @param value - The filter value (model name, date string, group name, or metric name)
   */
  setFilterFromChart: (chartId: string, filterType: ChartFilterType, value: string) => void;

  // Computed
  hasActiveFilters: () => boolean;
  activeFilterCount: () => number;
}

// ============================================
// Default Values
// ============================================

const defaultDateRange: DateRange = {
  start: null,
  end: null,
};

// ============================================
// Store Implementation
// ============================================

export const useDashboardFilterStore = create<DashboardFilterState>()(
  persist(
    (set, get) => ({
      // State
      selectedModels: [],
      dateRange: defaultDateRange,
      metricFilter: '',
      groupFilter: [],
      sourceChartId: null,

      // Actions
      setSelectedModels: (models) => set({ selectedModels: models, sourceChartId: null }),

      setDateRange: (range) =>
        set((state) => ({
          dateRange: { ...state.dateRange, ...range },
        })),

      setMetricFilter: (metric) => set({ metricFilter: metric }),

      setGroupFilter: (groups) => set({ groupFilter: groups }),

      resetFilters: () =>
        set({
          selectedModels: [],
          dateRange: defaultDateRange,
          metricFilter: '',
          groupFilter: [],
          sourceChartId: null,
        }),

      setFilterFromChart: (chartId, filterType, value) => {
        const state = get();
        switch (filterType) {
          case 'model': {
            const current = state.selectedModels;
            // Toggle: if already selected, deselect; otherwise select
            const updated = current.includes(value)
              ? current.filter((m) => m !== value)
              : [...current, value];
            set({ selectedModels: updated, sourceChartId: chartId });
            break;
          }
          case 'date':
            // Clicking a date point sets both start and end to that date
            set({ dateRange: { start: value, end: value }, sourceChartId: chartId });
            break;
          case 'group': {
            const currentGroups = state.groupFilter;
            const updatedGroups = currentGroups.includes(value)
              ? currentGroups.filter((g) => g !== value)
              : [...currentGroups, value];
            set({ groupFilter: updatedGroups, sourceChartId: chartId });
            break;
          }
          case 'metric':
            set({ metricFilter: value, sourceChartId: chartId });
            break;
        }
      },

      // Computed
      hasActiveFilters: () => {
        const state = get();
        return (
          state.selectedModels.length > 0 ||
          state.dateRange.start !== null ||
          state.dateRange.end !== null ||
          state.metricFilter !== '' ||
          state.groupFilter.length > 0
        );
      },

      activeFilterCount: () => {
        const state = get();
        let count = 0;
        if (state.selectedModels.length > 0) count++;
        if (state.dateRange.start !== null || state.dateRange.end !== null) count++;
        if (state.metricFilter !== '') count++;
        if (state.groupFilter.length > 0) count++;
        return count;
      },
    }),
    {
      name: 'dashboard-filters',
      // Deep merge persisted state with defaults so new fields are available
      // even when hydrating from localStorage that predates those additions.
      merge: (persistedState, currentState) => {
        const persisted = persistedState as Partial<DashboardFilterState>;
        return {
          ...currentState,
          ...persisted,
          dateRange: { ...currentState.dateRange, ...(persisted.dateRange || {}) },
          // Never persist sourceChartId across sessions
          sourceChartId: null,
        };
      },
    }
  )
);
