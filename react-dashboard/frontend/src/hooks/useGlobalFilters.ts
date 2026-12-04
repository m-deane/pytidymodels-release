/**
 * useGlobalFilters - Hook to apply global dashboard filters to result data.
 * Used by dashboard tabs to filter outputs, modelStats, and coefficients
 * based on the shared dashboardFilterStore state.
 */

import { useMemo } from 'react';
import { useDashboardFilterStore } from '../store/dashboardFilterStore';
import type { OutputRow, ModelStats, CoefficientRow } from '../types/modelResults';
import { outputDay } from '../utils/outputDates';

/**
 * Filter outputs by global dashboard filters.
 */
export function applyGlobalFiltersToOutputs(
  outputs: OutputRow[],
  selectedModels: string[],
  groupFilter: string[],
  dateStart: string | null,
  dateEnd: string | null,
): OutputRow[] {
  return outputs.filter((row) => {
    // Model filter
    if (selectedModels.length > 0 && !selectedModels.includes(row.model)) {
      return false;
    }
    // Group filter
    if (groupFilter.length > 0 && row.group && !groupFilter.includes(row.group)) {
      return false;
    }
    // Date range filter
    if (row.date && (dateStart || dateEnd)) {
      const rowDate = outputDay(row.date);
      if (rowDate !== null) {
        if (dateStart && rowDate < dateStart) return false;
        if (dateEnd && rowDate > dateEnd) return false;
      }
    }
    return true;
  });
}

/**
 * Filter model stats by global dashboard filters.
 */
export function applyGlobalFiltersToStats(
  stats: ModelStats[],
  selectedModels: string[],
  groupFilter: string[],
): ModelStats[] {
  return stats.filter((s) => {
    if (selectedModels.length > 0 && !selectedModels.includes(s.model)) {
      return false;
    }
    if (groupFilter.length > 0 && s.group && !groupFilter.includes(s.group)) {
      return false;
    }
    return true;
  });
}

/**
 * Filter coefficients by global dashboard filters.
 */
export function applyGlobalFiltersToCoefficients(
  coefficients: CoefficientRow[],
  selectedModels: string[],
  groupFilter: string[],
): CoefficientRow[] {
  return coefficients.filter((c) => {
    if (selectedModels.length > 0 && !selectedModels.includes(c.model)) {
      return false;
    }
    if (groupFilter.length > 0 && c.group && !groupFilter.includes(c.group)) {
      return false;
    }
    return true;
  });
}

/**
 * Hook that returns the current global filter values and memoized filter functions.
 */
export function useGlobalFilters() {
  const {
    selectedModels,
    dateRange,
    metricFilter,
    groupFilter,
    hasActiveFilters,
  } = useDashboardFilterStore();

  const isActive = hasActiveFilters();

  return useMemo(() => ({
    selectedModels,
    dateRange,
    metricFilter,
    groupFilter,
    isActive,

    filterOutputs: (outputs: OutputRow[]) =>
      applyGlobalFiltersToOutputs(outputs, selectedModels, groupFilter, dateRange.start, dateRange.end),

    filterStats: (stats: ModelStats[]) =>
      applyGlobalFiltersToStats(stats, selectedModels, groupFilter),

    filterCoefficients: (coefficients: CoefficientRow[]) =>
      applyGlobalFiltersToCoefficients(coefficients, selectedModels, groupFilter),
  }), [selectedModels, dateRange, metricFilter, groupFilter, isActive]);
}
