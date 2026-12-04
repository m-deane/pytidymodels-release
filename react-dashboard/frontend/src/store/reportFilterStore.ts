/**
 * Report Filter Store
 * Manages filter and slicer state for report tiles.
 * Filter/slicer tiles write their selections here; chart/table tiles
 * read from here to filter their data before rendering.
 */

import { create } from 'zustand';
import type { CoefficientRow, OutputRow, ModelStats } from '../types/modelResults';
import { isUngroupedLabel } from '../features/dashboard/modelDetailsHelpers';

/**
 * Filter key of the report's group selection. The selector in the Reports
 * header and every group filter tile read and write this one entry, so the
 * report has a single group selection.
 */
export const REPORTS_GROUP_FILTER_ID = '__reports_tab_group__';

// ============================================
// Types
// ============================================

export type FilterType = 'model' | 'group' | 'metric' | 'split' | 'date_range' | 'numeric_range';

export interface ReportFilter {
  tileId: string;
  filterType: FilterType;
  column?: string;
  selectedValues?: string[];
  rangeMin?: number | string;
  rangeMax?: number | string;
}

export interface ReportFilterState {
  filters: Record<string, ReportFilter>;
  /** The run the tile filters were set on. */
  resultId: string | null;

  // Actions
  setFilter: (tileId: string, filter: ReportFilter) => void;
  clearFilter: (tileId: string) => void;
  clearAllFilters: () => void;
  /** Remove every tile's filter and keep the report's group selection. */
  clearTileFilters: () => void;
  /**
   * Name the run the report shows. Tile filters set on another run are
   * dropped: its models, splits and dates are not this run's.
   */
  bindResult: (resultId: string | null) => void;

  // Computed helpers
  getFilteredOutputs: (outputs: OutputRow[]) => OutputRow[];
  getFilteredModelStats: (modelStats: ModelStats[]) => ModelStats[];
  hasActiveFilters: () => boolean;
  activeFilterCount: () => number;
}

// ============================================
// Filter application logic
// ============================================

function filterOutputs(filters: Record<string, ReportFilter>, outputs: OutputRow[]): OutputRow[] {
  let result = outputs;

  for (const filter of Object.values(filters)) {
    if (!filter.selectedValues?.length && filter.rangeMin == null && filter.rangeMax == null) {
      continue;
    }

    switch (filter.filterType) {
      case 'model': {
        if (filter.selectedValues && filter.selectedValues.length > 0) {
          result = result.filter((o) =>
            filter.selectedValues!.includes(o.model_id) || filter.selectedValues!.includes(o.model)
          );
        }
        break;
      }
      case 'group': {
        if (filter.selectedValues && filter.selectedValues.length > 0) {
          result = result.filter((o) =>
            o.group != null && filter.selectedValues!.includes(String(o.group))
          );
        }
        break;
      }
      case 'split': {
        if (filter.selectedValues && filter.selectedValues.length > 0) {
          result = result.filter((o) =>
            filter.selectedValues!.includes(o.split)
          );
        }
        break;
      }
      case 'date_range': {
        const minDate = filter.rangeMin ? new Date(String(filter.rangeMin)).getTime() : -Infinity;
        const maxDate = filter.rangeMax ? new Date(String(filter.rangeMax)).getTime() : Infinity;
        if (minDate !== -Infinity || maxDate !== Infinity) {
          result = result.filter((o) => {
            if (!o.date) return true;
            const d = new Date(String(o.date)).getTime();
            return d >= minDate && d <= maxDate;
          });
        }
        break;
      }
      case 'numeric_range': {
        if (filter.column) {
          const min = filter.rangeMin != null ? Number(filter.rangeMin) : -Infinity;
          const max = filter.rangeMax != null ? Number(filter.rangeMax) : Infinity;
          if (min !== -Infinity || max !== Infinity) {
            result = result.filter((o) => {
              const val = (o as unknown as Record<string, unknown>)[filter.column!];
              if (typeof val !== 'number') return true;
              return val >= min && val <= max;
            });
          }
        }
        break;
      }
      // 'metric' filter doesn't apply to outputs
      default:
        break;
    }
  }

  return result;
}

function filterModelStats(filters: Record<string, ReportFilter>, stats: ModelStats[]): ModelStats[] {
  let result = stats;

  for (const filter of Object.values(filters)) {
    if (!filter.selectedValues?.length && filter.rangeMin == null && filter.rangeMax == null) {
      continue;
    }

    switch (filter.filterType) {
      case 'model': {
        if (filter.selectedValues && filter.selectedValues.length > 0) {
          result = result.filter((s) =>
            filter.selectedValues!.includes(s.model_id) || filter.selectedValues!.includes(s.model)
          );
        }
        break;
      }
      case 'group': {
        // A 'group' slicer must filter the metrics table the same way it filters
        // the charts (applyFiltersToOutputs honours 'group'); otherwise a grouped
        // report self-contradicts — the time series shows one group while the
        // metrics table shows them all.
        //
        // ModelStats.group is OPTIONAL. A stat row WITHOUT a group is a per-model
        // (group-agnostic) aggregate — a global summary that applies regardless of
        // which group is selected. We KEEP those rows so global/whole-series
        // summaries stay visible when a group is chosen. Rows that DO carry a
        // group are filtered to the selected group(s). This keeps the report
        // internally consistent: charts and table agree on the per-group subset,
        // and group-agnostic aggregates are never wrongly dropped.
        if (filter.selectedValues && filter.selectedValues.length > 0) {
          result = result.filter((s) =>
            s.group == null || filter.selectedValues!.includes(String(s.group))
          );
        }
        break;
      }
      // 'split', 'date_range', and 'numeric_range' intentionally do NOT filter
      // ModelStats. These slicers operate on observation-level rows (a split flag,
      // an observation date, or a per-observation numeric column). A per-model
      // aggregate is not an observation: it already carries SEPARATE train_*/test_*/cv_*
      // metric columns rather than a single split, has no observation date, and has
      // no per-obs numeric value. There is no consistent row to drop, so the
      // aggregated metrics table is left intact (narrowing the charts to e.g. the
      // test split does not invalidate the precomputed test_* metrics). The
      // 'metric' filter likewise does not apply here.
      default:
        break;
    }
  }

  return result;
}

function filterCoefficients(
  filters: Record<string, ReportFilter>,
  rows: CoefficientRow[],
): CoefficientRow[] {
  let result = rows;
  for (const filter of Object.values(filters)) {
    const selected = filter.selectedValues;
    if (!selected || selected.length === 0) continue;
    if (filter.filterType === 'model') {
      result = result.filter(
        (c) =>
          (c.model_id != null && selected.includes(c.model_id)) ||
          (c.model != null && selected.includes(c.model)),
      );
    } else if (filter.filterType === 'group') {
      // A pooled fit has one coefficient set for every group, so its rows stay
      // whichever group is chosen.
      result = result.filter((c) => isUngroupedLabel(c.group) || selected.includes(String(c.group)));
    }
  }
  return result;
}

/**
 * Remember the last (filters, rows) pair. Every tile of a report asks for the
 * same filtered rows, so one pass serves them all; a new filters object or a
 * new rows array recomputes.
 */
function memoLast<Row>(
  apply: (filters: Record<string, ReportFilter>, rows: Row[]) => Row[],
): (filters: Record<string, ReportFilter>, rows: Row[]) => Row[] {
  let lastFilters: Record<string, ReportFilter> | null = null;
  let lastRows: Row[] | null = null;
  let lastResult: Row[] = [];
  return (filters, rows) => {
    if (filters !== lastFilters || rows !== lastRows) {
      lastResult = apply(filters, rows);
      lastFilters = filters;
      lastRows = rows;
    }
    return lastResult;
  };
}

/** Output rows left by the report's filters. */
export const applyFiltersToOutputs = memoLast(filterOutputs);
/** Model rows left by the report's filters. */
export const applyFiltersToModelStats = memoLast(filterModelStats);
/** Coefficient rows left by the report's model and group filters. */
export const applyFiltersToCoefficients = memoLast(filterCoefficients);

// ============================================
// Store
// ============================================

export const useReportFilterStore = create<ReportFilterState>()((set, get) => ({
  filters: {},
  resultId: null,

  setFilter: (tileId, filter) => {
    set((state) => ({
      filters: { ...state.filters, [tileId]: filter },
    }));
  },

  clearFilter: (tileId) => {
    set((state) => {
      const newFilters = { ...state.filters };
      delete newFilters[tileId];
      return { filters: newFilters };
    });
  },

  clearAllFilters: () => {
    set({ filters: {} });
  },

  clearTileFilters: () => {
    set((state) => {
      const group = state.filters[REPORTS_GROUP_FILTER_ID];
      const kept: Record<string, ReportFilter> = group ? { [REPORTS_GROUP_FILTER_ID]: group } : {};
      if (Object.keys(state.filters).length === Object.keys(kept).length) return state;
      return { filters: kept };
    });
  },

  bindResult: (resultId) => {
    const previous = get().resultId;
    if (previous === resultId) return;
    set({ resultId });
    if (previous !== null) get().clearTileFilters();
  },

  getFilteredOutputs: (outputs) => {
    const { filters } = get();
    return applyFiltersToOutputs(filters, outputs);
  },

  getFilteredModelStats: (modelStats) => {
    const { filters } = get();
    return applyFiltersToModelStats(filters, modelStats);
  },

  hasActiveFilters: () => {
    const { filters } = get();
    return Object.values(filters).some(
      (f) =>
        (f.selectedValues && f.selectedValues.length > 0) ||
        f.rangeMin != null ||
        f.rangeMax != null
    );
  },

  activeFilterCount: () => {
    const { filters } = get();
    return Object.values(filters).filter(
      (f) =>
        (f.selectedValues && f.selectedValues.length > 0) ||
        f.rangeMin != null ||
        f.rangeMax != null
    ).length;
  },
}));
