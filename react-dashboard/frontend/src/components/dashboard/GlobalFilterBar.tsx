/**
 * GlobalFilterBar - Slide-out filter drawer for the dashboard section.
 * Toggled via a filter icon button. Shows active filter count when collapsed.
 * Dropdowns render in a portal-friendly panel to avoid clipping.
 */

import { useMemo } from 'react';
import { motion } from 'framer-motion';
import { useEdgeDrawer } from '../../motion/useEdgeDrawer';
import { Filter, RefreshCw, X, Calendar, Users, BarChart3 } from 'lucide-react';
import { MultiSelect } from '../ui/MultiSelect';
import { Select } from '../ui/Select';
import { Button } from '../ui/Button';
import { Badge } from '../ui/Badge';
import { useDashboardFilterStore } from '../../store/dashboardFilterStore';
import { useResultsStore } from '../../store/resultsStore';
import { useDialogA11y } from '../../hooks/useDialogA11y';
import { outputDay } from '../../utils/outputDates';

// Available metrics for the metric filter dropdown
const METRIC_OPTIONS = [
  { value: '', label: 'All Metrics' },
  { value: 'rmse', label: 'RMSE' },
  { value: 'mae', label: 'MAE' },
  { value: 'mape', label: 'MAPE' },
  { value: 'smape', label: 'SMAPE' },
  { value: 'rsq', label: 'R-squared' },
  { value: 'mda', label: 'MDA' },
];

/** Small toggle button shown in the dashboard toolbar area */
export function GlobalFilterToggle({ onClick }: { onClick: () => void }) {
  const { hasActiveFilters, activeFilterCount } = useDashboardFilterStore();
  const { getActiveResult } = useResultsStore();
  const activeResult = getActiveResult();

  if (!activeResult) return null;

  const isActive = hasActiveFilters();
  const filterCount = activeFilterCount();

  return (
    <Button
      variant={isActive ? 'primary' : 'outline'}
      size="sm"
      onClick={onClick}
      className={isActive ? '' : ''}
      title="Toggle global filters"
    >
      <Filter className="w-4 h-4 mr-2" />
      Filters
      {isActive && (
        <Badge variant="success" size="sm" className="ml-2">
          {filterCount}
        </Badge>
      )}
    </Button>
  );
}

/** Slide-out filter drawer */
export function GlobalFilterDrawer({ isOpen, onClose }: { isOpen: boolean; onClose: () => void }) {
  // Dashboard filter store
  const {
    selectedModels,
    dateRange,
    metricFilter,
    groupFilter,
    setSelectedModels,
    setDateRange,
    setMetricFilter,
    setGroupFilter,
    resetFilters,
    hasActiveFilters,
    activeFilterCount,
  } = useDashboardFilterStore();

  // Results store for populating filter options
  const { getActiveResult } = useResultsStore();
  const activeResult = getActiveResult();

  // Derive available filter options from the active result
  const filterOptions = useMemo(() => {
    if (!activeResult) {
      return {
        models: [] as string[],
        groups: [] as string[],
        hasDateData: false,
        dateMin: '',
        dateMax: '',
      };
    }

    const models = activeResult.filterOptions?.models || [];
    const groups = activeResult.filterOptions?.groups || [];

    // Determine date range from outputs
    const datesRaw = activeResult.outputs
      .map((o) => o.date)
      .map((d) => outputDay(d))
      .filter((d): d is string => d !== null);

    const hasDateData = datesRaw.length > 0;
    let dateMin = '';
    let dateMax = '';

    if (hasDateData) {
      const sorted = [...datesRaw].sort();
      dateMin = sorted[0];
      dateMax = sorted[sorted.length - 1];
    }

    return { models, groups, hasDateData, dateMin, dateMax };
  }, [activeResult]);

  const isActive = hasActiveFilters();
  const filterCount = activeFilterCount();

  // Accessible-dialog behaviour: focus trap + restore + Escape (roadmap Phase 4 #6).
  // useDialogA11y uses the capture phase so the Escape press is consumed before
  // the app-level keyboard-shortcut listener fires an unrelated navigation action
  // (preserves the Bug 8 fix).
  const { dialogRef } = useDialogA11y<HTMLDivElement>({ isOpen, onClose });
  const edgeDrawer = useEdgeDrawer({
    open: isOpen,
    onOpenChange: (next) => {
      if (!next) onClose();
    },
    edge: 'right',
  });

  if (!activeResult || !edgeDrawer.present) return null;

  return (
        <>
          {/* Backdrop — tap still dismisses. Opacity tracks the sheet. */}
          <motion.div
            style={{ opacity: edgeDrawer.scrimOpacity }}
            className="fixed inset-0 bg-[var(--scrim-drawer)] z-[var(--z-drawer)]"
            onClick={onClose}
            aria-hidden="true"
          />

          {/* Drawer panel — trailing edge, drag + release velocity. */}
          <motion.div
            ref={(node) => {
              dialogRef.current = node;
              edgeDrawer.bindSheet(node);
            }}
            role="dialog"
            aria-modal="true"
            aria-labelledby="filter-drawer-title"
            tabIndex={-1}
            style={edgeDrawer.reducedMotion ? undefined : { x: edgeDrawer.x }}
            {...edgeDrawer.pointerHandlers}
            className="glass-modal drawer-safe-right fixed top-0 right-0 z-[var(--z-drawer)] flex h-full w-[var(--chrome-filter)] touch-pan-y flex-col !rounded-none focus:outline-none"
          >
            {/* Drawer header */}
            <div className="shell-toolbar flex items-center justify-between px-4 py-3 border-b border-[var(--separator,var(--border))]">
              <div className="flex items-center gap-2">
                <Filter className={`w-4 h-4 ${isActive ? 'text-[var(--accent-text)]' : 'text-[var(--text-muted)]'}`} />
                <h2 id="filter-drawer-title" className="font-semibold text-[var(--text-primary)]">Filters</h2>
                {isActive && (
                  <Badge variant="success" size="sm">
                    {filterCount} active
                  </Badge>
                )}
              </div>
              <div className="flex items-center gap-2">
                {isActive && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={resetFilters}
                    className="text-xs py-1 px-2"
                  >
                    <RefreshCw className="w-3 h-3 mr-1" />
                    Reset
                  </Button>
                )}
                <button
                  onClick={onClose}
                  className="shell-hit inline-flex items-center justify-center p-1 rounded-md hover:bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
                  aria-label="Close filters"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            {/* Drawer content - scrollable */}
            <div className="flex-1 overflow-y-auto px-4 py-4 space-y-5">
              {/* Model multi-select */}
              {filterOptions.models.length > 0 && (
                <div className="space-y-1.5">
                  <div className="flex items-center gap-1.5">
                    <BarChart3 className="w-3.5 h-3.5 text-[var(--text-muted)]" />
                    <span className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
                      Models
                    </span>
                  </div>
                  <MultiSelect
                    options={filterOptions.models.map((m) => ({
                      value: m,
                      label: m,
                    }))}
                    value={selectedModels}
                    onChange={setSelectedModels}
                    placeholder="All Models"
                  />
                </div>
              )}

              {/* Group filter */}
              {filterOptions.groups.length > 0 && (
                <div className="space-y-1.5">
                  <div className="flex items-center gap-1.5">
                    <Users className="w-3.5 h-3.5 text-[var(--text-muted)]" />
                    <span className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
                      Groups
                    </span>
                  </div>
                  <MultiSelect
                    options={filterOptions.groups.map((g) => ({
                      value: g,
                      label: g,
                    }))}
                    value={groupFilter}
                    onChange={setGroupFilter}
                    placeholder="All Groups"
                  />
                </div>
              )}

              {/* Date range filter */}
              {filterOptions.hasDateData && (
                <div className="space-y-1.5">
                  <div className="flex items-center gap-1.5">
                    <Calendar className="w-3.5 h-3.5 text-[var(--text-muted)]" />
                    <span className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
                      Date Range
                    </span>
                  </div>
                  <div className="space-y-2">
                    <div>
                      <label className="text-xs text-[var(--text-muted)] block mb-1">From</label>
                      <input
                        type="date"
                        value={dateRange.start || ''}
                        min={filterOptions.dateMin}
                        max={dateRange.end || filterOptions.dateMax}
                        onChange={(e) =>
                          setDateRange({ start: e.target.value || null })
                        }
                        className="
                          w-full rounded-md border px-3 py-2 text-sm
                          bg-[var(--bg-tertiary)] text-[var(--text-primary)]
                          border-[var(--border-primary)]
                          focus:outline-none focus:ring-2 focus:ring-[var(--accent-text)] focus:border-transparent
                        "
                        aria-label="Start date"
                      />
                    </div>
                    <div>
                      <label className="text-xs text-[var(--text-muted)] block mb-1">To</label>
                      <input
                        type="date"
                        value={dateRange.end || ''}
                        min={dateRange.start || filterOptions.dateMin}
                        max={filterOptions.dateMax}
                        onChange={(e) =>
                          setDateRange({ end: e.target.value || null })
                        }
                        className="
                          w-full rounded-md border px-3 py-2 text-sm
                          bg-[var(--bg-tertiary)] text-[var(--text-primary)]
                          border-[var(--border-primary)]
                          focus:outline-none focus:ring-2 focus:ring-[var(--accent-text)] focus:border-transparent
                        "
                        aria-label="End date"
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Metric filter */}
              <div className="space-y-1.5">
                <div className="flex items-center gap-1.5">
                  <Filter className="w-3.5 h-3.5 text-[var(--text-muted)]" />
                  <span className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
                    Primary Metric
                  </span>
                </div>
                <Select
                  options={METRIC_OPTIONS}
                  value={metricFilter}
                  onChange={setMetricFilter}
                  placeholder="All Metrics"
                  aria-label="Filter by primary metric"
                />
              </div>
            </div>

            {/* Active filter summary at bottom */}
            {isActive && (
              <div className="px-4 py-3 border-t border-[var(--border-primary)] bg-[var(--bg-secondary)]">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs text-[var(--text-muted)]">Active:</span>
                  {selectedModels.length > 0 && (
                    <Badge variant="info" size="sm">
                      {selectedModels.length} model{selectedModels.length !== 1 ? 's' : ''}
                    </Badge>
                  )}
                  {groupFilter.length > 0 && (
                    <Badge variant="info" size="sm">
                      {groupFilter.length} group{groupFilter.length !== 1 ? 's' : ''}
                    </Badge>
                  )}
                  {(dateRange.start || dateRange.end) && (
                    <Badge variant="info" size="sm">
                      {dateRange.start || '...'} - {dateRange.end || '...'}
                    </Badge>
                  )}
                  {metricFilter && (
                    <Badge variant="info" size="sm">
                      {metricFilter.toUpperCase()}
                    </Badge>
                  )}
                </div>
              </div>
            )}
          </motion.div>
        </>
  );
}

// Keep the old export for backward compatibility but point to the new components
export function GlobalFilterBar() {
  // This component is no longer used directly - use GlobalFilterToggle + GlobalFilterDrawer instead.
  // Keeping it as a no-op so any remaining imports don't break.
  return null;
}
