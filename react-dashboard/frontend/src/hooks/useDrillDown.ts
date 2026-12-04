/**
 * useDrillDown - Drill-down context propagation hook.
 * Maintains a stack of drill-down levels for hierarchical navigation
 * within dashboard charts and tables.
 */

import { useState, useCallback, useMemo } from 'react';

export interface DrillDownLevel {
  /** Human-readable label for breadcrumb display */
  label: string;
  /** The filter criteria applied at this level */
  filter: Record<string, string>;
  /** The drill-down depth level (0-based) */
  level: number;
}

export interface DrillDownState {
  /** The current drill-down stack */
  stack: DrillDownLevel[];
  /** The current (deepest) drill-down level, or null if at root */
  current: DrillDownLevel | null;
  /** Current depth (0 = root) */
  depth: number;
  /** Whether we are drilled down from root */
  isDrilledDown: boolean;

  /** Push a new drill-down level */
  drillDown: (filter: Record<string, string>, label: string) => void;
  /** Pop back to the previous level */
  drillUp: () => void;
  /** Navigate to a specific level in the stack (by index) */
  drillTo: (index: number) => void;
  /** Clear the entire drill-down stack (return to root) */
  resetDrillDown: () => void;

  /** Get the combined filter from all levels */
  combinedFilter: Record<string, string>;
}

/**
 * Hook for managing hierarchical drill-down navigation.
 *
 * @example
 * ```tsx
 * const { stack, drillDown, drillUp, resetDrillDown, combinedFilter } = useDrillDown();
 *
 * // User clicks a model in the comparison chart
 * drillDown({ model: 'linear_reg' }, 'linear_reg');
 *
 * // User clicks a group within that model
 * drillDown({ group: 'US' }, 'US');
 *
 * // Breadcrumb: Root > linear_reg > US
 * // combinedFilter = { model: 'linear_reg', group: 'US' }
 * ```
 */
export function useDrillDown(): DrillDownState {
  const [stack, setStack] = useState<DrillDownLevel[]>([]);

  const current = stack.length > 0 ? stack[stack.length - 1] : null;
  const depth = stack.length;
  const isDrilledDown = stack.length > 0;

  const drillDown = useCallback((filter: Record<string, string>, label: string) => {
    setStack((prev) => [
      ...prev,
      { label, filter, level: prev.length },
    ]);
  }, []);

  const drillUp = useCallback(() => {
    setStack((prev) => {
      if (prev.length === 0) return prev;
      return prev.slice(0, -1);
    });
  }, []);

  const drillTo = useCallback((index: number) => {
    setStack((prev) => {
      if (index < 0) return [];
      if (index >= prev.length) return prev;
      return prev.slice(0, index + 1);
    });
  }, []);

  const resetDrillDown = useCallback(() => {
    setStack([]);
  }, []);

  const combinedFilter = useMemo(() => {
    const merged: Record<string, string> = {};
    for (const level of stack) {
      Object.assign(merged, level.filter);
    }
    return merged;
  }, [stack]);

  return {
    stack,
    current,
    depth,
    isDrilledDown,
    drillDown,
    drillUp,
    drillTo,
    resetDrillDown,
    combinedFilter,
  };
}
