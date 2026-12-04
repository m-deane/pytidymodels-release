/**
 * MetricsByAggregation Table Component
 *
 * Creates a table with models as rows and aggregation periods as columns.
 * Matches the Plotly Dash implementation in:
 * py_visualize/dash/callbacks/model_comparison_cb.py (lines 784-1131)
 *
 * Features:
 * - Calculates metrics on RAW OBSERVATIONS within each period (not aggregated sums)
 * - Custom sorting for split, month_label, etc.
 * - Three-color gradient heatmap styling
 * - TOTAL column showing average across all periods
 */

import { useMemo, useState } from 'react';
import { AlertCircle, ArrowUp, ArrowDown, ArrowUpDown } from 'lucide-react';
import type { OutputRow } from '@/types/modelResults';
import { addHierarchyColumns } from '@/utils/hierarchyAggregation';
import type {
  HierarchyLevel,
  OutputRow as HierarchyOutputRow,
} from '@/utils/hierarchyAggregation';
import {
  calculateMetric,
  isLowerBetter,
  formatMda,
} from '@/utils/metricCalculations';
import type { MetricName } from '@/utils/metricCalculations';
import {
  getHeatmapColor,
  calculateAllColumnStats,
} from '@/utils/heatmapStyles';
import type { ColumnStats } from '@/utils/heatmapStyles';

/**
 * Props for MetricsByAggregationTable
 */
export interface MetricsByAggregationTableProps {
  /** Model outputs with actuals and fitted values */
  outputs: OutputRow[];
  /** List of model_unique IDs to include in the table */
  selectedModels: string[];
  /** Metric to calculate (rmse, mae, smape, rsq, mda) */
  metricName: MetricName;
  /** Hierarchy levels for aggregation (e.g., ['month_label'], ['split'], ['year', 'quarter']) */
  hierarchyLevels: HierarchyLevel[];
  /** Use dark theme (default: true) */
  isDark?: boolean;
  /** Number of decimal places for formatting (default: 2) */
  decimalPlaces?: number;
  /** Number of rows per page (controls table height, default: 10) */
  rowsPerPage?: number;
}

/**
 * Row data structure for the table
 */
interface MetricRow {
  model_unique: string;
  [period: string]: number | string | undefined;
  TOTAL?: number;
}

/**
 * Source row flowing through the metric pipeline after `addHierarchyColumns`
 * and the period-label augmentation. Carries the identifier/value fields read
 * below as concrete scalars (so template interpolation and numeric narrowing
 * type-check) plus a scalar index signature for the dynamic hierarchy columns.
 */
type MetricSourceRow = {
  wflow_id?: string;
  group?: string;
  model?: string;
  actuals?: number | null;
  fitted?: number | null;
  period?: string;
  [key: string]: string | number | null | undefined;
};

/**
 * Empty state component
 */
function EmptyState({
  message = 'No data available',
  hint = 'Try adjusting your filters',
  isDark = true,
}: {
  message?: string;
  hint?: string;
  isDark?: boolean;
}) {
  const iconColor = 'var(--text-faint)';
  const textColor = 'var(--muted)';
  const hintColor = 'var(--text-faint)';
  const bgColor = isDark ? 'rgba(30, 41, 59, 0.3)' : 'rgba(249, 250, 251, 0.5)';
  const borderColor = isDark ? 'rgba(51, 65, 85, 0.3)' : 'rgba(229, 231, 235, 0.5)';

  return (
    <div
      style={{
        padding: '40px 20px',
        backgroundColor: bgColor,
        border: `1px dashed ${borderColor}`,
        borderRadius: '8px',
        margin: '10px',
        textAlign: 'center',
      }}
    >
      <div style={{ marginBottom: '12px' }}>
        <AlertCircle
          size={32}
          style={{ color: iconColor, display: 'inline-block' }}
        />
      </div>
      <div
        style={{
          fontSize: '13px',
          fontWeight: 500,
          color: textColor,
          marginBottom: '6px',
        }}
      >
        {message}
      </div>
      <div style={{ fontSize: '11px', color: hintColor }}>
        {hint}
      </div>
    </div>
  );
}

/**
 * MetricsByAggregation Table Component
 */
export function MetricsByAggregationTable({
  outputs,
  selectedModels,
  metricName,
  hierarchyLevels,
  isDark = true,
  decimalPlaces = 2,
  rowsPerPage = 10,
}: MetricsByAggregationTableProps) {
  // Compute table data
  const { tableData, periods, columnStats, error } = useMemo(() => {
    // Validate inputs
    if (!selectedModels || selectedModels.length === 0) {
      return {
        tableData: [],
        periods: [],
        columnStats: new Map<string, ColumnStats>(),
        error: 'Select models from the table above',
      };
    }

    if (!hierarchyLevels || hierarchyLevels.length === 0) {
      return {
        tableData: [],
        periods: [],
        columnStats: new Map<string, ColumnStats>(),
        error: 'Select aggregation levels',
      };
    }

    if (!outputs || outputs.length === 0) {
      return {
        tableData: [],
        periods: [],
        columnStats: new Map<string, ColumnStats>(),
        error: 'No data available',
      };
    }

    // Add hierarchy columns to outputs
    const dataWithHierarchy = addHierarchyColumns(
      outputs as unknown as HierarchyOutputRow[]
    ) as unknown as MetricSourceRow[];

    // Filter for selected models
    const filtered = dataWithHierarchy.filter((row) => {
      // Create model_unique identifier
      let modelUnique: string;
      if ('wflow_id' in row && 'group' in row && 'model' in row) {
        modelUnique = `${row.wflow_id} | ${row.group} | ${row.model}`;
      } else if ('wflow_id' in row && 'model' in row) {
        modelUnique = `${row.wflow_id} | ${row.model}`;
      } else if ('model' in row) {
        modelUnique = String(row.model);
      } else {
        return false;
      }

      return selectedModels.includes(modelUnique);
    });

    if (filtered.length === 0) {
      return {
        tableData: [],
        periods: [],
        columnStats: new Map<string, ColumnStats>(),
        error: 'No data for selected models',
      };
    }

    // Build period column based on hierarchy levels
    const dataWithPeriods = filtered.map((row) => {
      const periodParts: string[] = [];
      for (const level of hierarchyLevels) {
        if (level in row && row[level] !== null && row[level] !== undefined) {
          periodParts.push(String(row[level]));
        }
      }

      return {
        ...row,
        period: periodParts.length > 0 ? periodParts.join(' | ') : 'Unknown',
      };
    });

    // Calculate metrics for each model/period combination using RAW observations
    const results: MetricRow[] = [];

    // Get unique models
    const uniqueModels = Array.from(
      new Set(
        dataWithPeriods.map((row) => {
          if ('wflow_id' in row && 'group' in row && 'model' in row) {
            return `${row.wflow_id} | ${row.group} | ${row.model}`;
          } else if ('wflow_id' in row && 'model' in row) {
            return `${row.wflow_id} | ${row.model}`;
          } else if ('model' in row) {
            return String(row.model);
          }
          return 'Unknown';
        })
      )
    );

    for (const modelUnique of uniqueModels) {
      const modelData = dataWithPeriods.filter((row) => {
        let rowModelUnique: string;
        if ('wflow_id' in row && 'group' in row && 'model' in row) {
          rowModelUnique = `${row.wflow_id} | ${row.group} | ${row.model}`;
        } else if ('wflow_id' in row && 'model' in row) {
          rowModelUnique = `${row.wflow_id} | ${row.model}`;
        } else if ('model' in row) {
          rowModelUnique = String(row.model);
        } else {
          rowModelUnique = 'Unknown';
        }
        return rowModelUnique === modelUnique;
      });

      const row: MetricRow = { model_unique: modelUnique };

      // Get unique periods for this model
      const uniquePeriods = Array.from(
        new Set(modelData.map((r) => r.period as string))
      );

      for (const period of uniquePeriods) {
        const periodData = modelData.filter((r) => r.period === period);

        // Extract raw observation arrays (NOT aggregated sums)
        const actuals = periodData
          .map((r) => r.actuals)
          .filter((v): v is number => typeof v === 'number' && !isNaN(v));
        const fitted = periodData
          .map((r) => r.fitted)
          .filter((v): v is number => typeof v === 'number' && !isNaN(v));

        // Calculate metric on RAW observations
        if (actuals.length > 0 && fitted.length > 0) {
          try {
            const value = calculateMetric(actuals, fitted, metricName);
            if (!isNaN(value)) {
              row[period as string] = value;
            }
          } catch {
            // Skip this period if calculation fails
          }
        }
      }

      results.push(row);
    }

    if (results.length === 0) {
      return {
        tableData: [],
        periods: [],
        columnStats: new Map<string, ColumnStats>(),
        error: 'No metrics calculated',
      };
    }

    // Get all periods in order (exclude model_unique from periods)
    const allPeriods = Array.from(
      new Set(
        results.flatMap((r) =>
          Object.keys(r).filter((k) => k !== 'model_unique' && k !== 'TOTAL')
        )
      )
    );

    // Custom sorting for different hierarchy levels
    const monthOrder = [
      'Jan',
      'Feb',
      'Mar',
      'Apr',
      'May',
      'Jun',
      'Jul',
      'Aug',
      'Sep',
      'Oct',
      'Nov',
      'Dec',
    ];
    const splitOrder = ['train', 'Train', 'TRAIN', 'test', 'Test', 'TEST', 'forecast', 'Forecast', 'FORECAST'];

    function getSortKey(period: string): [number, string] {
      const periodLower = period.toLowerCase();

      // Handle split ordering: train < test < forecast
      if (hierarchyLevels.includes('split')) {
        for (let i = 0; i < splitOrder.length; i++) {
          if (splitOrder[i].toLowerCase() === periodLower || periodLower.includes(splitOrder[i].toLowerCase())) {
            return [i, period];
          }
        }
        return [999, period];
      }

      // Handle month_label ordering
      if (hierarchyLevels.includes('month_label')) {
        for (let i = 0; i < monthOrder.length; i++) {
          if (periodLower.includes(monthOrder[i].toLowerCase())) {
            return [i, period];
          }
        }
        return [999, period];
      }

      // Default alphabetical sort
      return [0, period];
    }

    const sortedPeriods = allPeriods.sort((a, b) => {
      const [aKey, aVal] = getSortKey(a);
      const [bKey, bVal] = getSortKey(b);

      if (aKey !== bKey) return aKey - bKey;
      return aVal.localeCompare(bVal);
    });

    // Calculate TOTAL (average) for each model
    for (const row of results) {
      const periodValues = sortedPeriods
        .map((p) => row[p])
        .filter((v) => typeof v === 'number' && !isNaN(v)) as number[];

      if (periodValues.length > 0) {
        row.TOTAL = periodValues.reduce((sum, val) => sum + val, 0) / periodValues.length;
      }
    }

    // Calculate column statistics for heatmap coloring
    const allColumns = [...sortedPeriods, 'TOTAL'];
    const statsMap = calculateAllColumnStats(results, allColumns);

    return {
      tableData: results,
      periods: sortedPeriods,
      columnStats: statsMap,
      error: null,
    };
  }, [outputs, selectedModels, metricName, hierarchyLevels]);

  // Column sorting state — must be before any early returns (Rules of Hooks)
  const [sortKey, setSortKey] = useState<string | null>(null);
  const [sortAsc, setSortAsc] = useState(true);

  const handleSort = (key: string) => {
    if (sortKey === key) {
      setSortAsc((prev) => !prev);
    } else {
      setSortKey(key);
      setSortAsc(true);
    }
  };

  const sortedTableData = useMemo(() => {
    if (!sortKey || tableData.length === 0) return tableData;
    return [...tableData].sort((a, b) => {
      if (sortKey === 'model_unique') {
        const cmp = a.model_unique.localeCompare(b.model_unique);
        return sortAsc ? cmp : -cmp;
      }
      const aVal = a[sortKey];
      const bVal = b[sortKey];
      const aNum = typeof aVal === 'number' && !isNaN(aVal) ? aVal : null;
      const bNum = typeof bVal === 'number' && !isNaN(bVal) ? bVal : null;
      if (aNum === null && bNum === null) return 0;
      if (aNum === null) return 1;
      if (bNum === null) return -1;
      return sortAsc ? aNum - bNum : bNum - aNum;
    });
  }, [tableData, sortKey, sortAsc]);

  // Show error state if needed (after all hooks)
  if (error) {
    return (
      <EmptyState
        message={error}
        hint="Try adjusting your selection"
        isDark={isDark}
      />
    );
  }

  // Get metric info
  const lowerIsBetter = isLowerBetter(metricName);

  // Theme colors — prefer live design tokens so named palettes are followed.
  const headerBg = 'var(--primary)';
  const headerText = 'var(--on-primary, white)';
  const totalHeaderBg = 'color-mix(in srgb, var(--primary) 85%, black)';
  const cellBg = 'var(--surface)'; // slate-800 / white
  const cellText = 'var(--on-surface)'; // slate-200 / dark
  const borderColor = 'color-mix(in srgb, var(--border) 50%, transparent)';
  const emptyTotalBg = 'color-mix(in srgb, var(--primary) 12%, var(--surface))';

  // Calculate table height based on rows per page
  const tableHeight = Math.min(rowsPerPage * 48 + 48, 600); // 48px per row + 48px header, max 600px

  return (
    <div
      style={{
        maxHeight: `${tableHeight}px`,
        overflowY: 'auto',
        overflowX: 'auto',
        borderRadius: '8px',
        border: `1px solid ${borderColor}`,
      }}
    >
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <thead>
          <tr>
            {/* Model column header */}
            <th
              onClick={() => handleSort('model_unique')}
              style={{
                fontSize: '12px',
                fontWeight: 'bold',
                backgroundColor: headerBg,
                color: headerText,
                padding: '8px',
                textAlign: 'left',
                border: `1px solid ${borderColor}`,
                position: 'sticky',
                top: 0,
                zIndex: 10,
                cursor: 'pointer',
                userSelect: 'none',
              }}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                Model
                {sortKey === 'model_unique'
                  ? (sortAsc ? <ArrowUp size={11} /> : <ArrowDown size={11} />)
                  : <ArrowUpDown size={11} style={{ opacity: 0.4 }} />}
              </span>
            </th>
            {/* Period column headers */}
            {periods.map((period) => (
              <th
                key={period}
                onClick={() => handleSort(period)}
                style={{
                  fontSize: '12px',
                  fontWeight: 'bold',
                  backgroundColor: headerBg,
                  color: headerText,
                  padding: '8px',
                  textAlign: 'center',
                  border: `1px solid ${borderColor}`,
                  position: 'sticky',
                  top: 0,
                  zIndex: 10,
                  cursor: 'pointer',
                  userSelect: 'none',
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                  {period}
                  {sortKey === period
                    ? (sortAsc ? <ArrowUp size={11} /> : <ArrowDown size={11} />)
                    : <ArrowUpDown size={11} style={{ opacity: 0.4 }} />}
                </span>
              </th>
            ))}
            {/* TOTAL column header */}
            <th
              onClick={() => handleSort('TOTAL')}
              style={{
                fontSize: '12px',
                fontWeight: 'bold',
                backgroundColor: totalHeaderBg,
                color: headerText,
                padding: '8px',
                textAlign: 'center',
                border: `1px solid ${borderColor}`,
                position: 'sticky',
                top: 0,
                zIndex: 10,
                cursor: 'pointer',
                userSelect: 'none',
              }}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                TOTAL
                {sortKey === 'TOTAL'
                  ? (sortAsc ? <ArrowUp size={11} /> : <ArrowDown size={11} />)
                  : <ArrowUpDown size={11} style={{ opacity: 0.4 }} />}
              </span>
            </th>
          </tr>
        </thead>
        <tbody>
          {sortedTableData.map((row) => (
            <tr key={row.model_unique}>
              <td
                style={{
                  fontSize: '12px',
                  padding: '8px',
                  backgroundColor: cellBg,
                  color: cellText,
                  border: `1px solid ${borderColor}`,
                  textAlign: 'left',
                  maxWidth: '300px',
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap',
                }}
                title={row.model_unique}
              >
                {row.model_unique.slice(0, 50)}
              </td>
              {periods.map((period) => {
                const value = row[period];

                if (typeof value !== 'number' || isNaN(value)) {
                  return (
                    <td
                      key={period}
                      style={{
                        fontSize: '12px',
                        padding: '8px',
                        backgroundColor: cellBg,
                        color: cellText,
                        border: `1px solid ${borderColor}`,
                        textAlign: 'center',
                      }}
                    >
                      -
                    </td>
                  );
                }

                // Get column stats for this period
                const stats = columnStats.get(period);
                let bgColor = cellBg;

                if (stats && stats.max !== stats.min) {
                  // Use heatmap color (reversed for "higher is better" metrics)
                  bgColor = getHeatmapColor(value, stats.min, stats.max, !lowerIsBetter);
                }

                return (
                  <td
                    key={period}
                    style={{
                      fontSize: '12px',
                      padding: '8px',
                      backgroundColor: bgColor,
                      color: bgColor === cellBg ? cellText : 'white',
                      border: `1px solid ${borderColor}`,
                      textAlign: 'center',
                    }}
                  >
                    {metricName === 'mda' ? formatMda(value) : value.toFixed(decimalPlaces)}
                  </td>
                );
              })}
              {/* TOTAL column */}
              <td
                style={{
                  fontSize: '12px',
                  padding: '8px',
                  backgroundColor: (() => {
                    const totalValue = row.TOTAL;
                    if (typeof totalValue !== 'number' || isNaN(totalValue)) {
                      return emptyTotalBg;
                    }

                    const stats = columnStats.get('TOTAL');
                    if (stats && stats.max !== stats.min) {
                      return getHeatmapColor(totalValue, stats.min, stats.max, !lowerIsBetter);
                    }

                    return emptyTotalBg;
                  })(),
                  color: (() => {
                    const totalValue = row.TOTAL;
                    if (typeof totalValue !== 'number' || isNaN(totalValue)) {
                      return cellText;
                    }

                    const stats = columnStats.get('TOTAL');
                    if (stats && stats.max !== stats.min) {
                      return 'white';
                    }

                    return cellText;
                  })(),
                  border: `1px solid ${borderColor}`,
                  textAlign: 'center',
                  fontWeight: 'bold',
                }}
              >
                {typeof row.TOTAL === 'number' && !isNaN(row.TOTAL)
                  ? (metricName === 'mda' ? formatMda(row.TOTAL) : row.TOTAL.toFixed(decimalPlaces))
                  : '-'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
