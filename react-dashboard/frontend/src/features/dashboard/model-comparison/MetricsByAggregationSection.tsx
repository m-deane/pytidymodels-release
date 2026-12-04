/**
 * MetricsByAggregationSection - Table showing metrics broken down by time aggregation.
 * Includes CSV export functionality.
 */

import { useMemo, useCallback, useState } from 'react';
import { AlertCircle, Download, ArrowUp, ArrowDown, ArrowUpDown } from 'lucide-react';
import { Badge } from '../../../components/ui/Badge';
import { Button } from '../../../components/ui/Button';
import { getMetricColor, getPercentileColor, formatMetricValue } from './helpers';
import { readableTextOn } from '../../../utils/heatmapStyles';
import { exportToCSV } from '../../../utils/csvExport';
import type { ModelStats } from '../../../types/modelResults';

function AggregationSortIcon({
  col,
  sortKey,
  sortAsc,
}: {
  col: string;
  sortKey: string | null;
  sortAsc: boolean;
}) {
  if (sortKey === col) {
    return sortAsc
      ? <ArrowUp className="w-3 h-3 inline ml-0.5" />
      : <ArrowDown className="w-3 h-3 inline ml-0.5" />;
  }
  return <ArrowUpDown className="w-2.5 h-2.5 inline ml-0.5 opacity-30" />;
}

interface MetricsByAggregationSectionProps {
  /** Keyed by `model_id`, or `${model_id}::${group}` for a group's own series. */
  aggregatedData: Record<string, Record<string, number>>;
  modelStats: ModelStats[];
  metric: string;
  isDark: boolean;
}

/** Map full month names to their calendar order for sorting */
const MONTH_SORT_ORDER: Record<string, number> = {
  january: 1, february: 2, march: 3, april: 4, may: 5, june: 6,
  july: 7, august: 8, september: 9, october: 10, november: 11, december: 12,
};

/** Map abbreviated month names to their calendar order */
const MONTH_ABBR_SORT_ORDER: Record<string, number> = {
  jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6,
  jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12,
};

/** Map season names to calendar order */
const SEASON_SORT_ORDER: Record<string, number> = {
  winter: 1, spring: 2, summer: 3, fall: 4, autumn: 4,
};

/** Map split names to logical order */
const SPLIT_SORT_ORDER: Record<string, number> = {
  train: 1, test: 2, forecast: 3,
};

function smartPeriodSort(a: string, b: string): number {
  const aLower = a.toLowerCase();
  const bLower = b.toLowerCase();

  // Full month names
  if (MONTH_SORT_ORDER[aLower] !== undefined && MONTH_SORT_ORDER[bLower] !== undefined) {
    return MONTH_SORT_ORDER[aLower] - MONTH_SORT_ORDER[bLower];
  }

  // Abbreviated month names
  if (MONTH_ABBR_SORT_ORDER[aLower] !== undefined && MONTH_ABBR_SORT_ORDER[bLower] !== undefined) {
    return MONTH_ABBR_SORT_ORDER[aLower] - MONTH_ABBR_SORT_ORDER[bLower];
  }

  // Season names
  if (SEASON_SORT_ORDER[aLower] !== undefined && SEASON_SORT_ORDER[bLower] !== undefined) {
    return SEASON_SORT_ORDER[aLower] - SEASON_SORT_ORDER[bLower];
  }

  // Split names
  if (SPLIT_SORT_ORDER[aLower] !== undefined && SPLIT_SORT_ORDER[bLower] !== undefined) {
    return SPLIT_SORT_ORDER[aLower] - SPLIT_SORT_ORDER[bLower];
  }

  // Default: alphabetical
  return a.localeCompare(b);
}

// Header cells: narrow padding, with the sort control as a real button.
const HEAD_CELL = 'py-2 px-1.5 font-medium text-[var(--text-muted)]';
const SORT_BUTTON =
  'inline-flex items-center whitespace-nowrap font-medium cursor-pointer select-none hover:text-[var(--text-primary)] transition-colors';

export function MetricsByAggregationSection({ aggregatedData, modelStats, metric, isDark }: MetricsByAggregationSectionProps) {
  const { periods, rows, columnValues, hasGroups } = useMemo(() => {
    const allPeriods = new Set<string>();
    Object.values(aggregatedData).forEach((periodData) => {
      Object.keys(periodData).forEach((p) => allPeriods.add(p));
    });

    const sortedPeriods = [...allPeriods].sort(smartPeriodSort);

    const rows = Object.entries(aggregatedData).map(([key, periodData]) => {
      const sep = key.indexOf('::');
      const modelId = sep === -1 ? key : key.slice(0, sep);
      const group = sep === -1 ? undefined : key.slice(sep + 2);
      const stats =
        (group !== undefined
          ? modelStats.find((s) => s.model_id === modelId && s.group === group)
          : undefined) ?? modelStats.find((s) => s.model_id === modelId);
      const values = sortedPeriods.reduce((acc, period) => {
        acc[period] = periodData[period];
        return acc;
      }, {} as Record<string, number>);

      const validValues = Object.values(periodData).filter((v) => !isNaN(v));
      const total = validValues.length > 0
        ? validValues.reduce((a, b) => a + b, 0) / validValues.length
        : undefined;

      return {
        key,
        modelId,
        group: group ?? '',
        model: stats?.model || modelId,
        wflow: stats?.wflow_id || '',
        values,
        total,
      };
    });
    const hasGroups = rows.some((r) => r.group !== '');

    // H2: Build per-column value arrays for percentile coloring
    const columnValues: Record<string, number[]> = {};
    for (const period of sortedPeriods) {
      columnValues[period] = rows
        .map((r) => r.values[period])
        .filter((v): v is number => v !== undefined && !isNaN(v));
    }
    columnValues['__total__'] = rows
      .map((r) => r.total)
      .filter((v): v is number => v !== undefined && !isNaN(v));

    return { periods: sortedPeriods, rows, columnValues, hasGroups };
  }, [aggregatedData, modelStats]);

  // Column sorting
  const [sortKey, setSortKey] = useState<string | null>(null);
  const [sortAsc, setSortAsc] = useState(true);

  const handleSort = useCallback((key: string) => {
    setSortKey((prev) => {
      if (prev === key) {
        setSortAsc((a) => !a);
        return key;
      }
      setSortAsc(true);
      return key;
    });
  }, []);

  const sortedRows = useMemo(() => {
    if (!sortKey || rows.length === 0) return rows;
    return [...rows].sort((a, b) => {
      if (sortKey === 'model') {
        const cmp = a.model.localeCompare(b.model);
        return sortAsc ? cmp : -cmp;
      }
      if (sortKey === 'wflow') {
        const cmp = a.wflow.localeCompare(b.wflow);
        return sortAsc ? cmp : -cmp;
      }
      if (sortKey === 'group') {
        const cmp = a.group.localeCompare(b.group);
        return sortAsc ? cmp : -cmp;
      }
      if (sortKey === '__total__') {
        const av = a.total ?? (sortAsc ? Infinity : -Infinity);
        const bv = b.total ?? (sortAsc ? Infinity : -Infinity);
        return sortAsc ? av - bv : bv - av;
      }
      // Period column
      const av = a.values[sortKey] ?? (sortAsc ? Infinity : -Infinity);
      const bv = b.values[sortKey] ?? (sortAsc ? Infinity : -Infinity);
      return sortAsc ? av - bv : bv - av;
    });
  }, [rows, sortKey, sortAsc]);

  const handleExportCSV = useCallback(() => {
    if (rows.length === 0) return;

    const exportData = rows.map((row) => {
      const rowData: Record<string, unknown> = {
        Model: row.model,
        Workflow: row.wflow,
        ...(hasGroups ? { Group: row.group } : {}),
      };
      for (const period of periods) {
        rowData[period] = row.values[period] !== undefined ? row.values[period].toFixed(4) : '';
      }
      rowData['Average'] = row.total !== undefined ? row.total.toFixed(4) : '';
      return rowData;
    });

    const timestamp = new Date().toISOString().split('T')[0];
    exportToCSV(exportData, `metrics_by_aggregation_${metric}_${timestamp}`);
  }, [rows, periods, metric, hasGroups]);

  if (rows.length === 0) {
    return (
      <div className="flex items-center justify-center h-32 text-[var(--text-muted)]">
        <AlertCircle className="w-5 h-5 mr-2" />
        No aggregation data available
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <div className="flex justify-end">
        <Button variant="ghost" size="sm" onClick={handleExportCSV} aria-label="Export aggregation metrics to CSV" title="Export to CSV">
          <Download className="w-4 h-4 mr-1" />
          Export CSV
        </Button>
      </div>
      {/* Same phone pattern as Summary Statistics and the leaderboard: below
          768px, and on any portrait touch screen, each row is a card whose
          period values wrap, so nothing scrolls sideways. The table stays
          mounted for wider screens. */}
      <style>{`
        @media (pointer: coarse) and (orientation: portrait) {
          .rank-cards { display: block !important; }
          .rank-table { display: none !important; }
        }
      `}</style>
      <ul className="rank-cards space-y-2" aria-label="Metrics by aggregation" data-testid="aggregation-cards">
        {sortedRows.map((row, rowIdx) => (
          <li key={`${row.key}-${rowIdx}`} className="min-w-0 rounded-lg border border-[var(--border-primary)] p-2">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 [overflow-wrap:anywhere]">
              <Badge variant="outline" size="sm">{row.model}</Badge>
              {hasGroups && <span className="text-xs font-medium text-[var(--text-primary)]">{row.group}</span>}
            </div>
            {row.wflow && (
              <div className="mt-0.5 font-mono text-xs text-[var(--text-muted)] [overflow-wrap:anywhere]">{row.wflow}</div>
            )}
            <div className="mt-1.5 flex flex-wrap gap-1">
              {[...periods.map((period) => ({ label: period, value: row.values[period], column: period })),
                { label: 'TOTAL', value: row.total, column: '__total__' }].map(({ label, value, column }) => {
                const fill = getPercentileColor(value, metric, columnValues[column] || []);
                return (
                  <span
                    key={column}
                    className={`inline-flex items-baseline gap-1 rounded px-1.5 py-0.5 text-xs tabular-nums ${
                      column === '__total__' ? 'font-bold' : 'font-medium'
                    } ${fill ? '' : 'text-[var(--text-primary)]'}`}
                    style={fill ? { backgroundColor: fill, color: readableTextOn(fill) } : undefined}
                  >
                    <span className="font-normal">{label}</span>
                    {formatMetricValue(value, metric)}
                  </span>
                );
              })}
            </div>
          </li>
        ))}
      </ul>
      {/* The model and its workflow share the first cell, and cells are kept
          narrow, so twelve periods and the total fit a desktop card without
          scrolling sideways. With more columns than fit, that first cell stays
          pinned while the rest scroll under it. */}
      <div className="rank-table overflow-x-auto" data-testid="aggregation-table-scroll">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-[var(--border-primary)]">
              <th className={`${HEAD_CELL} text-left sticky left-0 z-[1] bg-[var(--bg-primary)]`}>
                <div className="flex flex-col items-start">
                  <button type="button" className={SORT_BUTTON} onClick={() => handleSort('model')}>
                    Model <AggregationSortIcon col="model" sortKey={sortKey} sortAsc={sortAsc} />
                  </button>
                  <button type="button" className={`${SORT_BUTTON} text-xs`} onClick={() => handleSort('wflow')}>
                    Workflow <AggregationSortIcon col="wflow" sortKey={sortKey} sortAsc={sortAsc} />
                  </button>
                </div>
              </th>
              {hasGroups && (
                <th className={`${HEAD_CELL} text-left`}>
                  <button type="button" className={SORT_BUTTON} onClick={() => handleSort('group')}>
                    Group <AggregationSortIcon col="group" sortKey={sortKey} sortAsc={sortAsc} />
                  </button>
                </th>
              )}
              {periods.map((period) => (
                <th key={period} className={`${HEAD_CELL} text-right whitespace-nowrap`}>
                  <button type="button" className={SORT_BUTTON} onClick={() => handleSort(period)}>
                    {period} <AggregationSortIcon col={period} sortKey={sortKey} sortAsc={sortAsc} />
                  </button>
                </th>
              ))}
              <th className={`${HEAD_CELL} text-right bg-[var(--bg-tertiary)]`}>
                <button type="button" className={SORT_BUTTON} onClick={() => handleSort('__total__')}>
                  TOTAL <AggregationSortIcon col="__total__" sortKey={sortKey} sortAsc={sortAsc} />
                </button>
              </th>
            </tr>
          </thead>
          <tbody>
            {sortedRows.map((row, rowIdx) => (
              <tr key={`${row.key}-${rowIdx}`} className="group border-b border-[var(--border-primary)] hover:bg-[var(--bg-tertiary)]">
                <td className="py-2 px-2 sticky left-0 z-[1] bg-[var(--bg-primary)] group-hover:bg-[var(--bg-tertiary)]">
                  <Badge variant="outline" size="sm">{row.model}</Badge>
                  {row.wflow && (
                    <span className="mt-0.5 block font-mono text-xs text-[var(--text-muted)] whitespace-nowrap">
                      {row.wflow}
                    </span>
                  )}
                </td>
                {hasGroups && (
                  <td className="py-2 px-2 text-[var(--text-primary)] whitespace-nowrap">{row.group}</td>
                )}
                {periods.map((period) => {
                  const pColor = getPercentileColor(row.values[period], metric, columnValues[period] || []);
                  return (
                    <td key={period} className="py-2 px-1.5 text-right whitespace-nowrap">
                      {pColor ? (
                        <span
                          className="inline-block px-1.5 py-0.5 rounded text-xs font-medium tabular-nums"
                          style={{ backgroundColor: pColor, color: readableTextOn(pColor) }}
                        >
                          {formatMetricValue(row.values[period], metric)}
                        </span>
                      ) : (
                        <span style={{ color: getMetricColor(row.values[period], metric, isDark) }}>
                          {formatMetricValue(row.values[period], metric)}
                        </span>
                      )}
                    </td>
                  );
                })}
                <td className="py-2 px-1.5 text-right font-semibold whitespace-nowrap bg-[var(--bg-tertiary)]">
                  {(() => {
                    const tColor = getPercentileColor(row.total, metric, columnValues['__total__'] || []);
                    return tColor ? (
                      <span
                        className="inline-block px-1.5 py-0.5 rounded text-xs font-bold tabular-nums"
                        style={{ backgroundColor: tColor, color: readableTextOn(tColor) }}
                      >
                        {formatMetricValue(row.total, metric)}
                      </span>
                    ) : (
                      <span style={{ color: getMetricColor(row.total, metric, isDark) }}>
                        {formatMetricValue(row.total, metric)}
                      </span>
                    );
                  })()}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
