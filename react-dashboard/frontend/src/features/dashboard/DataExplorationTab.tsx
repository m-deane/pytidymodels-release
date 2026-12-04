/**
 * Data Exploration Tab - Explore dataset statistics and correlations
 * Features: Column stats, histograms, time series, correlation heatmap,
 *           time series decomposition, data quality dashboard, group outlier detection
 * Uses workflowStore for real uploaded data
 * Supports group-aware plotting for grouped/panel data
 */

import { useState, useMemo, useCallback, useEffect, useId } from 'react';
import { useReducedMotion } from '../../components/charts/useReducedMotion';
import { FileSearch, BarChart3, TrendingUp, Table2, AlertCircle, Database, AlertTriangle, Download, Users, Activity, ShieldCheck, Loader2, Maximize2, Minimize2, Eye, EyeOff } from 'lucide-react';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import { getPlotlySemanticColors, getPlotlyThemeTokens, usePlotlyThemeLayout } from '../../components/charts/plotlyTheme';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { Select } from '../../components/ui/Select';
import { MultiSelect } from '../../components/ui/MultiSelect';
import { DataTable, type Column } from '../../components/ui/DataTable';
import { Badge } from '../../components/ui/Badge';
import { CorrelationHeatmap } from '../../components/charts/FeatureCharts';
import { useThemeStore } from '../../store/themeStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { resolvedRoles } from '../../store/columnRoles';
import { useResultsStore } from '../../store/resultsStore';
import type { ParsedCSV, ParsedColumn } from '../../utils/csvParser';
import type { OutputRow } from '../../types/modelResults';
import {
  computeCorrelationMatrix,
  computeGroupExploration,
  isRealNum,
  toDateString,
  type CorrelationAggregation,
  CORR_SCOPE_MEAN,
  CORR_SCOPE_POOLED,
  correlationGroupScope,
  correlationScopeCaption,
  correlationScopeRows,
  correlationScopeValue,
  groupsInRows,
  pooledCorrelationWarning,
  resolveCorrelationScope,
  type GroupExplorationRow,
} from './explorationStats';
import { AutocorrelationCard } from './AutocorrelationCard';
import { Button } from '../../components/ui/Button';
import { exportToCSV } from '../../utils/csvExport';
import { API_BASE_URL, apiFetch, errorFromResponse, stringDetail } from '../../api/client';
import { appendAsOfParams, asOfIsActive, observationDateColumn } from '../../services/asOf';
import { variableReportPath } from '../../api/variableReport';
import { VariableReportActions } from './VariableReportActions';
import { useDashboardFilterStore } from '../../store/dashboardFilterStore';
import { EmptyState } from '../../components/common/EmptyState';
import { PAGE_LABELS } from '../../navigation/pageLabels';
import { toast } from '../../components/ui/toastStore';
import { useNavigationStore } from '../../store/navigationStore';
import { ChartTypeSelector, type ChartType } from '../../components/common/ChartTypeSelector';
import { DrillDownChart } from '../../components/charts/DrillDownChart';
import { TreemapChart } from '../../components/charts/TreemapChart';
import { StatisticalTestsPanel } from '../../components/charts/StatisticalTestsPanel';
import { BoxPlotChart } from '../../components/charts/BoxPlotChart';
import { ViolinPlotChart } from '../../components/charts/ViolinPlotChart';
import { QQPlotChart } from '../../components/charts/QQPlotChart';
import { AggregatedBarChart } from '../../components/charts/AggregatedBarChart';
import { DensityPlotChart } from '../../components/charts/DensityPlotChart';
import { StripPlotChart } from '../../components/charts/StripPlotChart';
import { PairPlotChart } from '../../components/charts/PairPlotChart';
import { ScatterExplorer, type ExplorerPanelSource } from '../../components/charts/ScatterExplorer';
import { columnSplit, datePartSplits, type ExplorerSplit } from '../../components/charts/scatterExplorerData';
import { asOfPanelsQuery } from './asOfPanelsRequest';
import { cellDay, cellNumber, cellTimestamp, minMax, withoutMissingCells } from '../../utils/cellValues';

/** Facet By value of the as-of panels the backend builds. */
const AS_OF_FACET = '__as_of__';
/** Most columns a pair plot shows at once. */
const PAIR_PLOT_MAX_COLUMNS = 5;

interface ColumnStatistics {
  column: string;
  dtype: string;
  non_null: number;
  missing: number;
  unique: number;
  mean: number | null;
  std: number | null;
  min: number | string | null;
  max: number | string | null;
}

interface DatasetInfo {
  total_rows: number;
  total_columns: number;
  missing_values: number;
  missing_percentage: number;
  date_range: { start: string; end: string };
  group_date_range?: { start: string; end: string } | null;
}

function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
    return window.matchMedia(query).matches;
  });
  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia(query);
    const onChange = () => setMatches(mq.matches);
    onChange();
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, [query]);
  return matches;
}

function useIpadPortrait(): boolean {
  return useMediaQuery('(orientation: portrait)');
}

/** A phone-width window: card headers wrap and chart legends move under the plot. */
const NARROW_SCREEN = '(max-width: 639px)';

/** Header row of a chart card: one line on a wide window, wrapping on a phone. */
const CHART_HEADER = 'max-[639px]:flex-wrap';
const CHART_HEADER_CONTROLS = 'flex min-w-0 items-center gap-2 max-[639px]:w-full max-[639px]:flex-wrap';

interface LegendEntry {
  label: string;
  color: string;
}

/** Name and colour of each trace, for a legend listed under a narrow chart. */
function legendEntries(traces: ReadonlyArray<object>): LegendEntry[] {
  return traces.flatMap((trace) => {
    const t = trace as { name?: string; marker?: { color?: unknown }; line?: { color?: unknown } };
    const color = t.line?.color ?? t.marker?.color;
    return t.name && typeof color === 'string' ? [{ label: t.name, color }] : [];
  });
}

function LegendList({ entries, testId }: { entries: LegendEntry[]; testId: string }) {
  return (
    <ul
      className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-[var(--text-secondary)]"
      aria-label="Legend"
      data-testid={testId}
    >
      {entries.map((entry) => (
        <li key={entry.label} className="flex items-center gap-1.5">
          <span aria-hidden="true" className="h-2 w-2 rounded-full" style={{ backgroundColor: entry.color }} />
          {entry.label}
        </li>
      ))}
    </ul>
  );
}

/** Resolved palette tokens plus the semantic warning colour; re-resolved when the palette changes. */
function useExplorationChartTokens() {
  const { themeKey } = usePlotlyThemeLayout();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  return useMemo(() => ({ ...getPlotlyThemeTokens(), warning: getPlotlySemanticColors().warning }), [themeKey]);
}

function stillChart<T extends object>(layout: T, reducedMotion: boolean): T {
  if (!reducedMotion) return layout;
  return { ...layout, transition: { duration: 0 } } as T;
}

// Distinct color palette for group lines
const GROUP_COLOR_FALLBACKS = [
  '#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6',
  '#ec4899', '#06b6d4', '#f97316', '#84cc16', '#6366f1',
  '#14b8a6', '#e11d48', '#a855f7', '#0ea5e9', '#d946ef',
  '#22c55e', '#eab308', '#64748b', '#fb923c', '#2dd4bf',
];

/**
 * H-P1-55: the first eight group colours are the palette's `--series-*` tokens
 * (so they follow light/dark); the remainder keep distinct fallback hexes
 * because the palette defines only eight series.
 */
function buildGroupColors(series: string[]): string[] {
  return [...series, ...GROUP_COLOR_FALLBACKS.slice(series.length)];
}

// Detect the group column from dataConfig or auto-detect from data
function detectGroupColumn(parsedData: ParsedCSV, configGroupColumn: string | null): string | null {
  // Prefer the explicitly configured group column
  if (configGroupColumn && parsedData.columns.includes(configGroupColumn)) {
    return configGroupColumn;
  }

  // Auto-detect: look for low-cardinality string/object columns (2-30 unique values).
  // When groupStats is available (computed over ALL rows), prefer its unique count over the
  // preview-only uniqueCount in columnInfo — this avoids missing groups when data is
  // sorted by group (country-blocked) and only one group fills the 100-row preview.
  const candidates = parsedData.columnInfo.filter(col => {
    if (['int64', 'float64', 'datetime64[ns]'].includes(col.dtype)) return false;
    const fullUniqueCount = parsedData.groupStats?.[col.name]?.length ?? col.uniqueCount;
    return fullUniqueCount >= 2 && fullUniqueCount <= 30;
  });

  // Prefer columns with common group-like names
  const groupNames = ['group', 'country', 'region', 'category', 'segment', 'type', 'class', 'cluster', 'site', 'location', 'id'];
  for (const name of groupNames) {
    const match = candidates.find(c => c.name.toLowerCase().includes(name));
    if (match) return match.name;
  }

  // Return the first candidate if any
  return candidates.length > 0 ? candidates[0].name : null;
}

// Get unique group values from data.
// When groupStats is available (computed over ALL rows during CSV parsing), use it as the
// source of truth so that group values are not limited to the 100-row preview window.
// Falls back to scanning parsedData.data for backwards compatibility.
/** Which rows a correlation card was computed from, and the pooled-panel warning when it applies. */
function CorrelationScopeNote({
  caption,
  warning,
  testId,
}: {
  caption: string | null;
  warning: string | null;
  testId: string;
}) {
  if (!caption && !warning) return null;
  return (
    <div className="mb-3 space-y-2">
      {caption && (
        <p data-testid={`${testId}-caption`} className="text-xs text-[var(--text-muted)]">
          {caption}
        </p>
      )}
      {warning && (
        <p
          role="status"
          data-testid={`${testId}-warning`}
          className="rounded-md border border-[var(--warning)] p-2 text-xs text-[var(--warning-text)]"
        >
          {warning}
        </p>
      )}
    </div>
  );
}

function getGroupValues(parsedData: ParsedCSV, groupColumn: string): string[] {
  if (parsedData.groupStats?.[groupColumn]) {
    return parsedData.groupStats[groupColumn].map(g => g.group).sort();
  }
  const values = new Set<string>();
  for (const row of parsedData.data) {
    const val = row[groupColumn];
    if (val !== null && val !== undefined && val !== '') {
      values.add(String(val));
    }
  }
  return Array.from(values).sort();
}

// Filter data rows by selected groups
// @ts-expect-error -- kept for future use
function _filterDataByGroups(
  data: Record<string, unknown>[],
  groupColumn: string | null,
  selectedGroups: string[]
): Record<string, unknown>[] {
  if (!groupColumn || selectedGroups.length === 0) return data;
  return data.filter(row => {
    const val = row[groupColumn];
    return val !== null && val !== undefined && selectedGroups.includes(String(val));
  });
}

// Compute statistics from ParsedCSV (operates on filtered data)
function computeColumnStats(parsedData: ParsedCSV, filteredData?: Record<string, unknown>[]): ColumnStatistics[] {
  const data = filteredData || parsedData.data;
  return parsedData.columnInfo.map((col: ParsedColumn) => {
    const values = data.map(row => row[col.name]);
    const nonNull = values.filter(v => v !== null && v !== undefined && v !== '');
    const missing = values.length - nonNull.length;

    let mean: number | null = null;
    let std: number | null = null;
    let min: number | string | null = null;
    let max: number | string | null = null;

    if (['int64', 'float64'].includes(col.dtype)) {
      const nums = nonNull.map(cellNumber).filter(n => !isNaN(n));
      const range = minMax(nums);
      if (range) {
        mean = nums.reduce((a, b) => a + b, 0) / nums.length;
        std = Math.sqrt(nums.reduce((sum, n) => sum + Math.pow(n - mean!, 2), 0) / nums.length);
        min = range.min;
        max = range.max;
      }
    } else if (col.dtype === 'datetime64[ns]') {
      // Days as stored, so the range is the same in every time zone.
      for (const value of nonNull) {
        const day = cellDay(value);
        if (!day) continue;
        if (min === null || day < min) min = day;
        if (max === null || day > max) max = day;
      }
    } else {
      // String column
      const strs = nonNull.map(v => String(v));
      if (strs.length > 0) {
        strs.sort();
        min = strs[0];
        max = strs[strs.length - 1];
      }
    }

    const uniqueVals = new Set(nonNull.map(v => String(v)));

    return {
      column: col.name,
      dtype: col.dtype,
      non_null: nonNull.length,
      missing,
      unique: uniqueVals.size,
      mean,
      std,
      min,
      max,
    };
  });
}

// Compute dataset info
// Uses pre-computed dateRanges/groupStats from the full CSV (not just the preview rows)
function computeDatasetInfo(
  parsedData: ParsedCSV,
  dateColumn: string | null,
  filteredData?: Record<string, unknown>[],
  groupColumn?: string | null,
  selectedGroups?: string[],
): DatasetInfo {
  const data = filteredData || parsedData.data;
  let dateRange = { start: '-', end: '-' };

  if (dateColumn) {
    // Use pre-computed dateRanges from full dataset if available
    if (parsedData.dateRanges && parsedData.dateRanges[dateColumn]) {
      const dr = parsedData.dateRanges[dateColumn];
      dateRange = { start: dr.minDate, end: dr.maxDate };
    } else {
      // Fallback: compute from preview rows
      const fullData = parsedData.data;
      const days = fullData
        .map(row => cellDay(row[dateColumn]))
        .filter((day): day is string => day !== null)
        .sort();

      if (days.length > 0) {
        dateRange = { start: days[0], end: days[days.length - 1] };
      }
    }
  }

  // Compute group-specific date range from groupStats when filtering
  let groupDateRange: { start: string; end: string } | null = null;
  if (groupColumn && selectedGroups && selectedGroups.length > 0 && parsedData.groupStats) {
    const gStats = parsedData.groupStats[groupColumn];
    if (gStats) {
      const matchingGroups = gStats.filter(g => selectedGroups.includes(g.group));
      const minDates = matchingGroups.map(g => g.minDate).filter(Boolean) as string[];
      const maxDates = matchingGroups.map(g => g.maxDate).filter(Boolean) as string[];
      if (minDates.length > 0 && maxDates.length > 0) {
        minDates.sort();
        maxDates.sort();
        groupDateRange = { start: minDates[0], end: maxDates[maxDates.length - 1] };
      }
    }
  }

  // Use per-group row counts from full dataset groupStats when filtering
  let totalRows = data.length;
  if (groupColumn && selectedGroups && selectedGroups.length > 0 && parsedData.groupStats) {
    const gStats = parsedData.groupStats[groupColumn];
    if (gStats) {
      totalRows = gStats
        .filter(g => selectedGroups.includes(g.group))
        .reduce((sum, g) => sum + g.count, 0);
    }
  }

  // For filtered data, compute missing from the filtered rows (preview-based, approximate)
  let totalMissing = 0;
  for (const col of parsedData.columnInfo) {
    const missingCount = data.filter(row => {
      const val = row[col.name];
      return val === null || val === undefined || val === '';
    }).length;
    totalMissing += missingCount;
  }
  // Scale missing estimate to full row count if we have more rows than preview
  if (totalRows > data.length && data.length > 0) {
    const missingRate = totalMissing / (data.length * parsedData.columns.length);
    totalMissing = Math.round(missingRate * totalRows * parsedData.columns.length);
  }
  const totalCells = totalRows * parsedData.columns.length;

  return {
    total_rows: totalRows,
    total_columns: parsedData.columns.length,
    missing_values: totalMissing,
    missing_percentage: totalCells > 0 ? Math.round((totalMissing / totalCells) * 100 * 10) / 10 : 0,
    date_range: dateRange,
    group_date_range: groupDateRange,
  };
}


// ============================================
// Decomposition types (Task 2)
// ============================================

interface DecompositionResult {
  dates: string[];
  observed: number[];
  trend: number[];
  seasonal: number[];
  residual: number[];
  period: number;
}

// ============================================
// Data Quality types (Task 3)
// ============================================

interface DataQualityColumn {
  column: string;
  dtype: string;
  missing_pct: number;
  outlier_count: number;
  severity: 'ok' | 'warning' | 'critical';
}

interface DataQualityResult {
  overall_score: number;
  columns: DataQualityColumn[];
  suggested_steps: Array<{ step: string; reason: string }>;
}


interface GroupedResultsExplorationProps {
  outputs: OutputRow[];
  isDark: boolean;
  showModeBar: boolean;
  onToggleModeBar: () => void;
}

/**
 * Real grouped/nested data exploration rendered from persisted fit outputs.
 * Shows a sortable per-group statistics table and a per-group actuals-vs-fitted
 * time-series overlay for a selected group.
 */
function GroupedResultsExploration({
  outputs,
  isDark: _isDark,
  showModeBar,
  onToggleModeBar,
}: GroupedResultsExplorationProps) {
  const portrait = useIpadPortrait();
  const reducedMotion = useReducedMotion();
  const chartTokens = useExplorationChartTokens();
  const groupColors = useMemo(() => buildGroupColors(chartTokens.colorway), [chartTokens]);
  const groupStats = useMemo(() => computeGroupExploration(outputs), [outputs]);

  const [selectedGroup, setSelectedGroup] = useState<string>(
    () => groupStats[0]?.group ?? ''
  );

  if (groupStats.length > 0 && !groupStats.some((g) => g.group === selectedGroup)) {
    setSelectedGroup(groupStats[0].group);
  }

  const fmt = (v: number | null): string =>
    v == null ? '-' : v.toLocaleString(undefined, { maximumFractionDigits: 3 });

  const columns: Column<GroupExplorationRow>[] = useMemo(
    () => [
      { key: 'group', header: 'Group', sortable: true },
      { key: 'n_obs', header: 'Obs', align: 'right', sortable: true },
      { key: 'n_train', header: 'Train', align: 'right', sortable: true },
      { key: 'n_test', header: 'Test', align: 'right', sortable: true },
      {
        key: 'mean_actual',
        header: 'Mean',
        align: 'right',
        sortable: true,
        render: (v) => fmt(v as number | null),
      },
      {
        key: 'std_actual',
        header: 'Std',
        align: 'right',
        sortable: true,
        render: (v) => fmt(v as number | null),
      },
      {
        key: 'min_actual',
        header: 'Min',
        align: 'right',
        sortable: true,
        render: (v) => fmt(v as number | null),
      },
      {
        key: 'max_actual',
        header: 'Max',
        align: 'right',
        sortable: true,
        render: (v) => fmt(v as number | null),
      },
      {
        key: 'rmse',
        header: 'RMSE',
        align: 'right',
        sortable: true,
        render: (v) => fmt(v as number | null),
      },
      {
        key: 'mae',
        header: 'MAE',
        align: 'right',
        sortable: true,
        render: (v) => fmt(v as number | null),
      },
      {
        key: 'date_start',
        header: 'From',
        render: (v) => (v as string | null) ?? '-',
      },
      {
        key: 'date_end',
        header: 'To',
        render: (v) => (v as string | null) ?? '-',
      },
    ],
    []
  );

  // Per-group actuals vs fitted overlay for the selected group (real values).
  const seriesGroupId = useId();
  const selectedRows = useMemo(
    () =>
      outputs
        .filter((r) => (r.group != null ? String(r.group) : '(ungrouped)') === selectedGroup)
        .slice()
        .sort((a, b) => {
          const da = toDateString(a.date) ?? '';
          const db = toDateString(b.date) ?? '';
          return da.localeCompare(db);
        }),
    [outputs, selectedGroup]
  );

  const xValues = useMemo(
    () => selectedRows.map((r, i) => toDateString(r.date) ?? String(i)),
    [selectedRows]
  );

  const plotData = useMemo(() => {
    const actualY = selectedRows.map((r) => (isRealNum(r.actuals) ? r.actuals : null));
    const fittedY = selectedRows.map((r) => (isRealNum(r.fitted) ? r.fitted : null));
    return [
      {
        x: xValues,
        y: actualY,
        type: 'scatter' as const,
        mode: 'lines+markers' as const,
        name: 'Actual',
        line: { color: groupColors[0], width: 2 },
        marker: { size: 4 },
        connectgaps: false,
      },
      {
        x: xValues,
        y: fittedY,
        type: 'scatter' as const,
        mode: 'lines' as const,
        name: 'Fitted / Forecast',
        line: { color: groupColors[2], width: 2, dash: 'dot' as const },
        connectgaps: false,
      },
    ];
  }, [selectedRows, xValues, groupColors]);

  const totalGroups = groupStats.length;
  const totalObs = outputs.length;

  return (
    <div className="ipad-portrait-stack space-y-6">
      {/* Source indicator */}
      <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--info)_10%,transparent)] border border-[color-mix(in_srgb,var(--info)_30%,transparent)]">
        <Users className="w-4 h-4 text-[var(--info)]" />
        <span className="text-sm text-[var(--info-text)] font-medium">
          Exploring grouped model results
        </span>
        <Badge variant="info" size="sm">{totalGroups} groups</Badge>
        <Badge variant="outline" size="sm">{totalObs.toLocaleString()} observations</Badge>
        <div className="ml-auto">
          <button
            onClick={onToggleModeBar}
            className={`shell-hit flex items-center gap-1 rounded px-2 py-1 text-xs transition-colors ${
              showModeBar
                ? 'bg-[color-mix(in_srgb,var(--info)_20%,transparent)] text-[var(--info-text)]'
                : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
            }`}
            title={showModeBar ? 'Hide chart toolbar' : 'Show chart toolbar'}
          >
            {showModeBar ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
            Toolbar
          </button>
        </div>
      </div>

      <div className="flex items-start gap-2 px-3 py-2 rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-primary)]">
        <AlertCircle className="w-4 h-4 text-[var(--text-muted)] shrink-0 mt-0.5" />
        <p className="text-xs text-[var(--text-muted)]">
          The raw uploaded dataset is not loaded, so this view summarises the persisted
          per-group fit outputs (actuals, fitted, residuals). Statistics are computed from
          real observations; groups without ground-truth actuals show <span className="font-mono">-</span>.
          Upload the original file on the Data page for full column-level exploration.
        </p>
      </div>

      {/* Per-group statistics table */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <Table2 className="w-4 h-4 text-[var(--text-muted)]" />
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Per-Group Summary Statistics
            </h3>
          </div>
        </CardHeader>
        <CardContent>
          {groupStats.length > 0 ? (
            <>
              <DataTable
                data={groupStats}
                columns={columns}
                keyField="group"
              />
              <div className="mt-3 flex justify-end">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() =>
                    exportToCSV(
                      groupStats as unknown as Record<string, unknown>[],
                      'group_summary_statistics.csv'
                    )
                  }
                >
                  <Download className="w-4 h-4 mr-1" />
                  Export CSV
                </Button>
              </div>
            </>
          ) : (
            <p className="text-sm text-[var(--text-muted)]">No grouped observations found.</p>
          )}
        </CardContent>
      </Card>

      {/* Per-group actuals vs fitted */}
      {groupStats.length > 0 && (
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between gap-3 flex-wrap">
              <div className="flex items-center gap-2">
                <Activity className="w-4 h-4 text-[var(--text-muted)]" />
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  Actual vs Fitted by Group
                </h3>
              </div>
              <div className="flex items-center gap-2">
                <label
                  htmlFor={seriesGroupId}
                  className="text-xs font-medium text-[var(--text-secondary)] whitespace-nowrap"
                >
                  Group:
                </label>
                <Select
                  id={seriesGroupId}
                  aria-label="Select group for actual vs fitted chart"
                  value={selectedGroup}
                  onChange={(value) => setSelectedGroup(value)}
                  options={groupStats.map((g) => ({ value: g.group, label: g.group }))}
                />
              </div>
            </div>
          </CardHeader>
          <CardContent>
            {selectedRows.length > 0 ? (
              <div className="ipad-landscape-bleed min-w-0">
              <Plot
                data={plotData}
                layout={stillChart({
                  autosize: true,
                  height: portrait ? 280 : 420,
                  margin: { l: 50, r: 20, t: 10, b: portrait ? 72 : 40 },
                  paper_bgcolor: 'transparent',
                  plot_bgcolor: 'transparent',
                  font: { color: chartTokens.textMuted, size: 11 },
                  xaxis: { gridcolor: chartTokens.grid },
                  yaxis: { gridcolor: chartTokens.grid },
                  showlegend: true,
                }, reducedMotion)}
                config={{ displayModeBar: showModeBar, responsive: true }}
                style={{ width: '100%' }}
                useResizeHandler
              />
              </div>
            ) : (
              <p className="text-sm text-[var(--text-muted)]">
                No observations for the selected group.
              </p>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}

// ============================================
// Main component
// ============================================

export function DataExplorationTab() {
  const { theme } = useThemeStore();
  const isDark = theme === 'dark';
  const portrait = useIpadPortrait();
  const narrow = useMediaQuery(NARROW_SCREEN);
  const reducedMotion = useReducedMotion();
  const chartTokens = useExplorationChartTokens();
  const groupColors = useMemo(() => buildGroupColors(chartTokens.colorway), [chartTokens]);

  // Get data from workflow store AND results store (for grouped data)
  const { files, dataConfig } = useWorkflowStore();
  const roles = resolvedRoles(dataConfig);
  const { getActiveResult } = useResultsStore();
  const selectedFile = files.find(f => f.id === dataConfig.selectedFileId);
  const parsedData = selectedFile?.parsedData || null;
  const vintageColumn = dataConfig.asOf?.vintageColumn ?? null;

  // Global dashboard filters - sync group filter
  const { groupFilter: globalGroupFilter, dateRange: _globalDateRange } = useDashboardFilterStore();

  // Also check for grouped data in results store
  const activeResult = getActiveResult();
  const hasGroupedData = activeResult && activeResult.outputs.length > 0;

  const [selectedColumn, setSelectedColumn] = useState<string>('');
  const [selectedGroups, setSelectedGroups] = useState<string[]>([]);
  const [reportLoading, setReportLoading] = useState(false);

  // Chart type selectors for distribution and time series charts
  const [histChartType, setHistChartType] = useState<ChartType>('bar');
  const [tsChartType, setTsChartType] = useState<ChartType>('line');
  const [tsYAxisType, setTsYAxisType] = useState<'linear' | 'log'>('linear');
  const [tsFaceted, setTsFaceted] = useState(false);

  // Correlation top-N filter
  const [corrTopN, setCorrTopN] = useState<string>('0');

  // Decomposition state (Task 2)
  const [decompDateCol, setDecompDateCol] = useState<string>('');
  const [decompValueCol, setDecompValueCol] = useState<string>('');
  const [decompPeriod, setDecompPeriod] = useState<string>('');
  const [decompModel, setDecompModel] = useState<'additive' | 'multiplicative'>('additive');
  const [decompResult, setDecompResult] = useState<DecompositionResult | null>(null);
  const [decompLoading, setDecompLoading] = useState(false);
  const [decompError, setDecompError] = useState<string | null>(null);
  const [decompGroupCol, setDecompGroupCol] = useState<string>('');
  const [decompGroupVal, setDecompGroupVal] = useState<string>('');

  // Data Quality state (Task 3)
  const [qualityResult, setQualityResult] = useState<DataQualityResult | null>(null);
  const [qualityLoading, setQualityLoading] = useState(false);
  const [qualityError, setQualityError] = useState<string | null>(null);
  const [qualityGroupVal, setQualityGroupVal] = useState<string>('');

  // Pair plot columns; null until the user picks, then the default applies.
  const [pairColumns, setPairColumns] = useState<string[] | null>(null);

  // As-of panels of the scatter explorer, fetched when Facet By asks for them.
  const [scatterFacet, setScatterFacet] = useState<string>('none');
  // The columns the explorer reads from panel rows (null: any column);
  // undefined until it reports them.
  const [scatterPanelColumns, setScatterPanelColumns] = useState<string[] | null | undefined>(undefined);
  const [asOfPanels, setAsOfPanels] = useState<{
    key: string;
    columns: string[] | null;
    panels: Array<{ title: string; rows: Record<string, unknown>[] }> | null;
    note: string | null;
    error: string | null;
  } | null>(null);

  // Distribution facet state
  const [distFacetColumn, setDistFacetColumn] = useState<string>('none');

  // Correlation method selector
  const [corrMethod, setCorrMethod] = useState<'pearson' | 'spearman' | 'kendall'>('pearson');
  // null = not chosen yet: a panel starts on its first group, never on the pooled stack.
  const [corrScopeChoice, setCorrScopeChoice] = useState<string | null>(null);

  // Plotly mode bar toggle
  const [showModeBar, setShowModeBar] = useState(false);

  // Q-Q plot column
  const [qqColumn, setQQColumn] = useState<string>('');

  // Aggregated bar chart state
  const [barCategoryCol, setBarCategoryCol] = useState<string>('');
  const [barValueCol, setBarValueCol] = useState<string>('');
  const [barAggregation, setBarAggregation] = useState<'mean' | 'sum' | 'count' | 'median'>('mean');

  // Expand/collapse for summary statistics table
  const [statsExpanded, setStatsExpanded] = useState(false);

  // Determine if using real data (either from uploaded files or from grouped results)
  const hasRealData = !!parsedData || hasGroupedData;

  // Detect group column and available groups
  const detectedGroupColumn = useMemo(() => {
    if (!parsedData) return null;
    return detectGroupColumn(parsedData, dataConfig.groupColumn);
  }, [parsedData, dataConfig.groupColumn]);

  const availableGroups = useMemo(() => {
    if (!parsedData || !detectedGroupColumn) return [];
    return getGroupValues(parsedData, detectedGroupColumn);
  }, [parsedData, detectedGroupColumn]);

  const hasGroups = availableGroups.length > 0;

  const downloadVariableReport = useCallback(async (format: 'html' | 'pdf' = 'html') => {
    if (!dataConfig.selectedFileId || !selectedColumn) return;
    setReportLoading(true);
    try {
      const path = variableReportPath(dataConfig.selectedFileId, {
        variable: selectedColumn,
        target: dataConfig.outcomeColumn,
        dateColumn: dataConfig.dateColumn,
        groupColumn: detectedGroupColumn,
        format,
      });
      const asOfParams = new URLSearchParams();
      appendAsOfParams(asOfParams, dataConfig.asOf, dataConfig.dateColumn, dataConfig.groupColumn);
      const asOfQuery = asOfParams.toString();
      const resp = await apiFetch(`${API_BASE_URL}${path}${asOfQuery ? `&${asOfQuery}` : ''}`);
      if (!resp.ok) {
        throw await errorFromResponse(resp, { fallback: 'The report could not be built.' });
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `${selectedColumn}-variable-report.${format === 'pdf' ? 'pdf' : 'html'}`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Variable report failed';
      toast.error('Variable report failed', message);
    } finally {
      setReportLoading(false);
    }
  }, [
    dataConfig.selectedFileId,
    dataConfig.outcomeColumn,
    dataConfig.dateColumn,
    dataConfig.asOf,
    dataConfig.groupColumn,
    selectedColumn,
    detectedGroupColumn,
  ]);

  // Merge local and global group filters
  const effectiveGroups = useMemo(() => {
    if (globalGroupFilter.length > 0 && selectedGroups.length > 0) {
      // Intersection: show only groups that match both local and global filters
      return selectedGroups.filter(g => globalGroupFilter.includes(g));
    }
    // If only one is set, use that; if neither, empty = "all"
    return globalGroupFilter.length > 0 ? globalGroupFilter : selectedGroups;
  }, [selectedGroups, globalGroupFilter]);

  // Every row of the file, fetched from the backend (the upload preview holds 100).
  const [backendFullData, setBackendFullData] = useState<Record<string, unknown>[] | null>(null);
  const [backendGroupLoading, setBackendGroupLoading] = useState(false);

  // Fetch full data from backend for charts (preview only has 100 rows).
  useEffect(() => {
    if (!selectedFile?.id) {
      setBackendFullData(null);
      return;
    }

    let cancelled = false;
    setBackendGroupLoading(true);

    (async () => {
      try {
        const params = new URLSearchParams();
        if (detectedGroupColumn && effectiveGroups.length > 0) {
          params.set('group_col', detectedGroupColumn);
          params.set('groups', effectiveGroups.join(','));
        }
        appendAsOfParams(params, dataConfig.asOf, dataConfig.dateColumn, dataConfig.groupColumn);
        const qs = params.toString();
        const url = `${API_BASE_URL}/data/explore/${selectedFile.id}${qs ? `?${qs}` : ''}`;
        const resp = await apiFetch(url);
        if (!cancelled && resp.ok) {
          const result = await resp.json();
          setBackendFullData(result.data || []);
        } else if (!cancelled) {
          console.warn('Explore endpoint returned', resp.status, '- is the backend restarted?');
          setBackendFullData(null);
        }
      } catch (err) {
        console.warn('Failed to fetch full data from /explore/:', err);
        if (!cancelled) setBackendFullData(null);
      } finally {
        if (!cancelled) setBackendGroupLoading(false);
      }
    })();

    return () => { cancelled = true; };
  }, [selectedFile?.id, detectedGroupColumn, effectiveGroups, dataConfig.asOf, dataConfig.dateColumn, dataConfig.groupColumn]);

  // The backend's rows when they have arrived, the preview until then. A
  // missing cell is removed from its row here, once, so every chart below
  // reads it as missing and none plots it as zero.
  const filteredData = useMemo(() => {
    if (!parsedData) return [];
    const numericColumns = parsedData.columnInfo
      .filter(c => ['int64', 'float64'].includes(c.dtype))
      .map(c => c.name);
    return withoutMissingCells(backendFullData ?? parsedData.data, numericColumns);
  }, [parsedData, backendFullData]);

  // Compute statistics from filtered data
  const columnStats = useMemo(() => {
    if (!parsedData) return [];
    return computeColumnStats(parsedData, filteredData);
  }, [parsedData, filteredData]);

  // Effective date/outcome columns: prefer workflowStore dataConfig, but fall back to
  // auto-detection from parsedData.columnInfo so that the Time Series panel and Date Range
  // KPI stay in sync with the Column Statistics table (which reads column metadata directly
  // from parsedData) when dataConfig isn't populated (e.g. after restoring from history).
  const effectiveDateColumn = useMemo(() => {
    if (roles.dateColumn) return roles.dateColumn;
    if (!parsedData) return null;
    // The first date column that is not the vintage (as-of) column.
    return observationDateColumn(parsedData.columnInfo, parsedData.dateRanges, vintageColumn);
  }, [roles.dateColumn, parsedData, vintageColumn]);

  const effectiveOutcomeColumn = useMemo(() => {
    if (roles.outcomeColumn) return roles.outcomeColumn;
    if (!parsedData) return null;
    // Fall back to the first numeric column (excludes the date column)
    const numericCol = parsedData.columnInfo.find(
      c => ['int64', 'float64'].includes(c.dtype) && c.name !== effectiveDateColumn,
    );
    return numericCol ? numericCol.name : null;
  }, [roles.outcomeColumn, parsedData, effectiveDateColumn]);

  const datasetInfo = useMemo(() => {
    if (!parsedData) return null;
    return computeDatasetInfo(parsedData, effectiveDateColumn, filteredData, detectedGroupColumn, effectiveGroups);
  }, [parsedData, effectiveDateColumn, filteredData, detectedGroupColumn, effectiveGroups]);

  // The groups in the rows on screen (the page's group filter has already been applied).
  const corrGroups = useMemo(
    () => groupsInRows(filteredData, detectedGroupColumn),
    [filteredData, detectedGroupColumn],
  );
  const corrScope = useMemo(
    () => resolveCorrelationScope(corrScopeChoice, corrGroups),
    [corrScopeChoice, corrGroups],
  );
  const corrScopeCaption = correlationScopeCaption(corrScope, detectedGroupColumn, corrGroups.length);
  const corrPooledWarning = pooledCorrelationWarning(corrScope, detectedGroupColumn, corrGroups.length);

  const correlationData = useMemo(() => {
    if (!parsedData) return [];
    const aggregation: CorrelationAggregation = corrScope.kind === 'mean_per_group' ? 'mean_per_group' : 'pooled';
    return computeCorrelationMatrix(
      parsedData,
      correlationScopeRows(filteredData, detectedGroupColumn, corrScope),
      corrMethod,
      aggregation,
      detectedGroupColumn,
    );
  }, [parsedData, filteredData, corrMethod, corrScope, detectedGroupColumn]);

  // Set initial selected column
  useMemo(() => {
    if (columnStats.length > 0 && !selectedColumn) {
      const numericCol = columnStats.find(c => ['int64', 'float64'].includes(c.dtype));
      if (numericCol) {
        setSelectedColumn(numericCol.column);
      }
    }
  }, [columnStats, selectedColumn]);

  // Get top correlations (excluding self-correlations)
  const topCorrelations = useMemo(() => {
    const filtered = correlationData.filter(c => c.var1 !== c.var2);
    const seen = new Set<string>();
    const unique = filtered.filter(c => {
      const key = [c.var1, c.var2].sort().join('-');
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
    return unique
      .sort((a, b) => Math.abs(b.correlation) - Math.abs(a.correlation))
      .slice(0, 6);
  }, [correlationData]);

  // Decomposition column options
  const dateColumnOptions = useMemo(() => {
    if (!parsedData) return [];
    return parsedData.columnInfo
      .filter((c) => c.dtype === 'datetime64[ns]' || c.dtype === 'object')
      .map((c) => ({ value: c.name, label: c.name }));
  }, [parsedData]);

  const numericColumnOptions = useMemo(() => {
    if (!parsedData) return [];
    return parsedData.columnInfo
      .filter((c) => ['int64', 'float64'].includes(c.dtype))
      .map((c) => ({ value: c.name, label: c.name }));
  }, [parsedData]);

  const autocorrelationColumns = useMemo(
    () => numericColumnOptions.map((option) => option.value),
    [numericColumnOptions],
  );

  const categoricalColumnOptions = useMemo(() => {
    if (!parsedData) return [];
    return parsedData.columnInfo
      .filter((c) => c.dtype === 'object' && c.uniqueCount >= 2 && c.uniqueCount <= 50)
      .map((c) => ({ value: c.name, label: c.name }));
  }, [parsedData]);

  // Group column options for decomposition: low-cardinality non-datetime columns (≤20 unique values)
  const decompGroupColOptions = useMemo(() => {
    if (!parsedData) return [];
    return parsedData.columnInfo
      .filter((c) => {
        if (c.dtype === 'datetime64[ns]') return false;
        if (['int64', 'float64'].includes(c.dtype) && c.uniqueCount > 20) return false;
        return c.uniqueCount >= 2 && c.uniqueCount <= 20;
      })
      .map((c) => ({ value: c.name, label: `${c.name} (${c.uniqueCount})` }));
  }, [parsedData]);

  // Unique values for the selected decomposition group column
  const decompGroupValOptions = useMemo(() => {
    if (!parsedData || !decompGroupCol) return [];
    return getGroupValues(parsedData, decompGroupCol).map((v) => ({ value: v, label: v }));
  }, [parsedData, decompGroupCol]);

  // Data Quality group column options: low-cardinality non-datetime columns (≤20 unique values)
  // Provides a finer filter than the global group detector so the quality dropdown stays concise.
  const qualityGroupColOptions = useMemo(() => {
    if (!parsedData) return [];
    return parsedData.columnInfo
      .filter((c) => {
        if (c.dtype === 'datetime64[ns]') return false;
        return c.uniqueCount >= 2 && c.uniqueCount <= 20;
      })
      .map((c) => ({ value: c.name, label: `${c.name} (${c.uniqueCount})` }));
  }, [parsedData]);

  // Derive which column is used for quality group filtering (prefer detected group col, else any qualifying col)
  const qualityGroupColumn = useMemo(() => {
    if (detectedGroupColumn) return detectedGroupColumn;
    if (qualityGroupColOptions.length > 0) return qualityGroupColOptions[0].value;
    return null;
  }, [detectedGroupColumn, qualityGroupColOptions]);

  // Available group values for the quality group filter dropdown
  const qualityGroupValues = useMemo(() => {
    if (!parsedData || !qualityGroupColumn) return [];
    return getGroupValues(parsedData, qualityGroupColumn).map((v) => ({ value: v, label: v }));
  }, [parsedData, qualityGroupColumn]);

  // Auto-set Q-Q and bar chart defaults
  useMemo(() => {
    if (numericColumnOptions.length > 0 && !qqColumn) {
      setQQColumn(roles.outcomeColumn || numericColumnOptions[0].value);
    }
    if (categoricalColumnOptions.length > 0 && !barCategoryCol) {
      setBarCategoryCol(categoricalColumnOptions[0].value);
    }
    if (numericColumnOptions.length > 0 && !barValueCol) {
      setBarValueCol(roles.outcomeColumn || numericColumnOptions[0].value);
    }
  }, [numericColumnOptions, categoricalColumnOptions, qqColumn, barCategoryCol, barValueCol, roles.outcomeColumn]);

  // Auto-set decomposition defaults from dataConfig
  useMemo(() => {
    if (roles.dateColumn && !decompDateCol) {
      setDecompDateCol(roles.dateColumn);
    }
    if (roles.outcomeColumn && !decompValueCol) {
      setDecompValueCol(roles.outcomeColumn);
    }
  }, [roles.dateColumn, roles.outcomeColumn, decompDateCol, decompValueCol]);

  // Pair plot: the outcome and the next three numeric columns until the user picks.
  const defaultPairColumns = useMemo(() => {
    const names = numericColumnOptions.map((o) => o.value);
    const first = effectiveOutcomeColumn && names.includes(effectiveOutcomeColumn) ? effectiveOutcomeColumn : names[0];
    return first ? [first, ...names.filter((name) => name !== first).slice(0, 3)] : [];
  }, [numericColumnOptions, effectiveOutcomeColumn]);
  const shownPairColumns = useMemo(
    () =>
      (pairColumns ?? defaultPairColumns)
        .filter((name) => numericColumnOptions.some((o) => o.value === name))
        .slice(0, PAIR_PLOT_MAX_COLUMNS),
    [pairColumns, defaultPairColumns, numericColumnOptions],
  );

  // Splits the scatter explorer offers under Color By and Facet By.
  const scatterSplits = useMemo((): ExplorerSplit[] => {
    if (!parsedData) return [];
    return [
      ...(roles.dateColumn ? datePartSplits(roles.dateColumn) : []),
      ...(hasGroups && detectedGroupColumn
        ? [columnSplit(detectedGroupColumn, `Group (${detectedGroupColumn})`, '__group__')]
        : []),
      ...parsedData.columnInfo
        .filter(c => c.dtype === 'object' || (c.uniqueCount >= 2 && c.uniqueCount <= 30))
        .filter(c => !['int64', 'float64', 'datetime64[ns]'].includes(c.dtype) || c.uniqueCount <= 15)
        .map(c => columnSplit(c.name)),
    ];
  }, [parsedData, roles.dateColumn, hasGroups, detectedGroupColumn]);

  // As-of panels: point-in-time snapshots on evenly spaced as-of dates, built by
  // the backend so vintage selection has one implementation. Each snapshot
  // can hold most of the file, so the request names the columns the explorer
  // plots and the panels are reloaded when that set changes.
  // The endpoint requires named columns; a colour split that may read any
  // column (null) or no X/Y choice (empty) loads no panels.
  const asOfPanelsQueryString =
    vintageColumn && effectiveDateColumn && scatterPanelColumns && scatterPanelColumns.length > 0
      ? asOfPanelsQuery({
          vintageColumn,
          dateColumn: effectiveDateColumn,
          selection: dataConfig.asOf?.selection ?? 'latest',
          groupColumn: dataConfig.groupColumn,
          asOfDate: dataConfig.asOf?.asOfDate,
          filterColumn: detectedGroupColumn,
          filterGroups: effectiveGroups,
          columns: scatterPanelColumns,
        })
      : '';
  const asOfPanelsKey =
    selectedFile?.id && asOfPanelsQueryString ? `${selectedFile.id}?${asOfPanelsQueryString}` : '';
  const numericColumnNames = useMemo(() => numericColumnOptions.map((o) => o.value), [numericColumnOptions]);

  useEffect(() => {
    if (scatterFacet !== AS_OF_FACET || !asOfPanelsKey || !selectedFile?.id || scatterPanelColumns === undefined) {
      return undefined;
    }
    let cancelled = false;
    const columns = scatterPanelColumns;
    apiFetch(`${API_BASE_URL}/data/explore/${selectedFile.id}/as-of-panels?${asOfPanelsQueryString}`)
      .then(async (resp) => {
        if (!resp.ok) {
          throw await errorFromResponse(resp, {
            fallback: 'As-of panels could not be loaded',
            format: stringDetail,
            statusTextAsDetail: false,
          });
        }
        const body = await resp.json().catch(() => ({}));
        return body as {
          as_of_dates_total: number;
          panels: Array<{ as_of_date: string; rows: number; data: Record<string, unknown>[] }>;
        };
      })
      .then((body) => {
        if (cancelled) return;
        const shown = body.panels.length;
        setAsOfPanels({
          key: asOfPanelsKey,
          columns,
          panels: body.panels.map((panel) => ({
            title: `As of ${panel.as_of_date}`,
            rows: withoutMissingCells(panel.data, numericColumnNames),
          })),
          note:
            shown < body.as_of_dates_total
              ? `${shown} of ${body.as_of_dates_total} as-of dates, evenly spaced. Each panel holds the rows known on its date.`
              : `All ${body.as_of_dates_total} as-of dates. Each panel holds the rows known on its date.`,
          error: null,
        });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setAsOfPanels({
          key: asOfPanelsKey,
          columns,
          panels: null,
          note: null,
          error: err instanceof Error ? err.message : 'As-of panels could not be loaded',
        });
      });
    return () => {
      cancelled = true;
    };
    // asOfPanelsKey carries every request input.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scatterFacet, asOfPanelsKey, numericColumnNames]);

  const asOfPanelSource = useMemo((): ExplorerPanelSource | null => {
    if (!asOfPanelsKey || !vintageColumn) return null;
    const ready = asOfPanels?.key === asOfPanelsKey ? asOfPanels : null;
    return {
      value: AS_OF_FACET,
      label: `As-of date (${vintageColumn})`,
      panels: ready?.panels ?? null,
      note: ready?.note ?? null,
      error: ready?.error ?? null,
      columns: ready?.columns ?? null,
    };
  }, [asOfPanelsKey, vintageColumn, asOfPanels]);

  // Decomposition handler (Task 2) - supports per-group decomposition
  const decomposeDate = decompDateCol || roles.dateColumn || '';
  const decomposeValue = decompValueCol || roles.outcomeColumn || '';

  const handleDecompose = useCallback(async () => {
    if (!decomposeDate || !decomposeValue || !dataConfig.selectedFileId) return;

    setDecompLoading(true);
    setDecompError(null);
    setDecompResult(null);

    try {
      const body: Record<string, unknown> = {
        file_id: dataConfig.selectedFileId,
        date_col: decomposeDate,
        value_col: decomposeValue,
        model: decompModel,
      };
      if (decompPeriod && parseInt(decompPeriod) >= 2) {
        body.period = parseInt(decompPeriod);
      }
      // Pass group filtering to backend using the explicitly selected group column
      if (decompGroupCol && decompGroupVal) {
        body.group_col = decompGroupCol;
        body.group_val = decompGroupVal;
      }

      const resp = await apiFetch(`${API_BASE_URL}/data/decompose`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });

      if (!resp.ok) {
        throw await errorFromResponse(resp, { fallback: `Decomposition failed (${resp.status})` });
      }

      const data = await resp.json();
      setDecompResult(data);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Decomposition failed';
      setDecompError(msg);
      toast.error('Decomposition Failed', msg);
    } finally {
      setDecompLoading(false);
    }
  }, [decomposeDate, decomposeValue, decompPeriod, decompModel, dataConfig.selectedFileId, decompGroupCol, decompGroupVal]);

  // Data Quality handler (Task 3) - supports per-group quality
  const handleAnalyseQuality = useCallback(async () => {
    if (!dataConfig.selectedFileId) return;

    setQualityLoading(true);
    setQualityError(null);
    setQualityResult(null);

    try {
      const body: Record<string, unknown> = {
        file_id: dataConfig.selectedFileId,
      };
      if (roles.dateColumn) {
        body.date_col = roles.dateColumn;
      }
      // Pass group filtering to backend using the quality-specific group column
      if (qualityGroupColumn && qualityGroupVal) {
        body.group_col = qualityGroupColumn;
        body.group_val = qualityGroupVal;
      }

      const resp = await apiFetch(`${API_BASE_URL}/data/quality`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });

      if (!resp.ok) {
        throw await errorFromResponse(resp, { fallback: `Quality analysis failed (${resp.status})` });
      }

      const data = await resp.json();
      setQualityResult(data);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Quality analysis failed';
      setQualityError(msg);
      toast.error('Quality Analysis Failed', msg);
    } finally {
      setQualityLoading(false);
    }
  }, [dataConfig.selectedFileId, roles.dateColumn, qualityGroupColumn, qualityGroupVal]);

  // Handle adding suggested recipe step (Task 3)
  const handleAddSuggestedStep = useCallback((stepName: string) => {
    const { recipes, addStepToRecipe } = useWorkflowStore.getState();
    if (recipes.length === 0) return;
    const activeRecipe = recipes[0];
    addStepToRecipe(activeRecipe.id, {
      id: `step-quality-${Date.now()}`,
      type: stepName,
      name: stepName.replace('step_', '').replace(/_/g, ' '),
      category: 'Data Quality',
      columns: 'all_predictors',
      params: {},
      enabled: true,
    });
  }, []);

  // Chart colors
  // H-P1-55: Plotly cannot read CSS variables, so these are the resolved palette tokens.
  const colors = {
    background: chartTokens.plot,
    paper: chartTokens.paper,
    text: chartTokens.text,
    grid: chartTokens.grid,
    bar: chartTokens.colorway[1] ?? '#10b981',
    line: chartTokens.colorway[0] ?? '#3b82f6',
  };

  // Determine which groups to plot (for multi-group overlay)
  const groupsToPlot = useMemo(() => {
    if (!hasGroups) return [];
    return selectedGroups.length > 0 ? selectedGroups : availableGroups;
  }, [hasGroups, selectedGroups, availableGroups]);

  // Generate distribution data for selected column (group-aware, respects chart type)
  const histogramTraces = useMemo(() => {
    if (!parsedData || !selectedColumn) return [];

    const colInfo = parsedData.columnInfo.find(c => c.name === selectedColumn);
    if (!colInfo || !['int64', 'float64'].includes(colInfo.dtype)) return [];

    // Helper to build a single trace based on chart type
    const buildTrace = (values: number[], color: string, name: string) => {
      if (histChartType === 'line' || histChartType === 'area') {
        // KDE-like: build a sorted value array for a line/area chart
        const sorted = [...values].sort((a, b) => a - b);
        const nBins = 30;
        const min = sorted[0];
        const max = sorted[sorted.length - 1];
        const binWidth = (max - min) / nBins || 1;
        const bins: number[] = [];
        const counts: number[] = [];
        for (let i = 0; i < nBins; i++) {
          const binStart = min + i * binWidth;
          const binEnd = binStart + binWidth;
          bins.push(binStart + binWidth / 2);
          counts.push(values.filter(v => v >= binStart && (i === nBins - 1 ? v <= binEnd : v < binEnd)).length);
        }
        return {
          x: bins,
          y: counts,
          type: 'scatter' as const,
          mode: 'lines' as const,
          line: { color, width: 2 },
          fill: histChartType === 'area' ? 'tozeroy' as const : undefined,
          fillcolor: histChartType === 'area' ? color + '33' : undefined,
          name,
        };
      }
      // Default: histogram (bar)
      return {
        x: values,
        type: 'histogram' as const,
        nbinsx: 30,
        marker: { color, opacity: 0.7 },
        name,
      };
    };

    // If we have groups and a group column, create per-group traces
    if (hasGroups && detectedGroupColumn && groupsToPlot.length > 0) {
      return groupsToPlot.map((group, idx) => {
        const groupData = filteredData
          .filter(row => String(row[detectedGroupColumn]) === group)
          .map(row => cellNumber(row[selectedColumn]))
          .filter(n => !isNaN(n));
        return buildTrace(groupData, groupColors[idx % groupColors.length], group);
      });
    }

    // No groups: single trace from filtered data
    const data = filteredData
      .map(row => cellNumber(row[selectedColumn]))
      .filter(n => !isNaN(n));

    return [buildTrace(data, colors.bar, selectedColumn)];
  }, [parsedData, selectedColumn, hasGroups, detectedGroupColumn, groupsToPlot, filteredData, colors.bar, histChartType, groupColors]);

  // Generate time series data (group-aware, respects chart type)
  const timeSeriesTraces = useMemo(() => {
    if (!parsedData || !effectiveDateColumn || !effectiveOutcomeColumn) return [];

    // Helper to build trace respecting tsChartType
    const buildTsTrace = (xVals: string[], yVals: number[], color: string, name: string) => {
      if (tsChartType === 'bar') {
        return {
          x: xVals,
          y: yVals,
          type: 'bar' as const,
          marker: { color, opacity: 0.7 },
          name,
        };
      }
      if (tsChartType === 'scatter') {
        return {
          x: xVals,
          y: yVals,
          type: 'scatter' as const,
          mode: 'markers' as const,
          marker: { color, size: 4, opacity: 0.7 },
          name,
        };
      }
      if (tsChartType === 'area') {
        return {
          x: xVals,
          y: yVals,
          type: 'scatter' as const,
          mode: 'lines' as const,
          line: { color, width: 1.5 },
          fill: 'tozeroy' as const,
          fillcolor: color + '33',
          name,
        };
      }
      // Default: line
      return {
        x: xVals,
        y: yVals,
        type: 'scatter' as const,
        mode: 'lines' as const,
        line: { color, width: 1.5 },
        name,
      };
    };

    // Each observation sits on the date the file stores for it; the stamps
    // sort as text in time order.
    const series = (rows: Record<string, unknown>[]) =>
      rows
        .map(row => ({
          stamp: cellTimestamp(row[effectiveDateColumn!]),
          value: cellNumber(row[effectiveOutcomeColumn!]),
        }))
        .filter((d): d is { stamp: string; value: number } => d.stamp !== null && !isNaN(d.value))
        .sort((a, b) => (a.stamp < b.stamp ? -1 : a.stamp > b.stamp ? 1 : 0));

    // If we have groups and a group column, create per-group traces
    if (hasGroups && detectedGroupColumn && groupsToPlot.length > 0) {
      const rowsByGroup = new Map<string, Record<string, unknown>[]>(groupsToPlot.map(group => [group, []]));
      for (const row of filteredData) rowsByGroup.get(String(row[detectedGroupColumn]))?.push(row);
      return groupsToPlot.map((group, idx) => {
        const groupRows = series(rowsByGroup.get(group) ?? []);
        return buildTsTrace(
          groupRows.map(d => d.stamp),
          groupRows.map(d => d.value),
          groupColors[idx % groupColors.length],
          group,
        );
      });
    }

    // No groups: single trace from filtered data
    const combined = series(filteredData);

    if (combined.length === 0) return [];

    return [buildTsTrace(
      combined.map(d => d.stamp),
      combined.map(d => d.value),
      colors.line,
      effectiveOutcomeColumn || 'values',
    )];
  }, [parsedData, effectiveDateColumn, effectiveOutcomeColumn, hasGroups, detectedGroupColumn, groupsToPlot, filteredData, colors.line, tsChartType, groupColors]);

  const columnOptions = columnStats
    .filter(c => ['int64', 'float64'].includes(c.dtype))
    .map(c => ({
      value: c.column,
      label: `${c.column} (${c.dtype})`,
    }));

  const groupOptions = availableGroups.map(g => ({
    value: g,
    label: g,
  }));

  const statsColumns: Column<ColumnStatistics>[] = [
    { key: 'column', header: 'Column' },
    {
      key: 'dtype',
      header: 'Type',
      render: (value) => (
        <Badge variant="outline" size="sm">
          {String(value)}
        </Badge>
      ),
    },
    { key: 'non_null', header: 'Non-Null', align: 'right' },
    {
      key: 'missing',
      header: 'Missing',
      align: 'right',
      render: (value) => {
        const count = value as number;
        return (
          <span className={count > 0 ? 'text-[var(--warning-text)]' : 'text-[var(--text-muted)]'}>
            {count}
          </span>
        );
      },
    },
    { key: 'unique', header: 'Unique', align: 'right' },
    {
      key: 'mean',
      header: 'Mean',
      align: 'right',
      render: (value) => value !== null ? String(typeof value === 'number' ? value.toFixed(2) : value) : '-',
    },
    {
      key: 'std',
      header: 'Std',
      align: 'right',
      render: (value) => value !== null ? String(typeof value === 'number' ? value.toFixed(2) : value) : '-',
    },
    {
      key: 'min',
      header: 'Min',
      align: 'right',
      render: (value) => value !== null ? String(typeof value === 'number' ? value.toFixed(2) : value) : '-',
    },
    {
      key: 'max',
      header: 'Max',
      align: 'right',
      render: (value) => value !== null ? String(typeof value === 'number' ? value.toFixed(2) : value) : '-',
    },
  ];

  // No data message
  if (!parsedData && !hasGroupedData) {
    return (
      <Card>
        <CardContent>
          <EmptyState
            title="No Data Available"
            description="Upload or choose a dataset on the Data page to explore it here: column statistics, distributions and correlations."
            actionLabel={`Go to ${PAGE_LABELS.data}`}
            onAction={() => useNavigationStore.getState().navigateToWorkflow('data')}
            icon={FileSearch}
          />
        </CardContent>
      </Card>
    );
  }

  // GAP-04 / UX-4: raw CSV unavailable but persisted grouped/nested fit outputs are.
  // Render a real per-group exploration view computed from those outputs.
  if (!parsedData && hasGroupedData && activeResult) {
    return (
      <GroupedResultsExploration
        outputs={activeResult.outputs}
        isDark={isDark}
        showModeBar={showModeBar}
        onToggleModeBar={() => setShowModeBar(!showModeBar)}
      />
    );
  }

  const showLegend = hasGroups && groupsToPlot.length > 1;

  return (
    <div className="ipad-portrait-stack space-y-6">
      {/* Data Source Indicator */}
      {hasRealData ? (
        <div className="flex flex-wrap items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]">
          <Database className="w-4 h-4 text-[var(--accent-text)]" />
          <span className="min-w-0 text-sm text-[var(--accent-text)] font-medium [overflow-wrap:anywhere]">
            Exploring: {selectedFile?.name || 'Uploaded Dataset'}
          </span>
          <Badge variant="success" size="sm">{datasetInfo?.total_rows.toLocaleString()} rows</Badge>
          <Badge variant="outline" size="sm">{datasetInfo?.total_columns} columns</Badge>
          {asOfIsActive(dataConfig.asOf) ? (
            <Badge variant="info" size="sm">As of {dataConfig.asOf?.asOfDate}</Badge>
          ) : vintageColumn ? (
            <Badge variant="warning" size="sm">All vintages of {vintageColumn}</Badge>
          ) : null}
          {hasGroups && (
            <Badge variant="info" size="sm">
              {selectedGroups.length > 0
                ? `${selectedGroups.length} of ${availableGroups.length} groups`
                : `${availableGroups.length} groups`}
            </Badge>
          )}
          <div className="ml-auto">
            <button
              onClick={() => setShowModeBar(!showModeBar)}
              className={`shell-hit flex items-center gap-1 rounded px-2 py-1 text-xs transition-colors ${
                showModeBar
                  ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)]'
                  : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
              }`}
              title={showModeBar ? 'Hide chart toolbar (zoom, pan, export)' : 'Show chart toolbar (zoom, pan, export)'}
            >
              {showModeBar ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
              Toolbar
            </button>
          </div>
        </div>
      ) : (
        <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
          <AlertTriangle className="w-4 h-4 text-[var(--warning)]" />
          <span className="text-sm text-[var(--warning-text)]">
            No data loaded. Upload or choose a dataset on the Data page to explore your data.
          </span>
        </div>
      )}

      {/* Group Selector */}
      {hasGroups && detectedGroupColumn && (
        <Card>
          <CardContent className="py-3">
            <div className="flex flex-col gap-3 landscape:min-[1024px]:flex-row landscape:min-[1024px]:items-center landscape:min-[1024px]:gap-4">
              <div className="flex items-center gap-2 shrink-0">
                <Users className="w-4 h-4 text-[var(--text-muted)]" />
                <span className="text-sm font-medium text-[var(--text-secondary)]">
                  Group by: <span className="text-[var(--accent-text)]">{detectedGroupColumn}</span>
                </span>
              </div>
              <div className="flex-1 max-w-md">
                <MultiSelect
                  options={groupOptions}
                  value={selectedGroups}
                  onChange={setSelectedGroups}
                  placeholder="All groups (select to filter)"
                  maxDisplayed={4}
                  showSelectAll
                  compact
                  aria-label="Select groups to filter data"
                />
              </div>
              {selectedGroups.length > 0 && (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => setSelectedGroups([])}
                >
                  Show All
                </Button>
              )}
            </div>
          </CardContent>
        </Card>
      )}

      {/* Hierarchical Drill-Down & Treemap (shown when data has group columns) */}
      {hasGroups && detectedGroupColumn && parsedData && (() => {
        // Build group column hierarchy: detected group column + any other low-cardinality categoricals
        const allGroupCols = [detectedGroupColumn];
        const otherCategoricals = parsedData.columnInfo.filter(col => {
          if (col.name === detectedGroupColumn) return false;
          if (['int64', 'float64', 'datetime64[ns]'].includes(col.dtype)) return false;
          return col.uniqueCount >= 2 && col.uniqueCount <= 30;
        });
        for (const col of otherCategoricals) {
          allGroupCols.push(col.name);
        }

        // Find a suitable numeric value column
        const numericCols = parsedData.columnInfo
          .filter(c => ['int64', 'float64'].includes(c.dtype))
          .map(c => c.name);
        const defaultValueCol = roles.outcomeColumn && numericCols.includes(roles.outcomeColumn)
          ? roles.outcomeColumn
          : numericCols[0] || '';

        if (!defaultValueCol || allGroupCols.length < 1) return null;

        return (
          <div className="ipad-portrait-stack grid grid-cols-1 gap-6 landscape:min-[1024px]:grid-cols-2">
            <Card>
              <CardHeader>
                <div className="flex items-center gap-2 flex-1">
                  <BarChart3 className="w-5 h-5" />
                  Drill-Down by Group
                  <Badge variant="info" size="sm">{allGroupCols.length} level{allGroupCols.length !== 1 ? 's' : ''}</Badge>
                </div>
              </CardHeader>
              <CardContent className="ipad-landscape-bleed min-w-0">
                <DrillDownChart
                  data={filteredData}
                  groupColumns={allGroupCols}
                  valueColumn={defaultValueCol}
                  chartType="bar"
                  aggregation="mean"
                  height={300}
                />
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <div className="flex items-center gap-2 flex-1">
                  <BarChart3 className="w-5 h-5" />
                  Group Treemap
                </div>
              </CardHeader>
              <CardContent className="ipad-landscape-bleed min-w-0">
                <TreemapChart
                  data={filteredData}
                  groupColumns={allGroupCols.length > 1 ? allGroupCols.slice(0, 2) : allGroupCols}
                  valueColumn={defaultValueCol}
                  height={300}
                />
              </CardContent>
            </Card>
          </div>
        );
      })()}

      {/* Dataset Overview */}
      <div className="grid grid-cols-2 gap-4 landscape:min-[1024px]:grid-cols-4">
        <Card>
          <CardContent className="pt-4">
            <p className="text-xs font-semibold text-[var(--text-secondary)] uppercase tracking-wider">
              {selectedGroups.length > 0 ? 'Filtered Rows' : 'Total Rows'}
            </p>
            <p className="text-2xl font-bold text-[var(--text-primary)]">
              {datasetInfo?.total_rows.toLocaleString() || '-'}
            </p>
            {selectedGroups.length > 0 && parsedData && (
              <p className="text-xs text-[var(--text-muted)] mt-0.5">
                of {parsedData.rowCount.toLocaleString()} total
              </p>
            )}
          </CardContent>
        </Card>
        <Card>
          <CardContent className="pt-4">
            <p className="text-xs font-semibold text-[var(--text-secondary)] uppercase tracking-wider">Total Columns</p>
            <p className="text-2xl font-bold text-[var(--text-primary)]">
              {datasetInfo?.total_columns || '-'}
            </p>
          </CardContent>
        </Card>
        <Card>
          <CardContent className="pt-4">
            <p className="text-xs font-semibold text-[var(--text-secondary)] uppercase tracking-wider">Missing Values</p>
            <p className="text-2xl font-bold text-[var(--warning-text)]">
              {datasetInfo ? `${datasetInfo.missing_values} (${datasetInfo.missing_percentage}%)` : '-'}
            </p>
            {selectedGroups.length > 0 && (
              <p className="text-xs text-[var(--text-muted)] mt-0.5">in filtered rows</p>
            )}
          </CardContent>
        </Card>
        <Card>
          <CardContent className="pt-4">
            <p className="text-xs font-semibold text-[var(--text-secondary)] uppercase tracking-wider">
              {selectedGroups.length > 0 ? 'Group Date Range' : 'Date Range'}
            </p>
            <p className="text-lg font-bold text-[var(--text-primary)]">
              {(() => {
                // When groups are selected, prefer group-specific date range
                const dr = selectedGroups.length > 0 && datasetInfo?.group_date_range
                  ? datasetInfo.group_date_range
                  : datasetInfo?.date_range;
                return dr && dr.start !== '-'
                  ? `${dr.start.slice(0, 7)} to ${dr.end.slice(0, 7)}`
                  : 'No date column';
              })()}
            </p>
            {selectedGroups.length > 0 && datasetInfo && datasetInfo.date_range.start !== '-' && (
              <p className="text-xs text-[var(--text-muted)] mt-0.5">
                full range: {datasetInfo.date_range.start.slice(0, 7)} to {datasetInfo.date_range.end.slice(0, 7)}
              </p>
            )}
          </CardContent>
        </Card>
      </div>

      {/* Column Statistics */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2 flex-1">
            <Table2 className="w-5 h-5" />
            Column Statistics
            {selectedGroups.length > 0 && (
              <Badge variant="info" size="sm">Filtered</Badge>
            )}
          </div>
          {columnStats.length > 0 && (
            <div className="flex items-center gap-1">
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setStatsExpanded(prev => !prev)}
                aria-label={statsExpanded ? 'Collapse table' : 'Expand table'}
                title={statsExpanded ? 'Collapse table' : 'Expand table to show all rows'}
              >
                {statsExpanded ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
              </Button>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => {
                  const exportData = columnStats.map(s => ({
                    Column: s.column,
                    Type: s.dtype,
                    'Non-Null': s.non_null,
                    Missing: s.missing,
                    Unique: s.unique,
                    Mean: s.mean?.toFixed(4) || '',
                    'Std Dev': s.std?.toFixed(4) || '',
                    Min: typeof s.min === 'number' ? s.min.toFixed(4) : s.min || '',
                    Max: typeof s.max === 'number' ? s.max.toFixed(4) : s.max || '',
                  }));
                  const filename = selectedFile?.name?.replace(/\.[^.]+$/, '') || 'data';
                  exportToCSV(exportData, `${filename}_column_stats`);
                }}
                aria-label="Export column statistics to CSV"
                title="Export column statistics to CSV"
              >
                <Download className="w-4 h-4 mr-1" />
                Export
              </Button>
            </div>
          )}
        </CardHeader>
        <CardContent>
          <DataTable
            columns={statsColumns}
            data={columnStats}
            keyField="column"
            maxHeight={statsExpanded ? undefined : "300px"}
            stickyHeader
          />
        </CardContent>
      </Card>

      {/* Distribution Plot - Full Width */}
      <Card>
        <CardHeader className={CHART_HEADER}>
          <div className="flex items-center gap-2 flex-1">
            <BarChart3 className="w-5 h-5" />
            Distribution
            {showLegend && (
              <Badge variant="info" size="sm">By Group</Badge>
            )}
          </div>
          <div className={CHART_HEADER_CONTROLS}>
            <ChartTypeSelector
              options={['bar', 'line', 'area', 'box', 'violin', 'density', 'strip']}
              selected={histChartType}
              onChange={setHistChartType}
            />
            <Select
              value={selectedColumn}
              onChange={(value) => setSelectedColumn(value)}
              options={columnOptions}
              aria-label="Distribution column"
            />
            <VariableReportActions
              loading={reportLoading}
              disabled={!selectedColumn || !dataConfig.selectedFileId}
              onHtml={() => downloadVariableReport('html')}
              onPdf={() => downloadVariableReport('pdf')}
            />
            {categoricalColumnOptions.length > 0 && (histChartType === 'box' || histChartType === 'violin') && (
              <Select
                value={distFacetColumn}
                onChange={(v) => setDistFacetColumn(v)}
                options={[
                  { value: 'none', label: 'No Facet' },
                  ...categoricalColumnOptions,
                ]}
                aria-label="Distribution facet column"
              />
            )}
          </div>
        </CardHeader>
        <CardContent className="ipad-landscape-bleed min-w-0">
          <div style={{ width: '100%', minHeight: portrait ? 280 : 420 }}>
          {histChartType === 'box' ? (
            <BoxPlotChart
              data={filteredData}
              column={selectedColumn}
              groupColumn={showLegend ? detectedGroupColumn : null}
              groups={groupsToPlot}
              showAllPoints={false}
              height={400}
              facetColumn={distFacetColumn !== 'none' ? distFacetColumn : null}
            />
          ) : histChartType === 'violin' ? (
            <ViolinPlotChart
              data={filteredData}
              column={selectedColumn}
              groupColumn={showLegend ? detectedGroupColumn : null}
              groups={groupsToPlot}
              showBox={true}
              height={400}
              facetColumn={distFacetColumn !== 'none' ? distFacetColumn : null}
            />
          ) : histChartType === 'density' ? (
            <DensityPlotChart
              data={filteredData}
              column={selectedColumn}
              groupColumn={showLegend ? detectedGroupColumn : null}
              groups={groupsToPlot}
              height={400}
            />
          ) : histChartType === 'strip' ? (
            <StripPlotChart
              data={filteredData}
              column={selectedColumn}
              categoryColumn={detectedGroupColumn || selectedColumn}
              height={400}
            />
          ) : histogramTraces.length > 0 ? (
            <>
              <Plot
                data={histogramTraces}
                layout={stillChart({
                  paper_bgcolor: colors.paper,
                  plot_bgcolor: colors.background,
                  font: { color: colors.text, size: 11 },
                  xaxis: { title: { text: selectedColumn }, gridcolor: colors.grid },
                  yaxis: { title: { text: 'Count' }, gridcolor: colors.grid },
                  margin: { l: narrow ? 48 : 60, r: narrow ? 8 : portrait ? 16 : 30, t: 20, b: portrait ? 72 : 50 },
                  height: portrait ? 280 : 420,
                  barmode: showLegend ? 'overlay' : undefined,
                  showlegend: showLegend && !narrow,
                }, reducedMotion)}
                config={{ displayModeBar: showModeBar, responsive: true }}
                style={{ width: '100%', minHeight: narrow ? 280 : 400 }}
              />
              {showLegend && narrow && (
                <LegendList entries={legendEntries(histogramTraces)} testId="distribution-legend" />
              )}
            </>
          ) : (
            <div className="flex items-center justify-center" style={{ minHeight: 400 }}>
              <span className="text-[var(--text-muted)] flex items-center">
                <AlertCircle className="w-5 h-5 mr-2" />
                Select a numeric column to view distribution
              </span>
            </div>
          )}
          </div>
        </CardContent>
      </Card>

      {/* Time Series Plot - Full Width */}
      <Card>
        <CardHeader className={CHART_HEADER}>
          <div className="flex items-center gap-2 flex-1">
            <TrendingUp className="w-5 h-5" />
            Time Series {effectiveOutcomeColumn ? `(${effectiveOutcomeColumn})` : ''}
            {showLegend && (
              <Badge variant="info" size="sm">By Group</Badge>
            )}
            {backendGroupLoading && (
              <Loader2 className="w-4 h-4 animate-spin text-[var(--accent-text)]" />
            )}
          </div>
          <div className={CHART_HEADER_CONTROLS}>
            <ChartTypeSelector
              options={['line', 'scatter', 'area', 'bar']}
              selected={tsChartType}
              onChange={setTsChartType}
            />
            <button
              onClick={() => setTsYAxisType(v => v === 'linear' ? 'log' : 'linear')}
              title="Toggle log / linear Y axis"
              className={`text-xs px-2 py-1 rounded border transition-colors ${tsYAxisType === 'log' ? 'bg-[var(--primary)] text-[var(--on-primary)] border-[var(--primary)]' : 'border-[var(--border)] text-[var(--text-muted)] hover:border-[var(--text-muted)]'}`}
            >
              {tsYAxisType === 'log' ? 'Log Y' : 'Lin Y'}
            </button>
            {hasGroups && (
              <button
                onClick={() => setTsFaceted(v => !v)}
                title="Facet chart by group"
                className={`text-xs px-2 py-1 rounded border transition-colors ${tsFaceted ? 'bg-[var(--primary)] text-[var(--on-primary)] border-[var(--primary)]' : 'border-[var(--border)] text-[var(--text-muted)] hover:border-[var(--text-muted)]'}`}
              >
                Facet
              </button>
            )}
          </div>
        </CardHeader>
        <CardContent className="ipad-landscape-bleed min-w-0">
          <div style={{ width: '100%', minHeight: portrait ? 280 : 420 }}>
          {timeSeriesTraces.length > 0 ? (
            tsFaceted && hasGroups && timeSeriesTraces.length > 1 ? (
              <div
                className="grid gap-2"
                style={{ gridTemplateColumns: portrait ? '1fr' : `repeat(${Math.min(timeSeriesTraces.length, 2)}, 1fr)` }}
              >
                {timeSeriesTraces.map((trace, idx) => (
                  <div key={idx}>
                    <div className="text-xs text-center text-[var(--text-muted)] mb-1 truncate">{trace.name}</div>
                    <Plot
                      data={[trace]}
                      layout={{
                        paper_bgcolor: colors.paper,
                        plot_bgcolor: colors.background,
                        font: { color: colors.text, size: 9 },
                        xaxis: { gridcolor: colors.grid, showticklabels: false },
                        // `type` is a valid Plotly axis prop absent from the local
                        // typings; widen via `unknown` rather than using `any`.
                        yaxis: { gridcolor: colors.grid, type: tsYAxisType } as unknown as Partial<Plotly.LayoutAxis>,
                        margin: { l: 45, r: 5, t: 5, b: 25 },
                        height: 160,
                        showlegend: false,
                      }}
                      config={{ displayModeBar: false, responsive: true }}
                      style={{ width: '100%' }}
                    />
                  </div>
                ))}
              </div>
            ) : (
              <>
                <Plot
                  data={timeSeriesTraces}
                  layout={stillChart({
                    paper_bgcolor: colors.paper,
                    plot_bgcolor: colors.background,
                    font: { color: colors.text, size: 11 },
                    xaxis: { title: { text: 'Date' }, gridcolor: colors.grid },
                    // `type` is a valid Plotly axis prop absent from the local
                    // typings; widen via `unknown` rather than using `any`.
                    yaxis: { title: { text: 'Value' }, gridcolor: colors.grid, type: tsYAxisType } as unknown as Partial<Plotly.LayoutAxis>,
                    margin: { l: narrow ? 48 : 60, r: narrow ? 8 : portrait ? 16 : 30, t: 20, b: portrait ? 72 : 50 },
                    height: portrait ? 280 : 420,
                    showlegend: showLegend && !narrow,
                  }, reducedMotion)}
                  config={{ displayModeBar: showModeBar, responsive: true }}
                  style={{ width: '100%', minHeight: narrow ? 280 : 400 }}
                />
                {showLegend && narrow && (
                  <LegendList entries={legendEntries(timeSeriesTraces)} testId="time-series-legend" />
                )}
              </>
            )
          ) : (
            <div className="flex items-center justify-center" style={{ minHeight: 400 }}>
              <span className="text-[var(--text-muted)] flex items-center">
                <AlertCircle className="w-5 h-5 mr-2" />
                Set date and outcome columns on the Data page
              </span>
            </div>
          )}
          </div>
        </CardContent>
      </Card>

      {/* Correlation Matrix - Full Width */}
      <Card>
        <CardHeader className={CHART_HEADER}>
          <div className="flex items-center gap-2 flex-1">
            <FileSearch className="w-5 h-5" />
            Correlation Matrix
            {selectedGroups.length > 0 && (
              <Badge variant="info" size="sm">Filtered</Badge>
            )}
          </div>
          <div className={CHART_HEADER_CONTROLS}>
            <label className="text-xs text-[var(--text-muted)] whitespace-nowrap">Method:</label>
            <Select
              value={corrMethod}
              onChange={(v) => setCorrMethod(v as 'pearson' | 'spearman' | 'kendall')}
              aria-label="Correlation method"
              options={[
                { value: 'pearson', label: 'Pearson' },
                { value: 'spearman', label: 'Spearman' },
                { value: 'kendall', label: 'Kendall' },
              ]}
            />
            {detectedGroupColumn && corrGroups.length >= 2 && (
              <>
                <label className="text-xs text-[var(--text-muted)] whitespace-nowrap">Rows:</label>
                <Select
                  value={correlationScopeValue(corrScope)}
                  onChange={(v) => setCorrScopeChoice(v)}
                  aria-label="Correlation rows"
                  options={[
                    ...corrGroups.map((g) => ({ value: correlationGroupScope(g), label: g })),
                    { value: CORR_SCOPE_MEAN, label: `Mean across ${detectedGroupColumn}` },
                    { value: CORR_SCOPE_POOLED, label: 'All groups pooled' },
                  ]}
                />
              </>
            )}
            <label className="text-xs text-[var(--text-muted)] whitespace-nowrap">Top N:</label>
            <Select
              value={corrTopN}
              onChange={(v) => setCorrTopN(v)}
              options={[
                { value: '0', label: 'All' },
                { value: '5', label: '5' },
                { value: '8', label: '8' },
                { value: '10', label: '10' },
                { value: '15', label: '15' },
                { value: '20', label: '20' },
              ]}
            />
          </div>
        </CardHeader>
        <CardContent className="ipad-landscape-bleed min-w-0">
          <CorrelationScopeNote caption={corrScopeCaption} warning={corrPooledWarning} testId="corr-scope" />
          {correlationData.length > 0 ? (() => {
            const allCorrColumns = [...new Set(correlationData.map(d => d.var1))];
            const topNVal = parseInt(corrTopN) || 0;
            const numColumns = topNVal > 0 ? Math.min(topNVal, allCorrColumns.length) : allCorrColumns.length;
            const viewportCap = typeof window !== 'undefined' ? window.innerHeight * 0.7 : 640;
            const corrHeight = Math.min(
              viewportCap,
              Math.max(portrait ? 320 : 420, numColumns * (portrait ? 36 : 44)),
            );
            return (
              <CorrelationHeatmap
                data={correlationData}
                theme={isDark ? 'dark' : 'light'}
                height={corrHeight}
                topN={topNVal || undefined}
                compact={narrow}
              />
            );
          })() : (
            <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
              <AlertCircle className="w-5 h-5 mr-2" />
              Need at least 2 numeric columns for correlation
            </div>
          )}
        </CardContent>
      </Card>

      {/* Top Correlations */}
      <Card>
        <CardHeader>
          <FileSearch className="w-5 h-5" />
          Top Correlations
        </CardHeader>
        <CardContent>
          <CorrelationScopeNote caption={corrScopeCaption} warning={corrPooledWarning} testId="top-corr-scope" />
          {topCorrelations.length > 0 ? (
            <div className="space-y-3">
              {topCorrelations.map((item, idx) => (
                <div
                  key={idx}
                  className="flex items-center gap-4 p-3 rounded-lg bg-[var(--bg-tertiary)]"
                >
                  <div className="min-w-0 flex-1 [overflow-wrap:anywhere]">
                    <span className="text-sm text-[var(--text-primary)]">{item.var1}</span>
                    <span className="mx-2 text-[var(--text-muted)]">&#8596;</span>
                    <span className="text-sm text-[var(--text-primary)]">{item.var2}</span>
                  </div>
                  <div className="w-24 shrink-0 max-[639px]:w-12">
                    <div className="h-2 bg-[var(--bg-hover)] rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full ${item.correlation >= 0 ? 'bg-[var(--success)]' : 'bg-[var(--destructive)]'}`}
                        style={{ width: `${Math.abs(item.correlation) * 100}%` }}
                      />
                    </div>
                  </div>
                  <span className={`text-sm font-mono w-12 shrink-0 text-right ${
                    Math.abs(item.correlation) > 0.7 ? 'text-[var(--accent-text)]' :
                    Math.abs(item.correlation) > 0.4 ? 'text-[var(--warning-text)]' :
                    'text-[var(--text-muted)]'
                  }`}>
                    {item.correlation.toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
              <AlertCircle className="w-5 h-5 mr-2" />
              No correlations to display
            </div>
          )}
        </CardContent>
      </Card>

      {/* Missing Values Analysis */}
      <Card>
        <CardHeader>
          <FileSearch className="w-5 h-5" />
          Missing Values Analysis
        </CardHeader>
        <CardContent>
          <div className="ipad-portrait-stack grid grid-cols-1 gap-4 landscape:min-[1024px]:grid-cols-3">
            <div className="p-4 rounded-lg bg-[var(--bg-tertiary)]">
              <p className="text-sm font-medium text-[var(--text-primary)] mb-2">Columns with Missing</p>
              <div className="space-y-2">
                {columnStats.filter(c => c.missing > 0).map(c => (
                  <div key={c.column} className="flex justify-between text-sm">
                    <span className="text-[var(--text-muted)]">{c.column}</span>
                    <span className="text-[var(--warning-text)]">
                      {c.missing} ({((c.missing / (c.non_null + c.missing)) * 100).toFixed(1)}%)
                    </span>
                  </div>
                ))}
                {columnStats.filter(c => c.missing > 0).length === 0 && (
                  <p className="text-sm text-[var(--success-text)]">No missing values!</p>
                )}
              </div>
            </div>

            <div className="p-4 rounded-lg bg-[var(--bg-tertiary)]">
              <p className="text-sm font-medium text-[var(--text-primary)] mb-2">Pattern Analysis</p>
              <p className="text-xs text-[var(--text-muted)]">
                {datasetInfo && datasetInfo.missing_percentage > 5
                  ? 'Significant missing data detected. Consider imputation strategies before modeling.'
                  : datasetInfo && datasetInfo.missing_percentage > 0
                    ? 'Missing values appear manageable. Standard imputation should work well.'
                    : 'No missing values detected — imputation is not required.'}
              </p>
            </div>

            {/* M4: gate impute recommendations on missing_percentage > 0 */}
            {datasetInfo && datasetInfo.missing_percentage > 0 && (
              <div className="p-4 rounded-lg bg-[var(--bg-tertiary)]">
                <p className="text-sm font-medium text-[var(--text-primary)] mb-2">Recommendation</p>
                <p className="text-xs text-[var(--text-muted)]">
                  Consider using <span className="text-[var(--accent-text)]">step_impute_median</span> for
                  numeric columns or <span className="text-[var(--accent-text)]">step_impute_mode</span> for
                  categorical columns given the current missing rate.
                </p>
              </div>
            )}
          </div>
        </CardContent>
      </Card>

      {/* Data Quality Dashboard (Task 3: NEW-5) */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2 flex-1">
            <ShieldCheck className="w-5 h-5" />
            Data Quality
            {qualityGroupVal && (
              <Badge variant="info" size="sm">Group: {qualityGroupVal}</Badge>
            )}
          </div>
          <div className="flex items-center gap-2">
            {qualityGroupColumn && qualityGroupValues.length > 0 && (
              <>
                <label className="text-xs text-[var(--text-muted)] whitespace-nowrap">
                  Group by: <span className="text-[var(--accent-text)]">{qualityGroupColumn}</span>
                </label>
                <Select
                  value={qualityGroupVal}
                  onChange={(v) => setQualityGroupVal(v)}
                  options={[
                    { value: '', label: 'All groups' },
                    ...qualityGroupValues,
                  ]}
                />
              </>
            )}
            <Button
              variant="primary"
              size="sm"
              onClick={handleAnalyseQuality}
              disabled={qualityLoading || !dataConfig.selectedFileId}
            >
              {qualityLoading ? (
                <>
                  <Loader2 className="w-4 h-4 mr-1 animate-spin" />
                  Analysing...
                </>
              ) : (
                'Analyse Data Quality'
              )}
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          {qualityError && (
            <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] mb-4">
              <AlertCircle className="w-4 h-4 text-[var(--destructive)] shrink-0" />
              <span className="text-sm text-[var(--destructive-text)]">{qualityError}</span>
            </div>
          )}

          {qualityResult ? (
            <div className="space-y-4">
              {/* Overall Score Badge */}
              <div className="flex items-center gap-3">
                <span className="text-sm font-medium text-[var(--text-secondary)]">Overall Quality Score:</span>
                <span
                  className={`inline-flex items-center px-3 py-1 text-lg font-bold rounded-full ${
                    qualityResult.overall_score >= 80
                      ? 'bg-[color-mix(in_srgb,var(--success)_20%,transparent)] text-[var(--success-text)] border border-[color-mix(in_srgb,var(--success)_30%,transparent)]'
                      : qualityResult.overall_score >= 60
                        ? 'bg-[color-mix(in_srgb,var(--warning)_20%,transparent)] text-[var(--warning-text)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]'
                        : 'bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--destructive-text)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]'
                  }`}
                >
                  {qualityResult.overall_score}/100
                </span>
              </div>

              {/* Per-column severity table */}
              <div>
                <p className="text-sm font-medium text-[var(--text-primary)] mb-2">Per-Column Analysis</p>
                <div className="overflow-auto max-h-[250px]">
                  <table className="w-full text-sm">
                    <thead className="sticky top-0 bg-[var(--bg-secondary)]">
                      <tr className="text-[var(--text-muted)] border-b border-[var(--border-primary)]">
                        <th className="text-left py-2 px-2">Variable</th>
                        <th className="text-left py-2 px-2">Type</th>
                        <th className="text-right py-2 px-2">Missing %</th>
                        <th className="text-right py-2 px-2">Outliers</th>
                        <th className="text-center py-2 px-2">Severity</th>
                      </tr>
                    </thead>
                    <tbody>
                      {qualityResult.columns.map((col) => (
                        <tr key={col.column} className="border-b border-[var(--border-primary)]/30">
                          <td className="py-1.5 px-2 text-[var(--text-primary)]">{col.column}</td>
                          <td className="py-1.5 px-2">
                            <Badge variant="outline" size="sm">{col.dtype}</Badge>
                          </td>
                          <td className="py-1.5 px-2 text-right text-[var(--text-secondary)]">
                            {col.missing_pct.toFixed(1)}%
                          </td>
                          <td className="py-1.5 px-2 text-right text-[var(--text-secondary)]">
                            {col.outlier_count}
                          </td>
                          <td className="py-1.5 px-2 text-center">
                            <Badge
                              variant={
                                col.severity === 'ok' ? 'success' :
                                col.severity === 'warning' ? 'warning' : 'error'
                              }
                              size="sm"
                            >
                              {col.severity === 'ok' ? 'OK' :
                               col.severity === 'warning' ? 'Warning' : 'Critical'}
                            </Badge>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Suggested Steps */}
              {qualityResult.suggested_steps.length > 0 && (
                <div>
                  <p className="text-sm font-medium text-[var(--text-primary)] mb-2">Suggested Recipe Steps</p>
                  <div className="flex flex-wrap gap-2">
                    {qualityResult.suggested_steps.map((suggestion, idx) => {
                      const { recipes } = useWorkflowStore.getState();
                      const hasRecipe = recipes.length > 0;
                      return (
                        <button
                          key={idx}
                          onClick={() => hasRecipe && handleAddSuggestedStep(suggestion.step)}
                          disabled={!hasRecipe}
                          title={hasRecipe ? `Add ${suggestion.step}: ${suggestion.reason}` : 'Add a recipe first'}
                          className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded-full border transition-colors ${
                            hasRecipe
                              ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)] border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)] hover:bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] cursor-pointer'
                              : 'bg-[var(--bg-tertiary)]/50 text-[var(--text-muted)] border-[var(--border-primary)] cursor-not-allowed'
                          }`}
                        >
                          {suggestion.step}
                          <span className="text-[var(--text-muted)]">- {suggestion.reason}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          ) : !qualityLoading ? (
            <div className="flex items-center justify-center h-24 text-[var(--text-muted)]">
              <ShieldCheck className="w-5 h-5 mr-2" />
              Click "Analyse Data Quality" to check for issues
            </div>
          ) : null}
        </CardContent>
      </Card>

      {/* Statistical Tests Panel */}
      {dataConfig.selectedFileId && numericColumnOptions.length > 0 && (
        <StatisticalTestsPanel
          fileId={dataConfig.selectedFileId}
          numericColumns={numericColumnOptions}
          defaultFeature={roles.outcomeColumn || numericColumnOptions[0]?.value}
          defaultTarget={roles.outcomeColumn ?? undefined}
          groupColumn={detectedGroupColumn}
          availableGroups={availableGroups}
        />
      )}

      {/* Q-Q Plot */}
      {numericColumnOptions.length > 0 && (
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2 flex-1">
              <TrendingUp className="w-5 h-5" />
              Q-Q Plot (Normality Check)
            </div>
            <Select
              value={qqColumn}
              onChange={(v) => setQQColumn(v)}
              options={numericColumnOptions}
              aria-label="Q-Q plot column"
            />
          </CardHeader>
          <CardContent>
            {qqColumn && filteredData.length > 0 ? (
              <QQPlotChart
                data={filteredData}
                column={qqColumn}
                height={400}
              />
            ) : (
              <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
                <AlertCircle className="w-5 h-5 mr-2" />
                Select a numeric column to view Q-Q plot
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Autocorrelation of one series and lead-lag with the outcome */}
      <AutocorrelationCard
        rows={filteredData}
        dateColumn={effectiveDateColumn ?? null}
        outcomeColumn={effectiveOutcomeColumn ?? null}
        numericColumns={autocorrelationColumns}
        groupColumn={detectedGroupColumn ?? null}
        groups={corrGroups}
      />

      {/* Time Series Decomposition (Task 2: GAP-D9) */}
      {(roles.dateColumn || dateColumnOptions.length > 0) && (
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2 flex-1">
              <Activity className="w-5 h-5" />
              Time Series Decomposition
              {decompGroupCol && decompGroupVal && (
                <Badge variant="info" size="sm">{decompGroupCol}: {decompGroupVal}</Badge>
              )}
            </div>
          </CardHeader>
          <CardContent>
            <div className="space-y-4">
              {/* Controls */}
              <div className="flex flex-wrap items-end gap-3">
                {roles.dateColumn && roles.outcomeColumn ? (
                  <div className="flex flex-wrap items-center gap-3 text-sm text-[var(--on-surface-muted)]">
                    <span>
                      Using the Data page roles · date {roles.dateColumn} · outcome {roles.outcomeColumn}
                    </span>
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => useNavigationStore.getState().navigateToWorkflow('data')}
                    >
                      Edit roles
                    </Button>
                  </div>
                ) : (
                  <>
                    <div className="min-w-[160px]">
                      <label className="text-xs text-[var(--text-muted)] mb-1 block">Date Column</label>
                      <Select
                        value={decompDateCol}
                        onChange={(v) => setDecompDateCol(v)}
                        options={dateColumnOptions}
                      />
                    </div>
                    <div className="min-w-[160px]">
                      <label className="text-xs text-[var(--text-muted)] mb-1 block">Value Column</label>
                      <Select
                        value={decompValueCol}
                        onChange={(v) => setDecompValueCol(v)}
                        options={numericColumnOptions}
                      />
                    </div>
                  </>
                )}
                <div className="w-24">
                  <label className="text-xs text-[var(--text-muted)] mb-1 block">Period</label>
                  <input
                    type="number"
                    min={2}
                    max={365}
                    value={decompPeriod}
                    onChange={(e) => setDecompPeriod(e.target.value)}
                    placeholder="Auto"
                    className="form-control form-hit w-full px-2 py-1.5 text-sm rounded-md bg-[var(--bg-tertiary)] border border-[var(--border-secondary)] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
                  />
                </div>
                <div className="min-w-[140px]">
                  <label className="text-xs text-[var(--text-muted)] mb-1 block">Model</label>
                  <div className="flex rounded-md overflow-hidden border border-[var(--border-secondary)]">
                    <button
                      onClick={() => setDecompModel('additive')}
                      className={`flex-1 px-3 py-1.5 text-xs font-medium transition-colors ${
                        decompModel === 'additive'
                          ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)]'
                          : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
                      }`}
                    >
                      Additive
                    </button>
                    <button
                      onClick={() => setDecompModel('multiplicative')}
                      className={`flex-1 px-3 py-1.5 text-xs font-medium transition-colors ${
                        decompModel === 'multiplicative'
                          ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)]'
                          : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
                      }`}
                    >
                      Multiplicative
                    </button>
                  </div>
                </div>
                {decompGroupColOptions.length > 0 && (
                  <div className="min-w-[160px]">
                    <label className="text-xs text-[var(--text-muted)] mb-1 block">Group Column</label>
                    <Select
                      value={decompGroupCol}
                      onChange={(v) => {
                        setDecompGroupCol(v);
                        setDecompGroupVal('');
                      }}
                      options={[
                        { value: '', label: 'No grouping' },
                        ...decompGroupColOptions,
                      ]}
                    />
                  </div>
                )}
                {decompGroupCol && decompGroupValOptions.length > 0 && (
                  <div className="min-w-[140px]">
                    <label className="text-xs text-[var(--text-muted)] mb-1 block">Group Value</label>
                    <Select
                      value={decompGroupVal}
                      onChange={(v) => setDecompGroupVal(v)}
                      options={[
                        { value: '', label: 'All values' },
                        ...decompGroupValOptions,
                      ]}
                    />
                  </div>
                )}
                <Button
                  variant="primary"
                  size="sm"
                  onClick={handleDecompose}
                  disabled={decompLoading || !decomposeDate || !decomposeValue}
                >
                  {decompLoading ? (
                    <>
                      <Loader2 className="w-4 h-4 mr-1 animate-spin" />
                      Decomposing...
                    </>
                  ) : (
                    'Decompose'
                  )}
                </Button>
              </div>

              {/* Error */}
              {decompError && (
                <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]">
                  <AlertCircle className="w-4 h-4 text-[var(--destructive)] shrink-0" />
                  <span className="text-sm text-[var(--destructive-text)]">{decompError}</span>
                </div>
              )}

              {/* Decomposition Charts */}
              {decompResult && (
                <div className="space-y-2">
                  <div className="text-xs text-[var(--text-muted)]">
                    Detected period: <span className="text-[var(--accent-text)] font-medium">{decompResult.period}</span>
                  </div>
                  <div className="grid grid-cols-1 gap-1 landscape:min-[1024px]:grid-cols-2">
                    {(['observed', 'trend', 'seasonal', 'residual'] as const).map((panel) => (
                      <Plot
                        key={panel}
                        data={[{
                          x: decompResult.dates,
                          y: decompResult[panel],
                          type: 'scatter' as const,
                          mode: 'lines' as const,
                          line: {
                            color: panel === 'observed' ? colors.line :
                                   panel === 'trend' ? '#10b981' :
                                   panel === 'seasonal' ? '#f59e0b' : '#ef4444',
                            width: 1.5,
                          },
                          name: panel.charAt(0).toUpperCase() + panel.slice(1),
                        }]}
                        layout={stillChart({
                          paper_bgcolor: colors.paper,
                          plot_bgcolor: colors.background,
                          font: { color: colors.text, size: 10 },
                          xaxis: { gridcolor: colors.grid, showticklabels: panel === 'residual' },
                          yaxis: {
                            title: { text: panel.charAt(0).toUpperCase() + panel.slice(1), font: { size: 11 } },
                            gridcolor: colors.grid,
                          },
                          margin: { l: 60, r: 20, t: 5, b: panel === 'residual' ? 30 : 5 },
                          height: portrait ? 160 : 140,
                          showlegend: false,
                        }, reducedMotion)}
                        config={{ displayModeBar: showModeBar, responsive: true }}
                        style={{ width: '100%', height: 120 }}
                      />
                    ))}
                  </div>
                </div>
              )}

              {/* Placeholder when no result */}
              {!decompResult && !decompLoading && !decompError && (
                <div className="flex items-center justify-center h-24 text-[var(--text-muted)]">
                  <Activity className="w-5 h-5 mr-2" />
                  Select columns and click Decompose to view trend, seasonal, and residual components
                </div>
              )}
            </div>
          </CardContent>
        </Card>
      )}

      {/* Aggregated Bar Chart */}
      {categoricalColumnOptions.length > 0 && numericColumnOptions.length > 0 && (
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2 flex-1">
              <BarChart3 className="w-5 h-5" />
              Aggregated Bar Chart
            </div>
            <div className="flex items-center gap-2">
              <Select
                value={barCategoryCol}
                onChange={(v) => setBarCategoryCol(v)}
                options={categoricalColumnOptions}
                aria-label="Bar chart category column"
              />
              <Select
                value={barValueCol}
                onChange={(v) => setBarValueCol(v)}
                options={numericColumnOptions}
                aria-label="Bar chart value column"
              />
              <Select
                value={barAggregation}
                onChange={(v) => setBarAggregation(v as 'mean' | 'sum' | 'count' | 'median')}
                options={[
                  { value: 'mean', label: 'Mean' },
                  { value: 'sum', label: 'Sum' },
                  { value: 'count', label: 'Count' },
                  { value: 'median', label: 'Median' },
                ]}
                aria-label="Bar chart aggregation function"
              />
            </div>
          </CardHeader>
          <CardContent>
            {barCategoryCol && barValueCol && filteredData.length > 0 ? (
              <AggregatedBarChart
                data={filteredData}
                categoryColumn={barCategoryCol}
                valueColumn={barValueCol}
                aggregation={barAggregation}
                height={400}
              />
            ) : (
              <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
                <AlertCircle className="w-5 h-5 mr-2" />
                Select category and value columns
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Pair Plot */}
      {numericColumnOptions.length >= 2 && (
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2 flex-1">
              <BarChart3 className="w-5 h-5" />
              Pair Plot
            </div>
          </CardHeader>
          <CardContent className="ipad-landscape-bleed min-w-0 pt-3">
            <div className="space-y-4">
              <div className="max-w-xl">
                <span className="text-xs text-[var(--text-muted)] mb-1 block">
                  Columns (up to {PAIR_PLOT_MAX_COLUMNS})
                </span>
                <MultiSelect
                  options={numericColumnOptions}
                  value={shownPairColumns}
                  onChange={(next) => setPairColumns(next.slice(0, PAIR_PLOT_MAX_COLUMNS))}
                  placeholder="Select numeric columns"
                  maxDisplayed={PAIR_PLOT_MAX_COLUMNS}
                  compact
                  aria-label="Pair plot columns"
                />
              </div>
              <PairPlotChart
                data={filteredData}
                columns={shownPairColumns}
                height={portrait ? 420 : 560}
                diagonal={false}
              />
            </div>
          </CardContent>
        </Card>
      )}

      {/* Scatter Plot Explorer */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2 flex-1">
            <BarChart3 className="w-5 h-5" />
            Scatter Plot Explorer
          </div>
        </CardHeader>
        <CardContent className="ipad-landscape-bleed min-w-0 pt-3">
          <ScatterExplorer
            rows={filteredData}
            columns={numericColumnOptions}
            splits={scatterSplits}
            panelSource={asOfPanelSource}
            onFacetChange={setScatterFacet}
            onPanelColumnsChange={setScatterPanelColumns}
            plotConfig={{ displayModeBar: showModeBar }}
            compact={portrait}
          />
        </CardContent>
      </Card>
    </div>
  );
}
