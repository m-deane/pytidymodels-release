/**
 * DrillDownChart - Plotly chart that supports hierarchical drill-down navigation.
 *
 * Click on a group bar/point to drill into that group's sub-groups.
 * Uses the useDrillDown hook for state management and the Breadcrumb
 * component for navigation.
 */

import { useMemo, useCallback } from 'react';
import { ArrowLeft } from 'lucide-react';
import { useDrillDown } from '../../hooks/useDrillDown';
import { Breadcrumb, type BreadcrumbSegment } from '../common/Breadcrumb';
import { SafePlot } from './SafePlot';
import { computeDrillDownLayout } from './drillDownLayout';
import { getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

export interface DrillDownChartProps {
  /** Raw data rows (array of objects) */
  data: Record<string, unknown>[];
  /** Hierarchical group columns, ordered from top to bottom level */
  groupColumns: string[];
  /** Column whose values are aggregated (sum or mean) for the Y axis */
  valueColumn: string;
  /** Chart type to render */
  chartType?: 'bar' | 'line' | 'scatter';
  /** Aggregation method for the value column */
  aggregation?: 'sum' | 'mean' | 'count';
  /** Chart height in pixels */
  height?: number;
  /** Optional title displayed above the chart */
  title?: string;
  /** Optional CSS class for the outer container */
  className?: string;
}

/**
 * Aggregate rows by a group column, computing sum/mean/count of valueColumn.
 */
function aggregateByGroup(
  rows: Record<string, unknown>[],
  groupCol: string,
  valueCol: string,
  method: 'sum' | 'mean' | 'count',
): { label: string; value: number }[] {
  const groups = new Map<string, number[]>();

  for (const row of rows) {
    const key = String(row[groupCol] ?? '(empty)');
    const val = Number(row[valueCol]);
    if (!groups.has(key)) groups.set(key, []);
    if (!isNaN(val)) groups.get(key)!.push(val);
  }

  const results: { label: string; value: number }[] = [];
  for (const [label, values] of groups) {
    let agg: number;
    if (method === 'count') {
      agg = values.length;
    } else if (method === 'mean') {
      agg = values.length > 0 ? values.reduce((a, b) => a + b, 0) / values.length : 0;
    } else {
      agg = values.reduce((a, b) => a + b, 0);
    }
    results.push({ label, value: agg });
  }

  // Sort descending by value for readability
  results.sort((a, b) => b.value - a.value);
  return results;
}

export function DrillDownChart({
  data,
  groupColumns,
  valueColumn,
  chartType = 'bar',
  aggregation = 'mean',
  height = 350,
  title,
  className = '',
}: DrillDownChartProps) {
  // Subscribe to the active palette so chrome + bar colours recompute on a switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const drill = useDrillDown();

  // Live palette tokens (keyed on `palette`): chrome (for computeDrillDownLayout,
  // deep-merged under the SafePlot bridge layout) + the series colourway for the
  // bars/markers. Reading `palette` keys the recompute to a theme switch.
  const { chromeColors, drillColors } = useMemo(() => {
    const t = getPlotlyThemeTokens();
    return {
      palette,
      chromeColors: { bg: t.plot, paper: t.paper, text: t.text, grid: t.grid },
      drillColors: t.colorway,
    };
  }, [palette]);

  // Which level are we on? depth === index into groupColumns.
  const currentLevel = Math.min(drill.depth, groupColumns.length - 1);
  const currentGroupCol = groupColumns[currentLevel];
  const isDeepest = currentLevel >= groupColumns.length - 1 && drill.isDrilledDown;

  // Filter data to the current drill-down scope
  const filteredData = useMemo(() => {
    if (!drill.isDrilledDown) return data;
    return data.filter((row) => {
      for (const [key, value] of Object.entries(drill.combinedFilter)) {
        if (String(row[key]) !== value) return false;
      }
      return true;
    });
  }, [data, drill.combinedFilter, drill.isDrilledDown]);

  // Aggregated values for the current view
  const aggregated = useMemo(
    () => aggregateByGroup(filteredData, currentGroupCol, valueColumn, aggregation),
    [filteredData, currentGroupCol, valueColumn, aggregation],
  );

  // Breadcrumb segments derived from drill stack
  const breadcrumbSegments: BreadcrumbSegment[] = useMemo(
    () =>
      drill.stack.map((level) => ({
        label: level.label,
        key: `${level.level}-${level.label}`,
      })),
    [drill.stack],
  );

  // Handle click on a chart element -- drill into that group
  const handleClick = useCallback(
    (event: Plotly.PlotMouseEvent) => {
      if (isDeepest) return; // cannot drill further
      const point = event.points?.[0];
      if (!point) return;

      // plotly.js 4 types a point's x as Datum (string | number | Date | null)
      // and bar/pie labels are not on the base PlotDatum, so read both loosely.
      const label = (point as { label?: unknown }).label;
      const clickedLabel = String(label ?? point.x ?? '');
      if (!clickedLabel) return;

      drill.drillDown({ [currentGroupCol]: clickedLabel }, clickedLabel);
    },
    [currentGroupCol, drill, isDeepest],
  );

  // Navigate breadcrumb
  const handleBreadcrumbNav = useCallback(
    (index: number) => {
      drill.drillTo(index);
    },
    [drill],
  );

  // Build Plotly trace
  const labels = aggregated.map((d) => d.label);
  const values = aggregated.map((d) => d.value);
  const barColors = labels.map((_, i) => drillColors[i % drillColors.length]);

  const trace: Record<string, unknown> = (() => {
    switch (chartType) {
      case 'line':
        return {
          x: labels,
          y: values,
          type: 'scatter',
          mode: 'lines+markers',
          line: { color: drillColors[0], width: 2 },
          marker: { color: drillColors[0], size: 8 },
        };
      case 'scatter':
        return {
          x: labels,
          y: values,
          type: 'scatter',
          mode: 'markers',
          marker: { color: barColors, size: 10 },
        };
      case 'bar':
      default:
        return {
          x: labels,
          y: values,
          type: 'bar',
          marker: { color: barColors, opacity: 0.85 },
        };
    }
  })();

  const aggLabel =
    aggregation === 'count' ? 'Count' : `${aggregation === 'mean' ? 'Mean' : 'Sum'} of ${valueColumn}`;

  const layout: Record<string, unknown> = computeDrillDownLayout(labels, {
    currentGroupCol,
    aggLabel,
    colors: chromeColors,
    title,
    height,
  });

  const noData = aggregated.length === 0;

  return (
    <div className={`space-y-2 ${className}`}>
      {/* Header row: title, breadcrumb, back button */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          {title && (
            <span className="text-sm font-medium text-[var(--text-primary)]">{title}</span>
          )}
          <Breadcrumb
            segments={breadcrumbSegments}
            onNavigate={handleBreadcrumbNav}
            rootLabel="All"
          />
        </div>
        {drill.isDrilledDown && (
          <button
            onClick={drill.drillUp}
            className="flex items-center gap-1 px-2 py-1 text-xs rounded text-[var(--text-muted)] hover:text-[var(--accent-text)] hover:bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] transition-colors"
            title="Go up one level"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back
          </button>
        )}
      </div>

      {/* Level indicator */}
      <div className="text-xs text-[var(--text-muted)]">
        Level {currentLevel + 1} of {groupColumns.length}: <span className="text-[var(--accent-text)]">{currentGroupCol}</span>
        {!isDeepest && (
          <span className="ml-2 text-[var(--text-muted)]">
            (click a {chartType === 'bar' ? 'bar' : 'point'} to drill down)
          </span>
        )}
      </div>

      {/* Chart */}
      {noData ? (
        <div
          className="flex items-center justify-center text-sm text-[var(--text-muted)]"
          style={{ height }}
        >
          No data at this drill-down level
        </div>
      ) : (
        <SafePlot
          data={[trace as Plotly.Data]}
          layout={layout as Partial<Plotly.Layout>}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: '100%', height }}
          onClick={!isDeepest ? handleClick : undefined}
        />
      )}
    </div>
  );
}
