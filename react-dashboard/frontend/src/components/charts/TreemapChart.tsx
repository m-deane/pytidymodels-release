/**
 * TreemapChart - Plotly treemap for hierarchical data visualization.
 *
 * Displays a zoomable treemap where tile size represents observation count
 * (or a metric value) and color encodes a metric (green = good, red = bad).
 * Click to zoom into sub-groups.
 */

import { useMemo, useState, useCallback } from 'react';
import { SafePlot as Plot } from './SafePlot';
import { Breadcrumb, type BreadcrumbSegment } from '../common/Breadcrumb';
import {
  deepMergeLayout,
  getPlotlyThemeTokens,
  usePlotlyThemeLayout,
} from './plotlyTheme';
import { readSemanticToken } from './semanticTokens';

export interface TreemapChartProps {
  /** Raw data rows */
  data: Record<string, unknown>[];
  /** Hierarchical group columns (top-to-bottom) */
  groupColumns: string[];
  /** Column for tile size (observation count if omitted) */
  valueColumn?: string;
  /** Column for tile color (green=low, red=high by default; invert with colorInvert) */
  colorColumn?: string;
  /** If true, high colorColumn values are green (e.g., R-squared) */
  colorInvert?: boolean;
  /** Chart height in pixels */
  height?: number;
  /** Optional title */
  title?: string;
  /** Optional CSS class */
  className?: string;
}

interface TreemapNode {
  id: string;
  parent: string;
  label: string;
  value: number;
  color: number | undefined;
}

/**
 * Build a flat list of treemap nodes from hierarchical data.
 * Each node: {id, parent, label, value, color}
 */
function buildTreemapNodes(
  data: Record<string, unknown>[],
  groupCols: string[],
  valueCol: string | undefined,
  colorCol: string | undefined,
): TreemapNode[] {
  const nodes: TreemapNode[] = [];
  // root node
  nodes.push({ id: 'All', parent: '', label: 'All', value: 0, color: undefined });

  // For each level, group and aggregate
  const seen = new Set<string>();

  for (const row of data) {
    let parentId = 'All';

    for (let level = 0; level < groupCols.length; level++) {
      const col = groupCols[level];
      const val = String(row[col] ?? '(empty)');
      const nodeId = `${parentId}/${val}`;

      if (!seen.has(nodeId)) {
        seen.add(nodeId);
        nodes.push({
          id: nodeId,
          parent: parentId,
          label: val,
          value: 0,
          color: undefined,
        });
      }

      parentId = nodeId;
    }
  }

  // Aggregate values at leaf level (deepest grouping)
  const leafCounts = new Map<string, { sum: number; colorSum: number; count: number }>();

  for (const row of data) {
    let leafId = 'All';
    for (const col of groupCols) {
      leafId += '/' + String(row[col] ?? '(empty)');
    }

    if (!leafCounts.has(leafId)) {
      leafCounts.set(leafId, { sum: 0, colorSum: 0, count: 0 });
    }
    const acc = leafCounts.get(leafId)!;
    acc.count += 1;

    if (valueCol) {
      const v = Number(row[valueCol]);
      if (!isNaN(v)) acc.sum += v;
    }

    if (colorCol) {
      const c = Number(row[colorCol]);
      if (!isNaN(c)) acc.colorSum += c;
    }
  }

  // Apply aggregated values to leaf nodes
  for (const node of nodes) {
    const agg = leafCounts.get(node.id);
    if (agg) {
      node.value = valueCol ? agg.sum : agg.count;
      node.color = colorCol && agg.count > 0 ? agg.colorSum / agg.count : undefined;
    }
  }

  // Propagate values up to parent nodes (bottom-up)
  // Build parent-children map
  const childMap = new Map<string, string[]>();
  for (const node of nodes) {
    if (node.parent) {
      if (!childMap.has(node.parent)) childMap.set(node.parent, []);
      childMap.get(node.parent)!.push(node.id);
    }
  }

  const nodeMap = new Map(nodes.map((n) => [n.id, n]));

  function propagate(id: string): { value: number; colorSum: number; colorCount: number } {
    const children = childMap.get(id);
    const node = nodeMap.get(id)!;

    if (!children || children.length === 0) {
      return {
        value: node.value,
        colorSum: node.color !== undefined ? node.color * node.value : 0,
        colorCount: node.color !== undefined ? node.value : 0,
      };
    }

    let totalValue = 0;
    let totalColorSum = 0;
    let totalColorCount = 0;
    for (const childId of children) {
      const result = propagate(childId);
      totalValue += result.value;
      totalColorSum += result.colorSum;
      totalColorCount += result.colorCount;
    }

    node.value = totalValue;
    if (totalColorCount > 0) {
      node.color = totalColorSum / totalColorCount;
    }

    return { value: totalValue, colorSum: totalColorSum, colorCount: totalColorCount };
  }

  propagate('All');

  return nodes;
}

export function TreemapChart({
  data,
  groupColumns,
  valueColumn,
  colorColumn,
  colorInvert = false,
  height = 400,
  title,
  className = '',
}: TreemapChartProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Track zoom path for breadcrumb
  const [zoomPath, setZoomPath] = useState<string[]>([]);

  const nodes = useMemo(
    () => buildTreemapNodes(data, groupColumns, valueColumn, colorColumn),
    [data, groupColumns, valueColumn, colorColumn],
  );

  // Breadcrumb segments from zoom path
  const breadcrumbSegments: BreadcrumbSegment[] = useMemo(
    () => zoomPath.map((label, i) => ({ label, key: `${i}-${label}` })),
    [zoomPath],
  );

  const handleBreadcrumbNav = useCallback(
    (index: number) => {
      if (index < 0) {
        setZoomPath([]);
      } else {
        setZoomPath((prev) => prev.slice(0, index + 1));
      }
    },
    [],
  );

  // Build Plotly treemap data
  const ids = nodes.map((n) => n.id);
  const labels = nodes.map((n) => n.label);
  const parents = nodes.map((n) => n.parent);
  const values = nodes.map((n) => n.value);

  // Color: green-to-red scale based on colorColumn
  const colorValues = nodes.map((n) => n.color ?? 0);
  const hasColor = colorColumn && nodes.some((n) => n.color !== undefined);

  // Diverging good↔bad scale is semantic — keep the green/amber/red meaning but
  // source the stops from per-palette semantic tokens so it reads on every
  // palette (light included).
  const good = readSemanticToken('success');
  const mid = readSemanticToken('warning');
  const bad = readSemanticToken('error');
  const colorscale = colorInvert
    ? [
        [0, bad],   // low = bad
        [0.5, mid], // mid = warning
        [1, good],  // high = good
      ]
    : [
        [0, good],  // low = good
        [0.5, mid], // mid = warning
        [1, bad],   // high = bad
      ];

  // Sequential size scale (no colour column): faint surface tint → primary
  // series colour, both derived from the active palette.
  const primary = getPlotlyThemeTokens().colorway[0];
  const surfaceTint = readSemanticToken('border');

  const trace: Record<string, unknown> = {
    type: 'treemap',
    ids,
    labels,
    parents,
    values,
    branchvalues: 'total',
    textinfo: 'label+value',
    hovertemplate: '<b>%{label}</b><br>Value: %{value}<br>%{customdata}<extra></extra>',
    customdata: nodes.map((n) =>
      n.color !== undefined ? `${colorColumn}: ${n.color.toFixed(2)}` : '',
    ),
    marker: hasColor
      ? {
          colors: colorValues,
          colorscale,
          showscale: true,
          colorbar: {
            title: { text: colorColumn, font: { size: 10 } },
            thickness: 12,
            len: 0.6,
          },
        }
      : {
          colors: values,
          colorscale: [
            [0, surfaceTint],
            [1, primary],
          ],
        },
    pathbar: { visible: true },
    maxdepth: 2,
  };

  const layout = deepMergeLayout(themedLayout, {
    font: { size: 11 },
    margin: { l: 5, r: 5, t: title ? 30 : 5, b: 5 },
    height,
    // Tile colourway (when no colour column) follows the palette series.
    treemapcolorway: getPlotlyThemeTokens().colorway,
  } as Partial<Plotly.Layout>);

  // Track sunburst/treemap click for zoom breadcrumb
  const handleClick = useCallback(
    (event: Plotly.PlotMouseEvent) => {
      // Treemap clicks carry a TreemapPlotDatum (label, id, ...), which the
      // generic PlotMouseEvent point type in plotly.js 4 does not declare.
      const label = (event.points?.[0] as { label?: unknown } | undefined)?.label;
      if (label == null || label === '') return;
      // Only track forward navigation (not back)
      setZoomPath((prev) => [...prev, String(label)]);
    },
    [],
  );

  const noData = data.length === 0;

  return (
    <div className={`space-y-2 ${className}`}>
      {/* Header */}
      <div className="flex items-center gap-3">
        {title && (
          <span className="text-sm font-medium text-[var(--text-primary)]">{title}</span>
        )}
        {zoomPath.length > 0 && (
          <Breadcrumb
            segments={breadcrumbSegments}
            onNavigate={handleBreadcrumbNav}
            rootLabel="All"
          />
        )}
      </div>

      {/* Size / color legend hint */}
      <div className="text-xs text-[var(--text-muted)]">
        Size: {valueColumn || 'observation count'}
        {colorColumn && (
          <>
            {' '} | Color: {colorColumn} ({colorInvert ? 'green = high' : 'green = low'})
          </>
        )}
      </div>

      {noData ? (
        <div
          className="flex items-center justify-center text-sm text-[var(--text-muted)]"
          style={{ height }}
        >
          No data available for treemap
        </div>
      ) : (
        <Plot
          key={themeKey}
          data={[trace as Plotly.Data]}
          layout={layout}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: '100%', height }}
          onClick={handleClick}
        />
      )}
    </div>
  );
}
