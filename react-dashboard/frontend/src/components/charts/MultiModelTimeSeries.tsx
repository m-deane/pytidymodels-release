/**
 * Multi-Model Time Series Chart Component
 * Displays multiple models' predictions over time with hierarchy aggregation support.
 * Matches Plotly Dash implementation in py_visualize/dash/components/plots.py
 */

import { memo, useMemo } from 'react';
import { SafePlot as Plot } from './SafePlot';
import type { OutputRow } from '@/types/modelResults';
import {
  addHierarchyColumns,
  aggregateByHierarchy,
  type HierarchyLevel,
  type OutputWithHierarchy,
  type OutputRow as HierarchyOutputRow,
} from '@/utils/hierarchyAggregation';
import { ChartFigure } from './ChartFigure';
import { seriesSummary } from './chartSummary';
import {
  deepMergeLayout,
  getPlotlyThemeTokens,
  usePlotlyThemeLayout,
} from './plotlyTheme';
import { readSemanticToken } from './semanticTokens';

/**
 * Row shape flowing through the chart pipeline: either a raw {@link OutputRow}
 * or an aggregated record returned by `aggregateByHierarchy`. Every column read
 * here (typed values, model/period/split groupers, hierarchy keys) is a Plotly
 * `Datum`-compatible scalar, so a single string index signature captures the
 * dynamic-column access (`row[xColumn]`, `row[modelCol]`) without resorting to
 * `any`. `noUncheckedIndexedAccess` is off (see tsconfig.app.json), so reads
 * resolve to the value type rather than `| undefined`.
 */
type ProcessedRow = {
  [key: string]: string | number | Date | null;
};

interface MultiModelTimeSeriesProps {
  outputs: OutputRow[];
  selectedModels: string[];
  valueColumn: 'actuals' | 'fitted' | 'residuals';
  hierarchyLevel?: 'D' | 'W' | 'M' | 'Q' | 'Y';
  showSplitIndicator?: boolean;
  isDark?: boolean;
  height?: number;
}

const MARKER_SYMBOLS: Plotly.PlotMarker['symbol'][] = [
  'circle',
  'square',
  'diamond',
  'triangle-up',
  'cross',
  'x',
  'star',
];

const PLOT_CONFIG_WITH_MODEBAR = {
  displayModeBar: true,
  responsive: true,
  toImageButtonOptions: {
    format: 'png' as const,
    filename: 'multi_model_time_series',
  },
};

const PLOT_CONFIG_NO_MODEBAR = {
  displayModeBar: false,
  responsive: true,
};

/**
 * Convert a `#rrggbb` palette token to an `rgba()` string at the given alpha.
 * Used for the translucent actuals halo; falls back to the input when the value
 * is not a 6-digit hex (so a non-hex token degrades gracefully).
 */
function hexToRgba(hex: string, alpha: number): string {
  if (!/^#[0-9a-fA-F]{6}$/.test(hex)) return hex;
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function MultiModelTimeSeriesInner({
  outputs,
  selectedModels,
  valueColumn,
  hierarchyLevel,
  showSplitIndicator = false,
  // `isDark` is retained on the props for API compatibility but no longer drives
  // colours — the palette bridge (data-orbital-theme) is the source of truth.
  height = 400,
}: MultiModelTimeSeriesProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Memoize hierarchy aggregation (the expensive part)
  const processedData = useMemo(() => {
    // Filter outputs by selected models
    const filteredOutputs = outputs.filter((row: OutputRow) => {
      const modelId = (row.model_unique as string | undefined) || row.model || row.model_id;
      return selectedModels.includes(modelId);
    });

    if (filteredOutputs.length === 0) return [];

    let data: ProcessedRow[] = [...filteredOutputs] as ProcessedRow[];

    if (hierarchyLevel && hierarchyLevel !== 'D') {
      const withHierarchy = addHierarchyColumns(
        filteredOutputs as unknown as HierarchyOutputRow[]
      );
      const hierarchyLevelMap: Record<string, HierarchyLevel> = {
        W: 'week',
        M: 'month',
        Q: 'quarter',
        Y: 'year',
      };

      const hierarchyColumn = hierarchyLevelMap[hierarchyLevel];
      if (hierarchyColumn) {
        const modelCol = withHierarchy.some((row) => 'model_unique' in row)
          ? 'model_unique'
          : 'model';

        const aggregated = aggregateByHierarchy(
          withHierarchy as OutputWithHierarchy[],
          [hierarchyColumn],
          [valueColumn, 'actuals'],
          [modelCol]
        ) as ProcessedRow[];

        data = aggregated.sort((a, b) => {
          const periodA = a.period || a[hierarchyColumn] || '';
          const periodB = b.period || b[hierarchyColumn] || '';
          return String(periodA).localeCompare(String(periodB));
        });
      }
    }

    return data;
  }, [outputs, selectedModels, hierarchyLevel, valueColumn]);

  // Memoize traces
  const traces = useMemo(() => {
    if (processedData.length === 0) return [];

    // Series colours follow the active palette colourway; the actuals line uses
    // the high-contrast on-surface token and the split rule a muted token so
    // both read on every palette (light included).
    const modelColors = getPlotlyThemeTokens().colorway;
    const colors = {
      actual: readSemanticToken('text'),
      splitLine: readSemanticToken('textMuted'),
    };

    const modelCol = processedData.some((row) => 'model_unique' in row)
      ? 'model_unique'
      : processedData.some((row) => 'model' in row)
        ? 'model'
        : 'model_id';

    const uniqueModels = Array.from(
      new Set(processedData.map((row) => String(row[modelCol] || '')))
    ).filter(Boolean);

    const xColumn = processedData.some((row) => 'period' in row && row.period)
      ? 'period'
      : 'date';

    const toPlotlyDate = (
      date: string | number | Date | undefined | null
    ): string | number | Date | null => date ?? null;

    const result: Plotly.Data[] = [];

    // Add actuals line if showing fitted or residuals
    if (valueColumn === 'fitted' || valueColumn === 'residuals') {
      const actualsData = new Map<string, number[]>();

      processedData.forEach((row) => {
        const x = String(row[xColumn] || '');
        const actual = row.actuals;

        if (x && typeof actual === 'number' && !isNaN(actual)) {
          if (!actualsData.has(x)) {
            actualsData.set(x, []);
          }
          actualsData.get(x)!.push(actual);
        }
      });

      const actualsPoints = Array.from(actualsData.entries())
        .map(([x, values]) => ({
          x,
          y: values.reduce((sum, val) => sum + val, 0) / values.length,
        }))
        .sort((a, b) => a.x.localeCompare(b.x));

      if (actualsPoints.length > 0) {
        if (valueColumn === 'fitted') {
          result.push({
            x: actualsPoints.map((p) =>
              xColumn === 'date' ? toPlotlyDate(p.x) : p.x
            ),
            y: actualsPoints.map((p) => p.y),
            type: 'scatter',
            mode: 'lines',
            name: '_actual_shadow',
            // Translucent halo behind the actuals line — a faded version of the
            // on-surface colour so it reads on every palette.
            line: {
              color: hexToRgba(colors.actual, 0.3),
              width: 8,
            },
            showlegend: false,
            hoverinfo: 'skip',
          });
        }

        result.push({
          x: actualsPoints.map((p) =>
            xColumn === 'date' ? toPlotlyDate(p.x) : p.x
          ),
          y: actualsPoints.map((p) => p.y),
          type: 'scatter',
          mode: 'lines',
          name: 'Actual',
          line: { color: colors.actual, width: 3 },
          legendrank: -1,
          hovertemplate: '<b>Actual</b><br>%{x}<br>Value: %{y:.2f}<extra></extra>',
        });
      }
    }

    // Add trace for each model
    uniqueModels.forEach((modelId, index) => {
      const modelData = processedData
        .filter((row) => String(row[modelCol]) === modelId)
        .sort((a, b) => {
          const xA = String(a[xColumn] || '');
          const xB = String(b[xColumn] || '');
          return xA.localeCompare(xB);
        });

      if (modelData.length === 0) return;

      const color = modelColors[index % modelColors.length];
      const mode = uniqueModels.length <= 5 ? 'lines' : 'lines+markers';
      const markerSymbol = MARKER_SYMBOLS[index % MARKER_SYMBOLS.length];

      const legendName =
        modelId.length > 40 ? `${modelId.substring(0, 40)}...` : modelId;

      const traceConfig: Plotly.Data = {
        x: modelData.map((row) =>
          xColumn === 'date' ? toPlotlyDate(row[xColumn]) : row[xColumn]
        ),
        y: modelData.map((row) => row[valueColumn]),
        type: 'scatter',
        mode,
        name: legendName,
        line: { color, width: 2 },
        hovertemplate: `<b>${legendName}</b><br>%{x}<br>Value: %{y:.2f}<extra></extra>`,
      };

      if (mode === 'lines+markers') {
        traceConfig.marker = {
          symbol: markerSymbol,
          size: 4,
          color,
        };
      }

      result.push(traceConfig);
    });

    // Add split indicator if requested
    if (showSplitIndicator && xColumn === 'date') {
      const trainData = processedData.filter((row) => row.split === 'train');
      const testData = processedData.filter((row) => row.split === 'test');

      if (trainData.length > 0 && testData.length > 0) {
        const trainDates = trainData
          .map((row) => row.date)
          .filter(Boolean)
          .sort();
        const splitDate = trainDates[trainDates.length - 1];

        if (splitDate) {
          const allYValues = processedData
            .map((row) => row[valueColumn])
            .filter((val): val is number => typeof val === 'number' && !isNaN(val));

          if (allYValues.length > 0) {
            const yMin = Math.min(...allYValues);
            const yMax = Math.max(...allYValues);
            const yPadding = (yMax - yMin) * 0.1;

            result.push({
              x: [toPlotlyDate(splitDate), toPlotlyDate(splitDate)],
              y: [yMin - yPadding, yMax + yPadding],
              type: 'scatter',
              mode: 'lines',
              name: 'Train/Test Split',
              line: { color: colors.splitLine, width: 1, dash: 'dash' },
              showlegend: true,
              hoverinfo: 'skip',
            });
          }
        }
      }
    }

    return result;
  }, [processedData, valueColumn, showSplitIndicator, themeKey]);

  // Memoize layout — chrome from the palette bridge, chart-specific keys win.
  const layout = useMemo((): Partial<Plotly.Layout> => {
    const xColumn = processedData.some((row) => 'period' in row && row.period)
      ? 'period'
      : 'date';

    return deepMergeLayout(themedLayout, {
      title: {
        text: `Model Comparison: ${valueColumn === 'actuals' ? 'Actuals' : valueColumn === 'fitted' ? 'Fitted vs Actual' : 'Residuals'}`,
        font: { size: 14 },
      },
      xaxis: { title: xColumn === 'date' ? 'Date' : 'Period' },
      yaxis: { title: 'Value' },
      showlegend: true,
      legend: {
        orientation: 'v',
        yanchor: 'top',
        y: 0.98,
        xanchor: 'left',
        x: 1.02,
        font: { size: 9 },
      },
      margin: { l: 60, r: 150, t: 50, b: 60 },
      hovermode: 'x unified',
      height,
    });
  }, [valueColumn, height, processedData, themedLayout]);

  const plotStyle = useMemo(() => ({ width: '100%' as const, height }), [height]);

  if (processedData.length === 0) {
    return (
      <div
        className="flex items-center justify-center text-[var(--text-muted)]"
        style={{ height }}
      >
        No data available
      </div>
    );
  }

  return (
    <ChartFigure
      label={`Multi-model ${valueColumn} time series`}
      summary={seriesSummary(
        selectedModels,
        processedData.map((r) => Number((r as Record<string, unknown>)[valueColumn])).filter((v) => !isNaN(v))
      )}
    >
      <Plot
        key={themeKey}
        data={traces}
        layout={layout}
        config={PLOT_CONFIG_WITH_MODEBAR}
        style={plotStyle}
      />
    </ChartFigure>
  );
}

export const MultiModelTimeSeries = memo(MultiModelTimeSeriesInner);

/**
 * Multi-Model Residuals Time Series Chart
 * Specialized version for residuals with zero reference line
 */
function MultiModelResidualsInner({
  outputs,
  selectedModels,
  hierarchyLevel,
  // `isDark` retained for API compatibility; colours come from the palette bridge.
  height = 300,
}: Omit<MultiModelTimeSeriesProps, 'valueColumn'>) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();
  // Memoize data processing
  const processedData = useMemo(() => {
    const filteredOutputs = outputs.filter((row: OutputRow) => {
      const modelId = (row.model_unique as string | undefined) || row.model || row.model_id;
      return selectedModels.includes(modelId);
    });

    if (filteredOutputs.length === 0) return [];

    let data: ProcessedRow[] = [...filteredOutputs] as ProcessedRow[];

    if (hierarchyLevel && hierarchyLevel !== 'D') {
      const withHierarchy = addHierarchyColumns(
        filteredOutputs as unknown as HierarchyOutputRow[]
      );
      const hierarchyLevelMap: Record<string, HierarchyLevel> = {
        W: 'week',
        M: 'month',
        Q: 'quarter',
        Y: 'year',
      };

      const hierarchyColumn = hierarchyLevelMap[hierarchyLevel];
      if (hierarchyColumn) {
        const modelCol = withHierarchy.some((row) => 'model_unique' in row)
          ? 'model_unique'
          : 'model';

        const aggregated = aggregateByHierarchy(
          withHierarchy as OutputWithHierarchy[],
          [hierarchyColumn],
          ['residuals'],
          [modelCol]
        ) as ProcessedRow[];

        data = aggregated.sort((a, b) => {
          const periodA = a.period || a[hierarchyColumn] || '';
          const periodB = b.period || b[hierarchyColumn] || '';
          return String(periodA).localeCompare(String(periodB));
        });
      }
    }

    return data;
  }, [outputs, selectedModels, hierarchyLevel]);

  // Memoize traces
  const traces = useMemo(() => {
    if (processedData.length === 0) return [];

    const modelColors = getPlotlyThemeTokens().colorway;
    // Zero reference line is semantic (residual baseline) — use the palette's
    // error token so it stays warning-coloured and legible on every palette.
    const zeroLineColor = readSemanticToken('error');

    const modelCol = processedData.some((row) => 'model_unique' in row)
      ? 'model_unique'
      : processedData.some((row) => 'model' in row)
        ? 'model'
        : 'model_id';

    const uniqueModels = Array.from(
      new Set(processedData.map((row) => String(row[modelCol] || '')))
    ).filter(Boolean);

    const xColumn = processedData.some((row) => 'period' in row && row.period)
      ? 'period'
      : 'date';

    const toPlotlyDate = (
      date: string | number | Date | undefined | null
    ): string | number | Date | null => date ?? null;

    const result: Plotly.Data[] = [];

    uniqueModels.forEach((modelId, index) => {
      const modelData = processedData
        .filter((row) => String(row[modelCol]) === modelId)
        .sort((a, b) => {
          const xA = String(a[xColumn] || '');
          const xB = String(b[xColumn] || '');
          return xA.localeCompare(xB);
        });

      if (modelData.length === 0) return;

      const color = modelColors[index % modelColors.length];
      const legendName =
        modelId.length > 40 ? `${modelId.substring(0, 40)}...` : modelId;

      result.push({
        x: modelData.map((row) =>
          xColumn === 'date' ? toPlotlyDate(row[xColumn]) : row[xColumn]
        ),
        y: modelData.map((row) => row.residuals),
        type: 'scatter',
        mode: 'lines',
        name: legendName,
        line: { color, width: 1.5 },
        hovertemplate: `<b>${legendName}</b><br>%{x}<br>Residual: %{y:.2f}<extra></extra>`,
      });
    });

    // Add zero reference line
    const xValues = processedData.map((row) => row[xColumn]).filter(Boolean);
    if (xValues.length > 0) {
      const xMin = xValues[0];
      const xMax = xValues[xValues.length - 1];

      result.push({
        x: [
          xColumn === 'date' ? toPlotlyDate(xMin) : xMin,
          xColumn === 'date' ? toPlotlyDate(xMax) : xMax,
        ],
        y: [0, 0],
        type: 'scatter',
        mode: 'lines',
        name: 'Zero',
        line: { color: zeroLineColor, width: 1, dash: 'dash' },
        showlegend: false,
        hoverinfo: 'skip',
      });
    }

    return result;
  }, [processedData, themeKey]);

  // Memoize layout — chrome from the palette bridge, chart-specific keys win.
  const layout = useMemo((): Partial<Plotly.Layout> => {
    const xColumn = processedData.some((row) => 'period' in row && row.period)
      ? 'period'
      : 'date';

    return deepMergeLayout(themedLayout, {
      title: {
        text: 'Model Comparison: Residuals',
        font: { size: 12 },
      },
      font: { size: 10 },
      xaxis: { title: xColumn === 'date' ? 'Date' : 'Period' },
      yaxis: { title: 'Residual' },
      showlegend: true,
      legend: {
        orientation: 'h',
        yanchor: 'bottom',
        y: -0.3,
        xanchor: 'center',
        x: 0.5,
        font: { size: 9 },
      },
      margin: { l: 60, r: 20, t: 40, b: 80 },
      hovermode: 'x unified',
      height,
    });
  }, [height, processedData, themedLayout]);

  const plotStyle = useMemo(() => ({ width: '100%' as const, height }), [height]);

  if (processedData.length === 0) {
    return (
      <div
        className="flex items-center justify-center text-[var(--text-muted)]"
        style={{ height }}
      >
        No data available
      </div>
    );
  }

  return (
    <Plot
      key={themeKey}
      data={traces}
      layout={layout}
      config={PLOT_CONFIG_NO_MODEBAR}
      style={plotStyle}
    />
  );
}

export const MultiModelResiduals = memo(MultiModelResidualsInner);
