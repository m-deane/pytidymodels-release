/**
 * Chart Components Index
 * Export all chart components for easy importing
 */

export { TimeSeriesChart, ResidualsChart } from './TimeSeriesChart';
export { ResidualDiagnosticPlots, ACFPACFChart, ScatterPlot } from './DiagnosticCharts';
export {
  SHAPSummaryChart,
  SHAPBeeswarmChart,
  CorrelationHeatmap,
  PDPChart,
  MetricComparisonChart,
  MetricsRadarChart,
} from './FeatureCharts';
export { MetricSlicer } from './MetricSlicer';
export { formatMetricName, calculateRobustRange } from './metricSlicerMath';
export { MetricSlicerPanel } from './MetricSlicerPanel';
export { filterModelsBySlicers } from './filterModelsBySlicers';
export { MetricsByAggregationTable } from './MetricsByAggregationTable';
export { ACFPACFPlot } from './ACFPACFPlot';
export { DrillDownChart } from './DrillDownChart';
export { TreemapChart } from './TreemapChart';
export { MetricBarSparkline } from './MetricBarSparkline';
export { MetricHeatmap } from './MetricHeatmap';
export { CVFoldChart } from './CVFoldChart';
export { ParallelCoordinatesChart } from './ParallelCoordinatesChart';
export { createIntervalTraces } from './intervalTraces';
export { PredictionIntervalBands } from './PredictionIntervalBands';
// B1: ForecastComponentsChart is no longer surfaced — trend/seasonal/residual
// decomposition lives in Data Exploration, not per-model Details. The component
// file is retained only for its isolated snapshot test; it is not re-exported.
export { QuickCompareTable } from './QuickCompareTable';
export { ModelComparisonHeatmap } from './ModelComparisonHeatmap';

// ---- Shared chart layer (roadmap Phase 3 + 4) ----
export { SafePlot } from './SafePlot';
export { ChartFigure } from './ChartFigure';
export type { ChartFigureProps } from './ChartFigure';
export { forecastSummary, seriesSummary, distributionSummary } from './chartSummary';
export { ForecastActualsChart } from './ForecastActualsChart';
export type { ForecastActualsChartProps } from './ForecastActualsChart';
export { ChartEmptyState } from './ChartEmptyState';
export type { ChartEmptyStateProps } from './ChartEmptyState';
export { ChartSkeleton } from './ChartSkeleton';
export type { ChartSkeletonProps } from './ChartSkeleton';
export { useReducedMotion } from './useReducedMotion';
export {
  plotTheme,
  plotConfig,
  getPlotThemeColors,
  seriesEncoding,
  seriesColor,
  seriesColorway,
  statusColor,
  SERIES_PALETTE,
  SERIES_COLORWAY,
  SERIES_COLORWAY_LIGHT,
} from './plotTheme';
export type { SeriesEncoding, PlotThemeColors, PlotThemeOptions, LegendConvention } from './plotTheme';
// ---- Central palette bridge (live-token Plotly theming) ----
export {
  getPlotlyThemeTokens,
  getPlotlyThemeLayout,
  getPlotlySemanticColors,
  getPlotlySeriesColors,
  deepMergeLayout,
  usePlotlyThemeLayout,
} from './plotlyTheme';
export type {
  PlotlyThemeTokens,
  PlotlyThemeResult,
  PlotlySemanticColors,
} from './plotlyTheme';
export { CoefficientForestPlot } from './CoefficientForestPlot';
export type { CoefficientForestPlotProps } from './CoefficientForestPlot';
export { PerGroupErrorChart } from './PerGroupErrorChart';
export type {
  PerGroupErrorChartProps,
  PerGroupMetric,
  PerGroupSplit,
} from './PerGroupErrorChart';
export { CalibrationChart } from './CalibrationChart';
export type { CalibrationChartProps, CalibrationRecord } from './CalibrationChart';
