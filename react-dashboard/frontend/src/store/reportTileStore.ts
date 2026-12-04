/**
 * Report Tile Store
 * Manages configurable report tiles for custom dashboard reports.
 * Persisted to localStorage via zustand/persist.
 */

import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { useReportFilterStore } from './reportFilterStore';

// ============================================
// Types
// ============================================

export type TileSize = 'small' | 'medium' | 'large' | 'full';

export type TileType =
  | 'metric_card'
  | 'chart'
  | 'table'
  | 'text'
  | 'model_summary'
  | 'filter'
  | 'slicer'
  /** A forecast, What-If scenario or optimisation result copied into the report. */
  | 'scenario';

export type ChartVariant =
  | 'forecast_vs_actuals'
  | 'residual_histogram'
  | 'residual_qq'
  | 'model_comparison_bar'
  | 'metric_heatmap'
  | 'feature_importance'
  | 'shap_summary'
  // Data Exploration variants
  | 'distribution_histogram'
  | 'time_series_overview'
  | 'correlation_heatmap'
  | 'top_correlations'
  | 'missing_values'
  // Model Details variants
  | 'actual_vs_fitted_scatter'
  | 'residuals_vs_fitted'
  | 'acf_plot'
  | 'coefficient_forest'
  // Model Comparison variants
  | 'metric_comparison_grouped'
  | 'winner_podium';

export type TableVariant =
  | 'coefficients'
  | 'metrics_summary'
  | 'feature_importance'
  | 'dataset_overview'
  | 'column_statistics'
  | 'residuals_table'
  | 'model_comparison_full';

export type MetricOption =
  | 'best_model'
  | 'test_rmse'
  | 'test_mae'
  | 'test_mape'
  | 'test_smape'
  | 'test_rsq'
  | 'test_mda'
  | 'train_rmse'
  | 'train_mae'
  | 'train_rsq'
  | 'cv_rmse'
  | 'cv_mae'
  | 'cv_rsq'
  | 'aic'
  | 'bic'
  | 'durbin_watson'
  | 'n_obs_train'
  | 'n_obs_test'
  | 'n_params';

export const METRIC_OPTIONS: { value: MetricOption; label: string; higherIsBetter: boolean }[] = [
  { value: 'best_model', label: 'Best Model', higherIsBetter: false },
  { value: 'test_rmse', label: 'Test RMSE', higherIsBetter: false },
  { value: 'test_mae', label: 'Test MAE', higherIsBetter: false },
  { value: 'test_mape', label: 'Test MAPE', higherIsBetter: false },
  { value: 'test_smape', label: 'Test SMAPE', higherIsBetter: false },
  { value: 'test_rsq', label: 'Test R-squared', higherIsBetter: true },
  { value: 'test_mda', label: 'Test MDA', higherIsBetter: true },
  { value: 'train_rmse', label: 'Train RMSE', higherIsBetter: false },
  { value: 'train_mae', label: 'Train MAE', higherIsBetter: false },
  { value: 'train_rsq', label: 'Train R-squared', higherIsBetter: true },
  { value: 'cv_rmse', label: 'CV RMSE', higherIsBetter: false },
  { value: 'cv_mae', label: 'CV MAE', higherIsBetter: false },
  { value: 'cv_rsq', label: 'CV R-squared', higherIsBetter: true },
  { value: 'aic', label: 'AIC', higherIsBetter: false },
  { value: 'bic', label: 'BIC', higherIsBetter: false },
  { value: 'durbin_watson', label: 'Durbin-Watson', higherIsBetter: false },
  { value: 'n_obs_train', label: 'Train Obs', higherIsBetter: false },
  { value: 'n_obs_test', label: 'Test Obs', higherIsBetter: false },
  { value: 'n_params', label: 'Parameters', higherIsBetter: false },
];

export const CHART_VARIANT_OPTIONS: { value: ChartVariant; label: string; group?: string }[] = [
  // Existing
  { value: 'forecast_vs_actuals', label: 'Forecast vs Actuals', group: 'Forecast' },
  { value: 'residual_histogram', label: 'Residual Histogram', group: 'Diagnostics' },
  { value: 'residual_qq', label: 'Residual Q-Q Plot', group: 'Diagnostics' },
  { value: 'model_comparison_bar', label: 'Model Comparison Bar', group: 'Comparison' },
  { value: 'metric_heatmap', label: 'Metric Heatmap', group: 'Comparison' },
  { value: 'feature_importance', label: 'Feature Importance', group: 'Diagnostics' },
  { value: 'shap_summary', label: 'SHAP Summary', group: 'Diagnostics' },
  // Data Exploration
  { value: 'distribution_histogram', label: 'Distribution Histogram', group: 'Data Exploration' },
  { value: 'time_series_overview', label: 'Time Series Overview', group: 'Data Exploration' },
  { value: 'correlation_heatmap', label: 'Correlation Heatmap', group: 'Data Exploration' },
  { value: 'top_correlations', label: 'Top Correlations', group: 'Data Exploration' },
  { value: 'missing_values', label: 'Missing Values', group: 'Data Exploration' },
  // Model Details
  { value: 'actual_vs_fitted_scatter', label: 'Actual vs Fitted Scatter', group: 'Model Details' },
  { value: 'residuals_vs_fitted', label: 'Residuals vs Fitted', group: 'Model Details' },
  { value: 'acf_plot', label: 'ACF Plot', group: 'Model Details' },
  { value: 'coefficient_forest', label: 'Coefficient Forest Plot', group: 'Model Details' },
  // Model Comparison
  { value: 'metric_comparison_grouped', label: 'Grouped Metric Comparison', group: 'Comparison' },
  { value: 'winner_podium', label: 'Winner Podium', group: 'Comparison' },
];

export const TABLE_VARIANT_OPTIONS: { value: TableVariant; label: string }[] = [
  { value: 'metrics_summary', label: 'Metrics Summary' },
  { value: 'coefficients', label: 'Coefficients' },
  { value: 'feature_importance', label: 'Feature Importance' },
  { value: 'dataset_overview', label: 'Dataset Overview' },
  { value: 'column_statistics', label: 'Column Statistics' },
  { value: 'residuals_table', label: 'Residuals Table' },
  { value: 'model_comparison_full', label: 'Full Model Comparison' },
];

export interface TileConfig {
  /** For metric_card: which metric to display */
  metric?: string;
  /** For chart: chart variant */
  chartVariant?: ChartVariant;
  /** For chart: legacy chart type (bar, line, scatter) */
  chartType?: 'bar' | 'line' | 'scatter';
  /** For chart: which data field to plot */
  dataField?: string;
  /** For table: which preset table to show */
  tableVariant?: TableVariant;
  /** For table: which columns to show */
  columns?: string[];
  /** For text: markdown or plain text content */
  content?: string;
  /** For text: formatting flags */
  textBold?: boolean;
  textItalic?: boolean;
  textHeading?: 'none' | 'h1' | 'h2' | 'h3';
  /** For model_summary: which model_id to summarize */
  modelId?: string;
  /** For metric_card: format (number, percent, currency) */
  format?: 'number' | 'percent' | 'currency';
  /** For metric_card: higher is better? (affects color) */
  higherIsBetter?: boolean;
  /** For distribution_histogram: which column to plot */
  columnName?: string;
  /** For metric_comparison_grouped: which metrics to compare */
  selectedMetrics?: string[];
  /** For filter tile: what to filter on */
  filterType?: 'model' | 'group' | 'metric' | 'split';
  /** For filter tile: how to display */
  displayAs?: 'dropdown' | 'checkbox_list' | 'radio';
  /** For filter/slicer tile: custom label */
  label?: string;
  /** For slicer tile: type of range */
  slicerType?: 'date_range' | 'numeric_range';
  /** For slicer tile: which column to slice on */
  slicerColumn?: string;
  /**
   * For scenario tile: the block copied into the report (see
   * components/reports/scenarioBlocks.ts). Checked when it is read back.
   */
  scenario?: unknown;
}

export interface ReportTile {
  id: string;
  type: TileType;
  title: string;
  config: TileConfig;
  size: TileSize;
}

export interface TileLayout {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export type TemplateName =
  | 'executive_summary'
  | 'model_comparison'
  | 'forecast_report'
  | 'technical_report'
  | 'quick_summary'
  | 'data_quality_report'
  | 'full_analysis'
  | 'interactive_report'
  | 'grouped_report'
  | 'residual_diagnostics'
  | 'drivers_report'
  | 'blank';

export interface TemplateInfo {
  name: TemplateName;
  label: string;
  description: string;
  icon: 'briefcase' | 'bar-chart' | 'trending-up' | 'clipboard' | 'zap' | 'file' | 'database' | 'layers' | 'filter' | 'folder-tree' | 'activity' | 'target';
  tileCount: number;
}

export const TEMPLATE_GALLERY: TemplateInfo[] = [
  {
    name: 'blank',
    label: 'Blank Report',
    description: 'Start from scratch with an empty canvas',
    icon: 'file',
    tileCount: 0,
  },
  {
    name: 'executive_summary',
    label: 'Executive Summary',
    description: 'Key metrics, best model summary, data overview table, and forecast chart',
    icon: 'briefcase',
    tileCount: 6,
  },
  {
    name: 'model_comparison',
    label: 'Model Comparison',
    description: 'Side-by-side model metrics table with comparison charts',
    icon: 'bar-chart',
    tileCount: 3,
  },
  {
    name: 'forecast_report',
    label: 'Forecast Report',
    description: 'Forecast plot with accuracy metrics and data table',
    icon: 'trending-up',
    tileCount: 5,
  },
  {
    name: 'technical_report',
    label: 'Technical Report',
    description: 'Detailed diagnostics: residuals, Q-Q plot, coefficients, heatmap',
    icon: 'clipboard',
    tileCount: 6,
  },
  {
    name: 'quick_summary',
    label: 'Quick Summary',
    description: 'Three metric cards and one chart for a fast overview',
    icon: 'zap',
    tileCount: 4,
  },
  {
    name: 'data_quality_report',
    label: 'Data Quality Report',
    description: 'Dataset overview, distributions, correlations, and missing values',
    icon: 'database',
    tileCount: 6,
  },
  {
    name: 'full_analysis',
    label: 'Full Analysis',
    description: 'Complete analysis with forecasts, diagnostics, and model comparison',
    icon: 'layers',
    tileCount: 7,
  },
  {
    name: 'interactive_report',
    label: 'Interactive Report',
    description: 'Filterable report with model, split, and date filters plus charts and tables',
    icon: 'filter',
    tileCount: 8,
  },
  {
    name: 'grouped_report',
    label: 'Grouped Run Report',
    description: 'One group at a time: group and model filters, metrics per group, forecast and heatmap',
    icon: 'folder-tree',
    tileCount: 8,
  },
  {
    name: 'residual_diagnostics',
    label: 'Residual Diagnostics',
    description: 'Residuals vs fitted, autocorrelation, Q-Q plot, histogram and the residual rows',
    icon: 'activity',
    tileCount: 7,
  },
  {
    name: 'drivers_report',
    label: 'Drivers Report',
    description: 'What moves the forecast: feature importance, coefficient plot and tables',
    icon: 'target',
    tileCount: 5,
  },
];

// ============================================
// Template Definitions
// ============================================

function generateId(): string {
  return `tile_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function createExecutiveSummaryTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Best Model',
      config: { metric: 'best_model', format: 'number' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Test RMSE',
      config: { metric: 'test_rmse', format: 'number', higherIsBetter: false },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Test R-squared',
      config: { metric: 'test_rsq', format: 'number', higherIsBetter: true },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'model_summary',
      title: 'Top Model Summary',
      config: {},
      size: 'large',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Data Overview',
      config: { tableVariant: 'dataset_overview' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Forecast vs Actuals',
      config: { chartVariant: 'forecast_vs_actuals', chartType: 'line', dataField: 'forecast' },
      size: 'large',
    },
  ];
}

function createModelComparisonTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'table',
      title: 'Model Comparison',
      config: { tableVariant: 'metrics_summary', columns: ['model', 'test_rmse', 'test_rsq', 'test_mape', 'test_smape'] },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'RMSE by Model',
      config: { chartVariant: 'model_comparison_bar', chartType: 'bar', dataField: 'test_rmse' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'R-squared by Model',
      config: { chartVariant: 'model_comparison_bar', chartType: 'bar', dataField: 'test_rsq' },
      size: 'medium',
    },
  ];
}

function createForecastReportTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'chart',
      title: 'Forecast vs Actuals',
      config: { chartVariant: 'forecast_vs_actuals', chartType: 'line', dataField: 'forecast' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Forecast MAPE',
      config: { metric: 'test_mape', format: 'percent', higherIsBetter: false },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Forecast SMAPE',
      config: { metric: 'test_smape', format: 'percent', higherIsBetter: false },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Forecast R-squared',
      config: { metric: 'test_rsq', format: 'number', higherIsBetter: true },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Accuracy Metrics',
      config: { tableVariant: 'metrics_summary', columns: ['model', 'test_rmse', 'test_mae', 'test_mape'] },
      size: 'medium',
    },
  ];
}

function createTechnicalReportTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'chart',
      title: 'Residual Histogram',
      config: { chartVariant: 'residual_histogram' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Residual Q-Q Plot',
      config: { chartVariant: 'residual_qq' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Coefficients',
      config: { tableVariant: 'coefficients', columns: ['variable', 'coefficient', 'std_error', 'p_value', 'vif'] },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Metric Heatmap',
      config: { chartVariant: 'metric_heatmap' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Durbin-Watson',
      config: { metric: 'durbin_watson', format: 'number' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'AIC',
      config: { metric: 'aic', format: 'number', higherIsBetter: false },
      size: 'small',
    },
  ];
}

function createQuickSummaryTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Test RMSE',
      config: { metric: 'test_rmse', format: 'number', higherIsBetter: false },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Test R-squared',
      config: { metric: 'test_rsq', format: 'number', higherIsBetter: true },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Test MAPE',
      config: { metric: 'test_mape', format: 'percent', higherIsBetter: false },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Model Comparison',
      config: { chartVariant: 'model_comparison_bar', chartType: 'bar', dataField: 'test_rmse' },
      size: 'large',
    },
  ];
}

function createDataQualityReportTiles(distributionColumn?: string): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'table',
      title: 'Dataset Overview',
      config: { tableVariant: 'dataset_overview' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Distribution',
      config: distributionColumn
        ? { chartVariant: 'distribution_histogram', columnName: distributionColumn }
        : { chartVariant: 'distribution_histogram' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Correlation Heatmap',
      config: { chartVariant: 'correlation_heatmap' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Top Correlations',
      config: { chartVariant: 'top_correlations' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Missing Values',
      config: { chartVariant: 'missing_values' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Column Statistics',
      config: { tableVariant: 'column_statistics' },
      size: 'large',
    },
  ];
}

function createFullAnalysisTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'chart',
      title: 'Forecast vs Actuals',
      config: { chartVariant: 'forecast_vs_actuals', chartType: 'line', dataField: 'forecast' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Actual vs Fitted',
      config: { chartVariant: 'actual_vs_fitted_scatter' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Residual Histogram',
      config: { chartVariant: 'residual_histogram' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Coefficient Forest Plot',
      config: { chartVariant: 'coefficient_forest' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Full Model Comparison',
      config: { tableVariant: 'model_comparison_full' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Winner Podium',
      config: { chartVariant: 'winner_podium' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Grouped Metric Comparison',
      config: { chartVariant: 'metric_comparison_grouped', selectedMetrics: ['test_rmse', 'test_mae', 'test_rsq'] },
      size: 'medium',
    },
  ];
}

function createInteractiveReportTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'filter',
      title: 'Model Filter',
      config: { filterType: 'model', displayAs: 'checkbox_list', label: 'Models' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'filter',
      title: 'Split Filter',
      config: { filterType: 'split', displayAs: 'radio', label: 'Split' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'slicer',
      title: 'Date Range',
      config: { slicerType: 'date_range', label: 'Date Range' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Forecast vs Actuals',
      config: { chartVariant: 'forecast_vs_actuals', chartType: 'line', dataField: 'forecast' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Model Comparison',
      config: { chartVariant: 'model_comparison_bar', chartType: 'bar', dataField: 'test_rmse' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Metrics Summary',
      config: { tableVariant: 'metrics_summary', columns: ['model', 'test_rmse', 'test_mae', 'test_mape', 'test_rsq'] },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'RMSE',
      config: { metric: 'test_rmse', format: 'number', higherIsBetter: false },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'R-squared',
      config: { metric: 'test_rsq', format: 'number', higherIsBetter: true },
      size: 'small',
    },
  ];
}

function createGroupedReportTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'filter',
      title: 'Group Filter',
      config: { filterType: 'group', displayAs: 'dropdown', label: 'Group' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'filter',
      title: 'Model Filter',
      config: { filterType: 'model', displayAs: 'dropdown', label: 'Model' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Best Model',
      config: { metric: 'best_model', format: 'number' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Test RMSE',
      config: { metric: 'test_rmse', format: 'number', higherIsBetter: false },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Metrics by Group',
      config: { tableVariant: 'metrics_summary', columns: ['model', 'test_rmse', 'test_mae', 'test_rsq'] },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'RMSE by Model and Group',
      config: { chartVariant: 'model_comparison_bar', chartType: 'bar', dataField: 'test_rmse' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Forecast vs Actuals',
      config: { chartVariant: 'forecast_vs_actuals', chartType: 'line', dataField: 'forecast' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Metric Heatmap',
      config: { chartVariant: 'metric_heatmap' },
      size: 'large',
    },
  ];
}

function createResidualDiagnosticsTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'filter',
      title: 'Model Filter',
      config: { filterType: 'model', displayAs: 'dropdown', label: 'Model' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'metric_card',
      title: 'Durbin-Watson',
      config: { metric: 'durbin_watson', format: 'number' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Residuals vs Fitted',
      config: { chartVariant: 'residuals_vs_fitted', chartType: 'scatter' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Residual Q-Q Plot',
      config: { chartVariant: 'residual_qq' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Residual Histogram',
      config: { chartVariant: 'residual_histogram' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Residual Autocorrelation',
      config: { chartVariant: 'acf_plot' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Residuals',
      config: { tableVariant: 'residuals_table', columns: ['date', 'actuals', 'fitted', 'residuals'] },
      size: 'large',
    },
  ];
}

function createDriversReportTiles(): ReportTile[] {
  return [
    {
      id: generateId(),
      type: 'filter',
      title: 'Model Filter',
      config: { filterType: 'model', displayAs: 'dropdown', label: 'Model' },
      size: 'small',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Feature Importance',
      config: { chartVariant: 'feature_importance', chartType: 'bar' },
      size: 'medium',
    },
    {
      id: generateId(),
      type: 'chart',
      title: 'Coefficient Forest Plot',
      config: { chartVariant: 'coefficient_forest' },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Coefficients',
      config: { tableVariant: 'coefficients', columns: ['variable', 'coefficient', 'std_error', 'p_value', 'vif'] },
      size: 'large',
    },
    {
      id: generateId(),
      type: 'table',
      title: 'Feature Importance Table',
      config: { tableVariant: 'feature_importance', columns: ['variable', 'coefficient'] },
      size: 'medium',
    },
  ];
}

/** Values a template takes from the dataset in use. */
export interface TemplateDefaults {
  /** Column the Data Quality Report's Distribution tile starts on. */
  distributionColumn?: string;
}

function tilesForTemplate(template: TemplateName, defaults: TemplateDefaults = {}): ReportTile[] {
  switch (template) {
    case 'executive_summary':
      return createExecutiveSummaryTiles();
    case 'model_comparison':
      return createModelComparisonTiles();
    case 'forecast_report':
      return createForecastReportTiles();
    case 'technical_report':
      return createTechnicalReportTiles();
    case 'quick_summary':
      return createQuickSummaryTiles();
    case 'data_quality_report':
      return createDataQualityReportTiles(defaults.distributionColumn);
    case 'full_analysis':
      return createFullAnalysisTiles();
    case 'interactive_report':
      return createInteractiveReportTiles();
    case 'grouped_report':
      return createGroupedReportTiles();
    case 'residual_diagnostics':
      return createResidualDiagnosticsTiles();
    case 'drivers_report':
      return createDriversReportTiles();
    case 'blank':
    default:
      return [];
  }
}

function layoutForTiles(tiles: ReportTile[]): TileLayout[] {
  const layouts: TileLayout[] = [];
  let x = 0;
  let y = 0;
  const maxCols = 3;

  for (const tile of tiles) {
    const w = tile.size === 'full' ? 3 : tile.size === 'large' ? 3 : tile.size === 'medium' ? 2 : 1;
    const h = tile.size === 'large' || tile.size === 'full' ? 2 : 1;

    if (x + w > maxCols) {
      x = 0;
      y += 1;
    }

    layouts.push({ id: tile.id, x, y, w, h });
    x += w;

    if (x >= maxCols) {
      x = 0;
      y += h;
    }
  }

  return layouts;
}

// ============================================
// Store Interface
// ============================================

export interface ReportTileState {
  tiles: ReportTile[];
  layout: TileLayout[];
  activeTemplate: TemplateName;
  printMode: boolean;

  // Actions
  addTile: (tile: Omit<ReportTile, 'id'>) => string;
  removeTile: (id: string) => void;
  updateTile: (id: string, updates: Partial<Omit<ReportTile, 'id'>>) => void;
  reorderTiles: (fromIndex: number, toIndex: number) => void;
  resetLayout: () => void;
  applyTemplate: (template: TemplateName, defaults?: TemplateDefaults) => void;
  setPrintMode: (on: boolean) => void;
}

// ============================================
// Store
// ============================================

export const useReportTileStore = create<ReportTileState>()(
  persist(
    (set, _get) => ({
      tiles: [],
      layout: [],
      activeTemplate: 'blank',
      printMode: false,

      addTile: (tileData) => {
        const id = generateId();
        const tile: ReportTile = { ...tileData, id };
        set((state) => {
          const newTiles = [...state.tiles, tile];
          return {
            tiles: newTiles,
            layout: layoutForTiles(newTiles),
          };
        });
        return id;
      },

      removeTile: (id) => {
        // A filter belongs to its tile: without the tile nothing on the page
        // shows or clears it.
        useReportFilterStore.getState().clearFilter(id);
        set((state) => {
          const newTiles = state.tiles.filter((t) => t.id !== id);
          return {
            tiles: newTiles,
            layout: layoutForTiles(newTiles),
          };
        });
      },

      updateTile: (id, updates) => {
        if (updates.config) {
          const current = _get().tiles.find((t) => t.id === id);
          if (current && (current.type === 'filter' || current.type === 'slicer')) {
            // The stored selection was made for the old filter settings.
            useReportFilterStore.getState().clearFilter(id);
          }
        }
        set((state) => {
          const newTiles = state.tiles.map((t) =>
            t.id === id ? { ...t, ...updates } : t
          );
          const sizeChanged = updates.size !== undefined;
          return {
            tiles: newTiles,
            layout: sizeChanged ? layoutForTiles(newTiles) : state.layout,
          };
        });
      },

      reorderTiles: (fromIndex, toIndex) => {
        set((state) => {
          const newTiles = [...state.tiles];
          const [moved] = newTiles.splice(fromIndex, 1);
          newTiles.splice(toIndex, 0, moved);
          return {
            tiles: newTiles,
            layout: layoutForTiles(newTiles),
          };
        });
      },

      resetLayout: () => {
        set((state) => ({
          layout: layoutForTiles(state.tiles),
        }));
      },

      applyTemplate: (template, defaults) => {
        const tiles = tilesForTemplate(template, defaults);
        // The old tiles are gone, and their filters with them. The report's
        // group selection is not a tile and stays.
        useReportFilterStore.getState().clearTileFilters();
        set({
          tiles,
          layout: layoutForTiles(tiles),
          activeTemplate: template,
        });
      },

      setPrintMode: (on) => {
        set({ printMode: on });
      },
    }),
    {
      name: 'report-tile-storage',
    }
  )
);
