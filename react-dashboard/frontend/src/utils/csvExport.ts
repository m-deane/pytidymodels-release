/**
 * CSV Export Utility
 * Converts data arrays to CSV and triggers browser download
 */

import { rankingBasisFromKey } from './modelRanking';

export interface CSVExportOptions {
  filename?: string;
  includeHeaders?: boolean;
  delimiter?: string;
}

/**
 * Escapes a value for CSV format
 */
function escapeCSVValue(value: unknown): string {
  if (value === null || value === undefined) {
    return '';
  }

  const stringValue = String(value);

  // If the value contains commas, quotes, or newlines, wrap in quotes and escape internal quotes
  if (stringValue.includes(',') || stringValue.includes('"') || stringValue.includes('\n')) {
    return `"${stringValue.replace(/"/g, '""')}"`;
  }

  return stringValue;
}

/**
 * Converts an array of objects to CSV string
 */
export function objectsToCSV<T extends Record<string, unknown>>(
  data: T[],
  options: CSVExportOptions = {}
): string {
  const { includeHeaders = true, delimiter = ',' } = options;

  if (data.length === 0) {
    return '';
  }

  // Get all unique keys from all objects
  const headers = Array.from(
    new Set(data.flatMap((obj) => Object.keys(obj)))
  );

  const lines: string[] = [];

  // Add header row
  if (includeHeaders) {
    lines.push(headers.map(escapeCSVValue).join(delimiter));
  }

  // Add data rows
  for (const obj of data) {
    const row = headers.map((header) => escapeCSVValue(obj[header]));
    lines.push(row.join(delimiter));
  }

  return lines.join('\n');
}

/**
 * Triggers a browser download of a CSV file
 */
export function downloadCSV(csvContent: string, filename: string): void {
  // Add BOM for Excel UTF-8 compatibility
  const bom = '\uFEFF';
  const blob = new Blob([bom + csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);

  const link = document.createElement('a');
  link.setAttribute('href', url);
  link.setAttribute('download', filename);
  link.style.visibility = 'hidden';

  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);

  URL.revokeObjectURL(url);
}

/**
 * Exports an array of objects to CSV and triggers download
 */
export function exportToCSV<T extends Record<string, unknown>>(
  data: T[],
  filename: string,
  options: CSVExportOptions = {}
): void {
  const csvContent = objectsToCSV(data, options);
  const fullFilename = filename.endsWith('.csv') ? filename : `${filename}.csv`;
  downloadCSV(csvContent, fullFilename);
}

/**
 * Format model stats for CSV export
 */
export interface ModelStatsForExport {
  rank: number;
  model_id: string;
  model: string;
  wflow_id: string;
  group?: string;
  formula?: string;
  train_rmse?: number;
  train_mae?: number;
  train_smape?: number;
  train_rsq?: number;
  test_rmse?: number | null;
  test_mae?: number | null;
  test_smape?: number | null;
  test_rsq?: number | null;
  durbin_watson?: number;
  max_p_value?: number;
  max_vif?: number;
  rank_score: number;
  /** What the rank was computed on, for example `composite_test`. */
  rank_metric?: string;
  /** The fields the row's rank score averages. */
  rank_metrics_used?: string[];
}

/**
 * Export model comparison results to CSV
 */
export function exportModelComparisonToCSV(
  modelStats: ModelStatsForExport[],
  filename: string = 'model_comparison'
): void {
  // Format for export - select and order columns
  const exportData = modelStats.map((stats) => ({
    Rank: stats.rank > 0 ? stats.rank : '',
    'Ranked On': rankingBasisFromKey(stats.rank_metric, stats.rank_metrics_used)?.caption ?? '',
    'Rank Score': Number.isFinite(stats.rank_score) ? stats.rank_score : '',
    'Model ID': stats.model_id,
    Model: stats.model,
    Workflow: stats.wflow_id,
    Group: stats.group || '',
    Formula: stats.formula || '',
    'Train RMSE': stats.train_rmse?.toFixed(4) || '',
    'Train MAE': stats.train_mae?.toFixed(4) || '',
    'Train SMAPE': stats.train_smape?.toFixed(2) || '',
    'Train R²': stats.train_rsq?.toFixed(4) || '',
    'Test RMSE': stats.test_rmse?.toFixed(4) || '',
    'Test MAE': stats.test_mae?.toFixed(4) || '',
    'Test SMAPE': stats.test_smape?.toFixed(2) || '',
    'Test R²': stats.test_rsq?.toFixed(4) || '',
    'Durbin-Watson': stats.durbin_watson?.toFixed(4) || '',
    'Max P-Value': stats.max_p_value?.toFixed(4) || '',
    'Max VIF': stats.max_vif?.toFixed(2) || '',
  }));

  const timestamp = new Date().toISOString().split('T')[0];
  exportToCSV(exportData, `${filename}_${timestamp}`);
}

/**
 * Export outputs/predictions to CSV
 */
export interface OutputsForExport {
  date?: string;
  actuals: number;
  fitted: number;
  forecast?: number;
  residuals: number;
  split: string;
  model: string;
  wflow_id: string;
  group?: string;
  model_id: string;
}

/** Four decimals, or an empty cell for a missing (null, undefined, NaN) value. */
function fixedOrBlank(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : '';
}

export function exportOutputsToCSV(
  outputs: OutputsForExport[],
  filename: string = 'model_outputs'
): void {
  const exportData = outputs.map((o) => ({
    Date: o.date || '',
    Actuals: fixedOrBlank(o.actuals),
    Fitted: fixedOrBlank(o.fitted),
    Forecast: fixedOrBlank(o.forecast),
    Residuals: fixedOrBlank(o.residuals),
    Split: o.split,
    Model: o.model,
    Workflow: o.wflow_id,
    Group: o.group || '',
    'Model ID': o.model_id,
  }));

  const timestamp = new Date().toISOString().split('T')[0];
  exportToCSV(exportData, `${filename}_${timestamp}`);
}

/**
 * Export coefficients to CSV
 */
export interface CoefficientsForExport {
  variable: string;
  coefficient: number;
  std_error?: number;
  t_stat?: number;
  p_value?: number | null;
  vif?: number | null;
  model: string;
  wflow_id: string;
  group?: string;
  model_id: string;
}

export function exportCoefficientsToCSV(
  coefficients: CoefficientsForExport[],
  filename: string = 'model_coefficients'
): void {
  const exportData = coefficients.map((c) => ({
    Variable: c.variable,
    Coefficient: c.coefficient?.toFixed(6) || '',
    'Std Error': c.std_error?.toFixed(6) || '',
    't-Statistic': c.t_stat?.toFixed(4) || '',
    'P-Value': c.p_value?.toFixed(4) || '',
    VIF: c.vif?.toFixed(2) || '',
    Model: c.model,
    Workflow: c.wflow_id,
    Group: c.group || '',
    'Model ID': c.model_id,
  }));

  const timestamp = new Date().toISOString().split('T')[0];
  exportToCSV(exportData, `${filename}_${timestamp}`);
}
