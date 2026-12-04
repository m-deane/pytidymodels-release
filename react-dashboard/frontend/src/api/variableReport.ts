/**
 * One-page EDA pack for a column of an uploaded file.
 * The backend writes the HTML; this only builds the download URL.
 */

export interface VariableReportQuery {
  variable: string;
  target?: string | null;
  dateColumn?: string | null;
  groupColumn?: string | null;
  format?: 'html' | 'pdf';
}

export const PDF_REPORT_HINT =
  'PDF needs the report extra (pip install -e ".[report]") and the Pango system libraries.';

export function variableReportPath(fileId: string, query: VariableReportQuery): string {
  const params = new URLSearchParams();
  params.set('var', query.variable);
  if (query.target) params.set('target', query.target);
  if (query.dateColumn) params.set('date_col', query.dateColumn);
  if (query.groupColumn) params.set('group_col', query.groupColumn);
  if (query.format) params.set('format', query.format);
  return `/data/variable-report/${encodeURIComponent(fileId)}?${params.toString()}`;
}
