/**
 * Export API Client
 * Handles data export, report generation, and dashboard snapshots
 *
 * MC5: Export Format Audit (2026-02-25)
 * ======================================
 * Working formats:
 *   - CSV:   Full support, direct file download
 *   - JSON:  Full support, direct file download
 *   - HTML:  Full support, self-contained with Plotly CDN + emerald theme (MC2)
 *   - Dashboard Snapshot: Full support, mirrors live dashboard layout
 *   - Chart: Full support (png/svg/html per chart)
 *
 * Partial/Stub formats:
 *   - PDF:   Returns JSON structure (needs reportlab for actual PDF rendering)
 *   - PPTX:  Returns JSON structure (needs python-pptx for actual PPTX rendering)
 *   - Parquet: Full support if pyarrow is installed on backend
 */

import type {
  ExportRequest,
  ReportRequest,
  ExportResult,
  DashboardSnapshotRequest,
  ChartExportRequest,
} from '../types';
import { API_BASE_URL, apiFetch, errorFromResponse, fetchApi } from './client';

async function downloadFile(
  endpoint: string,
  options: RequestInit = {}
): Promise<Blob> {
  const url = `${API_BASE_URL}${endpoint}`;

  const response = await apiFetch(url, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
  });

  if (!response.ok) {
    throw await errorFromResponse(response, { fallback: 'Download failed' });
  }

  return response.blob();
}

/**
 * Helper function to trigger browser download of a blob
 */
function triggerDownload(blob: Blob, filename: string): void {
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.URL.revokeObjectURL(url);
}

// ============================================
// Data Export
// ============================================

export async function exportCSV(request: ExportRequest): Promise<void> {
  const blob = await downloadFile('/export/csv', {
    method: 'POST',
    body: JSON.stringify(request),
  });

  const filename = `export_${request.data_id}.csv`;
  triggerDownload(blob, filename);
}

export async function exportJSON(request: ExportRequest): Promise<void> {
  const blob = await downloadFile('/export/json', {
    method: 'POST',
    body: JSON.stringify(request),
  });

  const filename = `export_${request.data_id}.json`;
  triggerDownload(blob, filename);
}

export async function exportParquet(request: ExportRequest): Promise<void> {
  const blob = await downloadFile('/export/parquet', {
    method: 'POST',
    body: JSON.stringify(request),
  });

  const filename = `export_${request.data_id}.parquet`;
  triggerDownload(blob, filename);
}

// ============================================
// Report Generation
// ============================================

export async function exportPDF(request: ReportRequest): Promise<ExportResult> {
  return fetchApi('/export/pdf', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function exportPPTX(request: ReportRequest): Promise<ExportResult> {
  return fetchApi('/export/pptx', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function exportHTML(request: ReportRequest): Promise<void> {
  const blob = await downloadFile('/export/html', {
    method: 'POST',
    body: JSON.stringify(request),
  });

  const filename = `report_${request.workflow_id}.html`;
  triggerDownload(blob, filename);
}

// ============================================
// Dashboard Snapshot
// ============================================

export async function exportDashboardSnapshot(request: DashboardSnapshotRequest): Promise<void> {
  const blob = await downloadFile('/export/dashboard-snapshot', {
    method: 'POST',
    body: JSON.stringify(request),
  });

  const filename = `dashboard_${request.job_id}.html`;
  triggerDownload(blob, filename);
}

// ============================================
// Chart Export
// ============================================

export async function exportChart(request: ChartExportRequest): Promise<void> {
  const blob = await downloadFile('/export/chart', {
    method: 'POST',
    body: JSON.stringify(request),
  });

  const ext = request.format || 'html';
  const filename = `${request.chart_type}_${request.job_id}.${ext}`;
  triggerDownload(blob, filename);
}

// ============================================
// File Download
// ============================================

export async function downloadExportedFile(filename: string): Promise<void> {
  const blob = await downloadFile(`/export/download/${filename}`);
  triggerDownload(blob, filename);
}
