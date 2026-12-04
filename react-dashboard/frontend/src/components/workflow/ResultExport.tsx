/**
 * Result Export Component
 * Export results to JSON, CSV (bundle), or HTML Summary.
 *
 * UX-4: Extended export formats:
 *   - JSON (existing): full result data as JSON
 *   - CSV  (new):      triggers 3 separate CSV downloads (outputs, stats, coefficients)
 *   - HTML (new):      downloads a standalone readable HTML summary page
 */

import { useState } from 'react';
import { Download, FileJson, FileSpreadsheet, FileText, ChevronDown, Check } from 'lucide-react';
import { clsx } from 'clsx';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Button } from '../ui/Button';
import { Badge } from '../ui/Badge';
import { Switch } from '../ui/Switch';
import { toast } from '../ui/toastStore';

export interface ExportFormat {
  id: string;
  name: string;
  extension: string;
  icon: React.ComponentType<{ className?: string }>;
  description: string;
}

const EXPORT_FORMATS: ExportFormat[] = [
  {
    id: 'json',
    name: 'JSON',
    extension: '.json',
    icon: FileJson,
    description: 'Full result data as JSON, for programmatic use',
  },
  {
    id: 'csv',
    name: 'CSV',
    extension: '.csv',
    icon: FileSpreadsheet,
    description: 'Three CSVs: outputs, stats, and coefficients',
  },
  {
    id: 'html',
    name: 'HTML',
    extension: '.html',
    icon: FileText,
    description: 'Standalone readable summary page',
  },
];

export interface ExportableData {
  id: string;
  name: string;
  description: string;
  data: Record<string, unknown>[] | object;
  rowCount?: number;
}

export interface ResultExportProps {
  exports: ExportableData[];
  workflowName?: string;
}

// ============================================
// Helper: download a file
// ============================================

function downloadFile(content: string, filename: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// ============================================
// Helper: array of objects → CSV string
// ============================================

function arrayToCSV(data: Record<string, unknown>[]): string {
  if (data.length === 0) return '';
  const headers = Object.keys(data[0]);
  const rows = data.map((row) =>
    headers
      .map((h) => {
        const val = row[h];
        if (val === null || val === undefined) return '';
        const str = String(val);
        if (str.includes(',') || str.includes('"') || str.includes('\n')) {
          return `"${str.replace(/"/g, '""')}"`;
        }
        return str;
      })
      .join(',')
  );
  return [headers.join(','), ...rows].join('\n');
}

// ============================================
// Helper: build HTML summary
// ============================================

function buildHTMLSummary(
  exports: ExportableData[],
  workflowName: string,
  includeMetadata: boolean,
): string {
  const timestamp = new Date().toLocaleString();

  // Render a simple HTML table from an array of objects
  function renderTable(rows: Record<string, unknown>[], maxRows = 100): string {
    if (rows.length === 0) return '<p class="empty">No data available.</p>';
    const displayed = rows.slice(0, maxRows);
    const headers = Object.keys(displayed[0]);
    const headerCells = headers.map((h) => `<th>${h}</th>`).join('');
    const bodyRows = displayed.map((row) => {
      const cells = headers
        .map((h) => {
          const val = row[h];
          if (val === null || val === undefined) return '<td>-</td>';
          const str = String(val);
          return `<td>${str.length > 60 ? str.slice(0, 57) + '…' : str}</td>`;
        })
        .join('');
      return `<tr>${cells}</tr>`;
    });
    const note =
      rows.length > maxRows
        ? `<p class="note">Showing first ${maxRows} of ${rows.length} rows.</p>`
        : '';
    return `<table><thead><tr>${headerCells}</tr></thead><tbody>${bodyRows.join('')}</tbody></table>${note}`;
  }

  const sections = exports
    .map((item) => {
      const rows = Array.isArray(item.data)
        ? (item.data as Record<string, unknown>[])
        : Object.entries(item.data as Record<string, unknown>).map(([k, v]) => ({ key: k, value: String(v) }));
      return `
    <section>
      <h2>${item.name}</h2>
      <p class="description">${item.description}${item.rowCount ? ` (${item.rowCount.toLocaleString()} rows)` : ''}</p>
      ${renderTable(rows)}
    </section>`;
    })
    .join('\n');

  const metaSection = includeMetadata
    ? `<div class="meta">
        <strong>Workflow:</strong> ${workflowName} &nbsp;|&nbsp;
        <strong>Generated:</strong> ${timestamp} &nbsp;|&nbsp;
        <strong>Datasets:</strong> ${exports.length}
      </div>`
    : '';

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${workflowName} — Model Results Summary</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; line-height: 1.5; max-width: 1400px; margin: 0 auto; padding: 24px; background: #f8fafc; color: #1e293b; }
    h1 { color: #065f46; margin-bottom: 4px; }
    h2 { color: #047857; border-bottom: 2px solid #d1fae5; padding-bottom: 8px; margin-top: 40px; }
    .meta { background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 6px; padding: 10px 16px; font-size: 13px; color: #065f46; margin-bottom: 24px; }
    section { background: white; border-radius: 8px; padding: 24px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
    .description { font-size: 13px; color: #64748b; margin-top: 0; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }
    th { background: #f1f5f9; text-align: left; padding: 8px 10px; font-weight: 600; color: #475569; border-bottom: 2px solid #e2e8f0; white-space: nowrap; }
    td { padding: 6px 10px; border-bottom: 1px solid #f1f5f9; vertical-align: top; }
    tr:hover td { background: #f8fafc; }
    .empty { color: #94a3b8; font-style: italic; }
    .note { font-size: 12px; color: #94a3b8; margin-top: 6px; }
    footer { text-align: center; color: #94a3b8; font-size: 12px; margin-top: 40px; padding-top: 16px; border-top: 1px solid #e2e8f0; }
  </style>
</head>
<body>
  <h1>${workflowName} — Model Results Summary</h1>
  ${metaSection}
  ${sections}
  <footer>Generated by py-tidymodels Dashboard &middot; ${timestamp}</footer>
</body>
</html>`;
}

// ============================================
// Main Component
// ============================================

export function ResultExport({ exports, workflowName = 'results' }: ResultExportProps) {
  const [isExpanded, setIsExpanded] = useState(false);
  const [selectedFormat, setSelectedFormat] = useState<'json' | 'csv' | 'html'>('json');
  const [selectedExports, setSelectedExports] = useState<string[]>(exports.map((e) => e.id));
  const [includeMetadata, setIncludeMetadata] = useState(true);

  const toggleExport = (id: string) => {
    if (selectedExports.includes(id)) {
      setSelectedExports(selectedExports.filter((e) => e !== id));
    } else {
      setSelectedExports([...selectedExports, id]);
    }
  };

  // ---- Per-item export ----
  const handleExport = (exportItem: ExportableData) => {
    const rows = Array.isArray(exportItem.data)
      ? (exportItem.data as Record<string, unknown>[])
      : Object.entries(exportItem.data as Record<string, unknown>).map(([k, v]) => ({ key: k, value: String(v) }));

    if (selectedFormat === 'json') {
      let data: object = exportItem.data;
      if (includeMetadata) {
        data = {
          metadata: {
            exportedAt: new Date().toISOString(),
            workflowName,
            dataName: exportItem.name,
            rowCount: rows.length,
          },
          data: exportItem.data,
        };
      }
      downloadFile(JSON.stringify(data, null, 2), `${workflowName}_${exportItem.id}.json`, 'application/json');
      toast.success('Exported!', `${exportItem.name} saved as JSON`);

    } else if (selectedFormat === 'csv') {
      downloadFile(arrayToCSV(rows), `${workflowName}_${exportItem.id}.csv`, 'text/csv');
      toast.success('Exported!', `${exportItem.name} saved as CSV`);

    } else if (selectedFormat === 'html') {
      // Single-item HTML summary
      const html = buildHTMLSummary([exportItem], workflowName, includeMetadata);
      downloadFile(html, `${workflowName}_${exportItem.id}.html`, 'text/html');
      toast.success('Exported!', `${exportItem.name} saved as HTML`);
    }
  };

  // ---- Bulk export ("Export Selected") ----
  const handleExportAll = () => {
    const selectedItems = exports.filter((e) => selectedExports.includes(e.id));

    if (selectedFormat === 'html') {
      // One combined HTML file
      const html = buildHTMLSummary(selectedItems, workflowName, includeMetadata);
      downloadFile(html, `${workflowName}_summary.html`, 'text/html');
      toast.success('Exported!', `HTML summary saved (${selectedItems.length} datasets)`);

    } else {
      // JSON or CSV: download each item individually
      selectedItems.forEach((item) => handleExport(item));
    }
  };

  return (
    <Card>
      <CardHeader
        onClick={() => setIsExpanded(!isExpanded)}
        className="cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
      >
        <div className="flex items-center gap-2 flex-1">
          <Download className="w-4 h-4" />
          <span>Export Results</span>
          <Badge variant="outline" size="sm">
            {exports.length} available
          </Badge>
        </div>
        <ChevronDown
          className={clsx('w-4 h-4 transition-transform', isExpanded && 'rotate-180')}
        />
      </CardHeader>

      {isExpanded && (
        <CardContent className="space-y-4">
          {/* Format Selection */}
          <div className="space-y-2">
            <label className="text-sm text-[var(--text-muted)]">Export Format</label>
            <div className="flex gap-2 flex-wrap">
              {EXPORT_FORMATS.map((format) => {
                const Icon = format.icon;
                const isSelected = selectedFormat === format.id;
                return (
                  <button
                    key={format.id}
                    type="button"
                    onClick={() => setSelectedFormat(format.id as 'json' | 'csv' | 'html')}
                    title={format.description}
                    className={clsx(
                      'flex items-center gap-2 px-3 py-2 rounded-lg transition-colors text-sm',
                      isSelected
                        ? 'bg-[color-mix(in_srgb,var(--primary)_20%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                        : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-secondary)] border border-transparent'
                    )}
                  >
                    <Icon className="w-4 h-4" />
                    {format.name}
                  </button>
                );
              })}
            </div>
            {/* Format description */}
            <p className="text-xs text-[var(--text-muted)]">
              {EXPORT_FORMATS.find((f) => f.id === selectedFormat)?.description}
            </p>
          </div>

          {/* Options */}
          {(selectedFormat === 'json' || selectedFormat === 'html') && (
            <div className="flex items-center justify-between p-3 rounded-lg bg-[var(--bg-tertiary)]">
              <label className="text-sm text-[var(--text-secondary)]">Include Metadata</label>
              <Switch
                checked={includeMetadata}
                onChange={setIncludeMetadata}
                size="sm"
                aria-label="Include metadata"
              />
            </div>
          )}

          {selectedFormat === 'csv' && (
            <div className="px-3 py-2 rounded-lg bg-[var(--bg-tertiary)] text-xs text-[var(--text-muted)]">
              Each selected dataset will be downloaded as a separate <code>.csv</code> file.
            </div>
          )}

          {/* Available Exports */}
          <div className="space-y-2">
            <label className="text-sm text-[var(--text-muted)]">Data to Export</label>
            <div className="space-y-2">
              {exports.map((exportItem) => {
                const isSelected = selectedExports.includes(exportItem.id);
                return (
                  <div
                    key={exportItem.id}
                    className={clsx(
                      'flex items-center gap-3 p-3 rounded-lg border transition-colors cursor-pointer',
                      isSelected
                        ? 'bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                        : 'bg-[var(--bg-secondary)] border-[var(--border-primary)]'
                    )}
                    onClick={() => toggleExport(exportItem.id)}
                  >
                    <div
                      className={clsx(
                        'w-5 h-5 rounded border flex items-center justify-center flex-shrink-0',
                        isSelected
                          ? 'bg-[var(--primary)] border-[var(--primary)]'
                          : 'border-[var(--border-secondary)]'
                      )}
                    >
                      {isSelected && <Check className="w-3 h-3 text-[var(--on-primary)]" />}
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-[var(--text-primary)]">
                          {exportItem.name}
                        </span>
                        {exportItem.rowCount !== undefined && (
                          <Badge variant="outline" size="sm">
                            {exportItem.rowCount.toLocaleString()} rows
                          </Badge>
                        )}
                      </div>
                      <p className="text-xs text-[var(--text-muted)] truncate">{exportItem.description}</p>
                    </div>
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleExport(exportItem);
                      }}
                      title={`Download as ${selectedFormat.toUpperCase()}`}
                    >
                      <Download className="w-4 h-4" />
                    </Button>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Export All Button */}
          <div className="flex justify-end">
            <Button
              onClick={handleExportAll}
              disabled={selectedExports.length === 0}
              variant="primary"
            >
              <Download className="w-4 h-4 mr-2" />
              {selectedFormat === 'html' ? 'Download HTML Summary' : `Export Selected (${selectedExports.length})`}
            </Button>
          </div>
        </CardContent>
      )}
    </Card>
  );
}

// ============================================
// Quick Export Buttons
// ============================================
export interface QuickExportProps {
  data: Record<string, unknown>[] | object;
  filename: string;
  label?: string;
}

export function QuickExportButtons({ data, filename, label: _label = 'Export' }: QuickExportProps) {
  const exportAsCSV = () => {
    let csvData: Record<string, unknown>[];
    if (!Array.isArray(data)) {
      csvData = Object.entries(data).map(([key, value]) => ({ key, value: String(value) }));
    } else {
      csvData = data as Record<string, unknown>[];
    }

    if (csvData.length === 0) return;

    const content = arrayToCSV(csvData);
    const blob = new Blob([content], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${filename}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success('Exported!', 'CSV file saved');
  };

  const exportAsJSON = () => {
    const content = JSON.stringify(data, null, 2);
    const blob = new Blob([content], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${filename}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success('Exported!', 'JSON file saved');
  };

  return (
    <div className="flex gap-1">
      <Button variant="ghost" size="sm" onClick={exportAsCSV} title="Export as CSV">
        <FileSpreadsheet className="w-4 h-4" />
      </Button>
      <Button variant="ghost" size="sm" onClick={exportAsJSON} title="Export as JSON">
        <FileJson className="w-4 h-4" />
      </Button>
    </div>
  );
}
