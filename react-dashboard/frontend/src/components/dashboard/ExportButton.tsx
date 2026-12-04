/**
 * ExportButton Component
 * Dropdown button for exporting dashboard data in various formats.
 * Opens an ExportDialog for the HTML snapshot export with chart selection.
 */

import { useState, useRef, useEffect } from 'react';
import { Download, FileText, Table, Loader2, ChevronDown, AlertCircle } from 'lucide-react';
import { useResultsStore, serverBacked } from '../../store/resultsStore';
import { exportDashboardSnapshot, exportCSV, exportHTML } from '../../api/export';
import { toast } from '../ui/toastStore';
import { ExportDialog } from './ExportDialog';
import type { ExportChartType } from '../../types';

export function ExportButton() {
  const [isOpen, setIsOpen] = useState(false);
  const [exporting, setExporting] = useState<string | null>(null);
  const [dialogOpen, setDialogOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);

  const activeResult = useResultsStore((s) => s.getActiveResult());

  // Close dropdown on outside click
  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node)) {
        setIsOpen(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  if (!activeResult) return null;

  const jobId = activeResult.jobId || activeResult.id;

  // BR1: HTML/snapshot/CSV exports are produced server-side from the stored job
  // (the backend re-renders charts and re-reads the persisted dataframes).
  // Imported results have no backend job, so all three would 404. Disable them
  // and explain, rather than firing requests that fail silently.
  const isServerBacked = serverBacked(activeResult);

  const handleOpenDialog = () => {
    if (!isServerBacked) {
      setIsOpen(false);
      toast.error(
        'Export is unavailable for imported results',
        'Server-rendered exports need a live backend job. Re-run the workflow (or open a result restored from history) to export.'
      );
      return;
    }
    setIsOpen(false);
    setDialogOpen(true);
  };

  const handleDialogExport = async (options: {
    title: string;
    charts: ExportChartType[];
    includeData: boolean;
  }) => {
    setExporting('snapshot');
    try {
      await exportDashboardSnapshot({
        job_id: jobId,
        include_charts: options.charts.length > 0,
        include_data: options.includeData,
        title: options.title,
        charts: options.charts.length > 0 ? options.charts : undefined,
      });
      toast.success('Dashboard snapshot downloaded');
    } catch (err) {
      toast.error(`Export failed: ${err instanceof Error ? err.message : 'Unknown error'}`);
      throw err;
    } finally {
      setExporting(null);
    }
  };

  const handleExportCSV = async () => {
    if (!isServerBacked) {
      setIsOpen(false);
      toast.error(
        'Export is unavailable for imported results',
        'CSV export reads the persisted dataframe on the backend, which an imported result does not have. Re-run the workflow to export.'
      );
      return;
    }
    setExporting('csv');
    setIsOpen(false);
    try {
      await exportCSV({
        data_id: jobId,
        format: 'csv',
        options: { table: 'outputs' },
      });
      toast.success('CSV data downloaded');
    } catch (err) {
      toast.error(`CSV export failed: ${err instanceof Error ? err.message : 'Unknown error'}`);
    } finally {
      setExporting(null);
    }
  };

  const handleExportHTML = async () => {
    if (!isServerBacked) {
      setIsOpen(false);
      toast.error(
        'Export is unavailable for imported results',
        'The HTML report is rendered server-side from the stored job. Re-run the workflow (or open a result restored from history) to export.'
      );
      return;
    }
    setExporting('html');
    setIsOpen(false);
    try {
      await exportHTML({
        workflow_id: jobId,
        title: activeResult.name || 'Model Report',
      });
      toast.success('HTML report downloaded');
    } catch (err) {
      toast.error(`HTML export failed: ${err instanceof Error ? err.message : 'Unknown error'}`);
    } finally {
      setExporting(null);
    }
  };

  const isExporting = exporting !== null;

  return (
    <>
      <div className="relative" ref={dropdownRef}>
        <button
          onClick={() => setIsOpen(!isOpen)}
          disabled={isExporting}
          className="shell-hit flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium
            bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]
            hover:bg-[color-mix(in_srgb,var(--accent-text)_30%,transparent)] hover:border-[color-mix(in_srgb,var(--accent-text)_50%,transparent)]
            disabled:opacity-50 disabled:cursor-not-allowed
            transition-colors"
          title="Export dashboard"
        >
          {isExporting ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Download className="w-4 h-4" />
          )}
          <span className="results-export-label hidden sm:inline">Export</span>
          <ChevronDown className="w-3 h-3" />
        </button>

        {isOpen && (
          <div
            className="absolute right-0 top-full mt-2 w-64 z-[var(--z-dropdown)]
              bg-[var(--bg-secondary)] border border-[var(--border-primary)]
              rounded-xl shadow-xl overflow-hidden"
          >
            <div className="p-2">
              {/* BR1: explicit notice for imported results (no backend job). */}
              {!isServerBacked && (
                <div className="flex items-start gap-2 px-3 py-2 mb-1 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
                  <AlertCircle className="w-4 h-4 text-[var(--warning)] shrink-0 mt-0.5" />
                  <p className="text-xs text-[var(--warning-text)]">
                    Server-rendered exports are unavailable for imported results.
                    Re-run the workflow to export.
                  </p>
                </div>
              )}
              <button
                onClick={handleOpenDialog}
                disabled={!isServerBacked}
                className="shell-hit flex w-full items-center gap-3 rounded-lg px-3 py-2.5
                  text-left text-sm text-[var(--text-primary)]
                  hover:bg-[var(--bg-hover)] transition-colors
                  disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-transparent"
              >
                <FileText className="w-4 h-4 text-[var(--accent-text)] flex-shrink-0" />
                <div>
                  <div className="font-medium">Dashboard (HTML)</div>
                  <div className="text-xs text-[var(--text-muted)]">
                    Charts + metrics, choose what to include
                  </div>
                </div>
              </button>

              <div className="my-1 border-t border-[var(--border-primary)]" />

              <button
                onClick={handleExportCSV}
                disabled={!isServerBacked}
                className="shell-hit flex w-full items-center gap-3 rounded-lg px-3 py-2.5
                  text-left text-sm text-[var(--text-primary)]
                  hover:bg-[var(--bg-hover)] transition-colors
                  disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-transparent"
              >
                <Table className="w-4 h-4 text-[var(--warning)] flex-shrink-0" />
                <div>
                  <div className="font-medium">Export Data (CSV)</div>
                  <div className="text-xs text-[var(--text-muted)]">
                    Raw outputs as CSV file
                  </div>
                </div>
              </button>

              <button
                onClick={handleExportHTML}
                disabled={!isServerBacked}
                className="shell-hit flex w-full items-center gap-3 rounded-lg px-3 py-2.5
                  text-left text-sm text-[var(--text-primary)]
                  hover:bg-[var(--bg-hover)] transition-colors
                  disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-transparent"
              >
                <FileText className="w-4 h-4 text-[var(--info)] flex-shrink-0" />
                <div>
                  <div className="font-medium">Report (HTML)</div>
                  <div className="text-xs text-[var(--text-muted)]">
                    Tabular report without charts
                  </div>
                </div>
              </button>
            </div>
          </div>
        )}
      </div>

      <ExportDialog
        isOpen={dialogOpen}
        onClose={() => setDialogOpen(false)}
        onExport={handleDialogExport}
        defaultTitle={activeResult.name || 'Dashboard Snapshot'}
      />
    </>
  );
}
