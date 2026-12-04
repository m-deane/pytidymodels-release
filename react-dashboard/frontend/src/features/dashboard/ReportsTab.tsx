/**
 * ReportsTab - Dashboard tab for configurable report tiles.
 * Provides template gallery, tile grid with edit modal, and multi-format export.
 * Includes print-friendly mode toggle for clean output.
 *
 * ME-1: Re-enabled with template gallery, multi-format export (HTML, PDF, PPTX),
 * and preview before export.
 */

import { useEffect, useMemo, useRef, useState } from 'react';
import {
  FileText,
  Download,
  Loader2,
  Layout,
  Printer,
  ChevronDown,
  Globe,
  Layers,
} from 'lucide-react';
import { TileGrid } from '../../components/reports/TileGrid';
import { TemplateGallery } from '../../components/reports/TemplateGallery';
import { useReportTileStore, type TemplateName } from '../../store/reportTileStore';
import { useResultsStore, serverBacked } from '../../store/resultsStore';
import { useRunIdentityStore } from '../../store/runIdentityStore';
import { runIdentityText } from '../experiments/runIdentity';
import { REPORTS_GROUP_FILTER_ID, useReportFilterStore } from '../../store/reportFilterStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { defaultDistributionColumn } from '../../components/reports/datasetProfile';
import { isUngroupedLabel } from './modelDetailsHelpers';
import { buildReportExport, downloadReportFile } from '../../components/reports/reportExport';
import { toast } from '../../components/ui/toastStore';
import { htmlExportFailureNotice } from './reportExportMessages';

// The group selector writes the report's group entry in the filter store
// (REPORTS_GROUP_FILTER_ID). Every tile applies every entry of that store, and
// a group filter tile reads and writes the same entry, so the report has one
// group selection.

/** Value of the selector while a group filter tile holds several groups. */
const SEVERAL_GROUPS = '__several__';

// Both formats are made in the browser from the report on screen, so both
// work for any active result, imported ones included. 'html' is a file holding
// the report's own tiles; 'pdf' is the print flow (browser "Save as PDF").
// PPTX was removed: the backend route is a stub (writes a .pptx.json, not a
// real deck) and python-pptx is not a dependency, so advertising it misled.
type ExportFormat = 'html' | 'pdf';

const EXPORT_FORMATS: { value: ExportFormat; label: string; icon: typeof Globe; description: string }[] = [
  { value: 'html', label: 'HTML', icon: Globe, description: 'One file holding this report: its tiles, in this order, with each chart as an image' },
  { value: 'pdf', label: 'PDF (Print)', icon: Printer, description: 'Opens the print view — choose "Save as PDF" in your browser' },
];

export function ReportsTab() {
  const { activeTemplate, applyTemplate, tiles, setPrintMode } = useReportTileStore();
  const activeResult = useResultsStore((s) => s.getActiveResult());
  const setFilter = useReportFilterStore((s) => s.setFilter);
  const clearFilter = useReportFilterStore((s) => s.clearFilter);
  const groupFilter = useReportFilterStore((s) => s.filters[REPORTS_GROUP_FILTER_ID]);
  const bindResult = useReportFilterStore((s) => s.bindResult);
  const selectedFile = useWorkflowStore((s) => s.getSelectedFile());
  const outcomeColumn = useWorkflowStore((s) => s.dataConfig.outcomeColumn);
  const [exporting, setExporting] = useState(false);
  const [showGallery, setShowGallery] = useState(true);
  const [showExportMenu, setShowExportMenu] = useState(false);
  const exportMenuRef = useRef<HTMLDivElement>(null);

  // H-P1-70: close on any pointerdown (or Escape) outside the menu.
  useEffect(() => {
    if (!showExportMenu) return;
    const onPointerDown = (event: PointerEvent) => {
      if (exportMenuRef.current && !exportMenuRef.current.contains(event.target as Node)) {
        setShowExportMenu(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setShowExportMenu(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [showExportMenu]);

  // Same source as Model Details: distinct group values from the fitted result.
  // One surviving group still gets the selector so the HTML export can be scoped
  // to that series. A run without groups carries the label "global" (or "-"),
  // which is not a group, so the control stays hidden.
  const availableGroups = useMemo(
    () => (activeResult?.filterOptions?.groups ?? []).filter((g) => !isUngroupedLabel(g)),
    [activeResult],
  );
  const isGrouped = availableGroups.length >= 1;
  const selectedGroups = useMemo(() => groupFilter?.selectedValues ?? [], [groupFilter]);
  // One group scopes the HTML export; several (from a group filter tile) do not.
  const selectedGroup = selectedGroups.length === 1 ? selectedGroups[0] : '';

  // Tile filters belong to the run they were set on.
  const activeResultId = activeResult?.id ?? null;
  useEffect(() => {
    bindResult(activeResultId);
  }, [activeResultId, bindResult]);

  // When the loaded result changes (or stops being grouped), drop a stale
  // group selection so a group from a previous result can't silently filter
  // a different — or ungrouped — one to empty.
  useEffect(() => {
    if (!isGrouped) {
      if (groupFilter) clearFilter(REPORTS_GROUP_FILTER_ID);
      return;
    }
    const kept = selectedGroups.filter((g) => availableGroups.includes(g));
    if (kept.length === selectedGroups.length) return;
    if (kept.length === 0) {
      clearFilter(REPORTS_GROUP_FILTER_ID);
    } else {
      setFilter(REPORTS_GROUP_FILTER_ID, {
        tileId: REPORTS_GROUP_FILTER_ID,
        filterType: 'group',
        selectedValues: kept,
      });
    }
  }, [isGrouped, availableGroups, selectedGroups, groupFilter, clearFilter, setFilter]);

  const handleGroupChange = (value: string) => {
    if (value === SEVERAL_GROUPS) return;
    if (!value) {
      clearFilter(REPORTS_GROUP_FILTER_ID);
    } else {
      setFilter(REPORTS_GROUP_FILTER_ID, {
        tileId: REPORTS_GROUP_FILTER_ID,
        filterType: 'group',
        selectedValues: [value],
      });
    }
  };

  const handleTemplateSelect = (name: TemplateName) => {
    applyTemplate(name, {
      distributionColumn: defaultDistributionColumn(selectedFile?.parsedData, outcomeColumn),
    });
  };

  const handleExport = async (format: ExportFormat) => {
    setShowExportMenu(false);

    if (!activeResult) {
      toast.error('No active results to export');
      return;
    }

    if (tiles.length === 0) {
      toast.error('This report has no tiles yet', 'Choose a template or add a tile, then export again.');
      return;
    }

    setExporting(true);
    try {
      if (format === 'html') {
        const stored = serverBacked(activeResult);
        const identity = stored && activeResult.jobId
          ? useRunIdentityStore.getState().identities[activeResult.jobId]
          : undefined;
        const file = await buildReportExport({
          title: activeTemplate !== 'blank'
            ? activeTemplate.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())
            : 'Custom Report',
          run: runIdentityText({
            name: stored ? identity?.name ?? null : activeResult.name,
            dataFileName: identity?.dataFileName ?? null,
            ranAt: activeResult.timestamp,
          }),
          scope: selectedGroup
            ? `Group: ${selectedGroup}`
            : selectedGroups.length > 1
              ? 'Several groups'
              : isGrouped
                ? 'All groups'
                : null,
          tiles: tiles.map((tile) => ({ id: tile.id, title: tile.title, type: tile.type, size: tile.size })),
        });
        downloadReportFile(file);
        const count = `${tiles.length} tile${tiles.length === 1 ? '' : 's'}`;
        toast.success(
          'Report exported as HTML',
          file.chartsMissing > 0
            ? `The file holds this report's ${count}. ${file.chartsMissing} chart${file.chartsMissing === 1 ? '' : 's'} could not be drawn and ${file.chartsMissing === 1 ? 'is' : 'are'} marked in the file.`
            : `The file holds this report's ${count}, as shown here.`,
        );
      }
    } catch {
      const notice = htmlExportFailureNotice();
      toast.error(notice.title, notice.detail);
    } finally {
      setExporting(false);
    }
  };

  const handlePrint = () => {
    setPrintMode(true);
    setTimeout(() => {
      // Always restore the interactive layout, even if the browser's print
      // dialog throws or is unavailable. Without the finally, a print() that
      // raises would leave printMode stuck true and permanently hide the
      // tile toolbar / Add-Tile controls.
      try {
        window.print();
      } finally {
        setPrintMode(false);
      }
    }, 200);
  };

  return (
    <div className="ipad-reports-document space-y-6">
      {/* Portrait reads as one document column. TileGrid's lg:grid-cols-3
          would otherwise fire at iPad portrait (1024px). Charts stay inside
          that column; landscape keeps the tile grid. */}
      <style>{`
        @media (orientation: portrait) {
          .ipad-reports-document {
            max-width: 720px;
            margin-inline: auto;
          }
          /* H-P2-34: scoped to TileGrid's own grid so nested grids inside tiles
             keep their layout. */
          .ipad-reports-document .ipad-tile-grid {
            grid-template-columns: minmax(0, 1fr) !important;
          }
          .ipad-reports-document .ipad-tile-grid > * {
            grid-column: 1 / -1 !important;
          }
        }
      `}</style>
      {/* Header Bar */}
      <div className="ipad-portrait-stack flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div className="ipad-portrait-full flex items-center gap-3">
          <div className="w-10 h-10 rounded-lg bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] flex items-center justify-center">
            <Layout className="w-5 h-5 text-[var(--accent-text)]" />
          </div>
          <div>
            <h2 className="text-lg font-semibold text-[var(--text-primary)]">
              Reports
            </h2>
            <p className="text-xs text-[var(--text-muted)]">
              Build custom reports with configurable tiles
            </p>
          </div>
        </div>

        <div className="ipad-portrait-full flex flex-wrap items-center gap-2 w-full sm:w-auto">
          {/* Group selector — only when the loaded results are grouped
              (a group column split the series into per-group sub-models).
              Hidden for single-series results so there is no regression. */}
          {isGrouped && (
            <div className="flex items-center gap-1.5">
              <Layers className="w-4 h-4 text-[var(--accent-text)] flex-shrink-0" aria-hidden />
              <label htmlFor="reports-group-select" className="sr-only">
                Filter report by group
              </label>
              <select
                id="reports-group-select"
                value={selectedGroups.length > 1 ? SEVERAL_GROUPS : selectedGroup}
                onChange={(e) => handleGroupChange(e.target.value)}
                className="form-control form-hit text-sm rounded-lg border px-2.5 py-2
                  bg-[var(--bg-tertiary)] text-[var(--text-primary)]
                  border-[var(--border-primary)] focus:ring-1 focus:ring-[var(--accent-text)]
                  focus:outline-none transition-colors max-w-[180px]"
                title="Filter every tile to a single group"
              >
                <option value="">All Groups</option>
                {selectedGroups.length > 1 && (
                  <option value={SEVERAL_GROUPS} disabled>
                    {selectedGroups.length} groups
                  </option>
                )}
                {availableGroups.map((g) => (
                  <option key={g} value={g}>{g}</option>
                ))}
              </select>
            </div>
          )}

          {/* Toggle Gallery */}
          <button
            onClick={() => setShowGallery(!showGallery)}
            className="shell-hit px-3 py-2 text-sm font-medium rounded-lg
              border border-[var(--border-primary)] text-[var(--text-secondary)]
              hover:bg-[var(--bg-hover)] transition-colors"
          >
            {showGallery ? 'Hide Templates' : 'Templates'}
          </button>

          {/* Print button */}
          <button
            onClick={handlePrint}
            className="shell-hit flex items-center gap-2 px-3 py-2 text-sm font-medium rounded-lg
              border border-[var(--border-primary)] text-[var(--text-secondary)]
              hover:bg-[var(--bg-hover)] transition-colors"
            title="Print-friendly view"
          >
            <Printer className="w-4 h-4" />
            Print
          </button>

          {/* Export Dropdown. H-P1-70: no fixed scrim (a hub backdrop-filter ancestor
              would confine it); a document-level pointerdown closes the menu instead. */}
          <div className="relative" ref={exportMenuRef}>
            <button
              onClick={() => setShowExportMenu(!showExportMenu)}
              disabled={exporting || !activeResult}
              className="shell-hit flex items-center gap-2 px-3 py-2 text-sm font-medium rounded-lg
                bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]
                hover:bg-[color-mix(in_srgb,var(--accent-text)_30%,transparent)] hover:border-[color-mix(in_srgb,var(--accent-text)_50%,transparent)]
                disabled:opacity-50 disabled:cursor-not-allowed
                transition-colors"
              title={!activeResult ? 'Run a workflow first to enable export' : 'Export report'}
            >
              {exporting ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Download className="w-4 h-4" />
              )}
              Export report
              <ChevronDown className="w-3 h-3" />
            </button>

            {showExportMenu && (
              <>
                <div className="absolute right-0 top-full mt-2 w-64 z-[var(--z-modal)]
                  bg-[var(--bg-secondary)] border border-[var(--border-primary)]
                  rounded-xl shadow-[var(--elevation-3)] overflow-hidden"
                >
                  <div className="p-1">
                    {EXPORT_FORMATS.map(({ value, label, icon: Icon, description }) => {
                      return (
                        <button
                          key={value}
                          onClick={() => {
                            setShowExportMenu(false);
                            // PDF is produced via the browser print dialog
                            // (Save as PDF) — no backend renderer, works for
                            // imported results too. HTML is built from the tiles.
                            if (value === 'pdf') {
                              handlePrint();
                            } else {
                              handleExport(value);
                            }
                          }}
                          className="w-full flex items-start gap-3 px-3 py-2.5 rounded-lg
                            text-left text-sm text-[var(--text-primary)]
                            hover:bg-[var(--bg-hover)] transition-colors
                            disabled:opacity-50 disabled:cursor-not-allowed disabled:hover:bg-transparent"
                        >
                          <Icon className="w-4 h-4 text-[var(--accent-text)] flex-shrink-0 mt-0.5" />
                          <div>
                            <span className="font-medium">{label}</span>
                            <p className="text-xs text-[var(--text-muted)] mt-0.5">
                              {description}
                            </p>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      {/* No Results Warning */}
      {!activeResult && (
        <div className="flex items-center gap-3 px-4 py-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
          <FileText className="w-5 h-5 text-[var(--warning)] flex-shrink-0" />
          <p className="text-sm text-[var(--warning-text)]">
            Run a workflow to populate tiles with real data. You can still configure your report layout.
          </p>
        </div>
      )}

      {/* Template Gallery */}
      {showGallery && (
        <div className="space-y-2">
          <h3 className="text-sm font-medium text-[var(--text-secondary)]">
            Choose a Template
          </h3>
          <TemplateGallery
            activeTemplate={activeTemplate}
            onSelect={handleTemplateSelect}
          />
        </div>
      )}

      {/* Report Preview Summary */}
      {tiles.length > 0 && (
        <div className="rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)] px-4 py-3">
          <div className="flex items-center justify-between">
            <p className="text-sm text-[var(--text-secondary)]">
              <span className="font-medium text-[var(--text-primary)]">{tiles.length}</span>
              {' '}tile{tiles.length !== 1 ? 's' : ''} configured
              {activeTemplate !== 'blank' && (
                <span className="text-[var(--text-muted)]">
                  {' '}&middot; {activeTemplate.replace(/_/g, ' ')} template
                </span>
              )}
            </p>
            <div className="flex items-center gap-1 text-xs text-[var(--text-muted)]">
              {tiles.filter(t => t.type === 'metric_card').length > 0 && (
                <span className="px-1.5 py-0.5 rounded bg-[var(--bg-hover)]">
                  {tiles.filter(t => t.type === 'metric_card').length} metrics
                </span>
              )}
              {tiles.filter(t => t.type === 'chart').length > 0 && (
                <span className="px-1.5 py-0.5 rounded bg-[var(--bg-hover)]">
                  {tiles.filter(t => t.type === 'chart').length} charts
                </span>
              )}
              {tiles.filter(t => t.type === 'table').length > 0 && (
                <span className="px-1.5 py-0.5 rounded bg-[var(--bg-hover)]">
                  {tiles.filter(t => t.type === 'table').length} tables
                </span>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Tile Grid */}
      <TileGrid />
    </div>
  );
}
