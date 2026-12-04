import { useState, useMemo, useCallback } from 'react';
import {
  Database,
  AlertCircle,
  CheckCircle,
  Edit2,
  FolderOpen,
  RefreshCw,
  } from 'lucide-react';
import { clsx } from 'clsx';
import { Card, CardContent } from '../../../components/ui/Card';
import { Button } from '../../../components/ui/Button';
import { Badge } from '../../../components/ui/Badge';

import { toast } from '../../../components/ui/toastStore';
import { API_BASE_URL, apiFetch } from '../../../api/client';
import { previewPath } from '../../../services/asOf';
import { useWorkflowStore } from '../../../store/workflowStore';
import type { ParsedCSV } from '../../../utils/csvParser';
import { logger } from '../../../utils/logger';

import { useNavigationStore } from '../../../store/navigationStore';


export interface DataPreviewColumn {
  name: string;
  dtype: string;
  nullable: boolean;
  unique_count: number;
  sample_values: unknown[];
}
export interface DataPreviewResponse {
  columns: DataPreviewColumn[];
  preview?: Record<string, unknown>[];
  rows: number;
  date_ranges?: ParsedCSV['dateRanges'];
  group_stats?: ParsedCSV['groupStats'];
}

function useReloadData(): { reloading: boolean; reloadData: () => Promise<void> } {
  const [reloading, setReloading] = useState(false);
  const { dataConfig, getSelectedFile, updateFile, resetWorkflowForNewData } = useWorkflowStore();
  const selectedFile = getSelectedFile();
  const fileId = dataConfig.selectedFileId;

  const reloadData = useCallback(async () => {
    if (!fileId) {
      toast.error('No file selected', 'Select a dataset on the Data tab first.');
      return;
    }
    setReloading(true);
    try {
      const resp = await apiFetch(`${API_BASE_URL}${previewPath(fileId, 500, dataConfig)}`);
      if (resp.status === 404) {
        // C11: the backend no longer has this dataset — clear the stale
        // dataset+roles config so the UI falls back to a clean empty state
        // instead of repeating "Reload failed" forever with no way out.
        resetWorkflowForNewData(false);
        toast.error(
          'Dataset no longer available',
          `"${selectedFile?.name ?? 'This dataset'}" was removed from the server. Upload it again to continue.`
        );
        return;
      }
      if (!resp.ok) {
        throw new Error(`Preview request failed (${resp.status})`);
      }
      const data: DataPreviewResponse = await resp.json();

      // Map backend DataPreviewResponse → frontend ParsedCSV (same transform as
      // DataUploadSection's hydration effect).
      const columns: string[] = data.columns.map((c) => c.name);
      const dtypes: Record<string, string> = {};
      const columnInfo: ParsedCSV['columnInfo'] = data.columns.map((c) => {
        dtypes[c.name] = c.dtype;
        return {
          name: c.name,
          dtype: c.dtype,
          nullCount: c.nullable ? 1 : 0, // Approximate; exact counts unavailable from preview
          uniqueCount: c.unique_count,
          sample: c.sample_values,
        };
      });

      const parsedData: ParsedCSV = {
        columns,
        data: data.preview || [],
        dtypes,
        columnInfo,
        rowCount: data.rows,
        parseErrors: [],
        dateRanges: data.date_ranges || undefined,
        groupStats: data.group_stats || undefined,
      };

      updateFile(fileId, {
        parsedData,
        status: 'ready',
        rows: data.rows,
        columns: columns.length,
      });
      toast.success(
        'Data reloaded',
        `${selectedFile?.name ?? 'Dataset'} is ready (${data.rows.toLocaleString()} rows, ${columns.length} columns)`
      );
    } catch (err) {
      logger.error('Failed to reload data from backend:', err);
      toast.error(
        'Reload failed',
        'Could not re-fetch the dataset. Try re-uploading it on the Data tab.'
      );
    } finally {
      setReloading(false);
    }
  }, [fileId, selectedFile?.name, updateFile, resetWorkflowForNewData]);

  return { reloading, reloadData };
}

// ============================================
// Data Summary Component
// ============================================

export function DataSummary() {
  const { dataConfig, getSelectedFile, getAvailableColumns, files, columnPresets, loadColumnPreset } = useWorkflowStore();
  const setWorkflowTab = useNavigationStore((s) => s.setWorkflowTab);
  const { reloading, reloadData } = useReloadData();
  const selectedFile = getSelectedFile();
  // Recovery affordance: a file id is persisted but its parsed rows/columns were
  // stripped from localStorage on reload. We can re-fetch from the backend.
  const canReload = !!dataConfig.selectedFileId;
  const needsReload = canReload && !selectedFile?.parsedData?.data?.length;
  const availableColumnNames = useMemo(() => {
    const cols = getAvailableColumns();
    return new Set(cols.map(c => c.name));
  }, [getAvailableColumns]);

  // Filter column role presets to only show ones compatible with current dataset
  const compatiblePresets = useMemo(() => {
    if (availableColumnNames.size === 0) return [];
    return columnPresets.filter(preset => {
      // All key columns in the preset must exist in current dataset
      if (preset.outcomeColumn && !availableColumnNames.has(preset.outcomeColumn)) return false;
      if (preset.dateColumn && !availableColumnNames.has(preset.dateColumn)) return false;
      if (preset.groupColumn && !availableColumnNames.has(preset.groupColumn)) return false;
      return true;
    });
  }, [columnPresets, availableColumnNames]);

  // F-22: the "Suggested for your data" smart-preset chips and the Saved
  // Workflow Template chips that used to live here have moved to the single
  // ranked <StartFromTemplate> region. The Data Summary is now a thin
  // restatement of the Data route (F-23): file + Y/Date/Group pills + a link
  // back to the Data tab to edit roles. Column Role presets stay because they
  // are a data-role concern, not a model template.

  // If no file selected but files exist, show a different message
  const hasFiles = files.length > 0;

  if (!selectedFile) {
    return (
      // Ledger redesign: same section shell as the TieredSection headers so the
      // Data card reads as the first stop of the same spine.
      <section aria-label="Data" className="border border-[var(--border-primary)] rounded-lg overflow-hidden bg-[var(--bg-primary)]">
        <div className="w-full flex items-center gap-2.5 px-4 py-2.5 bg-[var(--bg-secondary)] border-b border-[var(--border-primary)]">
          <span className="text-[var(--text-muted)] shrink-0" aria-hidden="true"><Database className="w-4 h-4" /></span>
          <h3 className="section-title text-sm font-medium text-[var(--text-primary)]">Data</h3>
        </div>
        <div className="p-4">
          <div className="flex items-center gap-3 p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
            <AlertCircle className="w-5 h-5 text-[var(--warning)] flex-shrink-0" />
            <div className="min-w-0">
              <p className="text-sm font-medium text-[var(--warning-text)]">
                {canReload ? 'Selected file has no data' : hasFiles ? 'No file selected' : 'No data loaded'}
              </p>
              {/* F-21: make the empty state a clickable link back to the Data tab. */}
              <button
                onClick={() => setWorkflowTab('data')}
                className="shell-hit inline-flex items-center text-xs text-[var(--accent-text)] hover:underline transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
              >
                {canReload
                  ? 'Reload it from the backend, or re-upload on the Data tab →'
                  : hasFiles
                    ? 'Select a file from the Data tab →'
                    : 'Upload a file or select a sample dataset in the Data tab →'}
              </button>
            </div>
            {/* Recovery: re-fetch the parsed data the persist layer stripped. */}
            {canReload && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => { void reloadData(); }}
                loading={reloading}
                leftIcon={<RefreshCw className="w-3.5 h-3.5" />}
                className="ml-auto flex-shrink-0"
                aria-label="Reload data from the backend"
              >
                Reload data
              </Button>
            )}
          </div>
        </div>
      </section>
    );
  }

  return (
    <Card>
      <CardContent>
        {/* F-23: one-line strip — file + role pills + Edit roles link. */}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2 py-1">
          <Database className="w-4 h-4 text-[var(--accent-text)] flex-shrink-0" aria-hidden="true" />
          <span className="text-sm font-medium text-[var(--on-surface)] truncate max-w-[14rem]" title={selectedFile.name}>
            {selectedFile.name}
          </span>
          <span className="text-xs text-[var(--text-muted)] tabular-nums">
            {selectedFile.rows?.toLocaleString()} × {selectedFile.columns}
          </span>
          <div className="flex items-center gap-1.5 flex-wrap">
            {dataConfig.outcomeColumn && (
              <Badge variant="warning" size="sm">Y: {dataConfig.outcomeColumn}</Badge>
            )}
            {dataConfig.dateColumn && (
              <Badge variant="info" size="sm">Date: {dataConfig.dateColumn}</Badge>
            )}
            {dataConfig.groupColumn && (
              <Badge variant="success" size="sm">Group: {dataConfig.groupColumn}</Badge>
            )}
          </div>
          <div className="ml-auto flex items-center gap-3">
            {/* Proactive recovery: reachable even when data is present, so the
                user can refresh the preview without re-uploading. */}
            <button
              onClick={() => { void reloadData(); }}
              disabled={reloading}
              className="shell-hit inline-flex items-center gap-1 text-xs font-medium text-[var(--accent-text)] hover:underline transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] disabled:opacity-50 disabled:cursor-not-allowed"
              aria-label="Reload data from the backend"
            >
              <RefreshCw className={clsx('w-3 h-3', reloading && 'animate-spin')} aria-hidden="true" />
              {reloading ? 'Reloading…' : 'Reload data'}
            </button>
            <button
              onClick={() => setWorkflowTab('data')}
              className="shell-hit inline-flex items-center gap-1 text-xs font-medium text-[var(--accent-text)] hover:underline transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
              aria-label="Edit column roles on the Data tab"
            >
              <Edit2 className="w-3 h-3" aria-hidden="true" />
              Edit roles
            </button>
          </div>
        </div>

        {/* Inline recovery banner: a file is selected but its parsed rows were
            stripped on reload — surface the fix exactly where the problem bites. */}
        {needsReload && (
          <div className="mt-3 flex items-center gap-3 p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
            <AlertCircle className="w-4 h-4 text-[var(--warning)] flex-shrink-0" aria-hidden="true" />
            <p className="text-xs font-medium text-[var(--warning-text)] min-w-0">
              Selected file has no data — the preview was cleared on reload.
            </p>
            <Button
              variant="outline"
              size="sm"
              onClick={() => { void reloadData(); }}
              loading={reloading}
              leftIcon={<RefreshCw className="w-3.5 h-3.5" />}
              className="ml-auto flex-shrink-0"
              aria-label="Reload data from the backend"
            >
              Reload data
            </Button>
          </div>
        )}

        {/* Column Role Presets (filtered to current dataset) — a data-role concern */}
        {compatiblePresets.length > 0 && (
          <div className="mt-3 pt-3 border-t border-[var(--border-secondary)]">
            <div className="flex items-center gap-2 mb-2.5">
              <FolderOpen className="w-3.5 h-3.5 text-[var(--info)]" />
              <span className="text-xs font-medium text-[var(--text-secondary)]">
                Column Role Presets
              </span>
              <Badge variant="outline" size="sm">{compatiblePresets.length}</Badge>
            </div>
            <div className="flex flex-wrap gap-2">
              {compatiblePresets.map(preset => {
                const isActive = preset.outcomeColumn === dataConfig.outcomeColumn
                  && preset.dateColumn === dataConfig.dateColumn
                  && preset.groupColumn === dataConfig.groupColumn;
                return (
                  <button
                    key={preset.id}
                    onClick={() => {
                      loadColumnPreset(preset.id);
                      toast.success(`Loaded preset "${preset.name}"`);
                    }}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium
                      border cursor-pointer transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]
                      ${isActive
                        ? 'border-[color-mix(in_srgb,var(--info)_50%,transparent)] bg-[color-mix(in_srgb,var(--info)_15%,transparent)] text-[var(--info-text)] ring-1 ring-[color-mix(in_srgb,var(--info)_30%,transparent)]'
                        : 'border-[var(--border-secondary)] bg-[var(--bg-tertiary)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[color-mix(in_srgb,var(--info)_30%,transparent)]'
                      }
                    `}
                    title={`${preset.datasetName} · Y: ${preset.outcomeColumn || '—'} · Date: ${preset.dateColumn || '—'} · Group: ${preset.groupColumn || '—'} · ${preset.columnRoles.length} columns${(() => { const excluded = preset.columnRoles.filter(cr => cr.role === 'exclude').map(cr => cr.column); return excluded.length > 0 ? `\nExcluded: ${excluded.join(', ')}` : ''; })()}`}
                  >
                    <FolderOpen className="w-3 h-3" />
                    {preset.name}
                    {isActive && <CheckCircle className="w-3 h-3" />}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

// ============================================
// F16: Unified Template Storage
// ============================================
//
// The unified template-persistence layer (localStorage key
// `py-tidymodels-templates`, tagged-union of recipe / workflow / step-group /
// curated-preset entries) was extracted to ./templateStore so Recipe Studio can

// ============================================
// RecipePreviewModal + BakePreviewData/BakeApiResponse + the bake fetch path
// (ENH-B12) now live in ./recipe/RecipePreview, shared with the RecipeStudio
// data-preview button. Imported at the top of this file.

// ============================================
// Model Manager Component
// ============================================

