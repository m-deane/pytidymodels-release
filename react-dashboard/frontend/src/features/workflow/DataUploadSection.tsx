/**
 * Data Upload Section
 * Handles file upload, CSV parsing, and data preview with real file content
 */

import { useState, useCallback, useMemo, useRef, useEffect } from 'react';
import { Upload, FileSpreadsheet, Database, X, Check, AlertCircle, Settings, Eye, Target, Calendar, Users, ShieldAlert, CheckCircle, AlertTriangle, XCircle, ChevronDown, ChevronRight, Save, FolderOpen, Trash2, Clock, HardDrive, ArrowRight, Maximize2 } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { DataTable, type Column } from '../../components/ui/DataTable';
import { Modal } from '../../components/ui/Modal';
import { Badge, StatusBadge } from '../../components/ui/Badge';
import { Spinner } from '../../components/ui/Spinner';
import { Select } from '../../components/ui/Select';
import { toast } from '../../components/ui/toastStore';
import { PanelTier } from '../../components/ui/PanelTier';
import { toastWithUndo } from './builder/sections';
import { useWorkflowStore, type UploadedFile, type NanHandlingConfig, type ColumnRole } from '../../store/workflowStore';
import { formatSavedRoles, inheritColumnRoles, resolvedRoles } from '../../store/columnRoles';
import { useOnboardingStore } from '../../store/onboardingStore';
import { parseCSVAsync, readFileAsText, generateSampleDataset, SAMPLE_DATASETS, type ParsedCSV } from '../../utils/csvParser';
import { logger } from '../../utils/logger';
import { ContextualTooltip } from '../../components/common/ContextualTooltip';
import {
  DataInsightsPanel,
  DateRangeBanner,
  GroupCategoriesBanner,
  RepeatedDatesWarning,
} from './DataInsightsPanel';
import {
  REPEATED_DATES_ACTION_TARGETS,
  repeatedDatesNotice,
  withoutRepeatedDates,
  type RepeatedDatesAction,
} from './repeatedDates';
import { DateWindowCard } from './DateWindowCard';
import { AsOfCard } from './AsOfCard';
import { previewPath } from '../../services/asOf';
import { FilteredDatasetCard } from './FilteredDatasetCard';
import { listSavedDatasets, loadSavedDataset, deleteSavedDataset, saveDataset, type SavedDataset } from '../../api/datasets.ts';
import { fetchApi } from '../../api/client.ts';
import { filterDatasets } from './savedDatasetsHelpers';
import { buildGroupColumnOptions } from './groupColumnOptions';
import {
  COLUMN_ROLE_NAME_CLASS,
  COLUMN_ROLE_ROW_CLASS,
  SAVED_DATASET_NAME_CLASS,
  dataTabColumnsClass,
} from './dataTabLayout';
import { exampleLoadPath, fetchExampleListing, type ExampleDataset, type ExampleRoleHints } from './exampleDatasets';
import { inferTaskType, defaultMetricsForTask } from '../../utils/metricCalculations';
import { useNavigationStore } from '../../store/navigationStore';
import { apiFetch, userFacingMessage } from '../../api/client';
import { useResultsStore } from '../../store/resultsStore';
import { pickOutcomeColumn } from '../../utils/pickOutcomeColumn';

// F-10: two disjoint Okabe-Ito --series token sets so DTYPE and ROLE colours
// never collide on the same card, and AMBER means exactly ONE thing (warnings)
// — never a dtype and never a role.
//
// Data type colours use --series-1/3/4/5/8 (blue / bluish-green / reddish-purple
// / sky-blue / grey). Theme-stable + AA-darkened in light mode.
const DTYPE_COLORS: Record<string, string> = {
  'int64': 'text-[var(--series-1)]',          // blue
  'float64': 'text-[var(--series-5)]',        // sky blue
  'bool': 'text-[var(--series-4)]',           // reddish purple
  'datetime64[ns]': 'text-[var(--series-3)]', // bluish green
  'object': 'text-[var(--series-8)]',         // grey
};

// Column-role colours use the COMPLEMENTARY set --series-2/6/7 (orange /
// vermillion / yellow) plus the brand accent for the default predictor role —
// none of which appear in DTYPE_COLORS, so the role legend swatch and the dtype
// swatch can never share a hue on the same card. Amber is deliberately absent:
// the Target/Outcome role now reads vermillion (--series-6), freeing amber to
// carry only its warning semantics. A single source of truth keeps every inline
// role label/badge in sync with the legend swatch that describes it.
const ROLE_COLORS: Record<string, string> = {
  'outcome': 'text-[var(--series-6)]',        // vermillion — Target / Outcome (Y)
  'date': 'text-[var(--series-2)]',           // orange — Date index
  'group': 'text-[var(--series-7)]',          // yellow — Grouping column
  'predictor': 'text-[var(--primary)]',       // brand accent — default predictor
  'vintage': 'text-[var(--accent-text)]',     // vintage / as-of column
  'id': 'text-[var(--text-muted)]',           // muted — excluded
  'exclude': 'text-[var(--text-muted)]',      // muted — excluded
};

// Swatch background equivalents (same disjoint set) for the role legend blocks.
const ROLE_SWATCH: Record<'outcome' | 'date' | 'group', string> = {
  'outcome': 'bg-[var(--series-6)]',
  'date': 'bg-[var(--series-2)]',
  'group': 'bg-[var(--series-7)]',
};

/**
 * Compute NaN statistics for the target column from parsed preview data.
 */
function computeNanStats(
  parsedData: ParsedCSV,
  targetCol: string,
  dateCol: string | null,
  groupCol: string | null
): Pick<NanHandlingConfig, 'targetNanCount' | 'targetNanPercent' | 'trailingNanCount' | 'scatteredNanCount' | 'maxActualDate' | 'affectedGroups'> {
  const rows = parsedData.data;
  const totalRows = parsedData.rowCount;

  // Count NaN values in target column
  let nanCount = 0;
  for (const row of rows) {
    const val = row[targetCol];
    if (val === null || val === undefined || val === '' || (typeof val === 'number' && isNaN(val))) {
      nanCount++;
    }
  }

  // Scale up from preview sample to total rows if needed
  const sampleSize = rows.length;
  const scaleFactor = totalRows > sampleSize ? totalRows / sampleSize : 1;
  const estimatedNanCount = Math.round(nanCount * scaleFactor);
  const nanPercent = totalRows > 0 ? (estimatedNanCount / totalRows) * 100 : 0;

  let trailingNanCount = 0;
  let scatteredNanCount = 0;
  let maxActualDate: string | null = null;
  const affectedGroups: Array<{ group: string; nanCount: number; maxDate: string }> = [];

  if (dateCol) {
    // Sort rows by date to identify trailing vs scattered NaN
    const sortedRows = [...rows].sort((a, b) => {
      const da = new Date(a[dateCol] as string).getTime();
      const db = new Date(b[dateCol] as string).getTime();
      return da - db;
    });

    // Find the last row with a non-NaN target value
    let lastActualIdx = -1;
    for (let i = sortedRows.length - 1; i >= 0; i--) {
      const val = sortedRows[i][targetCol];
      if (val !== null && val !== undefined && val !== '' && !(typeof val === 'number' && isNaN(val))) {
        lastActualIdx = i;
        break;
      }
    }

    if (lastActualIdx >= 0) {
      const lastDate = sortedRows[lastActualIdx][dateCol];
      maxActualDate = lastDate ? String(lastDate) : null;

      // Count trailing NaN (after last actual)
      let trailingInSample = 0;
      for (let i = lastActualIdx + 1; i < sortedRows.length; i++) {
        const val = sortedRows[i][targetCol];
        if (val === null || val === undefined || val === '' || (typeof val === 'number' && isNaN(val))) {
          trailingInSample++;
        }
      }

      // Count scattered NaN (before last actual)
      let scatteredInSample = 0;
      for (let i = 0; i <= lastActualIdx; i++) {
        const val = sortedRows[i][targetCol];
        if (val === null || val === undefined || val === '' || (typeof val === 'number' && isNaN(val))) {
          scatteredInSample++;
        }
      }

      trailingNanCount = Math.round(trailingInSample * scaleFactor);
      scatteredNanCount = Math.round(scatteredInSample * scaleFactor);
    }
  } else {
    // Without a date column, all NaN are "scattered"
    scatteredNanCount = estimatedNanCount;
  }

  // Per-group stats
  if (groupCol) {
    const groupMap = new Map<string, { nanCount: number; maxDate: string }>();
    for (const row of rows) {
      const group = String(row[groupCol] ?? '');
      const val = row[targetCol];
      const isNan = val === null || val === undefined || val === '' || (typeof val === 'number' && isNaN(val));

      if (!groupMap.has(group)) {
        groupMap.set(group, { nanCount: 0, maxDate: '' });
      }
      const entry = groupMap.get(group)!;
      if (isNan) {
        entry.nanCount++;
      } else if (dateCol) {
        const d = String(row[dateCol] ?? '');
        if (d > entry.maxDate) entry.maxDate = d;
      }
    }

    for (const [group, stats] of groupMap) {
      if (stats.nanCount > 0) {
        affectedGroups.push({
          group,
          nanCount: Math.round(stats.nanCount * scaleFactor),
          maxDate: stats.maxDate,
        });
      }
    }

    // Sort by NaN count descending
    affectedGroups.sort((a, b) => b.nanCount - a.nanCount);
  }

  return {
    targetNanCount: estimatedNanCount,
    targetNanPercent: Math.round(nanPercent * 10) / 10,
    trailingNanCount,
    scatteredNanCount,
    maxActualDate,
    affectedGroups,
  };
}

export function DataUploadSection() {
  const {
    files,
    addFile,
    updateFile,
    removeFile,
    dataConfig,
    setDataConfig,
    setColumnRole,
    applyColumnRoles,
    setWorkflowSetConfig,
    resetWorkflowForNewData,
    columnPresets,
    saveColumnPreset,
    loadColumnPreset,
    deleteColumnPreset,
  } = useWorkflowStore();

  const { completeMilestone } = useOnboardingStore();

  // F-21: forward navigation into the Build & Execute route.
  const setWorkflowTab = useNavigationStore((s) => s.setWorkflowTab);

  const [isDragging, setIsDragging] = useState(false);
  const [previewFullscreen, setPreviewFullscreen] = useState(false);
  // H-P1-38: the inline preview shows five rows until expanded.
  const [previewExpanded, setPreviewExpanded] = useState(false);
  // The library starts open for a first visit and collapses once a file is
  // chosen. The summary still toggles it; `open={!selectedFile}` reset the
  // attribute on every render and left the examples unreachable after an upload.
  const [libraryOpen, setLibraryOpen] = useState(true);
  const [showColumnConfig, setShowColumnConfig] = useState(true);
  const [validationWarnings, setValidationWarnings] = useState<Array<{
    category: string;
    severity: string;
    column: string | null;
    message: string;
    detail: string | null;
  }>>([]);
  const [validationStatus, setValidationStatus] = useState<'idle' | 'loading' | 'done'>('idle');
  const [nanGroupsExpanded, setNanGroupsExpanded] = useState(false);
  const [showPresetMenu, setShowPresetMenu] = useState(false);
  const [presetSaveName, setPresetSaveName] = useState('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Saved datasets state
  const [savedDatasets, setSavedDatasets] = useState<SavedDataset[]>([]);
  const [savedDatasetsLoading, setSavedDatasetsLoading] = useState(false);
  const [loadingDatasetId, setLoadingDatasetId] = useState<string | null>(null);
  const [deletingDatasetId, setDeletingDatasetId] = useState<string | null>(null);
  // H2/M6: sidebar filter + bulk-delete state
  const [savedSearch, setSavedSearch] = useState('');
  const [bulkPrefix, setBulkPrefix] = useState('');
  const [bulkDeleting, setBulkDeleting] = useState(false);

  // Example Datasets: the server's listing of its bundled files (null while
  // it is being read). The built-in list is used only when the server cannot
  // be reached or answers with something else.
  const [exampleDatasets, setExampleDatasets] = useState<ExampleDataset[] | null>(null);
  useEffect(() => {
    let cancelled = false;
    (async () => {
      let listing: ExampleDataset[] | null = null;
      try {
        listing = await fetchExampleListing();
      } catch {
        logger.debug('Sample listing not available, using the built-in list');
      }
      if (!cancelled) setExampleDatasets(listing ?? SAMPLE_DATASETS);
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Get selected file
  const selectedFile = files.find(f => f.id === dataConfig.selectedFileId);
  const loadedFileId = selectedFile?.id ?? null;
  useEffect(() => {
    if (loadedFileId) setLibraryOpen(false);
  }, [loadedFileId]);
  const preview = selectedFile?.parsedData;

  // Fetch saved datasets on mount
  useEffect(() => {
    refreshSavedDatasets();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const refreshSavedDatasets = async () => {
    setSavedDatasetsLoading(true);
    try {
      const raw = await listSavedDatasets();
      // Deduplicate by file_id — guards against the backend returning the same
      // file_id from more than one .meta.json sidecar, which would cause React's
      // "Encountered two children with the same key" warning on every poll.
      const datasets = [...new Map(raw.map((d) => [d.file_id, d])).values()];
      setSavedDatasets(datasets);
    } catch {
      logger.debug('Failed to fetch saved datasets (backend may be unavailable)');
      setSavedDatasets([]);
    } finally {
      setSavedDatasetsLoading(false);
    }
  };

  const handleLoadSavedDataset = async (dataset: SavedDataset) => {
    setLoadingDatasetId(dataset.file_id);
    try {
      // Reset workflow settings for new data
      resetWorkflowForNewData(true);

      const result = await loadSavedDataset(dataset.file_id);

      // Build ParsedCSV from backend response for column role detection
      const columns: string[] = result.columns.map(c => c.name);
      const dtypes: Record<string, string> = {};
      const columnInfo: ParsedCSV['columnInfo'] = result.columns.map(c => {
        dtypes[c.name] = c.dtype;
        return {
          name: c.name,
          dtype: c.dtype,
          nullCount: c.nullable ? 1 : 0,
          uniqueCount: c.unique_count,
          sample: c.sample_values,
        };
      });

      const parsedData: ParsedCSV = {
        columns,
        data: result.preview,
        dtypes,
        columnInfo,
        rowCount: result.rows,
        parseErrors: [],
      };

      // Create UploadedFile entry
      const newFile: UploadedFile = {
        id: dataset.file_id,
        name: dataset.original_filename,
        size: dataset.file_size_bytes,
        rows: result.rows,
        columns: columns.length,
        status: 'ready',
        uploadedAt: new Date(dataset.saved_at),
        parsedData,
      };

      addFile(newFile);
      const savedRoles = (dataset.column_roles ?? result.column_roles ?? []).map((entry) => ({
        column: entry.column,
        role: entry.role as ColumnRole['role'],
      }));
      const inherited = inheritColumnRoles(savedRoles, columns);
      if (inherited) {
        // Through the store action, not a bare setDataConfig: it also rewrites
        // the recipe's "outcome ~ ." placeholder and links a saved vintage role
        // to the as-of snapshot's vintage column.
        applyColumnRoles(inherited, { selectedFileId: dataset.file_id, excludedGroups: [] });
      } else {
        setDataConfig({ selectedFileId: dataset.file_id });
        autoDetectColumnRoles(parsedData);
      }

      // Bug 6 fix: keep user on the Data tab so they see Column Role
      // Assignment after loading. Only auto-navigate to workflow/data when
      // there are no existing results — evaluated AFTER the load succeeds to
      // avoid a race where results arrive between the read and the await.
      const existingResults = useResultsStore.getState().results;
      if (existingResults.length === 0) {
        const nav = useNavigationStore.getState();
        nav.setMainSection('workflow');
        nav.setWorkflowTab('data');
      }

      completeMilestone('data_uploaded');
      toast.success('Dataset loaded', `${dataset.name} is ready (${result.rows.toLocaleString()} rows)`);
    } catch (error) {
      logger.error('Failed to load saved dataset:', error);
      toast.error('Load failed', `Could not load "${dataset.name}"`);
    } finally {
      setLoadingDatasetId(null);
    }
  };

  const handleDeleteSavedDataset = async (dataset: SavedDataset) => {
    setDeletingDatasetId(dataset.file_id);
    try {
      await deleteSavedDataset(dataset.file_id, false);
      await refreshSavedDatasets();
      toast.success('Dataset removed', `"${dataset.name}" has been removed from saved datasets`);
    } catch (error) {
      logger.error('Failed to delete saved dataset:', error);
      toast.error('Delete failed', `Could not delete "${dataset.name}"`);
    } finally {
      setDeletingDatasetId(null);
    }
  };

  const handleBulkDeleteByPrefix = async (prefix: string) => {
    const trimmed = prefix.trim();
    if (!trimmed) {
      toast.error('Prefix required', 'Enter a filename prefix to bulk-delete.');
      return;
    }
    setBulkDeleting(true);
    try {
      const res = await fetchApi<{ deleted: string[]; count: number }>(
        `/data/uploads?prefix=${encodeURIComponent(trimmed)}`,
        { method: 'DELETE' },
      );
      await refreshSavedDatasets();
      toast.success(
        'Bulk delete complete',
        `Removed ${res.count} dataset${res.count === 1 ? '' : 's'} matching "${trimmed}".`,
      );
      setBulkPrefix('');
    } catch (error) {
      logger.error('Bulk delete failed:', error);
      toast.error('Bulk delete failed', 'See console for details.');
    } finally {
      setBulkDeleting(false);
    }
  };

  const handleSaveCurrentDataset = async () => {
    if (!selectedFile) return;
    try {
      await saveDataset(selectedFile.id, selectedFile.name);
      await refreshSavedDatasets();
      toast.success('Dataset saved', `"${selectedFile.name}" saved for future sessions`);
    } catch (error) {
      logger.error('Failed to save dataset:', error);
      toast.error('Save failed', 'Could not save dataset');
    }
  };

  const formatRelativeTime = (isoString: string): string => {
    const date = new Date(isoString);
    const now = new Date();
    const diffMs = now.getTime() - date.getTime();
    const diffMin = Math.floor(diffMs / 60000);
    const diffHr = Math.floor(diffMs / 3600000);
    const diffDays = Math.floor(diffMs / 86400000);

    if (diffMin < 1) return 'just now';
    if (diffMin < 60) return `${diffMin}m ago`;
    if (diffHr < 24) return `${diffHr}h ago`;
    if (diffDays < 7) return `${diffDays}d ago`;
    return date.toLocaleDateString();
  };

  const formatBytes = (bytes: number): string => {
    if (bytes === 0) return '0 B';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  };

  // Hydrate parsedData from backend when file metadata was restored from
  // localStorage but the large parsedData was stripped during persistence.
  useEffect(() => {
    if (!selectedFile || selectedFile.parsedData || selectedFile.status !== 'ready') return;

    const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';
    let cancelled = false;

    (async () => {
      try {
        const snapshot = useWorkflowStore.getState().dataConfig;
        const resp = await apiFetch(`${API_BASE_URL}${previewPath(selectedFile.id, 500, snapshot)}`);
        if (cancelled) return;

        // C11: the backend no longer has this dataset (server restarted /
        // upload cache cleared). Clear the stale dataset+roles config instead
        // of leaving the file stuck forever in "ready" status with no data.
        if (resp.status === 404) {
          // The store's own onRehydrateStorage → rehydrateDataset fires the
          // same request on app mount (independent of which tab is active),
          // so it may have already reset the workflow for this exact file by
          // the time this component-mount fetch resolves. Re-check live store
          // state to avoid a duplicate reset + a duplicate toast.
          const stillPresent = useWorkflowStore.getState().files.some((f) => f.id === selectedFile.id);
          if (!stillPresent) return;
          resetWorkflowForNewData(false);
          toast.error('Dataset no longer available', `"${selectedFile.name}" was removed from the server. Upload it again to continue.`);
          return;
        }
        if (!resp.ok) return;

        const data = await resp.json();
        if (cancelled) return;

        // Map backend DataPreviewResponse → frontend ParsedCSV
        const columns: string[] = data.columns.map((c: { name: string }) => c.name);
        const dtypes: Record<string, string> = {};
        const columnInfo: ParsedCSV['columnInfo'] = data.columns.map(
          (c: { name: string; dtype: string; nullable: boolean; unique_count: number; sample_values: unknown[] }) => {
            dtypes[c.name] = c.dtype;
            return {
              name: c.name,
              dtype: c.dtype,
              nullCount: c.nullable ? 1 : 0, // Approximate; exact counts unavailable from preview
              uniqueCount: c.unique_count,
              sample: c.sample_values,
            };
          }
        );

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

        // The store's own onRehydrateStorage → rehydrateDataset fires the
        // same request on app mount (independent of which tab is active),
        // so it may have already populated this file by the time this
        // component-mount fetch resolves. Re-check current store state to
        // avoid a stale duplicate write racing the store's own.
        const current = useWorkflowStore.getState().files.find((f) => f.id === selectedFile.id);
        if (!current || current.parsedData) return;

        updateFile(selectedFile.id, { parsedData });
        logger.debug(`Hydrated preview data for ${selectedFile.name} from backend`);
      } catch (err) {
        logger.warn('Failed to hydrate file preview from backend:', err);
      }
    })();

    return () => { cancelled = true; };
  }, [selectedFile?.id, selectedFile?.parsedData, selectedFile?.status, updateFile, resetWorkflowForNewData]);

  // Enrich existing parsedData with full-dataset stats (dateRanges, groupStats)
  // when they're missing — e.g. data uploaded before these fields existed.
  useEffect(() => {
    if (!selectedFile || !selectedFile.parsedData || selectedFile.status !== 'ready') return;
    // Skip if already enriched
    if (selectedFile.parsedData.dateRanges || selectedFile.parsedData.groupStats) return;

    const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';
    let cancelled = false;

    (async () => {
      try {
        const snapshot = useWorkflowStore.getState().dataConfig;
        const resp = await apiFetch(`${API_BASE_URL}${previewPath(selectedFile.id, 500, snapshot)}`);
        if (!resp.ok || cancelled) return;

        const data = await resp.json();
        if (cancelled) return;

        if (data.date_ranges || data.group_stats) {
          const enriched: ParsedCSV = {
            ...selectedFile.parsedData!,
            dateRanges: data.date_ranges || undefined,
            groupStats: data.group_stats || undefined,
          };
          updateFile(selectedFile.id, { parsedData: enriched });
          logger.debug(`Enriched ${selectedFile.name} with full-dataset stats from backend`);
        }
      } catch (err) {
        logger.warn('Failed to enrich file stats from backend:', err);
      }
    })();

    return () => { cancelled = true; };
  }, [selectedFile?.id, selectedFile?.parsedData?.dateRanges, selectedFile?.parsedData?.groupStats, selectedFile?.status, updateFile]);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);

    const droppedFiles = Array.from(e.dataTransfer.files);
    handleFiles(droppedFiles);
  }, []);

  const handleFileInput = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = e.target.files ? Array.from(e.target.files) : [];
    handleFiles(selectedFiles);
  }, []);

  const handleFiles = async (fileList: File[]) => {
    for (const file of fileList) {
      // Validate file type
      const ext = file.name.toLowerCase().split('.').pop();
      if (!['csv', 'parquet', 'pq'].includes(ext || '')) {
        toast.error('Invalid file type', `${file.name} is not a CSV or Parquet file`);
        continue;
      }

      // Generate temporary local ID for UI tracking
      const tempId = `file-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;

      // Create file entry with temporary ID
      const newFile: UploadedFile = {
        id: tempId,
        name: file.name,
        size: file.size,
        rows: 0,
        columns: 0,
        status: 'uploading',
        uploadedAt: new Date(),
      };

      addFile(newFile);

      try {
        // Upload to backend to get real file ID for workflow execution
        let backendFileId: string = tempId;
        const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';

        try {
          const formData = new FormData();
          formData.append('file', file);

          const uploadResponse = await apiFetch(`${API_BASE_URL}/data/upload`, {
            method: 'POST',
            body: formData,
          });

          if (!uploadResponse.ok) {
            removeFile(tempId);
            toast.error('Upload failed', `${file.name} was not stored. The previous dataset is unchanged.`);
            continue;
          }
          const uploadResult = await uploadResponse.json();
          backendFileId = uploadResult.file_id;
          logger.debug(`File uploaded to backend: ${backendFileId}`);
        } catch (uploadError) {
          removeFile(tempId);
          logger.warn('Backend not available for upload:', uploadError);
          toast.error('Upload failed', `${file.name} was not stored. The previous dataset is unchanged.`);
          continue;
        }

        // Update status to processing
        updateFile(tempId, { status: 'processing' });

        // Read and parse the file locally for UI preview
        let parsedData: ParsedCSV;

        if (ext === 'csv') {
          const content = await readFileAsText(file);
          // Limit preview rows to 500 — the full dataset is on the backend.
          // Sending 10k rows back from the Web Worker via structured clone
          // blocks the main thread for large files (e.g. 4k rows x 49 cols).
          parsedData = await parseCSVAsync(content, 500);
        } else {
          removeFile(tempId);
          addFile({
            ...newFile,
            id: backendFileId,
            status: 'ready',
            rows: 0,
            columns: 0,
          });
          resetWorkflowForNewData(true);
          setDataConfig({ selectedFileId: backendFileId });
          toast.success('File uploaded', `${file.name} is stored. Column preview is available for CSV; Parquet is used by the server as uploaded.`);
          continue;
        }

        // Check for parse errors
        if (parsedData.parseErrors.length > 0) {
          logger.warn('CSV parse warnings:', parsedData.parseErrors);
        }

        // Remove temp file and add with backend ID
        removeFile(tempId);

        const finalFile: UploadedFile = {
          id: backendFileId,  // Use backend file ID for workflow execution
          name: file.name,
          size: file.size,
          rows: parsedData.rowCount,
          columns: parsedData.columns.length,
          status: 'ready',
          uploadedAt: new Date(),
          parsedData,
        };

        addFile(finalFile);

        // Reset workflow settings to clear stale column roles from previous datasets
        resetWorkflowForNewData(true);

        // Always auto-select newly uploaded files and detect column roles
        setDataConfig({ selectedFileId: backendFileId });
        autoDetectColumnRoles(parsedData);

        completeMilestone('data_uploaded');
        toast.success('File uploaded', `${file.name} is ready (${parsedData.rowCount.toLocaleString()} rows, ${parsedData.columns.length} columns)`);
      } catch (error) {
        logger.error('File parsing error:', error);
        updateFile(tempId, { status: 'error' });
        toast.error('Parse error', `Failed to parse ${file.name}`);
      }
    }
  };

  const handleSampleDataset = async (entry: ExampleDataset) => {
    const { name } = entry;
    // Reset workflow settings to clear stale column roles from previous datasets
    resetWorkflowForNewData(true);


    // First, call the backend to register the data for workflow execution
    let backendFileId: string | null = null;
    let backendResult: { file_id: string; rows: number; columns: Array<{ name: string; dtype: string; nullable: boolean; unique_count: number; sample_values: unknown[] }>; preview: Record<string, unknown>[] } | null = null;
    try {
      const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';
      const response = await apiFetch(`${API_BASE_URL}${exampleLoadPath(name)}`, {
        method: 'POST',
      });

      if (response.ok) {
        backendResult = await response.json();
        backendFileId = backendResult?.file_id ?? null;
      } else {
        // Backend is reachable but genuinely has no dataset matching `name`
        // (e.g. a catalog entry with no real backing file). Surface this
        // honestly instead of silently falling back to a locally-generated
        // preview that has no corresponding server-side file -- that combo
        // is exactly what produces a fabricated "match" for a dataset that
        // was never actually loaded, and a later "Run Workflow" would fail
        // with a confusing, seemingly-unrelated error.
        let detail = '';
        try {
          const errorBody = await response.json();
          detail = errorBody?.detail ?? '';
        } catch {
          // non-JSON error body -- fall through to the generic message
        }
        // A server fault's own text is not shown; a 4xx sentence is.
        detail = userFacingMessage(response.status, detail, detail);
        toast.error(
          'Sample dataset unavailable',
          detail
            ? `${detail} Upload a CSV instead.`
            : `"${name}" could not be loaded from the server (HTTP ${response.status}). Upload a CSV instead.`,
          { label: 'Upload a CSV', onClick: () => fileInputRef.current?.click() }
        );
        return;
      }
    } catch {
      logger.debug('Backend not available, using local data only');
    }

    // Preview data: when the backend actually registered a real file, its
    // response IS the data "Run Workflow" will execute against, so the
    // preview must come from it -- never substitute the local synthetic
    // generator here, since that can silently show columns that don't exist
    // in the real, server-side dataset. The local generator is only used as
    // an offline-demo fallback when the backend could not be reached at all.
    let parsedData: ParsedCSV;
    if (backendResult) {
      const columns: string[] = backendResult.columns.map(c => c.name);
      const dtypes: Record<string, string> = {};
      const columnInfo: ParsedCSV['columnInfo'] = backendResult.columns.map(c => {
        // Normalize pandas datetime precisions (datetime64[us]/[ms]/...) to the
        // frontend's canonical 'datetime64[ns]' so date-role auto-detection fires.
        const dtype = c.dtype.startsWith('datetime64') ? 'datetime64[ns]' : c.dtype;
        dtypes[c.name] = dtype;
        return {
          name: c.name,
          dtype,
          nullCount: c.nullable ? 1 : 0,
          uniqueCount: c.unique_count,
          sample: c.sample_values,
        };
      });
      parsedData = {
        columns,
        data: backendResult.preview,
        dtypes,
        columnInfo,
        rowCount: backendResult.rows,
        parseErrors: [],
      };
    } else {
      parsedData = generateSampleDataset(name);
    }

    if (parsedData.columns.length === 0) {
      // Neither a real backend file nor a local generator could produce
      // this dataset -- there is nothing to load. Don't register a phantom
      // file entry and claim success over it.
      toast.error('Sample dataset unavailable', `"${name}" could not be loaded.`);
      return;
    }

    // Use backend file ID if available, otherwise generate local ID (offline demo only)
    const fileId = backendFileId || `file-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;

    const newFile: UploadedFile = {
      id: fileId,
      name,
      size: 0,
      rows: 0,
      columns: 0,
      status: 'processing',
      uploadedAt: new Date(),
      // Kept on the entry so selecting it again assigns the same roles.
      ...(entry.roles ? { sampleRoles: entry.roles } : {}),
    };

    addFile(newFile);

    updateFile(fileId, {
      status: 'ready',
      rows: parsedData.rowCount,
      columns: parsedData.columns.length,
      size: JSON.stringify(parsedData.data).length,
      parsedData,
    });

    // Always auto-select newly loaded sample and detect column roles
    setDataConfig({ selectedFileId: fileId });
    autoDetectColumnRoles(parsedData, entry.roles);

    completeMilestone('data_uploaded');
    toast.success('Sample loaded', `${name} is ready (${parsedData.rowCount.toLocaleString()} rows)`);
  };

  /**
   * Assign column roles for a newly selected dataset. `hints` are the roles
   * the server's sample listing declares for a bundled dataset: a hinted
   * column that exists replaces the heuristic for that role, and a hinted
   * group of null means the dataset has no group. Without hints every role is
   * guessed from names and dtypes.
   */
  const autoDetectColumnRoles = (data: ParsedCSV, hints?: ExampleRoleHints) => {
    const { setTimeSeriesSplitConfig } = useWorkflowStore.getState();
    const hinted = (name: string | null | undefined) =>
      name ? data.columnInfo.find(c => c.name === name) ?? null : null;

    // Auto-detect date column
    const dateCol = hinted(hints?.date) ?? data.columnInfo.find(c => c.dtype === 'datetime64[ns]');
    if (dateCol) {
      setColumnRole(dateCol.name, 'date');
      // Time-series defaults: walk-forward on when a date is present
      setTimeSeriesSplitConfig({ cvEnabled: true, splitType: 'time' });
    } else {
      // Ultrareview DASH-NODATE: tabular / no-date datasets must not inherit
      // walk-forward CV (cvEnabled:true) or Start is hard-blocked with no
      // visible control to disable it (Quick-check tiles are date-gated).
      setTimeSeriesSplitConfig({ cvEnabled: false, splitType: 'random' });
    }

    // Auto-detect outcome: conventional names (y, target, ...) first, then
    // sales/value-like names, then the first numeric column (pickOutcomeColumn).
    const hintedOutcome = hinted(hints?.outcome);
    const outcomeName = hintedOutcome ? hintedOutcome.name : pickOutcomeColumn(data.columnInfo);
    const outcomeCol = outcomeName ? data.columnInfo.find(c => c.name === outcomeName) ?? null : null;

    if (outcomeCol) {
      setColumnRole(outcomeCol.name, 'outcome');
    }

    // Auto-detect group column (categorical OR numeric with few unique values)
    // Include both object dtype and int64 with small cardinality (e.g., store IDs)
    const potentialGroupCols = data.columnInfo.filter(c =>
      (c.dtype === 'object' || c.dtype === 'int64') &&
      c.uniqueCount > 1 &&
      c.uniqueCount <= 30 &&
      c.name !== outcomeCol?.name && // Don't use outcome as group
      c.name !== dateCol?.name // Don't use date as group
    );
    let selectedGroupCol: string | null = null;
    // A sample that declares its group (or declares that it has none) is not guessed.
    const groupIsDeclared = hints !== undefined && hints.group !== undefined;
    const declaredGroup = groupIsDeclared ? hinted(hints?.group) : null;
    if (groupIsDeclared ? declaredGroup !== null : potentialGroupCols.length > 0) {
      const groupCol = declaredGroup ?? (
        // Prefer columns with group-like names
        potentialGroupCols.find(c =>
          /group|store|region|category|type|segment|id$/i.test(c.name)
        ) || (
          // Fallback: any string/object column with low cardinality (<30 unique)
          potentialGroupCols.find(c => c.dtype === 'object' && c.uniqueCount <= 30)
        )
      );
      if (groupCol) {
        setColumnRole(groupCol.name, 'group');
        selectedGroupCol = groupCol.name;
        // WF-1: Auto-switch to nested fit mode when grouping column is detected
        setWorkflowSetConfig({ fitMode: 'nested' });
        toast.info(
          'Grouped data detected',
          `Auto-selected "${groupCol.name}" as grouping column (${groupCol.uniqueCount} groups). Fit mode set to Nested.`
        );
      }
    }

    // Auto-set all remaining numeric columns as predictors
    const predictorCols = data.columnInfo.filter(c =>
      ['int64', 'float64'].includes(c.dtype) &&
      c.name !== dateCol?.name &&
      c.name !== outcomeCol?.name &&
      c.name !== selectedGroupCol
    );
    for (const col of predictorCols) {
      setColumnRole(col.name, 'predictor');
    }
  };

  const selectFile = (file: UploadedFile) => {
    if (file.status === 'ready') {
      // If switching to a different file, reset all workflow settings
      if (dataConfig.selectedFileId && dataConfig.selectedFileId !== file.id) {
        resetWorkflowForNewData(true); // Keep files, reset everything else
      }
      setDataConfig({ selectedFileId: file.id });
      if (file.parsedData) {
        // A bundled sample keeps the roles its listing declared when it was loaded.
        autoDetectColumnRoles(file.parsedData, file.sampleRoles);
      }
    }
  };

  const handleRemoveFile = (id: string) => {
    removeFile(id);
    if (dataConfig.selectedFileId === id && files.length > 1) {
      const otherFile = files.find(f => f.id !== id && f.status === 'ready');
      if (otherFile) {
        setDataConfig({ selectedFileId: otherFile.id });
      }
    }
  };

  const formatFileSize = (bytes: number) => {
    if (bytes === 0) return 'Sample';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  // Column role options
  const roleOptions = [
    { value: 'predictor', label: 'Predictor' },
    { value: 'outcome', label: 'Outcome (Y)' },
    { value: 'date', label: 'Date Index' },
    { value: 'group', label: 'Group' },
    { value: 'vintage', label: 'Vintage' },
    { value: 'id', label: 'ID (exclude)' },
    { value: 'exclude', label: 'Exclude' },
  ];

  // Build table columns from parsed data
  const previewColumns: Column<Record<string, unknown>>[] = preview
    ? preview.columns.map(col => {
        const colInfo = preview.columnInfo.find(c => c.name === col);
        return {
          key: col,
          // One line per cell in landscape; portrait shows the rows as cards,
          // where long values have to wrap.
          className: 'landscape:whitespace-nowrap',
          header: (
            <div className="flex flex-col gap-0.5">
              <span>{col}</span>
              <span className={`text-xs font-normal ${DTYPE_COLORS[colInfo?.dtype || 'object']}`}>
                {colInfo?.dtype || 'unknown'}
              </span>
            </div>
          ),
          render: (value) => {
            if (value === null || value === undefined) {
              return <span className="text-[var(--text-muted)] italic">null</span>;
            }
            if (typeof value === 'boolean') {
              return value ? (
                <Check className="w-4 h-4 text-[var(--accent-text)]" />
              ) : (
                <X className="w-4 h-4 text-[var(--text-muted)]" />
              );
            }
            if (typeof value === 'number') {
              return <span className="num font-mono">{value.toLocaleString()}</span>;
            }
            return String(value);
          },
        };
      })
    : [];

  // Get column role for display
  const getColumnRole = (colName: string) => {
    const role = dataConfig.columnRoles.find(r => r.column === colName);
    return role?.role || 'predictor';
  };

  // One role story, shared with Explore. Roles win; scalars fill a gap.
  const sharedRoles = resolvedRoles(dataConfig);
  const outcomeColumn = sharedRoles.outcomeColumn || '';
  const dateColumn = sharedRoles.dateColumn || '';
  const groupColumn = sharedRoles.groupColumn || '';
  const vintageColumn = dataConfig.asOf?.vintageColumn || '';

  // Get columns suitable for each role
  const columnOptions = useMemo(() => {
    if (!preview) return { outcome: [], date: [], group: [] };

    const numericCols = preview.columnInfo
      .filter(c => ['int64', 'float64'].includes(c.dtype))
      .map(c => ({ value: c.name, label: c.name }));

    const dateCols = preview.columnInfo
      .filter(c => c.dtype === 'datetime64[ns]' || c.name.toLowerCase().includes('date'))
      .map(c => ({ value: c.name, label: c.name }));

    // Likely series keys first; the target, dates and continuous columns stay
    // on offer but come last and say why they are unlikely.
    const categoricalCols = buildGroupColumnOptions(preview.columnInfo, {
      outcomeColumn,
      dateColumn,
      vintageColumn,
      rowCount: preview.rowCount,
    }).map(({ value, label }) => ({ value, label }));

    return {
      outcome: [{ value: '', label: 'Select target variable...' }, ...numericCols],
      date: [{ value: '', label: 'No date column' }, ...dateCols],
      group: [{ value: '', label: 'No grouping (single model)' }, ...categoricalCols],
    };
  }, [preview, outcomeColumn, dateColumn, vintageColumn]);

  // Fetch validation warnings when file and columns are configured
  useEffect(() => {
    if (!dataConfig.selectedFileId || !outcomeColumn) {
      setValidationWarnings([]);
      setValidationStatus('idle');
      return;
    }

    const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';
    const params = new URLSearchParams();
    if (outcomeColumn) params.set('target', outcomeColumn);
    if (dateColumn) params.set('date', dateColumn);
    if (groupColumn) params.set('group', groupColumn);
    if (vintageColumn) params.set('vintage', vintageColumn);

    setValidationStatus('loading');

    apiFetch(`${API_BASE_URL}/data/validate/${dataConfig.selectedFileId}?${params.toString()}`)
      .then(res => {
        if (!res.ok) throw new Error(`Validation failed: ${res.status}`);
        return res.json();
      })
      .then(data => {
        setValidationWarnings(data.warnings || []);
        setValidationStatus('done');
      })
      .catch(err => {
        logger.debug('Validation endpoint not available:', err);
        setValidationStatus('idle');
      });
  }, [dataConfig.selectedFileId, outcomeColumn, dateColumn, groupColumn, vintageColumn]);

  // Repeated observation dates get their own notice with actions; the general
  // list shows everything else.
  const repeatedDates = repeatedDatesNotice(validationWarnings, { groupColumn, vintageColumn });
  const generalWarnings = withoutRepeatedDates(validationWarnings);
  const goToRepeatedDatesControl = (action: RepeatedDatesAction) => {
    const control = document.getElementById(REPEATED_DATES_ACTION_TARGETS[action]);
    if (!control) return;
    control.scrollIntoView({ block: 'center' });
    control.focus();
  };

  // Handle key column changes
  const handleOutcomeChange = (value: string) => {
    // Clear old outcome column
    if (outcomeColumn) {
      setColumnRole(outcomeColumn, 'predictor');
    }
    if (!value) return;

    setColumnRole(value, 'outcome');

    // Enh 5: classification-first UX. When the new target looks categorical
    // (dtype=object/category/bool OR int with <20 uniques), switch the
    // default metric set to {accuracy, precision, recall, f1}. We only flip
    // when the metrics list still matches a regression default so user
    // customisations are preserved.
    if (!preview) return;
    const col = preview.columnInfo.find((c) => c.name === value);
    if (!col) return;

    const task = inferTaskType({
      dtype: col.dtype,
      unique_count: col.uniqueCount,
    });
    const nextMetrics = defaultMetricsForTask(task);

    // "Looks like the store's regression default" signature — every current
    // metric is in the regression bucket. This avoids clobbering users who
    // have explicitly curated a metric set.
    const regressionDefaults = new Set(['rmse', 'mae', 'rsq', 'smape', 'mape']);
    // Pull fresh metrics off the store each invocation so we don't accumulate
    // stale closures.
    const currentMetrics = useWorkflowStore.getState().workflowSetConfig.metrics;
    const isStillDefault =
      currentMetrics.length > 0 &&
      currentMetrics.every((m) => regressionDefaults.has(m));

    if (task === 'classification' && isStillDefault) {
      setWorkflowSetConfig({
        metrics: nextMetrics,
        primaryMetric: nextMetrics[0] ?? 'accuracy',
      });
    }
  };

  const handleDateChange = (value: string) => {
    // Clear old date column
    if (dateColumn) {
      setColumnRole(dateColumn, 'predictor');
    }
    if (value) {
      setColumnRole(value, 'date');
    }
  };

  const handleGroupChange = (value: string) => {
    // Clear old group column
    if (groupColumn) {
      setColumnRole(groupColumn, 'predictor');
    }
    if (value) {
      setColumnRole(value, 'group');
    }
  };

  // Compute NaN stats when target/date/group columns change
  useEffect(() => {
    if (!preview || !outcomeColumn) {
      // Reset NaN handling when no target is selected
      if (dataConfig.nanHandling.targetNanCount > 0) {
        setDataConfig({
          nanHandling: {
            ...dataConfig.nanHandling,
            targetNanCount: 0,
            targetNanPercent: 0,
            trailingNanCount: 0,
            scatteredNanCount: 0,
            maxActualDate: null,
            affectedGroups: [],
            enabled: false,
            strategy: 'none',
          },
        });
      }
      return;
    }

    const stats = computeNanStats(preview, outcomeColumn, dateColumn || null, groupColumn || null);
    setDataConfig({
      nanHandling: {
        ...dataConfig.nanHandling,
        ...stats,
        // Auto-enable with recommended strategy if NaN detected
        enabled: stats.targetNanCount > 0 ? dataConfig.nanHandling.enabled : false,
        strategy: stats.targetNanCount > 0 ? (dataConfig.nanHandling.strategy === 'none' && !dataConfig.nanHandling.enabled ? 'none' : dataConfig.nanHandling.strategy) : 'none',
      },
    });
  }, [preview, outcomeColumn, dateColumn, groupColumn]);

  // Compute estimated remaining rows after NaN handling
  const nanRowsAfter = useMemo(() => {
    if (!preview) return 0;
    const total = preview.rowCount;
    const { strategy, targetNanCount, trailingNanCount, scatteredNanCount } = dataConfig.nanHandling;
    switch (strategy) {
      case 'drop_na':
        return total - targetNanCount;
      case 'truncate':
        return total - trailingNanCount;
      case 'truncate_and_drop':
        return total - trailingNanCount - scatteredNanCount;
      default:
        return total;
    }
  }, [preview, dataConfig.nanHandling]);

  const handleNanStrategyChange = (strategy: string) => {
    setDataConfig({
      nanHandling: {
        ...dataConfig.nanHandling,
        enabled: strategy !== 'none',
        strategy: strategy as NanHandlingConfig['strategy'],
      },
    });
  };

  return (
    <div
      data-testid="data-tab-grid"
      className={`@container/data ipad-portrait-stack grid grid-cols-1 gap-6 ${dataTabColumnsClass(Boolean(selectedFile))}`}
    >
      {/* Left Column - Upload and File List. Portrait stacks this above the stage. */}
      <div className="ipad-portrait-full space-y-6">
        {/* Upload Area */}
        <ContextualTooltip
          content="Upload a CSV to get started. You can also pick a sample dataset below."
          placement="right"
          showOnFirstVisit
          tooltipKey="upload-area"
        >
        <Card>
          <CardHeader>
            <Upload className="w-5 h-5" />
            Upload Data
          </CardHeader>
          <CardContent>
            <div
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              className={`
                border-2 border-dashed rounded-lg p-8 text-center transition-colors cursor-pointer
                ${isDragging
                  ? 'border-[var(--primary)] bg-[color-mix(in_srgb,var(--primary)_10%,transparent)]'
                  : 'border-[var(--border-secondary)] hover:border-[var(--border-primary)]'
                }
              `}
              onClick={() => fileInputRef.current?.click()}
            >
              <FileSpreadsheet className="w-12 h-12 mx-auto mb-4 text-[var(--text-muted)]" />
              <p className="text-[var(--text-primary)] font-medium mb-1">
                {/* H-P2-14: touch has no drop or click; say what the tap does. */}
                <span className="[@media(pointer:coarse)]:hidden">Drop files here or click to upload</span>
                <span className="hidden [@media(pointer:coarse)]:inline">Tap to choose a CSV or Parquet file</span>
              </p>
              <p className="text-sm text-[var(--text-muted)] mb-1">
                Supports CSV and Parquet files
              </p>
              {/* M-S4: surface the 100 MB server-side cap so users don't
                  stall the uploader on oversize files. */}
              <p className="text-xs text-[var(--text-muted)] mb-4">
                Maximum file size: 100 MB (CSV)
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,.parquet,.pq"
                multiple
                onChange={handleFileInput}
                className="absolute w-0 h-0 opacity-0 overflow-hidden pointer-events-none"
                tabIndex={-1}
                data-testid="data-upload-input"
              />
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  fileInputRef.current?.click();
                }}
                className="shell-hit inline-flex items-center justify-center gap-2 rounded-md font-medium transition-colors duration-200 px-3 py-1.5 text-xs border border-[var(--primary)] text-[var(--accent-text)] bg-transparent hover:bg-[var(--primary)] hover:text-[var(--on-primary)] cursor-pointer"
              >
                Browse Files
              </button>
            </div>
          </CardContent>
        </Card>

        </ContextualTooltip>

        {/* F1: demote the dataset-library cards (Saved + Example) into a
            collapsible rail. Once a file is loaded they collapse so Upload (and
            the Column Roles card in the right column) stay above the fold; with
            no file yet they default open so first-time users can pick a sample. */}
        <details
          className="group space-y-6"
          open={libraryOpen}
          onToggle={(event) => setLibraryOpen((event.currentTarget as HTMLDetailsElement).open)}
        >
          <summary className="shell-hit cursor-pointer list-none flex items-center gap-2 px-1 py-1 text-xs font-medium uppercase tracking-wider text-[var(--muted)] hover:text-[var(--on-surface)] transition-colors">
            <ChevronRight className="w-4 h-4 transition-transform group-open:rotate-90" aria-hidden="true" />
            Dataset library
            {savedDatasets.length > 0 && (
              <Badge variant="info" size="sm">{savedDatasets.length} saved</Badge>
            )}
          </summary>
        {/* Saved Datasets */}
        <Card>
          <CardHeader>
            <HardDrive className="w-5 h-5 text-[var(--info)]" />
            Saved Datasets
            {savedDatasets.length > 0 && (
              <Badge variant="info" size="sm" className="ml-auto">{savedDatasets.length} saved</Badge>
            )}
            {selectedFile && selectedFile.status === 'ready' && (
              <button
                onClick={handleSaveCurrentDataset}
                className="ml-2 p-1 rounded-md hover:bg-[color-mix(in_srgb,var(--info)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--info-text)] transition-colors"
                title="Save current dataset for future sessions"
                aria-label="Save current dataset for future sessions"
              >
                <Save className="w-4 h-4" />
              </button>
            )}
          </CardHeader>
          <CardContent>
            {savedDatasetsLoading ? (
              <div className="flex items-center justify-center py-4">
                <Spinner size="sm" />
                <span className="ml-2 text-xs text-[var(--text-muted)]">Loading saved datasets...</span>
              </div>
            ) : savedDatasets.length === 0 ? (
              <div className="text-center py-4">
                <HardDrive className="w-8 h-8 text-[var(--text-muted)] mx-auto mb-2 opacity-40" />
                <p className="text-xs text-[var(--text-muted)]">No saved datasets yet</p>
                <p className="text-xs text-[var(--text-muted)] mt-1">Upload a file and click the save icon to bookmark it</p>
              </div>
            ) : (
              <>
                {/* H2/M6: search filter + bulk-delete */}
                {/* R-1: visible labels (not placeholder-only) on both inputs. */}
                <div className="flex flex-col gap-2 mb-2">
                  <div className="flex-1 flex flex-col gap-1">
                    <label htmlFor="saved-dataset-search" className="text-xs font-medium uppercase tracking-wider text-[var(--muted)]">
                      Filter saved datasets
                    </label>
                    <input
                      id="saved-dataset-search"
                      type="search"
                      value={savedSearch}
                      onChange={(e) => setSavedSearch(e.target.value)}
                      placeholder="e.g. walmart"
                      className="w-full text-xs px-2 py-1 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)]"
                    />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label htmlFor="bulk-delete-prefix" className="text-xs font-medium uppercase tracking-wider text-[var(--muted)]">
                      Bulk-delete by prefix
                    </label>
                    <div className="flex items-center gap-1">
                      <input
                        id="bulk-delete-prefix"
                        type="text"
                        value={bulkPrefix}
                        onChange={(e) => setBulkPrefix(e.target.value)}
                        placeholder="e.g. test_data_"
                        className="min-w-0 flex-1 text-xs px-2 py-1 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)]"
                      />
                      <button
                        type="button"
                        onClick={() => handleBulkDeleteByPrefix(bulkPrefix)}
                        disabled={bulkDeleting || !bulkPrefix.trim()}
                        className="shrink-0 whitespace-nowrap text-xs px-2 py-1 rounded-md bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--destructive-text)] hover:bg-[color-mix(in_srgb,var(--destructive)_30%,transparent)] disabled:opacity-50 transition-colors"
                        title="Delete every saved dataset whose filename starts with the prefix"
                      >
                        {bulkDeleting ? <Spinner size="sm" /> : 'Bulk Delete'}
                      </button>
                    </div>
                  </div>
                </div>
              <div className="space-y-2 max-h-60 overflow-y-auto">
                {filterDatasets(savedDatasets, savedSearch).map((dataset) => (
                  <div
                    key={dataset.file_id}
                    data-testid="saved-dataset-row"
                    title={`file_id: ${dataset.file_id}`}
                    className="flex flex-wrap items-start gap-x-3 gap-y-2 px-3 py-3 rounded-lg
                      bg-[var(--bg-tertiary)] hover:bg-[var(--bg-hover)] transition-colors border border-transparent hover:border-[var(--border-primary)]"
                  >
                    <FileSpreadsheet className="w-5 h-5 text-[var(--info)] mt-0.5 flex-shrink-0" />
                    {/* The text block keeps at least 9rem: in the narrow rail the
                        Load and delete buttons drop to their own line and the
                        name gets the full width of the row. */}
                    <div className="flex-1 min-w-[9rem]">
                      <div className="min-w-0">
                        <span
                          data-testid="saved-dataset-name"
                          className={SAVED_DATASET_NAME_CLASS}
                          title={dataset.name}
                        >
                          {dataset.name}
                        </span>
                        {dataset.file_id.startsWith('example-') && (
                          // A bundled example shares its file name with any upload
                          // of the same file; the label tells the seeded copy,
                          // which carries the example's roles, from the others.
                          <span
                            data-testid="saved-dataset-example"
                            className="ml-2 inline-block rounded border border-[var(--border-primary)] px-1.5 text-xs text-[var(--text-secondary)] align-middle"
                          >
                            Example
                          </span>
                        )}
                        {formatSavedRoles(dataset.column_roles) && (
                          <p className="text-xs text-[var(--text-muted)] break-words" data-testid={`saved-roles-${dataset.file_id}`}>
                            {formatSavedRoles(dataset.column_roles)}
                          </p>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 mt-1 text-xs text-[var(--text-muted)]">
                        <span className="num">{dataset.rows.toLocaleString()} rows</span>
                        <span className="num">{dataset.columns} cols</span>
                        <span className="num">{formatBytes(dataset.file_size_bytes)}</span>
                        <span className="flex items-center gap-0.5">
                          <Clock className="w-3 h-3" />
                          {formatRelativeTime(dataset.saved_at)}
                        </span>
                      </div>
                    </div>
                    <div className="flex items-center gap-1 flex-shrink-0">
                      <button
                        onClick={() => handleLoadSavedDataset(dataset)}
                        disabled={loadingDatasetId === dataset.file_id}
                        title={`Load ${dataset.name}`}
                        aria-label={`Load "${dataset.name}"`}
                        className="shell-hit px-2 py-1 text-xs font-medium rounded-md bg-[color-mix(in_srgb,var(--info)_20%,transparent)] text-[var(--info-text)] hover:bg-[color-mix(in_srgb,var(--info)_30%,transparent)] disabled:opacity-50 transition-colors"
                      >
                        {loadingDatasetId === dataset.file_id ? (
                          <Spinner size="sm" />
                        ) : (
                          'Load'
                        )}
                      </button>
                      <button
                        onClick={() => handleDeleteSavedDataset(dataset)}
                        disabled={deletingDatasetId === dataset.file_id}
                        className="shell-hit inline-flex items-center justify-center p-1 rounded-md hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--destructive-text)] disabled:opacity-50 transition-colors"
                        title="Remove from saved datasets"
                        aria-label={`Remove "${dataset.name}" from saved datasets`}
                      >
                        {deletingDatasetId === dataset.file_id ? (
                          <Spinner size="sm" />
                        ) : (
                          <Trash2 className="w-3.5 h-3.5" />
                        )}
                      </button>
                    </div>
                  </div>
                ))}
              </div>
              </>
            )}
          </CardContent>
        </Card>

        {/* Sample Datasets: the server's listing of its bundled files. The
            heading, the count and the entries appear together once the
            listing has answered. */}
        {exampleDatasets === null ? (
          <Card>
            <CardContent>
              <p className="text-xs text-[var(--text-muted)]" role="status">Loading examples</p>
            </CardContent>
          </Card>
        ) : (
        <Card>
          <CardHeader>
            <Database className="w-5 h-5" />
            Example Datasets
            <Badge variant="info" size="sm" className="ml-auto">{exampleDatasets.length} available</Badge>
          </CardHeader>
          <CardContent>
            <div className="space-y-2">
              {exampleDatasets.map((dataset) => {
                const difficultyColors = {
                  beginner: 'bg-[color-mix(in_srgb,var(--success)_20%,transparent)] text-[var(--success-text)] border-[color-mix(in_srgb,var(--success)_30%,transparent)]',
                  intermediate: 'bg-[color-mix(in_srgb,var(--warning)_20%,transparent)] text-[var(--warning-text)] border-[color-mix(in_srgb,var(--warning)_30%,transparent)]',
                  advanced: 'bg-[color-mix(in_srgb,var(--error)_20%,transparent)] text-[var(--error-text)] border-[color-mix(in_srgb,var(--error)_30%,transparent)]',
                };
                return (
                  <button
                    key={dataset.name}
                    onClick={() => handleSampleDataset(dataset)}
                    className="w-full flex items-start gap-3 px-3 py-3 rounded-lg text-left
                      bg-[var(--bg-tertiary)] hover:bg-[var(--bg-hover)] transition-colors border border-transparent hover:border-[var(--border-primary)]"
                  >
                    <FileSpreadsheet className="w-5 h-5 text-[var(--accent-text)] mt-0.5 flex-shrink-0" />
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="text-sm font-medium text-[var(--text-primary)]">{dataset.name}</span>
                        <span className={`text-xs px-1.5 py-0.5 rounded border ${difficultyColors[dataset.difficulty]}`}>
                          {dataset.difficulty}
                        </span>
                        {dataset.hasGroups && (
                          <span className="text-xs px-1.5 py-0.5 rounded bg-[color-mix(in_srgb,var(--info)_20%,transparent)] text-[var(--info-text)] border border-[color-mix(in_srgb,var(--info)_30%,transparent)]">
                            grouped
                          </span>
                        )}
                      </div>
                      <p className="text-xs text-[var(--text-muted)] mt-0.5">{dataset.description}</p>
                      <div className="flex items-center gap-3 mt-1 text-xs text-[var(--text-muted)]">
                        <span>{dataset.rows.toLocaleString()} rows</span>
                        <span>{dataset.columns} cols</span>
                        <span className="text-[var(--text-secondary)]">{dataset.useCase}</span>
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </CardContent>
        </Card>
        )}
        </details>{/* end Dataset library (F1) */}

        {/* Uploaded Files */}
        {files.length > 0 && (
          <Card>
            <CardHeader>Uploaded Files ({files.length})</CardHeader>
            <CardContent>
              <div className="space-y-2">
                {files.map(file => (
                  <div
                    key={file.id}
                    onClick={() => selectFile(file)}
                    className={`
                      flex items-center gap-3 px-3 py-2 rounded-lg transition-colors
                      ${file.status === 'ready' ? 'cursor-pointer hover:bg-[var(--bg-hover)]' : ''}
                      ${dataConfig.selectedFileId === file.id ? 'bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] border border-[color-mix(in_srgb,var(--primary)_30%,transparent)]' : 'bg-[var(--bg-tertiary)]'}
                    `}
                  >
                    <FileSpreadsheet className="w-4 h-4 shrink-0 text-[var(--text-muted)]" />
                    {/* The left column is 280px: status sits under the name so the
                        name keeps the row's width instead of collapsing to a letter. */}
                    <div className="flex-1 min-w-0">
                      <p className="text-sm text-[var(--text-primary)] truncate" title={file.name}>{file.name}</p>
                      <p className="num text-xs text-[var(--text-muted)]">
                        {formatFileSize(file.size)}
                        {file.rows > 0 && ` • ${file.rows.toLocaleString()} rows`}
                        {file.columns > 0 && ` • ${file.columns} cols`}
                      </p>
                      <div className="mt-1">
                        {file.status === 'uploading' || file.status === 'processing' ? (
                          <Spinner size="sm" />
                        ) : file.status === 'ready' ? (
                          <StatusBadge status="completed" size="sm" />
                        ) : (
                          <StatusBadge status="failed" size="sm" />
                        )}
                      </div>
                    </div>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        handleRemoveFile(file.id);
                      }}
                      className="shell-hit inline-flex items-center justify-center p-1 hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] rounded transition-colors"
                      title={`Remove ${file.name}`}
                      aria-label={`Remove ${file.name}`}
                    >
                      <X className="w-4 h-4 text-[var(--text-muted)] hover:text-[var(--destructive)]" />
                    </button>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        )}
      </div>

      {/* Stage: one column at every width. Column roles first, then the preview. */}
      <div className="ipad-portrait-full flex min-w-0 flex-col gap-6">
        <div className="order-1 flex min-w-0 flex-col gap-6">
        {/* === Column Assignment === */}

        {/* Key Column Selection */}
        {preview && (
          <Card>
            <CardHeader className="flex-wrap">
              <Settings className="w-5 h-5 shrink-0 text-[var(--accent-text)]" />
              <span className="min-w-0">Column Role Assignment</span>
              {selectedFile && (
                <>
                  <Badge variant="info" size="sm" className="ml-2">
                    {selectedFile.name}
                  </Badge>
                  <div className="ml-auto flex items-center gap-1">
                    {/* The preview card sits below the role cards; this opens
                        the same full-screen table from the first screen. */}
                    <button
                      type="button"
                      onClick={() => setPreviewFullscreen(true)}
                      className="shell-hit inline-flex items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] transition-colors"
                      title="Open the data preview"
                      aria-label="Preview data"
                      data-testid="roles-preview-data"
                    >
                      <Eye className="w-4 h-4" aria-hidden="true" />
                      <span className="hidden sm:inline">Preview data</span>
                    </button>
                    {/* Preset menu toggle */}
                    <div className="relative">
                      <button
                        onClick={() => setShowPresetMenu(!showPresetMenu)}
                        className={`shell-hit inline-flex items-center justify-center p-1.5 rounded-lg transition-colors ${
                          showPresetMenu ? 'bg-[color-mix(in_srgb,var(--info)_20%,transparent)] text-[var(--info-text)]' : 'hover:bg-[var(--bg-hover)] text-[var(--text-muted)]'
                        }`}
                        title="Save / load column role presets"
                        aria-label="Save / load column role presets"
                        aria-expanded={showPresetMenu}
                      >
                        <FolderOpen className="w-4 h-4" />
                      </button>
                      {showPresetMenu && (
                        <div className="absolute right-0 top-full mt-1 z-[var(--z-dropdown)] w-72 rounded-lg bg-[var(--bg-secondary)] border border-[var(--border-primary)] shadow-lg">
                          <div className="p-3 space-y-3">
                            {/* Save current */}
                            <div>
                              <label className="text-xs font-medium text-[var(--text-secondary)] mb-1.5 block">
                                Save Current Roles
                              </label>
                              <div className="flex gap-1.5">
                                <input
                                  type="text"
                                  value={presetSaveName}
                                  onChange={(e) => setPresetSaveName(e.target.value)}
                                  placeholder="Preset name..."
                                  className="flex-1 text-xs px-2.5 py-1.5 rounded-md bg-[var(--bg-tertiary)] border border-[var(--border-secondary)] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--info)]"
                                  onKeyDown={(e) => {
                                    if (e.key === 'Enter' && presetSaveName.trim()) {
                                      saveColumnPreset(presetSaveName.trim(), selectedFile?.name || 'unknown');
                                      setPresetSaveName('');
                                      toast.success(`Preset "${presetSaveName.trim()}" saved`);
                                    }
                                  }}
                                />
                                <button
                                  onClick={() => {
                                    if (presetSaveName.trim()) {
                                      saveColumnPreset(presetSaveName.trim(), selectedFile?.name || 'unknown');
                                      setPresetSaveName('');
                                      toast.success(`Preset "${presetSaveName.trim()}" saved`);
                                    }
                                  }}
                                  disabled={!presetSaveName.trim()}
                                  className="shell-hit inline-flex items-center justify-center p-1.5 rounded-md bg-[color-mix(in_srgb,var(--info)_20%,transparent)] text-[var(--info-text)] hover:bg-[color-mix(in_srgb,var(--info)_30%,transparent)] disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
                                  title="Save preset"
                                  aria-label="Save column role preset"
                                >
                                  <Save className="w-3.5 h-3.5" />
                                </button>
                              </div>
                            </div>

                            {/* Saved presets list */}
                            {columnPresets.length > 0 && (
                              <div>
                                <label className="text-xs font-medium text-[var(--text-secondary)] mb-1.5 block">
                                  Saved Presets
                                </label>
                                <div className="space-y-1 max-h-40 overflow-y-auto">
                                  {columnPresets.map((preset) => (
                                    <div
                                      key={preset.id}
                                      className="flex items-center gap-2 px-2.5 py-1.5 rounded-md bg-[var(--bg-tertiary)] border border-[var(--border-secondary)] group"
                                    >
                                      <button
                                        onClick={() => {
                                          loadColumnPreset(preset.id);
                                          setShowPresetMenu(false);
                                          toast.success(`Loaded preset "${preset.name}"`);
                                        }}
                                        className="shell-hit flex-1 text-left min-w-0"
                                        title={`Load preset (from ${preset.datasetName})`}
                                      >
                                        <span className="text-xs text-[var(--text-primary)] font-medium truncate block">
                                          {preset.name}
                                        </span>
                                        <span className="text-xs text-[var(--text-muted)] truncate block">
                                          {preset.datasetName} &middot; {preset.columnRoles.length} cols
                                        </span>
                                      </button>
                                      <button
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          // H-P1-36: one tap, with Undo (restores the stored list).
                                          const snapshot = columnPresets;
                                          deleteColumnPreset(preset.id);
                                          toastWithUndo(`Deleted preset "${preset.name}"`, () =>
                                            useWorkflowStore.setState({ columnPresets: snapshot }),
                                          );
                                        }}
                                        // H-P1-36: always visible on touch; hover-reveal only where hover exists.
                                        className="shell-hit inline-flex items-center justify-center p-1 rounded [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 focus-visible:opacity-100 hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--destructive-text)] transition-colors"
                                        title="Delete preset"
                                        aria-label={`Delete preset "${preset.name}"`}
                                      >
                                        <Trash2 className="w-3 h-3" />
                                      </button>
                                    </div>
                                  ))}
                                </div>
                              </div>
                            )}

                            {columnPresets.length === 0 && (
                              <p className="text-xs text-[var(--text-muted)] text-center py-1">
                                No saved presets yet
                              </p>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                    {/* Advanced config toggle */}
                    <button
                      onClick={() => setShowColumnConfig(!showColumnConfig)}
                      className={`shell-hit inline-flex items-center gap-1.5 p-1.5 rounded-lg text-xs font-medium transition-colors ${
                        showColumnConfig ? 'bg-[color-mix(in_srgb,var(--primary)_20%,transparent)] text-[var(--accent-text)]' : 'hover:bg-[var(--bg-hover)]'
                      }`}
                      title="Show advanced column configuration"
                      aria-label="Show advanced column configuration"
                      aria-expanded={showColumnConfig}
                    >
                      <Settings className="w-4 h-4" />
                      {/* H-P1-37: a text label, not just a tooltip, names where All column roles lives. */}
                      <span>All columns</span>
                    </button>
                  </div>
                </>
              )}
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                {/* Column Types & Roles */}
                <div className="flex flex-wrap gap-2">
                  {preview.columnInfo.map(col => {
                    const role = getColumnRole(col.name);
                    // F-10: single source of truth — the badge text colour matches
                    // the role legend swatch below (and never amber, never a dtype hue).
                    const roleColor = ROLE_COLORS[role] ?? 'text-[var(--primary)]';
                    return (
                      <Badge
                        key={col.name}
                        variant="outline"
                        size="sm"
                        className={`${role === 'exclude' || role === 'id' ? 'opacity-50' : ''}`}
                      >
                        <span className={roleColor}>{col.name}</span>
                        <span className="text-[var(--text-muted)] mx-1">&bull;</span>
                        <span className={DTYPE_COLORS[col.dtype]}>{col.dtype}</span>
                        {col.nullCount > 0 && (
                          <span className="text-[var(--destructive-text)] ml-1">({col.nullCount} null)</span>
                        )}
                      </Badge>
                    );
                  })}
                </div>

                {/* Key Column Selection */}
                <div className="@container p-4 rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-primary)]">
                  <div className="ipad-portrait-stack grid grid-cols-1 gap-4 @min-[640px]:grid-cols-3">
                    {/* Outcome/Target Column */}
                    {/* R-4: the single most-required field — mark it required
                        with a * + aria-required, and flag missing as invalid. */}
                    <div className="space-y-1.5">
                      <label className={`flex items-center gap-2 text-xs font-medium ${ROLE_COLORS.outcome}`}>
                        <Target className="w-3.5 h-3.5" />
                        Target Variable (Y)
                        <span className="text-[var(--destructive-text)]" aria-hidden="true">*</span>
                        <span className="sr-only">(required)</span>
                      </label>
                      <Select
                        value={outcomeColumn}
                        onChange={handleOutcomeChange}
                        options={columnOptions.outcome}
                        className="shell-hit w-full"
                        aria-required={true}
                        aria-invalid={!outcomeColumn || undefined}
                        aria-label="Target variable (required)"
                      />
                      <p className="text-xs text-[var(--text-muted)]">
                        {outcomeColumn
                          ? 'The variable you want to predict'
                          : 'Required — select the variable you want to predict'}
                      </p>
                    </div>

                    {/* Date Column */}
                    <div className="space-y-1.5">
                      <label className={`flex items-center gap-2 text-xs font-medium ${ROLE_COLORS.date}`}>
                        <Calendar className="w-3.5 h-3.5" />
                        Date Column
                      </label>
                      <Select
                        value={dateColumn}
                        onChange={handleDateChange}
                        options={columnOptions.date}
                        className="shell-hit w-full"
                      />
                      <p className="text-xs text-[var(--text-muted)]">
                        Time index for time series analysis
                      </p>
                    </div>

                    {/* Group Column */}
                    <div className="space-y-1.5">
                      <label className={`flex items-center gap-2 text-xs font-medium ${ROLE_COLORS.group}`}>
                        <Users className="w-3.5 h-3.5" />
                        Grouping Column
                      </label>
                      <Select
                        id="data-group-column"
                        aria-label="Grouping column"
                        value={groupColumn}
                        onChange={handleGroupChange}
                        options={columnOptions.group}
                        className="shell-hit w-full"
                      />
                      <p className="text-xs text-[var(--text-muted)]">
                        For nested/panel models (e.g., by country, store)
                      </p>
                    </div>
                  </div>
                </div>

                {/* Advanced Column Configuration Panel */}
                {showColumnConfig && (
                  <div className="@container p-4 rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-primary)]">
                    <h4 className="text-sm font-medium text-[var(--text-primary)] mb-3">Advanced: All Column Roles</h4>
                    {/* F-17: a label→select definition list, 2-up where the card is
                        wide enough. A narrow card (a phone) stacks each name above
                        its select and wraps it, so look-alike names such as
                        brent_cracking_... and brent_hydroskimming_... are shown in
                        full; the wide layout keeps name left, role right. */}
                    <dl className="ipad-portrait-stack grid grid-cols-1 gap-x-6 gap-y-2 @min-[520px]:grid-cols-2">
                      {preview.columns.map(col => (
                        <div
                          key={col}
                          data-testid="column-role-row"
                          className={COLUMN_ROLE_ROW_CLASS}
                        >
                          <dt
                            data-testid="column-role-name"
                            className={COLUMN_ROLE_NAME_CLASS}
                            title={col}
                          >
                            {col}
                          </dt>
                          <dd>
                            <Select
                              value={getColumnRole(col)}
                              onChange={(value) => setColumnRole(col, value as ColumnRole['role'])}
                              options={roleOptions}
                              className="shell-hit text-xs !py-1"
                              aria-label={`Role for column ${col}`}
                            />
                          </dd>
                        </div>
                      ))}
                    </dl>
                    {/* F-10 / F-29: each legend swatch uses the disjoint role token
                        set (--series-6/2/7) that matches the inline role label above
                        — so the swatch hue describes the label it pairs with and can
                        never collide with a dtype swatch (--series-1/3/4/5/8) on the
                        same card. Colour is paired with each text label (redundant,
                        not the sole carrier); labels use the AA --text-secondary /
                        --text-primary tokens rather than low-contrast small colour
                        words. Amber is intentionally NOT used — it means warnings only. */}
                    <dl className="mt-3 pt-3 border-t border-[var(--border-secondary)] flex flex-wrap gap-x-4 gap-y-1.5 text-sm text-[var(--text-secondary)]">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`w-2.5 h-2.5 rounded-sm ${ROLE_SWATCH.outcome} flex-shrink-0`}
                          aria-hidden="true"
                        />
                        <dt className="font-medium text-[var(--text-primary)]">Outcome</dt>
                        <dd className="text-[var(--text-muted)]">target variable</dd>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`w-2.5 h-2.5 rounded-sm ${ROLE_SWATCH.date} flex-shrink-0`}
                          aria-hidden="true"
                        />
                        <dt className="font-medium text-[var(--text-primary)]">Date</dt>
                        <dd className="text-[var(--text-muted)]">time index</dd>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`w-2.5 h-2.5 rounded-sm ${ROLE_SWATCH.group} flex-shrink-0`}
                          aria-hidden="true"
                        />
                        <dt className="font-medium text-[var(--text-primary)]">Group</dt>
                        <dd className="text-[var(--text-muted)]">panel/nested groups</dd>
                      </div>
                    </dl>
                  </div>
                )}
              </div>
            </CardContent>
          </Card>
        )}

        {/* === Validation & Insights === */}

        {validationStatus === 'done' && repeatedDates && (
          <RepeatedDatesWarning notice={repeatedDates} onAction={goToRepeatedDatesControl} />
        )}

        {/* 1. Data Validation Warnings */}
        {validationStatus === 'done' && generalWarnings.length > 0 && (
          <Card>
            <CardHeader>
              <ShieldAlert className="w-5 h-5 text-[var(--warning)]" />
              Data Validation
              {(() => {
                const criticals = generalWarnings.filter(w => w.severity === 'critical').length;
                const warnings = generalWarnings.filter(w => w.severity === 'warning').length;
                return (
                  <div className="ml-auto flex items-center gap-2">
                    {criticals > 0 && (
                      <Badge variant="error" size="sm">{criticals} critical</Badge>
                    )}
                    {warnings > 0 && (
                      <Badge variant="warning" size="sm">{warnings} warning{warnings !== 1 ? 's' : ''}</Badge>
                    )}
                  </div>
                );
              })()}
            </CardHeader>
            <CardContent>
              <div className="space-y-2">
                {generalWarnings.map((w, idx) => {
                  const icon = w.severity === 'critical'
                    ? <XCircle className="w-4 h-4 text-[var(--error)] shrink-0 mt-0.5" />
                    : w.severity === 'warning'
                    ? <AlertTriangle className="w-4 h-4 text-[var(--warning)] shrink-0 mt-0.5" />
                    : <AlertCircle className="w-4 h-4 text-[var(--info)] shrink-0 mt-0.5" />;
                  const borderColor = w.severity === 'critical'
                    ? 'border-[color-mix(in_srgb,var(--error)_30%,transparent)] bg-[color-mix(in_srgb,var(--error)_5%,transparent)]'
                    : w.severity === 'warning'
                    ? 'border-[color-mix(in_srgb,var(--warning)_30%,transparent)] bg-[color-mix(in_srgb,var(--warning)_5%,transparent)]'
                    : 'border-[color-mix(in_srgb,var(--info)_30%,transparent)] bg-[color-mix(in_srgb,var(--info)_5%,transparent)]';

                  return (
                    <div key={idx} className={`flex items-start gap-2.5 px-3 py-2.5 rounded-lg border ${borderColor}`}>
                      {icon}
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          {w.column && (
                            <Badge variant="outline" size="sm" className="font-mono">{w.column}</Badge>
                          )}
                          <span className="text-sm text-[var(--text-primary)]">{w.message}</span>
                          <Badge variant="outline" size="sm" className="text-xs opacity-60">{w.category}</Badge>
                        </div>
                        {w.detail && (
                          <p className="text-xs text-[var(--text-muted)] mt-1">{w.detail}</p>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </CardContent>
          </Card>
        )}

        {/* Validation passed indicator */}
        {validationStatus === 'done' && validationWarnings.length === 0 && outcomeColumn && (
          <div className="flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[color-mix(in_srgb,var(--success)_10%,transparent)] border border-[color-mix(in_srgb,var(--success)_30%,transparent)]">
            <CheckCircle className="w-4 h-4 text-[var(--success)]" />
            <span className="text-sm text-[var(--success-text)] font-medium">Data validation passed -- no issues detected</span>
          </div>
        )}

        {/* Date Range Banner */}
        {preview && (
          <DateRangeBanner parsedData={preview} dateColumn={dateColumn} />
        )}

        {preview && selectedFile && (
          <DateWindowCard fileId={selectedFile.id} />
        )}

        {preview && selectedFile && (
          <AsOfCard fileId={selectedFile.id} />
        )}

        {/* Group Categories */}
        {preview && (
          <GroupCategoriesBanner parsedData={preview} groupColumn={groupColumn} />
        )}

        {preview && (
          <FilteredDatasetCard
            savedDatasets={savedDatasets}
            onRefreshSaved={refreshSavedDatasets}
            onAutoDetect={(data) => autoDetectColumnRoles(data)}
          />
        )}

        {/* H-P1-34: a one-line verdict leads; Insights and the Quality card sit
            behind "Show data details". Nothing is removed, only disclosed. */}
        {preview && (
          <PanelTier
            controlsHatchLabel="Show data details →"
            decision={
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <p className="num text-sm text-[var(--on-surface)]" data-testid="data-verdict">
                {preview.rowCount.toLocaleString()} rows · {preview.columns.length} columns ·{' '}
                {(() => {
                  const missing = preview.columnInfo.reduce((n, c) => n + (c.nullCount || 0), 0);
                  return missing === 0 ? 'no missing values' : `${missing.toLocaleString()} missing values`;
                })()}
              </p>
              </div>
            }
            controls={
              <div className="space-y-6">
        {/* 2-4. Data Insights Panel - date range, group categories, date ranges by group, date gaps */}
        {preview && (
          <DataInsightsPanel
            parsedData={preview}
            dateColumn={dateColumn}
            outcomeColumn={outcomeColumn}
            groupColumn={groupColumn}
          />
        )}

        {/* === Data Quality Summary === */}
        {preview && preview.data.length > 0 && (() => {
          const totalCells = preview.rowCount * preview.columns.length;
          let missingCells = 0;
          const colMissing: Record<string, number> = {};
          for (const col of preview.columns) {
            colMissing[col] = 0;
            for (const row of preview.data) {
              const val = row[col];
              if (val === null || val === undefined || val === '' || (typeof val === 'number' && isNaN(val))) {
                colMissing[col]++;
                missingCells++;
              }
            }
          }
          const missingPct = totalCells > 0 ? ((missingCells / totalCells) * 100) : 0;
          const colsWithMissing = Object.entries(colMissing).filter(([, c]) => c > 0);
          const dtypeCounts: Record<string, number> = {};
          for (const col of preview.columns) {
            const dt = preview.dtypes?.[col] || 'unknown';
            dtypeCounts[dt] = (dtypeCounts[dt] || 0) + 1;
          }

          return (
            <Card>
              <CardHeader>
                <div className="flex items-center gap-2">
                  <Database className="w-4 h-4 text-[var(--accent-text)]" />
                  <span className="font-semibold text-sm">Data Quality Summary</span>
                </div>
                <Badge
                  variant={missingPct === 0 ? 'success' : missingPct < 5 ? 'warning' : 'error'}
                  size="sm"
                  className={missingPct === 0 ? undefined : 'num'}
                >
                  {missingPct === 0 ? 'No Missing' : `${missingPct.toFixed(1)}% Missing`}
                </Badge>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
                  <div className="p-2 bg-[var(--bg-tertiary)] rounded">
                    <div className="text-[var(--text-muted)]">Rows</div>
                    <div className="num font-bold text-[var(--text-primary)]">{preview.rowCount.toLocaleString()}</div>
                  </div>
                  <div className="p-2 bg-[var(--bg-tertiary)] rounded">
                    <div className="text-[var(--text-muted)]">Columns</div>
                    <div className="num font-bold text-[var(--text-primary)]">{preview.columns.length}</div>
                  </div>
                  <div className="p-2 bg-[var(--bg-tertiary)] rounded">
                    <div className="text-[var(--text-muted)]">Missing Cells</div>
                    <div className="num font-bold text-[var(--text-primary)]">{missingCells.toLocaleString()}</div>
                  </div>
                  <div className="p-2 bg-[var(--bg-tertiary)] rounded">
                    <div className="text-[var(--text-muted)]">Column Types</div>
                    <div className="num font-bold text-[var(--text-primary)]">
                      {Object.entries(dtypeCounts).map(([dt, n]) => `${n} ${dt.replace('64', '').replace('[ns]', '')}`).join(', ')}
                    </div>
                  </div>
                </div>
                {colsWithMissing.length > 0 && (
                  <div className="mt-2 text-xs text-[var(--text-muted)]">
                    <span className="font-medium">Columns with missing: </span>
                    {colsWithMissing.slice(0, 5).map(([col, cnt]) => (
                      <Badge key={col} variant="warning" size="sm" className="mr-1 mb-1">
                        {col}: {cnt}
                      </Badge>
                    ))}
                    {colsWithMissing.length > 5 && (
                      <span className="text-[var(--text-muted)]"> +{colsWithMissing.length - 5} more</span>
                    )}
                  </div>
                )}
              </CardContent>
            </Card>
          );
        })()}

              </div>
            }
          />
        )}

        {/* NaN Target Handling Panel */}
        {preview && outcomeColumn && dataConfig.nanHandling.targetNanCount > 0 && (
          <Card>
            <CardHeader>
              <AlertTriangle className="w-5 h-5 text-[var(--warning)]" />
              Target Column: Missing Values Detected
              <Badge variant="warning" size="sm" className="num ml-auto">
                {dataConfig.nanHandling.targetNanCount.toLocaleString()} NaN
              </Badge>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                {/* Summary line */}
                <p className="text-sm text-[var(--text-secondary)]">
                  {/* F-10: the outcome column name reads in the Outcome ROLE colour
                      (--series-6), not amber — amber is reserved for warning chrome
                      (the card icon/badge), so the two meanings stay disjoint. */}
                  <span className={`font-mono ${ROLE_COLORS.outcome}`}>{outcomeColumn}</span> has{' '}
                  <strong className="num text-[var(--text-primary)]">{dataConfig.nanHandling.targetNanCount.toLocaleString()}</strong>{' '}
                  missing values (<span className="num">{dataConfig.nanHandling.targetNanPercent}%</span>)
                </p>

                {/* Breakdown */}
                <div className="p-3 rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-secondary)]">
                  <h4 className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider mb-2">Breakdown</h4>
                  <div className="grid grid-cols-2 gap-2 text-sm">
                    {dateColumn && dataConfig.nanHandling.trailingNanCount > 0 && (
                      <div className="flex justify-between">
                        <span className="text-[var(--text-muted)]">Trailing NaN (future dates):</span>
                        <span className="text-[var(--text-primary)] font-mono">{dataConfig.nanHandling.trailingNanCount.toLocaleString()} rows</span>
                      </div>
                    )}
                    {dataConfig.nanHandling.scatteredNanCount > 0 && (
                      <div className="flex justify-between">
                        <span className="text-[var(--text-muted)]">Scattered NaN (historical):</span>
                        <span className="text-[var(--text-primary)] font-mono">{dataConfig.nanHandling.scatteredNanCount.toLocaleString()} rows</span>
                      </div>
                    )}
                    {dataConfig.nanHandling.maxActualDate && (
                      <div className="flex justify-between">
                        <span className="text-[var(--text-muted)]">Max observation date:</span>
                        <span className="text-[var(--text-primary)] font-mono">{dataConfig.nanHandling.maxActualDate}</span>
                      </div>
                    )}
                    {groupColumn && dataConfig.nanHandling.affectedGroups.length > 0 && (
                      <div className="flex justify-between">
                        <span className="text-[var(--text-muted)]">Affected groups:</span>
                        <span className="text-[var(--text-primary)] font-mono">
                          {dataConfig.nanHandling.affectedGroups.length} groups
                        </span>
                      </div>
                    )}
                  </div>
                </div>

                {/* Strategy selection */}
                <div className="space-y-2">
                  <h4 className="text-sm font-medium text-[var(--text-primary)]">How should missing target values be handled?</h4>
                  <div className="space-y-1.5">
                    {[
                      { value: 'none', label: 'Keep as-is (models may fail)', desc: 'No filtering applied. Some models may error on NaN targets.' },
                      { value: 'drop_na', label: 'Drop rows with missing target', desc: `Remove all ${dataConfig.nanHandling.targetNanCount.toLocaleString()} rows where target is NaN.`, recommended: true },
                      ...(dateColumn ? [
                        { value: 'truncate', label: 'Truncate to last observation date', desc: `Remove ${dataConfig.nanHandling.trailingNanCount.toLocaleString()} trailing rows after ${dataConfig.nanHandling.maxActualDate || 'last actual'}.` },
                        { value: 'truncate_and_drop', label: 'Truncate + drop remaining NaN', desc: `Remove trailing rows and ${dataConfig.nanHandling.scatteredNanCount.toLocaleString()} scattered NaN in history.` },
                      ] : []),
                    ].map((option) => (
                      <label
                        key={option.value}
                        className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-colors ${
                          dataConfig.nanHandling.strategy === option.value
                            ? 'border-[color-mix(in_srgb,var(--primary)_50%,transparent)] bg-[color-mix(in_srgb,var(--primary)_5%,transparent)]'
                            : 'border-[var(--border-secondary)] hover:border-[var(--border-primary)] bg-[var(--bg-tertiary)]'
                        }`}
                      >
                        <input
                          type="radio"
                          name="nan-strategy"
                          value={option.value}
                          checked={dataConfig.nanHandling.strategy === option.value}
                          onChange={(e) => handleNanStrategyChange(e.target.value)}
                          className="mt-0.5 accent-[var(--primary)]"
                        />
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="text-sm text-[var(--text-primary)]">{option.label}</span>
                            {'recommended' in option && option.recommended && (
                              <Badge variant="success" size="sm">Recommended</Badge>
                            )}
                          </div>
                          <p className="text-xs text-[var(--text-muted)] mt-0.5">{option.desc}</p>
                        </div>
                      </label>
                    ))}
                  </div>
                </div>

                {/* Result preview */}
                {dataConfig.nanHandling.strategy !== 'none' && (
                  <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--success)_10%,transparent)] border border-[color-mix(in_srgb,var(--success)_30%,transparent)]">
                    <CheckCircle className="w-4 h-4 text-[var(--success)] shrink-0" />
                    <span className="text-sm text-[var(--success-text)]">
                      After handling: <strong className="num">{nanRowsAfter.toLocaleString()}</strong> rows remain (was <span className="num">{preview.rowCount.toLocaleString()}</span>)
                    </span>
                  </div>
                )}

                {/* Per-group details (collapsible) */}
                {groupColumn && dataConfig.nanHandling.affectedGroups.length > 0 && (
                  <div>
                    <button
                      onClick={() => setNanGroupsExpanded(!nanGroupsExpanded)}
                      className="flex items-center gap-1.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-secondary)] transition-colors"
                    >
                      {nanGroupsExpanded ? (
                        <ChevronDown className="w-3.5 h-3.5" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5" />
                      )}
                      Per-group details ({dataConfig.nanHandling.affectedGroups.length} groups)
                    </button>
                    {nanGroupsExpanded && (
                      <div className="mt-2 space-y-1 pl-5">
                        {dataConfig.nanHandling.affectedGroups.map((g) => (
                          <div key={g.group} className="flex items-center justify-between text-xs">
                            <span className="text-[var(--text-secondary)] font-mono">{g.group}</span>
                            <span className="text-[var(--text-muted)]">
                              {g.nanCount.toLocaleString()} NaN
                              {g.maxDate && (
                                <span className="ml-2 text-[var(--text-muted)] opacity-70">max: {g.maxDate}</span>
                              )}
                              {dataConfig.nanHandling.strategy !== 'none' && (
                                <span className="ml-2 text-[var(--destructive-text)]">removed</span>
                              )}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </CardContent>
          </Card>
        )}

        </div>
        <div className="order-2 min-w-0">
        {/* Data Preview Table */}
        <Card>
          <CardHeader>
            <Eye className="w-5 h-5" />
            Data Preview
            {selectedFile && (
              <Badge variant="info" size="sm" className="ml-2">
                {selectedFile.name}
              </Badge>
            )}
            {preview && (
              <button
                type="button"
                onClick={() => setPreviewFullscreen(true)}
                className="shell-hit ml-auto inline-flex items-center justify-center rounded-md p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                aria-label="Expand data preview"
                title="Expand data preview"
              >
                <Maximize2 className="w-4 h-4" />
              </button>
            )}
          </CardHeader>
          <CardContent>
            {preview ? (
              <div className="space-y-4">
                {/* Parse Errors */}
                {preview.parseErrors.length > 0 && (
                  <div className="flex items-start gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
                    <AlertCircle className="w-4 h-4 text-[var(--warning)] mt-0.5" />
                    <div className="text-sm">
                      <p className="text-[var(--warning-text)] font-medium">Parse warnings:</p>
                      <ul className="text-[var(--text-muted)] text-xs mt-1">
                        {preview.parseErrors.slice(0, 3).map((err, i) => (
                          <li key={i}>{err}</li>
                        ))}
                        {preview.parseErrors.length > 3 && (
                          <li>...and {preview.parseErrors.length - 3} more</li>
                        )}
                      </ul>
                    </div>
                  </div>
                )}

                {/* Data Stats */}
                <div className="flex items-center gap-4 text-xs text-[var(--text-muted)] flex-wrap">
                  <span>Total: <strong className="num text-[var(--text-primary)]">{preview.rowCount.toLocaleString()}</strong> rows</span>
                  <span>Showing: <strong className="num text-[var(--text-primary)]">{preview.data.length}</strong> rows</span>
                  <span>Columns: <strong className="num text-[var(--text-primary)]">{preview.columns.length}</strong></span>
                </div>

                {/* Data Table */}
                {/* H-P1-38: five rows until expanded, so the required Target
                    select is never pushed below a 400px table. */}
                <DataTable
                  columns={previewColumns}
                  data={previewExpanded ? preview.data : preview.data.slice(0, 5)}
                  keyField={(_row: Record<string, unknown>, index: number) => `row-${index}`}
                  maxHeight="400px"
                  stickyHeader
                  filterable
                  compact
                />
                {preview.data.length > 5 && (
                  <button
                    type="button"
                    onClick={() => setPreviewExpanded((v) => !v)}
                    aria-expanded={previewExpanded}
                    className="shell-hit inline-flex items-center text-xs font-medium text-[var(--accent-text)] hover:underline"
                  >
                    {previewExpanded ? 'Show 5 rows' : `Expand preview (${preview.data.length} rows)`}
                  </button>
                )}
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center py-16 text-[var(--text-muted)]">
                <FileSpreadsheet className="w-16 h-16 mb-4 opacity-50" />
                <p className="text-lg font-medium mb-1">No data selected</p>
                <p className="text-sm">Upload a file or select a sample dataset to preview</p>
              </div>
            )}
          </CardContent>
        </Card>
        </div>
        <div className="order-3">

        <Modal
          isOpen={previewFullscreen}
          onClose={() => setPreviewFullscreen(false)}
          title="Data preview"
          size="fullscreen"
        >
          {preview && (
            <DataTable
              columns={previewColumns}
              data={preview.data}
              keyField={(_row: Record<string, unknown>, index: number) => `full-row-${index}`}
              maxHeight="calc(95dvh - 12rem)"
              stickyHeader
              filterable
              compact
            />
          )}
        </Modal>

        </div>
        {/* F-21 / H-P1-35: forward CTA into Build & Execute, docked to the bottom of
            the stage with the safe-area aware `.run-bar` pattern so it is never
            four screens down. Always present once data is loaded; aria-disabled
            with its reason until a target column exists. Uses --primary /
            --on-primary to honour the theme's contrast rule. */}
        {preview && (
          <div className="run-bar flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-end sm:gap-3 order-4" data-testid="data-continue-dock">
            <p className="text-xs text-[var(--text-muted)] sm:mr-auto" id="data-continue-reason">
              {outcomeColumn ? (
                <>Target <span className="font-mono text-[var(--text-secondary)]">{outcomeColumn}</span> assigned — ready to build your workflow.</>
              ) : (
                'Pick a target column to continue.'
              )}
            </p>
            <button
              type="button"
              aria-disabled={!outcomeColumn || undefined}
              aria-describedby="data-continue-reason"
              onClick={() => { if (outcomeColumn) setWorkflowTab('build'); }}
              className={`shell-hit inline-flex items-center justify-center gap-2 rounded-md bg-[var(--primary)] px-5 py-2.5 text-sm font-semibold text-[var(--on-primary)] hover:opacity-90 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--bg-primary)] transition-opacity duration-[var(--motion-base)] ease-[var(--ease-standard)] ${outcomeColumn ? '' : 'opacity-50 cursor-not-allowed'}`}
            >
              Continue to Build &amp; Execute
              <ArrowRight className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
