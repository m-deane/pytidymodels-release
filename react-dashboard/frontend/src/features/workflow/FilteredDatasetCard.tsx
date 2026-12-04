/**
 * Create a filtered copy of the selected dataset and bookmark it under a new name.
 * Column roles are inherited for columns that survive; auto-detect runs only
 * when the parent dataset has no roles.
 */
import { useMemo, useState } from 'react';
import { Filter, Save } from 'lucide-react';
import { Card, CardContent, CardHeader } from '../../components/ui/Card';
import { toast } from '../../components/ui/toastStore';
import {
  deriveDataset,
  saveDataset,
  type LoadDatasetResponse,
  type SavedDataset,
} from '../../api/datasets';
import { useWorkflowStore, type UploadedFile } from '../../store/workflowStore';
import { inheritColumnRoles, scalarsFromRoles } from '../../store/columnRoles';
import type { ParsedCSV } from '../../utils/csvParser';

interface Props {
  savedDatasets: SavedDataset[];
  onRefreshSaved: () => Promise<void>;
  onAutoDetect: (data: ParsedCSV) => void;
}

function parsedFromDerive(result: LoadDatasetResponse): ParsedCSV {
  const columns = result.columns.map((column) => column.name);
  const dtypes: Record<string, string> = {};
  const columnInfo: ParsedCSV['columnInfo'] = result.columns.map((column) => {
    dtypes[column.name] = column.dtype;
    return {
      name: column.name,
      dtype: column.dtype,
      nullCount: column.nullable ? 1 : 0,
      uniqueCount: column.unique_count,
      sample: column.sample_values,
    };
  });
  return {
    columns,
    data: result.preview,
    dtypes,
    columnInfo,
    rowCount: result.rows,
    parseErrors: [],
  };
}

export function FilteredDatasetCard({ savedDatasets, onRefreshSaved, onAutoDetect }: Props) {
  const { files, dataConfig, addFile, setDataConfig } = useWorkflowStore();
  const selected = files.find((file) => file.id === dataConfig.selectedFileId);
  const preview = selected?.parsedData ?? null;
  const [overrides, setOverrides] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [saveAsOpen, setSaveAsOpen] = useState(false);
  const [saveAsName, setSaveAsName] = useState('');
  const [saveAsError, setSaveAsError] = useState('');
  const [saving, setSaving] = useState(false);

  const groupColumn = dataConfig.groupColumn;
  const excluded = dataConfig.excludedGroups;

  const droppableColumns = useMemo(() => {
    if (!preview) return [];
    const locked = new Set(
      [dataConfig.dateColumn, dataConfig.outcomeColumn, dataConfig.groupColumn].filter(
        (column): column is string => !!column,
      ),
    );
    return preview.columns.filter((column) => !locked.has(column));
  }, [preview, dataConfig.dateColumn, dataConfig.outcomeColumn, dataConfig.groupColumn]);

  const excludedByRole = useMemo(() => {
    const names = new Set<string>();
    for (const entry of dataConfig.columnRoles) {
      if (entry.role === 'exclude') names.add(entry.column);
    }
    return names;
  }, [dataConfig.columnRoles]);

  const isDropped = (column: string) => {
    if (Object.prototype.hasOwnProperty.call(overrides, column)) return overrides[column];
    return excludedByRole.has(column);
  };

  if (!selected || !preview || selected.status !== 'ready') return null;

  const handleCreate = async () => {
    const dropColumns = droppableColumns.filter((column) => isDropped(column));
    const parentRoles = dataConfig.columnRoles.map((entry) => ({ ...entry }));
    setBusy(true);
    try {
      const result = await deriveDataset({
        file_id: selected.id,
        drop_columns: dropColumns,
        group_column: groupColumn,
        drop_groups: groupColumn ? excluded : [],
      });
      const parsed = parsedFromDerive(result);
      const file: UploadedFile = {
        id: result.file_id,
        name: result.filename,
        size: 0,
        rows: result.rows,
        columns: parsed.columns.length,
        status: 'ready',
        uploadedAt: new Date(),
        parsedData: parsed,
      };
      addFile(file);
      const inherited = inheritColumnRoles(parentRoles, parsed.columns);
      if (inherited) {
        setDataConfig({
          selectedFileId: result.file_id,
          ...scalarsFromRoles(inherited),
          excludedGroups: [],
        });
        toast.success(
          'Filtered dataset created',
          `${result.filename} keeps the column roles from the parent dataset`,
        );
      } else {
        setDataConfig({ selectedFileId: result.file_id, excludedGroups: [] });
        onAutoDetect(parsed);
        toast.success('Filtered dataset created', `${result.filename} is ready`);
      }
      setOverrides({});
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Could not filter the dataset';
      toast.error('Filter failed', message);
    } finally {
      setBusy(false);
    }
  };

  const handleSaveAs = async () => {
    const name = saveAsName.trim();
    if (!name) {
      setSaveAsError('Enter a name');
      return;
    }
    if (savedDatasets.some((dataset) => dataset.name === name)) {
      setSaveAsError('A saved dataset already uses that name');
      return;
    }
    setSaving(true);
    setSaveAsError('');
    try {
      await saveDataset(selected.id, name, {
        saveAs: true,
        columnRoles: dataConfig.columnRoles,
      });
      await onRefreshSaved();
      setSaveAsOpen(false);
      setSaveAsName('');
      toast.success('Dataset saved', `"${name}" is in the saved-datasets list`);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Could not save dataset';
      setSaveAsError(message);
      toast.error('Save failed', message);
    } finally {
      setSaving(false);
    }
  };

  return (
    <Card>
      <CardHeader>
        <Filter className="w-4 h-4 text-[var(--info)]" />
        <span>Filtered dataset</span>
      </CardHeader>
      <CardContent>
        <p className="text-xs text-[var(--text-muted)] mb-3">
          Create a copy that keeps the groups still selected above and drops the columns you check.
          Outcome, date, and group roles move with the columns that remain.
        </p>
        {droppableColumns.length > 0 && (
          <div className="flex flex-wrap gap-3 mb-3">
            {droppableColumns.map((column) => (
              <label key={column} className="inline-flex items-center gap-2 text-xs text-[var(--text-primary)]">
                <input
                  type="checkbox"
                  checked={isDropped(column)}
                  onChange={(event) =>
                    setOverrides((current) => ({ ...current, [column]: event.target.checked }))
                  }
                />
                Drop {column}
              </label>
            ))}
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleCreate}
            disabled={busy}
            className="inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium bg-[var(--primary)] text-[var(--on-primary)] disabled:opacity-50"
          >
            {busy ? 'Creating…' : 'Create filtered dataset'}
          </button>
          <button
            type="button"
            onClick={() => {
              setSaveAsOpen((open) => !open);
              setSaveAsError('');
            }}
            className="inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium border border-[var(--border-primary)] text-[var(--text-primary)]"
            aria-expanded={saveAsOpen}
          >
            <Save className="w-3.5 h-3.5" />
            Save as…
          </button>
        </div>
        {saveAsOpen && (
          <form
            className="mt-3 flex flex-col gap-2 sm:flex-row sm:items-start"
            onSubmit={(event) => {
              event.preventDefault();
              void handleSaveAs();
            }}
          >
            <div className="flex flex-col gap-1">
              <label htmlFor="save-as-name" className="text-xs font-medium text-[var(--text-muted)]">
                Saved dataset name
              </label>
              <input
                id="save-as-name"
                value={saveAsName}
                onChange={(event) => setSaveAsName(event.target.value)}
                className="text-xs px-2 py-1 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)]"
                placeholder="sales_north_south"
              />
              {saveAsError && (
                <p role="alert" className="text-xs text-[var(--destructive-text)]">
                  {saveAsError}
                </p>
              )}
            </div>
            <button
              type="submit"
              disabled={saving}
              className="mt-5 rounded-md px-3 py-1.5 text-xs font-medium bg-[var(--info)] text-white disabled:opacity-50"
            >
              {saving ? 'Saving…' : 'Save copy'}
            </button>
          </form>
        )}
      </CardContent>
    </Card>
  );
}
