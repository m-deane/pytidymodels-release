/**
 * Data-tab as-of picker (R9).
 *
 * A vintage column is suggested for names such as as_of_date, realtime_start,
 * and vintage. When that column was given the date role on upload, the date
 * role moves to the observation-date column. The date input is bounded by
 * vintages in the preview. The same snapshot is stored on dataConfig and sent
 * with every dataset call.
 */
import { useEffect, useState } from 'react';
import { Clock } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { API_BASE_URL, apiFetch, errorFromResponse, stringDetail } from '../../api/client';
import { useWorkflowStore } from '../../store/workflowStore';
import {
  allFileColumns,
  appendAsOfParams,
  asOfIsActive,
  EMPTY_AS_OF,
  observationDateColumn,
  suggestVintageColumn,
  vintageBounds,
  type AsOfSelection,
} from '../../services/asOf';

interface AsOfStats {
  rows_before: number;
  rows_after: number;
}

export function AsOfCard({ fileId }: { fileId: string }) {
  const columnRoles = useWorkflowStore((state) => state.dataConfig.columnRoles);
  const dateColumn = useWorkflowStore((state) => state.dataConfig.dateColumn);
  const groupColumn = useWorkflowStore((state) => state.dataConfig.groupColumn);
  const asOf = useWorkflowStore((state) => state.dataConfig.asOf);
  const setDataConfig = useWorkflowStore((state) => state.setDataConfig);
  const setColumnRole = useWorkflowStore((state) => state.setColumnRole);
  const parsedData = useWorkflowStore(
    (state) => state.files.find((file) => file.id === fileId)?.parsedData ?? null,
  );
  const columnInfo = parsedData?.columnInfo;
  const dateRanges = parsedData?.dateRanges;
  const [preview, setPreview] = useState<{
    key: string;
    bounds: { min: string; max: string } | null;
    stats: AsOfStats | null;
    error: string | null;
  } | null>(null);

  const vintageColumn = asOf?.vintageColumn ?? null;
  const asOfDate = asOf?.asOfDate ?? null;
  const selection: AsOfSelection = asOf?.selection ?? 'latest';
  // Every column of the file, not only those with a stored role: a plain
  // upload writes roles for the date, the outcome and the numeric predictors,
  // so a text or second date column (the usual vintage column) has none.
  const columns = allFileColumns(columnInfo, columnRoles);
  const columnKey = `${columns.join('|')}#${columnRoles
    .map((entry) => `${entry.column}:${entry.role}`)
    .join('|')}`;

  useEffect(() => {
    if (vintageColumn) return;
    const vintageRole = columnRoles.find((entry) => entry.role === 'vintage')?.column;
    if (vintageRole) {
      // A vintage role that came from somewhere other than setColumnRole (a
      // saved dataset's roles, an older stored config) is the snapshot's
      // vintage column too; leaving it unlinked showed "Vintage column: None".
      const current = useWorkflowStore.getState().dataConfig.asOf;
      setDataConfig({ asOf: { ...EMPTY_AS_OF, ...current, vintageColumn: vintageRole } });
      return;
    }
    const suggested = suggestVintageColumn(columns);
    if (!suggested) return;
    const current = columnRoles.find((entry) => entry.column === suggested);
    if (current && current.role !== 'predictor' && current.role !== 'date') return;
    if (current?.role === 'date') {
      // The upload took the vintage column for the date. Hand the date role to
      // the observation-date column first, so the table is never left without
      // one; with no other date column the roles stay as they are.
      const observation = observationDateColumn(columnInfo, dateRanges, suggested);
      if (!observation) return;
      const holder = columnRoles.find((entry) => entry.column === observation);
      if (holder && holder.role !== 'predictor') return;
      setColumnRole(observation, 'date');
    }
    setColumnRole(suggested, 'vintage');
  }, [columnKey, columnRoles, columns, vintageColumn, setColumnRole, setDataConfig, columnInfo, dateRanges]);

  const previewKey =
    fileId && vintageColumn
      ? `${fileId}|${vintageColumn}|${asOfDate ?? ''}|${selection}|${dateColumn ?? ''}|${groupColumn ?? ''}`
      : '';
  const previewReady = preview?.key === previewKey && previewKey !== '';
  const bounds = previewReady ? preview?.bounds ?? null : null;
  const stats = previewReady ? preview?.stats ?? null : null;
  const error = previewReady ? preview?.error ?? null : null;

  useEffect(() => {
    if (!fileId || !vintageColumn) return undefined;
    const key = `${fileId}|${vintageColumn}|${asOfDate ?? ''}|${selection}|${dateColumn ?? ''}|${groupColumn ?? ''}`;
    let cancelled = false;
    const params = new URLSearchParams({ rows: '500' });
    if (dateColumn) params.set('date_column', dateColumn);
    if (groupColumn) params.set('group_column', groupColumn);
    params.set('vintage_column', vintageColumn);
    if (asOfDate) {
      appendAsOfParams(
        params,
        { vintageColumn, asOfDate, selection },
        dateColumn,
        groupColumn,
      );
    }
    apiFetch(`${API_BASE_URL}/data/preview/${fileId}?${params.toString()}`)
      .then(async (resp) => {
        if (!resp.ok) {
          throw await errorFromResponse(resp, {
            fallback: 'As-of preview failed',
            format: stringDetail,
            statusTextAsDetail: false,
          });
        }
        return resp.json();
      })
      .then((data) => {
        if (cancelled) return;
        const fromPreview = (data.preview || []).map(
          (row: Record<string, unknown>) => row[vintageColumn],
        );
        const range = data.date_ranges?.[vintageColumn];
        const samples = [
          ...fromPreview,
          range?.minDate,
          range?.maxDate,
        ];
        const nextBounds = vintageBounds(samples);
        const nextStats = data.as_of
          ? {
              rows_before: data.as_of.rows_before,
              rows_after: data.as_of.rows_after,
            }
          : null;
        setPreview({ key, bounds: nextBounds, stats: nextStats, error: null });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setPreview({
          key,
          bounds: null,
          stats: null,
          error: err instanceof Error ? err.message : 'As-of preview failed',
        });
      });
    return () => {
      cancelled = true;
    };
  }, [fileId, vintageColumn, asOfDate, selection, dateColumn, groupColumn]);

  const patch = (partial: Partial<{ vintageColumn: string | null; asOfDate: string | null; selection: AsOfSelection }>) => {
    const nextColumn = partial.vintageColumn === undefined ? vintageColumn : partial.vintageColumn;
    if (partial.vintageColumn && partial.vintageColumn !== vintageColumn) {
      setColumnRole(partial.vintageColumn, 'vintage');
    }
    setDataConfig({
      asOf: {
        vintageColumn: nextColumn,
        asOfDate: partial.asOfDate === undefined ? asOfDate : partial.asOfDate,
        selection: partial.selection === undefined ? selection : partial.selection,
      },
    });
  };

  return (
    <Card>
      <CardHeader>
        <Clock className="w-4 h-4 text-[var(--info)]" />
        <span>As-of date</span>
      </CardHeader>
      <CardContent>
        <p className="text-xs text-[var(--text-muted)] mb-3">
          For each observation date and group, keep the latest vintage dated on or
          before this day. Later vintages stay out of preview, fit, and forecast.
        </p>
        <div className="flex flex-wrap items-end gap-4">
          <label className="flex flex-col gap-1 text-xs text-[var(--text-muted)]">
            Vintage column
            <select
              id="as-of-vintage-column"
              aria-label="Vintage column"
              className="rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] px-2 py-1 text-sm text-[var(--text-primary)]"
              value={vintageColumn ?? ''}
              onChange={(event) => patch({ vintageColumn: event.target.value || null })}
            >
              <option value="">None</option>
              {columns.map((column) => (
                <option key={column} value={column}>
                  {column}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs text-[var(--text-muted)]">
            As of
            <input
              type="date"
              aria-label="As-of date"
              className="rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] px-2 py-1 text-sm text-[var(--text-primary)]"
              value={asOfDate ?? ''}
              min={bounds?.min}
              max={bounds?.max}
              disabled={!vintageColumn}
              onChange={(event) => patch({ asOfDate: event.target.value || null })}
            />
          </label>
          <label className="flex flex-col gap-1 text-xs text-[var(--text-muted)]">
            Selection
            <select
              aria-label="Vintage selection"
              className="rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] px-2 py-1 text-sm text-[var(--text-primary)]"
              value={selection}
              disabled={!vintageColumn}
              onChange={(event) => patch({ selection: event.target.value as AsOfSelection })}
            >
              <option value="latest">Latest known</option>
              <option value="exact">Exact vintage</option>
            </select>
          </label>
        </div>
        {asOfIsActive(asOf) && stats && (
          <p className="mt-3 text-sm text-[var(--text-primary)]" data-testid="as-of-summary">
            Rows {stats.rows_before} → {stats.rows_after}
          </p>
        )}
        {error && (
          <p className="mt-3 text-sm text-[var(--destructive-text)]" role="alert">
            {error}
          </p>
        )}
      </CardContent>
    </Card>
  );
}
