/**
 * Modeling date window (R3).
 *
 * Trim-to-common-start and an explicit start/end are stored on dataConfig
 * and applied by the backend before the train/test split. This card asks
 * the preview route for the before/after row and group counts.
 */
import { useEffect, useState } from 'react';
import { Calendar } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { API_BASE_URL, apiFetch, errorFromResponse, stringDetail } from '../../api/client';
import { useWorkflowStore } from '../../store/workflowStore';
import { appendAsOfParams, type AsOfConfig } from '../../services/asOf';

export interface DateWindowStats {
  applied: boolean;
  rows_before: number;
  rows_after: number;
  groups_before: number | null;
  groups_after: number | null;
  common_start: string | null;
}

async function fetchDateWindowStats(
  fileId: string,
  options: {
    dateColumn: string;
    groupColumn: string | null;
    startDate: string | null;
    endDate: string | null;
    trimToCommonStart: boolean;
  },
  asOf?: AsOfConfig | null,
): Promise<DateWindowStats> {
  const params = new URLSearchParams({ rows: '20' });
  params.set('date_column', options.dateColumn);
  if (options.groupColumn) params.set('group_column', options.groupColumn);
  if (options.startDate) params.set('start', options.startDate);
  if (options.endDate) params.set('end', options.endDate);
  if (options.trimToCommonStart) params.set('trim_to_common_start', 'true');
  appendAsOfParams(params, asOf, options.dateColumn, options.groupColumn);
  const resp = await apiFetch(`${API_BASE_URL}/data/preview/${fileId}?${params}`);
  if (!resp.ok) {
    throw await errorFromResponse(resp, {
      fallback: 'Date window failed',
      format: stringDetail,
      statusTextAsDetail: false,
    });
  }
  const data = await resp.json();
  if (!data.date_window) {
    throw new Error('Preview did not return a date window');
  }
  return data.date_window as DateWindowStats;
}

export function DateWindowCard({ fileId }: { fileId: string }) {
  const dateColumn = useWorkflowStore((state) => state.dataConfig.dateColumn);
  const groupColumn = useWorkflowStore((state) => state.dataConfig.groupColumn);
  const dateWindow = useWorkflowStore((state) => state.dataConfig.dateWindow);
  const asOf = useWorkflowStore((state) => state.dataConfig.asOf);
  const setDataConfig = useWorkflowStore((state) => state.setDataConfig);
  const [windowState, setWindowState] = useState<{
    key: string;
    stats: DateWindowStats | null;
    error: string | null;
  } | null>(null);

  const trim = dateWindow?.trimToCommonStart ?? false;
  const startDate = dateWindow?.startDate ?? null;
  const endDate = dateWindow?.endDate ?? null;
  const active = trim || Boolean(startDate) || Boolean(endDate);
  const windowKey =
    fileId && dateColumn && active
      ? `${fileId}|${dateColumn}|${groupColumn ?? ''}|${startDate ?? ''}|${endDate ?? ''}|${trim ? '1' : '0'}|${asOf?.vintageColumn ?? ''}|${asOf?.asOfDate ?? ''}|${asOf?.selection ?? ''}`
      : '';
  const windowReady = windowState?.key === windowKey && windowKey !== '';
  const stats = windowReady ? windowState?.stats ?? null : null;
  const error = windowReady ? windowState?.error ?? null : null;

  useEffect(() => {
    if (!fileId || !dateColumn || !active) return undefined;
    const key = `${fileId}|${dateColumn}|${groupColumn ?? ''}|${startDate ?? ''}|${endDate ?? ''}|${trim ? '1' : '0'}|${asOf?.vintageColumn ?? ''}|${asOf?.asOfDate ?? ''}|${asOf?.selection ?? ''}`;
    let cancelled = false;
    fetchDateWindowStats(fileId, {
      dateColumn,
      groupColumn,
      startDate,
      endDate,
      trimToCommonStart: trim,
    }, asOf)
      .then((next) => {
        if (!cancelled) setWindowState({ key, stats: next, error: null });
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setWindowState({
            key,
            stats: null,
            error: err instanceof Error ? err.message : 'Date window failed',
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [fileId, dateColumn, groupColumn, trim, startDate, endDate, active, asOf]);

  const patch = (partial: { trimToCommonStart?: boolean; startDate?: string | null; endDate?: string | null }) => {
    setDataConfig({
      dateWindow: {
        trimToCommonStart: trim,
        startDate,
        endDate,
        ...partial,
      },
    });
  };

  return (
    <Card>
      <CardHeader>
        <Calendar className="w-4 h-4 text-[var(--info)]" />
        <span>Date window</span>
      </CardHeader>
      <CardContent>
        <p className="text-xs text-[var(--text-muted)] mb-3">
          Rows outside this window are dropped on the server before the train/test split.
          Date-gap checks on the uploaded file stay on the full series.
        </p>
        {!dateColumn && (
          <p className="text-xs text-[var(--text-muted)]">Assign a date column to filter by date.</p>
        )}
        <div className="flex flex-wrap items-end gap-4">
          <label className="flex items-center gap-2 text-sm text-[var(--text-primary)]">
            <input
              type="checkbox"
              aria-label="Trim all groups to latest common start"
              checked={trim}
              disabled={!dateColumn || !groupColumn}
              onChange={(event) => patch({ trimToCommonStart: event.target.checked })}
            />
            Trim all groups to latest common start
          </label>
          <label className="flex flex-col gap-1 text-xs text-[var(--text-muted)]">
            Window start
            <input
              type="date"
              aria-label="Window start"
              className="rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] px-2 py-1 text-sm text-[var(--text-primary)]"
              value={startDate ?? ''}
              disabled={!dateColumn}
              onChange={(event) => patch({ startDate: event.target.value || null })}
            />
          </label>
          <label className="flex flex-col gap-1 text-xs text-[var(--text-muted)]">
            Window end
            <input
              type="date"
              aria-label="Window end"
              className="rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] px-2 py-1 text-sm text-[var(--text-primary)]"
              value={endDate ?? ''}
              disabled={!dateColumn}
              onChange={(event) => patch({ endDate: event.target.value || null })}
            />
          </label>
        </div>
        {dateColumn && !groupColumn && (
          <p className="mt-2 text-xs text-[var(--text-muted)]">
            Assign a group column to trim series to a shared start.
          </p>
        )}
        {stats && (
          <p className="mt-3 text-sm text-[var(--text-primary)]" data-testid="date-window-summary">
            Rows {stats.rows_before} → {stats.rows_after}
            {stats.groups_before != null && stats.groups_after != null
              ? ` · Groups ${stats.groups_before} → ${stats.groups_after}`
              : ''}
            {stats.common_start ? ` · Common start ${stats.common_start}` : ''}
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
