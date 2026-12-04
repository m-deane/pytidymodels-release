/**
 * Small, dependency-free formatting helpers for the Spatial Hub's telemetry
 * and activity readouts. Defensive about loosely-typed / rehydrated values
 * (Zustand persists Dates as ISO strings, metrics can be absent).
 */

/** Compact RMSE for the telemetry board / activity rows. */
export function formatRmse(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 0.01 || abs >= 1_000_000)) return value.toExponential(2);
  if (abs >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return value.toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 3,
  });
}

/** Plain integer, tabular-friendly. */
export function formatCount(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '0';
  return Math.max(0, Math.round(value)).toLocaleString();
}

/** Coerce a possibly-rehydrated Date|string|number into a Date, or null. */
export function toDate(value: Date | string | number | null | undefined): Date | null {
  if (value === null || value === undefined) return null;
  const d = value instanceof Date ? value : new Date(value);
  return Number.isNaN(d.getTime()) ? null : d;
}

/** Short relative time ("just now", "4m", "2h", "3d") for activity rows. */
export function formatRelativeTime(value: Date | string | number | null | undefined): string {
  const d = toDate(value);
  if (!d) return '—';
  const diffMs = Date.now() - d.getTime();
  if (diffMs < 0) return 'now';
  const sec = Math.floor(diffMs / 1000);
  if (sec < 45) return 'just now';
  const min = Math.floor(sec / 60);
  if (min < 60) return `${min}m`;
  const hr = Math.floor(min / 60);
  if (hr < 24) return `${hr}h`;
  const day = Math.floor(hr / 24);
  if (day < 7) return `${day}d`;
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

/** Human duration in seconds → "1.4s" / "2m 05s". */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) {
    return '—';
  }
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)}s`;
  const min = Math.floor(seconds / 60);
  const rem = Math.round(seconds % 60);
  return `${min}m ${String(rem).padStart(2, '0')}s`;
}
