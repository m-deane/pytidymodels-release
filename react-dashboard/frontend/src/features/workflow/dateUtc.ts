/**
 * Parse a date string as UTC, regardless of the browser's local timezone.
 * Backend date strings like "1949-10-01T00:00:00" carry no timezone info —
 * new Date() would interpret them as local time, shifting midnight BST dates
 * to the previous UTC day. Appending "Z" forces UTC interpretation.
 */
export function parseDateUTC(dateVal: string): Date {
  // Already has an explicit offset or trailing Z — parse as-is
  if (/[Z+-]\d*$/.test(dateVal)) {
    return new Date(dateVal);
  }
  // Bare ISO string (no timezone) — treat as UTC
  return new Date(dateVal + 'Z');
}

/**
 * Format a Date object as a YYYY-MM-DD string using UTC fields,
 * avoiding any local-timezone shift when displaying date-only values.
 */
export function formatDateUTC(d: Date): string {
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, '0');
  const day = String(d.getUTCDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}
