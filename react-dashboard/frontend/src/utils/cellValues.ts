/**
 * Reading table cells for charts.
 *
 * A missing cell is never a zero and a stored date is never moved to another
 * day. Every chart that plots uploaded rows reads its numbers and dates here.
 */

/** The cell as a number; NaN when it is missing, blank, text or not finite. */
export function cellNumber(value: unknown): number {
  if (value === null || value === undefined) return NaN;
  if (typeof value === 'number') return Number.isFinite(value) ? value : NaN;
  if (typeof value === 'boolean') return value ? 1 : 0;
  if (typeof value === 'string') {
    const text = value.trim();
    if (text === '') return NaN;
    const parsed = Number(text);
    return Number.isFinite(parsed) ? parsed : NaN;
  }
  return NaN;
}

/**
 * Rows with their missing cells removed, so `row[column]` is `undefined`
 * where the table has no value. A null cell is dropped in any column; a blank
 * or non-numeric cell is dropped in a numeric column. A complete row is
 * returned as the same object.
 */
export function withoutMissingCells(
  rows: Record<string, unknown>[],
  numericColumns: string[],
): Record<string, unknown>[] {
  const numeric = new Set(numericColumns);
  return rows.map((row) => {
    let cleaned: Record<string, unknown> | null = null;
    for (const key in row) {
      const value = row[key];
      const missing =
        value === null || value === undefined || (numeric.has(key) && Number.isNaN(cellNumber(value)));
      if (!missing) continue;
      if (!cleaned) cleaned = { ...row };
      delete cleaned[key];
    }
    return cleaned ?? row;
  });
}

interface WrittenDate {
  year: number;
  month: number;
  day: number;
  time: string;
}

const WRITTEN_DATE = /^(\d{4})-(\d{2})(?:-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?)?/;

const pad = (n: number) => String(n).padStart(2, '0');

/**
 * The calendar date a cell holds. `YYYY-MM-DD` (with or without a time) is
 * read as written; a Date object or any other parseable text gives its local
 * calendar fields. No time-zone conversion is applied either way.
 */
function writtenDate(value: unknown): WrittenDate | null {
  if (value === null || value === undefined || value === '') return null;
  if (!(value instanceof Date)) {
    const match = WRITTEN_DATE.exec(String(value).trim());
    if (match) {
      const month = Number(match[2]);
      const day = match[3] ? Number(match[3]) : 1;
      if (month < 1 || month > 12 || day < 1 || day > 31) return null;
      const time = match[4] ? `${match[4]}:${match[5]}:${match[6] ?? '00'}` : '00:00:00';
      return { year: Number(match[1]), month, day, time };
    }
  }
  const parsed = value instanceof Date ? value : new Date(String(value));
  if (Number.isNaN(parsed.getTime())) return null;
  return {
    year: parsed.getFullYear(),
    month: parsed.getMonth() + 1,
    day: parsed.getDate(),
    time: `${pad(parsed.getHours())}:${pad(parsed.getMinutes())}:${pad(parsed.getSeconds())}`,
  };
}

/** `YYYY-MM-DD` of the cell, or null when it is not a date. */
export function cellDay(value: unknown): string | null {
  const date = writtenDate(value);
  return date ? `${date.year}-${pad(date.month)}-${pad(date.day)}` : null;
}

/**
 * The cell as a chart x value: `YYYY-MM-DD` for a midnight or date-only cell,
 * `YYYY-MM-DD HH:MM:SS` otherwise. The strings sort in time order.
 */
export function cellTimestamp(value: unknown): string | null {
  const date = writtenDate(value);
  if (!date) return null;
  const day = `${date.year}-${pad(date.month)}-${pad(date.day)}`;
  return date.time === '00:00:00' ? day : `${day} ${date.time}`;
}

/** Year, month (1 to 12) and quarter (1 to 4) of the cell's date. */
export function cellDateParts(value: unknown): { year: number; month: number; quarter: number } | null {
  const date = writtenDate(value);
  if (!date) return null;
  return { year: date.year, month: date.month, quarter: Math.floor((date.month - 1) / 3) + 1 };
}

/** Smallest and largest finite value; null when there is none. Safe for any length. */
export function minMax(values: ArrayLike<number>): { min: number; max: number } | null {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i];
    if (!Number.isFinite(value)) continue;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return min <= max ? { min, max } : null;
}
