/**
 * Reading the date of a model output row.
 *
 * The backend sends output dates without a UTC offset (`2024-01-01T00:00:00`):
 * a calendar day, not an instant. Every results view reads that day here, so
 * 1 January is shown as 1 January in every time zone. Formatting a parsed
 * date with `toISOString()` converts it to UTC and shows the previous day
 * east of UTC.
 *
 * An output date is held in one of three forms:
 *  - a Date built by `storedLocalDate`, whose local calendar fields are the
 *    stored ones;
 *  - the backend's own text, read as written (a numeric offset is ignored,
 *    as the stored wall-clock day is the one to show);
 *  - text ending in `Z`, which is a Date this app serialised with
 *    `JSON.stringify` (an exported result imported again). It is an instant,
 *    so it is turned back into the local Date it was written from.
 */
import { cellDay, cellTimestamp } from './cellValues';

const SERIALISED_INSTANT = /\dZ$/i;

function readable(value: unknown): unknown {
  if (typeof value !== 'string') return value;
  const text = value.trim();
  if (!SERIALISED_INSTANT.test(text)) return text;
  const instant = new Date(text);
  return Number.isNaN(instant.getTime()) ? text : instant;
}

/** `YYYY-MM-DD` of an output date, or null when it is missing or not a date. */
export function outputDay(value: unknown): string | null {
  return cellDay(readable(value));
}

/**
 * An output date as a chart x value: `YYYY-MM-DD` at midnight,
 * `YYYY-MM-DD HH:MM:SS` otherwise. The strings sort in time order.
 */
export function outputTimestamp(value: unknown): string | null {
  return cellTimestamp(readable(value));
}

/**
 * A Date whose local calendar fields (`getFullYear`, `getMonth`, `getDate`,
 * the time) are the stored ones, or null when the value is not a date. An
 * epoch number is an instant, so its UTC fields are the stored ones.
 */
export function storedLocalDate(value: unknown): Date | null {
  if (value === null || value === undefined || value === '') return null;
  if (typeof value === 'number') {
    const instant = new Date(value);
    if (Number.isNaN(instant.getTime())) return null;
    return new Date(
      instant.getUTCFullYear(),
      instant.getUTCMonth(),
      instant.getUTCDate(),
      instant.getUTCHours(),
      instant.getUTCMinutes(),
      instant.getUTCSeconds(),
    );
  }
  const stamp = outputTimestamp(value);
  if (!stamp) return null;
  const [day, time = '00:00:00'] = stamp.split(' ');
  const [year, month, date] = day.split('-').map(Number);
  const [hours, minutes, seconds] = time.split(':').map(Number);
  const local = new Date(year, month - 1, date, hours, minutes, seconds);
  return Number.isNaN(local.getTime()) ? null : local;
}
