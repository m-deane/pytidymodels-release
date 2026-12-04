/**
 * Tests for DataInsightsPanel date utility functions.
 *
 * Regression tests for the DST/timezone bug:
 *   new Date("1949-10-01T00:00:00") in Europe/London (BST, UTC+1) returns
 *   1949-09-30T23:00:00Z — one day behind. This caused October dates in
 *   air_passengers (1949-1953) to display as September, producing 5 false
 *   "61-day gaps" in what is a complete monthly series.
 */

import { describe, it, expect } from 'vitest';
import { formatDateUTC, parseDateUTC } from '../dateUtc';

describe('parseDateUTC', () => {
  it('parses bare ISO datetime string as UTC (no timezone shift)', () => {
    const d = parseDateUTC('1949-10-01T00:00:00');
    expect(d.getUTCFullYear()).toBe(1949);
    expect(d.getUTCMonth()).toBe(9); // October is month 9 (0-indexed)
    expect(d.getUTCDate()).toBe(1);
  });

  it('parses YYYY-MM-DD string as UTC midnight', () => {
    const d = parseDateUTC('2022-12-01');
    expect(d.getUTCFullYear()).toBe(2022);
    expect(d.getUTCMonth()).toBe(11); // December
    expect(d.getUTCDate()).toBe(1);
  });

  it('parses string already ending in Z without modification', () => {
    const d = parseDateUTC('2020-06-15T12:30:00Z');
    expect(d.getUTCFullYear()).toBe(2020);
    expect(d.getUTCMonth()).toBe(5); // June
    expect(d.getUTCDate()).toBe(15);
    expect(d.getUTCHours()).toBe(12);
  });

  it('does not shift October BST dates backwards to September', () => {
    // This is the exact failing case: 1949-10-01T00:00:00 in BST (UTC+1)
    // used to become 1949-09-30 after toISOString() UTC conversion.
    const d = parseDateUTC('1949-10-01T00:00:00');
    expect(formatDateUTC(d)).toBe('1949-10-01');
  });

  it('handles all 5 previously-false-gap October dates (1949-1953)', () => {
    const octDates = [
      '1949-10-01T00:00:00',
      '1950-10-01T00:00:00',
      '1951-10-01T00:00:00',
      '1952-10-01T00:00:00',
      '1953-10-01T00:00:00',
    ];
    for (const dateStr of octDates) {
      const formatted = formatDateUTC(parseDateUTC(dateStr));
      expect(formatted).toMatch(/^\d{4}-10-01$/);
    }
  });
});

describe('formatDateUTC', () => {
  it('formats a UTC date correctly', () => {
    const d = new Date('2013-01-01T00:00:00Z');
    expect(formatDateUTC(d)).toBe('2013-01-01');
  });

  it('zero-pads month and day', () => {
    const d = new Date('2022-03-05T00:00:00Z');
    expect(formatDateUTC(d)).toBe('2022-03-05');
  });

  it('formats December (month 12) correctly', () => {
    const d = new Date('2022-12-31T00:00:00Z');
    expect(formatDateUTC(d)).toBe('2022-12-31');
  });

  it('does not use local time — UTC date field is preserved', () => {
    // Simulate a date that is Oct 1 UTC but Sep 30 in UTC+1 (BST)
    // parseDateUTC ensures this is midnight UTC, so formatDateUTC must return Oct 01
    const d = parseDateUTC('1949-10-01T00:00:00');
    expect(formatDateUTC(d)).toBe('1949-10-01');
  });
});
