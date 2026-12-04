/**
 * Readers for the date of a model output row: the stored calendar day in
 * every time zone, for each form an output date is held in.
 */

import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { outputDay, outputTimestamp, storedLocalDate } from '../outputDates';

const ORIGINAL_TZ = process.env.TZ;

describe.each(['Asia/Tokyo', 'America/Los_Angeles', 'UTC'])('outputDates in %s', (zone) => {
  beforeAll(() => {
    process.env.TZ = zone;
  });
  afterAll(() => {
    if (ORIGINAL_TZ === undefined) delete process.env.TZ;
    else process.env.TZ = ORIGINAL_TZ;
  });

  it('reads backend text as written', () => {
    expect(outputDay('2024-01-01T00:00:00')).toBe('2024-01-01');
    expect(outputDay('2024-01-01')).toBe('2024-01-01');
    expect(outputTimestamp('2024-01-01T00:00:00')).toBe('2024-01-01');
    expect(outputTimestamp('2024-01-01T06:30:00')).toBe('2024-01-01 06:30:00');
  });

  it('ignores a numeric offset: the stored wall-clock day is the one shown', () => {
    expect(outputDay('2024-01-01T00:00:00+00:00')).toBe('2024-01-01');
    expect(outputDay('2024-01-01T23:00:00-05:00')).toBe('2024-01-01');
  });

  it('reads a stored local Date by its local fields', () => {
    const date = storedLocalDate('2024-01-01T00:00:00');
    expect(date).not.toBeNull();
    expect(outputDay(date)).toBe('2024-01-01');
    expect(outputTimestamp(date)).toBe('2024-01-01');
  });

  it('round-trips a stored Date through JSON (an exported result imported again)', () => {
    const date = storedLocalDate('2024-01-01T00:00:00') as Date;
    const exported = JSON.parse(JSON.stringify({ date })).date as string;
    expect(exported.endsWith('Z')).toBe(true);
    expect(outputDay(exported)).toBe('2024-01-01');
    expect(outputTimestamp(exported)).toBe('2024-01-01');
    expect(outputDay(storedLocalDate(exported))).toBe('2024-01-01');
  });

  it('reads an epoch number by its UTC day', () => {
    const date = storedLocalDate(Date.UTC(2024, 0, 1));
    expect(outputDay(date)).toBe('2024-01-01');
    expect(outputTimestamp(storedLocalDate(Date.UTC(2024, 0, 1, 18, 30)))).toBe('2024-01-01 18:30:00');
  });

  it('returns null for a missing or unreadable value', () => {
    for (const value of [null, undefined, '', 'not a date']) {
      expect(outputDay(value)).toBeNull();
      expect(outputTimestamp(value)).toBeNull();
      expect(storedLocalDate(value)).toBeNull();
    }
  });
});
