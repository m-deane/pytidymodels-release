/**
 * Tests for the CV row-requirement pre-flight (ultra review 2026-06-10, 04 H6/U2).
 *
 * The reference scenario from the review: a 200-row daily upload with the
 * default "12 months initial / 3 months assessment" CV config used to fail at
 * RUN time with "Not enough data to create any splits. Need at least 450
 * rows, have 200 rows" — surfaced only as a clipped toast. The pre-flight
 * must reproduce that arithmetic (month ≈ 30 days, parse_period density
 * conversion) at config time.
 */

import { describe, it, expect } from 'vitest';
import {
  computeCvPreflight,
  extractColumnDates,
  type CvPreflightConfig,
} from '../cvPreflight';

function dailyDates(n: number, start = '2024-01-01'): Date[] {
  const t0 = new Date(start).getTime();
  return Array.from({ length: n }, (_, i) => new Date(t0 + i * 86_400_000));
}

function cfg(overrides: Partial<CvPreflightConfig> = {}): CvPreflightConfig {
  return {
    cvEnabled: true,
    initial: 12,
    assess: 3,
    skip: 1,
    slices: 5,
    windowUnit: 'months',
    ...overrides,
  };
}

describe('computeCvPreflight', () => {
  it('reproduces the U2 failure: 200 daily rows vs 12 months + 3 months needs 450 rows', () => {
    const result = computeCvPreflight(cfg(), 200, dailyDates(200));
    expect(result).not.toBeNull();
    expect(result!.ok).toBe(false);
    // parse_period: 12 months = 360 days, 3 months = 90 days; daily data →
    // rows_per_day ≈ 1 → 360 + 90 = 450 required.
    expect(result!.requiredRows).toBe(450);
    expect(result!.initialRows).toBe(360);
    expect(result!.assessRows).toBe(90);
    expect(result!.availableRows).toBe(200);
    expect(result!.estimatedSlices).toBe(0);
    expect(result!.message).toMatch(/at least 450 rows/);
    expect(result!.message).toMatch(/200 rows/);
  });

  it('passes with enough rows and reports achievable folds', () => {
    const result = computeCvPreflight(cfg(), 700, dailyDates(700));
    expect(result).not.toBeNull();
    expect(result!.ok).toBe(true);
    expect(result!.requiredRows).toBe(450);
    expect(result!.estimatedSlices).toBeGreaterThanOrEqual(1);
  });

  it('warns (message, ok=true) when fewer folds than requested are achievable', () => {
    // 460 rows: 1 fold fits (450), but not 5 folds of stride skip+assess.
    const result = computeCvPreflight(cfg(), 460, dailyDates(460));
    expect(result!.ok).toBe(true);
    expect(result!.estimatedSlices).toBeLessThan(result!.requestedSlices);
    expect(result!.message).toMatch(/of the 5 requested/);
  });

  it('supports pure row-count windows without any dates', () => {
    const result = computeCvPreflight(
      cfg({ initial: 360, assess: 90, skip: 0, windowUnit: 'rows' }),
      200,
      null,
    );
    expect(result).not.toBeNull();
    expect(result!.ok).toBe(false);
    expect(result!.requiredRows).toBe(450);
  });

  it('respects per-field units (initialUnit/assessUnit override windowUnit)', () => {
    const result = computeCvPreflight(
      cfg({
        initial: 100,
        assess: 30,
        windowUnit: 'months',
        initialUnit: 'rows',
        assessUnit: 'rows',
        skipUnit: 'rows',
        skip: 0,
      }),
      120,
      null, // no dates needed — all windows are row-based
    );
    expect(result).not.toBeNull();
    expect(result!.requiredRows).toBe(130);
    expect(result!.ok).toBe(false);
  });

  it('returns null when CV is disabled', () => {
    expect(computeCvPreflight(cfg({ cvEnabled: false }), 200, dailyDates(200))).toBeNull();
  });

  it('returns null when period units are used but no dates are available', () => {
    expect(computeCvPreflight(cfg(), 200, [])).toBeNull();
    expect(computeCvPreflight(cfg(), 200, null)).toBeNull();
  });

  it('returns null for empty/absent datasets', () => {
    expect(computeCvPreflight(cfg(), 0, dailyDates(0))).toBeNull();
    expect(computeCvPreflight(cfg(), null, null)).toBeNull();
  });

  it('weekly data converts periods with the dataset density', () => {
    // 104 weekly rows over ~2 years: rows_per_day ≈ 1/7.
    const t0 = new Date('2023-01-01').getTime();
    const weekly = Array.from({ length: 104 }, (_, i) => new Date(t0 + i * 7 * 86_400_000));
    const result = computeCvPreflight(
      cfg({ initial: 12, assess: 3, windowUnit: 'months' }),
      104,
      weekly,
    );
    expect(result).not.toBeNull();
    // 12 months = 360 days ≈ 51-52 weekly rows; 3 months = 90 days ≈ 13 rows.
    expect(result!.initialRows).toBeGreaterThanOrEqual(50);
    expect(result!.initialRows).toBeLessThanOrEqual(53);
    expect(result!.ok).toBe(true);
  });
});

describe('extractColumnDates', () => {
  it('extracts valid dates and skips blanks/invalid values', () => {
    const rows = [
      { date: '2024-01-01', y: 1 },
      { date: '', y: 2 },
      { date: 'not-a-date', y: 3 },
      { date: '2024-01-04', y: 4 },
      { y: 5 },
    ];
    const dates = extractColumnDates(rows, 'date');
    expect(dates).toHaveLength(2);
  });

  it('returns [] for missing rows or column', () => {
    expect(extractColumnDates(null, 'date')).toEqual([]);
    expect(extractColumnDates([{ date: '2024-01-01' }], null)).toEqual([]);
  });
});
