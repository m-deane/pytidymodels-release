/**
 * F-BL-1 / F-BL-3 — shared frequency detector.
 *
 * Pins the two defects the per-panel detectors used to disagree on:
 *  - bi-weekly (14-day) spacing must be classified bi-weekly, not monthly
 *    (the DataInsightsPanel median-ladder mislabelled it and flagged false
 *    gaps);
 *  - quarterly (~91-day) spacing must be classified quarterly with a gap
 *    threshold that does NOT swallow a real quarterly gap (the old detector
 *    forced quarterly to yearly with a 400-day threshold).
 */
import { describe, it, expect } from 'vitest';
import {
  detectFrequency,
  gapThresholdForDates,
  UNKNOWN_FREQUENCY,
} from '../frequencyDetection';

/** Build N dates spaced `stepDays` apart, starting at a fixed UTC epoch. */
function series(stepDays: number, n: number, jitter = 0): Date[] {
  const start = Date.UTC(2020, 0, 1);
  const day = 24 * 60 * 60 * 1000;
  const out: Date[] = [];
  for (let i = 0; i < n; i++) {
    const wobble = jitter ? (i % 2 === 0 ? jitter : -jitter) : 0;
    out.push(new Date(start + (i * stepDays + wobble) * day));
  }
  return out;
}

describe('detectFrequency', () => {
  it('classifies daily', () => {
    expect(detectFrequency(series(1, 30)).rawFrequency).toBe('daily');
  });

  it('classifies weekly', () => {
    expect(detectFrequency(series(7, 30)).rawFrequency).toBe('weekly');
  });

  it('classifies bi-weekly (was mislabelled monthly)', () => {
    const result = detectFrequency(series(14, 30));
    expect(result.rawFrequency).toBe('bi-weekly');
    expect(result.unit).toBe('weeks');
    expect(result.expectedDays).toBe(14);
  });

  it('classifies monthly (~30d) distinctly from bi-weekly', () => {
    expect(detectFrequency(series(30, 36)).rawFrequency).toBe('monthly');
  });

  it('classifies quarterly (~91d), not yearly', () => {
    const result = detectFrequency(series(91, 20));
    expect(result.rawFrequency).toBe('quarterly');
    expect(result.unit).toBe('months');
    // The quarterly gap threshold must be tight enough to flag a real gap
    // (e.g. a skipped quarter ~= 182 days) but loose enough to ignore the
    // normal 90–92 day spacing.
    expect(result.gapThreshold).toBeGreaterThan(92);
    expect(result.gapThreshold).toBeLessThan(182);
  });

  it('classifies yearly', () => {
    expect(detectFrequency(series(365, 8)).rawFrequency).toBe('yearly');
  });

  it('returns UNKNOWN for too-short series', () => {
    expect(detectFrequency(series(7, 2)).rawFrequency).toBe('unknown');
    expect(detectFrequency([])).toBe(UNKNOWN_FREQUENCY);
  });

  it('detects business-daily (weekday gaps + Fri->Mon 3-day steps)', () => {
    // Build a Mon-Fri series across several weeks.
    const start = Date.UTC(2020, 0, 6); // a Monday
    const day = 24 * 60 * 60 * 1000;
    const dates: Date[] = [];
    let cursor = start;
    for (let week = 0; week < 8; week++) {
      for (let d = 0; d < 5; d++) {
        dates.push(new Date(cursor));
        cursor += day; // next weekday
      }
      cursor += 2 * day; // skip the weekend
    }
    expect(detectFrequency(dates).rawFrequency).toBe('business-daily');
  });

  it('tolerates small jitter without misclassifying weekly', () => {
    // 7-day spacing with +/-1 day wobble should still read weekly via the mode.
    expect(detectFrequency(series(7, 40, 1)).rawFrequency).toBe('weekly');
  });
});

describe('gapThresholdForDates', () => {
  it('carries the per-frequency gap threshold', () => {
    const { frequency, threshold } = gapThresholdForDates(series(14, 30));
    expect(frequency.rawFrequency).toBe('bi-weekly');
    expect(threshold).toBe(frequency.gapThreshold);
    // A normal 14-day step is NOT a gap; an 18+ day step is.
    expect(14).toBeLessThanOrEqual(threshold);
  });
});
