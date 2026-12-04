/**
 * Shared frequency detection (F-BL-1 / F-BL-3).
 *
 * A single mode-based detector consumed by BOTH the Data tab
 * (`DataInsightsPanel` — gap validation) and the Build tab
 * (`TrainTestSplitPanel` — window-unit defaults). Before this util the two
 * panels carried separate, drifting detectors:
 *  - `DataInsightsPanel` used a median-only ladder with no bi-weekly /
 *    quarterly bands, so true bi-weekly (14d) was mislabelled monthly and
 *    flagged false gaps, and quarterly (91d) was forced to yearly.
 *  - `TrainTestSplitPanel` was more accurate (mode-based, bi-weekly +
 *    quarterly) but its median fallback conflated month/quarter into
 *    `months` and never returned `business-daily`.
 *
 * This module unifies them: the mode-based primary branch is authoritative,
 * the median fallback is the ambiguity escape hatch, and every raw frequency
 * carries BOTH a `windowUnit` (for split defaults) AND a gap `threshold` in
 * days (for date-gap validation).
 */

export type RawFrequency =
  | 'daily'
  | 'business-daily'
  | 'weekly'
  | 'bi-weekly'
  | 'monthly'
  | 'quarterly'
  | 'yearly'
  | 'unknown';

export type WindowUnit = 'days' | 'weeks' | 'months' | 'years';

export interface FrequencyResult {
  /** Coarse window unit for split/CV defaults. */
  unit: WindowUnit;
  /** Human-readable label (e.g. "Bi-weekly (every 2 weeks)"). */
  label: string;
  /** Canonical machine frequency for keyed lookups. */
  rawFrequency: RawFrequency;
  /** Typical spacing in days at this frequency. */
  expectedDays: number;
  /**
   * Minimum interval (in days) that qualifies as a *gap* for this frequency.
   * Date-gap validation flags an interval only when it exceeds this.
   */
  gapThreshold: number;
}

/**
 * Per-raw-frequency metadata. Single source of truth so the split panel and
 * the gap detector can never disagree about what (say) "quarterly" means.
 */
const FREQUENCY_META: Record<
  Exclude<RawFrequency, 'unknown'>,
  { unit: WindowUnit; label: string; expectedDays: number; gapThreshold: number }
> = {
  daily: { unit: 'days', label: 'Daily', expectedDays: 1, gapThreshold: 3 },
  'business-daily': {
    unit: 'days',
    label: 'Business Daily (~5 days/week)',
    expectedDays: 1,
    // Fri->Mon is a legitimate 3-day step; only flag > 4 days.
    gapThreshold: 4,
  },
  weekly: { unit: 'weeks', label: 'Weekly', expectedDays: 7, gapThreshold: 10 },
  'bi-weekly': {
    unit: 'weeks',
    label: 'Bi-weekly (every 2 weeks)',
    expectedDays: 14,
    gapThreshold: 18,
  },
  monthly: { unit: 'months', label: 'Monthly', expectedDays: 30, gapThreshold: 45 },
  quarterly: { unit: 'months', label: 'Quarterly', expectedDays: 91, gapThreshold: 100 },
  yearly: { unit: 'years', label: 'Yearly', expectedDays: 365, gapThreshold: 400 },
};

/** Find the mode (most common value, rounded to the nearest day) of an array. */
function mode(arr: number[]): number {
  const freq: Record<number, number> = {};
  let maxCount = 0;
  let modeVal = arr[0];
  for (const v of arr) {
    const rounded = Math.round(v);
    freq[rounded] = (freq[rounded] || 0) + 1;
    if (freq[rounded] > maxCount) {
      maxCount = freq[rounded];
      modeVal = rounded;
    }
  }
  return modeVal;
}

/**
 * Build a fully-populated FrequencyResult for a known raw frequency,
 * optionally overriding the label (used by the median-fallback branch which
 * wants to show the inferred interval).
 */
function makeResult(
  rawFrequency: Exclude<RawFrequency, 'unknown'>,
  labelOverride?: string,
): FrequencyResult {
  const meta = FREQUENCY_META[rawFrequency];
  return {
    unit: meta.unit,
    label: labelOverride ?? meta.label,
    rawFrequency,
    expectedDays: meta.expectedDays,
    gapThreshold: meta.gapThreshold,
  };
}

/** The sentinel result returned when the series is too short / undetectable. */
export const UNKNOWN_FREQUENCY: FrequencyResult = {
  unit: 'days',
  label: 'Unknown',
  rawFrequency: 'unknown',
  expectedDays: 1,
  // Unknown frequency uses a permissive default; callers that need a
  // data-driven gap threshold (2× median) compute it themselves.
  gapThreshold: 2,
};

/**
 * Detect the sampling frequency of a date series using the *mode* of the
 * inter-observation gaps (robust to occasional missing rows), falling back to
 * the median only when the mode lands outside every known band.
 *
 * Always returns a FrequencyResult — `rawFrequency === 'unknown'` signals an
 * undetectable / too-short series rather than returning undefined, so callers
 * never have to null-guard the unit.
 */
export function detectFrequency(dates: Date[]): FrequencyResult {
  if (dates.length < 3) return UNKNOWN_FREQUENCY;

  const sortedDates = [...dates].sort((a, b) => a.getTime() - b.getTime());
  const diffs: number[] = [];
  for (let i = 1; i < Math.min(sortedDates.length, 200); i++) {
    const diffDays = (sortedDates[i].getTime() - sortedDates[i - 1].getTime()) / (1000 * 60 * 60 * 24);
    if (diffDays > 0) diffs.push(diffDays); // skip exact-duplicate timestamps
  }

  if (diffs.length === 0) return UNKNOWN_FREQUENCY;

  const modeDiff = mode(diffs);
  diffs.sort((a, b) => a - b);
  const medianDiff = diffs[Math.floor(diffs.length / 2)];

  // Business-daily: weekday gaps are 1 day, Fri->Mon is 3, so 1-day and
  // 3-day steps alternate while the median stays ~1.
  const oneDayCount = diffs.filter((d) => Math.round(d) === 1).length;
  const threeDayCount = diffs.filter((d) => Math.round(d) === 3).length;
  const totalDiffs = diffs.length;
  const isBusinessDaily =
    oneDayCount / totalDiffs > 0.55 &&
    threeDayCount / totalDiffs > 0.1 &&
    medianDiff >= 0.8 &&
    medianDiff <= 1.5;

  // --- Primary (mode-based) classification — authoritative ---
  if (isBusinessDaily) return makeResult('business-daily');
  if (modeDiff <= 1 && medianDiff <= 1.5) return makeResult('daily');
  if (modeDiff >= 6 && modeDiff <= 8 && medianDiff >= 5 && medianDiff <= 9) return makeResult('weekly');
  if (modeDiff >= 13 && modeDiff <= 16 && medianDiff >= 12 && medianDiff <= 17) return makeResult('bi-weekly');
  if (modeDiff >= 27 && modeDiff <= 32 && medianDiff >= 25 && medianDiff <= 35) return makeResult('monthly');
  if (modeDiff >= 88 && modeDiff <= 95 && medianDiff >= 80 && medianDiff <= 100) return makeResult('quarterly');
  if (modeDiff >= 350 && medianDiff >= 340) return makeResult('yearly');

  // --- Median fallback — only when mode lands outside every known band ---
  const intervalLabel = (n: number) => `~${Math.round(n)} day intervals`;
  if (medianDiff <= 2) return makeResult('daily', intervalLabel(medianDiff));
  if (medianDiff <= 10) return makeResult('weekly', intervalLabel(medianDiff));
  if (medianDiff <= 20) return makeResult('bi-weekly', intervalLabel(medianDiff));
  if (medianDiff <= 50) return makeResult('monthly', intervalLabel(medianDiff));
  if (medianDiff <= 120) return makeResult('quarterly', `${intervalLabel(medianDiff)} (quarterly)`);
  return makeResult('yearly', intervalLabel(medianDiff));
}

/**
 * Convenience for the gap detector: returns the gap threshold (in days) for a
 * detected series. For an undetectable series the caller should fall back to a
 * data-driven 2× median; `UNKNOWN_FREQUENCY.gapThreshold` (2) is the floor.
 */
export function gapThresholdForDates(dates: Date[]): { frequency: FrequencyResult; threshold: number } {
  const frequency = detectFrequency(dates);
  return { frequency, threshold: frequency.gapThreshold };
}
