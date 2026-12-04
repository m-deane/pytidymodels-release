/**
 * Derive a sensible default `period` for step_fourier based on the detected
 * data frequency (M-P3-1 — Phase 3 dashboard review).
 *
 * Phase 3 walkthrough flagged that step_fourier defaulted to period=365 on a
 * MONTHLY dataset. For monthly data a user almost always wants period=12.
 * The mapping below matches the detection set in TimeSeriesSplitConfig
 * (`autoDetectedUnit`).
 */

export type FrequencyUnit =
  | 'days'
  | 'business-daily'
  | 'weeks'
  | 'bi-weekly'
  | 'months'
  | 'quarterly'
  | 'years'
  | string
  | undefined
  | null;

/**
 * Return the recommended Fourier `period` for the given frequency unit, or
 * undefined when the frequency is unknown (callers should fall back to the
 * library default, which is 365 for daily data).
 */
export function fourierPeriodForFrequency(unit: FrequencyUnit): number | undefined {
  if (!unit) return undefined;
  switch (unit) {
    case 'days':
    case 'business-daily':
      return 365;
    case 'weeks':
      return 52;
    case 'bi-weekly':
      return 26;
    case 'months':
      return 12;
    case 'quarterly':
      return 4;
    case 'years':
      return 1;
    default:
      // Also accept a handful of friendlier aliases some parts of the UI use
      switch (unit.toLowerCase()) {
        case 'daily':
          return 365;
        case 'weekly':
          return 52;
        case 'monthly':
          return 12;
        case 'quarterly':
          return 4;
        case 'yearly':
        case 'annual':
          return 1;
        default:
          return undefined;
      }
  }
}
