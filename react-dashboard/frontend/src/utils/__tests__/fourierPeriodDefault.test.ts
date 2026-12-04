/**
 * M-P3-1 regression tests — frequency-aware Fourier period default.
 *
 * Phase 3 walkthrough found step_fourier defaulted to period=365 on a
 * monthly dataset. The mapping below matches the detected-frequency units
 * stored on TimeSeriesSplitConfig.autoDetectedUnit.
 */
import { describe, it, expect } from 'vitest';
import { fourierPeriodForFrequency } from '../fourierPeriodDefault';

describe('M-P3-1: Fourier period default by frequency', () => {
  it('returns 12 for monthly data', () => {
    expect(fourierPeriodForFrequency('months')).toBe(12);
    expect(fourierPeriodForFrequency('monthly')).toBe(12);
  });

  it('returns 52 for weekly data', () => {
    expect(fourierPeriodForFrequency('weeks')).toBe(52);
    expect(fourierPeriodForFrequency('weekly')).toBe(52);
  });

  it('returns 26 for bi-weekly data', () => {
    expect(fourierPeriodForFrequency('bi-weekly')).toBe(26);
  });

  it('returns 4 for quarterly data', () => {
    expect(fourierPeriodForFrequency('quarterly')).toBe(4);
  });

  it('returns 365 for daily / business-daily data (library default)', () => {
    expect(fourierPeriodForFrequency('days')).toBe(365);
    expect(fourierPeriodForFrequency('business-daily')).toBe(365);
    expect(fourierPeriodForFrequency('daily')).toBe(365);
  });

  it('returns 1 for yearly data', () => {
    expect(fourierPeriodForFrequency('years')).toBe(1);
    expect(fourierPeriodForFrequency('yearly')).toBe(1);
    expect(fourierPeriodForFrequency('annual')).toBe(1);
  });

  it('returns undefined for null / undefined / unknown frequencies', () => {
    expect(fourierPeriodForFrequency(undefined)).toBeUndefined();
    expect(fourierPeriodForFrequency(null)).toBeUndefined();
    expect(fourierPeriodForFrequency('')).toBeUndefined();
    expect(fourierPeriodForFrequency('elephant')).toBeUndefined();
  });
});
