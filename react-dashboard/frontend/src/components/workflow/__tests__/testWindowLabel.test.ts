/**
 * The test-window note counts one group's rows, and is absent for a random split.
 */
import { describe, it, expect } from 'vitest';
import { countGroups, deriveTestWindowLabel } from '../testWindowLabel';
import type { FrequencyResult } from '../../../utils/frequencyDetection';

const freq = (rawFrequency: FrequencyResult['rawFrequency']) =>
  ({ rawFrequency }) as FrequencyResult;

describe('deriveTestWindowLabel', () => {
  it('divides the test rows by the number of groups', () => {
    // 10 countries, monthly, 1,920 rows, 80% train: 38 months each, not 384.
    expect(deriveTestWindowLabel(freq('monthly'), 0.8, 1920, { groupCount: 10 })).toBe(
      'About 38 months of test data per group',
    );
  });

  it('keeps the whole-file count for a single series', () => {
    expect(deriveTestWindowLabel(freq('monthly'), 0.8, 192)).toBe('≈ 38 months of test data');
    expect(deriveTestWindowLabel(freq('monthly'), 0.8, 192, { groupCount: 1 })).toBe(
      '≈ 38 months of test data',
    );
    expect(deriveTestWindowLabel(freq('yearly'), 0.75, 4)).toBe('≈ 1 year of test data');
    expect(deriveTestWindowLabel(freq('quarterly'), 0.8, 40)).toBe('≈ 24 months of test data');
    expect(deriveTestWindowLabel(freq('daily'), 0.8, 50)).toBe('≈ 10 days of test data');
  });

  it('is hidden for a random split, which has no test window in time', () => {
    expect(
      deriveTestWindowLabel(freq('monthly'), 0.8, 1920, { groupCount: 10, randomSplit: true }),
    ).toBeNull();
    expect(deriveTestWindowLabel(freq('monthly'), 0.8, 192, { randomSplit: true })).toBeNull();
  });

  it('is hidden when the frequency or the row count is unknown', () => {
    expect(deriveTestWindowLabel(undefined, 0.8, 1920)).toBeNull();
    expect(deriveTestWindowLabel(freq('monthly'), 0.8, undefined)).toBeNull();
    expect(deriveTestWindowLabel(freq('monthly'), 0.99, 30, { groupCount: 10 })).toBeNull();
  });
});

describe('countGroups', () => {
  it('reads the full-file group stats, then the column profile, then the rows', () => {
    const stats = { country: Array.from({ length: 10 }, (_, i) => ({ group: `c${i}` })) };
    expect(countGroups({ groupStats: stats }, 'country')).toBe(10);
    expect(countGroups({ columnInfo: [{ name: 'country', uniqueCount: 4 }] }, 'country')).toBe(4);
    expect(
      countGroups({ data: [{ country: 'a' }, { country: 'b' }, { country: 'a' }, { country: null }] }, 'country'),
    ).toBe(2);
  });

  it('is 1 with no group column', () => {
    expect(countGroups({ data: [{ country: 'a' }] }, null)).toBe(1);
    expect(countGroups(null, 'country')).toBe(1);
  });
});
