import { describe, expect, test } from 'vitest';

import { sectionForReason } from '../sectionForReason';

// Spec builder-gating-fixes AC2c (report 08, finding 9).
describe('AC2c: a blocking reason routes to the section that owns it', () => {
  test('the CV preflight message routes to split, not data', () => {
    const msg =
      'Time-series CV cannot create any folds with this dataset: it needs at least 450 rows — ' +
      'initial window (12 months ≈ 360 rows) + assessment window (3 months ≈ 90 rows) — but the ' +
      'dataset has 40 rows. Reduce the initial/assessment windows, switch the window unit, or ' +
      'disable cross-validation.';
    expect(sectionForReason(msg)).toBe('split');
  });

  test.each([
    ['No data file selected', 'data'],
    ['No outcome column specified', 'data'],
    ['No models enabled', 'model'],
  ])('%s routes to %s', (reason, section) => {
    expect(sectionForReason(reason)).toBe(section);
  });
});
