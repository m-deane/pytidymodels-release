/**
 * Parity test — CV catalog vs backend executor (E3, rides with C5).
 *
 * Every CV strategy the frontend offers must be a type the backend executor can
 * actually run. The single source of truth is `_create_cv_splits` in
 * react-dashboard/backend/services/workflow_executor.py, which dispatches on
 * `cv_type` and raises "CV type '...' is not supported by the backend." (or
 * "Unknown CV type '...'") for anything outside the list below.
 *
 * The supported set (kept in sync with `_create_cv_splits`; also the exact list
 * in that function's error messages) is:
 *   time_series_cv, sliding_window, vfold_cv, group_vfold_cv,
 *   nested_cv, global_cv, initial_time_split
 *
 * (`time_series_nested_cv` is an executor-side alias of `nested_cv`; the catalog
 * only exposes `nested_cv`.)
 *
 * Before C5 the catalog also listed loo_cv, mc_cv and bootstrap, which crashed
 * real runs at ~30%. This test kills that drift class permanently: if anyone
 * re-adds an unsupported CV id to cvDefinitions.ts, this fails.
 */

import { describe, it, expect } from 'vitest';
import {
  ALL_CV_METHODS,
  STANDARD_CV,
  TIME_SERIES_CV,
  GROUPED_CV,
  CV_PRESETS,
} from '../cvDefinitions';

// Mirror of `_create_cv_splits` in workflow_executor.py. If the backend adds a
// new CV type, add it here (and to the catalog) in the same change.
const EXECUTOR_SUPPORTED_CV_TYPES = new Set<string>([
  'time_series_cv',
  'sliding_window',
  'vfold_cv',
  'group_vfold_cv',
  'nested_cv',
  'global_cv',
  'initial_time_split',
]);

describe('cvDefinitions ↔ executor parity', () => {
  it('every catalog CV id is runnable by the backend executor', () => {
    const offenders = ALL_CV_METHODS.filter(
      (cv) => !EXECUTOR_SUPPORTED_CV_TYPES.has(cv.id),
    ).map((cv) => cv.id);

    expect(
      offenders,
      `These CV ids are in cvDefinitions.ts but NOT supported by ` +
        `_create_cv_splits (workflow_executor.py); selecting them fails the run: ` +
        `${offenders.join(', ')}`,
    ).toEqual([]);
  });

  it('the three unsupported types removed in C5 are absent', () => {
    const ids = new Set(ALL_CV_METHODS.map((cv) => cv.id));
    expect(ids.has('loo_cv')).toBe(false);
    expect(ids.has('mc_cv')).toBe(false);
    expect(ids.has('bootstrap')).toBe(false);
  });

  it('every CV_PRESETS.cvMethod points at a supported catalog id', () => {
    const catalogIds = new Set(ALL_CV_METHODS.map((cv) => cv.id));
    for (const preset of CV_PRESETS) {
      expect(
        catalogIds.has(preset.cvMethod),
        `CV preset "${preset.id}" references cvMethod "${preset.cvMethod}" ` +
          `which is not in the catalog`,
      ).toBe(true);
      expect(
        EXECUTOR_SUPPORTED_CV_TYPES.has(preset.cvMethod),
        `CV preset "${preset.id}" references cvMethod "${preset.cvMethod}" ` +
          `which the backend executor cannot run`,
      ).toBe(true);
    }
  });

  it('catalog is partitioned across the three category arrays with no stray ids', () => {
    // Sanity: ALL_CV_METHODS is exactly the union of the category arrays, so the
    // parity check above cannot be bypassed by a definition living off-array.
    const unionIds = [...STANDARD_CV, ...TIME_SERIES_CV, ...GROUPED_CV].map((c) => c.id).sort();
    const allIds = ALL_CV_METHODS.map((c) => c.id).sort();
    expect(allIds).toEqual(unionIds);
  });
});
