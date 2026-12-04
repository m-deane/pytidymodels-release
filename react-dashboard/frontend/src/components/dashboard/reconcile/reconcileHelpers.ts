/**
 * Pure rules of the Reconcile panel: when a result changed nothing, and how
 * the settings are laid out before and after a result exists.
 */
import type { CompareReconcileResult, ReconcileResult } from '../../../types';

/** Adjustments this small against the forecasts' own size are rounding, not a change. */
const RELATIVE_TOLERANCE = 1e-9;

type AdjustedResult = Pick<ReconcileResult, 'adjustment_magnitude' | 'base_forecasts'>;

/**
 * True when a reconciliation moved no series: every mean absolute adjustment
 * is zero up to floating-point rounding (the MinT methods return about 1e-13
 * where bottom-up returns exactly 0). False for a result with no series.
 */
export function isNoOpReconciliation(result: AdjustedResult): boolean {
  const adjustments = Object.values(result.adjustment_magnitude);
  if (adjustments.length === 0) return false;
  let scale = 1;
  for (const values of Object.values(result.base_forecasts)) {
    for (const value of values) {
      if (Number.isFinite(value)) scale = Math.max(scale, Math.abs(value));
    }
  }
  return adjustments.every((adj) => Number.isFinite(adj) && Math.abs(adj) <= RELATIVE_TOLERANCE * scale);
}

/** True when a comparison has at least one method and none of them moved a series. */
export function isNoOpComparison(compare: Pick<CompareReconcileResult, 'methods' | 'results'>): boolean {
  const results = compare.methods.map((name) => compare.results[name]).filter(Boolean);
  return results.length > 0 && results.every(isNoOpReconciliation);
}

export const NOTHING_TO_RECONCILE_TEXT =
  'The total here is the sum of the group forecasts, so there is nothing to reconcile. ' +
  'Reconciliation needs a separate forecast of the total (or of a middle level). ' +
  'The top-down method would still move the group forecasts, but only by splitting this same total differently.';

export interface ReconcileLayout {
  /** Class of the wrapper that holds the settings and the output. */
  wrapper: string;
  /** Class of the grid that holds the three settings fields. */
  fields: string;
}

/**
 * Before there is anything to show beside them, the settings take the whole
 * width with the three fields side by side. Once there is output, the settings
 * move to the narrow left column, where the fields stack so none is squeezed.
 */
export function reconcileLayout(hasOutput: boolean): ReconcileLayout {
  return hasOutput
    ? { wrapper: 'ipad-reconcile-split grid grid-cols-1 gap-4', fields: 'ipad-portrait-stack grid grid-cols-1 gap-3' }
    : { wrapper: 'grid grid-cols-1 gap-4', fields: 'ipad-portrait-stack grid grid-cols-1 gap-3 sm:grid-cols-3' };
}
