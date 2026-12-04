/**
 * How many folds and groups a run multiplies its workflows by.
 *
 * fits = workflows × folds × groups, where
 *   folds  is the number of cross-validation folds the run performs for the
 *          chosen split (1 when no cross-validation pass runs), and
 *   groups is the number of series a nested run fits separately (1 otherwise).
 *
 * The fold rules follow the request the builder sends and the executor's gate
 * for the cross-validation pass, so the count is the work the run does:
 *  - Cross-validation on: the walk-forward slices.
 *  - Cross-validation off: a pass still runs when a parameter is tuned, when
 *    the method is "Fit Resamples" or when CV metrics are asked for. Otherwise
 *    the request carries `enabled: false` and each workflow is fitted once.
 *  - Walk-forward with no date column is run as random 5-fold.
 */
import { ADVANCED_TIME_SERIES_CV } from '../data/cvDefinitions';

const ADVANCED_METHOD_IDS: ReadonlySet<string> = new Set(ADVANCED_TIME_SERIES_CV.map((d) => d.id));
const KFOLD_METHOD_IDS: ReadonlySet<string> = new Set(['vfold_cv', 'group_vfold_cv']);

/** Folds the executor uses when walk-forward is asked for without a date column. */
const NO_DATE_FALLBACK_FOLDS = 5;

export interface FoldPlanInput {
  /** The split panel's cross-validation switch. */
  cvEnabled: boolean;
  /** Walk-forward slices set in the split panel. */
  slices: number;
  includeCvMetrics: boolean;
  /** Resampling method id held in the store (`cvConfig.method`). */
  cvMethod?: string | null;
  cvParams?: Record<string, unknown>;
  /** Tuning folds (`workflowSetConfig.cvFolds`), the fallback fold count. */
  tuningFolds: number;
  tuningMethod: string;
  /** At least one enabled model has a parameter marked to tune. */
  anyTunable: boolean;
  hasDateColumn: boolean;
}

export interface FoldPlan {
  /** Whether the run performs a cross-validation pass at all. */
  cvRuns: boolean;
  /** Fits per workflow and group: the fold count, or 1 with no CV pass. */
  folds: number;
}

function positive(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null;
}

export function planFolds(input: FoldPlanInput): FoldPlan {
  const params = input.cvParams ?? {};
  if (input.cvEnabled) {
    if (input.cvMethod && ADVANCED_METHOD_IDS.has(input.cvMethod)) {
      return { cvRuns: true, folds: positive(params.slices) ?? 5 };
    }
    return {
      cvRuns: true,
      folds: input.hasDateColumn ? (positive(input.slices) ?? 5) : NO_DATE_FALLBACK_FOLDS,
    };
  }

  const type = input.cvMethod || 'vfold_cv';
  const cvRuns =
    input.anyTunable ||
    input.tuningMethod === 'fit_resamples' ||
    input.includeCvMetrics;
  if (!cvRuns) return { cvRuns: false, folds: 1 };

  if (type === 'time_series_cv' && !input.hasDateColumn) {
    return { cvRuns: true, folds: NO_DATE_FALLBACK_FOLDS };
  }
  if (KFOLD_METHOD_IDS.has(type)) {
    const v = positive(params.v) ?? positive(input.tuningFolds) ?? 10;
    return { cvRuns: true, folds: v * (positive(params.repeats) ?? 1) };
  }
  return { cvRuns: true, folds: positive(params.slices) ?? positive(input.tuningFolds) ?? 5 };
}

/**
 * Series a run fits separately: the group column's distinct values less the
 * excluded ones for a nested fit, 1 for every other fit mode or when the count
 * is not known.
 */
export function planGroups(
  fitMode: string,
  groupColumn: string | null | undefined,
  columns: ReadonlyArray<{ name: string; uniqueCount?: number }>,
  excludedGroups: ReadonlyArray<string> = [],
): number {
  if (fitMode !== 'nested' || !groupColumn) return 1;
  const distinct = columns.find((c) => c.name === groupColumn)?.uniqueCount;
  if (typeof distinct !== 'number' || !Number.isFinite(distinct) || distinct < 1) return 1;
  return Math.max(1, distinct - new Set(excludedGroups).size);
}

/**
 * The note beside a nested run's fit count: "1 per group" when every group
 * gets the same number of fits, otherwise the number of groups.
 */
export function perGroupNote(fits: number, groups: number): string | undefined {
  if (groups <= 1 || !Number.isFinite(fits)) return undefined;
  return fits % groups === 0
    ? `${(fits / groups).toLocaleString()} per group`
    : `${groups.toLocaleString()} groups`;
}
