/**
 * Member Weights card: which members count as active and where each bar sits.
 *
 * A stack's meta-learner may give a member a negative weight (Elastic Net and
 * Ridge do). A negative weight is a term of the blend like any other: only a
 * weight of zero means the member takes no part.
 */

/** Weights this close to zero are zero (the meta-learner's own rounding). */
export const ZERO_WEIGHT_TOLERANCE = 1e-12;

/** A member takes part in the stack unless its weight is zero. */
export function isActiveWeight(weight: number): boolean {
  return Number.isFinite(weight) && Math.abs(weight) > ZERO_WEIGHT_TOLERANCE;
}

export function countActiveWeights(weights: readonly number[]): number {
  return weights.filter(isActiveWeight).length;
}

export interface WeightScale {
  /** True when any member has a negative weight: bars grow from a centre line. */
  diverging: boolean;
  /** The weight that fills the track (or half of it when diverging). */
  maxAbs: number;
}

/**
 * One scale for every bar of the card. A weight of 1 fills the track unless a
 * larger weight exists, so non-negative weights that sum to 1 read as shares.
 */
export function weightScale(weights: readonly number[]): WeightScale {
  const finite = weights.filter((w) => Number.isFinite(w));
  return {
    diverging: finite.some((w) => w < -ZERO_WEIGHT_TOLERANCE),
    maxAbs: Math.max(1, ...finite.map((w) => Math.abs(w))),
  };
}

export interface WeightBar {
  side: 'positive' | 'negative' | 'zero';
  /** Left edge and width of the bar, in percent of the track. */
  leftPct: number;
  widthPct: number;
  /** Where zero sits on the track, in percent. */
  zeroPct: number;
}

/** Position of one member's bar: right of zero when positive, left when negative. */
export function weightBar(weight: number, scale: WeightScale): WeightBar {
  const zeroPct = scale.diverging ? 50 : 0;
  if (!isActiveWeight(weight)) return { side: 'zero', leftPct: zeroPct, widthPct: 0, zeroPct };
  const span = scale.diverging ? 50 : 100;
  const widthPct = Math.min(Math.abs(weight) / scale.maxAbs, 1) * span;
  return weight > 0
    ? { side: 'positive', leftPct: zeroPct, widthPct, zeroPct }
    : { side: 'negative', leftPct: zeroPct - widthPct, widthPct, zeroPct };
}
