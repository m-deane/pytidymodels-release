/**
 * Horizon defaults for the pairwise significance panel, from the options the
 * backend reports for a run (GET /results/{job}/diebold-mariano/options).
 */

import type { SignificanceMatrixPair, SignificanceModelOption } from '../../../api/significance';

/** Paired test rows the two models have in the chosen group (the smaller count). */
export function pairedRows(
  a: SignificanceModelOption | undefined,
  b: SignificanceModelOption | undefined,
  group: string,
): number {
  if (!a || !b) return 0;
  return Math.min(a.n_test[group] ?? 0, b.n_test[group] ?? 0);
}

/**
 * Default horizon: 1 for every pair. A model that forecasts the whole window
 * from the end of training has overlapping errors, but h equal to the window
 * needs twice the window in pairs, so that default could never run; the hint
 * and the result's overlap note say when a larger h is the safer choice.
 */
export function defaultHorizon(
  _a: SignificanceModelOption | undefined,
  _b: SignificanceModelOption | undefined,
  _group: string,
): number {
  return 1;
}

export function horizonHint(
  a: SignificanceModelOption | undefined,
  b: SignificanceModelOption | undefined,
  group: string,
): string {
  if (!a || !b) return '';
  const rows = pairedRows(a, b, group);
  const windowModel = a.forecast_kind === 'window' ? a : b.forecast_kind === 'window' ? b : null;
  if (windowModel) {
    return `Default 1. ${windowModel.model_id} forecasts the whole window from the end of training, so its errors overlap and at h = 1 the p-value may be too small; a larger h (up to ${Math.max(1, Math.floor(rows / 2))}) gives a more conservative test. The test needs at least 2 × h test rows (this pair has ${rows}).`;
  }
  const unknown = a.forecast_kind === 'unknown' || b.forecast_kind === 'unknown';
  return unknown
    ? `Default 1. How one of these models makes its test predictions could not be read from the run; raise h if it forecasts several steps ahead. The test needs at least 2 × h test rows (this pair has ${rows}).`
    : `Default 1: both models predict each test row from that row's observed predictors. The test needs at least 2 × h test rows (this pair has ${rows}).`;
}

export type TestedPair = Extract<SignificanceMatrixPair, { status: 'tested' }>;
export type RefusedPair = Extract<SignificanceMatrixPair, { status: 'refused' }>;

export function formatP(value: number): string {
  if (!Number.isFinite(value)) return '—';
  return value < 0.0001 ? '< 0.0001' : value.toFixed(4);
}

/** The pair of two models, whichever order they are asked in. */
export function pairOf(
  pairs: SignificanceMatrixPair[],
  a: string,
  b: string,
): SignificanceMatrixPair | undefined {
  return pairs.find(
    (p) => (p.model_a === a && p.model_b === b) || (p.model_a === b && p.model_b === a),
  );
}

export function testedPairs(pairs: SignificanceMatrixPair[]): TestedPair[] {
  return pairs.filter((p): p is TestedPair => p.status === 'tested');
}

export function refusedPairs(pairs: SignificanceMatrixPair[]): RefusedPair[] {
  return pairs.filter((p): p is RefusedPair => p.status === 'refused');
}
