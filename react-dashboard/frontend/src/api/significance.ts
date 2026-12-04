/**
 * Pairwise significance (Diebold-Mariano) on a run's test-split predictions.
 * Routes: GET /results/{job}/diebold-mariano[/options].
 */

import { fetchApi } from './client';

export type ForecastKind = 'row' | 'window' | 'unknown';
export type SignificanceLoss = 'squared' | 'absolute';

export interface SignificanceModelOption {
  model_id: string;
  model_type: string | null;
  /**
   * `row`: predicts each test row from observed predictors. `window`: forecasts
   * the whole test window from the end of training. `unknown`: not resolved.
   */
  forecast_kind: ForecastKind;
  /** Scored test rows per group; the key is `''` on a run without groups. */
  n_test: Record<string, number>;
}

export interface SignificanceOptions {
  models: SignificanceModelOption[];
  groups: string[];
  group_required: boolean;
}

export interface SignificanceRequest {
  modelA: string;
  modelB: string;
  group?: string | null;
  h: number;
  loss: SignificanceLoss;
}

export interface SignificanceResult {
  model_a: string;
  model_b: string;
  group: string | null;
  h: number;
  default_h: number;
  forecast_kinds: Record<string, ForecastKind>;
  /** Set when a model forecasts the whole window and h is small: the p-value may be too small. */
  overlap_note?: string | null;
  loss: SignificanceLoss;
  hln: boolean;
  alternative: string;
  alpha: number;
  statistic: number;
  p_value: number;
  n: number;
  mean_loss_a: number;
  mean_loss_b: number;
  mean_loss_diff: number;
  lower_loss_model: string | null;
  significant: boolean;
  paired_on: string;
  split: string;
  reading: string;
}

export async function getSignificanceOptions(jobId: string): Promise<SignificanceOptions> {
  return fetchApi(`/results/${encodeURIComponent(jobId)}/diebold-mariano/options`);
}

export async function runSignificanceTest(
  jobId: string,
  request: SignificanceRequest,
): Promise<SignificanceResult> {
  const params = new URLSearchParams({
    model_a: request.modelA,
    model_b: request.modelB,
    h: String(request.h),
    loss: request.loss,
  });
  if (request.group) params.set('group', request.group);
  return fetchApi(`/results/${encodeURIComponent(jobId)}/diebold-mariano?${params.toString()}`);
}

/** One pair of the all-pairs table: tested (with numbers) or refused (with the reason, no number). */
export type SignificanceMatrixPair =
  | {
      model_a: string;
      model_b: string;
      status: 'tested';
      statistic: number;
      p_value: number;
      /** Holm-adjusted over the pairs that were tested. */
      p_adjusted: number;
      /** `p_adjusted` below `alpha`. */
      significant: boolean;
      n: number;
      lower_loss_model: string | null;
      overlap_note?: string | null;
    }
  | { model_a: string; model_b: string; status: 'refused'; reason: string };

export interface SignificanceMatrix {
  group: string | null;
  h: number;
  loss: SignificanceLoss;
  alpha: number;
  adjustment: 'holm';
  models: string[];
  pairs: SignificanceMatrixPair[];
  n_tested: number;
  n_refused: number;
}

export interface SignificanceMatrixRequest {
  group?: string | null;
  h: number;
  loss: SignificanceLoss;
}

/** Every pair of the run's models, each p-value Holm-adjusted for the number of pairs tested. */
export async function runSignificanceMatrix(
  jobId: string,
  request: SignificanceMatrixRequest,
): Promise<SignificanceMatrix> {
  const params = new URLSearchParams({ h: String(request.h), loss: request.loss });
  if (request.group) params.set('group', request.group);
  return fetchApi(
    `/results/${encodeURIComponent(jobId)}/diebold-mariano/matrix?${params.toString()}`,
  );
}
