/**
 * Leaderboard scoring API client — Pareto front + Derringer-Suich desirability.
 *
 * These two opt-in leaderboard controls call the backend scoring endpoints
 * (added by backend agent B2), which wrap the library's
 * `WorkflowSetResults.pareto()` and `WorkflowSetResults.desirability()`:
 *   - GET  /api/results/{job}/pareto?metrics=<name:goal,...>
 *   - POST /api/results/{job}/desirability   { targets: {...} }
 *
 * Both degrade gracefully for old jobs whose results predate the endpoints:
 * a 404 is surfaced via `isNotFound()` so the UI can hide the controls rather
 * than fabricate a score.
 */

import { fetchApi, ApiError } from './client';

export type MetricGoal = 'minimize' | 'maximize';

/**
 * The POST body accepts only `minimize` and `maximize`. A nominal `target`
 * goal (one peak between the bounds) is scored in the browser — see
 * `features/leaderboard/desirabilityScore.ts` — and is not sent here, because
 * the route rejects any other goal.
 */

/** Derringer-Suich target for one metric: a 0-1 ramp between low/high bounds. */
export interface DesirabilityTarget {
  goal: MetricGoal;
  low: number;
  high: number;
  exponent?: number;
}

export interface DesirabilityRequest {
  /** Metric name (e.g. 'rmse', 'r_squared') → its target ramp. */
  targets: Record<string, DesirabilityTarget>;
  /** Optional per-metric weights for the geometric-mean composite. */
  weights?: Record<string, number>;
  /**
   * Optional per-group targets, `{group: {metric: target}}`. A row of a listed
   * group is scored on its own group's ramps (series on different scales are
   * not compared), and the server ranks within each group.
   */
  group_targets?: Record<string, Record<string, DesirabilityTarget>>;
}

/** Common identity fields every scoring row carries (matches library output). */
export interface ScoringRowIdentity {
  wflow_id?: string;
  model_id?: string;
  preprocessor?: string;
  model?: string;
  group?: string | null;
  /**
   * Which split the scored metrics came from. The backend scores over TEST-split
   * stats, but falls back to TRAIN when a job has no test rows at all (legacy /
   * CV-only jobs) — see `results.py` `_scoring_metric_rows`. Surfacing this is
   * load-bearing: a train-fitted score is optimistic and would otherwise be
   * presented identically to a genuine test score.
   */
  split?: string;
}

export interface DesirabilityRow extends ScoringRowIdentity {
  desirability: number;
  /** 'group' when the row was scored on its group's own ramps, else 'pooled'. */
  bounds?: 'group' | 'pooled';
  /** Per-metric desirability components: keys look like `d_rmse`. */
  [key: string]: unknown;
}

/** Response is sorted by descending overall desirability (backend contract). */
export interface DesirabilityResponse {
  rows: DesirabilityRow[];
}

export interface ParetoRow extends ScoringRowIdentity {
  /** NSGA-II rank; 0 is the non-dominated (Pareto-optimal) front. */
  pareto_rank: number;
  [key: string]: unknown;
}

export interface ParetoResponse {
  rows: ParetoRow[];
}

/**
 * True when an error is a 404 — the scoring endpoint (or the job) does not
 * exist. Callers use this to HIDE the scoring controls for old jobs instead of
 * showing an error, per the graceful-degradation contract.
 */
export function isNotFound(err: unknown): boolean {
  return err instanceof ApiError && err.status === 404;
}

/**
 * Serialize the `{metric: goal}` map into the `metrics` query string the
 * backend expects: a comma-separated list of `name:goal` pairs, e.g.
 * `rmse:minimize,r_squared:maximize`.
 */
export function serializeParetoMetrics(metrics: Record<string, MetricGoal>): string {
  return Object.entries(metrics)
    .map(([name, goal]) => `${name}:${goal}`)
    .join(',');
}

export async function getPareto(
  jobId: string,
  metrics: Record<string, MetricGoal>,
): Promise<ParetoResponse> {
  const qs = new URLSearchParams({ metrics: serializeParetoMetrics(metrics) }).toString();
  return fetchApi(`/results/${jobId}/pareto?${qs}`);
}

export async function getDesirability(
  jobId: string,
  request: DesirabilityRequest,
): Promise<DesirabilityResponse> {
  return fetchApi(`/results/${jobId}/desirability`, {
    method: 'POST',
    body: JSON.stringify(request),
  });
}
