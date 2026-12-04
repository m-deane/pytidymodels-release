/**
 * Signals API Client
 * Fair value vs forward curve: dataset registration, signal jobs, backtest jobs and figures.
 * Types are hand-written to match services/signals_serializer.py; a contract test pins the keys.
 */

import { API_BASE_URL, apiFetch, errorFromResponse, fetchApi } from './client';

export const SIGNAL_LABEL = 'Research signal — not investment advice';

export interface SignalsDatasetRequest {
  fundamentals_file_id: string;
  forwards_file_id: string;
  settlements_file_id: string;
  target: string;
  drivers: string[];
  product_type: 'outright' | 'spread' | 'margin';
}

export interface SignalsDatasetResponse {
  dataset_id: string;
  label: string;
  forecast_dates: string[];
  models: string[];
  figure_kinds: string[];
}

export interface SignalsRunRequest {
  dataset_id: string;
  forecast_dates?: string[];
  n_forecast_dates?: number;
  model?: string;
}

export interface SignalsBacktestRequest extends SignalsRunRequest {
  n_folds?: number;
}

export interface SignalsJobStart {
  job_id: string;
  status: string;
}

export interface SignalsPanelRow {
  observation_date: string;
  target_period: string;
  relative_horizon: number;
  fundamental_value: number | null;
  forward_value: number | null;
  divergence: number | null;
  data_vintage: string;
}

export interface SignalsAssessment {
  observation_date: string | null;
  target_period: string;
  horizon: number;
  current_divergence: number | null;
  recommendation: string;
  confidence: string;
  direction: string;
  strength: string;
  percentile: number | null;
  z_score: number | null;
  convergence_probability: number | null;
  expected_return: number | null;
  risk_reward_ratio: number | null;
  statistical_significance: boolean | null;
  economic_significance: boolean | null;
  regime_break_detected: boolean | null;
  relative_threshold: number | null;
  absolute_threshold: number | null;
  pooling: string | null;
  calibration_ece: number | null;
  convergence_posterior_mean: number | null;
  convergence_ci_lower: number | null;
  convergence_ci_upper: number | null;
  key_factors: string[];
  warnings: string[];
}

export interface SignalsMetricRow {
  metric: string;
  value: number | null;
  n: number;
  horizon: number;
  /** False when the statistic is undefined although `n` cohorts were scored. */
  defined?: boolean;
}

export interface SignalsRunResult {
  label: string;
  model: string;
  n_forecast_dates: number;
  n_rows: number;
  n_complete_cohorts: number;
  uncensored_trials: number;
  assessed_period: string;
  assessment: SignalsAssessment;
  overall_verdict: string;
  key_findings: string[];
  metrics: SignalsMetricRow[];
  panel: SignalsPanelRow[];
}

export interface SignalsFoldResult {
  fold: number;
  origin: string;
  metric: string;
  value: number | null;
  n: number;
  /** False when the statistic is undefined although `n` cohorts were scored. */
  defined?: boolean;
}

export interface SignalsBacktestResult {
  label: string;
  model: string;
  n_folds: number;
  per_fold: SignalsFoldResult[];
}

export type SignalsJob<T> =
  | { status: 'running'; label?: string }
  | { status: 'completed'; label?: string; result: T }
  | { status: 'failed'; label?: string; error: string; error_type?: string; violations?: unknown[] };

export interface SignalsFigure {
  kind: string;
  label?: string;
  figure: { data: unknown[]; layout?: Record<string, unknown> };
}

/** Upload one CSV through the shared data endpoint and return its file id. */
export async function uploadSignalsTable(file: File): Promise<string> {
  const body = new FormData();
  body.append('file', file);
  const response = await apiFetch(`${API_BASE_URL}/data/upload`, { method: 'POST', body });
  if (!response.ok) {
    throw await errorFromResponse(response, { fallback: 'Upload failed' });
  }
  return (await response.json()).file_id as string;
}

export interface SignalsSampleTable {
  key: 'fundamentals' | 'forwards' | 'settlements';
  filename: string;
  columns: string[];
}

/** The bundled sample tables and the settings they are meant to be run with. */
export interface SignalsSamples {
  synthetic: boolean;
  description: string;
  target: string;
  drivers: string[];
  product_type: 'outright' | 'spread' | 'margin';
  tables: SignalsSampleTable[];
}

export function getSignalsSamples(): Promise<SignalsSamples> {
  return fetchApi('/signals/samples');
}

/** Fetch one sample table and hand it to the browser as a file download. */
export async function downloadSignalsSample(table: SignalsSampleTable): Promise<void> {
  const response = await apiFetch(`${API_BASE_URL}/signals/samples/${encodeURIComponent(table.key)}`);
  if (!response.ok) {
    throw await errorFromResponse(response, { fallback: 'Download failed', format: (_detail, fallback) => fallback });
  }
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement('a');
  link.href = url;
  link.download = table.filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function registerSignalsDataset(request: SignalsDatasetRequest): Promise<SignalsDatasetResponse> {
  return fetchApi('/signals/datasets', { method: 'POST', body: JSON.stringify(request) });
}

export function startSignalsRun(request: SignalsRunRequest): Promise<SignalsJobStart> {
  return fetchApi('/signals/run', { method: 'POST', body: JSON.stringify(request) });
}

export function startSignalsBacktest(request: SignalsBacktestRequest): Promise<SignalsJobStart> {
  return fetchApi('/signals/backtest/run', { method: 'POST', body: JSON.stringify(request) });
}

export function getSignalsJob<T>(jobId: string): Promise<SignalsJob<T>> {
  return fetchApi(`/signals/status/${jobId}`);
}

export function getSignalsFigure(jobId: string, kind: string, variant?: string): Promise<SignalsFigure> {
  const query = variant ? `?variant=${encodeURIComponent(variant)}` : '';
  return fetchApi(`/signals/figure/${jobId}/${kind}${query}`);
}

/** Poll a job with the same 1 s → 5 s backoff the workflow status poller uses. */
export async function waitForSignalsJob<T>(jobId: string, signal?: AbortSignal): Promise<T> {
  let delay = 1000;
  for (;;) {
    if (signal?.aborted) throw new Error('cancelled');
    const job = await getSignalsJob<T>(jobId);
    if (job.status === 'completed') return job.result;
    if (job.status === 'failed') throw new Error(job.error);
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, delay);
      signal?.addEventListener('abort', () => { clearTimeout(timer); resolve(); }, { once: true });
    });
    delay = Math.min(delay * 1.5, 5000);
  }
}

// ---- As-of workflow (candidate backtests -> selection -> signal -> trades) ----

export const ASOF_TRADE_KEYS = [
  'entry_threshold',
  'cost_per_trade',
  'exit_fraction',
  'stop_multiple',
  'slippage_frac',
] as const;
export type AsofTradeKey = (typeof ASOF_TRADE_KEYS)[number];

export interface AsofRunRequest {
  data_source: 'generated' | 'upload';
  planted_strength: number;
  seed: number;
  n_samples: number;
  n_groups: number;
  min_train_months: number;
  variants: string[];
  trade_params: Partial<Record<AsofTradeKey, number>>;
  fundamentals_file_id?: string;
  curve_file_id?: string;
}

export interface AsofOptions {
  label: string;
  generator_available: boolean;
  candidates: { id: string; label: string; family: string }[];
  figure_kinds: string[];
  variants: string[];
  assumptions: string[];
  trade_param_keys: string[];
}

export interface AsofHorizonError { candidate: string; horizon: number; rmse: number | null; mae: number | null; n: number }
export interface AsofHorizonDirection {
  candidate: string; horizon: number; n: number; n_hits: number;
  hit_rate: number | null; ci_lower: number | null; ci_upper: number | null; n_asof: number;
}
export interface AsofSignalRow {
  slice: 'tuning' | 'holdout'; horizon: number; ic: number | null; p_value: number | null;
  p_holm: number | null; hit_rate: number | null; ci_lower: number | null; ci_upper: number | null; n: number;
}
export interface AsofTradeSlice {
  metrics: Record<string, number | null>;
  /** `percentile` is the share of random-entry totals below the simulated total, from 0 to 1. */
  baseline: { actual_total_pnl: number; baseline_mean: number; percentile: number; p_value: number; n_sims: number } | null;
  equity: { date: string[]; cum_pnl: number[]; drawdown: number[] };
}
export interface AsofTrade {
  status: 'ok' | 'no_entry_horizon';
  message?: string;
  entry_horizon?: number;
  params?: Record<AsofTradeKey, number>;
  defaults?: Record<AsofTradeKey, number>;
  edited?: string[];
  assumptions?: string[];
  tuning?: AsofTradeSlice;
  holdout?: AsofTradeSlice;
  gates?: { holdout_pnl_positive: boolean; above_random_p95: boolean };
  holdout_scored_count?: number;
  notes?: string[];
}
export interface AsofVariantResult {
  variant: string;
  source: string;
  groups: string[];
  n_months: number;
  n_asof_dates: number;
  n_tuning_asof: number;
  n_holdout_asof: number;
  tuning_cutoff: string;
  baseline_variable: string;
  candidates: { id: string; label: string; family: string }[];
  candidate_errors: Record<string, string>;
  error_by_horizon: AsofHorizonError[];
  direction_by_horizon: AsofHorizonDirection[];
  selection: {
    chosen: string | null;
    pareto: { wflow_id: string; pareto_rank: number; rmse: number | null; hit_rate: number | null }[];
    desirability: { rank: number; wflow_id: string; desirability: number | null }[];
    beats_baseline: Record<string, boolean | null>;
  };
  signal_by_horizon: AsofSignalRow[];
  entry_horizon: number | null;
  entry_rule: string;
  signal_detected: boolean;
  n_trials: number;
  validation: Record<string, { verdict?: unknown; error?: string }>;
  divergence_summary: { horizon: number; n: number; mean_abs_divergence: number; mean_abs_forward_error: number; mean_abs_fair_error: number }[];
  trade: AsofTrade;
}
export interface AsofResult {
  label: string;
  config: Record<string, unknown>;
  variants: Record<string, AsofVariantResult>;
  comparison: {
    available: boolean;
    signal_survives_null?: boolean;
    planted_detected?: boolean;
    null_detected?: boolean;
    planted_holdout_pnl?: number | null;
    null_holdout_pnl?: number | null;
    verdict?: string;
  };
  assumptions: string[];
}

export function getAsofOptions(): Promise<AsofOptions> {
  return fetchApi('/signals/asof/options');
}

export function startAsofRun(request: AsofRunRequest): Promise<SignalsJobStart> {
  return fetchApi('/signals/asof/run', { method: 'POST', body: JSON.stringify(request) });
}

/** Poll an as-of job, reporting the backend's current stage. Same 1 s -> 5 s backoff as the other jobs. */
export async function waitForAsofJob(
  jobId: string,
  onStage?: (stage: string) => void,
  signal?: AbortSignal,
): Promise<AsofResult> {
  let delay = 1000;
  for (;;) {
    if (signal?.aborted) throw new Error('cancelled');
    const job = (await getSignalsJob<AsofResult>(jobId)) as SignalsJob<AsofResult> & { stage?: string };
    if (job.status === 'completed') return job.result;
    if (job.status === 'failed') throw new Error(job.error);
    if (job.stage && onStage) onStage(job.stage);
    await new Promise((resolve) => setTimeout(resolve, delay));
    delay = Math.min(delay * 1.5, 5000);
  }
}
