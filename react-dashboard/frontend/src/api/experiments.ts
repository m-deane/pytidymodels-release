/**
 * Run history API (`GET /api/experiments/runs`): past runs listed from the
 * dashboard's own stored results, newest first, one page at a time.
 */

import { fetchApi } from './client';

export interface RunSummary {
  job_id: string;
  /** When the run's results were written (UTC, ISO 8601). */
  ran_at: string;
  /** The upload the run read, when the run recorded it. */
  data_file_id: string | null;
  data_file_name: string | null;
  /** Model types of the run. */
  models: string[];
  /** How many models (workflows) the run fitted. */
  n_models: number;
  primary_metric: string;
  /** "default": the run did not record its primary metric, so RMSE is shown. */
  primary_metric_source: 'run' | 'default';
  /** Best model's score on the primary metric; null when the run has none. */
  primary_value: number | null;
  primary_split: 'test' | 'cv' | null;
  primary_scope: 'model' | 'mean_of_groups' | null;
  best_model: string | null;
  status: string;
  fit_mode: string | null;
  tuning_method: string | null;
  /** The name the user gave the run; null until they give one. */
  name?: string | null;
  /** The outcome column, for runs that stored their configuration. */
  outcome?: string | null;
}

export interface RunListResponse {
  runs: RunSummary[];
  /**
   * Unfiltered: result files in the store. With a search, a filter or a sort
   * other than time: the runs that match.
   */
  total: number;
  /** Result files in the store, whatever the search or filter. */
  stored?: number;
  limit: number;
  offset: number;
  /** Files of this page left out because they could not be read. */
  skipped: number;
  has_more: boolean;
}

export const RUNS_PAGE_SIZE = 25;

export type RunSortKey = 'ran_at' | 'name' | 'data_file' | 'n_models' | 'primary_value' | 'status';
export type RunSortOrder = 'asc' | 'desc';

export interface RunListOptions {
  limit?: number;
  offset?: number;
  /** Text to find in a run's name, data file, outcome or models. */
  q?: string;
  status?: string;
  fitMode?: string;
  sort?: RunSortKey;
  order?: RunSortOrder;
}

/** The query string of a run listing; defaults are left out. */
export function runListQuery(options: RunListOptions = {}): string {
  const params = new URLSearchParams({
    limit: String(options.limit ?? RUNS_PAGE_SIZE),
    offset: String(options.offset ?? 0),
  });
  const q = options.q?.trim();
  if (q) params.set('q', q);
  if (options.status) params.set('status', options.status);
  if (options.fitMode) params.set('fit_mode', options.fitMode);
  if (options.sort && options.sort !== 'ran_at') params.set('sort', options.sort);
  if (options.order && options.order !== 'desc') params.set('order', options.order);
  return params.toString();
}

export async function listRuns(options: RunListOptions = {}): Promise<RunListResponse> {
  return fetchApi<RunListResponse>(`/experiments/runs?${runListQuery(options)}`);
}

/** One stored run's listing row. */
export async function getRun(jobId: string): Promise<RunSummary> {
  return fetchApi<RunSummary>(`/experiments/runs/${encodeURIComponent(jobId)}`);
}

/** Longest run name the server stores. */
export const MAX_RUN_NAME = 80;

/** Give a run a name; an empty name clears it. Resolves the stored name. */
export async function renameRun(jobId: string, name: string): Promise<string | null> {
  const response = await fetchApi<{ job_id: string; name: string | null }>(
    `/experiments/runs/${encodeURIComponent(jobId)}/name`,
    { method: 'PUT', body: JSON.stringify({ name }) },
  );
  return response.name;
}

export interface RunConfigResponse {
  job_id: string;
  data_file_id: string | null;
  data_file_name: string | null;
  /** Whether the server still holds the run's data file. */
  data_file_available: boolean;
  /** The submitted workflow configuration; null for a run saved before it was stored. */
  config: Record<string, unknown> | null;
  /** The builder's state at submission; null when the run did not carry one. */
  builder_state: Record<string, unknown> | null;
}

export async function getRunConfig(jobId: string): Promise<RunConfigResponse> {
  return fetchApi<RunConfigResponse>(`/experiments/runs/${encodeURIComponent(jobId)}/config`);
}

export interface RunMetricSide {
  value: number | null;
  split: 'test' | 'cv' | null;
  model: string | null;
  scope: 'model' | 'mean_of_groups' | null;
}

export interface RunMetricComparison {
  metric: string;
  minimize: boolean;
  a: RunMetricSide;
  b: RunMetricSide;
  /** Set only when both runs scored the metric on the same kind of rows. */
  better: 'a' | 'b' | 'tie' | null;
  not_ranked_reason: 'missing' | 'different_rows' | null;
}

export interface RunComparison {
  a: RunSummary;
  b: RunSummary;
  metrics: RunMetricComparison[];
  /** Set-up fields that differ between the two runs. */
  differences: string[];
}

export async function compareRuns(a: string, b: string): Promise<RunComparison> {
  const params = new URLSearchParams({ a, b });
  return fetchApi<RunComparison>(`/experiments/compare?${params.toString()}`);
}
