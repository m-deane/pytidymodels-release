/**
 * Feature Selection API client.
 *
 * Mirrors the frozen contract in .claude_plans/feature_selection_page_contract.md.
 * Routes live under /api/feature-selection (see backend api/routes/feature_selection.py).
 */

import { API_BASE_URL, apiFetch, errorFromResponse, fetchApi } from './client';

// ============================================
// Types
// ============================================

/**
 * Plain kinds, plus the object kinds the server builds from a fixed allowlist:
 * `estimator`, `cv` (a splitter), `step` (one nested selection step) and
 * `steps` (a list of them).
 */
export type ParamKind =
  | 'int'
  | 'float'
  | 'bool'
  | 'str'
  | 'list'
  | 'other'
  | 'estimator'
  | 'cv'
  | 'step'
  | 'steps';

/** One numeric setting of an allowlisted estimator or splitter. */
export interface ObjectSetting {
  name: string;
  kind: 'int' | 'float';
  default: number | null;
  minimum: number | null;
  /** True when `minimum` itself is not allowed. */
  exclusive_minimum: boolean;
  maximum: number | null;
  /** True when an empty value (None) is allowed. */
  nullable: boolean;
  description: string;
}

/** One allowlisted entry of an object parameter. For `step` kinds `id` is a step name. */
export interface ObjectOption {
  id: string;
  label: string;
  params: ObjectSetting[];
}

/** Wire value of an `estimator` parameter. */
export interface EstimatorValue {
  estimator: string;
  params: Record<string, number | null>;
}

/** Wire value of a `cv` parameter. */
export interface SplitterValue {
  splitter: string;
  params: Record<string, number | null>;
}

/** Wire value of a `step` parameter; a `steps` parameter is a list of these. */
export interface NestedStepValue {
  step: string;
  params: Record<string, unknown>;
}

export interface ParamInfo {
  name: string;
  kind: ParamKind;
  default: unknown | null;
  required: boolean;
  /** One line from the step's docstring, when it documents the parameter. */
  description?: string | null;
  /** Allowed values of a string parameter, when the step states them. */
  choices?: string[] | null;
  /** Object kinds only: the allowlisted entries the value may name. */
  options?: ObjectOption[] | null;
}

export interface StepInfo {
  step: string;
  group: string;
  role: string;
  needs_outcome: boolean;
  allowlist: boolean;
  runnable: boolean;
  not_runnable_reason: string | null;
  /** True when the only thing the step lacks is a group column under Column roles. */
  runnable_with_group_column?: boolean;
  params: ParamInfo[];
  heavy: boolean;
}

export type ColumnRole = 'numeric' | 'categorical' | 'datetime' | 'other';

export interface Histogram {
  edges: number[];
  counts: number[];
}

export interface ColumnEda {
  name: string;
  dtype: string;
  role: ColumnRole;
  n_missing: number;
  pct_missing: number;
  n_unique: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  skew: number | null;
  histogram: Histogram | null;
}

export interface CorrelationMatrix {
  columns: string[];
  matrix: (number | null)[][];
}

export interface VifRow {
  name: string;
  vif: number | null;
}

export interface EdaResponse {
  rows: number;
  columns: ColumnEda[];
  correlation: CorrelationMatrix | null;
  vif: VifRow[] | null;
  warnings: string[];
  /** Number of groups in the group column, when one was given. */
  n_groups?: number | null;
}

export interface MethodRequest {
  step: string;
  params: Record<string, unknown>;
}

export interface RunFeatureSelectionRequest {
  file_id: string;
  outcome: string;
  methods: MethodRequest[];
  date_column: string | null;
  group_column: string | null;
  /** Worker processes at once: 1 sequential, -1 all cores, -2 all but one, N workers (server caps it). */
  n_jobs?: number;
  /** Leave-one-block-out folds (2-10) for the stability table; omitted means off. */
  stability_folds?: number;
  /** Client-chosen id (8-64 letters, digits, - or _) used to cancel this run. */
  run_id?: string;
  /** Run every method on each group's own rows (needs group_column). */
  per_group?: boolean;
  /** Per-group only: groups with fewer usable rows are skipped (default 30). */
  min_group_rows?: number;
  /** Per-group only: the groups to run; null or omitted runs every group. */
  groups?: string[] | null;
}

/** `cancelled`: the run was cancelled before the method finished. */
export type MethodStatus = 'ok' | 'error' | 'skipped' | 'cancelled';

/**
 * `higher`: a larger value speaks for the column. `lower`: a smaller one does
 * (p-values, ranks). `magnitude`: signed, the size matters and not the sign.
 */
export type ScoreDirection = 'higher' | 'lower' | 'magnitude';

export interface ScoreTableRow {
  variable: string;
  score: number | null;
  rank: number | null;
  selected: boolean;
  [extra: string]: string | number | boolean | null;
}

export interface MethodResult {
  step: string;
  status: MethodStatus;
  error: string | null;
  kept: string[];
  dropped: string[];
  scores: Record<string, number | null>;
  /** What `scores` measures, as the step names it. */
  score_label: string | null;
  /** How to read a score; null or absent when the step does not order columns by it. */
  score_direction?: ScoreDirection | null;
  /** One sentence for a method with no per-column score; null when it has scores. */
  score_note?: string | null;
  /** Filter steps' tidy scores_ table (variable, score, rank, selected); absent for other steps. */
  score_table?: ScoreTableRow[] | null;
  elapsed_seconds: number;
  warnings: string[];
  code: string;
  /** True when the step fell back to keeping every column; it casts no consensus vote. */
  kept_all_fallback?: boolean;
}

export interface ConsensusRow {
  column: string;
  n_kept: number;
  n_methods: number;
  kept_by: string[];
}

/** Share of stability folds in which one method kept one candidate column. */
export interface StabilityRow {
  step: string;
  column: string;
  /** Folds that finished ok for this method. */
  n_folds: number;
  /** Folds in which the method kept the column. */
  n_selected: number;
  /** n_selected / n_folds; null when no fold finished ok. */
  frequency: number | null;
}

export interface RunFeatureSelectionResponse {
  file_id: string;
  outcome: string;
  n_rows_used: number;
  candidate_columns: string[];
  results: MethodResult[];
  consensus: ConsensusRow[];
  /** Present when the run asked for stability folds. */
  stability?: StabilityRow[] | null;
  /** True when the run was cancelled; unfinished methods have status "cancelled". */
  cancelled?: boolean;
  /** True when the run reached the server's FEATURE_SELECTION_MAX_RUN_SECONDS; its warnings say so. */
  timed_out?: boolean;
  warnings: string[];
}

/** A requested group a per-group run did not run, with its usable rows. */
export interface SkippedGroup {
  group: string;
  n_rows: number;
  reason: string;
}

/** One group's own run: its methods, consensus and (when asked) stability. */
export interface GroupResult {
  group: string;
  n_rows_used: number;
  results: MethodResult[];
  consensus: ConsensusRow[];
  stability?: StabilityRow[] | null;
  /** Why stability is missing for this group when folds were asked for. */
  stability_note?: string | null;
  /** Ok methods of this group that made a selection (they vote). */
  n_voting_methods?: number;
  /** Methods that must keep a feature for it to count as kept in this group. */
  min_votes?: number;
}

/**
 * In how many groups each column is kept. A column is kept in a group when at
 * least that group's `min_votes` voting methods kept it (a majority of them
 * unless the request set `group_min_votes`); `n_groups` counts the groups
 * with at least one voting method.
 */
export interface CrossGroupRow {
  column: string;
  n_groups_kept: number;
  n_groups: number;
  kept_in: string[];
}

export interface PerGroupRunResponse {
  file_id: string;
  outcome: string;
  per_group: true;
  group_column: string;
  min_group_rows: number;
  /** Rows used across the groups run. */
  n_rows_used: number;
  candidate_columns: string[];
  groups_run: string[];
  groups_skipped: SkippedGroup[];
  groups: GroupResult[];
  /** The request's group_min_votes; null or absent = a majority of each group's voting methods. */
  group_min_votes?: number | null;
  cross_group_consensus: CrossGroupRow[];
  cancelled?: boolean;
  timed_out?: boolean;
  warnings: string[];
}

/** What POST /run returns: the pooled response, or the per-group one when per_group was sent. */
export type FeatureSelectionRunResult = RunFeatureSelectionResponse | PerGroupRunResponse;

export function isPerGroupResult(
  result: FeatureSelectionRunResult | null | undefined,
): result is PerGroupRunResponse {
  return !!result && (result as PerGroupRunResponse).per_group === true;
}

export interface GroupCount {
  group: string;
  /** Rows a run would use in this group (rows with a date, when one is set, and an outcome). */
  n_rows: number;
}

export interface GroupsResponse {
  group_column: string;
  groups: GroupCount[];
  n_missing_group: number;
  /** FEATURE_SELECTION_MAX_PER_GROUP_TASKS; null when the server sets no limit. */
  max_tasks?: number | null;
}

export interface UploadResult {
  file_id: string;
  filename?: string;
  rows?: number;
  /** False when the upload is session-only (not listed in the saved datasets). */
  saved?: boolean;
}

// ============================================
// API functions
// ============================================

export async function getFeatureSelectionSteps(): Promise<StepInfo[]> {
  return fetchApi<StepInfo[]>('/feature-selection/steps');
}

/** Profile every row of a dataset (column summary, correlation, VIF). */
export async function getFeatureSelectionEda(
  fileId: string,
  options: { groupColumn?: string | null; outcome?: string | null; dateColumn?: string | null } = {},
): Promise<EdaResponse> {
  const params = new URLSearchParams();
  if (options.groupColumn) params.set('group_column', options.groupColumn);
  if (options.outcome) params.set('outcome', options.outcome);
  if (options.dateColumn) params.set('date_column', options.dateColumn);
  const query = params.toString();
  return fetchApi<EdaResponse>(
    `/feature-selection/eda/${encodeURIComponent(fileId)}${query ? `?${query}` : ''}`,
  );
}

export async function runFeatureSelection(
  request: RunFeatureSelectionRequest,
): Promise<FeatureSelectionRunResult> {
  return fetchApi<FeatureSelectionRunResult>('/feature-selection/run', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

/** Groups of a column with the rows a run would use in each (per-group picker). */
export async function getFeatureSelectionGroups(
  fileId: string,
  options: { groupColumn: string; outcome?: string | null; dateColumn?: string | null },
): Promise<GroupsResponse> {
  const params = new URLSearchParams();
  params.set('group_column', options.groupColumn);
  if (options.outcome) params.set('outcome', options.outcome);
  if (options.dateColumn) params.set('date_column', options.dateColumn);
  return fetchApi<GroupsResponse>(
    `/feature-selection/groups/${encodeURIComponent(fileId)}?${params.toString()}`,
  );
}

/** Cancel a run in flight by the id it was started with. The run's own request returns what finished. */
export async function cancelFeatureSelectionRun(runId: string): Promise<void> {
  await fetchApi<unknown>(`/feature-selection/run/${encodeURIComponent(runId)}/cancel`, {
    method: 'POST',
  });
}

/** One method of a run in flight (one method and group in a per-group run). */
export interface MethodProgress {
  step: string;
  group?: string | null;
  status: 'pending' | 'running' | 'ok' | 'error' | 'cancelled' | 'skipped';
  /** The method's full-data run plus one task per stability fold. */
  tasks_total: number;
  tasks_done: number;
  /** Seconds since the method's first task started (to its end once finished); null before. */
  seconds?: number | null;
}

/** Progress of a run in flight. `methods` is empty while the server is still preparing the run. */
export interface RunStatus {
  run_id: string;
  cancelling: boolean;
  elapsed_seconds: number;
  tasks_total: number;
  tasks_done: number;
  tasks_running: number;
  methods: MethodProgress[];
}

/** Progress of a run in flight by the id it was started with; rejects once the run is over. */
export async function getFeatureSelectionRunStatus(runId: string): Promise<RunStatus> {
  return fetchApi<RunStatus>(`/feature-selection/run/${encodeURIComponent(runId)}/status`);
}

/** Upload one file through the shared /data/upload endpoint and return its file id. */
/**
 * Upload a file for this page. With `save` false (the default here) the server
 * keeps the file usable by its id but does not add it to the saved datasets;
 * the Data tab's own uploads still save as before.
 */
export async function uploadFeatureSelectionFile(
  file: File,
  options: { save?: boolean } = {},
): Promise<UploadResult> {
  const body = new FormData();
  body.append('file', file);
  const save = options.save ?? false;
  const response = await apiFetch(`${API_BASE_URL}/data/upload?save=${save ? 'true' : 'false'}`, {
    method: 'POST',
    body,
  });
  if (!response.ok) {
    throw await errorFromResponse(response, { fallback: 'Upload failed' });
  }
  return (await response.json()) as UploadResult;
}
