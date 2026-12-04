/**
 * What-If Prediction API Client
 * Handles what-if predictions, feature metadata, and sensitivity analysis
 */

import { fetchApi } from './client';

// ============================================
// Types
// ============================================

export interface FeatureInfo {
  name: string;
  type: 'numeric' | 'categorical' | 'datetime';
  /**
   * Whether real training statistics were available for this feature. When
   * false (e.g. an imported/hydrated result with no retained training data),
   * all stat fields are null and the UI must NOT fabricate slider bounds — it
   * renders a free-text numeric input instead. Defaults to true for backwards
   * compatibility with older backends that did not send the flag.
   */
  available?: boolean;
  min?: number | null;
  max?: number | null;
  mean?: number | null;
  std?: number | null;
  percentiles?: { p25: number; p50: number; p75: number } | null;
  categories?: string[] | null;
  distribution?: Record<string, number> | null;
}

export interface FeatureMetadataResponse {
  features: FeatureInfo[];
  outcome: string;
  date_column: string | null;
  model_id: string;
  group_val?: string | null;
  available_groups?: string[];
}

export interface WhatIfPredictRequest {
  workflow_id: string;
  model_id?: string | null;
  /**
   * Group value for nested / grouped (panel) fits. When set, the backend scores
   * against that group's fitted sub-model instead of the default group. Omitted
   * (or null) for standard / global fits. E5 (2026-07-04).
   */
  group_val?: string | null;
  features: Record<string, unknown>;
  baseline_features?: Record<string, unknown> | null;
  include_intervals?: boolean;
  alpha?: number;
  as_of?: {
    vintage_column: string;
    as_of_date: string;
    selection: 'latest' | 'exact';
  };
  date_column?: string;
  group_column?: string;
}

export interface WhatIfPredictResponse {
  prediction: number;
  prediction_lower: number | null;
  prediction_upper: number | null;
  baseline_prediction: number | null;
  delta: number | null;
  /**
   * Set when baseline_features was provided but computing the baseline
   * prediction itself failed (e.g. the raw marginal defaults are a jointly
   * out-of-domain combination for a domain-restricted step/interaction, even
   * though the primary `prediction` above succeeded). null both when no
   * baseline_features was requested AND when the baseline succeeded — check
   * this field, not `delta === null`, to detect the failure case.
   */
  baseline_error?: string | null;
  features_used: Record<string, unknown>;
  model_id: string;
}

export interface SensitivityRequest {
  workflow_id: string;
  model_id?: string | null;
  /**
   * Group value for nested / grouped (panel) fits — passed through to the
   * backend so the sweep is scored against the selected group's sub-model.
   * Omitted (or null) for standard / global fits. E5 (2026-07-04).
   */
  group_val?: string | null;
  /** FEAT-SENS: sweep (legacy) or pfi/pdp/oat/tornado/elasticity */
  method?: 'sweep' | 'pfi' | 'pdp' | 'oat' | 'tornado' | 'elasticity';
  vary_feature?: string | null;
  baseline_features?: Record<string, unknown>;
  n_points?: number;
  include_intervals?: boolean;
  alpha?: number;
  vary_min?: number | null;
  vary_max?: number | null;
  as_of?: {
    vintage_column: string;
    as_of_date: string;
    selection: 'latest' | 'exact';
  };
  date_column?: string;
  group_column?: string;
  /** Named predictors permuted together. Sent only for method 'pfi'. */
  groups?: Record<string, string[]>;
  /** method 'pfi' only: 'original' rolls derived/dummy columns up to source predictors. */
  feature_level?: 'original' | 'derived';
  /** feature_level 'derived' only: sum derived importances per parent column. */
  rollup?: boolean;
}

export interface SensitivityScoreRow {
  feature: string;
  importance?: number | null;
  rank?: number | null;
  importance_std?: number | null;
  direction?: string | null;
  is_group?: boolean;
}

export interface SensitivityResponse {
  feature: string;
  values: number[];
  predictions: number[];
  pred_lower: number[] | null;
  pred_upper: number[] | null;
  model_id: string;
  group_val?: string | null;
  method?: string;
  kind?: 'curve' | 'scores';
  scores?: SensitivityScoreRow[] | null;
  /** PFI feature level that produced the scores. */
  feature_level?: string | null;
}

export interface ImportanceStabilityRequest {
  workflow_id: string;
  model_id?: string | null;
  group_val?: string | null;
  method?: 'pfi' | 'lofo' | 'shap';
  n_repeats?: number;
  max_splits?: number;
  groups?: Record<string, string[]>;
}

export interface ImportanceStabilitySummaryRow {
  variable: string;
  mean: number;
  sd: number;
  cv: number | null;
  mean_rank: number;
  rank_sd: number;
  is_group?: boolean;
}

export interface ImportanceStabilityResponse {
  method: string;
  model_id: string;
  group_val?: string | null;
  summary: ImportanceStabilitySummaryRow[];
  detail: Array<{
    split_id: string;
    variable: string;
    importance: number;
    rank: number;
    window_start?: string | null;
    window_end?: string | null;
  }>;
}

// ============================================
// API Functions
// ============================================

export async function getFeatureMetadata(
  workflowId: string,
  modelId?: string,
  groupVal?: string,
  snapshot?: {
    as_of: { vintage_column: string; as_of_date: string; selection: string };
    date_column?: string;
    group_column?: string;
  },
): Promise<FeatureMetadataResponse> {
  const params = new URLSearchParams();
  if (modelId) params.set('model_id', modelId);
  if (groupVal) params.set('group_val', groupVal);
  if (snapshot) {
    params.set('vintage_column', snapshot.as_of.vintage_column);
    params.set('as_of_date', snapshot.as_of.as_of_date);
    params.set('as_of_selection', snapshot.as_of.selection);
    if (snapshot.date_column) params.set('date_column', snapshot.date_column);
    if (snapshot.group_column) params.set('group_column', snapshot.group_column);
  }
  const qs = params.toString();
  return fetchApi(`/whatif/features/${workflowId}${qs ? `?${qs}` : ''}`);
}

export async function whatIfPredict(
  request: WhatIfPredictRequest
): Promise<WhatIfPredictResponse> {
  return fetchApi('/whatif/predict', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function whatIfSensitivity(
  request: SensitivityRequest
): Promise<SensitivityResponse> {
  return fetchApi('/whatif/sensitivity', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function whatIfImportanceStability(
  request: ImportanceStabilityRequest
): Promise<ImportanceStabilityResponse> {
  return fetchApi('/whatif/importance-stability', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export interface ProfilerRequest {
  workflow_id: string;
  model_ids: string[];
  vary_feature: string;
  group_val?: string | null;
  baseline_features?: Record<string, unknown>;
  vary_min?: number | null;
  vary_max?: number | null;
  n_points?: number;
}

export interface ProfilerCurve {
  model_id: string;
  values: number[];
  predictions: number[];
  error?: string | null;
}

export interface ProfilerResponse {
  feature: string;
  curves: ProfilerCurve[];
}

export async function whatIfProfiler(request: ProfilerRequest): Promise<ProfilerResponse> {
  return fetchApi('/whatif/profiler', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export interface OptimizeDecisionBound {
  low?: number;
  high?: number;
  type?: 'continuous' | 'integer' | 'categorical';
  levels?: Array<string | number>;
}

export interface OptimizeRequest {
  workflow_id: string;
  model_id?: string | null;
  group_val?: string | null;
  baseline: Record<string, unknown>;
  decision_vars: Record<string, OptimizeDecisionBound>;
  objective?: 'maximize' | 'minimize' | 'target';
  target?: number;
  constraints?: Array<Record<string, unknown>>;
  fixed?: Record<string, unknown>;
  method?: string;
  n_starts?: number;
  max_evals?: number;
  seed?: number | null;
  expected_signs?: Record<string, number>;
}

export interface OptimizeHistoryRow {
  eval?: number;
  predicted?: number;
  feasible?: boolean;
  [key: string]: unknown;
}

export interface OptimizeSignRow {
  variable: string;
  baseline: unknown;
  recommended: unknown;
  expected_sign: number;
  direction: number;
  contradicts: boolean;
}

export interface OptimizeResponse {
  best_inputs: Record<string, unknown>;
  /** null on a stacked group result, where per-group values live in by_group. */
  predicted: number | null;
  baseline_predicted: number | null;
  improvement: number | null;
  history: OptimizeHistoryRow[];
  n_evals: number;
  /** The objective criterion is met (a target hit, or the solver succeeded). */
  converged: boolean;
  /** The solver's own success flag. */
  solver_success?: boolean;
  method: string;
  warnings: string[];
  sign_check: OptimizeSignRow[];
  by_group?: Array<Record<string, unknown>> | null;
  model_id?: string | null;
}

export async function optimizeInputs(request: OptimizeRequest): Promise<OptimizeResponse> {
  return fetchApi('/optimize', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}
