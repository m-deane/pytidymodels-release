/**
 * Per-model diagnostics on a stored fit (`/api/diagnostics/*`) and ensembles
 * built from one job's fits (`/api/stacks/ensemble`).
 *
 * Every response is computed server-side by the library (py_parsnip
 * influence_outliers, py_yardstick.curves, py_interpret.extract_rules,
 * py_stacks SimpleEnsemble / blend_predictions / NestedEnsemble).
 */
import { fetchApi } from './client';

export interface DiagnosticsTarget {
  workflow_id: string;
  model_id?: string | null;
  group_val?: string | null;
}

export type Row = Record<string, number | string | boolean | null>;

/**
 * Set when the requested group has no fit of its own and the response comes
 * from the pooled fit (one model fitted on every group). `pooled_scope` is
 * 'group' when the rows are that group's own, 'all_groups' when the fit does
 * not record which group each row belongs to.
 */
export interface PooledDiagnosticsFields {
  pooled?: boolean;
  pooled_scope?: 'group' | 'all_groups' | null;
}

export interface DiagnosticsCapabilities extends PooledDiagnosticsFields {
  model_id: string;
  model_type: string | null;
  engine: string | null;
  mode: string | null;
  has_influence: boolean;
  supports_rules: boolean;
  n_trees: number;
  splits: string[];
}

export interface InfluenceRequest extends DiagnosticsTarget {
  cooks_threshold?: number | string | null;
  resid_threshold?: number | null;
  leverage_threshold?: number | string | null;
}

export interface InfluenceResponse extends PooledDiagnosticsFields {
  model_id: string;
  n: number;
  n_flagged: number;
  thresholds: Record<string, number | string | null>;
  points: Row[];
  flagged: Row[];
}

export type CurveName = 'rec' | 'rroc' | 'halfnormal' | 'gain' | 'lift' | 'ecdf' | 'pr';

export interface CurvesRequest extends DiagnosticsTarget {
  split?: 'train' | 'test' | 'all';
  rec_error?: 'absolute' | 'squared';
  n_sim?: number;
  seed?: number | null;
}

export interface CurveData {
  points: Row[];
  attrs: Record<string, number | string | boolean | null>;
}

export interface CurvesResponse extends PooledDiagnosticsFields {
  model_id: string;
  split: string;
  n: number;
  mode: 'regression' | 'binary';
  curves: Partial<Record<CurveName, CurveData>>;
  errors: Record<string, string>;
  trend_score?: Row[];
  auprc?: number | null;
}

export interface RulesRequest extends DiagnosticsTarget {
  tree?: number;
  max_rules?: number;
}

export interface RulesResponse {
  /** True when the rules are a pooled fit's, the same for every group. */
  pooled?: boolean;
  model_id: string;
  model_type: string | null;
  engine: string | null;
  tree: number;
  n_trees: number;
  n_rules: number;
  rules: Row[];
  active_predictors_tree: string[];
  active_predictors: string[];
}

export type EnsembleKind = 'simple' | 'stack' | 'nested';

export interface EnsembleRequest {
  workflow_id: string;
  model_ids: string[];
  kind: EnsembleKind;
  type?: 'mean' | 'median';
  weights?: Record<string, number> | null;
  alpha?: number;
  meta_learner?: string;
  penalty?: number;
  mixture?: number;
  non_negative?: boolean;
  v?: number;
  nested_type?: 'average' | 'weighted';
  metric?: string;
}

export interface EnsembleMetrics {
  rmse: number | null;
  mae: number | null;
  r_squared: number | null;
  n: number;
}

export interface EnsembleResponse {
  kind: EnsembleKind;
  eval_split: string;
  outcome?: string;
  member_metrics?: Array<EnsembleMetrics & { model: string }>;
  ensemble_metrics?: EnsembleMetrics;
  weights?: Row[];
  accuracy?: Row[];
  interval?: { alpha: number; coverage: number; mean_width: number };
  predictions?: Row[];
  meta_learner?: string;
  nested_type?: string;
  /**
   * Stacks: how the out-of-fold member predictions the weights were learned on
   * were made. 'expanding_window' (a run with a time-series member) refits
   * each member on the rows before each block of time it predicts; 'vfold'
   * refits on shuffled folds.
   */
  out_of_fold?: {
    scheme: 'expanding_window' | 'vfold';
    v: number;
    n_rows: number;
    n_train: number;
  };
  /** Nested ensembles: which test rows chose the weights and which were scored. */
  selection?: {
    /** 'earlier_half' when members were ranked per group; null when no rows chose the weights. */
    ranked_on: 'earlier_half' | null;
    n_ranking_rows: number;
    n_scored_rows: number;
  };
  warnings: string[];
}

/** How a run was fitted, and whether its per-group fits were saved. */
export interface EnsembleRunMode {
  /** null when the run does not record its fit mode. */
  fit_mode: 'nested' | 'global' | 'standard' | null;
  per_group_fits: boolean;
}

function post<T>(path: string, body: unknown): Promise<T> {
  return fetchApi(path, { method: 'POST', body: JSON.stringify(body) });
}

export const getDiagnosticsCapabilities = (req: DiagnosticsTarget) =>
  post<DiagnosticsCapabilities>('/diagnostics/capabilities', req);
export const getInfluence = (req: InfluenceRequest) =>
  post<InfluenceResponse>('/diagnostics/influence', req);
export const getCurves = (req: CurvesRequest) => post<CurvesResponse>('/diagnostics/curves', req);
export const getRules = (req: RulesRequest) => post<RulesResponse>('/diagnostics/rules', req);
export const buildEnsemble = (req: EnsembleRequest) =>
  post<EnsembleResponse>('/stacks/ensemble', req);
export const getEnsembleRunMode = (workflowId: string) =>
  fetchApi<EnsembleRunMode>(`/stacks/ensemble/run-mode/${encodeURIComponent(workflowId)}`);

/** Parse a threshold input: blank → null (rule off), "4/n"-style → string, else number. */
export function parseThreshold(text: string): number | string | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const asNumber = Number(trimmed);
  return Number.isFinite(asNumber) ? asNumber : trimmed;
}

/** Numeric column from rows; non-numbers become null so x/y stay aligned (Plotly gaps). */
export function column(rows: Row[], key: string): Array<number | null> {
  return rows.map((r) => {
    const v = r[key];
    return typeof v === 'number' ? v : null;
  });
}
