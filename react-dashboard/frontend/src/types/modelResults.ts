/**
 * Model Results Types
 * TypeScript types matching py-tidymodels extract_outputs() format
 */

// ============================================
// Output DataFrame Types (Observation-level)
// ============================================

export interface OutputRow {
  // Time index
  date?: string | Date;

  // Core values
  actuals: number;
  fitted: number;
  forecast?: number;  // Combined actuals + fitted
  residuals: number;

  // Model identification
  model_id: string;
  model: string;
  wflow_id: string;

  // Grouping
  group?: string;
  model_group_name?: string;

  // Split indicator
  split: 'train' | 'test' | 'forecast' | 'resample';

  // Optional fields
  conf_lo?: number;  // Conformal lower bound (== lower == library .pred_lower)
  conf_hi?: number;  // Conformal upper bound (== upper == library .pred_upper)

  // R1 conformal-interval fields. Present only on conformal prediction rows
  // (see `WorkflowResult.conformalPredictions`); the backend normalises the
  // library `.pred*` columns onto these keys. Never fabricated.
  alpha?: number;       // Interval level the row was produced at (1 - nominal coverage)
  actual?: number;      // Recovered ground truth aligned to the interval
  prediction?: number;  // Point prediction the interval is centred on
  lower?: number;       // Alias of conf_lo
  upper?: number;       // Alias of conf_hi

  // Additional columns (dynamic)
  [key: string]: unknown;
}

// ============================================
// Coefficients DataFrame Types (Parameter-level)
// ============================================

export interface CoefficientRow {
  // Variable identification
  variable: string;

  // Coefficient values
  coefficient: number;
  estimate?: number;  // Alias for coefficient

  // Statistical inference
  // p_value/vif arrive as JSON `null` (not just absent) for engines with no
  // frequentist significance stats (rand_forest, prophet_reg, hybrid_*, etc.)
  // — the backend sanitizes their np.nan output to null before persisting.
  std_error?: number;
  p_value?: number | null;
  t_stat?: number;
  z_stat?: number;

  // Multicollinearity
  vif?: number | null;

  // R11 expected coefficient signs. null when the variable had no declaration.
  expected_sign?: -1 | 0 | 1 | null;
  sign_consistent?: boolean | null;

  // Confidence intervals
  conf_low?: number;
  conf_high?: number;

  // Model identification
  model_id: string;
  model: string;
  wflow_id: string;
  group?: string;

  // Additional columns
  [key: string]: unknown;
}

// ============================================
// Stats DataFrame Types (Model-level)
// ============================================

export interface StatRow {
  // Metric information
  metric: string;
  value: number | string;

  // CV-summary / rank rows store the metric here (mean across n folds) instead
  // of `value`, with value/split null. Carried through so the dashboard can
  // display these results' metrics.
  mean?: number;
  std?: number;
  n?: number;

  // Split (for train/test/cv metrics)
  split?: 'train' | 'test' | 'cv' | 'resample';

  // Model identification
  model_id: string;
  model: string;
  wflow_id: string;
  group?: string;

  // Additional columns
  [key: string]: unknown;
}

// ============================================
// Aggregated Model Statistics
// ============================================

export type ScoreProvenance = 'holdout' | 'recomputed_holdout' | 'cv_mean' | 'missing';

export interface ModelStats {
  // Identification
  model_id: string;
  model: string;
  wflow_id: string;
  group?: string;
  model_type?: string;
  engine?: string;
  formula?: string;

  // Error metrics (train)
  train_rmse?: number;
  train_mae?: number;
  train_mape?: number;
  train_smape?: number;
  train_rsq?: number;
  train_mda?: number;

  // Error metrics (test). Null means missing, never a fabricated 0.
  // Provenance says whether the number is a holdout, a recomputed holdout, or a CV mean.
  test_rmse?: number | null;
  test_mae?: number | null;
  test_mape?: number | null;
  test_smape?: number | null;
  test_rsq?: number | null;
  test_mda?: number | null;
  test_rmse_provenance?: ScoreProvenance;
  test_mae_provenance?: ScoreProvenance;
  test_mape_provenance?: ScoreProvenance;
  test_smape_provenance?: ScoreProvenance;
  test_rsq_provenance?: ScoreProvenance;
  test_mda_provenance?: ScoreProvenance;

  // CV metrics
  cv_rmse?: number;
  cv_mae?: number;
  cv_mape?: number;
  cv_smape?: number;
  cv_rsq?: number;
  cv_mda?: number;

  // Diagnostics
  durbin_watson?: number;
  ljung_box_pvalue?: number;
  jarque_bera_pvalue?: number;
  shapiro_wilk_p?: number;
  breusch_pagan_p?: number;
  white_pvalue?: number;

  // Coefficient stats
  max_p_value?: number;
  min_p_value?: number;
  mean_p_value?: number;
  max_vif?: number;
  mean_vif?: number;
  num_significant_coefs?: number;

  // Model fit
  aic?: number;
  bic?: number;
  log_likelihood?: number;
  f_statistic?: number;
  f_pvalue?: number;
  adj_rsq?: number;
  rse?: number;

  // Sample sizes
  n_obs_train?: number;
  n_obs_test?: number;
  n_params?: number;

  // Parameters JSON
  parameters?: string;
}

// ============================================
// Interval Calibration (R1) — REAL yardstick metrics on real intervals
// ============================================

/**
 * One interval-calibration record emitted by `WorkflowExecutor.execute()` in the
 * top-level `calibration` block. Present (non-null block) ONLY when a run computes
 * conformal prediction intervals AND truth could be aligned. Every field is a REAL
 * yardstick metric computed on the run's real intervals + real truth — `coverage`
 * from `py_yardstick.interval_coverage`, `interval_width` from `interval_width`,
 * and `winkler_score` from `winkler_score(alpha=alpha)`. NEVER fabricated; when no
 * intervals run the whole `calibration` block is null and consumers gate on that.
 */
export interface CalibrationRecord {
  /** Full model id, e.g. "lr | linear_reg". */
  model_id: string;
  wflow_id?: string | null;
  /** Interval level (1 - nominal_coverage). */
  alpha: number;
  /** Target coverage == 1 - alpha; the reliability-diagram diagonal. */
  nominal_coverage: number;
  /** Empirical coverage in [0,1] from interval_coverage; null when not computed. */
  coverage: number | null;
  /** Mean interval width (>= 0) from interval_width. */
  interval_width?: number | null;
  /** Winkler interval score from winkler_score(alpha=alpha). */
  winkler_score?: number | null;
  /** Valid rows the metrics were computed over. */
  n: number;
}

/**
 * One per-observation conformal prediction row from the top-level
 * `conformal_predictions` block (present under the same condition as
 * `calibration`). Carries the normalised interval columns the backend mirrors
 * from the library `.pred*` columns. `actual` is recovered truth (omitted when no
 * truth could be aligned). Never fabricated.
 */
export interface ConformalPredictionRow {
  model_id: string;
  wflow_id?: string | null;
  alpha: number;
  /** Lower interval bound (== conf_lo == library .pred_lower). */
  conf_lo?: number;
  lower?: number;
  /** Upper interval bound (== conf_hi == library .pred_upper). */
  conf_hi?: number;
  upper?: number;
  prediction?: number;
  actual?: number;
  date?: string | Date;
  group?: string;
  [key: string]: unknown;
}

// ============================================
// Cross-Validation Results
// ============================================

export interface CVResult {
  model_id: string;
  model: string;
  wflow_id: string;
  group?: string;
  fold: number;
  metric: string;
  estimate: number;
}

// ============================================
// Leaderboard (I9) — server-ranked rows + per-fold CV sparklines
// ============================================

/**
 * A ranked leaderboard row returned by `GET /api/results/{job_id}/leaderboard`.
 *
 * HONESTY HOLD (I9): `cvTrajectory` is populated ONLY from genuine per-fold CV
 * values persisted by the backend. When no fold-level series exists for a row,
 * `cvTrajectory` is `null` and `cvTrajectoryStatus` is `'pending'` — the value
 * is NEVER averaged, interpolated, or otherwise fabricated.
 */
export interface LeaderboardRowDTO {
  /** 1-based rank on the primary metric; null for rows lacking a real value. */
  rank: number | null;
  model_id: string;
  model: string;
  wflow_id: string;
  group?: string | null;
  engine?: string | null;
  /** The primary-metric value used for ranking (null when unavailable). */
  primaryValue: number | null;
  test_rmse?: number | null;
  test_mae?: number | null;
  test_mape?: number | null;
  test_smape?: number | null;
  test_rsq?: number | null;
  cv_rmse?: number | null;
  cv_rsq?: number | null;
  aic?: number | null;
  bic?: number | null;
  /** Genuine per-fold CV series, or null when no real fold data exists. */
  cvTrajectory: number[] | null;
  /** Base metric the trajectory represents (e.g. 'rmse'); null when pending. */
  cvTrajectoryMetric?: string | null;
  /** 'per_fold' when cvTrajectory is real fold-level data; 'pending' otherwise. */
  cvTrajectoryStatus: 'per_fold' | 'pending';
  /**
   * Every stored per-fold metric of the row (metric name to its points in fold
   * order), for the same configuration as `cvTrajectory`. Null or absent when
   * the row has no fold-level data.
   */
  cvFolds?: Record<string, CvFoldPointDTO[]> | null;
}

/** One fold's value of one metric, as the run stored it. */
export interface CvFoldPointDTO {
  /** Fold label as stored (e.g. "Fold01"); null when the run stored none. */
  fold: string | null;
  value: number;
  /** Rows the fold was scored on, when the run recorded them. */
  n?: number | null;
  /** First and last date of those rows, when the fold is one block of time. */
  start?: string | null;
  end?: string | null;
}

/** Full leaderboard payload: the primary metric used plus the ranked rows. */
export interface LeaderboardResponse {
  primary_metric: string;
  rows: LeaderboardRowDTO[];
}

// ============================================
// Combined Results (extract_outputs return)
// ============================================

export interface ExtractOutputsResult {
  outputs: OutputRow[];
  coefficients: CoefficientRow[];
  stats: StatRow[];
}

// ============================================
// Workflow Results (Full execution result)
// ============================================

export interface WorkflowResult {
  id: string;
  name: string;
  timestamp: Date;

  // Backend job reference. Present only when this result is backed by a live
  // backend job (fresh run or hydrated from history). Absent for results loaded
  // from a JSON export via `importResultFromJSON` — see `isImported`.
  jobId?: string;

  // BR1: true when this result was loaded from a JSON export and has NO backend
  // job. Server-dependent features (SHAP, PDP, interactions, What-If, HTML/PDF
  // export) round-trip by job_id and therefore cannot run for imported results;
  // consumers gate those features on `serverBacked(result)` (see resultsStore)
  // and show an explicit "not available for imported results" message rather
  // than firing requests that 404.
  isImported?: boolean;

  // Set only by a run executed after the provenance contract. Hydrated and
  // imported results stay readable but must not enter rankings until rerun.
  rankingContract?: 'provenance-v1';

  // The run's primary metric (for example 'rmse'), when the dashboard knows
  // it. Model Comparison ranks on it; without it the rank uses RMSE.
  primaryMetric?: string;

  // Raw extract_outputs data
  outputs: OutputRow[];
  coefficients: CoefficientRow[];
  stats: StatRow[];

  // Optional CV results
  cvResults?: CVResult[];

  // R1: REAL interval-calibration metrics (yardstick coverage / interval_width /
  // winkler per model+alpha). Present (non-null) ONLY when the run computed
  // conformal prediction intervals with an alignable truth column — null
  // otherwise. The calibration chart gates on presence; never fabricated. Most
  // callers read calibration via the `/api/results/{job}/calibration` endpoint
  // (see useIntervalCalibration); this optional field types the same data when
  // it travels inline on the result payload.
  calibration?: CalibrationRecord[] | null;

  // R1: per-observation conformal prediction rows (normalised conf_lo/conf_hi/
  // prediction/actual/alpha). Present under the same condition as `calibration`;
  // null when no intervals ran.
  conformalPredictions?: ConformalPredictionRow[] | null;

  // Aggregated for quick access
  modelStats: ModelStats[];

  // Metadata
  config: {
    cvFolds: number;
    tuningMethod: string;
    metrics: string[];
    /** Variable shortlist that produced the run's formulas, when known. */
    shortlistId?: string;
    shortlistLabel?: string;
  };

  // Group columns detected from nested/grouped results
  groupColumns?: string[];

  // R-X03: recipe selection rollup from the job payload.
  // Shape: { wflow_id: { stepKey: columns[] } } or nested
  // { wflow_id: { group: { stepKey: columns[] } } }.
  selectedFeatures?: Record<string, Record<string, string[] | Record<string, string[]>>>;

  // Per-workflow errors (recipe creation failures, fit failures)
  workflowErrors?: Array<{ wflow_id: string; error: string; kind?: 'warning' | 'error' | string }>;

  /** Vintage snapshot used for this run. Absent when the run had no as-of date. */
  asOf?: {
    vintageColumn: string;
    asOfDate: string;
    selection: 'latest' | 'exact';
  };

  // Filter options (pre-computed)
  filterOptions: {
    workflows: string[];
    groups: string[];
    models: string[];
    modelTypes: string[];
    modelGroups: string[];
    splits: string[];
    years?: number[];
    months?: number[];
  };
}

// ============================================
// Filter State
// ============================================

export type VariableFilterMode = 'ANY' | 'ALL' | 'EXACT';

export interface ModelFilters {
  workflows: string[];
  groups: string[];
  models: string[];
  modelTypes: string[];
  modelGroups: string[];
  splits: string[];
  years: number[];
  months: number[];

  // Variable filters
  selectedVariables: string[];
  excludeVariables: string[];
  variableFilterMode: VariableFilterMode;
  includeContains: string;
  excludeContains: string;
}

// ============================================
// Best N by Metric
// ============================================

export type MetricSplit = 'test' | 'train' | 'cv';

export interface BestNConfig {
  n: number;
  metric: string;
  enabled: boolean;
  /** Which split to select metrics from (default: 'test') */
  split: MetricSplit;
}

// ============================================
// Metric Slicer Range
// ============================================

export interface MetricSlicerRange {
  metric: string;
  min: number;
  max: number;
  currentMin: number;
  currentMax: number;
}

// ============================================
// Ranking Configuration
// ============================================

export interface RankingWeights {
  test_smape: number;
  test_rsq: number;
  durbin_watson: number;
  max_p_value: number;
}

export interface RankedModel extends ModelStats {
  /** 1-based rank on `rank_score`; 0 when the model has none of the ranking metrics. */
  rank: number;
  /**
   * The value the model was ranked on: the mean of its normalised ranks
   * (0 best .. 1 worst) on RMSE, MAE and MAPE. NaN when it has none of them.
   */
  rank_score: number;
  /** What the rank was computed on: `composite_test`, `composite_cv` or `composite_train`. */
  rank_metric?: string;
  /** The fields the score averages, for example `test_rmse`, `test_mae` (a missing MAPE is left out). */
  rank_metrics_used?: string[];
}

// ============================================
// View Types
// ============================================

export type ComparisonView =
  | 'time_series'      // Multi-model time series overlay
  | 'residuals'        // Residuals time series
  | 'summary_stats'    // Summary statistics table
  | 'metrics_by_agg'   // Metrics by aggregation
  | 'model_selection'  // Model selection table
  | 'model_analysis'   // Single model analysis
  | 'model_ranking'    // Weighted ranking
  | 'quick_compare'    // Side-by-side comparison
  | 'variables';       // Variable summary

export type ModelAnalysisView =
  | 'actual_vs_fitted'
  | 'resid_vs_fitted'
  | 'acf_pacf'
  | 'residual_diag'
  | 'scatterplot'
  | 'partial_resid'
  | 'shap_summary'
  | 'shap_temporal';

// ============================================
// Aggregation Types
// ============================================

export type AggregationLevel =
  | 'split'
  | 'year'
  | 'quarter'
  | 'month'
  | 'week'
  | 'season'
  | 'month_name';

// ============================================
// Utility Functions Types
// ============================================

export interface DateHierarchy {
  date: Date;
  year: number;
  quarter: number;
  month: number;
  week: number;
  season: 'Winter' | 'Spring' | 'Summer' | 'Fall';
  monthName: string;
}

// ============================================
// Backtest Configuration & Results
// ============================================

export interface BacktestConfig {
  n_vintages: number;
  horizon: number;
  gap: number;
  metric: string;
}

export interface BacktestResults {
  backtest_id: string;
  status: 'running' | 'complete' | 'error';
  accuracy_over_time?: Record<string, number[]>;
  horizon_comparison?: Record<string, number[]>;
  vintage_drift?: Record<string, number[]>;
  revision_impact?: Record<string, number[]>;
  metrics?: Record<string, number>;
}

// ============================================
// Stacks Configuration & Results
// ============================================

export interface StacksConfig {
  method: 'elastic_net' | 'non_negative';
  penalty: number;
  mixture: number;
}

export interface StackMember {
  model_id: string;
  weight: number;
  active: boolean;
}

export interface StacksResults {
  stacks_id: string;
  member_weights: StackMember[];
  blend_metrics: Record<string, number>;
  plot_json?: unknown;
}

// ============================================
// Reconciliation Configuration & Results
// ============================================

export type ReconcileMethod = 'BottomUp' | 'TopDown' | 'MinTrace_ols' | 'MinTrace_wls' | 'OptimalCombination';

export interface ReconcileConfig {
  method: ReconcileMethod;
  group_columns: string[];
  hierarchy_type: 'auto' | 'manual';
}

export interface ReconcileResults {
  reconcile_id: string;
  status: 'running' | 'complete' | 'error';
  pre_coherence?: boolean;
  post_coherence?: boolean;
  method_used?: string;
  reconciled_forecasts?: Record<string, unknown>[];
  comparison?: ReconcileMethodComparison[];
}

export interface ReconcileMethodComparison {
  method: string;
  coherence: boolean;
  rmse: number;
}

// ============================================
// Story Configuration & Results
// ============================================

export interface StoryConfig {
  target_audience: 'executive' | 'analyst' | 'technical';
  include_shap: boolean;
  include_pdp: boolean;
  enhance_with_llm: boolean;
}

export interface StoryNarrative {
  story_id: string;
  status: 'running' | 'complete' | 'error';
  executive_summary?: string;
  key_findings?: string[];
  feature_importance?: Array<{ feature: string; importance: number; direction: string }>;
  causal_disclaimer?: string;
}
