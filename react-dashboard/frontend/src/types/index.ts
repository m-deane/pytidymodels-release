/**
 * TypeScript type definitions for py-tidymodels Dashboard API
 */

// ============================================
// Stacks Types
// ============================================

export interface StackConfig {
  blend_type: 'elastic_net' | 'lasso' | 'ridge';
  penalty: number;
  mixture?: number; // For elastic_net
  non_negative: boolean;
}

export interface CandidateConfig {
  results_id: string;
  name?: string;
}

export interface StackCreateRequest {
  candidates: CandidateConfig[];
  config: StackConfig;
}

export interface StackFitRequest {
  stack_id: string;
}

export interface StackPredictRequest {
  stack_id: string;
  data_file_id: string;
}

export interface ModelWeight {
  model_name: string;
  weight: number;
  rank: number;
}

export interface StackWeightsResponse {
  stack_id: string;
  weights: ModelWeight[];
  total_models: number;
  non_zero_models: number;
  /** "ok" | "not_available" | "not_fitted" — present when stacking was not run */
  status?: string;
  message?: string;
}

export interface StackResult {
  stack_id: string;
  status: string;
  message?: string;
  n_candidates?: number;
  blend_metric?: number;
}

export interface StackPredictionsResponse {
  stack_id: string;
  predictions: Array<{
    row: number;
    '.pred': number;
    '.pred_lower'?: number;
    '.pred_upper'?: number;
  }>;
  metrics?: Record<string, number>;
}

// ============================================
// Backtest Types
// ============================================

export interface VintageCVConfig {
  vintage_col: string;
  date_col: string;
  initial: string; // e.g., "2 years"
  assess: string; // e.g., "3 months"
  skip?: string; // e.g., "1 month"
  lag?: string; // e.g., "1 week"
  vintage_selection: 'latest' | 'exact';
  slice_limit?: number;
  /**
   * How each fold fills test predictors with no revision published by the
   * forecast date: 'persistence' (last value known in the fold's training
   * rows), 'first_release' (their first release, published after the forecast
   * date, so not point-in-time) or 'unavailable' (left blank: strict
   * point-in-time). The backend uses 'persistence' when this is omitted and the
   * outcome column is known.
   */
  future_predictors?: 'persistence' | 'first_release' | 'unavailable';
}

export interface BacktestRunRequest {
  data_file_id: string;
  /** Optional when workflow_id is provided (backend accepts either). */
  workflow_config?: Record<string, unknown>;
  workflow_id?: string;
  /** With workflow_id: which of the run's fitted workflows to backtest. */
  wflow_id?: string;
  vintage_cv: VintageCVConfig;
  name?: string;
  as_of?: {
    vintage_column: string;
    as_of_date: string;
    selection: 'latest' | 'exact';
  };
}

export interface VintageSplitInfo {
  fold: number;
  train_start: string;
  train_end: string;
  test_start: string;
  test_end: string;
  train_vintage: string;
  n_train: number;
  n_test: number;
}

export interface BacktestResult {
  backtest_id: string;
  status: string;
  name?: string;
  n_folds?: number;
  splits?: VintageSplitInfo[];
  created_at: string;
  completed_at?: string;
  error?: string;
  /** The workflow that was backtested. */
  wflow_id?: string | null;
}

/** One stored backtest as the list route returns it. */
export interface BacktestListRow {
  backtest_id: string;
  name?: string | null;
  type?: string | null;
  status: string;
  n_folds?: number | null;
  created_at: string;
  completed_at?: string | null;
  /** The workflow run (job) the backtest was run on. */
  workflow_id?: string | null;
  /** The workflow of that run that was backtested. */
  wflow_id?: string | null;
  vintage_cv_config?: Partial<VintageCVConfig> | null;
}

export interface BacktestMetrics {
  backtest_id: string;
  /** The one workflow these metrics belong to. */
  wflow_id?: string | null;
  fold_metrics: Array<Record<string, unknown>>;
  average_metrics: Record<string, number>;
  /** Standard deviation of each metric across folds, in the metric's units. */
  metric_stability: Record<string, number>;
  /** std / |mean| across folds; null where the ratio is not defined (R², a mean near zero). */
  metric_cv?: Record<string, number | null>;
}

/** One workflow's fold RMSE at one vintage, with its change from the first vintage. */
export interface VintageDriftPoint {
  wflow_id: string;
  vintage: string;
  metric_value: number | null;
  drift_from_start: number | null;
  drift_pct: number | null;
  drift_score: number | null;
  significant: boolean;
}

/** Mean RMSE of the last `window` vintages against the earlier ones. */
export interface DriftDegradation {
  metric: string;
  threshold_pct: number;
  window: number;
  has_degradation: boolean;
  /** Positive when the recent window is worse. Null when nothing could be compared. */
  degradation_pct: number | null;
  recent_avg: number | null;
  historical_avg: number | null;
  trend: string;
  affected_workflows: string[];
  /** Workflows with at least `window + 1` vintages. 0: too few vintages to compare. */
  n_workflows_compared: number;
  details: Array<{
    wflow_id: string;
    historical_avg: number | null;
    recent_avg: number | null;
    degradation_pct: number | null;
    is_degraded: boolean;
    trend: string;
  }>;
}

export interface DriftAnalysis {
  backtest_id: string;
  vintage_drift: VintageDriftPoint[];
  degradation?: DriftDegradation | null;
  revision_impact?: {
    avg_revision_magnitude: number;
    max_revision_magnitude: number;
    avg_revision_pct: number | null;
    n_observations: number;
  } | null;
}

export interface BacktestVisualization {
  backtest_id: string;
  plot_type: 'accuracy_over_time' | 'horizon_comparison' | 'vintage_drift' | 'revision_impact';
  data: Array<Record<string, unknown>>;
}

// ============================================
// Story Types
// ============================================

export interface StoryConfig {
  workflow_id: string;
  data_file_id: string;
  target_col: string;
  importance_method: 'auto' | 'shap' | 'permutation' | 'coefficients';
  top_features: number;
  generate_narratives: boolean;
  causal_graph?: Record<string, string[]>;
  domain_knowledge?: Record<string, string>;
  feature_units?: Record<string, string>;
}

export interface StoryCreateRequest {
  config: StoryConfig;
  name?: string;
}

export interface CompareStoriesRequest {
  story_ids: string[];
  comparison_name?: string;
}

export interface FeatureImportance {
  feature: string;
  importance: number;
  rank: number;
  category: 'critical' | 'moderate' | 'minor';
  percentage_importance?: number;
  shap_importance?: number;
  coefficient?: number;
  p_value?: number;
  is_binary?: boolean;
}

export interface FeatureRelationship {
  feature: string;
  relationship_type: 'linear' | 'nonlinear' | 'threshold' | 'interaction';
  effect_direction: 'positive' | 'negative' | 'neutral' | 'mixed';
  data_points: Array<{
    feature_value: number;
    effect: number;
  }>;
  narrative?: string;
  shape_type?: string;
  ice_description?: string;
}

export interface StorySummary {
  story_id: string;
  name?: string;
  /** Null when the stored run does not record it; `notices` then says so. */
  model_type: string | null;
  target: string | null;
  /** The model (and group) of the run the story describes. */
  model_id?: string | null;
  group?: string | null;
  /** Plain sentences for what the story could not name. */
  notices?: string[];
  executive_summary: string;
  key_drivers: string[];
  key_driver_percentages?: Record<string, number>;
  performance: Record<string, number>;
  reliability_score: number;
  model_mechanism?: string;
  residual_patterns?: string;
  strengths_limitations?: string;
  causal_features?: string[];
  predictive_features?: string[];
  summary_sections?: Record<string, string>;
}

export interface StoryResult {
  story_id: string;
  status: string;
  message?: string;
  created_at: string;
}

export interface FeatureStory {
  feature: string;
  narrative: string;
}

export interface CausalClassification {
  feature: string;
  causal_evidence: string;  // "strong", "moderate", "none"
  causal_source?: string;
  classification: string;  // "causal" or "predictive"
}

export interface InteractionEffect {
  feature1: string;
  feature2: string;
  interaction_strength: number;
  interaction_type?: string;  // "amplifying" or "dampening"
  narrative?: string;
}

export interface ComparisonResult {
  comparison_id: string;
  story_ids: string[];
  winner?: string;
  rankings: Array<Record<string, unknown>>;
  feature_agreement: Record<string, number>;
  recommendation: string;
  consensus_story?: string;
  stable_features?: Array<Record<string, unknown>>;
  importance_comparison?: {
    features: string[];
    models: string[];
    mean: Record<string, number>;
    std: Record<string, number>;
    data: Record<string, Record<string, number>>;
  };
}

// ============================================
// Interpret (SHAP) Types
// ============================================

export interface ShapRequest {
  workflow_id: string;
  data_id?: string;
  max_samples?: number;
  model_id?: string;
  group?: string;
}

export interface ForceRequest {
  workflow_id: string;
  observation_index: number;
  model_id?: string;
  group?: string;
}

export interface DependenceRequest {
  workflow_id: string;
  feature: string;
  interaction_feature?: string;
  model_id?: string;
  group?: string;
}

/**
 * Set on SHAP responses for a group with no model of its own, explained by the
 * pooled model fitted on every group. `pooled_scope` is 'group' when the rows
 * are that group's own test rows, 'all_groups' when the run did not record
 * which group each explained row belongs to.
 */
export interface PooledShapFields {
  pooled?: boolean;
  pooled_scope?: 'group' | 'all_groups' | null;
}

export interface ShapSummary extends PooledShapFields {
  feature_names: string[];
  importance: number[];
  values: number[][];
  base_value: number;
  model_id: string;
}

/** One explained test row: its id (for the waterfall/force routes) and date. */
export interface ShapObservation {
  observation_id: number;
  date?: string | null;
  prediction?: number | null;
}

export interface ShapObservations extends PooledShapFields {
  observations: ShapObservation[];
  model_id: string;
}

export interface ForcePlotData extends PooledShapFields {
  base_value: number;
  features: string[];
  values: number[];
  feature_values: number[];
  prediction: number;
  observation_index: number;
  model_id: string;
}

export interface WaterfallData extends PooledShapFields {
  base_value: number;
  features: string[];
  values: number[];
  feature_values: number[];
  cumulative: number[];
  prediction: number;
  observation_index: number;
  model_id: string;
}

export interface InteractionData extends PooledShapFields {
  feature_pairs: Array<[string, string]>;
  values: number[][];
  main_feature: string;
  model_id: string;
  // Honesty flags (backend interpret.py): true when interaction strengths are an
  // approximation (correlation-of-SHAP-magnitudes proxy) rather than exact SHAP
  // interaction values, so the UI can label them instead of implying exactness.
  approximate?: boolean;
  method?: string;
}

export interface DependencePlotData extends PooledShapFields {
  feature: string;
  feature_values: number[];
  shap_values: number[];
  interaction_feature?: string;
  interaction_values?: number[];
  model_id: string;
}

export interface TemporalShapData extends PooledShapFields {
  timestamps: string[];
  features: string[];
  values: number[][];
  predictions: number[];
  actuals?: number[];
  model_id: string;
}

// ============================================
// Conformal Prediction Types
// ============================================

export interface ConformalRequest {
  workflow_id: string;
  data_id?: string;
  alpha: number;
  method: 'auto' | 'split' | 'cv+' | 'jackknife+' | 'enbpi';
  model_id?: string;
  group?: string;
}

export interface CompareConformalRequest {
  workflow_id: string;
  data_id?: string;
  alpha: number;
  methods: string[];
  model_id?: string;
  group?: string;
  /**
   * Enh 4: calibration-slice strategy routed through to the backend so users
   * can pick which portion of the holdout is used for calibration.
   *   - 'last_20'  → final 20% of rows
   *   - 'first_20' → first 20% of rows
   *   - 'custom'   → use calibration_start / calibration_end fractions
   */
  calibration_slice?: 'last_20' | 'first_20' | 'custom';
  calibration_start?: number;
  calibration_end?: number;
}

export interface ConformalMethod {
  name: string;
  description: string;
  complexity: string;
  best_for: string[];
}

export interface ConformalResult {
  predictions: number[];
  lower: number[];
  upper: number[];
  coverage: number;
  method: string;
  alpha: number;
  model_id: string;
  interval_widths?: number[];
  mean_interval_width?: number;
}

export interface ConformalComparisonResult {
  methods: string[];
  results: Record<string, ConformalResult>;
  alpha: number;
  model_id: string;
  summary: {
    methods_compared: string[];
    coverage: Record<string, number>;
    mean_interval_width: Record<string, number>;
    target_coverage: number;
    best_coverage: string;
    tightest_intervals: string;
    efficiency: Record<string, number>;
    most_efficient?: string;
  };
  /** Enh 4: human-readable caveats surfaced by the backend. */
  warnings?: string[];
}

// ============================================
// Forecast Types
// ============================================

export interface ForecastRequest {
  workflow_id: string;
  /** Integer horizon, 1 to 365. Omit when sending a phrase as `h`. */
  horizon?: number;
  /** modeltime alias. An integer, or a phrase such as "1 year". */
  h?: number | string;
  frequency?: string;
  model_id?: string;
  group?: string;
  /** Future predictor rows for exogenous / multivariate models (e.g. dynamic_reg). */
  new_data?: Array<Record<string, unknown>>;
  /** Interval coverage in (0, 1). Alias of conf_interval. */
  conf_level?: number;
  /** modeltime alias of conf_level. Coverage in (0, 1). */
  conf_interval?: number;
  /** Two-sided tail. Coverage is 1 - alpha. */
  alpha?: number;
  /** Reference rows stacked ahead of the forecast and labeled .key=actual. */
  actual_data?: Array<Record<string, unknown>>;
  /** Interval method. Omit to keep conformal-then-native. */
  conf_method?: 'conformal_split' | 'conformal_default';
  /** Copy source columns onto forecast rows. Default false. */
  keep_data?: boolean;
  /** Sort actual rows ahead of predictions. Default false. */
  arrange_index?: boolean;
}

export interface HorizonPreviewRequest {
  workflow_id: string;
  horizon?: number | string;
  h?: number | string;
  model_id?: string;
  group?: string;
}

export interface HorizonPreview {
  steps: number;
}

export interface ForecastResult {
  dates: string[];
  predictions: number[];
  lower?: number[];
  upper?: number[];
  model_id: string;
  horizon: number;
  frequency: string;
  historical_dates?: string[];
  historical_values?: number[];
  /** Coverage applied when an interval was requested. */
  coverage?: number | null;
  /** Dates from actual_data (.key = actual). */
  reference_dates?: string[] | null;
  reference_values?: number[] | null;
  /** As-of date used as the forecast origin, when the run recorded one. */
  origin?: string | null;
  /** Name of the column the model forecasts, when the server knows it. */
  outcome?: string | null;
  /** Last date of the data the model was fitted on; the forecast starts after it. */
  fitted_end?: string | null;
  /** Last date with an observed outcome for this model and group (train and test rows). */
  observed_end?: string | null;
}

/** What a forecast from one fitted model needs beyond a horizon. */
export interface ForecastInputs {
  /** The model's own predictors the future rows must carry (empty: a horizon is enough). */
  predictors: string[];
  date_column: string;
  /** Group column the future rows carry, for a grouped fit. */
  group_column?: string | null;
  group?: string | null;
  steps: number;
  /** The dates after the fitted data, one per step (empty when unknown). */
  future_dates: string[];
  last_date?: string | null;
  /** Each predictor's last observed value in the fitted data. */
  last_values: Record<string, unknown>;
  /** Last date with an observed outcome; later than last_date when rows were held back for testing. */
  observed_end?: string | null;
  /** Predictor values the held-back test rows record on future dates, keyed by date. */
  recorded_values?: Record<string, Record<string, unknown>>;
}

export interface ForecastFrequency {
  id: string;
  name: string;
  description: string;
}

// ============================================
// Formula Generation Types
// ============================================

export interface FormulaGenerateRequest {
  outcome: string;
  predictors: string[];
  mode: 'combination' | 'positional' | 'leave_out';
  max_predictors?: number;
  min_predictors?: number;
  include_interactions?: boolean;
  predictor_positions?: Record<number, string[]>;
}

export interface FormulaGenerateResult {
  formulas: string[];
  count: number;
}

export interface FormulaValidateRequest {
  formula: string;
  data_file_id: string;
}

export interface FormulaValidateResult {
  valid: boolean;
  errors: string[];
  resolved_predictors: string[];
}

export interface FormulaTemplate {
  name: string;
  formula: string;
  description: string;
}

// ============================================
// Reconciliation Types
// ============================================

export interface HierarchySpecRequest {
  group_columns: string[];
  total_name?: string;
}

export interface ReconcileRequest {
  workflow_id: string;
  hierarchy_spec: HierarchySpecRequest;
  method: string;
  method_params?: Record<string, unknown>;
}

export interface CompareReconcileRequest {
  workflow_id: string;
  hierarchy_spec: HierarchySpecRequest;
  methods: string[];
}

export interface ReconcileMethodInfo {
  name: string;
  description: string;
  params: Array<{
    name: string;
    type: string;
    default?: unknown;
    options?: string[];
    description?: string;
  }>;
}

export interface ReconcileResult {
  method: string;
  is_coherent: boolean;
  coherence_score: number;
  reconciled_forecasts: Record<string, number[]>;
  base_forecasts: Record<string, number[]>;
  adjustment_magnitude: Record<string, number>;
  n_series: number;
  n_bottom: number;
  levels: string[];
}

export interface CompareReconcileResult {
  methods: string[];
  results: Record<string, ReconcileResult>;
  summary: {
    methods_compared: string[];
    coherent_methods: string[];
    total_adjustment: Record<string, number>;
    smallest_adjustment?: string;
    largest_adjustment?: string;
  };
  failed?: Record<string, string>;
}

export interface CoherenceResult {
  workflow_id: string;
  is_coherent: boolean;
  coherence_score: number;
  violations: Array<{
    series: string;
    max_discrepancy: number;
    mean_discrepancy: number;
  }>;
  n_series: number;
  n_bottom: number;
  levels: string[];
}

// ============================================
// Export Types
// ============================================

export interface ExportRequest {
  data_id: string;
  format: 'csv' | 'json' | 'parquet';
  options?: Record<string, unknown>;
}

export interface ReportRequest {
  workflow_id: string;
  include_sections?: string[];
  title?: string;
}

export interface ExportResult {
  filename: string;
  content_type: string;
  size: number;
  download_url: string;
}

export type ExportChartType =
  | 'forecast'
  | 'residuals'
  | 'comparison'
  | 'metrics_summary'
  | 'feature_importance'
  | 'coefficients_table'
  | 'metrics_table';

export interface DashboardSnapshotRequest {
  job_id: string;
  include_charts?: boolean;
  include_data?: boolean;
  title?: string;
  charts?: ExportChartType[];
  group?: string;
}

export interface ChartExportRequest {
  chart_type: ExportChartType;
  job_id: string;
  format?: 'png' | 'svg' | 'html';
  width?: number;
  height?: number;
}
