/**
 * Cross-Validation Strategy Definitions
 * All CV types from py-rsample
 */

export interface CVDefinition {
  id: string;
  name: string;
  description: string;
  category: 'standard' | 'time_series' | 'grouped';
  params: CVParam[];
  bestFor: string[];
  diagram?: string;
  implemented: boolean;
}

export interface CVParam {
  name: string;
  type: 'number' | 'boolean' | 'select';
  label: string;
  default: unknown;
  min?: number;
  max?: number;
  options?: { value: string; label: string }[];
  description?: string;
}

// ============================================
// Standard CV Methods
// ============================================
export const STANDARD_CV: CVDefinition[] = [
  {
    id: 'vfold_cv',
    name: 'K-Fold Cross-Validation',
    description: 'Standard k-fold CV. Data is randomly split into k folds, each fold is used once as validation.',
    category: 'standard',
    bestFor: ['General tabular data', 'IID data', 'Large datasets'],
    implemented: true,
    params: [
      { name: 'v', type: 'number', label: 'Number of Folds', default: 5, min: 2, max: 20 },
      { name: 'repeats', type: 'number', label: 'Repeats', default: 1, min: 1, max: 10, description: 'Number of times to repeat the CV' },
      { name: 'strata', type: 'boolean', label: 'Stratified', default: false, description: 'Maintain class proportions in each fold (uses the outcome column)' },
    ],
  },
  // C5 (2026-07-04): loo_cv, mc_cv, and bootstrap were removed from the catalog.
  // The backend executor's `_create_cv_splits` (workflow_executor.py) supports
  // only time_series_cv, sliding_window, vfold_cv, group_vfold_cv, nested_cv,
  // global_cv, and initial_time_split — selecting any of the three above failed
  // the run at ~30% with "CV type '...' is not supported by the backend". Keep
  // this catalog a strict subset of that supported list; the parity test in
  // src/data/__tests__/cvDefinitionsParity.test.ts enforces the invariant.
];

// ============================================
// Time Series CV Methods
// ============================================
export const TIME_SERIES_CV: CVDefinition[] = [
  {
    id: 'initial_time_split',
    name: 'Initial Time Split',
    description: 'Simple chronological train/test split. Training data comes before test data.',
    category: 'time_series',
    bestFor: ['Simple time series evaluation', 'Quick baseline'],
    implemented: true,
    params: [
      { name: 'prop', type: 'number', label: 'Training Proportion', default: 0.8, min: 0.5, max: 0.95 },
      { name: 'lag', type: 'number', label: 'Gap (periods)', default: 0, min: 0, max: 30, description: 'Gap between train and test to prevent leakage' },
    ],
  },
  {
    id: 'sliding_window',
    name: 'Rolling Window CV (fixed or expanding)',
    description: 'Runs time_series_cv: a fixed-size training window slides through time, or grows when Expanding Window is on. Fixed windows suit concept drift.',
    category: 'time_series',
    bestFor: ['Non-stationary data', 'When recent data is more relevant', 'Concept drift detection'],
    implemented: true,
    params: [
      { name: 'initial', type: 'number', label: 'Initial Window Size', default: 52, min: 10, max: 500, description: 'Number of periods for first training set' },
      { name: 'assess', type: 'number', label: 'Assessment Size', default: 4, min: 1, max: 52, description: 'Number of periods to forecast' },
      { name: 'skip', type: 'number', label: 'Skip Between Folds', default: 1, min: 1, max: 12, description: 'Periods to skip between resamples' },
      { name: 'cumulative', type: 'boolean', label: 'Expanding Window', default: false, description: 'Off: fixed-size window that slides. On: the training window grows from the start (same as Rolling Origin CV).' },
    ],
  },
  {
    id: 'time_series_cv',
    name: 'Rolling Origin CV',
    description: 'Expanding window that grows over time. Standard approach for time series.',
    category: 'time_series',
    bestFor: ['Standard time series forecasting', 'When all historical data is valuable'],
    implemented: true,
    params: [
      { name: 'initial', type: 'number', label: 'Initial Training Size', default: 52, min: 10, max: 500 },
      { name: 'assess', type: 'number', label: 'Forecast Horizon', default: 4, min: 1, max: 52 },
      { name: 'skip', type: 'number', label: 'Skip Between Origins', default: 4, min: 1, max: 12 },
      { name: 'slice_limit', type: 'number', label: 'Max Slices', default: 10, min: 1, max: 50, description: 'Maximum number of CV slices to create' },
    ],
  },
];

// ============================================
// Advanced time-series splits (py_rsample)
// Kept apart from TIME_SERIES_CV so ALL_CV_METHODS stays the set that
// cvDefinitionsParity.test.ts mirrors; getCVDefinition searches both.
// Parameter names are the py_rsample keyword names, read from each signature.
// ============================================
export const ADVANCED_TIME_SERIES_CV: CVDefinition[] = [
  {
    id: 'purged_cv',
    name: 'Purged K-Fold CV',
    description: 'Blocked k-fold for time series. Rows next to each test block are purged (before) and embargoed (after) so overlapping labels cannot leak into training.',
    category: 'time_series',
    bestFor: ['Overlapping or autocorrelated labels', 'Financial and sensor series'],
    implemented: true,
    params: [
      { name: 'v', type: 'number', label: 'Number of Folds', default: 5, min: 2, max: 20 },
      { name: 'purge', type: 'number', label: 'Purge (rows)', default: 0, min: 0, max: 500, description: 'Rows dropped from training before each test block' },
      { name: 'embargo', type: 'number', label: 'Embargo (rows)', default: 0, min: 0, max: 500, description: 'Rows dropped from training after each test block' },
      { name: 'drop_na_target', type: 'boolean', label: 'Drop NaN-target rows', default: true, description: 'Remove rows whose target is missing before splitting' },
    ],
  },
  {
    id: 'combinatorial_purged_cv',
    name: 'Combinatorial Purged CV',
    description: 'Splits the calendar into N groups and tests every combination of k groups, purging a gap around each. Gives many backtest paths from one series. Requires a date column.',
    category: 'time_series',
    bestFor: ['Backtest overfitting checks', 'Strategy validation', 'Panel data with shared dates'],
    implemented: true,
    params: [
      { name: 'n_groups', type: 'number', label: 'Calendar Groups (N)', default: 6, min: 3, max: 20, description: 'Produces C(N, k) splits' },
      { name: 'k_test', type: 'number', label: 'Test Groups per Split (k)', default: 2, min: 1, max: 19, description: 'Must be at least 1 and less than N' },
      { name: 'horizon', type: 'number', label: 'Purge Horizon (dates)', default: 0, min: 0, max: 200, description: 'Unique dates purged immediately before each test group' },
      { name: 'embargo', type: 'number', label: 'Embargo (dates)', default: 0, min: 0, max: 200, description: 'Unique dates dropped immediately after each test group' },
      { name: 'drop_na_target', type: 'boolean', label: 'Drop NaN-target rows', default: true, description: 'Remove rows whose target is missing before splitting' },
    ],
  },
  {
    id: 'walk_forward_cv',
    name: 'Walk-Forward CV (rebalance dates)',
    description: 'Expanding walk-forward: train on everything up to a cutoff, assess on one full cross-section at each rebalance date. Requires a date column.',
    category: 'time_series',
    bestFor: ['Cross-sectional panels', 'Periodic rebalancing', 'Realistic live-trading replay'],
    implemented: true,
    params: [
      { name: 'rebalance', type: 'select', label: 'Rebalance', default: 'monthly', options: [{ value: 'weekly', label: 'Weekly' }, { value: 'monthly', label: 'Monthly' }, { value: 'quarterly', label: 'Quarterly' }], description: 'Last observation in each period is an assessment date' },
      { name: 'embargo', type: 'number', label: 'Embargo (dates)', default: 0, min: 0, max: 200, description: 'Unique dates between the training cutoff and the rebalance date' },
      { name: 'retrain_every', type: 'number', label: 'Retrain Every (folds)', default: 1, min: 1, max: 24, description: '1 refits at every rebalance' },
      { name: 'min_train', type: 'number', label: 'Minimum Train (dates)', default: 0, min: 0, max: 1000, description: 'Skip rebalance dates with fewer unique training dates' },
      { name: 'drop_na_target', type: 'boolean', label: 'Drop NaN-target rows', default: true, description: 'Remove rows whose target is missing before splitting' },
    ],
  },
  {
    id: 'sliding_index',
    name: 'Sliding Index CV (by date offset)',
    description: 'Slides over the date column. Training is the lookback window ending at each anchor date; assessment is a window after it. Offsets count days. Requires a date column.',
    category: 'time_series',
    bestFor: ['Irregular or gappy dates', 'Calendar-day windows'],
    implemented: true,
    params: [
      { name: 'lookback', type: 'number', label: 'Lookback (days)', default: 90, min: 0, max: 3650, description: 'Days before the anchor included in training' },
      { name: 'assess_start', type: 'number', label: 'Assessment Starts After (days)', default: 1, min: 0, max: 365 },
      { name: 'assess_stop', type: 'number', label: 'Assessment Ends After (days)', default: 7, min: 1, max: 365 },
      { name: 'step', type: 'number', label: 'Step (slices)', default: 7, min: 1, max: 365, description: 'Keep every step-th slice' },
      { name: 'skip', type: 'number', label: 'Skip Leading Slices', default: 0, min: 0, max: 1000 },
      { name: 'complete', type: 'boolean', label: 'Complete Windows Only', default: true, description: 'Drop slices whose lookback window is incomplete' },
      { name: 'drop_na_target', type: 'boolean', label: 'Drop NaN-target rows', default: true, description: 'Remove rows whose target is missing before splitting' },
    ],
  },
  {
    id: 'sliding_period',
    name: 'Sliding Period CV (by calendar period)',
    description: 'Slides over calendar periods (months, quarters, years...). Lookback and assessment count whole periods, so a panel date is never split. Requires a date column.',
    category: 'time_series',
    bestFor: ['Monthly or quarterly retraining', 'Calendar-aligned backtests'],
    implemented: true,
    params: [
      { name: 'period', type: 'select', label: 'Period', default: 'month', options: [{ value: 'year', label: 'Year' }, { value: 'quarter', label: 'Quarter' }, { value: 'month', label: 'Month' }, { value: 'week', label: 'Week' }, { value: 'day', label: 'Day' }] },
      { name: 'every', type: 'number', label: 'Periods per Group', default: 1, min: 1, max: 52, description: 'Join this many periods into one group' },
      { name: 'lookback', type: 'number', label: 'Lookback (groups)', default: 6, min: 0, max: 200 },
      { name: 'assess_start', type: 'number', label: 'Assessment Starts After (groups)', default: 1, min: 0, max: 52 },
      { name: 'assess_stop', type: 'number', label: 'Assessment Ends After (groups)', default: 1, min: 1, max: 52 },
      { name: 'step', type: 'number', label: 'Step (slices)', default: 1, min: 1, max: 52 },
      { name: 'skip', type: 'number', label: 'Skip Leading Slices', default: 0, min: 0, max: 200 },
      { name: 'complete', type: 'boolean', label: 'Complete Windows Only', default: true, description: 'Drop slices whose lookback window is incomplete' },
      { name: 'drop_na_target', type: 'boolean', label: 'Drop NaN-target rows', default: true, description: 'Remove rows whose target is missing before splitting' },
    ],
  },
];

// ============================================
// Grouped CV Methods
// ============================================
export const GROUPED_CV: CVDefinition[] = [
  {
    id: 'group_vfold_cv',
    name: 'Group K-Fold CV',
    description: 'K-fold where all observations from a group stay together. Prevents data leakage across groups.',
    category: 'grouped',
    bestFor: ['Panel data', 'Hierarchical data', 'When groups should not be split'],
    implemented: true,
    params: [
      { name: 'v', type: 'number', label: 'Number of Folds', default: 5, min: 2, max: 20 },
      { name: 'group', type: 'select', label: 'Group Column', default: '', options: [], description: 'Column defining groups' },
    ],
  },
  {
    id: 'nested_cv',
    name: 'Per-group Time Series CV',
    description:
      'Per-group time series CV. Each group gets its own rolling origin CV (single-level; not nested outer x inner CV).',
    category: 'grouped',
    bestFor: ['Panel forecasting', 'Multi-store/multi-product forecasting'],
    implemented: true,
    params: [
      { name: 'initial', type: 'number', label: 'Initial Training Size', default: 52, min: 10, max: 500 },
      { name: 'assess', type: 'number', label: 'Forecast Horizon', default: 4, min: 1, max: 52 },
      { name: 'group', type: 'select', label: 'Group Column', default: '', options: [] },
    ],
  },
  {
    id: 'global_cv',
    name: 'Global Time Series CV',
    description: 'Single model trained on all groups with time-based CV. Good for transfer learning.',
    category: 'grouped',
    bestFor: ['When groups share patterns', 'Limited data per group', 'Transfer learning'],
    implemented: true,
    params: [
      { name: 'initial', type: 'number', label: 'Initial Training Size', default: 52, min: 10, max: 500 },
      { name: 'assess', type: 'number', label: 'Forecast Horizon', default: 4, min: 1, max: 52 },
      { name: 'group', type: 'select', label: 'Group Column', default: '', options: [] },
    ],
  },
];

// All CV methods combined
export const ALL_CV_METHODS: CVDefinition[] = [...STANDARD_CV, ...TIME_SERIES_CV, ...GROUPED_CV];

// Get CV by ID
export function getCVDefinition(id: string): CVDefinition | undefined {
  return (
    ALL_CV_METHODS.find(cv => cv.id === id) ??
    ADVANCED_TIME_SERIES_CV.find(cv => cv.id === id)
  );
}

// Default CV for different data types
export const DEFAULT_CV = {
  tabular: 'vfold_cv',
  timeSeries: 'time_series_cv',
  grouped: 'nested_cv',
};

// ============================================
// CV Presets
// ============================================

export interface CVPreset {
  id: string;
  name: string;
  description: string;
  bestFor: string[];
  cvMethod: string;
  workflowSetOverrides: Record<string, unknown>;
  timeSeriesSplitOverrides: Record<string, unknown>;
  cvParams: Record<string, unknown>;
}

export const CV_PRESETS: CVPreset[] = [
  {
    id: 'quick_eval',
    name: 'Quick Evaluation',
    description: 'Simple train/test split, no CV — fastest for baseline comparison',
    bestFor: ['Rapid prototyping', 'Debugging'],
    cvMethod: 'initial_time_split',
    workflowSetOverrides: { tuningMethod: 'none', cvFolds: 1 },
    timeSeriesSplitOverrides: { trainTestSplit: 0.8, splitType: 'time' },
    cvParams: { prop: 0.8 },
  },
  {
    id: 'monthly_rolling_5',
    name: 'Monthly Rolling (5-fold)',
    description: '3-year initial window, 12-month horizon, rolling origin',
    bestFor: ['Monthly data', '~5 years history'],
    cvMethod: 'time_series_cv',
    workflowSetOverrides: { cvFolds: 5 },
    timeSeriesSplitOverrides: { trainTestSplit: 0.8, splitType: 'time' },
    cvParams: { initial: 36, assess: 12, skip: 6, slice_limit: 5 },
  },
  {
    id: 'weekly_rolling_10',
    name: 'Weekly Rolling (10-fold)',
    description: '1-year initial window, 4-week horizon, rolling origin',
    bestFor: ['Weekly data', '~2 years history'],
    cvMethod: 'time_series_cv',
    workflowSetOverrides: { cvFolds: 10 },
    timeSeriesSplitOverrides: { trainTestSplit: 0.8, splitType: 'time' },
    cvParams: { initial: 52, assess: 4, skip: 4, slice_limit: 10 },
  },
  {
    id: 'daily_sliding',
    name: 'Daily Sliding Window',
    description: 'Fixed 90-day window slides forward, 7-day forecast',
    bestFor: ['Daily data', 'Concept drift'],
    cvMethod: 'sliding_window',
    workflowSetOverrides: { cvFolds: 12 },
    timeSeriesSplitOverrides: { trainTestSplit: 0.75, splitType: 'time' },
    cvParams: { initial: 90, assess: 7, skip: 7, cumulative: false },
  },
  {
    id: 'quarterly_expanding',
    name: 'Quarterly Expanding',
    description: 'Expanding window for quarterly forecasting',
    bestFor: ['Quarterly data', 'Economic forecasting'],
    cvMethod: 'time_series_cv',
    workflowSetOverrides: { cvFolds: 5 },
    timeSeriesSplitOverrides: { trainTestSplit: 0.8, splitType: 'time' },
    cvParams: { initial: 12, assess: 4, skip: 4, slice_limit: 5 },
  },
  {
    id: 'nested_panel',
    name: 'Per-group Panel',
    description: 'Per-group time series CV for panel data',
    bestFor: ['Multi-store', 'Panel data'],
    cvMethod: 'nested_cv',
    workflowSetOverrides: { cvFolds: 5, fitMode: 'nested' },
    timeSeriesSplitOverrides: { trainTestSplit: 0.8, splitType: 'time' },
    cvParams: { initial: 52, assess: 4 },
  },
  {
    id: 'thorough_tuning',
    name: 'Thorough Tuning',
    description: 'High-fold CV with Bayesian tuning for production models',
    bestFor: ['Production models', 'Final selection'],
    cvMethod: 'time_series_cv',
    workflowSetOverrides: { cvFolds: 15, tuningMethod: 'bayes', tuningGridSize: 30, tuningMaxIterations: 50 },
    timeSeriesSplitOverrides: { trainTestSplit: 0.8, splitType: 'time' },
    cvParams: { initial: 52, assess: 4, skip: 2, slice_limit: 15 },
  },
];
