/**
 * Complete Recipe Steps Definitions
 * Recipe step classes from py-recipes organized by category
 *
 * Audit fixes applied (vs py-tidymodels library):
 *  - step_lag: param renamed lag→lags (list of ints), type changed range→string
 *  - step_lead: param renamed lead→leads (list of ints), type changed range→string
 *  - step_ewm: param renamed span and statistics (plural) to match Python API
 *  - step_expanding: param renamed statistic→statistics (plural, list) to match Python API
 *  - step_stationary: param renamed method→test with correct options (adf/kpss/both)
 *  - step_detect_regime: default model changed rbf→l2 (matches Python default); added min_size
 *  - step_vif: renamed from step_select_vif to match Python (step_vif in advanced_selection.py)
 *  - step_pvalue: renamed from step_select_pvalue to match Python (step_pvalue)
 *  - step_boruta: renamed from step_select_boruta; added outcome param
 *  - step_rfe: renamed from step_select_rfe; added outcome param
 *  - step_select_genetic_algorithm: renamed from step_select_genetic
 *  - step_filter_anova/rf/mutual_info: added outcome param (required by Python)
 *  - Added missing Encoding steps: step_other, step_novel, step_unknown, step_integer
 *  - Added missing Time Series steps: step_deseasonalize, step_detrend
 *  - Added missing Feature Selection steps: step_vip
 *  - Added missing Advanced Selection steps: step_select_stepwise, step_select_lasso,
 *    step_select_ridge, step_select_elastic_net, step_select_univariate,
 *    step_select_variance_threshold, step_select_stationary, step_select_cointegration,
 *    step_select_seasonal, step_select_stability, step_select_lofo, step_select_probe
 *  - step_rolling: closed='left' default confirmed correct (data leakage prevention)
 *  - step_expanding: exclude_current=true default confirmed correct (data leakage prevention)
 *  - step_normalize/center/scale/range: columnSelector is 'all_numeric_predictors' (excludes the outcome — scaling the target leaks/corrupts it)
 *  - POLICY (2026-06-04): EVERY step's default columnSelector is 'all_numeric_predictors'
 *    (excludes the outcome), mirroring the library default. To include the outcome
 *    (e.g. autoregressive lags via step_lag), the user must explicitly pick 'all_numeric'
 *    in the column selector. Curated time-series templates set columns:'all_numeric' on
 *    the TS-feature steps (lag/lead/diff/rolling/pct_change/ewm/expanding) for exactly
 *    this reason; all other template steps use 'all_numeric_predictors'.
 *  - PARITY (2026-06-12, ultra-review 04-H2/04-H3): every `type` in this file
 *    must be either a real py_recipes Recipe.step_* method or an explicit
 *    executor dispatch branch (workflow_executor.py). Enforced by
 *    react-dashboard/tests/test_catalog_parity.py. Removed phantom steps:
 *    step_hyperbolic, step_bin2factor, step_cointegration (dupe of
 *    step_select_cointegration), step_select_ensemble/consensus_boruta/
 *    monotonic/screening/regime_aware/aggregator. step_eix is offered: the
 *    executor fits its booster inside prep on the training split. step_macd/rsi/bollinger/
 *    atr/adx/sma/ema/spline_b now wired in the executor; step_select_univariate
 *    and step_filter_chisq use top_n (was k).
 *  - PARITY (2026-06-23): step_outlier enabled — Recipe.step_outlier() exists.
 *    Added missing catalog entries for step_select_sage,
 *    step_select_autocorr_filter, step_select_domain_constraints,
 *    step_select_purged_background_shap (all present in recipe.py + executor).
 *    Added 8 new causal selection steps to CAUSAL_SELECTION_STEPS matching
 *    real signatures from the causal_selection_advanced/extended modules.
 */

import { CATALOG_STEPS } from './generatedCatalog';

export interface StepParam {
  name: string;
  type: 'number' | 'integer' | 'string' | 'boolean' | 'select' | 'columns' | 'range';
  label: string;
  default?: unknown;
  options?: { value: string; label: string }[];
  min?: number;
  max?: number;
  step?: number;
  description?: string;
  required?: boolean;
}

export interface StepPreset {
  name: string;
  description: string;
  values: Record<string, unknown>;
}

export interface StepDefinition {
  type: string;
  name: string;
  description: string;
  category: string;
  params: StepParam[];
  columnSelector?: 'all_numeric' | 'all_numeric_predictors' | 'all_predictors' | 'all_nominal' | 'all_outcomes' | 'custom' | 'pattern_combo';
  disabled?: boolean;
  /** Whether this step requires an outcome variable (supervised selection step). */
  supervised?: boolean;
  /** Optional parameter presets for quick configuration. */
  presets?: StepPreset[];
  /**
   * Optional intra-category grouping label (e.g. Feature Selection →
   * 'Filter' / 'Univariate' / 'Wrapper' / 'Embedded' / 'TS-aware' / 'Causal').
   * Used by the step-library palette to sub-head large categories so the
   * 154-step catalog stays browsable. Populated post-hoc from `STEP_SUBGROUPS`
   * (see below) so the per-category step arrays stay untouched; steps with no
   * mapping render under an "Other" bucket. Never affects fitting / dispatch.
   */
  subgroup?: string;
  /**
   * Optional search synonyms / aliases for the Library step picker. Pure search
   * metadata: it lets a user find a step by a term that does NOT appear in its
   * `name` / `type` / `description` (e.g. step_normalize via 'standardize' or
   * 'zscore', step_dummy via 'one-hot'). Populated post-hoc from `STEP_KEYWORDS`
   * (see below) when ALL_STEPS is built, so the per-category arrays stay
   * untouched. Never affects fitting / dispatch / ordering — only recall in the
   * Library search predicate (`matchesSearch` in recipe/Library.tsx).
   */
  keywords?: readonly string[];
}

export interface StepCategory {
  name: string;
  icon: string;
  description: string;
  steps: StepDefinition[];
}

// ============================================
// Shared time-series CV options
// ============================================
// Reusable parameter block exposing py_rsample.time_series_cv-style windowing on
// CV-bearing feature-selection steps (mirrors the global Train/Test Split panel).
// Spread into a step's `params` with `...TS_CV_PARAMS`. The Python steps accept
// these as cv_type / cv_folds / cv_gap / cv_initial / cv_assess / cv_skip /
// cv_slice_limit / cv_window; leaving the optional windows blank falls back to a
// plain TimeSeriesSplit (backward compatible).
export const TS_CV_PARAMS: StepParam[] = [
  { name: 'cv_type', type: 'select', label: 'CV Type', default: 'timeseries', options: [
      { value: 'timeseries', label: 'Time Series (forward-chaining)' },
      { value: 'blocked', label: 'Blocked (gapped)' },
      { value: 'kfold', label: 'K-Fold (non-temporal)' },
    ], description: "Internal CV scheme for importance estimation. 'kfold' shuffles rows and can leak for time series." },
  { name: 'cv_folds', type: 'integer', label: 'Number of Folds', default: 5, min: 2, max: 20,
    description: 'Number of CV folds when windows are not set explicitly.' },
  { name: 'cv_initial', type: 'integer', label: 'Initial Training Window (rows)', min: 1,
    description: 'Rows in the first training window (time_series_cv style). Leave blank to derive from folds.' },
  { name: 'cv_assess', type: 'integer', label: 'Assessment Window (rows)', min: 1,
    description: 'Rows in each test/assessment window. Leave blank to derive from folds.' },
  { name: 'cv_skip', type: 'integer', label: 'Skip (Gap Between Folds)', default: 0, min: 0,
    description: 'Extra rows advanced between folds (stride = assess + skip).' },
  { name: 'cv_slice_limit', type: 'integer', label: 'Number of Slices', min: 1,
    description: 'Maximum number of CV folds (slices). Leave blank for all.' },
  { name: 'cv_window', type: 'select', label: 'Window Type', default: 'expanding', options: [
      { value: 'expanding', label: 'Expanding (cumulative)' },
      { value: 'rolling', label: 'Rolling (fixed)' },
    ], description: 'Expanding grows the training window from the start; rolling keeps it a fixed size.' },
];

// Windowing-only subset (no cv_type / cv_folds) for steps that already expose a
// fold-count param under a different name (cv / n_splits) — lasso, shaprfecv,
// fold_aware, genetic. Param names match those steps' Python signatures.
export const TS_CV_WINDOW_PARAMS: StepParam[] = TS_CV_PARAMS.filter(
  (p) => p.name !== 'cv_type' && p.name !== 'cv_folds',
);

// ============================================
// Imputation Steps
// ============================================
const IMPUTATION_STEPS: StepDefinition[] = [
  {
    type: 'step_impute_mean',
    name: 'Mean Imputation',
    description: 'Replace missing values with the mean of the column',
    category: 'Imputation',
    columnSelector: 'all_numeric_predictors',
    params: [],
  },
  {
    type: 'step_impute_median',
    name: 'Median Imputation',
    description: 'Replace missing values with the median of the column',
    category: 'Imputation',
    columnSelector: 'all_numeric_predictors',
    params: [],
  },
  {
    type: 'step_impute_mode',
    name: 'Mode Imputation',
    description: 'Replace missing values with the most frequent value',
    category: 'Imputation',
    columnSelector: 'all_nominal',
    params: [],
  },
  {
    type: 'step_impute_knn',
    name: 'KNN Imputation',
    description: 'Impute missing values using K-Nearest Neighbors',
    category: 'Imputation',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'neighbors', type: 'integer', label: 'Number of Neighbors', default: 5, min: 1, max: 50 },
    ],
  },
  {
    type: 'step_impute_bag',
    name: 'Bagging Imputation',
    description: 'Impute missing values using bagged trees',
    category: 'Imputation',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'trees', type: 'integer', label: 'Number of Trees', default: 25, min: 1, max: 100 },
    ],
  },
  {
    type: 'step_impute_linear',
    name: 'Linear Imputation',
    description: 'Impute missing values using linear interpolation. Useful for time series.',
    category: 'Imputation',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'limit', type: 'integer', label: 'Max Consecutive Gap', description: 'Maximum number of consecutive NaNs to fill (blank = no limit)' },
      { name: 'limit_direction', type: 'select', label: 'Fill Direction', default: 'both', options: [{ value: 'forward', label: 'forward' }, { value: 'backward', label: 'backward' }, { value: 'both', label: 'both' }], description: 'Direction to interpolate across gaps' },
    ],
  },
  {
    type: 'step_impute_roll',
    name: 'Rolling Window Imputation',
    description: 'Impute missing values using a rolling window statistic (e.g. median). Useful for time series.',
    category: 'Imputation',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'window', type: 'integer', label: 'Window Size', default: 5, description: 'Rolling window size (odd integer >= 3)' },
      { name: 'statistic', type: 'select', label: 'Statistic', default: 'median', options: [{ value: 'median', label: 'median' }, { value: 'mean', label: 'mean' }], description: 'Statistic to compute within window' },
    ],
  },
  {
    type: 'step_impute_locf',
    name: 'LOCF / NOCB Imputation',
    description: 'LOCF/NOCB fill — carry last observation forward (causal) / next obs backward.',
    category: 'Imputation',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'direction', type: 'select', label: 'Direction', default: 'forward', options: [
        { value: 'forward', label: 'Forward (LOCF, causal)' },
        { value: 'backward', label: 'Backward (NOCB)' },
        { value: 'both', label: 'Both' },
      ], description: 'forward = carry last obs forward (causal); backward/both can leak (warns)' },
      { name: 'max_gap', type: 'integer', label: 'Max Gap', min: 1, description: 'Cap consecutive fills (optional)' },
      { name: 'group_by', type: 'columns', label: 'Group By', description: 'Reset fills per series on panel data (optional)' },
    ],
  },
  {
    type: 'step_indicate_na',
    name: 'Indicate NA',
    description: 'Create binary indicator columns for missing values',
    category: 'Imputation',
    columnSelector: 'all_predictors',
    params: [],
  },
  {
    type: 'step_impute_mice',
    name: 'MICE Imputation',
    description: 'Multiple Imputation by Chained Equations — iteratively models each feature to impute missing values',
    category: 'Imputation',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'max_iter', type: 'integer', label: 'Max Iterations', default: 10, min: 1, max: 100, description: 'Maximum number of imputation rounds' },
      { name: 'random_state', type: 'number', label: 'Random Seed', default: 42, description: 'Random seed for reproducibility' },
    ],
  },
];

// ============================================
// Normalization & Scaling Steps
// ============================================
const NORMALIZATION_STEPS: StepDefinition[] = [
  {
    // Value-scaling steps default to all_numeric_predictors (NOT all_numeric):
    // standardizing the OUTCOME corrupts its scale and the OOS evaluation (the
    // StepNormalize/Center/Scale/Range outcome-leak class). The backend resolves
    // 'all_numeric_predictors' to the outcome-excluding selector.
    type: 'step_normalize',
    name: 'Normalize (Z-Score)',
    description: 'Standardize to mean=0, std=1',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [],
  },
  {
    type: 'step_center',
    name: 'Center',
    description: 'Subtract the mean (center around 0)',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [],
  },
  {
    type: 'step_scale',
    name: 'Scale',
    description: 'Divide by standard deviation',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [],
  },
  {
    type: 'step_range',
    name: 'Range Scaling',
    description: 'Scale to a specified range',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'min_val', type: 'number', label: 'Min Value', default: 0 },
      { name: 'max_val', type: 'number', label: 'Max Value', default: 1 },
    ],
  },
  {
    type: 'step_log',
    name: 'Log Transform',
    description: 'Apply natural log transformation',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'offset', type: 'number', label: 'Offset (for zeros)', default: 0, min: 0 },
      { name: 'base', type: 'select', label: 'Log Base', default: 'natural', options: [
        { value: 'natural', label: 'Natural (e)' },
        { value: '10', label: 'Base 10' },
        { value: '2', label: 'Base 2' },
      ]},
      { name: 'inplace', type: 'boolean', label: 'Overwrite Column', default: false, description: 'Overwrite the source column instead of creating a new `<col>_log` column' },
    ],
  },
  {
    type: 'step_sqrt',
    name: 'Square Root Transform',
    description: 'Apply square root transformation',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'inplace', type: 'boolean', label: 'Overwrite Column', default: false, description: 'Overwrite the source column instead of creating a new `<col>_sqrt` column' },
    ],
  },
  {
    type: 'step_boxcox',
    name: 'Box-Cox Transform',
    description: 'Apply Box-Cox power transformation (positive values only)',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'inplace', type: 'boolean', label: 'Overwrite Column', default: false, description: 'Overwrite the source column instead of creating a new `<col>_boxcox` column' },
    ],
  },
  {
    type: 'step_yeojohnson',
    name: 'Yeo-Johnson Transform',
    description: 'Apply Yeo-Johnson power transformation (handles negatives)',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'inplace', type: 'boolean', label: 'Overwrite Column', default: false, description: 'Overwrite the source column instead of creating a new `<col>_yeojohnson` column' },
    ],
  },
  {
    type: 'step_inverse',
    name: 'Inverse Transform',
    description: 'Apply inverse transformation (1/x) to numeric columns',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'offset', type: 'number', label: 'Offset (added before inversion)', default: 0, step: 0.1 },
      { name: 'inplace', type: 'boolean', label: 'Overwrite Column', default: false, description: 'Overwrite the source column instead of creating a new `<col>_inverse` column' },
    ],
  },
  {
    type: 'step_percentile',
    name: 'Percentile Rank',
    description: 'Convert numeric columns to percentile ranks (0-100 scale)',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'num_breaks', type: 'integer', label: 'Number of Percentile Bins', default: 100, min: 2, max: 1000 },
    ],
  },
  {
    type: 'step_cs_rank',
    name: 'Cross-sectional Rank',
    description: 'Within-date percentile rank (groupby date, rank pct=True). Uses only rows in the baked frame.',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'date_column', type: 'string', label: 'Date Column', default: 'date' },
    ],
  },
  {
    // Python: step_best_normalize(columns, cv_folds=5, normality_test='shapiro')
    type: 'step_best_normalize',
    name: 'Best Normalize',
    description: 'Automatically select the best normalizing transformation (log, sqrt, Box-Cox, Yeo-Johnson, etc.)',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'cv_folds', type: 'integer', label: 'CV Folds', default: 5, min: 2, max: 10 },
      { name: 'cv_type', type: 'select', label: 'CV Type', default: 'timeseries', options: [
        { value: 'timeseries', label: 'Time-series (forward-chaining)' },
        { value: 'blocked', label: 'Blocked time-series' },
        { value: 'kfold', label: 'K-fold (shuffled, not time-safe)' },
      ], description: 'Time-series folds fit each transform only on earlier rows; K-fold shuffles and can leak future data' },
      { name: 'date_col', type: 'string', label: 'Date Column', default: '', description: 'Optional: rows are sorted by this column before the folds are cut. Blank uses row order.' },
      { name: 'normality_test', type: 'select', label: 'Normality Test', default: 'shapiro', options: [
        { value: 'shapiro', label: 'Shapiro-Wilk' },
        { value: 'dagostino', label: "D'Agostino" },
        { value: 'anderson', label: 'Anderson-Darling' },
      ]},
      { name: 'standardize', type: 'boolean', label: 'Standardize After', default: true },
    ],
  },
  {
    type: 'step_inverse_log',
    name: 'Inverse Log (Duan smearing)',
    description: 'Back-transform a log-scale column. smearing="duan" applies Duan smearing bias correction.',
    category: 'Normalization',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'smearing', type: 'string', label: 'Smearing', default: '1.0', description: 'Numeric factor or the string duan' },
      { name: 'offset', type: 'number', label: 'Offset', default: 0 },
      { name: 'suffix', type: 'string', label: 'Suffix', default: '_orig' },
      { name: 'inplace', type: 'boolean', label: 'Overwrite source column', default: false },
    ],
  },
  // 04-H3: step_hyperbolic removed — py_recipes has no such step (it crashed
  // every run that included it).
];

// ============================================
// Encoding Steps
// ============================================
const ENCODING_STEPS: StepDefinition[] = [
  {
    type: 'step_dummy',
    name: 'Dummy Encoding',
    description: 'Create dummy/indicator variables for categorical columns',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    params: [
      { name: 'one_hot', type: 'boolean', label: 'One-Hot (keep all levels)', default: false },
      {
        name: 'contrasts',
        type: 'select',
        label: 'Contrasts',
        default: 'treatment',
        options: [
          { value: 'treatment', label: 'Treatment (full one-hot)' },
          { value: 'sum', label: 'Sum (contr.sum)' },
          { value: 'helmert', label: 'Helmert (contr.helmert)' },
          { value: 'poly', label: 'Polynomial (ordered factors)' },
        ],
      },
    ],
  },
  {
    // Maps to step_dummy(one_hot=true) — convenience alias
    type: 'step_one_hot',
    name: 'One-Hot Encoding',
    description: 'Create one-hot encoded columns (all levels). Maps to step_dummy(one_hot=true).',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    params: [],
  },
  {
    // Python: step_integer(columns, zero_based=True) in categorical_extended.py
    type: 'step_integer',
    name: 'Integer / Ordinal Encoding',
    description: 'Convert categories to ordinal integers (0-based by default)',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    params: [
      { name: 'zero_based', type: 'boolean', label: 'Zero-Based Indexing', default: true },
    ],
  },
  {
    // Python: step_other(columns, threshold=0.05, other_label='other')
    type: 'step_other',
    name: 'Pool Infrequent Levels',
    description: 'Pool rare categorical levels into an "other" category',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    params: [
      { name: 'threshold', type: 'number', label: 'Min Frequency Threshold', default: 0.05, min: 0, max: 1, step: 0.01,
        description: 'Levels with frequency below this are pooled into "other"' },
      { name: 'other_label', type: 'string', label: 'Other Label', default: 'other' },
    ],
  },
  {
    // Python: step_novel(columns, novel_label='new') in categorical_extended.py
    type: 'step_novel',
    name: 'Handle Novel Levels',
    description: 'Assign unseen categorical levels at prediction time to a "novel" category',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    params: [
      { name: 'novel_label', type: 'string', label: 'Novel Label', default: 'new' },
    ],
  },
  {
    // Python: step_unknown(columns, unknown_label='_unknown_') in categorical_extended.py
    type: 'step_unknown',
    name: 'Handle Unknown Levels',
    description: 'Assign missing categorical values at prediction time to an "unknown" category',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    params: [
      { name: 'unknown_label', type: 'string', label: 'Unknown Label', default: '_unknown_' },
    ],
  },
  {
    type: 'step_target_encode',
    name: 'Target Encoding',
    description: 'Encode categorical columns using the target variable mean (smoothed via sklearn TargetEncoder)',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    supervised: true,
    params: [
      { name: 'smooth', type: 'string', label: 'Smoothing', default: 'auto', description: '"auto" or a float (higher = more regularization toward global mean)' },
    ],
  },
  {
    type: 'step_lencode_bayes',
    name: 'Likelihood Encode (Bayes)',
    description: 'Shrink each category mean toward the grand mean with prior_count. Not a replacement for target encoding.',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    supervised: true,
    params: [
      { name: 'prior_count', type: 'number', label: 'Prior Count', default: 5, min: 0.1, max: 100 },
    ],
  },
  {
    type: 'step_lencode_glm',
    name: 'Likelihood Encode (Ridge)',
    description: 'Encode categories by a ridge fit of the numeric outcome on one-hot levels. Not a binomial GLM.',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    supervised: true,
    params: [
      { name: 'alpha', type: 'number', label: 'Ridge Alpha', default: 1, min: 0, max: 100 },
    ],
  },
  {
    type: 'step_lencode_mixed',
    name: 'Likelihood Encode (Partial Pool)',
    description: 'Method-of-moments partial pooling of category means. Not a mixed-model fit.',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    supervised: true,
    params: [],
  },
  {
    // Backend alias: step_target — falls back to dummy encoding in executor
    type: 'step_target',
    name: 'Target Encoding (Legacy)',
    description: 'Target encoding for categorical columns (backend alias, falls back to dummy encoding)',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    supervised: true,
    params: [
      { name: 'smoothing', type: 'number', label: 'Smoothing', default: 1.0, min: 0, max: 100, step: 0.1 },
    ],
  },
  {
    // Python: step_ordinal — alias for step_integer in executor
    type: 'step_ordinal',
    name: 'Ordinal Encoding',
    description: 'Encode categorical columns as ordinal integers (alias for step_integer)',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    params: [],
  },
  // 04-H3: step_bin2factor removed — py_recipes has no such step (it crashed
  // every run that included it).
  {
    type: 'step_woe',
    name: 'Weight of Evidence',
    description: 'Weight of Evidence encoding for categorical columns with a binary target (0/1)',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    supervised: true,
    params: [
      { name: 'min_bin_size', type: 'integer', label: 'Min Bin Size', default: 10, min: 1, max: 1000, description: 'Categories with fewer observations are merged to "Other"' },
    ],
  },
  {
    // Python: step_quantile_encode(outcome, columns, quantile=0.5, smoothing=1.0)
    type: 'step_quantile_encode',
    name: 'Quantile Encoding',
    description: 'Quantile-based encoding for categorical variables — encodes categories using target quantiles',
    category: 'Encoding',
    columnSelector: 'all_nominal',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'quantile', type: 'number', label: 'Quantile', default: 0.5, min: 0, max: 1, step: 0.05,
        description: 'Target quantile to encode (0.5 = median)' },
      { name: 'smoothing', type: 'number', label: 'Smoothing', default: 1.0, min: 0, max: 100, step: 0.1 },
      { name: 'min_samples', type: 'integer', label: 'Min Samples', default: 1, min: 1, max: 100 },
    ],
  },
  {
    // Maps to step_discretize in the Python backend
    type: 'step_bin',
    name: 'Binning',
    description: 'Discretize numeric columns into bins (maps to step_discretize)',
    category: 'Encoding',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'num_breaks', type: 'integer', label: 'Number of Bins', default: 5, min: 2, max: 50 },
      { name: 'method', type: 'select', label: 'Method', default: 'quantile', options: [
        { value: 'quantile', label: 'Quantile' },
        { value: 'width', label: 'Equal Width' },
      ]},
    ],
  },
  {
    type: 'step_discretize',
    name: 'Discretize',
    description: 'Discretize numeric columns into equal-width or quantile bins',
    category: 'Encoding',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'num_breaks', type: 'integer', label: 'Number of Bins', default: 4, min: 2, max: 50 },
      { name: 'method', type: 'select', label: 'Binning Method', default: 'quantile', options: [
        { value: 'quantile', label: 'Quantile (equal frequency)' },
        { value: 'width', label: 'Equal Width' },
      ]},
    ],
  },
  {
    type: 'step_cut',
    name: 'Manual Cut Points',
    description: 'Cut numeric columns at user-specified thresholds',
    category: 'Encoding',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'breaks', type: 'string', label: 'Break Points', description: 'Comma-separated values, e.g. "0,10,50,100"', required: true },
      { name: 'include_lowest', type: 'boolean', label: 'Include Lowest', default: true },
    ],
  },
  {
    type: 'step_dt_discretiser',
    name: 'Decision Tree Discretization',
    description: 'Discretize continuous variables using optimal decision tree splits. Supervised — the library requires the outcome column (taken from the formula) to optimize the splits.',
    category: 'Encoding',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'cv', type: 'integer', label: 'CV Folds', default: 3, min: 2, max: 10 },
      { name: 'regression', type: 'boolean', label: 'Regression Mode', default: true },
    ],
  },
  {
    // Python: step_optimal_bin(outcome, columns, max_n_bins=5, strategy='cart')
    type: 'step_optimal_bin',
    name: 'Optimal Binning',
    description: 'Optimal binning using supervised decision tree splits for numeric columns',
    category: 'Encoding',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'max_n_bins', type: 'integer', label: 'Max Number of Bins', default: 5, min: 2, max: 20 },
      { name: 'min_bin_size', type: 'number', label: 'Min Bin Size (fraction)', default: 0.05, min: 0.01, max: 0.5, step: 0.01 },
      { name: 'strategy', type: 'select', label: 'Strategy', default: 'cart', options: [
        { value: 'cart', label: 'CART' },
        { value: 'quantile', label: 'Quantile' },
        { value: 'uniform', label: 'Uniform' },
      ]},
      { name: 'output_type', type: 'select', label: 'Output Type', default: 'bin_index', options: [
        { value: 'bin_index', label: 'Bin Index (integer)' },
        { value: 'woe', label: 'Weight of Evidence' },
        { value: 'bin_label', label: 'Bin Label (categorical)' },
      ]},
    ],
  },
];

// ============================================
// Feature Engineering Steps
// ============================================
const FEATURE_ENGINEERING_STEPS: StepDefinition[] = [
  {
    type: 'step_poly',
    name: 'Polynomial Features',
    description: 'Create polynomial terms up to specified degree',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'degree', type: 'integer', label: 'Polynomial Degree', default: 2, min: 2, max: 5 },
      { name: 'include_interactions', type: 'boolean', label: 'Include Interactions', default: false },
    ],
  },
  {
    type: 'step_interact',
    name: 'Interaction Terms',
    description: 'Create interaction terms between columns',
    category: 'Feature Engineering',
    columnSelector: 'all_predictors',
    params: [],
  },
  {
    type: 'step_ratio',
    name: 'Ratio Features',
    description: 'Create ratio of two numeric columns',
    category: 'Feature Engineering',
    columnSelector: 'custom',
    params: [
      { name: 'numerator', type: 'columns', label: 'Numerator Column', required: true },
      { name: 'denominator', type: 'columns', label: 'Denominator Column', required: true },
    ],
  },
  {
    // Python: step_ns() in basis.py — natural splines
    type: 'step_spline',
    name: 'Natural Splines',
    description: 'Create natural cubic spline basis functions. Maps to step_ns().',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'deg_free', type: 'integer', label: 'Degrees of Freedom', default: 3, min: 1, max: 20 },
    ],
  },
  {
    // Python: step_bs() in basis.py — B-splines
    type: 'step_bs',
    name: 'B-Splines',
    description: 'Create B-spline basis functions',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'deg_free', type: 'integer', label: 'Degrees of Freedom', default: 3, min: 1, max: 20 },
      { name: 'degree', type: 'integer', label: 'Spline Degree', default: 3, min: 1, max: 5 },
    ],
  },
  {
    type: 'step_harmonic',
    name: 'Harmonic Features',
    description: 'Create sine/cosine harmonic features',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'frequency', type: 'integer', label: 'Frequency', default: 1, min: 1, max: 100 },
      { name: 'cycle_size', type: 'integer', label: 'Cycle Size', default: 12 },
    ],
  },
  {
    type: 'step_mutate',
    name: 'Custom Transform',
    description: 'Create or modify columns using a custom expression (e.g. "col_a * col_b")',
    category: 'Feature Engineering',
    params: [
      { name: 'new_name', type: 'string', label: 'New Column Name', required: true, description: 'Name for the new/modified column' },
      // 04-H2: evaluated via pandas DataFrame.eval — column arithmetic and
      // math functions like log(x)/sqrt(x) work; np.* prefixes do not.
      { name: 'expression', type: 'string', label: 'Expression', required: true, description: 'pandas eval expression, e.g. "col_a + col_b" or "log(price)"' },
    ],
  },
  {
    type: 'step_ns',
    name: 'Natural Splines (ns)',
    description: 'Create natural spline basis with boundary knots (alternative to step_spline)',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'df', type: 'integer', label: 'Degrees of Freedom', default: 3, min: 1, max: 20 },
    ],
  },
  {
    // Backend alias: step_spline_b — B-spline basis expansion (alias for step_bs)
    type: 'step_spline_b',
    name: 'B-Spline Basis (spline_b)',
    description: 'B-spline basis expansion (backend alias for step_bs)',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'deg_free', type: 'integer', label: 'Degrees of Freedom', default: 5, min: 2, max: 20 },
      { name: 'degree', type: 'integer', label: 'Spline Degree', default: 3, min: 1, max: 5 },
    ],
  },
  {
    type: 'step_h_stat',
    name: 'H-Statistic Interactions',
    description: 'Detect and create interaction features using Friedman\'s H-statistic',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'top_n', type: 'integer', label: 'Top N Interactions', default: 10, min: 1, max: 50 },
      { name: 'n_estimators', type: 'integer', label: 'Number of Trees', default: 100, min: 10, max: 500 },
      { name: 'max_depth', type: 'integer', label: 'Max Tree Depth', default: 5, min: 2, max: 20 },
    ],
  },
  {
    type: 'step_dt_features',
    name: 'Decision Tree Features',
    description: 'Create new features by combining existing ones through decision tree splits. Supervised — the library requires the outcome column (taken from the formula) to train the feature-extraction trees.',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'cv', type: 'integer', label: 'CV Folds', default: 3, min: 2, max: 10 },
      { name: 'regression', type: 'boolean', label: 'Regression Mode', default: true },
    ],
  },
  {
    type: 'step_splitwise',
    name: 'SplitWise Encoding',
    description: 'Adaptive dummy encoding using shallow decision tree splits',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'transformation_mode', type: 'select', label: 'Mode', default: 'univariate', options: [
        { value: 'univariate', label: 'Univariate' },
        { value: 'iterative', label: 'Iterative' },
      ]},
      { name: 'min_support', type: 'number', label: 'Min Support', default: 0.1, min: 0.01, max: 0.5, step: 0.01 },
      { name: 'criterion', type: 'select', label: 'Criterion', default: 'AIC', options: [
        { value: 'AIC', label: 'AIC' },
        { value: 'BIC', label: 'BIC' },
      ]},
      { name: 'feature_type', type: 'select', label: 'Feature Type', default: 'dummies', options: [
        { value: 'dummies', label: 'Dummies' },
        { value: 'interactions', label: 'Interactions' },
        { value: 'both', label: 'Both' },
      ]},
    ],
  },
  {
    // 04-H2: runs via step_safe_v2 in the executor (a JSON config cannot
    // supply the pre-fitted surrogate that SAFE v1 requires; v2 auto-fits a
    // GradientBoosting surrogate at prep time on training data only).
    type: 'step_safe',
    name: 'SAFE Feature Extraction',
    description: 'Surrogate Assisted Feature Extraction for interpretable models (auto-fitted surrogate, runs as SAFE v2)',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'penalty', type: 'number', label: 'Changepoint Penalty', default: 10.0, min: 0.1, max: 100, step: 0.1 },
      { name: 'top_n', type: 'integer', label: 'Top N Features', description: 'Leave empty for all', min: 1, max: 100 },
      { name: 'max_thresholds', type: 'integer', label: 'Max Thresholds per Feature', default: 5, min: 1, max: 20 },
      { name: 'importance_method', type: 'select', label: 'Importance Method', default: 'lasso', options: [
        { value: 'lasso', label: 'Lasso' },
        { value: 'ridge', label: 'Ridge' },
        { value: 'permutation', label: 'Permutation' },
        { value: 'hybrid', label: 'Hybrid' },
      ]},
    ],
  },
  {
    type: 'step_safe_v2',
    name: 'SAFE v2 Feature Extraction',
    description: 'SAFE v2 with auto-fitted surrogate model and importance-based selection',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'penalty', type: 'number', label: 'Changepoint Penalty', default: 10.0, min: 0.1, max: 100, step: 0.1 },
      { name: 'top_n', type: 'integer', label: 'Top N Features', description: 'Leave empty for all', min: 1, max: 100 },
      { name: 'max_thresholds', type: 'integer', label: 'Max Thresholds per Feature', default: 5, min: 1, max: 20 },
      { name: 'importance_method', type: 'select', label: 'Importance Method', default: 'lasso', options: [
        { value: 'lasso', label: 'Lasso' },
        { value: 'ridge', label: 'Ridge' },
        { value: 'permutation', label: 'Permutation' },
        { value: 'hybrid', label: 'Hybrid' },
      ]},
    ],
  },
  // step_eix lives under Feature Selection below. The executor gives it an
  // unfitted booster that is fitted inside prep on the training split.
  {
    // Python: step_sir(outcome, columns, n_directions=2, n_slices=10)
    type: 'step_sir',
    name: 'Sliced Inverse Regression',
    description: 'Supervised dimensionality reduction via Sliced Inverse Regression (SIR)',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'n_directions', type: 'integer', label: 'Number of Directions', default: 2, min: 1, max: 20 },
      { name: 'n_slices', type: 'integer', label: 'Number of Slices', default: 10, min: 2, max: 50 },
      { name: 'standardize', type: 'boolean', label: 'Standardize First', default: true },
      { name: 'drop_original', type: 'boolean', label: 'Drop Original Columns', default: true },
    ],
  },
  {
    // Python: step_scaled_pca(outcome, columns, n_components=2, scale_method='ols')
    type: 'step_scaled_pca',
    name: 'Scaled PCA',
    description: 'Supervised PCA that scales features by their relationship to outcome before applying PCA',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'n_components', type: 'integer', label: 'Number of Components', default: 2, min: 1, max: 50 },
      { name: 'scale_method', type: 'select', label: 'Scaling Method', default: 'ols', options: [
        { value: 'ols', label: 'OLS Coefficients' },
        { value: 'correlation', label: 'Correlation' },
      ]},
    ],
  },
  {
    // Python: step_fpca(columns, n_components=2, smooth=False, n_basis=10)
    type: 'step_fpca',
    name: 'Functional PCA',
    description: 'Functional PCA for time series features — treats each column as a function over time',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'n_components', type: 'integer', label: 'Number of Components', default: 2, min: 1, max: 20 },
      { name: 'smooth', type: 'boolean', label: 'Smooth Functions', default: false },
      { name: 'n_basis', type: 'integer', label: 'Basis Functions', default: 10, min: 3, max: 50 },
    ],
  },
  {
    // Python: step_math_features(columns, functions=['log','sqrt','square'], drop_original=False)
    type: 'step_math_features',
    name: 'Math Features',
    description: 'Create mathematical combination features (log, sqrt, square, reciprocal, etc.)',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'functions', type: 'string', label: 'Functions (comma-separated)', default: 'log,sqrt,square',
        description: 'e.g. log,sqrt,square,reciprocal,abs,exp' },
      { name: 'drop_original', type: 'boolean', label: 'Drop Original Columns', default: false },
    ],
  },
  {
    // Python: step_relative_features(columns, reference, functions=['ratio','diff','pct_diff'])
    type: 'step_relative_features',
    name: 'Relative Features',
    description: 'Create relative/ratio features between columns and a reference column',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'reference', type: 'string', label: 'Reference Column', required: true,
        description: 'Column to compute relative features against' },
      { name: 'functions', type: 'string', label: 'Functions (comma-separated)', default: 'ratio,diff,pct_diff',
        description: 'e.g. ratio,diff,pct_diff,log_ratio' },
      { name: 'drop_original', type: 'boolean', label: 'Drop Original Columns', default: false },
    ],
  },
  {
    // Python: step_dt_pred_features(outcome, columns, max_depth=3, min_samples_leaf=20, task='regression')
    type: 'step_dt_pred_features',
    name: 'DT Prediction Features',
    description: 'Create prediction features from decision tree models fitted on subsets of predictors',
    category: 'Feature Engineering',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'max_depth', type: 'integer', label: 'Max Depth', default: 3, min: 1, max: 10 },
      { name: 'min_samples_leaf', type: 'integer', label: 'Min Samples Leaf', default: 20, min: 1, max: 100 },
      { name: 'n_trees', type: 'integer', label: 'Number of Trees', default: 1, min: 1, max: 10 },
      { name: 'drop_original', type: 'boolean', label: 'Drop Original Columns', default: false },
    ],
  },
];

// ============================================
// Dimension Reduction Steps
// ============================================
const DIMENSION_REDUCTION_STEPS: StepDefinition[] = [
  {
    type: 'step_pca',
    name: 'PCA',
    description: 'Principal Component Analysis for dimension reduction',
    category: 'Dimension Reduction',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'num_comp', type: 'integer', label: 'Number of Components', default: 5, min: 1, max: 100 },
      { name: 'threshold', type: 'number', label: 'Variance Threshold', default: 0, min: 0, max: 1, description: 'If > 0, select components to explain this variance ratio' },
    ],
  },
  {
    type: 'step_ica',
    name: 'ICA',
    description: 'Independent Component Analysis',
    category: 'Dimension Reduction',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'num_comp', type: 'integer', label: 'Number of Components', default: 5, min: 1, max: 100 },
    ],
  },
  {
    type: 'step_kpca',
    name: 'Kernel PCA',
    description: 'Kernel Principal Component Analysis',
    category: 'Dimension Reduction',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'num_comp', type: 'integer', label: 'Number of Components', default: 5, min: 1, max: 100 },
      { name: 'kernel', type: 'select', label: 'Kernel', default: 'rbf', options: [
        { value: 'rbf', label: 'RBF' },
        { value: 'poly', label: 'Polynomial' },
        { value: 'sigmoid', label: 'Sigmoid' },
        { value: 'cosine', label: 'Cosine' },
      ]},
    ],
  },
  {
    type: 'step_pca_sparse',
    name: 'Sparse PCA',
    description: 'L1-sparse principal components (sklearn SparsePCA). Unsupervised.',
    category: 'Dimension Reduction',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'num_comp', type: 'integer', label: 'Number of Components', default: 2, min: 1, max: 50 },
      { name: 'alpha', type: 'number', label: 'L1 Penalty', default: 1, min: 0, max: 10 },
    ],
  },
  {
    type: 'step_umap',
    name: 'UMAP',
    description: 'UMAP embedding. Requires the optional umap extra (umap-learn) when the workflow runs.',
    category: 'Dimension Reduction',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'n_neighbors', type: 'integer', label: 'Neighbors', default: 15, min: 2, max: 100 },
      { name: 'n_components', type: 'integer', label: 'Components', default: 2, min: 1, max: 50 },
      { name: 'min_dist', type: 'number', label: 'Minimum Distance', default: 0.1, min: 0, max: 1 },
    ],
  },
  {
    type: 'step_pls',
    name: 'PLS',
    description: 'Partial Least Squares',
    category: 'Dimension Reduction',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'num_comp', type: 'integer', label: 'Number of Components', default: 5, min: 1, max: 100 },
    ],
  },
];

// ============================================
// Time Series Steps
// ============================================
const TIME_SERIES_STEPS: StepDefinition[] = [
  {
    // FIX: Python signature is step_lag(columns, lags: List[int]).
    // Param is 'lags' (list), not 'lag' (range). UI encodes as comma-separated string.
    type: 'step_lag',
    name: 'Lag Features',
    description: 'Create lagged versions of columns',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'lags', type: 'string', label: 'Lag Values (comma-separated)', default: '1,7,14',
        description: 'e.g. "1,7,14" creates lag_1, lag_7, lag_14 columns' },
      { name: 'group_by', type: 'columns', label: 'Group By', description: 'Reset lags per series on panel data (optional)' },
    ],
  },
  {
    // FIX: Python signature is step_lead(columns, leads: List[int]).
    // Param is 'leads' (list), not 'lead' (range).
    type: 'step_lead',
    name: 'Lead Features',
    description: 'Create lead (future) versions of columns',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'leads', type: 'string', label: 'Lead Values (comma-separated)', default: '1,7',
        description: 'e.g. "1,7" creates lead_1, lead_7 columns' },
    ],
  },
  {
    type: 'step_diff',
    name: 'Differencing',
    description: 'Calculate differences between consecutive values',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'lag', type: 'integer', label: 'Difference Lag', default: 1, min: 1, max: 365 },
      { name: 'differences', type: 'integer', label: 'Order of Differencing', default: 1, min: 1, max: 3 },
    ],
  },
  {
    type: 'step_pct_change',
    name: 'Percent Change',
    description: 'Calculate percentage change from previous value',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'periods', type: 'integer', label: 'Periods', default: 1, min: 1, max: 365 },
    ],
  },
  {
    type: 'step_cumcount_sign',
    name: 'Sign Run Length',
    description: 'Consecutive same-sign run length (streak).',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'zero_handling', type: 'select', label: 'Zero Handling', default: 'own_sign', options: [
        { value: 'own_sign', label: 'Own sign (zero is its own run)' },
        { value: 'carry', label: 'Carry (continue prior run)' },
        { value: 'reset', label: 'Reset (break the run)' },
      ]},
      { name: 'nan_handling', type: 'select', label: 'NaN Handling', default: 'skip', options: [
        { value: 'skip', label: 'Skip' },
        { value: 'reset', label: 'Reset' },
      ]},
      { name: 'start_at', type: 'integer', label: 'Start At', default: 1, min: 0, max: 1,
        description: 'Run-length count origin: 1 (1-indexed) or 0 (count of prior confirmations)' },
      { name: 'group_by', type: 'columns', label: 'Group By', description: 'Reset streaks per series on panel data (optional)' },
    ],
  },
  {
    // DATA LEAKAGE PREVENTION: closed='left' is the correct default — excludes the current
    // observation from the rolling window to prevent leakage in time series models.
    type: 'step_rolling',
    name: 'Rolling Statistics',
    description: 'Calculate rolling window statistics',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'window', type: 'integer', label: 'Window Size', default: 7, min: 2, max: 365 },
      { name: 'stats', type: 'string', label: 'Statistics (comma-separated)', default: 'mean',
        description: 'e.g. mean,std,min,max,sum,median' },
      { name: 'closed', type: 'select', label: 'Window Boundary', default: 'left', options: [
        { value: 'left', label: 'Exclude current (prevents leakage)' },
        { value: 'both', label: 'Include current' },
      ], description: 'Use left to prevent data leakage in time series' },
      { name: 'group_by', type: 'columns', label: 'Group By', description: 'Reset rolling windows per series on panel data (optional)' },
    ],
  },
  {
    // FIX: Python signature is step_ewm(columns, span=10, statistics=['mean']).
    // Param 'statistics' is plural (list), not 'span' replacing 'alpha'.
    type: 'step_ewm',
    name: 'Exponential Moving Average',
    description: 'Calculate exponentially weighted moving statistics',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'span', type: 'integer', label: 'Span', default: 10, min: 1, max: 365,
        description: 'Span for exponential weighting (smaller = more weight on recent obs)' },
      { name: 'statistics', type: 'string', label: 'Statistics (comma-separated)', default: 'mean',
        description: 'e.g. mean,std,var' },
    ],
  },
  {
    // DATA LEAKAGE PREVENTION: exclude_current=true is the correct default — excludes the
    // current observation from the expanding window to prevent leakage in time series.
    // FIX: Python param is 'statistics' (plural, list), not 'statistic' (singular select).
    type: 'step_expanding',
    name: 'Expanding Statistics',
    description: 'Calculate expanding window statistics (cumulative)',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'statistics', type: 'string', label: 'Statistics (comma-separated)', default: 'mean',
        description: 'e.g. mean,std,min,max,sum' },
      { name: 'exclude_current', type: 'boolean', label: 'Exclude Current', default: true,
        description: 'Exclude current observation to prevent data leakage' },
      { name: 'min_periods', type: 'integer', label: 'Min Periods', default: 1, min: 1 },
    ],
  },
  {
    type: 'step_date',
    name: 'Date Features',
    description: 'Extract features from date columns',
    category: 'Time Series',
    columnSelector: 'custom',
    params: [
      { name: 'features', type: 'select', label: 'Features to Extract', default: 'all', options: [
        { value: 'all', label: 'All Features' },
        { value: 'basic', label: 'Basic (year, month, day)' },
        { value: 'week', label: 'Week Features' },
        { value: 'seasonal', label: 'Seasonal (quarter, season)' },
      ]},
    ],
  },
  {
    type: 'step_holiday',
    name: 'Holiday Features',
    description: 'Create holiday indicator features',
    category: 'Time Series',
    columnSelector: 'custom',
    params: [
      { name: 'country', type: 'select', label: 'Country', default: 'US', options: [
        { value: 'US', label: 'United States' },
        { value: 'UK', label: 'United Kingdom' },
        { value: 'DE', label: 'Germany' },
        { value: 'FR', label: 'France' },
      ]},
    ],
  },
  {
    type: 'step_fourier',
    name: 'Fourier Features',
    description: 'Create Fourier series features for seasonality',
    category: 'Time Series',
    columnSelector: 'custom',
    params: [
      { name: 'period', type: 'integer', label: 'Period', default: 365, min: 2, max: 365 },
      { name: 'K', type: 'integer', label: 'Number of Pairs (K)', default: 3, min: 1, max: 25 },
    ],
  },
  {
    type: 'step_timeseries_signature',
    name: 'Time Series Signature',
    description: 'Generate comprehensive time series features (pytimetk)',
    category: 'Time Series',
    columnSelector: 'custom',
    params: [],
  },
  {
    // FIX: Python default model is 'l2' (not 'rbf'). 'rbf' is a valid option but not the default.
    // Added min_size param (Python default 10).
    type: 'step_detect_regime',
    name: 'Regime Detection',
    description: 'Detects structural breakpoints and regime changes using the ruptures library. Creates a regime indicator column.',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'model', type: 'select', label: 'Kernel model', default: 'l2', options: [
        { value: 'l2', label: 'L2 (least squares)' },
        { value: 'l1', label: 'L1' },
        { value: 'rbf', label: 'RBF' },
        { value: 'normal', label: 'Normal' },
        { value: 'ar', label: 'AR' },
      ]},
      { name: 'n_bkps', type: 'integer', label: 'Number of breakpoints', default: 3, min: 1, max: 20,
        description: 'Number of breakpoints (leave 0 for penalty-based)' },
      { name: 'penalty', type: 'number', label: 'Penalty', default: 3.0, step: 0.1,
        description: 'Penalty for detection (higher = fewer breakpoints). Used when n_bkps not set.' },
      { name: 'min_size', type: 'integer', label: 'Min Segment Size', default: 10, min: 2, max: 100,
        description: 'Minimum number of samples per segment' },
    ],
  },
  {
    type: 'step_detect_regime_causal',
    name: 'Causal Regime Detection',
    description: 'Point-in-time regime labels. Each row is segmented from an expanding window that ends at that row, so a later level shift cannot relabel earlier rows.',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'model', type: 'select', label: 'Kernel model', default: 'l2', options: [
        { value: 'l2', label: 'L2 (least squares)' },
        { value: 'l1', label: 'L1' },
        { value: 'rbf', label: 'RBF' },
        { value: 'normal', label: 'Normal' },
        { value: 'ar', label: 'AR' },
      ]},
      { name: 'n_bkps', type: 'integer', label: 'Number of breakpoints', default: 3, min: 1, max: 20,
        description: 'Number of breakpoints (leave 0 for penalty-based)' },
      { name: 'penalty', type: 'number', label: 'Penalty', default: 3.0, step: 0.1,
        description: 'Penalty for detection (higher = fewer breakpoints). Used when n_bkps not set.' },
      { name: 'min_size', type: 'integer', label: 'Min Segment Size', default: 10, min: 2, max: 100,
        description: 'Minimum number of samples per segment' },
    ],
  },
  {
    // FIX: Python params are 'test' (adf/kpss/both) and 'max_diff', not 'method'/'diff'.
    // The dashboard previously had wrong param name 'method' with options 'diff','log_diff','detrend'.
    type: 'step_stationary',
    name: 'Stationarity Transform',
    description: 'Apply differencing until stationarity is achieved (ADF/KPSS test)',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'test', type: 'select', label: 'Stationarity Test', default: 'adf', options: [
        { value: 'adf', label: 'ADF (Augmented Dickey-Fuller)' },
        { value: 'kpss', label: 'KPSS' },
        { value: 'both', label: 'Both (ADF + KPSS)' },
      ]},
      { name: 'max_diff', type: 'integer', label: 'Max Differencing Order', default: 2, min: 1, max: 3 },
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.01, max: 0.1, step: 0.01 },
      { name: 'group_by', type: 'columns', label: 'Group By', description: 'Test/difference stationarity per series on panel data (optional)' },
      { name: 'suffix', type: 'string', label: 'Output Suffix', default: '_diff',
        description: 'New column suffix; leave blank or set to "none" to overwrite the source column (legacy behavior)' },
      { name: 'keep_original', type: 'boolean', label: 'Keep Original Column', default: true,
        description: 'Keep the pre-differenced column alongside the new `<col>_diff` column' },
    ],
  },
  // 04-H3: step_cointegration removed — duplicate of step_select_cointegration
  // (Feature Selection category) with a non-existent backing method. The
  // executor keeps a step_cointegration -> step_select_cointegration alias for
  // saved configs.
  {
    // Python: step_deseasonalize(columns, period, model='additive', method='stl')
    type: 'step_deseasonalize',
    name: 'Deseasonalize',
    description: 'Remove seasonal component from time series using STL or classical decomposition',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'period', type: 'integer', label: 'Seasonal Period', default: 12, min: 2,
        description: 'e.g. 12 for monthly, 7 for weekly. Leave blank for auto-detection.' },
      { name: 'model', type: 'select', label: 'Decomposition Model', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ]},
      { name: 'method', type: 'select', label: 'Method', default: 'stl', options: [
        { value: 'stl', label: 'STL (Seasonal-Trend decomposition)' },
        { value: 'classical', label: 'Classical' },
      ]},
    ],
  },
  {
    // Python: step_detrend(columns, method='linear', breakpoints=0)
    type: 'step_detrend',
    name: 'Detrend',
    description: 'Remove trend component from time series',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'method', type: 'select', label: 'Method', default: 'linear', options: [
        { value: 'linear', label: 'Linear (fit and subtract trend line)' },
        { value: 'constant', label: 'Constant (subtract mean)' },
      ]},
      { name: 'breakpoints', type: 'integer', label: 'Breakpoints', default: 0, min: 0, max: 10,
        description: 'Number of breakpoints for piecewise linear detrending (0 = single line). Only used when method=linear.' },
    ],
  },
  {
    type: 'step_best_lag',
    name: 'Optimal Lag Selection',
    description: 'Automatically select optimal lags using Granger causality test',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'max_lag', type: 'integer', label: 'Maximum Lag to Test', default: 12, min: 1, max: 52 },
      { name: 'test', type: 'select', label: 'Test Method', default: 'ssr_ftest', options: [
        { value: 'ssr_ftest', label: 'SSR F-Test' },
        { value: 'ssr_chi2test', label: 'SSR Chi-Square' },
        { value: 'lrtest', label: 'Likelihood Ratio' },
        { value: 'params_ftest', label: 'Parameters F-Test' },
      ]},
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.01, max: 0.2, step: 0.01 },
    ],
  },
  {
    type: 'step_clean_anomalies',
    name: 'Clean Time Series Anomalies',
    description: 'Detect and clean anomalies in time series via STL decomposition. The library requires a date column (taken from the configured date role); the step is skipped if no date role is set.',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'method', type: 'select', label: 'Detection Method', default: 'stl', options: [
        { value: 'stl', label: 'STL Decomposition' },
        { value: 'twitter', label: 'Twitter (S-H-ESD)' },
      ]},
      { name: 'decomp', type: 'select', label: 'Decomposition', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ]},
      { name: 'clean', type: 'select', label: 'Cleaning Strategy', default: 'min_max', options: [
        { value: 'min_max', label: 'Cap at Min/Max' },
        { value: 'linear', label: 'Linear Interpolation' },
      ]},
      { name: 'iqr_alpha', type: 'number', label: 'IQR Alpha', default: 0.05, min: 0.01, max: 0.5, step: 0.01 },
      { name: 'max_anomalies', type: 'number', label: 'Max Anomaly Proportion', default: 0.2, min: 0.01, max: 0.5, step: 0.01 },
    ],
  },
  {
    type: 'step_permutation_entropy',
    name: 'Permutation Entropy',
    // PM (I13): the library step_permutation_entropy(columns, window, order,
    // normalize, date_col, group_col, prefix) has NO 'delay' param — the old
    // 'delay' field was dead (silently dropped by the backend) and is removed.
    description: 'Calculate permutation entropy for time series complexity measurement',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'order', type: 'integer', label: 'Permutation Order', default: 3, min: 2, max: 7 },
    ],
  },
  {
    type: 'step_weight_time_decay',
    name: 'Time Decay Weighting',
    description: 'Apply time decay weights — higher weight to more recent observations. The library requires a date column (taken from the configured date role); the step is skipped if no date role is set.',
    category: 'Time Series',
    params: [
      { name: 'decay', type: 'number', label: 'Decay Rate', default: 0.1, min: 0.001, max: 1, step: 0.01,
        description: 'Higher values = faster decay of older observations (mapped to the library decay_rate parameter)' },
      { name: 'method', type: 'select', label: 'Decay Method', default: 'exponential', options: [
        { value: 'exponential', label: 'Exponential' },
        { value: 'linear', label: 'Linear' },
        { value: 'piecewise', label: 'Piecewise' },
      ]},
    ],
  },
  {
    // Python: step_vmd(columns, K=3, alpha=2000.0, tau=0.0, tol=1e-7, max_iter=500)
    type: 'step_vmd',
    name: 'Variational Mode Decomposition',
    description: 'Decompose time series into intrinsic mode functions using VMD algorithm',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'K', type: 'integer', label: 'Number of Modes', default: 3, min: 1, max: 10,
        description: 'Number of modes to decompose into' },
      { name: 'alpha', type: 'number', label: 'Bandwidth Constraint', default: 2000, min: 100, max: 10000,
        description: 'Data-fidelity constraint balancing parameter' },
      { name: 'drop_original', type: 'boolean', label: 'Drop Original Columns', default: false },
    ],
  },
  {
    // Python: step_breakpoint_dummies(columns, n_breakpoints='auto', method='pelt', cost_model='l2')
    type: 'step_breakpoint_dummies',
    name: 'Breakpoint Dummies',
    description: 'Create dummy variables for structural breakpoints detected in time series',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'n_breakpoints', type: 'integer', label: 'Number of Breakpoints', default: 3, min: 1, max: 20,
        description: 'Number of breakpoints to detect (0 for auto/penalty-based)' },
      { name: 'method', type: 'select', label: 'Detection Method', default: 'pelt', options: [
        { value: 'pelt', label: 'PELT (Pruned Exact)' },
        { value: 'binseg', label: 'Binary Segmentation' },
        { value: 'window', label: 'Window-based' },
      ]},
      { name: 'cost_model', type: 'select', label: 'Cost Model', default: 'l2', options: [
        { value: 'l2', label: 'L2 (least squares)' },
        { value: 'l1', label: 'L1' },
        { value: 'rbf', label: 'RBF' },
        { value: 'normal', label: 'Normal' },
      ]},
      { name: 'min_segment_size', type: 'integer', label: 'Min Segment Size', default: 10, min: 2, max: 100 },
      { name: 'encoding', type: 'select', label: 'Encoding', default: 'dummies', options: [
        { value: 'dummies', label: 'Dummies' },
        { value: 'regime_id', label: 'Regime ID' },
      ]},
    ],
  },
  {
    // Python: step_cyclic_encode(column, features=None, include_original=False,
    //   keep_original_date=False). Operates on a single datetime column.
    type: 'step_cyclic_encode',
    name: 'Cyclic Date Encoding',
    description: 'Encode circular/periodic datetime features (month, day-of-week, hour, …) as sin/cos pairs so adjacent cycle positions (e.g. December and January) are close in feature space.',
    category: 'Time Series',
    columnSelector: 'custom',
    params: [
      { name: 'column', type: 'columns', label: 'Datetime Column', required: true,
        description: 'Single datetime column to extract and encode features from' },
      { name: 'features', type: 'string', label: 'Features (comma-separated)', default: 'month,dayofweek,hour',
        description: 'Any of: month, dayofweek, dayofyear, hour, minute, second, quarter, week' },
      { name: 'include_original', type: 'boolean', label: 'Include Integer Features', default: false,
        description: 'Also include the original integer-encoded features' },
      { name: 'keep_original_date', type: 'boolean', label: 'Keep Datetime Column', default: false },
    ],
  },
  {
    // Python: step_lag_auto(columns=None, outcome=None, max_lag=20, alpha=0.05,
    //   method='acf', min_lags=1, max_lags=None)
    type: 'step_lag_auto',
    name: 'Auto Lag Features',
    description: 'Automatically select and create lag features via ACF/PACF/CCF significance — identifies statistically significant lags, then builds <col>_lag_<n> features for those lags only.',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column',
        description: "Required only when method='ccf' (cross-correlation with the outcome)" },
      { name: 'max_lag', type: 'integer', label: 'Maximum Lag', default: 20, min: 1, max: 365,
        description: 'Maximum lag to test for significance' },
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.01, max: 0.2, step: 0.01,
        description: 'Significance level for the ACF/PACF/CCF confidence intervals' },
      { name: 'method', type: 'select', label: 'Lag-Selection Method', default: 'acf', options: [
        { value: 'acf', label: 'ACF (autocorrelation)' },
        { value: 'pacf', label: 'PACF (partial autocorrelation)' },
        { value: 'ccf', label: 'CCF (cross-correlation with outcome)' },
      ]},
      { name: 'min_lags', type: 'integer', label: 'Min Lags per Feature', default: 1, min: 0, max: 50 },
      { name: 'max_lags', type: 'integer', label: 'Max Lags per Feature', min: 1, max: 50,
        description: 'Cap on lags selected per feature (blank = no cap)' },
    ],
  },
  {
    // Python: step_spectral(columns=None, fft_coefficients=10, include_phase=False,
    //   welch_psd=True, welch_nperseg=None, spectral_entropy=True,
    //   dominant_frequencies=3, band_powers=None)
    type: 'step_spectral',
    name: 'Spectral Features',
    description: 'Extract frequency-domain (FFT / spectral) features — FFT magnitude/phase coefficients, Welch PSD, dominant frequencies, and spectral entropy. Each feature is a per-column scalar broadcast to all rows.',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'fft_coefficients', type: 'integer', label: 'FFT Coefficients', default: 10, min: 0, max: 100,
        description: 'Number of FFT magnitude coefficients to include' },
      { name: 'include_phase', type: 'boolean', label: 'Include Phase', default: false,
        description: 'Also include FFT phase coefficients' },
      { name: 'welch_psd', type: 'boolean', label: 'Welch PSD', default: true,
        description: 'Compute Welch power spectral density features' },
      { name: 'welch_nperseg', type: 'integer', label: 'Welch Segment Length', min: 2, max: 4096,
        description: 'Segment length for Welch PSD (blank = len(data) // 4)' },
      { name: 'spectral_entropy', type: 'boolean', label: 'Spectral Entropy', default: true },
      { name: 'dominant_frequencies', type: 'integer', label: 'Dominant Frequencies', default: 3, min: 0, max: 50,
        description: 'Number of dominant frequencies (by power) to extract' },
    ],
  },
  {
    // Python: step_wavelet(columns=None, wavelet='db4', level=4, features=None)
    type: 'step_wavelet',
    name: 'Wavelet Features',
    description: 'Extract wavelet (time-frequency) features — decomposes columns via discrete wavelet transform (PyWavelets) and extracts per-level statistics from the coefficients.',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'wavelet', type: 'string', label: 'Wavelet Family', default: 'db4',
        description: "e.g. 'db4', 'haar', 'sym5', 'coif3'" },
      { name: 'level', type: 'integer', label: 'Decomposition Level', default: 4, min: 1, max: 12 },
      { name: 'features', type: 'string', label: 'Features (comma-separated)', default: 'energy,entropy',
        description: 'Any of: energy, entropy, mean, std' },
    ],
  },
  {
    // Python: step_tsfresh(columns=None, id_column=None, time_column=None,
    //   feature_set='efficient', select_features=True, outcome=None, fdr_level=0.05,
    //   n_jobs=1, disable_progressbar=True). Requires the tsfresh package.
    type: 'step_tsfresh',
    name: 'tsfresh Features',
    description: 'Automated time series feature extraction using tsfresh — statistical, temporal, and frequency-domain features with optional hypothesis-test-based selection against the outcome. Requires: pip install tsfresh.',
    category: 'Time Series',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'id_column', type: 'string', label: 'ID Column',
        description: 'Column identifying time series instances (panel data)' },
      { name: 'time_column', type: 'string', label: 'Time Column',
        description: 'Column containing the time index (blank = row index)' },
      { name: 'feature_set', type: 'select', label: 'Feature Set', default: 'efficient', options: [
        { value: 'minimal', label: 'Minimal (~10)' },
        { value: 'efficient', label: 'Efficient (~100)' },
        { value: 'comprehensive', label: 'Comprehensive (~800)' },
      ]},
      { name: 'select_features', type: 'boolean', label: 'Select Features', default: true,
        description: 'Use tsfresh hypothesis-test feature selection (requires an outcome)' },
      { name: 'outcome', type: 'string', label: 'Outcome Column',
        description: 'Outcome variable for selection (required when Select Features is on)' },
      { name: 'fdr_level', type: 'number', label: 'FDR Level', default: 0.05, min: 0.001, max: 0.5, step: 0.001,
        description: 'False discovery rate for selection (Benjamini-Hochberg)' },
      { name: 'n_jobs', type: 'integer', label: 'Parallel Jobs', default: 1, min: -1, max: 32,
        description: '-1 for all cores' },
    ],
  },
  {
    type: 'step_degree_days',
    name: 'Degree Days',
    description: 'Heating or cooling degree days. The base temperature is chosen at prep unless base is set. Supervised kink test.',
    category: 'Time Series',
    columnSelector: 'custom',
    supervised: true,
    params: [
      { name: 'temperature_column', type: 'string', label: 'Temperature Column', default: 'temperature' },
      { name: 'kind', type: 'select', label: 'Kind', default: 'hdd', options: [
        { value: 'hdd', label: 'Heating (HDD)' },
        { value: 'cdd', label: 'Cooling (CDD)' },
      ]},
      { name: 'base', type: 'number', label: 'Base Temperature', description: 'Blank searches a base grid against the outcome' },
      { name: 'alpha', type: 'number', label: 'Kink-test Alpha', default: 0.05, min: 0.001, max: 0.2, step: 0.001 },
    ],
  },
  {
    type: 'step_ragged_edge',
    name: 'Ragged Edge',
    description: 'Aggregate to a calendar period using only observations dated on or before the as-of date.',
    category: 'Time Series',
    columnSelector: 'all_numeric',
    params: [
      { name: 'date_column', type: 'string', label: 'Date Column', default: 'date' },
      { name: 'rule', type: 'string', label: 'Pandas Offset', default: 'M', description: 'e.g. M, W, Q' },
      { name: 'as_of', type: 'string', label: 'As-of Date', description: 'Blank uses the latest date in the frame' },
      { name: 'agg', type: 'string', label: 'Aggregation', default: 'mean' },
    ],
  },
  {
    type: 'step_temporal_resample',
    name: 'Temporal Resample',
    description: 'Aggregate a regular series onto a coarser pandas offset. Includes the outcome so later steps still see y.',
    category: 'Time Series',
    columnSelector: 'all_numeric',
    params: [
      { name: 'date_column', type: 'string', label: 'Date Column', default: 'date' },
      { name: 'rule', type: 'string', label: 'Pandas Offset', default: 'W', description: 'e.g. W, M, Q' },
      { name: 'agg', type: 'string', label: 'Aggregation', default: 'mean' },
      { name: 'label', type: 'select', label: 'Bin Label', default: 'right', options: [
        { value: 'right', label: 'Right' },
        { value: 'left', label: 'Left' },
      ]},
      { name: 'closed', type: 'select', label: 'Closed Side', default: 'right', options: [
        { value: 'right', label: 'Right' },
        { value: 'left', label: 'Left' },
      ]},
    ],
  },
];

// ============================================
// Feature Selection Steps
// ============================================
const FEATURE_SELECTION_STEPS: StepDefinition[] = [
  {
    type: 'step_zv',
    name: 'Zero Variance Filter',
    description: 'Remove columns with zero variance',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [],
  },
  {
    type: 'step_nzv',
    name: 'Near Zero Variance Filter',
    description: 'Remove columns with near-zero variance',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'freq_cut', type: 'number', label: 'Frequency Cutoff', default: 95/5, min: 1, max: 100 },
      { name: 'unique_cut', type: 'number', label: 'Unique Cutoff (%)', default: 10, min: 0, max: 100 },
    ],
  },
  {
    type: 'step_corr',
    name: 'Correlation Filter',
    description: 'Remove highly correlated columns',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'threshold', type: 'number', label: 'Correlation Threshold', default: 0.9, min: 0.5, max: 1, step: 0.05 },
    ],
  },
  {
    type: 'step_select_corr',
    name: 'Correlation Filter (library name)',
    description: 'Same job as Correlation Filter. This is the Recipe method name; step_corr remains the alias.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'threshold', type: 'number', label: 'Correlation Threshold', default: 0.9, min: 0, max: 1, step: 0.05 },
      { name: 'method', type: 'select', label: 'Method', default: 'multicollinearity', options: [
        { value: 'multicollinearity', label: 'Multicollinearity' },
        { value: 'outcome', label: 'Correlation with outcome' },
      ]},
      { name: 'corr_method', type: 'select', label: 'Correlation', default: 'pearson', options: [
        { value: 'pearson', label: 'Pearson' },
        { value: 'spearman', label: 'Spearman' },
        { value: 'kendall', label: 'Kendall' },
        { value: 'spearman_ts', label: 'Spearman on differences' },
      ]},
      { name: 'drop_policy', type: 'select', label: 'Which column to drop', default: 'lower_corr', options: [
        { value: 'lower_corr', label: 'Lower correlation with outcome' },
        { value: 'higher_index', label: 'Higher column index' },
      ]},
    ],
  },
  {
    type: 'step_eix',
    name: 'Explain Interactions (EIX)',
    description: 'Fits a small XGBoost or LightGBM booster on the training rows only (inside prep, never on test data), reads its tree structure, keeps the highest-gain variables and creates parent x child interaction columns. Needs a numeric outcome. By default only the selected features and interactions are kept; turn on Keep Original Columns to retain the rest.',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    supervised: true,
    params: [
      { name: 'engine', type: 'select', label: 'Booster', default: 'xgboost', options: [
        { value: 'xgboost', label: 'XGBoost' },
        { value: 'lightgbm', label: 'LightGBM' },
      ]},
      { name: 'trees', type: 'integer', label: 'Trees', default: 50, min: 1, max: 1000 },
      { name: 'tree_depth', type: 'integer', label: 'Tree Depth', default: 3, min: 1, max: 12 },
      { name: 'option', type: 'select', label: 'Extract', default: 'both', options: [
        { value: 'both', label: 'Variables and interactions' },
        { value: 'variables', label: 'Variables' },
        { value: 'interactions', label: 'Interactions' },
      ]},
      { name: 'top_n', type: 'integer', label: 'Top N', min: 1, max: 200 },
      { name: 'min_gain', type: 'number', label: 'Minimum Gain', default: 0, min: 0 },
      { name: 'create_interactions', type: 'boolean', label: 'Create Interaction Columns', default: true },
      { name: 'keep_original_cols', type: 'boolean', label: 'Keep Original Columns', default: false },
    ],
  },
  {
    type: 'step_lincomb',
    name: 'Linear Combination Filter',
    description: 'Remove columns that are linear combinations of others',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    params: [],
  },
  {
    type: 'step_filter_missing',
    name: 'Missing Value Filter',
    description: 'Remove columns with too many missing values',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'threshold', type: 'number', label: 'Max Missing (%)', default: 50, min: 0, max: 100 },
    ],
  },
  {
    // FIX: Correct Python name is step_vif (not step_select_vif).
    // Python: step_vif(threshold=10.0, columns=None, outcome=None) in advanced_selection.py
    type: 'step_vif',
    name: 'VIF Filter',
    description: 'Remove columns with high multicollinearity (Variance Inflation Factor)',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'threshold', type: 'number', label: 'VIF Threshold', default: 10, min: 1, max: 100,
        description: 'Features with VIF above threshold are removed. VIF<5 strict, VIF<10 moderate.' },
      { name: 'method', type: 'select', label: 'VIF Method', default: 'standard', options: [
        { value: 'standard', label: 'Standard (OLS)' },
        { value: 'ts', label: 'HAC-corrected (Newey-West, for serial correlation)' },
      ]},
      { name: 'outcome', type: 'string', label: 'Outcome Column (optional)',
        description: 'Outcome column to exclude from VIF calculation' },
    ],
  },
  {
    // FIX: Correct Python name is step_pvalue (not step_select_pvalue).
    // Python: step_pvalue(outcome, threshold=0.05, model_type='auto') in advanced_selection.py
    type: 'step_pvalue',
    name: 'P-Value Filter',
    description: 'Select features based on statistical significance (OLS/logistic regression)',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'threshold', type: 'number', label: 'P-Value Threshold', default: 0.05, min: 0, max: 1, step: 0.01 },
      { name: 'model_type', type: 'select', label: 'Model Type', default: 'auto', options: [
        { value: 'auto', label: 'Auto-detect' },
        { value: 'linear', label: 'Linear Regression' },
        { value: 'logistic', label: 'Logistic Regression' },
      ]},
    ],
  },
  {
    // Python: step_select_shap(outcome, model, threshold, top_n, cv_folds, cv_type)
    type: 'step_select_shap',
    name: 'SHAP Selection',
    description: 'Select top features by SHAP importance',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'threshold', type: 'number', label: 'Min Importance', default: 0, min: 0, max: 1, step: 0.01 },
      ...TS_CV_PARAMS,
    ],
  },
  {
    // Python: step_select_permutation(outcome, model, threshold, top_n, n_repeats, cv_type)
    type: 'step_select_permutation',
    name: 'Permutation Importance',
    description: 'Select features by permutation importance',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'n_repeats', type: 'integer', label: 'Permutation Repeats', default: 5, min: 1, max: 100,
        description: 'Use 2-5 for quick runs; 10+ for stable estimates' },
      ...TS_CV_PARAMS,
    ],
  },
  {
    // FIX: Correct Python name is step_boruta (not step_select_boruta).
    // Python: step_boruta(outcome, max_iter=100, perc=100, alpha=0.05)
    type: 'step_boruta',
    name: 'Boruta Selection',
    description: 'Select all-relevant features using Boruta algorithm',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'max_iter', type: 'integer', label: 'Max Iterations', default: 100, min: 10, max: 500 },
      { name: 'perc', type: 'number', label: 'Percentile Threshold', default: 100, min: 50, max: 100 },
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.01, max: 0.2, step: 0.01 },
    ],
  },
  {
    // FIX: Correct Python name is step_rfe (not step_select_rfe).
    // Python: step_rfe(outcome, n_features=None, step=1)
    type: 'step_rfe',
    name: 'Recursive Feature Elimination',
    description: 'Select features using Recursive Feature Elimination (RFE)',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'n_features', type: 'integer', label: 'Features to Select', default: 10, min: 1, max: 100 },
      { name: 'step', type: 'integer', label: 'Features Removed Per Step', default: 1, min: 1, max: 20 },
    ],
  },
  {
    // Python: step_vip(outcome, threshold=1.0, num_comp=2)
    type: 'step_vip',
    name: 'VIP Selection',
    description: 'Select features using Variable Importance in Projection (PLS-based)',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'threshold', type: 'number', label: 'VIP Threshold', default: 1.0, min: 0, max: 5, step: 0.1,
        description: 'Variables with VIP > threshold are kept' },
      { name: 'num_comp', type: 'integer', label: 'PLS Components', default: 2, min: 1, max: 20 },
    ],
  },
  {
    // FIX: Correct Python name is step_select_genetic_algorithm (not step_select_genetic).
    // Python: step_select_genetic_algorithm(outcome, top_n, generations, population_size, ...)
    // This is a supervised step (requires outcome variable).
    type: 'step_select_genetic_algorithm',
    name: 'Genetic Algorithm Selection',
    description: 'Select features using genetic algorithm optimization (single/multi-objective NSGA-II). Supervised step requiring outcome.',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    supervised: true,
    presets: [
      {
        name: 'Quick Scan',
        description: 'Fast feature screening (~1 min). Small population, few generations. Good for initial exploration.',
        values: {
          population_size: 20, generations: 20, crossover_rate: 0.8,
          mutation_rate: 0.15, tournament_size: 3, scoring_metric: 'rmse',
          use_nsga2: false, cv_folds: 3, nan_handling: 'drop',
        },
      },
      {
        name: 'Balanced',
        description: 'Good balance of speed and quality (~5 min). Suitable for most datasets.',
        values: {
          population_size: 50, generations: 100, crossover_rate: 0.8,
          mutation_rate: 0.1, tournament_size: 3, scoring_metric: 'rmse',
          use_nsga2: false, cv_folds: 5, nan_handling: 'drop',
        },
      },
      {
        name: 'Thorough',
        description: 'Deep search for optimal features (~15-30 min). Large population, many generations.',
        values: {
          population_size: 100, generations: 300, crossover_rate: 0.85,
          mutation_rate: 0.05, tournament_size: 5, scoring_metric: 'rmse',
          use_nsga2: false, cv_folds: 5, nan_handling: 'drop',
        },
      },
      {
        name: 'Multi-Objective (NSGA-II)',
        description: 'Pareto-optimal: balances accuracy vs sparsity. Returns a frontier of feature subsets.',
        values: {
          population_size: 80, generations: 150, crossover_rate: 0.9,
          mutation_rate: 0.1, tournament_size: 3, scoring_metric: 'rmse',
          use_nsga2: true, cv_folds: 5, nan_handling: 'drop',
        },
      },
      {
        name: 'High-Dimensional',
        description: 'For datasets with 100+ features. Higher mutation to escape local optima.',
        values: {
          population_size: 150, generations: 200, crossover_rate: 0.7,
          mutation_rate: 0.2, tournament_size: 4, scoring_metric: 'rmse',
          use_nsga2: true, cv_folds: 3, nan_handling: 'drop',
        },
      },
    ],
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true,
        description: 'Target variable for fitness evaluation (required)' },
      { name: 'top_n', type: 'integer', label: 'Target Features', default: 10, min: 1, max: 100,
        description: 'Exact number of features to select. If blank, GA determines optimal count.' },
      { name: 'population_size', type: 'integer', label: 'Population Size', default: 50, min: 10, max: 500,
        description: 'Number of candidate solutions per generation. Larger = better exploration but slower. Must be even for NSGA-II.' },
      { name: 'generations', type: 'integer', label: 'Max Generations', default: 100, min: 5, max: 500,
        description: 'Maximum number of evolutionary generations. GA may stop early if convergence is detected.' },
      { name: 'crossover_rate', type: 'number', label: 'Crossover Rate', default: 0.8, min: 0.5, max: 1.0, step: 0.05,
        description: 'Probability of crossover between parent pairs. Higher = more recombination (0.7-0.9 typical).' },
      { name: 'mutation_rate', type: 'number', label: 'Mutation Rate', default: 0.1, min: 0.01, max: 0.5, step: 0.01,
        description: 'Probability of bit-flip mutation per gene. Higher = more exploration (0.05-0.2 typical).' },
      { name: 'tournament_size', type: 'integer', label: 'Tournament Size', default: 3, min: 2, max: 10,
        description: 'Number of individuals competing in each tournament selection. Larger = stronger selection pressure.' },
      { name: 'scoring_metric', type: 'select', label: 'Scoring Metric', default: 'rmse', options: [
        { value: 'rmse', label: 'RMSE' },
        { value: 'mae', label: 'MAE' },
        { value: 'mape', label: 'MAPE' },
        { value: 'r_squared', label: 'R-squared' },
        { value: 'accuracy', label: 'Accuracy (classification)' },
        { value: 'f1', label: 'F1 Score (classification)' },
      ], description: 'Metric to optimise during feature selection.' },
      { name: 'use_nsga2', type: 'boolean', label: 'Multi-Objective (NSGA-II)', default: false,
        description: 'Use NSGA-II multi-objective optimisation (performance + sparsity). Finds Pareto-optimal feature subsets.' },
      { name: 'cv_folds', type: 'integer', label: 'CV Folds', default: 5, min: 2, max: 10,
        description: 'CV folds for fitness evaluation. Auto-reduced if dataset is too small for the requested folds.' },
      ...TS_CV_WINDOW_PARAMS,
      { name: 'nan_handling', type: 'select', label: 'NaN Handling', default: 'drop', options: [
        { value: 'error', label: 'Error (raise if NaN found)' },
        { value: 'drop', label: 'Drop rows with NaN' },
        { value: 'impute', label: 'Impute with median' },
      ], description: 'How to handle NaN values in predictor columns during genetic selection.' },
      { name: 'random_state', type: 'number', label: 'Random Seed', min: 0, max: 99999,
        description: 'Random seed for reproducibility. Leave blank for non-deterministic runs.' },
    ],
  },
  {
    // GAP-05: RL-guided genetic feature selection (notebook 09).
    // Python: step_select_genetic_rl(ga_config={...}, rl_offline_algorithm='cql', ...)
    //   in py_recipes/steps/genetic_rl_selection.py — wraps StepSelectGeneticAlgorithm
    //   and replaces uniform bit-flip mutation with a learned RL policy. The flat
    //   params below map to the GA's ga_config (outcome/top_n/population_size/generations)
    //   and the RL hyperparameters. The backend dispatcher is responsible for
    //   assembling these into ga_config + rl_* kwargs.
    // NOTE: requires PyTorch on the backend when rl_offline_train or rl_online_train
    //   is true; n_jobs > 1 is rejected while RL training is enabled.
    type: 'step_select_genetic_rl',
    name: 'Genetic + RL Selection',
    description: 'GA+RL hybrid feature selection — replaces uniform mutation with a learned RL policy (offline CQL/IQL/BC). Supervised step requiring an outcome. Requires PyTorch on the backend when offline/online training is enabled.',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    supervised: true,
    presets: [
      {
        name: 'Policy Off (random init)',
        description: 'No RL training — uses a randomly-initialised policy. No PyTorch required. Fastest; benchmarks vanilla GA mechanics.',
        values: {
          population_size: 30, generations: 30, rl_offline_train: false,
          rl_online_train: false, rl_importance_method: 'permutation',
        },
      },
      {
        name: 'Offline CQL (default)',
        description: 'Trains a Conservative-Q policy offline on the GA replay buffer after exploration. Requires PyTorch.',
        values: {
          population_size: 50, generations: 100, rl_offline_algorithm: 'cql',
          rl_offline_train: true, rl_offline_epochs: 50, rl_online_train: false,
          rl_importance_method: 'permutation',
        },
      },
      {
        name: 'Offline IQL + Online re-run',
        description: 'Implicit Q-Learning offline, then re-runs the GA with the trained policy. Requires PyTorch. Slower but benchmarks trained vs untrained behaviour.',
        values: {
          population_size: 60, generations: 120, rl_offline_algorithm: 'iql',
          rl_offline_train: true, rl_offline_epochs: 80, rl_online_train: true,
          rl_importance_method: 'shap',
        },
      },
    ],
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true,
        description: 'Target variable for the wrapped GA fitness evaluation (required).' },
      { name: 'top_n', type: 'integer', label: 'Target Features', default: 10, min: 1, max: 100,
        description: 'Exact number of features to select. If blank, GA determines optimal count.' },
      { name: 'population_size', type: 'integer', label: 'Population Size', default: 50, min: 10, max: 500,
        description: 'Candidate solutions per generation (forwarded to the wrapped GA).' },
      { name: 'generations', type: 'integer', label: 'Max Generations', default: 100, min: 5, max: 500,
        description: 'Maximum evolutionary generations (forwarded to the wrapped GA).' },
      { name: 'rl_offline_algorithm', type: 'select', label: 'Offline RL Algorithm', default: 'cql', options: [
        { value: 'cql', label: 'CQL (Conservative Q-Learning)' },
        { value: 'iql', label: 'IQL (Implicit Q-Learning)' },
        { value: 'bc', label: 'BC (Behaviour Cloning)' },
      ], description: 'Offline trainer used to learn the mutation policy from the replay buffer.' },
      { name: 'rl_offline_train', type: 'boolean', label: 'Train Policy Offline', default: true,
        description: 'Train the RL policy on the replay buffer after GA exploration. Requires PyTorch on the backend.' },
      { name: 'rl_offline_epochs', type: 'integer', label: 'Offline Epochs', default: 50, min: 1, max: 1000,
        description: 'Number of offline training epochs for the RL policy.' },
      { name: 'rl_online_train', type: 'boolean', label: 'Online Re-run', default: false,
        description: 'After offline training, re-run the GA with the trained policy (benchmarks trained vs untrained).' },
      { name: 'rl_importance_method', type: 'select', label: 'Feature Importance Signal', default: 'permutation', options: [
        { value: 'permutation', label: 'Permutation' },
        { value: 'shap', label: 'SHAP' },
        { value: 'none', label: 'None' },
      ], description: 'Static feature-importance signal fed to the policy (computed once before evolution in v1).' },
      { name: 'rl_seed', type: 'number', label: 'RL Seed', default: 42, min: 0, max: 99999,
        description: 'Seed for the policy network initialisation.' },
    ],
  },
  {
    // Python: step_filter_anova(outcome, threshold, top_n)
    type: 'step_filter_anova',
    name: 'ANOVA F-Test Filter',
    description: 'Select features using ANOVA F-test scores',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
    ],
  },
  {
    // Python: step_filter_rf_importance(outcome, threshold, top_n, trees)
    type: 'step_filter_rf_importance',
    name: 'Random Forest Importance',
    description: 'Select features by Random Forest importance',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'trees', type: 'integer', label: 'Number of Trees', default: 100, min: 10, max: 500 },
    ],
  },
  {
    // Python: step_filter_mutual_info(outcome, threshold, top_n)
    type: 'step_filter_mutual_info',
    name: 'Mutual Information Filter',
    description: 'Select features by mutual information',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
    ],
  },
  // PARITY (2026-06-26): step_select_ensemble / step_select_consensus_boruta /
  // step_select_monotonic / step_select_screening / step_select_regime_aware /
  // step_select_aggregator RE-ADDED — they now exist as real Recipe methods
  // (introspected from py_recipes.Recipe) and are wired in the executor.
  {
    // Python: step_select_ensemble(outcome, methods=None, aggregation='voting',
    //   min_votes=None, top_n=None, features_per_method=None, random_state=None, columns=None)
    type: 'step_select_ensemble',
    name: 'Ensemble Selection',
    description: 'Combine multiple feature-selection methods (lasso, ridge, elastic_net, rf_importance, mutual_info, correlation, anova, variance) via voting or rank aggregation for more robust selection.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'methods', type: 'string', label: 'Methods (comma-separated)', default: 'lasso,rf_importance,mutual_info',
        description: 'At least 2 of: lasso, ridge, elastic_net, rf_importance, mutual_info, correlation, anova, variance' },
      { name: 'aggregation', type: 'select', label: 'Aggregation', default: 'voting', options: [
        { value: 'voting', label: 'Voting' },
        { value: 'rank_sum', label: 'Rank Sum' },
        { value: 'borda', label: 'Borda Count' },
        { value: 'intersection', label: 'Intersection (all methods)' },
        { value: 'union', label: 'Union (any method)' },
      ]},
      { name: 'min_votes', type: 'integer', label: 'Min Votes', min: 1, max: 8,
        description: "For 'voting' — min methods that must select a feature (default: majority)" },
      { name: 'top_n', type: 'integer', label: 'Top N Features', min: 1, max: 500,
        description: 'Keep only the top N features after aggregation' },
      { name: 'features_per_method', type: 'number', label: 'Features per Method', min: 0, max: 500, step: 0.05,
        description: 'Features to take from each method; a value in (0,1) is treated as a proportion' },
      { name: 'random_state', type: 'integer', label: 'Random Seed', description: 'For reproducibility' },
    ],
  },
  {
    // Python: step_select_consensus_boruta(outcome, n_runs=10, consensus_threshold=0.8,
    //   max_iter=100, perc=100, alpha=0.05, sample_fraction=0.8, random_state=None,
    //   columns=None, n_jobs=1)
    type: 'step_select_consensus_boruta',
    name: 'Consensus Boruta',
    description: 'Multi-run Boruta with bootstrap aggregation — keeps features confirmed in at least the consensus fraction of runs. Falls back to a random-forest shadow implementation when the boruta package is absent.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'n_runs', type: 'integer', label: 'Number of Runs', default: 10, min: 2, max: 100,
        description: 'Boruta runs on different bootstrap samples' },
      { name: 'consensus_threshold', type: 'number', label: 'Consensus Threshold', default: 0.8, min: 0, max: 1, step: 0.05,
        description: 'Proportion of runs in which a feature must be selected to be confirmed' },
      { name: 'max_iter', type: 'integer', label: 'Max Iterations', default: 100, min: 10, max: 1000 },
      { name: 'perc', type: 'integer', label: 'Shadow Percentile', default: 100, min: 50, max: 100,
        description: 'Percentile of shadow feature importance (typically 100)' },
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.01, max: 0.2, step: 0.01 },
      { name: 'sample_fraction', type: 'number', label: 'Sample Fraction', default: 0.8, min: 0.1, max: 1, step: 0.05,
        description: 'Fraction of data used in each bootstrap sample' },
      { name: 'random_state', type: 'integer', label: 'Random Seed', description: 'For reproducibility' },
      { name: 'n_jobs', type: 'integer', label: 'Parallel Jobs', default: 1, min: -1, max: 32,
        description: '-1 for all cores' },
    ],
  },
  {
    // Python: step_select_monotonic(outcome, threshold=0.5, direction='any',
    //   top_n=None, test_significance=True, alpha=0.05, columns=None)
    type: 'step_select_monotonic',
    name: 'Monotonic Selection',
    description: 'Select features with a monotonic (consistently increasing or decreasing) relationship to the outcome using Spearman rank correlation (robust to outliers and non-linearity).',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'threshold', type: 'number', label: 'Min |Spearman|', default: 0.5, min: 0, max: 1, step: 0.05,
        description: 'Minimum absolute Spearman correlation to consider monotonic' },
      { name: 'direction', type: 'select', label: 'Required Direction', default: 'any', options: [
        { value: 'any', label: 'Any' },
        { value: 'positive', label: 'Positive' },
        { value: 'negative', label: 'Negative' },
      ]},
      { name: 'top_n', type: 'integer', label: 'Top N Features', min: 1, max: 500,
        description: 'Keep top N by monotonicity strength (overrides threshold)' },
      { name: 'test_significance', type: 'boolean', label: 'Test Significance', default: true,
        description: 'Also require statistical significance of the correlation' },
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.01, max: 0.2, step: 0.01 },
    ],
  },
  {
    // Python: step_select_regime_aware(outcome, n_regimes=2, regime_method='volatility',
    //   selection_method='rf_importance', top_n_per_regime=10, aggregate=True,
    //   min_regime_samples=30, regime_column=None, random_state=None, columns=None)
    type: 'step_select_regime_aware',
    name: 'Regime-Aware Selection',
    description: 'Regime-switching feature selection for time series — detects market/data regimes (volatility, trend, k-means, or HMM) and selects the most important features within each regime.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'n_regimes', type: 'integer', label: 'Number of Regimes', default: 2, min: 2, max: 10 },
      { name: 'regime_method', type: 'select', label: 'Regime Detection', default: 'volatility', options: [
        { value: 'volatility', label: 'Volatility' },
        { value: 'trend', label: 'Trend' },
        { value: 'kmeans', label: 'K-Means' },
        { value: 'hmm', label: 'HMM' },
      ]},
      { name: 'selection_method', type: 'select', label: 'Within-Regime Selection', default: 'rf_importance', options: [
        { value: 'rf_importance', label: 'Random Forest Importance' },
        { value: 'lasso', label: 'Lasso' },
        { value: 'correlation', label: 'Correlation' },
      ]},
      { name: 'top_n_per_regime', type: 'integer', label: 'Top N per Regime', default: 10, min: 1, max: 100 },
      { name: 'aggregate', type: 'boolean', label: 'Aggregate Across Regimes', default: true,
        description: 'Return the union of features across regimes (vs regime-specific majority)' },
      { name: 'min_regime_samples', type: 'integer', label: 'Min Regime Samples', default: 30, min: 10, max: 1000 },
      { name: 'random_state', type: 'integer', label: 'Random Seed', description: 'For reproducibility' },
    ],
  },
  {
    // Python: step_select_screening(outcome, screening_method='correlation',
    //   screening_top_n=100, screening_top_p=None, refined_method='lasso',
    //   refined_top_n=None, refined_threshold=None, random_state=None, columns=None, n_jobs=1)
    type: 'step_select_screening',
    name: 'Two-Stage Screening',
    description: 'Two-stage selection for p >> n — a cheap univariate filter screens down to a manageable set, then a more expensive multivariate method makes the final selection.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'screening_method', type: 'select', label: 'Screening Filter', default: 'correlation', options: [
        { value: 'correlation', label: 'Correlation' },
        { value: 'mutual_info', label: 'Mutual Information' },
        { value: 'variance', label: 'Variance' },
        { value: 'anova', label: 'ANOVA' },
      ]},
      { name: 'screening_top_n', type: 'integer', label: 'Screening Top N', default: 100, min: 1, max: 5000,
        description: 'Features to keep after the fast screening stage' },
      { name: 'screening_top_p', type: 'number', label: 'Screening Top Proportion', min: 0, max: 1, step: 0.01,
        description: 'Alternative to Screening Top N — proportion in (0, 1]' },
      { name: 'refined_method', type: 'select', label: 'Refined Selector', default: 'lasso', options: [
        { value: 'lasso', label: 'Lasso' },
        { value: 'rf_importance', label: 'Random Forest Importance' },
        { value: 'boruta', label: 'Boruta' },
        { value: 'rfe', label: 'RFE' },
      ]},
      { name: 'refined_top_n', type: 'integer', label: 'Refined Top N', min: 1, max: 500,
        description: 'Final number of features to select' },
      { name: 'refined_threshold', type: 'number', label: 'Refined Threshold', min: 0, max: 100, step: 0.01,
        description: 'Alternative to Refined Top N — score threshold' },
      { name: 'random_state', type: 'integer', label: 'Random Seed', description: 'For reproducibility' },
      { name: 'n_jobs', type: 'integer', label: 'Parallel Jobs', default: 1, min: -1, max: 32,
        description: '-1 for all cores' },
    ],
  },
  {
    // Python: step_select_aggregator(outcome, steps=None, aggregation='voting',
    //   min_votes=None, weights=None, weighted_threshold=0.5, top_n=None)
    // Meta-step: combines _selected_features from prior prepared selection steps.
    type: 'step_select_aggregator',
    name: 'Selection Aggregator',
    description: 'Meta-step that combines the selections from multiple already-prepared selection steps using a consensus strategy (voting / intersection / union / weighted).',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'aggregation', type: 'select', label: 'Aggregation', default: 'voting', options: [
        { value: 'voting', label: 'Voting (in at least min votes)' },
        { value: 'intersection', label: 'Intersection (in all steps)' },
        { value: 'union', label: 'Union (in any step)' },
        { value: 'weighted', label: 'Weighted Vote Proportion' },
      ]},
      { name: 'min_votes', type: 'integer', label: 'Min Votes', min: 1, max: 50,
        description: "For 'voting' — min steps that must select a feature (default: ceil(n_steps/2))" },
      { name: 'weighted_threshold', type: 'number', label: 'Weighted Threshold', default: 0.5, min: 0, max: 1, step: 0.05,
        description: "For 'weighted' — minimum weighted vote proportion" },
      { name: 'top_n', type: 'integer', label: 'Top N Features', min: 1, max: 500,
        description: 'Keep only the top N features after aggregation' },
    ],
  },
  {
    // Python: step_select_two_stage(first=StepVif(...), second=StepSelectLasso(...))
    // Dashboard maps first/second names to step instances in the executor.
    type: 'step_select_two_stage',
    name: 'Two-Stage Selection',
    description: 'Run selector A, then selector B on the remaining columns (e.g. VIF then Lasso). Named helper for the sequential pattern notebooks already chain.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'first', type: 'select', label: 'Stage 1', default: 'vif', options: [
        { value: 'vif', label: 'VIF (multicollinearity)' },
        { value: 'corr', label: 'Correlation filter' },
        { value: 'pvalue', label: 'P-value filter' },
      ]},
      { name: 'second', type: 'select', label: 'Stage 2', default: 'lasso', options: [
        { value: 'lasso', label: 'Lasso' },
        { value: 'ridge', label: 'Ridge' },
      ]},
      { name: 'first_threshold', type: 'number', label: 'Stage 1 Threshold', min: 0, max: 100, step: 0.01,
        description: 'VIF / correlation / p-value threshold for stage 1' },
      { name: 'second_top_n', type: 'integer', label: 'Stage 2 Top N', min: 1, max: 500,
        description: 'Optional cap on features kept by stage 2' },
    ],
  },
  {
    // Python: step_select_auto(scores, prop_terms, top_n) in select_auto.py
    type: 'step_select_auto',
    name: 'Auto Selection',
    description: 'Blend correlation, variance, and mutual information by desirability',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'scores', type: 'string', label: 'Scores', default: 'corr',
        description: 'Comma-separated: corr, variance, mutual_info' },
      { name: 'prop_terms', type: 'number', label: 'Proportion to keep', default: 0.5, min: 0.05, max: 1, step: 0.05 },
      { name: 'top_n', type: 'integer', label: 'Top N', min: 1, max: 100,
        description: 'When set, overrides the proportion' },
    ],
  },
  {
    type: 'step_predictors_best',
    name: 'Best Predictors',
    description: 'Keep the highest-scoring predictors. Same selection as Auto Selection',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'scores', type: 'string', label: 'Scores', default: 'corr',
        description: 'Comma-separated: corr, variance, mutual_info' },
      { name: 'prop_terms', type: 'number', label: 'Proportion to keep', default: 0.5, min: 0.05, max: 1, step: 0.05 },
      { name: 'top_n', type: 'integer', label: 'Top N', min: 1, max: 100,
        description: 'When set, overrides the proportion' },
    ],
  },
  {
    type: 'step_predictors_desirability',
    name: 'Predictor Desirability',
    description: 'Blend correlation, variance, and mutual information by desirability',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'scores', type: 'string', label: 'Scores', default: 'corr,variance,mutual_info',
        description: 'Comma-separated: corr, variance, mutual_info' },
      { name: 'prop_terms', type: 'number', label: 'Proportion to keep', default: 0.5, min: 0.05, max: 1, step: 0.05 },
      { name: 'top_n', type: 'integer', label: 'Top N', min: 1, max: 100,
        description: 'When set, overrides the proportion' },
    ],
  },
  {
    type: 'step_predictor_best',
    name: 'Best Predictor',
    description: 'Singular spelling of Best Predictors. Same selection as Auto Selection',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'scores', type: 'string', label: 'Scores', default: 'corr',
        description: 'Comma-separated: corr, variance, mutual_info' },
      { name: 'prop_terms', type: 'number', label: 'Proportion to keep', default: 0.5, min: 0.05, max: 1, step: 0.05 },
      { name: 'top_n', type: 'integer', label: 'Top N', min: 1, max: 100,
        description: 'When set, overrides the proportion' },
    ],
  },
  {
    type: 'step_predictor_desirability',
    name: 'Predictor Desirability (singular)',
    description: 'Singular spelling of Predictor Desirability',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'scores', type: 'string', label: 'Scores', default: 'corr,variance,mutual_info',
        description: 'Comma-separated: corr, variance, mutual_info' },
      { name: 'prop_terms', type: 'number', label: 'Proportion to keep', default: 0.5, min: 0.05, max: 1, step: 0.05 },
      { name: 'top_n', type: 'integer', label: 'Top N', min: 1, max: 100,
        description: 'When set, overrides the proportion' },
    ],
  },
  {
    // Python: step_predictor_retain(expression, outcome=None, columns=None,
    // score_options=None) in predictor_retain.py (front door:
    // selection_regularized.py). Scores are py_recipes.filter_scores names.
    type: 'step_predictor_retain',
    name: 'Predictor Retain (score expression)',
    description:
      'Keep predictors whose filter scores satisfy a boolean expression, e.g. cor_pearson > 0.3 | roc_auc > 0.6 (scores recomputed on each fold)',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'expression', type: 'string', label: 'Expression', required: true,
        default: 'cor_pearson > 0.3 | roc_auc > 0.6',
        description:
          'Boolean expression over filter scores. Operators: < <= > >= == !=, | (or), & (and), ! (not), + - * /, abs(). ' +
          'Scores: cor_pearson, cor_spearman, aov_fstat, aov_pval, roc_auc, mutual_info, info_gain, gain_ratio, ' +
          'symmetrical_uncertainty, chisq_pval, fisher_pval, imp_rf, imp_rf_permutation, imp_rf_conditional. A comparison on a missing score is false.' },
      { name: 'outcome', type: 'string', label: 'Outcome Column',
        description: 'Defaults to the formula outcome' },
    ],
  },
  {
    // Python: step_select_lasso(outcome, alpha=0.01) in practical_selection.py
    type: 'step_select_lasso',
    name: 'Lasso Selection',
    description: 'Select features via Lasso (L1) regularization',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'alpha', type: 'number', label: 'Alpha (L1 penalty)', default: 0.01, min: 0.0001, max: 10, step: 0.001,
        description: 'Larger = more sparsity' },
      ...TS_CV_WINDOW_PARAMS,
    ],
  },
  {
    // Python: step_select_ridge(outcome, alpha=1.0) in practical_selection.py
    type: 'step_select_ridge',
    name: 'Ridge Selection',
    description: 'Select features via Ridge (L2) regularization importance',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'alpha', type: 'number', label: 'Alpha (L2 penalty)', default: 1.0, min: 0.0001, max: 100, step: 0.1 },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
    ],
  },
  {
    // Python: step_select_elastic_net(outcome, alpha, l1_ratio) in practical_selection.py
    type: 'step_select_elastic_net',
    name: 'Elastic Net Selection',
    description: 'Select features via Elastic Net (L1+L2) regularization',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'alpha', type: 'number', label: 'Alpha (overall penalty)', default: 0.01, min: 0.0001, max: 10 },
      { name: 'l1_ratio', type: 'number', label: 'L1 Ratio', default: 0.5, min: 0, max: 1, step: 0.05,
        description: '0=Ridge, 1=Lasso, between=ElasticNet' },
    ],
  },
  {
    type: 'step_select_granger',
    name: 'Granger Causality Selection',
    description: 'Select features using Granger causality tests',
    category: 'Feature Selection',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'max_lag', type: 'integer', label: 'Maximum Lag', default: 5, min: 1, max: 20 },
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.01, max: 0.2, step: 0.01 },
      { name: 'bidirectional', type: 'boolean', label: 'Bidirectional Test', default: false },
    ],
  },
  {
    type: 'step_filter_roc_auc',
    name: 'ROC AUC Filter',
    description: 'Filter features using ROC AUC scores (classification tasks)',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'threshold', type: 'number', label: 'Min ROC AUC', default: 0.5, min: 0, max: 1, step: 0.01 },
      { name: 'top_n', type: 'integer', label: 'Top N Features', min: 1, max: 100,
        description: 'Alternative to threshold — keep top N' },
    ],
  },
  {
    type: 'step_filter_chisq',
    name: 'Chi-Squared Filter',
    description: 'Filter features using chi-squared or Fisher exact test',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      // 04-H2: param is top_n (the old `k` raised TypeError in step_filter_chisq)
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
    ],
  },
  {
    type: 'step_select_stepwise',
    name: 'Stepwise Selection',
    description: 'Stepwise feature selection based on AIC/BIC criteria',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'direction', type: 'select', label: 'Direction', default: 'both', options: [
        { value: 'forward', label: 'Forward' },
        { value: 'backward', label: 'Backward' },
        { value: 'both', label: 'Both (Bidirectional)' },
      ]},
      { name: 'criterion', type: 'select', label: 'Criterion', default: 'aic', options: [
        { value: 'aic', label: 'AIC' },
        { value: 'bic', label: 'BIC' },
      ]},
    ],
  },
  {
    type: 'step_select_stability',
    name: 'Stability Selection',
    description: 'Select features that appear consistently across bootstrap samples',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'threshold', type: 'number', label: 'Selection Frequency Threshold', default: 0.8, min: 0.1, max: 1, step: 0.05 },
      { name: 'n_bootstrap', type: 'integer', label: 'Bootstrap Samples', default: 100, min: 10, max: 500 },
      { name: 'sample_fraction', type: 'number', label: 'Sample Fraction', default: 0.5, min: 0.1, max: 0.9, step: 0.1 },
    ],
  },
  {
    type: 'step_select_lofo',
    name: 'Leave-One-Feature-Out',
    description: 'LOFO importance — measure impact by comparing with/without each feature',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', min: 1, max: 100,
        description: 'Keep top N features by LOFO importance' },
      ...TS_CV_PARAMS,
    ],
  },
  {
    type: 'step_select_probe',
    name: 'Probe Feature Selection',
    description: 'Creates random probe features and keeps real features that outperform probes',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'n_probes', type: 'integer', label: 'Number of Probes', default: 10, min: 1, max: 50 },
      { name: 'threshold_percentile', type: 'number', label: 'Threshold Percentile', default: 100, min: 50, max: 100,
        description: 'Percentile of probe importances to use as threshold' },
    ],
  },
  {
    type: 'step_select_univariate',
    name: 'Univariate Statistical Tests',
    description: 'Select features using univariate statistical tests (F-test, mutual info)',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'score_func', type: 'select', label: 'Score Function', default: 'f_regression', options: [
        { value: 'f_regression', label: 'F-Regression' },
        { value: 'f_classif', label: 'F-Classification' },
        { value: 'mutual_info_regression', label: 'Mutual Info (Regression)' },
        { value: 'mutual_info_classif', label: 'Mutual Info (Classification)' },
      ]},
      // 04-H2: param is top_n (the old `k` raised TypeError in step_select_univariate)
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
    ],
  },
  {
    type: 'step_select_variance_threshold',
    name: 'Variance Threshold',
    description: 'Remove features with variance below threshold (0 = remove only constants)',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'threshold', type: 'number', label: 'Variance Threshold', default: 0, min: 0, max: 10, step: 0.01 },
    ],
  },
  {
    type: 'step_select_smart_corr',
    name: 'Smart Correlation Selection',
    description: 'Remove correlated features, keeping those most predictive of outcome',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'threshold', type: 'number', label: 'Correlation Threshold', default: 0.8, min: 0.1, max: 1, step: 0.05 },
      { name: 'method', type: 'select', label: 'Correlation Method', default: 'pearson', options: [
        { value: 'pearson', label: 'Pearson' },
        { value: 'spearman', label: 'Spearman' },
        { value: 'kendall', label: 'Kendall' },
      ]},
    ],
  },
  {
    type: 'step_select_psi',
    name: 'PSI Stability Selection',
    description: 'Remove features with high Population Stability Index (distribution drift)',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'threshold', type: 'number', label: 'PSI Threshold', default: 0.25, min: 0.01, max: 1, step: 0.01,
        description: '>0.25 indicates significant distribution shift' },
      { name: 'bins', type: 'integer', label: 'Number of Bins', default: 10, min: 2, max: 50 },
    ],
  },
  {
    type: 'step_select_stationary',
    name: 'Stationarity Selection',
    description: 'Select stationary time series features using ADF test',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.01, max: 0.2, step: 0.01 },
    ],
  },
  {
    type: 'step_select_cointegration',
    name: 'Cointegration Selection',
    description: 'Select features cointegrated with the outcome (time series)',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.01, max: 0.2, step: 0.01 },
    ],
  },
  {
    type: 'step_select_seasonal',
    name: 'Seasonal Feature Selection',
    description: 'Select features with significant seasonal patterns via FFT spectral analysis',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'period', type: 'number', label: 'Expected Period', description: 'Leave empty for auto-detection', min: 2 },
      { name: 'threshold', type: 'number', label: 'Min Spectral Power', default: 0.1, min: 0, max: 1, step: 0.01 },
    ],
  },
  {
    // Python: step_select_powershap(outcome, model, iterations=10, power_alpha=0.01)
    type: 'step_select_powershap',
    name: 'PowerSHAP Selection',
    description: 'PowerSHAP feature selection with statistical power testing — keeps features that consistently outperform noise',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'iterations', type: 'integer', label: 'Iterations', default: 10, min: 3, max: 100 },
      { name: 'power_alpha', type: 'number', label: 'Power Alpha', default: 0.01, min: 0.001, max: 0.1, step: 0.001,
        description: 'Significance level for power test' },
    ],
  },
  {
    // Python: step_select_shaprfecv(outcome, model, step=0.2, cv=5)
    type: 'step_select_shaprfecv',
    name: 'SHAP-RFECV Selection',
    description: 'SHAP-based Recursive Feature Elimination with cross-validation',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'step', type: 'number', label: 'Step Size', default: 0.2, min: 0.05, max: 1, step: 0.05,
        description: 'Fraction of features to remove per iteration (or int for exact count)' },
      { name: 'cv', type: 'integer', label: 'CV Folds', default: 5, min: 2, max: 10 },
      { name: 'n_features_to_select', type: 'integer', label: 'Features to Select', min: 1, max: 100,
        description: 'Leave blank for automatic selection via CV' },
      ...TS_CV_WINDOW_PARAMS,
    ],
  },
  {
    // Python: step_select_sgl(outcome, groups, alpha=0.05, l1_ratio=0.5)
    type: 'step_select_sgl',
    name: 'Sparse Group LASSO',
    description: 'Sparse Group LASSO feature selection — group-level and within-group sparsity',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'alpha', type: 'number', label: 'Alpha (overall penalty)', default: 0.05, min: 0.001, max: 10, step: 0.01 },
      { name: 'l1_ratio', type: 'number', label: 'L1 Ratio', default: 0.5, min: 0, max: 1, step: 0.05,
        description: '0=Group LASSO, 1=LASSO, between=Sparse Group LASSO' },
      { name: 'penalization', type: 'select', label: 'Penalization', default: 'sgl', options: [
        { value: 'sgl', label: 'Sparse Group LASSO' },
        { value: 'group', label: 'Group LASSO' },
        { value: 'lasso', label: 'LASSO' },
      ]},
    ],
  },
  {
    // Python: step_mrmr(outcome, columns, n_features=10, relevance_method='f_regression')
    type: 'step_mrmr',
    name: 'MRMR Selection',
    description: 'Minimum Redundancy Maximum Relevance feature selection',
    category: 'Feature Selection',
    columnSelector: 'all_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'n_features', type: 'integer', label: 'Number of Features', default: 10, min: 1, max: 100 },
      { name: 'relevance_method', type: 'select', label: 'Relevance Method', default: 'f_regression', options: [
        { value: 'f_regression', label: 'F-Regression' },
        { value: 'mutual_info', label: 'Mutual Information' },
        { value: 'correlation', label: 'Correlation' },
      ]},
      { name: 'redundancy_method', type: 'select', label: 'Redundancy Method', default: 'correlation', options: [
        { value: 'correlation', label: 'Correlation' },
        { value: 'mutual_info', label: 'Mutual Information' },
      ]},
      { name: 'scheme', type: 'select', label: 'MRMR Scheme', default: 'MID', options: [
        { value: 'MID', label: 'MID (difference)' },
        { value: 'MIQ', label: 'MIQ (quotient)' },
      ]},
    ],
  },
  {
    // Python: step_select_corr_cluster(outcome, threshold=0.8, corr_method='pearson', linkage='ward', representative='max_target_corr')
    type: 'step_select_corr_cluster',
    name: 'Corr Cluster Selection',
    description: 'Groups correlated features into clusters and selects a representative from each cluster.',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome column', required: true },
      { name: 'threshold', type: 'number', default: 0.8, min: 0, max: 1, label: 'Correlation threshold',
        description: 'Features with absolute correlation above this threshold are grouped together' },
      { name: 'corr_method', type: 'select', options: [{ value: 'pearson', label: 'pearson' }, { value: 'spearman', label: 'spearman' }], default: 'pearson', label: 'Correlation method' },
      { name: 'linkage', type: 'select', options: [{ value: 'ward', label: 'ward' }, { value: 'complete', label: 'complete' }, { value: 'average', label: 'average' }], default: 'ward', label: 'Linkage method' },
      { name: 'representative', type: 'select', options: [{ value: 'max_target_corr', label: 'max_target_corr' }, { value: 'first', label: 'first' }], default: 'max_target_corr', label: 'Representative selection',
        description: 'max_target_corr: keep feature most correlated with outcome; first: keep lowest-index feature' },
    ],
  },
  {
    // Python: step_select_ts_cv(outcome, cv, importance_method='permutation', threshold=0.0, n_features_to_select=None)
    type: 'step_select_ts_cv',
    name: 'TS CV Feature Selection',
    description: 'Selects features based on cross-validated importance using time series CV.',
    category: 'Feature Selection',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome column', required: true },
      { name: 'top_n', type: 'number', default: 10, min: 1, label: 'Top N features to keep' },
      { name: 'n_splits', type: 'number', default: 5, min: 2, label: 'CV splits' },
      { name: 'importance_method', type: 'select', options: [{ value: 'permutation', label: 'permutation' }, { value: 'f_regression', label: 'f_regression' }, { value: 'shap', label: 'shap' }], default: 'permutation', label: 'Importance method' },
    ],
  },
  // ST5 (review finding): the following 7 real backend feature-selection steps
  // were unreachable from the palette. The backend executor
  // (services/workflow_executor.py) has dedicated dispatch branches for each
  // and supplies the required `outcome` from the formula and constructs the
  // step-object args (base_step / global_step / cv) that a JSON config cannot
  // carry — so the flat param schemas below map onto what the executor reads
  // from step_params. All 7 are supervised + numeric-predictor auto-select.
  {
    // Python: step_select_fold_aware_importance(outcome, method='permutation',
    //   guard='inner_cv', n_splits=3, holdout_frac=0.2, threshold=0.0,
    //   n_features_to_select=None, estimator=None, random_state=None)
    type: 'step_select_fold_aware_importance',
    name: 'Fold-Aware Importance Selection',
    description: 'Leakage-safe feature selection — always computes importances on data the fitted estimator has not seen (inner CV or temporal holdout). Use inside tuning loops/backtests where ordinary SHAP/permutation selection would leak.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'method', type: 'select', label: 'Importance Method', default: 'permutation', options: [
        { value: 'permutation', label: 'Permutation' },
        { value: 'shap', label: 'SHAP' },
        { value: 'f_regression', label: 'F-Regression' },
      ]},
      { name: 'guard', type: 'select', label: 'Leakage Guard', default: 'inner_cv', options: [
        { value: 'inner_cv', label: 'Inner CV (TimeSeriesSplit)' },
        { value: 'holdout', label: 'Temporal Holdout (last rows)' },
      ], description: 'inner_cv uses TimeSeriesSplit; holdout reserves the last holdout_frac rows temporally' },
      { name: 'n_splits', type: 'integer', label: 'Inner CV Splits', default: 3, min: 2, max: 20,
        description: 'Number of inner CV splits when guard=inner_cv' },
      { name: 'holdout_frac', type: 'number', label: 'Holdout Fraction', default: 0.2, min: 0.05, max: 0.5, step: 0.05,
        description: 'Fraction of (last) rows reserved when guard=holdout' },
      { name: 'threshold', type: 'number', label: 'Min Importance', default: 0.0, min: 0, max: 10, step: 0.01,
        description: 'Minimum importance to retain a feature (ignored when Top N is set)' },
      { name: 'top_n', type: 'integer', label: 'Top N Features', min: 1, max: 100,
        description: 'Keep exactly this many top features (overrides threshold). Leave blank to use threshold.' },
      { name: 'random_state', type: 'number', label: 'Random Seed', min: 0, max: 99999,
        description: 'Random seed for reproducibility' },
      ...TS_CV_WINDOW_PARAMS,
    ],
  },
  {
    // Python: step_select_block_permutation(outcome, feature_groups=None,
    //   block_size='auto', n_repeats=30, threshold=0.0, n_features_to_select=None,
    //   fdr_method='by', alpha=0.10, estimator=None, scoring=..., cv_splitter=None,
    //   random_state=None)
    type: 'step_select_block_permutation',
    name: 'Block Permutation Selection',
    description: 'Time-series-aware permutation importance using a stationary bootstrap (block permutation) with FDR control. Use for autocorrelated series where ordinary single-row permutation breaks temporal dependence.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'block_size', type: 'string', label: 'Block Size', default: 'auto',
        description: '"auto" (Politis-White optimal block length) or an integer number of rows per block' },
      { name: 'n_repeats', type: 'integer', label: 'Permutation Repeats', default: 30, min: 5, max: 200,
        description: 'Permutation repeats per feature group' },
      { name: 'fdr_method', type: 'select', label: 'FDR Correction', default: 'by', options: [
        { value: 'by', label: 'Benjamini-Yekutieli' },
        { value: 'bh', label: 'Benjamini-Hochberg' },
        { value: 'none', label: 'None (disable FDR)' },
      ], description: 'Multiple-testing correction on per-group importance p-values' },
      { name: 'alpha', type: 'number', label: 'FDR Significance Level', default: 0.10, min: 0.01, max: 0.5, step: 0.01 },
      { name: 'threshold', type: 'number', label: 'Min Importance', default: 0.0, min: 0, max: 10, step: 0.01,
        description: 'Keep a feature/group when mean importance exceeds this (ignored when Top N is set)' },
      { name: 'top_n', type: 'integer', label: 'Top N Features', min: 1, max: 100,
        description: 'Keep exactly this many top features/groups. Leave blank to use threshold + FDR.' },
      { name: 'random_state', type: 'number', label: 'Random Seed', min: 0, max: 99999,
        description: 'Random seed for reproducibility' },
    ],
  },
  {
    // Python: step_select_ts_stability(outcome, base_step, cv_folds=5,
    //   initial=100, assess=20, frequency_threshold=0.6, pool_mode='independent',
    //   columns=None). The executor builds base_step (a fold-aware selector) itself.
    type: 'step_select_ts_stability',
    name: 'TS Stability Selection',
    description: 'Keeps only features consistently selected across rolling time-series CV folds. The backend wraps a fold-aware base selector and retains features chosen in at least the frequency threshold fraction of folds, then refits on the full training data.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'cv_folds', type: 'integer', label: 'Rolling CV Folds', default: 5, min: 2, max: 20 },
      { name: 'initial', type: 'integer', label: 'Initial Training Window (rows)', default: 100, min: 1,
        description: 'Rows in the first training window for the rolling CV sweep.' },
      { name: 'assess', type: 'integer', label: 'Assessment Window (rows)', default: 20, min: 1,
        description: 'Test-set size per fold.' },
      { name: 'skip', type: 'integer', label: 'Skip (Gap Between Folds)', default: 0, min: 0,
        description: 'Extra rows advanced between folds (stride = assess + skip).' },
      { name: 'slice_limit', type: 'integer', label: 'Number of Slices', min: 1,
        description: 'Maximum number of CV folds. Leave blank for all.' },
      { name: 'cumulative', type: 'boolean', label: 'Expanding Window', default: true,
        description: 'Expanding (cumulative) training window when on; rolling (fixed) when off.' },
      { name: 'frequency_threshold', type: 'number', label: 'Stability Frequency Threshold', default: 0.7, min: 0.1, max: 1, step: 0.05,
        description: 'Keep features selected in at least this fraction of folds' },
      { name: 'top_n', type: 'integer', label: 'Top N Features (base selector)', default: 10, min: 1, max: 100,
        description: 'Feature count for the per-fold base selector' },
      { name: 'pool_mode', type: 'select', label: 'Pool Mode', default: 'independent', options: [
        { value: 'independent', label: 'Independent' },
        { value: 'pooled', label: 'Pooled' },
      ]},
    ],
  },
  {
    // Python: step_select_hsic_lasso(outcome, n_features=10, B=20, M=3,
    //   kernel='Gaussian', discrete_x=False, columns=None). Requires the
    //   [hsic] extra (pyHSICLasso) on the backend.
    type: 'step_select_hsic_lasso',
    name: 'HSIC Lasso Selection',
    description: 'Nonlinear relevance-redundancy feature selection via HSIC Lasso (Hilbert-Schmidt Independence Criterion + group LASSO). Captures nonlinear dependencies that correlation/F-test miss. Requires the pyHSICLasso backend extra.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'n_features', type: 'integer', label: 'Number of Features', default: 10, min: 1, max: 100,
        description: 'Features to select (capped at available candidate columns)' },
      { name: 'B', type: 'integer', label: 'Block Size (B)', default: 20, min: 1, max: 200,
        description: 'Block size for Block HSIC Lasso (larger = more memory, can improve accuracy)' },
      { name: 'M', type: 'integer', label: 'Permutations (M)', default: 3, min: 1, max: 50,
        description: 'Permutations for approximate p-values (M=1 skips permutation testing for speed)' },
      { name: 'kernel', type: 'select', label: 'Feature Kernel', default: 'Gaussian', options: [
        { value: 'Gaussian', label: 'Gaussian' },
        { value: 'Delta', label: 'Delta (discrete features)' },
      ]},
    ],
  },
  {
    // Python: step_select_for_model(outcome, model_type, top_n=20,
    //   vif_threshold=5.0, adf_p_threshold=0.05, columns=None)
    type: 'step_select_for_model',
    name: 'Model-Aware Selection',
    description: 'Model-type-aware automatic feature selection routing — applies a selection strategy tuned to the downstream model family (e.g. multicollinearity pruning for linear models, stationarity checks for time-series models).',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'model_type', type: 'select', label: 'Downstream Model Type', default: 'tree', options: [
        { value: 'tree', label: 'Tree / Ensemble' },
        { value: 'linear', label: 'Linear / GLM' },
        { value: 'timeseries', label: 'Time Series' },
      ], description: 'The model family the selected features will feed into' },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 20, min: 1, max: 200 },
      { name: 'vif_threshold', type: 'number', label: 'VIF Threshold', default: 5.0, min: 1, max: 100, step: 0.5,
        description: 'Multicollinearity cutoff applied for linear-family models' },
      { name: 'adf_p_threshold', type: 'number', label: 'ADF p-value Threshold', default: 0.05, min: 0.01, max: 0.2, step: 0.01,
        description: 'Stationarity test cutoff applied for time-series-family models' },
    ],
  },
  {
    // Python: step_select_knockoff(outcome, fdr_level=0.1, ko_type='gaussian',
    //   statistic='lasso', seed=42, columns=None)
    type: 'step_select_knockoff',
    name: 'Knockoff Selection',
    description: 'Model-X knockoff filter for FDR-controlled feature selection. Constructs knockoff variables and keeps real features whose importance statistic dominates their knockoff, controlling the false discovery rate at the target level.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'fdr_level', type: 'number', label: 'Target FDR Level', default: 0.1, min: 0.01, max: 0.5, step: 0.01,
        description: 'Target false discovery rate' },
      { name: 'ko_type', type: 'select', label: 'Knockoff Type', default: 'gaussian', options: [
        { value: 'gaussian', label: 'Gaussian (model-X)' },
      ]},
      { name: 'statistic', type: 'select', label: 'Importance Statistic', default: 'lasso', options: [
        { value: 'lasso', label: 'Lasso Coefficient Difference' },
        { value: 'ridge', label: 'Ridge Coefficient Difference' },
        { value: 'ols', label: 'OLS Coefficient Difference' },
        { value: 'margcorr', label: 'Marginal Correlation' },
        { value: 'lsm', label: 'Lasso Signed Max' },
        { value: 'dlasso', label: 'Debiased Lasso' },
        { value: 'randomforest', label: 'Random Forest Importance' },
      ]},
      { name: 'seed', type: 'number', label: 'Random Seed', default: 42, min: 0, max: 99999,
        description: 'Random seed for knockoff construction' },
    ],
  },
  {
    // Python: step_select_grouped(outcome, group_col, global_step,
    //   local_step=None, min_global_features=3, min_local_features=1,
    //   pool_mode='pooled_then_prune', columns=None). The executor builds the
    //   global_step (a univariate selector from top_n) and resolves group_col
    //   from the configured group role.
    type: 'step_select_grouped',
    name: 'Grouped Selection (Panel)',
    description: 'Two-phase grouped feature selection for panel / hierarchical data — selects a global feature set across all groups, then prunes per group. The backend builds the global selector from Top N and reads the group column from the configured group role.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'group_col', type: 'string', label: 'Group Column',
        description: 'Panel/group identifier column. Defaults to the configured group role.' },
      { name: 'top_n', type: 'integer', label: 'Top N Features (global)', default: 10, min: 1, max: 100,
        description: 'Feature count for the global selection phase' },
      { name: 'pool_mode', type: 'select', label: 'Pool Mode', default: 'pooled_then_prune', options: [
        { value: 'pooled_then_prune', label: 'Pooled then Prune' },
      ]},
      { name: 'min_global_features', type: 'integer', label: 'Min Global Features', default: 3, min: 1, max: 100 },
      { name: 'min_local_features', type: 'integer', label: 'Min Local Features', default: 1, min: 1, max: 100 },
    ],
  },
  {
    // Python: step_select_autocorr_filter(outcome, p=None, threshold=0.1,
    //   max_lag_ccf=5, columns=None, skip=False, id=None, random_state=None).
    // PARITY (2026-06-23): present in recipe.py + executor dispatch, was missing
    // from the catalog.
    type: 'step_select_autocorr_filter',
    name: 'Autocorrelation Filter',
    description: 'Remove features whose correlation with the target is purely autocorrelation-confounded. Fits AR(p) to each feature and the target, then computes the CCF of the residuals. Only features with residual CCF >= threshold are kept — catching cases where shared trend/seasonality inflated apparent correlation.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'threshold', type: 'number', label: 'CCF Threshold', default: 0.1, min: 0.01, max: 1.0, step: 0.01,
        description: 'Minimum residual cross-correlation to retain a feature (deliberately low — only wholly spurious features are removed)' },
      { name: 'max_lag_ccf', type: 'integer', label: 'Max CCF Lags', default: 5, min: 1, max: 50,
        description: 'Number of CCF lags to check (including lag 0)' },
    ],
  },
  {
    // Python: step_select_domain_constraints(must_keep=None, forbidden=None,
    //   monotonic_increasing=None, monotonic_decreasing=None,
    //   on_violation='remove', columns=None, skip=False, id=None).
    // Note: outcome is optional (no y required) — supervised=false intentionally.
    // PARITY (2026-06-23): present in recipe.py + executor dispatch, was missing
    // from the catalog.
    type: 'step_select_domain_constraints',
    name: 'Domain Constraints Gate',
    description: 'Enforce domain knowledge as a final feature gate — block forbidden features, guarantee must-keep features, and optionally flag monotonicity violations. Does not require an outcome variable; apply after other selection steps as a hard rule layer.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: false,
    params: [
      { name: 'on_violation', type: 'select', label: 'On Monotonicity Violation', default: 'remove', options: [
        { value: 'remove', label: 'Remove the feature' },
        { value: 'warn', label: 'Warn but keep' },
      ], description: 'What to do when a feature violates a monotonicity constraint' },
    ],
  },
  {
    // Python: step_select_purged_background_shap(outcome, n_background=256,
    //   embargo_rows=0, background_mode='expanding', rolling_window=500,
    //   feature_perturbation='interventional', threshold=0.0,
    //   n_features_to_select=None, estimator=None, cv_splitter=None,
    //   random_state=None).
    // PARITY (2026-06-23): present in recipe.py, was missing from the catalog.
    type: 'step_select_purged_background_shap',
    name: 'Purged-Background SHAP Selection',
    description: 'Select features using SHAP with a per-fold purged background dataset, preventing look-ahead leakage (Marcos Lopez de Prado, Ch.5 §5.8). The SHAP background is drawn from the purged training fold and the explainer is rebuilt per fold.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'n_features_to_select', type: 'integer', label: 'Features to Select', default: 10, min: 1, max: 500,
        description: 'Keep exactly this many top-SHAP features' },
      { name: 'n_background', type: 'integer', label: 'Background Sample Size', default: 256, min: 32, max: 2000,
        description: 'Rows sampled from the purged training fold for the SHAP background' },
      { name: 'embargo_rows', type: 'integer', label: 'Embargo Rows', default: 0, min: 0, max: 200,
        description: 'Rows dropped from the end of the training fold before background sampling (match your CV embargo)' },
      { name: 'background_mode', type: 'select', label: 'Background Mode', default: 'expanding', options: [
        { value: 'expanding', label: 'Expanding window' },
        { value: 'rolling', label: 'Rolling window' },
      ]},
      { name: 'threshold', type: 'number', label: 'SHAP Threshold', default: 0.0, min: 0, max: 10, step: 0.01,
        description: 'Minimum mean-|SHAP| to retain a feature; overridden by Features to Select' },
      { name: 'random_state', type: 'integer', label: 'Random Seed', description: 'For reproducibility' },
    ],
  },
  {
    // Python: step_select_sage(outcome, estimator=None, loss='mse',
    //   n_background=256, embargo_rows=0, threshold=0.0, top_n=None,
    //   feature_groups=None, n_permutations=512, random_state=None).
    // Requires: pip install sage-importance
    // PARITY (2026-06-23): present in recipe.py + executor dispatch, was missing
    // from the catalog.
    type: 'step_select_sage',
    name: 'SAGE Feature Selection',
    description: 'Select features using SAGE (Shapley Additive Global importancE). Measures each feature\'s contribution to total loss reduction as Shapley values — zero for noise features, sums to total loss reduction. Unlike mean-|SHAP|, SAGE is globally coherent. Requires: pip install sage-importance.',
    category: 'Feature Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 500,
        description: 'Keep top N features by SAGE value' },
      { name: 'loss', type: 'select', label: 'Loss Function', default: 'mse', options: [
        { value: 'mse', label: 'MSE (regression)' },
        { value: 'cross_entropy', label: 'Cross-Entropy (classification)' },
        { value: 'accuracy', label: 'Accuracy (classification)' },
      ]},
      { name: 'n_background', type: 'integer', label: 'Background Sample Size', default: 256, min: 32, max: 2000 },
      { name: 'embargo_rows', type: 'integer', label: 'Embargo Rows', default: 0, min: 0, max: 200,
        description: 'Rows dropped from training fold before background sampling' },
      { name: 'n_permutations', type: 'integer', label: 'Permutations (convergence budget)', default: 512, min: 64, max: 4096 },
      { name: 'threshold', type: 'number', label: 'SAGE Threshold', default: 0.0, min: 0, max: 10, step: 0.001,
        description: 'Minimum SAGE value to retain a feature; overridden by Top N' },
      { name: 'random_state', type: 'integer', label: 'Random Seed', description: 'For reproducibility' },
    ],
  },
];

// ============================================
// Causal Selection Steps
// ============================================
const CAUSAL_SELECTION_STEPS: StepDefinition[] = [
  {
    // FIX: Python requires 'outcome' param.
    type: 'step_select_pcmci',
    name: 'PCMCI Causal Selection',
    description: 'Select features using PCMCI causal discovery (requires tigramite)',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'tau_max', type: 'integer', label: 'Max Lag (tau_max)', default: 3, min: 1, max: 50 },
      { name: 'pc_alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.001, max: 0.1, step: 0.01 },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
    ],
  },
  {
    // FIX: Python requires 'outcome' param; param is 'lags' not 'lags' (was correct already).
    type: 'step_select_varlingam',
    name: 'VARLiNGAM Selection',
    description: 'Select features using VARLiNGAM causal model',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'lags', type: 'integer', label: 'Lags', default: 1, min: 1, max: 50 },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
    ],
  },
  {
    // Python: step_select_transfer_entropy(outcome, k=5, embedding_dim=1,
    //   delay=1, top_n=10, significance_level=0.05, n_permutations=100,
    //   skip=False, id=None). New in causal_selection_extended.py.
    type: 'step_select_transfer_entropy',
    name: 'Transfer Entropy Selection',
    description: 'Select features using Transfer Entropy for nonlinear causal detection. Quantifies directed information transfer from each feature to the target, detecting nonlinear causal relationships without assuming a specific functional form. Best for nonlinear time series causality and complex dynamics.',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'k', type: 'integer', label: 'Bins (k)', default: 5, min: 2, max: 20,
        description: 'Number of bins for discretization of continuous variables' },
      { name: 'embedding_dim', type: 'integer', label: 'Embedding Dimension', default: 1, min: 1, max: 10,
        description: 'Dimension of the history embedding' },
      { name: 'delay', type: 'integer', label: 'Time Delay', default: 1, min: 1, max: 20,
        description: 'Time delay for the history embedding' },
      { name: 'significance_level', type: 'number', label: 'Significance Level', default: 0.05, min: 0.001, max: 0.2, step: 0.01 },
      { name: 'n_permutations', type: 'integer', label: 'Permutation Tests', default: 100, min: 10, max: 1000 },
    ],
  },
  {
    // Python: step_select_causal_impact(outcome, intervention_index,
    //   top_n=10, prior_level_sd=0.01, n_samples=1000, skip=False, id=None).
    // New in causal_selection_extended.py.
    type: 'step_select_causal_impact',
    name: 'Causal Impact Selection',
    description: 'Select features using Causal Impact analysis for intervention effects. Constructs synthetic controls from predictors and selects features with strong predictive power for the counterfactual. Best for intervention analysis and treatment effect estimation.',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'intervention_index', type: 'integer', label: 'Intervention Index (row)', default: 0, min: 0,
        description: 'Row index (or date string) where the intervention occurred' },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'prior_level_sd', type: 'number', label: 'Prior Level SD', default: 0.01, min: 0.001, max: 1.0, step: 0.001,
        description: 'Prior standard deviation for the level component in the state space model' },
      { name: 'n_samples', type: 'integer', label: 'MCMC Samples', default: 1000, min: 100, max: 10000 },
    ],
  },
  {
    // Python: step_select_ccm(outcome, embedding_dim=3, tau=1,
    //   lib_sizes=None, top_n=10, n_neighbors=None, skip=False, id=None).
    // New in causal_selection_extended.py.
    type: 'step_select_ccm',
    name: 'Convergent Cross Mapping (CCM)',
    description: 'Select features using Convergent Cross Mapping for nonlinear dynamical systems. Detects causality in coupled systems by testing if the historical record of one variable can estimate another (Sugihara et al. 2012). Best for ecological data and nonlinear dynamics.',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'embedding_dim', type: 'integer', label: 'Embedding Dimension (E)', default: 3, min: 1, max: 20,
        description: 'Embedding dimension for attractor reconstruction' },
      { name: 'tau', type: 'integer', label: 'Time Delay (tau)', default: 1, min: 1, max: 20,
        description: 'Time delay for the embedding' },
    ],
  },
  {
    // Python: step_select_ci_tests(outcome, tests=None, alpha=0.05, top_n=10,
    //   conditioning_set_size=2, skip=False, id=None). Default tests:
    //   ['parcorr', 'mutual_info']. New in causal_selection_advanced.py.
    type: 'step_select_ci_tests',
    name: 'Conditional Independence Tests',
    description: 'Select features using multiple Conditional Independence tests. Applies a suite of CI tests (partial correlation, mutual information) to identify features that remain dependent on the outcome after conditioning on other features. Robust causal discovery for general feature selection.',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'alpha', type: 'number', label: 'Significance Level', default: 0.05, min: 0.001, max: 0.2, step: 0.01 },
      { name: 'conditioning_set_size', type: 'integer', label: 'Max Conditioning Set Size', default: 2, min: 1, max: 5,
        description: 'Maximum number of conditioning variables to consider' },
    ],
  },
  {
    // Python: step_select_ges(outcome, score_type='bic', top_n=10,
    //   max_parents=5, skip=False, id=None). New in causal_selection_advanced.py.
    type: 'step_select_ges',
    name: 'GES Causal Selection',
    description: 'Select features using Greedy Equivalence Search (GES) algorithm. Searches over DAG structures to find the graph that best explains the data, then selects features that are causal ancestors of the outcome. Best for discovering causal structure. Note: simplified implementation; for production, consider causal-learn.',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'score_type', type: 'select', label: 'Scoring Function', default: 'bic', options: [
        { value: 'bic', label: 'BIC' },
        { value: 'aic', label: 'AIC' },
        { value: 'cv', label: 'Cross-Validation' },
      ]},
      { name: 'max_parents', type: 'integer', label: 'Max Parents per Node', default: 5, min: 1, max: 20 },
    ],
  },
  {
    // Python: step_select_dynotears(outcome, max_lag=1, top_n=10,
    //   lambda_1=0.01, lambda_2=0.01, max_iter=100, skip=False, id=None).
    // New in causal_selection_advanced.py.
    type: 'step_select_dynotears',
    name: 'DYNOTEARS Selection',
    description: 'Select features using the DYNOTEARS algorithm for DAG learning in time series. Extends NOTEARS to temporal data by learning contemporaneous and lagged DAG structures via continuous optimization. Best for time series causal structure learning. Note: simplified implementation.',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'max_lag', type: 'integer', label: 'Max Time Lag', default: 1, min: 1, max: 20 },
      { name: 'lambda_1', type: 'number', label: 'L1 Regularization (lambda_1)', default: 0.01, min: 0.0001, max: 1.0, step: 0.001 },
      { name: 'lambda_2', type: 'number', label: 'Acyclicity Penalty (lambda_2)', default: 0.01, min: 0.0001, max: 1.0, step: 0.001 },
      { name: 'max_iter', type: 'integer', label: 'Max Iterations', default: 100, min: 10, max: 1000 },
    ],
  },
  {
    // Python: step_select_dowhy(outcome, treatment_cols=None, method='backdoor',
    //   top_n=10, skip=False, id=None). New in causal_selection_advanced.py.
    // Requires: pip install dowhy
    type: 'step_select_dowhy',
    name: 'DoWhy Causal Selection',
    description: 'Select features using the DoWhy causal inference framework. Identifies features with significant causal effects on the outcome using backdoor adjustment or other causal methods. Best when treatment/intervention variables are known. Requires: pip install dowhy.',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'method', type: 'select', label: 'Identification Method', default: 'backdoor', options: [
        { value: 'backdoor', label: 'Backdoor Adjustment' },
        { value: 'iv', label: 'Instrumental Variables' },
        { value: 'frontdoor', label: 'Front-Door Adjustment' },
      ]},
    ],
  },
  {
    // Python: step_select_iv(outcome, treatment_col, instrument_cols, top_n=10,
    //   min_f_stat=10.0, skip=False, id=None). treatment_col and instrument_cols
    //   are required positional args. New in causal_selection_advanced.py.
    type: 'step_select_iv',
    name: 'Instrumental Variables Selection',
    description: 'Select features using Instrumental Variables (IV) estimation for causal inference in the presence of unmeasured confounding. Identifies causal effects using valid instruments. Best when strong instruments are available (F-statistic > 10 rule of thumb).',
    category: 'Causal Selection',
    columnSelector: 'all_numeric_predictors',
    supervised: true,
    params: [
      { name: 'outcome', type: 'string', label: 'Outcome Column', required: true },
      { name: 'treatment_col', type: 'string', label: 'Treatment Column', required: true,
        description: 'The endogenous treatment variable whose causal effect on the outcome is being estimated' },
      { name: 'top_n', type: 'integer', label: 'Top N Features', default: 10, min: 1, max: 100 },
      { name: 'min_f_stat', type: 'number', label: 'Min F-Statistic', default: 10.0, min: 1.0, max: 100.0, step: 0.5,
        description: 'Minimum first-stage F-statistic for instrument relevance (rule of thumb: > 10)' },
    ],
  },
];

// ============================================
// Financial Steps
// ============================================
const FINANCIAL_STEPS: StepDefinition[] = [
  {
    type: 'step_trend',
    name: 'Trend Indicators',
    description: 'Calculate ADX trend strength indicator. Requires date column assigned. Uses outcome column as close price.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'adx_periods', type: 'range', label: 'ADX Periods', default: [14], min: 1, max: 200 },
    ],
  },
  {
    type: 'step_volatility',
    name: 'Volatility Indicators',
    description: 'Calculate Bollinger Bands volatility indicator. Requires date column assigned. Uses outcome column as close price.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'window', type: 'number', label: 'Bollinger Band Period', default: 20, min: 2, max: 100 },
    ],
  },
  {
    type: 'step_oscillators',
    name: 'Oscillator Indicators',
    description: 'Calculate RSI and MACD oscillator indicators. Requires date column assigned. Uses outcome column as close price.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'window', type: 'number', label: 'RSI Period', default: 14, min: 2, max: 100 },
    ],
  },
  {
    type: 'step_risk',
    name: 'Risk Metrics',
    description: 'Calculate financial risk indicators (Drawdown, Hurst Exponent). Uses date_col/close_col from column roles.',
    category: 'Financial',
    params: [
      { name: 'drawdown', type: 'boolean', label: 'Compute Drawdown', default: true },
      { name: 'hurst', type: 'boolean', label: 'Compute Hurst Exponent', default: false },
      { name: 'hurst_window', type: 'number', label: 'Hurst Window', default: 100, min: 20, max: 500 },
    ],
  },
  {
    type: 'step_fractional_diff',
    name: 'Fractional Differencing',
    description: 'Apply fractional differencing to maintain memory',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'd', type: 'number', label: 'Differencing Order (d)', default: 0.5, min: 0, max: 1, step: 0.1 },
      { name: 'threshold', type: 'number', label: 'Weight Threshold', default: 1e-5 },
    ],
  },
  {
    // Individual financial indicators — wired by the executor onto the
    // composite py_recipes steps (step_oscillators / step_volatility /
    // step_trend) with the other indicators disabled (04-H3). Uses the first
    // selected column as close_col and the date role as date_col.
    type: 'step_macd',
    name: 'MACD',
    description: 'Moving Average Convergence Divergence (MACD) indicator. Use step_oscillators for combined RSI+MACD.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'fast_period', type: 'number', label: 'Fast Period', default: 12, min: 2, max: 50 },
      { name: 'slow_period', type: 'number', label: 'Slow Period', default: 26, min: 2, max: 100 },
      { name: 'signal_period', type: 'number', label: 'Signal Period', default: 9, min: 2, max: 50 },
    ],
  },
  {
    type: 'step_rsi',
    name: 'RSI',
    description: 'Relative Strength Index (RSI) oscillator. Use step_oscillators for combined RSI+MACD.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'period', type: 'number', label: 'RSI Period', default: 14, min: 2, max: 100 },
    ],
  },
  {
    type: 'step_bollinger',
    name: 'Bollinger Bands',
    description: 'Bollinger Bands volatility indicator. Use step_volatility for combined ATR+Bollinger.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'period', type: 'number', label: 'Period', default: 20, min: 2, max: 100 },
      { name: 'std_dev', type: 'number', label: 'Std Dev Multiplier', default: 2.0, min: 0.5, max: 5.0, step: 0.1 },
    ],
  },
  {
    type: 'step_atr',
    name: 'ATR',
    description: 'Average True Range (ATR) volatility indicator. Use step_volatility for combined ATR+Bollinger.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'period', type: 'number', label: 'ATR Period', default: 14, min: 2, max: 100 },
      { name: 'high_col', type: 'string', label: 'High Column', description: 'OHLC high column (falls back to 2nd selected column, then close)' },
      { name: 'low_col', type: 'string', label: 'Low Column', description: 'OHLC low column (falls back to 3rd selected column, then close)' },
    ],
  },
  {
    type: 'step_adx',
    name: 'ADX',
    description: 'Average Directional Index (ADX) trend strength indicator. Needs OHLC high/low columns. Use step_trend for combined SMA+EMA+ADX.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'period', type: 'number', label: 'ADX Period', default: 14, min: 2, max: 100 },
      { name: 'high_col', type: 'string', label: 'High Column', description: 'OHLC high column (falls back to 2nd selected column, then close)' },
      { name: 'low_col', type: 'string', label: 'Low Column', description: 'OHLC low column (falls back to 3rd selected column, then close)' },
    ],
  },
  {
    type: 'step_sma',
    name: 'SMA',
    description: 'Simple Moving Average (SMA). Use step_trend for combined SMA+EMA+ADX.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'period', type: 'number', label: 'SMA Period', default: 20, min: 2, max: 365 },
    ],
  },
  {
    type: 'step_ema',
    name: 'EMA',
    description: 'Exponential Moving Average (EMA). Use step_trend for combined SMA+EMA+ADX.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'period', type: 'number', label: 'EMA Period', default: 20, min: 2, max: 365 },
      { name: 'span', type: 'number', label: 'EMA Span (optional)', description: 'Override period with explicit span' },
    ],
  },
  {
    type: 'step_volatility_ewm',
    name: 'EWM Volatility',
    description: 'Calculate exponentially weighted moving volatility. Uses first selected column as return_col, date/group from column roles.',
    category: 'Financial',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'span', type: 'number', label: 'EWM Span', default: 20, min: 2, max: 252 },
      { name: 'use_returns', type: 'boolean', label: 'Input is Returns', default: true,
        description: 'True if input column is returns, False if prices (will compute returns first)' },
    ],
  },
];

// ============================================
// Outlier Handling Steps
// ============================================
const OUTLIER_HANDLING_STEPS: StepDefinition[] = [
  {
    // Python: step_outlier(columns, method='iqr', strategy='flag', factor=1.5,
    //   threshold=3.0, contamination=0.05, n_neighbors=20). Method exists in
    //   recipe.py — step is enabled (parity fix 2026-06-23).
    type: 'step_outlier',
    name: 'Outlier Detection & Treatment',
    description: 'Detect and treat outliers with multiple methods (IQR, Z-score, Isolation Forest, LOF, DBSCAN) and strategies (flag, cap, impute). Uses Recipe.step_outlier() — fully supported.',
    category: 'Outlier Handling',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'method', type: 'select', label: 'Detection Method', default: 'iqr', options: [
        { value: 'iqr', label: 'IQR' },
        { value: 'zscore', label: 'Z-Score' },
        { value: 'isolation_forest', label: 'Isolation Forest' },
        { value: 'lof', label: 'Local Outlier Factor' },
        { value: 'dbscan', label: 'DBSCAN' },
      ]},
      { name: 'strategy', type: 'select', label: 'Treatment Strategy', default: 'flag', options: [
        { value: 'flag', label: 'Flag (add indicator column)' },
        { value: 'cap', label: 'Cap at boundary' },
        { value: 'impute', label: 'Impute with median' },
      ]},
      { name: 'factor', type: 'number', label: 'IQR Multiplier', default: 1.5, min: 0.5, max: 5, step: 0.1,
        description: 'Used with IQR method' },
      { name: 'threshold', type: 'number', label: 'Z-Score Threshold', default: 3.0, min: 1, max: 5, step: 0.1,
        description: 'Used with Z-Score method' },
      { name: 'contamination', type: 'number', label: 'Contamination', default: 0.05, min: 0.01, max: 0.5, step: 0.01,
        description: 'Expected outlier fraction (Isolation Forest/LOF)' },
      { name: 'n_neighbors', type: 'integer', label: 'N Neighbors (LOF)', default: 20, min: 2, max: 100,
        description: 'Used with LOF method' },
    ],
  },
  {
    type: 'step_winsorizer',
    name: 'Winsorize',
    description: 'Cap extreme values at specified percentiles or IQR boundaries',
    category: 'Outlier Handling',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'capping_method', type: 'select', label: 'Capping Method', default: 'iqr', options: [
        { value: 'iqr', label: 'IQR' },
        { value: 'gaussian', label: 'Gaussian (std dev)' },
        { value: 'quantiles', label: 'Quantiles' },
      ]},
      { name: 'tail', type: 'select', label: 'Tail', default: 'both', options: [
        { value: 'both', label: 'Both' },
        { value: 'right', label: 'Right (upper)' },
        { value: 'left', label: 'Left (lower)' },
      ]},
      { name: 'fold', type: 'number', label: 'Fold (IQR/Std multiplier)', default: 1.5, min: 0.5, max: 5, step: 0.1 },
    ],
  },
  {
    type: 'step_outlier_trimmer',
    name: 'Outlier Row Removal',
    description: 'Remove rows containing outlier values in specified columns',
    category: 'Outlier Handling',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'capping_method', type: 'select', label: 'Detection Method', default: 'iqr', options: [
        { value: 'iqr', label: 'IQR' },
        { value: 'gaussian', label: 'Gaussian (std dev)' },
        { value: 'quantiles', label: 'Quantiles' },
      ]},
      { name: 'tail', type: 'select', label: 'Tail', default: 'both', options: [
        { value: 'both', label: 'Both' },
        { value: 'right', label: 'Right (upper)' },
        { value: 'left', label: 'Left (lower)' },
      ]},
      { name: 'fold', type: 'number', label: 'Fold (IQR/Std multiplier)', default: 1.5, min: 0.5, max: 5, step: 0.1 },
    ],
  },
  {
    type: 'step_hampel',
    name: 'Hampel Despiker',
    description: 'Hampel rolling-MAD despiker (trailing/leak-safe by default).',
    category: 'Outlier Handling',
    columnSelector: 'all_numeric_predictors',
    params: [
      { name: 'window', type: 'integer', label: 'Window Size', default: 7, min: 3 },
      { name: 'n_sigmas', type: 'number', label: 'N Sigmas', default: 3.0, min: 0.1, step: 0.1 },
      { name: 'strategy', type: 'select', label: 'Strategy', default: 'flag', options: [
        { value: 'flag', label: 'Flag (add indicator column)' },
        { value: 'impute', label: 'Impute' },
        { value: 'cap', label: 'Cap' },
      ]},
      { name: 'center', type: 'boolean', label: 'Centered Window', default: false,
        description: 'False = trailing (leak-safe); True = centered (EDA only)' },
      { name: 'group_by', type: 'columns', label: 'Group By', description: 'Reset windows per series on panel data (optional)' },
    ],
  },
];

// ============================================
// Row Operations Steps
// ============================================
const ROW_OPERATIONS_STEPS: StepDefinition[] = [
  {
    type: 'step_naomit',
    name: 'Remove Missing Rows',
    description: 'Remove rows with any missing values',
    category: 'Row Operations',
    columnSelector: 'all_predictors',
    params: [],
  },
  // NOTE: step_sample, step_filter, step_slice, step_arrange, step_shuffle are
  // intentionally not implemented in py_recipes. Recipe steps must transform
  // columns (not rows) so that the same prep() logic applies identically to
  // training and test data without breaking truth/prediction alignment. Row
  // mutation (sampling, filtering, slicing, sorting) only makes sense on the
  // full dataset before splitting — doing it inside a recipe step would silently
  // drop test rows or reorder them, corrupting forecasts and CV metrics.
  // These entries remain here so the palette clearly explains the limitation.
  {
    type: 'step_sample',
    name: 'Sample Rows',
    description: '[Not available] Row sampling cannot be a recipe step — recipes are applied identically to training and test data; dropping rows inside prep() would corrupt truth/prediction alignment in forecasting and CV. Downsample before fitting instead.',
    category: 'Row Operations',
    columnSelector: 'all_predictors',
    disabled: true,
    params: [
      { name: 'size', type: 'number', label: 'Sample Size', default: 1000, min: 1 },
      { name: 'replace', type: 'boolean', label: 'With Replacement', default: false },
    ],
  },
  {
    type: 'step_filter',
    name: 'Filter Rows',
    description: '[Not available] Row filtering cannot be a recipe step — recipes are applied identically to training and test data; filtering rows inside prep() would corrupt truth/prediction alignment in forecasting and CV. Filter the dataset before fitting instead.',
    category: 'Row Operations',
    columnSelector: 'custom',
    disabled: true,
    params: [
      { name: 'condition', type: 'string', label: 'Filter Condition', description: 'e.g., "sales > 0" or "group == \'North\'"' },
    ],
  },
  {
    type: 'step_slice',
    name: 'Slice Rows',
    description: '[Not available] Row slicing cannot be a recipe step — recipes are applied identically to training and test data; slicing rows inside prep() would corrupt truth/prediction alignment in forecasting and CV. Slice the dataset before fitting instead.',
    category: 'Row Operations',
    columnSelector: 'custom',
    disabled: true,
    params: [
      { name: 'start', type: 'number', label: 'Start Index', default: 0 },
      { name: 'end', type: 'number', label: 'End Index', default: 1000 },
    ],
  },
  {
    type: 'step_arrange',
    name: 'Sort Rows',
    description: '[Not available] Row sorting cannot be a recipe step — recipes are applied identically to training and test data; reordering rows inside prep() would break time-series ordering assumptions and corrupt forecasts. Sort the dataset before fitting instead.',
    category: 'Row Operations',
    columnSelector: 'custom',
    disabled: true,
    params: [
      { name: 'descending', type: 'boolean', label: 'Descending Order', default: false },
    ],
  },
  {
    type: 'step_shuffle',
    name: 'Shuffle Rows',
    description: '[Not available] Row shuffling cannot be a recipe step — recipes are applied identically to training and test data; shuffling rows inside prep() would destroy time-series ordering and corrupt forecasts. Shuffle the dataset before fitting instead.',
    category: 'Row Operations',
    columnSelector: 'custom',
    disabled: true,
    params: [
      { name: 'seed', type: 'number', label: 'Random Seed', description: 'For reproducibility' },
    ],
  },
  {
    type: 'step_rm',
    name: 'Remove Columns',
    description: 'Remove specified columns from the dataset',
    category: 'Row Operations',
    params: [
      { name: 'columns', type: 'columns', label: 'Columns to Remove', required: true },
    ],
  },
  {
    type: 'step_select',
    name: 'Select Columns',
    description: 'Keep only specified columns (inverse of Remove Columns)',
    category: 'Row Operations',
    params: [
      { name: 'columns', type: 'columns', label: 'Columns to Keep', required: true },
    ],
  },
  {
    type: 'step_remove_original_predictors',
    name: 'Remove Original Predictors',
    description: 'After engineering (lags, rolling, …), drop the raw predictor columns and keep only the engineered features. Keeps the outcome, the date index, and group columns. Place it AFTER your lag/rolling steps.',
    category: 'Row Operations',
    params: [
      { name: 'numeric_only', type: 'boolean', label: 'Numeric predictors only', default: true, description: 'Remove only original NUMERIC predictors (keep categorical / group columns). Turn off to also drop original categorical predictors (the date index and outcome are always kept).' },
      { name: 'keep', type: 'columns', label: 'Columns to always keep', description: 'Optional: original predictors to preserve even though they are not engineered.' },
    ],
  },
];

// ============================================
// Export All Categories
// ============================================
export const STEP_CATEGORIES: StepCategory[] = [
  {
    name: 'Imputation',
    icon: 'Eraser',
    description: 'Handle missing values',
    steps: IMPUTATION_STEPS,
  },
  {
    name: 'Normalization',
    icon: 'Scaling',
    description: 'Scale and transform numeric values',
    steps: NORMALIZATION_STEPS,
  },
  {
    name: 'Encoding',
    icon: 'Binary',
    description: 'Convert categorical variables',
    steps: ENCODING_STEPS,
  },
  {
    name: 'Feature Engineering',
    icon: 'Wand2',
    description: 'Create new features',
    steps: FEATURE_ENGINEERING_STEPS,
  },
  {
    name: 'Dimension Reduction',
    icon: 'Shrink',
    description: 'Reduce dimensionality',
    steps: DIMENSION_REDUCTION_STEPS,
  },
  {
    name: 'Time Series',
    icon: 'Clock',
    description: 'Time-based features',
    steps: TIME_SERIES_STEPS,
  },
  {
    name: 'Feature Selection',
    icon: 'Filter',
    description: 'Select important features',
    steps: FEATURE_SELECTION_STEPS,
  },
  {
    name: 'Causal Selection',
    icon: 'GitBranch',
    description: 'Causal discovery methods',
    steps: CAUSAL_SELECTION_STEPS,
  },
  {
    name: 'Financial',
    icon: 'TrendingUp',
    description: 'Financial indicators',
    steps: FINANCIAL_STEPS,
  },
  {
    name: 'Outlier Handling',
    icon: 'ShieldAlert',
    description: 'Detect and treat outliers',
    steps: OUTLIER_HANDLING_STEPS,
  },
  {
    name: 'Row Operations',
    icon: 'Rows',
    description: 'Filter and sample rows',
    steps: ROW_OPERATIONS_STEPS,
  },
];

// ============================================
// Intra-category subgroups (palette browsability)
// ============================================
//
// Maps a step `type` → a thin sub-group label WITHIN its category. Only the
// large categories (over ~12 steps) are sub-grouped; small categories stay
// flat. Steps absent from this map render under an "Other" bucket in the
// palette, so the map need not be exhaustive and new steps degrade gracefully.
//
// This is presentation metadata ONLY: it is stamped onto each StepDefinition
// when ALL_STEPS is built (the per-category arrays above stay untouched), and
// it never influences fitting, dispatch, ordering, or leak-safety. A step's
// `subgroup` is therefore always consistent with its `category`.
//
// Feature Selection (47 steps) gets the requested taxonomy:
//   Filter · Univariate · Wrapper · Embedded · TS-aware · Causal
const STEP_SUBGROUPS: Record<string, string> = {
  // --- Normalization (20) — Scale vs Transform ---
  step_normalize: 'Scale',
  step_center: 'Scale',
  step_scale: 'Scale',
  step_range: 'Scale',
  step_percentile: 'Scale',
  step_cs_rank: 'Scale',
  step_log: 'Transform',
  step_sqrt: 'Transform',
  step_boxcox: 'Transform',
  step_yeojohnson: 'Transform',
  step_inverse: 'Transform',
  step_best_normalize: 'Transform',

  // --- Encoding (16) — Nominal dummies / Target-aware / Binning ---
  step_dummy: 'Nominal → numeric',
  step_one_hot: 'Nominal → numeric',
  step_integer: 'Nominal → numeric',
  step_other: 'Nominal → numeric',
  step_novel: 'Nominal → numeric',
  step_unknown: 'Nominal → numeric',
  step_ordinal: 'Nominal → numeric',
  step_target_encode: 'Target-aware',
  step_target: 'Target-aware',
  step_woe: 'Target-aware',
  step_quantile_encode: 'Target-aware',
  step_bin: 'Binning / discretise',
  step_discretize: 'Binning / discretise',
  step_cut: 'Binning / discretise',
  step_dt_discretiser: 'Binning / discretise',
  step_optimal_bin: 'Binning / discretise',

  // --- Feature Engineering (20) — Basis/polynomial / Interactions / Projection ---
  step_poly: 'Basis & splines',
  step_spline: 'Basis & splines',
  step_bs: 'Basis & splines',
  step_ns: 'Basis & splines',
  step_spline_b: 'Basis & splines',
  step_harmonic: 'Basis & splines',
  step_interact: 'Interactions & ratios',
  step_ratio: 'Interactions & ratios',
  step_h_stat: 'Interactions & ratios',
  step_mutate: 'Interactions & ratios',
  step_math_features: 'Interactions & ratios',
  step_relative_features: 'Interactions & ratios',
  step_sir: 'Supervised projection',
  step_scaled_pca: 'Supervised projection',
  step_fpca: 'Supervised projection',
  step_safe: 'Supervised projection',
  step_safe_v2: 'Supervised projection',
  step_splitwise: 'Supervised projection',
  step_dt_features: 'Tree-derived',
  step_dt_pred_features: 'Tree-derived',

  // --- Time Series (21) — Lags / Calendar / Decomposition / Diagnostics ---
  step_lag: 'Lags & windows',
  step_lead: 'Lags & windows',
  step_diff: 'Lags & windows',
  step_pct_change: 'Lags & windows',
  step_rolling: 'Lags & windows',
  step_ewm: 'Lags & windows',
  step_expanding: 'Lags & windows',
  step_best_lag: 'Lags & windows',
  step_date: 'Calendar & seasonality',
  step_holiday: 'Calendar & seasonality',
  step_fourier: 'Calendar & seasonality',
  step_timeseries_signature: 'Calendar & seasonality',
  step_weight_time_decay: 'Calendar & seasonality',
  step_detrend: 'Decomposition',
  step_deseasonalize: 'Decomposition',
  step_vmd: 'Decomposition',
  step_breakpoint_dummies: 'Decomposition',
  step_stationary: 'Diagnostics & regimes',
  step_detect_regime: 'Diagnostics & regimes',
  step_detect_regime_causal: 'Diagnostics & regimes',
  step_clean_anomalies: 'Diagnostics & regimes',
  step_permutation_entropy: 'Diagnostics & regimes',

  // --- Feature Selection (47) — the requested 6-way taxonomy ---
  // Filter: model-free statistical/structural screens.
  step_zv: 'Filter',
  step_nzv: 'Filter',
  step_corr: 'Filter',
  step_lincomb: 'Filter',
  step_filter_missing: 'Filter',
  step_vif: 'Filter',
  step_select_variance_threshold: 'Filter',
  step_select_smart_corr: 'Filter',
  step_select_corr_cluster: 'Filter',
  step_select_psi: 'Filter',
  // Univariate: per-feature score vs the target.
  step_pvalue: 'Univariate',
  step_filter_anova: 'Univariate',
  step_filter_mutual_info: 'Univariate',
  step_filter_roc_auc: 'Univariate',
  step_filter_chisq: 'Univariate',
  step_filter_rf_importance: 'Univariate',
  step_select_univariate: 'Univariate',
  step_mrmr: 'Univariate',
  // Wrapper: search around a fitted model (importance / RFE / search).
  step_select_shap: 'Wrapper',
  step_select_permutation: 'Wrapper',
  step_boruta: 'Wrapper',
  step_rfe: 'Wrapper',
  step_vip: 'Wrapper',
  step_select_genetic_algorithm: 'Wrapper',
  step_select_genetic_rl: 'Wrapper',
  step_select_stepwise: 'Wrapper',
  step_select_lofo: 'Wrapper',
  step_select_probe: 'Wrapper',
  step_select_powershap: 'Wrapper',
  step_select_shaprfecv: 'Wrapper',
  step_select_for_model: 'Wrapper',
  // Embedded: selection that falls out of a regularised / structured fit.
  step_select_auto: 'Univariate',
  step_predictors_best: 'Univariate',
  step_predictor_best: 'Univariate',
  step_predictors_desirability: 'Univariate',
  step_predictor_desirability: 'Univariate',
  step_predictor_retain: 'Univariate',
  step_select_lasso: 'Embedded',
  step_select_two_stage: 'Embedded',
  step_select_aggregator: 'Embedded',
  step_select_ridge: 'Embedded',
  step_select_elastic_net: 'Embedded',
  step_select_sgl: 'Embedded',
  step_select_grouped: 'Embedded',
  step_select_knockoff: 'Embedded',
  step_select_hsic_lasso: 'Embedded',
  // TS-aware: respects temporal structure / fold position.
  step_select_granger: 'TS-aware',
  step_select_stationary: 'TS-aware',
  step_select_cointegration: 'TS-aware',
  step_select_seasonal: 'TS-aware',
  step_select_stability: 'TS-aware',
  step_select_ts_cv: 'TS-aware',
  step_select_ts_stability: 'TS-aware',
  step_select_fold_aware_importance: 'TS-aware',
  step_select_block_permutation: 'TS-aware',
  step_select_autocorr_filter: 'TS-aware',
  // Domain / advanced: purged SHAP, SAGE, domain constraints, purged-background.
  step_select_domain_constraints: 'Embedded',
  step_select_purged_background_shap: 'Wrapper',
  step_select_sage: 'Wrapper',

  // --- Financial (13) — Trend/momentum / Volatility/risk / Bands ---
  step_trend: 'Trend & momentum',
  step_oscillators: 'Trend & momentum',
  step_macd: 'Trend & momentum',
  step_rsi: 'Trend & momentum',
  step_adx: 'Trend & momentum',
  step_sma: 'Trend & momentum',
  step_ema: 'Trend & momentum',
  step_volatility: 'Volatility & risk',
  step_risk: 'Volatility & risk',
  step_fractional_diff: 'Volatility & risk',
  step_atr: 'Volatility & risk',
  step_volatility_ewm: 'Volatility & risk',
  step_bollinger: 'Bands & channels',
};

/** Fallback sub-group label for steps in a sub-grouped category with no mapping. */
export const SUBGROUP_OTHER = 'Other';

// ============================================
// Search synonyms / aliases (Library step search recall)
// ============================================
//
// Maps a step `type` → an array of extra search terms (synonyms, aliases, common
// names) that a user might type but which do NOT appear in the step's `name`,
// `type`, or `description`. This is pure search metadata: it is stamped onto each
// StepDefinition as `keywords` when ALL_STEPS is built (the per-category arrays
// above stay untouched) and is consumed ONLY by the Library search predicate
// (`matchesSearch` in recipe/Library.tsx). It never influences fitting, dispatch,
// ordering, or leak-safety.
//
// The map is intentionally non-exhaustive — it targets the high-value cases where
// the everyday term for a transform differs from its library name (e.g. a user
// types "standardize" / "zscore" expecting step_normalize, or "one-hot"
// expecting step_dummy). Steps with no entry simply fall back to name/type/
// description/subgroup matching, so new steps degrade gracefully.
const STEP_KEYWORDS: Record<string, readonly string[]> = {
  // --- Imputation — "missing", "NaN", "fill" vocabulary ---
  step_impute_mean: ['missing', 'nan', 'fill', 'fillna'],
  step_impute_median: ['missing', 'nan', 'fill', 'fillna'],
  step_impute_mode: ['missing', 'nan', 'fill', 'most frequent'],
  step_impute_knn: ['missing', 'nan', 'fill', 'nearest neighbor', 'nearest neighbour'],
  step_impute_bag: ['missing', 'nan', 'fill', 'bagged tree'],
  step_impute_linear: ['missing', 'nan', 'fill', 'interpolate', 'interpolation'],
  step_impute_roll: ['missing', 'nan', 'fill', 'rolling', 'window'],
  step_impute_locf: ['missing', 'nan', 'fill', 'forward fill', 'ffill', 'nocb', 'carry forward'],
  step_impute_mice: ['missing', 'nan', 'fill', 'multiple imputation', 'chained equations'],
  step_indicate_na: ['missing', 'nan', 'missingness', 'indicator', 'flag'],

  // --- Normalization — scaling / transform synonyms ---
  step_normalize: ['standardize', 'standardise', 'zscore', 'z-score', 'standard scaler', 'rescale'],
  step_center: ['mean center', 'demean', 'subtract mean'],
  step_scale: ['unit variance', 'divide by std', 'standard deviation'],
  step_range: ['min-max', 'minmax', 'rescale', '0-1', 'normalize range'],
  step_percentile: ['rank', 'quantile transform', 'percentile rank'],
  step_cs_rank: ['cross section', 'cross-sectional', 'within date', 'percentile rank'],
  step_log: ['logarithm', 'log transform', 'log1p'],
  step_sqrt: ['square root', 'power transform'],
  step_boxcox: ['box-cox', 'power transform', 'normality'],
  step_yeojohnson: ['yeo-johnson', 'power transform', 'normality'],
  step_best_normalize: ['auto transform', 'best transform', 'normality'],

  // --- Encoding — categorical → numeric synonyms ---
  step_dummy: ['one-hot', 'one hot', 'onehot', 'dummies', 'indicator', 'categorical'],
  step_predictors_best: ['filtro', 'best predictors', 'score', 'correlation'],
  step_predictor_best: ['filtro', 'best predictors', 'score', 'correlation'],
  step_predictors_desirability: ['filtro', 'desirability', 'blend', 'mutual information'],
  step_predictor_desirability: ['filtro', 'desirability', 'blend', 'mutual information'],
  step_predictor_retain: ['filtro', 'retain', 'expression', 'filter score', 'roc auc', 'correlation'],
  step_one_hot: ['one-hot', 'one hot', 'onehot', 'dummies', 'indicator', 'categorical'],
  step_integer: ['label encode', 'ordinal', 'factorize', 'categorical'],
  step_ordinal: ['ordinal encode', 'rank encode', 'ordered categorical'],
  step_target_encode: ['mean encoding', 'target encoding', 'likelihood encoding', 'categorical'],
  step_lencode_bayes: ['empirical bayes', 'james stein', 'likelihood encoding', 'shrinkage'],
  step_lencode_glm: ['ridge encoding', 'likelihood encoding', 'one-hot'],
  step_lencode_mixed: ['partial pooling', 'likelihood encoding', 'random intercept'],
  step_woe: ['weight of evidence', 'woe', 'binary target', 'credit scoring'],
  step_quantile_encode: ['quantile encoding', 'rank encoding'],
  step_other: ['lump', 'collapse rare', 'rare levels', 'infrequent'],
  step_discretize: ['bin', 'bucket', 'discretise', 'quantize'],
  step_cut: ['bin', 'bucket', 'discretise', 'cut points'],

  // --- Feature Engineering ---
  step_poly: ['polynomial', 'quadratic', 'cubic', 'powers'],
  step_interact: ['interaction', 'cross', 'product', 'crossed features'],
  step_bs: ['b-spline', 'basis spline'],
  step_ns: ['natural spline', 'restricted cubic spline'],
  step_spline: ['spline basis'],
  step_ratio: ['divide', 'fraction', 'proportion'],
  step_mutate: ['compute', 'derive', 'formula', 'expression'],

  // --- Dimension Reduction ---
  step_pca: ['principal component', 'dimensionality reduction', 'decompose'],
  step_ica: ['independent component', 'blind source separation', 'dimensionality reduction'],
  step_kpca: ['kernel pca', 'nonlinear pca', 'dimensionality reduction'],
  step_pca_sparse: ['sparse pca', 'l1', 'dimensionality reduction'],
  step_pls: ['partial least squares', 'supervised projection', 'dimensionality reduction'],
  step_umap: ['manifold', 'embedding', 'dimensionality reduction'],
  step_isomap: ['manifold', 'embedding', 'dimensionality reduction'],

  // --- Time Series ---
  step_lag: ['shift', 'autoregressive', 'ar', 'previous', 'past values'],
  step_lead: ['shift forward', 'future', 'forward'],
  step_diff: ['difference', 'differencing', 'change', 'delta'],
  step_pct_change: ['percent change', 'return', 'growth rate', 'pct'],
  step_cumcount_sign: ['streak', 'run length', 'consecutive', 'sign run', 'cumcount'],
  step_rolling: ['moving average', 'window', 'sliding', 'rolling window'],
  step_ewm: ['exponential moving average', 'ema', 'exponential weighted'],
  step_expanding: ['cumulative', 'running', 'expanding window'],
  step_date: ['calendar', 'datepart', 'day of week', 'month', 'year'],
  step_holiday: ['calendar', 'holidays', 'special days'],
  step_fourier: ['seasonality', 'harmonics', 'cyclic', 'periodic'],
  step_stationary: ['adf', 'kpss', 'unit root', 'stationarity'],
  step_detrend: ['remove trend', 'detrending'],
  step_deseasonalize: ['remove seasonality', 'seasonal adjustment'],

  // --- Feature Selection — common shorthand ---
  step_zv: ['zero variance', 'constant', 'remove constant'],
  step_nzv: ['near zero variance', 'low variance'],
  step_corr: ['correlation', 'multicollinearity', 'collinear'],
  step_vif: ['variance inflation', 'multicollinearity', 'collinear'],
  step_lincomb: ['linear combination', 'collinear', 'rank deficient'],
  step_select_shap: ['shapley', 'feature importance'],
  step_select_permutation: ['permutation importance', 'feature importance'],
  step_boruta: ['boruta', 'all-relevant', 'feature importance'],
  step_rfe: ['recursive feature elimination', 'backward selection'],
  step_select_lasso: ['l1', 'regularization', 'sparse'],
  step_select_two_stage: ['two stage', 'vif then lasso', 'sequential selection'],
  step_select_ridge: ['l2', 'regularization'],
  step_select_elastic_net: ['elastic net', 'l1 l2', 'regularization'],
  step_select_granger: ['granger causality', 'predictive causality'],

  // --- Causal Selection ---
  step_select_pcmci: ['causal discovery', 'causality', 'pcmci'],
  step_select_varlingam: ['causal discovery', 'causality', 'lingam'],

  // --- Outlier Handling ---
  step_outlier: ['anomaly', 'outliers', 'extreme values'],
  step_hampel: ['despike', 'spike', 'outlier', 'mad filter'],

  // --- Row Operations ---
  step_naomit: ['drop na', 'dropna', 'remove missing', 'complete cases'],
  step_rm: ['remove', 'drop column', 'delete column'],
};

/**
 * Categories that should render their steps in sub-groups in the palette.
 * Kept in sync with the categories represented in `STEP_SUBGROUPS` above; a
 * category absent here renders its steps as one flat list (its size is small
 * enough not to need facetting).
 */
export const SUBGROUPED_CATEGORIES = new Set<string>([
  'Normalization',
  'Encoding',
  'Feature Engineering',
  'Time Series',
  'Feature Selection',
  'Financial',
]);

// Flatten all steps for easy lookup. Subgroups and search keywords are stamped
// here (one place) from STEP_SUBGROUPS / STEP_KEYWORDS so the per-category arrays
// above stay untouched and a step's `subgroup` / `keywords` can never drift out
// of sync with their lookup tables.
const CATALOG_STEP_BY_NAME = new Map(CATALOG_STEPS.map((step) => [step.name, step]));

export const ALL_STEPS: StepDefinition[] = STEP_CATEGORIES.flatMap(cat =>
  cat.steps.map(step => {
    const subgroup = STEP_SUBGROUPS[step.type];
    const keywords = STEP_KEYWORDS[step.type];
    const catalog = CATALOG_STEP_BY_NAME.get(step.type);
    const stampSupervised = catalog?.supervised === true && step.supervised !== true;
    if (subgroup === undefined && keywords === undefined && !stampSupervised) return step;
    return {
      ...step,
      ...(stampSupervised ? { supervised: true } : {}),
      ...(subgroup !== undefined ? { subgroup } : {}),
      ...(keywords !== undefined ? { keywords } : {}),
    };
  })
);

// Get step by type
export function getStepDefinition(type: string): StepDefinition | undefined {
  return ALL_STEPS.find(s => s.type === type);
}

// Get steps by category
export function getStepsByCategory(category: string): StepDefinition[] {
  return ALL_STEPS.filter(s => s.category === category);
}

// Total step count
export const TOTAL_STEP_COUNT = ALL_STEPS.length;
