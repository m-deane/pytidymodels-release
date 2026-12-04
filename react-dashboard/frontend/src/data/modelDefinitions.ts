/**
 * Complete Model Definitions
 * Model catalog from py-parsnip with engines and parameters
 *
 * Names and engines come from generatedCatalog.ts (scripts/generate_catalog.py).
 * Display copy, icons, and parameter forms stay in this file and are joined by name.
 *
 * Param-name contract (ultra-review 04-H1): every param name here must be
 * accepted by the corresponding py_parsnip factory after the executor's
 * coerce_model_params() mapping (workflow_executor.py). The backend parity
 * test react-dashboard/tests/test_catalog_parity.py round-trips every entry
 * in this file against the real factory signatures — keep it green.
 */

import { CATALOG_MODELS } from './generatedCatalog';

export interface ModelParam {
  name: string;
  type: 'number' | 'integer' | 'string' | 'boolean' | 'select';
  label: string;
  default?: unknown;
  tunable?: boolean;
  tuneRange?: [number, number];
  tuneScale?: 'linear' | 'log';
  options?: { value: string; label: string }[];
  min?: number;
  max?: number;
  step?: number;
  description?: string;
  /** Engines for which this param is a no-op and should be hidden / not tuned. */
  unsupportedEngines?: string[];
}

export interface EngineDefinition {
  name: string;
  label: string;
  package: string;
  description?: string;
}

export interface ModelDefinition {
  type: string;
  name: string;
  description: string;
  category: string;
  mode: 'regression' | 'classification' | 'both' | 'censored';
  engines: EngineDefinition[];
  defaultEngine: string;
  params: ModelParam[];
  deprecated?: boolean;
  deprecationMessage?: string;
  /** If set, the recommended replacement model type (e.g. 'arima_reg'). */
  replacedBy?: string;
}

export interface ModelCategory {
  name: string;
  icon: string;
  description: string;
  models: ModelDefinition[];
}

// ============================================
// Baseline Models
// ============================================
const BASELINE_MODELS: ModelDefinition[] = [
  {
    type: 'null_model',
    name: 'Null Model',
    description: 'Baseline model predicting constant (mean/mode)',
    category: 'Baseline',
    mode: 'both',
    engines: [{ name: 'parsnip', label: 'parsnip', package: 'py-parsnip' }],
    defaultEngine: 'parsnip',
    params: [
      { name: 'strategy', type: 'select', label: 'Strategy', default: 'mean', options: [
        { value: 'mean', label: 'Mean' },
        { value: 'mode', label: 'Mode' },
      ]},
    ],
  },
  {
    type: 'naive_reg',
    name: 'Naive Model',
    description: 'Naive forecasting using lagged values',
    category: 'Baseline',
    mode: 'regression',
    engines: [{ name: 'parsnip', label: 'parsnip', package: 'py-parsnip' }],
    defaultEngine: 'parsnip',
    params: [
      { name: 'strategy', type: 'select', label: 'Strategy', default: 'naive', options: [
        { value: 'naive', label: 'Naive (last value)' },
        { value: 'seasonal_naive', label: 'Seasonal Naive' },
        { value: 'drift', label: 'Drift' },
        { value: 'window', label: 'Window Average' },
      ]},
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', min: 1, max: 365, description: 'Set to activate seasonal naive (e.g. 12=monthly, 4=quarterly)' },
      { name: 'window_size', type: 'integer', label: 'Window Size', min: 1, max: 100, description: 'Required for window strategy' },
    ],
  },
];

// ============================================
// Linear Models
// ============================================
const LINEAR_MODELS: ModelDefinition[] = [
  {
    type: 'linear_reg',
    name: 'Linear Regression',
    description: 'Ordinary least squares linear regression',
    category: 'Linear',
    mode: 'regression',
    engines: [
      { name: 'sklearn', label: 'scikit-learn', package: 'sklearn' },
      { name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' },
      { name: 'pymc', label: 'PyMC', package: 'pymc' },
      { name: 'pymc_hierarchical', label: 'PyMC Hierarchical', package: 'pymc' },
    ],
    defaultEngine: 'sklearn',
    params: [
      { name: 'penalty', type: 'number', label: 'Penalty', min: 0, max: 10, tunable: true, tuneRange: [0.001, 10.0], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library resolves a ridge alpha at fit time (≈0.1 short/monthly, →0/OLS for long daily where OLS is well-identified). Set a value to override. mixture=0 → Ridge, mixture=1 → Lasso.' },
      { name: 'mixture', type: 'number', label: 'Mixture (L1/L2)', min: 0, max: 1, tunable: true, tuneRange: [0.0, 1.0], description: 'Auto: blank → pure L2 (Ridge, mixture=0) when a penalty is auto-applied. 0 = Ridge, 1 = Lasso.' },
    ],
  },
  {
    type: 'poisson_reg',
    name: 'Poisson Regression',
    description: 'GLM with Poisson distribution for count data',
    category: 'Linear',
    mode: 'regression',
    engines: [
      { name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' },
    ],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'penalty', type: 'number', label: 'Penalty', min: 0, max: 10, tunable: true, tuneRange: [0.001, 1], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library resolves an L2 ridge strength at fit time (≈0.1 for short/monthly, →0 for long daily where MLE is well-identified). Set a value to override.' },
      { name: 'mixture', type: 'number', label: 'Mixture (L1/L2)', min: 0, max: 1, description: 'Auto: blank → pure L2 (Ridge, mixture=0) whenever a penalty is auto-applied. 0 = Ridge, 1 = Lasso.' },
    ],
  },
  {
    type: 'zero_inflated_reg',
    name: 'Zero-Inflated Count',
    description: 'Zero-inflated Poisson or negative binomial for counts with extra zeros',
    category: 'Linear',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'dist', type: 'select', label: 'Count Distribution', default: 'poisson', options: [{ value: 'poisson', label: 'Poisson' }, { value: 'negbin', label: 'Negative Binomial' }] },
      { name: 'inflation', type: 'select', label: 'Inflation Link', default: 'logit', options: [{ value: 'logit', label: 'Logit' }, { value: 'probit', label: 'Probit' }] },
    ],
  },
  {
    type: 'hurdle_reg',
    name: 'Hurdle Count',
    description: 'Hurdle count model with a separate zero process',
    category: 'Linear',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'dist', type: 'select', label: 'Positive-Count Distribution', default: 'poisson', options: [{ value: 'poisson', label: 'Poisson' }, { value: 'negbin', label: 'Negative Binomial' }] },
      { name: 'zerodist', type: 'select', label: 'Zero Process', default: 'poisson', options: [{ value: 'poisson', label: 'Poisson' }, { value: 'negbin', label: 'Negative Binomial' }] },
    ],
  },
  {
    type: 'gen_additive_mod',
    name: 'GAM',
    description: 'Generalized Additive Model',
    category: 'Linear',
    mode: 'regression',
    engines: [{ name: 'pygam', label: 'pyGAM', package: 'pygam' }, { name: 'pymc', label: 'PyMC', package: 'pymc' }],
    defaultEngine: 'pygam',
    params: [
      { name: 'adjust_deg_free', type: 'number', label: 'Degrees of Freedom', min: 1, max: 20, tunable: true, tuneRange: [1, 15], description: 'Auto (frequency/length-adaptive): blank → the library resolves n_splines per smooth term at fit time (≈5 for short/monthly, up to ~10 for long daily; floor 3). Set a value to override.' },
      { name: 'select_features', type: 'boolean', label: 'Feature Selection', description: 'Auto (length-adaptive): blank → the library enables the pyGAM lambda grid-search on short/medium series and disables it on long series. Set explicitly to override.' },
    ],
  },
  {
    type: 'glm',
    name: 'GLM',
    description: 'Generalized Linear Model with selectable distribution family and link',
    category: 'Linear',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'family', type: 'select', label: 'Distribution Family', default: 'gaussian', options: [
        { value: 'gaussian', label: 'Gaussian (Normal)' },
        { value: 'poisson', label: 'Poisson (counts)' },
        { value: 'gamma', label: 'Gamma (positive continuous)' },
        { value: 'binomial', label: 'Binomial (binary/proportion)' },
        { value: 'inverse_gaussian', label: 'Inverse Gaussian' },
        { value: 'negative_binomial', label: 'Negative Binomial (overdispersed counts)' },
        { value: 'tweedie', label: 'Tweedie' },
      ]},
      { name: 'link', type: 'select', label: 'Link Function', options: [
        { value: 'identity', label: 'Identity' },
        { value: 'log', label: 'Log' },
        { value: 'logit', label: 'Logit' },
        { value: 'inverse', label: 'Inverse' },
        { value: 'sqrt', label: 'Square Root' },
        { value: 'probit', label: 'Probit' },
        { value: 'cloglog', label: 'Complementary Log-Log' },
      ], description: 'Leave blank for the canonical link of the chosen family' },
    ],
  },
  {
    type: 'bayesian_ridge',
    name: 'Bayesian Ridge',
    description: 'Bayesian Ridge regression with automatic regularization via evidence maximization',
    category: 'Linear',
    mode: 'regression',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'alpha_1', type: 'number', label: 'Alpha 1 (noise precision shape)', default: 1e-6, min: 0, max: 1, tunable: true, tuneRange: [1e-9, 1e-3], tuneScale: 'log', description: 'Shape parameter for Gamma prior on noise precision' },
      { name: 'alpha_2', type: 'number', label: 'Alpha 2 (noise precision scale)', default: 1e-6, min: 0, max: 1, tunable: true, tuneRange: [1e-9, 1e-3], tuneScale: 'log', description: 'Inverse scale parameter for Gamma prior on noise precision' },
      { name: 'lambda_1', type: 'number', label: 'Lambda 1 (weight precision shape)', default: 1e-6, min: 0, max: 1, tunable: true, tuneRange: [1e-9, 1e-3], tuneScale: 'log', description: 'Shape parameter for Gamma prior on coefficient precision' },
      { name: 'lambda_2', type: 'number', label: 'Lambda 2 (weight precision scale)', default: 1e-6, min: 0, max: 1, tunable: true, tuneRange: [1e-9, 1e-3], tuneScale: 'log', description: 'Inverse scale parameter for Gamma prior on coefficient precision' },
    ],
  },
];

// ============================================
// Tree-Based Models
// ============================================
const TREE_MODELS: ModelDefinition[] = [
  {
    type: 'decision_tree',
    name: 'Decision Tree',
    description: 'CART decision tree',
    category: 'Tree-Based',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'tree_depth', type: 'integer', label: 'Max Depth', min: 1, max: 50, tunable: true, tuneRange: [2, 30], description: 'Auto (frequency/length-adaptive): blank → the library caps depth at fit time (≈4 short/monthly, up to ~10 for long daily). A single un-bagged tree has no averaging, so depth is the primary overfit lever. Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'Min Samples Split', min: 1, max: 100, tunable: true, tuneRange: [1, 40], description: 'Auto: blank → the library raises the split minimum at fit time (≈12–16 short/monthly, up to ~20 for long daily) so leaves summarise enough points. Set a value to override.' },
      { name: 'cost_complexity', type: 'number', label: 'Cost Complexity', min: 0, max: 1, tunable: true, tuneRange: [0.0001, 0.1], tuneScale: 'log', description: 'Auto (length-adaptive): blank → the library sets ccp_alpha pruning at fit time (≈0.005 medium, harder 0.01 short, lighter 0.001 long). Set a value to override.' },
    ],
  },
  {
    type: 'rand_forest',
    name: 'Random Forest',
    description: 'Ensemble of decision trees',
    category: 'Tree-Based',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'trees', type: 'integer', label: 'Number of Trees', min: 10, max: 2000, tunable: true, tuneRange: [50, 500], description: 'Auto: blank → the library uses 500 (more trees never overfit a forest; this only stabilises the average). Set a value to override.' },
      { name: 'mtry', type: 'integer', label: 'Features per Split', min: 0, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency-adaptive): blank → the library resolves max_features as a fraction of p at fit time (≈p/3, the R ranger convention; a touch lower on short/low-frequency). This is the single most important rand_forest fix vs sklearn’s all-features default. Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'Min Samples Split', min: 1, max: 100, tunable: true, tuneRange: [1, 40], description: 'Auto: blank → the library sets the split minimum at fit time (≈5–8; larger on short low-frequency series). Bagging already cuts variance, so leaves can stay fairly fine. Set a value to override.' },
    ],
  },
  {
    type: 'bag_tree',
    name: 'Bagged Trees',
    description: 'Bootstrap aggregated decision trees',
    category: 'Tree-Based',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'trees', type: 'integer', label: 'Number of Trees (bags)', min: 10, max: 500, tunable: true, tuneRange: [25, 200], description: 'Auto (length-adaptive): blank → the library uses 50–100 bags (the old 25 was too few for stable averaging). Not an overfit lever. Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'Min Samples Split', min: 1, max: 100, tunable: true, tuneRange: [1, 40], description: 'Auto: blank → the library sets the base-tree split minimum at fit time (≈6–8, slightly larger than a forest because there are fewer bags; up to ~10 on short low-frequency). Set a value to override.' },
      { name: 'cost_complexity', type: 'number', label: 'Cost Complexity', min: 0, max: 1, tunable: true, tuneRange: [0.0001, 0.1], tuneScale: 'log', description: 'Auto (length-adaptive): blank → the library applies a tiny ccp_alpha only on short series (≈0.001 medium, 0 long); bagging already controls variance. Set a value to override.' },
      { name: 'tree_depth', type: 'integer', label: 'Max Depth', min: 1, max: 50, tunable: true, tuneRange: [2, 30], description: 'Auto (frequency/length-adaptive): blank → the library caps the base-tree depth at fit time (≈6–8 medium; deeper than a lone tree, shallower than a forest; unlimited only on long daily). Set a value to override.' },
    ],
  },
  {
    type: 'extra_trees',
    name: 'Extra Trees',
    description: 'Extremely Randomized Trees — like Random Forest with random split thresholds',
    category: 'Tree-Based',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'trees', type: 'integer', label: 'Number of Trees', min: 10, max: 2000, tunable: true, tuneRange: [50, 500], description: 'Auto: blank → the library uses 300 (a smoother ensemble than the old 100). Not an overfit lever. Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'Min Samples Split', min: 2, max: 100, tunable: true, tuneRange: [2, 40], description: 'Auto: blank → the library sets the split minimum at fit time (≈5; larger on short low-frequency series). Random split thresholds already decorrelate trees. Set a value to override.' },
      { name: 'mtry', type: 'integer', label: 'Features per Split', min: 1, max: 100, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency-adaptive): blank → the library resolves max_features as a fraction of p at fit time (≈0.5p, lower on short low-frequency). Extra Trees decorrelate via random splits, so mtry can stay higher than a forest. Set a value to override.' },
    ],
  },
];

// ============================================
// Gradient Boosting Models
// ============================================
const BOOSTING_MODELS: ModelDefinition[] = [
  {
    type: 'boost_tree',
    name: 'Boosted Trees',
    description: 'Gradient boosted decision trees',
    category: 'Boosting',
    mode: 'both',
    engines: [
      { name: 'xgboost', label: 'XGBoost', package: 'xgboost' },
      { name: 'lightgbm', label: 'LightGBM', package: 'lightgbm' },
      { name: 'catboost', label: 'CatBoost', package: 'catboost' },
      { name: 'hist_gradient', label: 'HistGradientBoosting', package: 'sklearn' },
    ],
    defaultEngine: 'xgboost',
    params: [
      { name: 'trees', type: 'integer', label: 'Number of Trees (n_estimators)', min: 10, max: 5000, tunable: true, tuneRange: [100, 2000], description: 'Auto (frequency/length-adaptive): blank → the library resolves the round ceiling at fit time (≈400 monthly/medium, up to 1000 for long daily). Safe with early stopping (stop_iter) on. Set a value to override.' },
      { name: 'tree_depth', type: 'integer', label: 'Max Depth', min: 1, max: 20, tunable: true, tuneRange: [3, 10], description: 'Auto (frequency/length-adaptive): blank → the library caps depth at fit time (≈3 short/monthly, up to 6 for long daily). Depth is the primary capacity lever. Set a value to override.' },
      { name: 'learn_rate', type: 'number', label: 'Learning Rate', min: 0.001, max: 1, step: 0.01, tunable: true, tuneRange: [0.01, 0.3], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library lowers learn_rate at fit time (≈0.03 monthly/medium, up to 0.08 long daily) — the biggest overfit lever vs the library’s 0.3 default. Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'Min Child Weight', min: 1, max: 100, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency/length-adaptive): blank → the library raises the leaf floor at fit time (≈7 monthly/medium, up to 20 short/high-frequency, down to 5 long daily). Set a value to override.' },
      { name: 'sample_size', type: 'number', label: 'Row Subsample (bagging)', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library resolves the row subsample at fit time (≈0.8, relaxing toward 0.9–1.0 on very short/low-frequency series). Set a value to override.' },
      { name: 'mtry', type: 'number', label: 'Column Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library resolves colsample_bytree at fit time (≈0.7–0.9). Set a value to override.' },
      { name: 'loss_reduction', type: 'number', label: 'Min Loss Reduction (gamma)', min: 0, max: 10, tunable: true, tuneRange: [0, 5], unsupportedEngines: ['catboost', 'hist_gradient'], description: 'Auto (frequency/length-adaptive): blank → the library resolves the min-split-gain pruning threshold at fit time (≈0.1 monthly/medium, 0 long daily). Set a value to override. Not supported by CatBoost or HistGradientBoosting.' },
      { name: 'reg_alpha', type: 'number', label: 'L1 Regularization (alpha)', min: 0, max: 100, step: 0.1, tunable: true, tuneRange: [0, 10], tuneScale: 'log', unsupportedEngines: ['catboost', 'hist_gradient'], description: 'Auto: blank → the library leaves L1 at 0 (best discovered by tuning; a blind L1 default can zero weak-but-real signals on short series). Set a value or tune to override. Not supported by CatBoost or HistGradientBoosting.' },
      { name: 'reg_lambda', type: 'number', label: 'L2 Regularization (lambda)', min: 0, max: 100, step: 0.1, tunable: true, tuneRange: [0.1, 10], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library resolves L2 leaf-weight shrinkage at fit time (≈2 monthly/medium, 1 long daily; heavier on short/low-frequency — closes LightGBM’s no-L2-by-default gap). Set a value to override.' },
      { name: 'stop_iter', type: 'integer', label: 'Early Stopping Rounds', min: 1, max: 100, tunable: true, tuneRange: [5, 50], description: 'Auto (frequency/length-adaptive): blank → the library turns early stopping ON at fit time (≈30 monthly/medium, up to 50 long daily) on a chronological last-20% holdout — the keystone that makes a low-learn_rate / high-trees recipe overfit-safe. Set a positive value to override the patience.' },
      { name: 'quantile', type: 'number', label: 'Quantile', min: 0, max: 1, step: 0.05, description: 'For quantile regression (single quantile). E.g. 0.9 for 90th percentile.' },
      { name: 'quantiles', type: 'string', label: 'Quantiles', description: 'Comma-separated quantiles e.g. 0.1,0.5,0.9 for prediction intervals.' },
      { name: 'mode', type: 'select', label: 'Mode', options: [{ value: 'regression', label: 'Regression' }, { value: 'quantile regression', label: 'Quantile regression' }], unsupportedEngines: ['hist_gradient'], description: 'Leave blank for ordinary regression. Quantile regression fits one model per level on LightGBM, XGBoost, and CatBoost.' },
      { name: 'quantile_levels', type: 'string', label: 'Quantile levels', unsupportedEngines: ['hist_gradient'], description: 'Comma-separated levels for quantile regression mode, e.g. 0.1,0.5,0.9. Blank leaves regression mode unchanged.' },
    ],
  },
];

// ============================================
// SVM Models
// ============================================
const SVM_MODELS: ModelDefinition[] = [
  {
    type: 'svm_rbf',
    name: 'SVM (RBF)',
    description: 'Support Vector Machine with RBF kernel',
    category: 'SVM',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'cost', type: 'number', label: 'Cost (C)', min: 0.001, max: 1000, tunable: true, tuneRange: [0.1, 100], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library resolves C (inverse regularization) at fit time (≈0.3 short/monthly, up to 1.0 for medium/long daily-weekly; floor 0.1). Lower C = smoother surface. Set a value to override.' },
      { name: 'rbf_sigma', type: 'number', label: 'RBF Sigma', default: 1, min: 0.001, max: 100, tunable: true, tuneRange: [0.01, 10], tuneScale: 'log', description: 'Kernel width (gamma). Engine default is sklearn’s “scale” heuristic; regularization is controlled via Cost instead.' },
      { name: 'margin', type: 'number', label: 'Epsilon (margin)', default: 0.1, min: 0, max: 1, tunable: true, tuneRange: [0.01, 0.5] },
    ],
  },
  {
    type: 'svm_poly',
    name: 'SVM (Polynomial)',
    description: 'Support Vector Machine with polynomial kernel',
    category: 'SVM',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'cost', type: 'number', label: 'Cost (C)', min: 0.001, max: 1000, tunable: true, tuneRange: [0.1, 100], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library resolves C at fit time (≈0.3 short/monthly, up to 1.0 for medium/long daily-weekly; floor 0.1). Set a value to override.' },
      { name: 'degree', type: 'integer', label: 'Polynomial Degree', min: 1, max: 10, tunable: true, tuneRange: [2, 5], description: 'Auto (frequency/length-adaptive): blank → the library defaults to quadratic (2) almost everywhere (cubic over-fits short series), with degree 3 only for long daily/weekly. Set a value to override.' },
      { name: 'scale_factor', type: 'number', label: 'Scale Factor', default: 1, min: 0.001, max: 10, tunable: true, tuneRange: [0.1, 2], description: 'Kernel scale (gamma). Engine default is sklearn’s “scale” heuristic; capacity is controlled via Degree and Cost.' },
      { name: 'margin', type: 'number', label: 'Epsilon (margin)', default: 0.1, min: 0, max: 1, tunable: true, tuneRange: [0.01, 0.5] },
    ],
  },
  {
    type: 'svm_linear',
    name: 'SVM (Linear)',
    description: 'Support Vector Machine with linear kernel',
    category: 'SVM',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'cost', type: 'number', label: 'Cost (C)', min: 0.001, max: 1000, tunable: true, tuneRange: [0.1, 100], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library resolves C at fit time (≈0.3 short/monthly, up to 1.0 for medium/long daily-weekly; floor 0.1). Set a value to override.' },
      { name: 'margin', type: 'number', label: 'Epsilon (margin)', default: 0, min: 0, max: 1, tunable: true, tuneRange: [0.01, 0.5], description: 'LinearSVR insensitive tube. Not an overfit lever; regularization is via Cost.' },
    ],
  },
];

// ============================================
// Instance-Based Models
// ============================================
const INSTANCE_MODELS: ModelDefinition[] = [
  {
    type: 'nearest_neighbor',
    name: 'K-Nearest Neighbors',
    description: 'K-NN for regression or classification',
    category: 'Instance-Based',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'neighbors', type: 'integer', label: 'Number of Neighbors', min: 1, max: 100, tunable: true, tuneRange: [1, 30], description: 'Auto (frequency/length-adaptive): blank → the library raises k at fit time (≈7 for longer daily, floor 5; clipped to ≤ n_train/3) so each prediction averages enough points. Set a value to override.' },
      { name: 'weight_func', type: 'select', label: 'Weight Function', default: 'uniform', options: [
        { value: 'uniform', label: 'Uniform' },
        { value: 'distance', label: 'Distance' },
      ], description: 'Conservative static default: uniform (the stable medium/long choice; switch to distance for short, noisy series).' },
      { name: 'dist_power', type: 'number', label: 'Distance Power (p)', default: 2, min: 1, max: 10, description: '1=Manhattan, 2=Euclidean' },
    ],
  },
  {
    type: 'mars',
    name: 'MARS',
    description: 'Multivariate Adaptive Regression Splines. Classification fits one Earth per class.',
    category: 'Instance-Based',
    mode: 'both',
    engines: [{ name: 'pyearth', label: 'pyearth', package: 'sklearn-contrib-py-earth' }, { name: 'pymc', label: 'PyMC', package: 'pymc' }],
    defaultEngine: 'pyearth',
    params: [
      { name: 'num_terms', type: 'integer', label: 'Max Terms', min: 1, max: 100, tunable: true, tuneRange: [5, 50], description: 'Auto (frequency/length-adaptive): blank → the library caps the max basis-function count at fit time (≈10 monthly/medium, up to ~25 for long daily; floor 5–6). Set a value to override.' },
      { name: 'prod_degree', type: 'integer', label: 'Interaction Degree', min: 1, max: 3, tunable: true, tuneRange: [1, 3], description: 'Auto (frequency/length-adaptive): blank → the library keeps additive (degree 1) everywhere except long daily/weekly, where degree 2 (pairwise interactions) is supportable. Set a value to override.' },
    ],
  },
  {
    type: 'mlp',
    name: 'Neural Network (MLP)',
    description: 'Multi-Layer Perceptron',
    category: 'Instance-Based',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'hidden_units', type: 'integer', label: 'Hidden Units', min: 10, max: 1000, tunable: true, tuneRange: [32, 512], description: 'Auto (frequency/length-adaptive): blank → the library scales width to the effective sample size at fit time (≈16 short/monthly, up to ~64 for long daily) instead of sklearn’s over-parameterised 100. Set a value to override.' },
      { name: 'penalty', type: 'number', label: 'L2 Penalty (alpha)', min: 0, max: 1, tunable: true, tuneRange: [0.00001, 0.1], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library raises weight decay at fit time (≈0.01 short/monthly, down to sklearn’s 0.0003 for long daily). The primary MLP capacity control. Set a value to override.' },
      { name: 'epochs', type: 'integer', label: 'Max Iterations', min: 10, max: 1000, tunable: true, tuneRange: [100, 500], description: 'Auto: blank → the library raises the epoch cap (≈300–500) — a generous upper bound, not a fixed train length, since early stopping halts training first on medium/long series. Set a value to override.' },
      { name: 'learn_rate', type: 'number', label: 'Learning Rate', min: 0.0001, max: 1, tunable: true, tuneRange: [0.0001, 0.1], tuneScale: 'log', description: 'Auto: blank → the library keeps the adam default 0.001, halving it only on short/low-frequency series for smoother convergence. Set a value to override.' },
      { name: 'activation', type: 'select', label: 'Activation', default: 'relu', options: [
        { value: 'relu', label: 'ReLU' },
        { value: 'tanh', label: 'Tanh' },
        { value: 'logistic', label: 'Sigmoid' },
      ]},
    ],
  },
];

// ============================================
// Time Series Models
// ============================================
const TIME_SERIES_MODELS: ModelDefinition[] = [
  {
    type: 'arima_reg',
    name: 'ARIMA',
    description: 'AutoRegressive Integrated Moving Average',
    category: 'Time Series',
    mode: 'regression',
    engines: [
      { name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' },
      { name: 'auto_arima', label: 'pmdarima', package: 'pmdarima' },
      { name: 'statsforecast', label: 'statsforecast', package: 'statsforecast' },
      { name: 'pymc', label: 'PyMC', package: 'pymc' },
    ],
    defaultEngine: 'auto_arima',
    params: [
      { name: 'non_seasonal_ar', type: 'integer', label: 'AR Order (p)', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto (frequency/length-adaptive): blank → the library caps the AR order/search at fit time (≈2 monthly/medium, up to 5 for long daily). Manual engine: exact order. Auto engine: max order to search. Set a value to override.' },
      { name: 'non_seasonal_differences', type: 'integer', label: 'Differencing (d)', default: 0, min: 0, max: 3, tunable: true, tuneRange: [0, 2] },
      { name: 'non_seasonal_ma', type: 'integer', label: 'MA Order (q)', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto (frequency/length-adaptive): blank → the library caps the MA order/search at fit time (≈2 monthly/medium, up to 5 for long daily). Manual engine: exact order. Auto engine: max order to search. Set a value to override.' },
      { name: 'seasonal_ar', type: 'integer', label: 'Seasonal AR (P)', default: 0, min: 0, max: 5, tunable: true, tuneRange: [0, 2] },
      { name: 'seasonal_differences', type: 'integer', label: 'Seasonal Diff (D)', default: 0, min: 0, max: 2, tunable: true, tuneRange: [0, 1] },
      { name: 'seasonal_ma', type: 'integer', label: 'Seasonal MA (Q)', default: 0, min: 0, max: 5, tunable: true, tuneRange: [0, 2] },
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', default: 1, min: 1, max: 365, description: '1 = no seasonality' },
    ],
  },
  {
    type: 'dynamic_reg',
    name: 'Dynamic Linear Model',
    description: 'Time-varying-coefficient Bayesian regression (PyMC): the intercept and each predictor\'s coefficient drift over time instead of staying fixed',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'pymc', label: 'PyMC', package: 'pymc' }],
    defaultEngine: 'pymc',
    params: [
      { name: 'prior_coef_drift', type: 'string', label: 'Coef Drift Prior', default: 'half_cauchy(0.1)' },
      { name: 'prior_sigma', type: 'string', label: 'Obs Noise Prior', default: 'half_cauchy(2.5)' },
      { name: 'prior_level_drift', type: 'string', label: 'Level Drift Prior', description: 'Innovation SD prior for the level state when Local Linear Trend is on. Blank uses a data-scaled half-Cauchy.' },
      { name: 'prior_trend_drift', type: 'string', label: 'Trend Drift Prior', description: 'Innovation SD prior for the slope state. Blank uses a tighter data-scaled half-Cauchy.' },
      { name: 'prior_seasonal_drift', type: 'string', label: 'Seasonal Drift Prior', description: 'Innovation SD prior for the seasonal state. Blank uses a data-scaled half-Cauchy.' },
      { name: 'trend', type: 'boolean', label: 'Local Linear Trend', default: false, description: 'Add a trend state: the level gains its own drifting slope. Off = level-only random walk.' },
      { name: 'damped_trend', type: 'boolean', label: 'Damped Trend', default: false, description: 'Damp the trend so it decays instead of extrapolating linearly. Requires Local Linear Trend.' },
      { name: 'seasonal', type: 'boolean', label: 'Seasonal State', default: false, description: 'Add a time-varying seasonal state. Requires Seasonal Period.' },
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', min: 2, max: 365, description: 'Steps per seasonal cycle (12 monthly-of-year, 7 day-of-week). Required when Seasonal State is on.' },
      { name: 'draws', type: 'integer', label: 'MCMC Draws', default: 1000, min: 500, max: 10000 },
      { name: 'chains', type: 'integer', label: 'Number of Chains', default: 4, min: 1, max: 8 },
      { name: 'tune', type: 'integer', label: 'Tuning Samples', default: 1000, min: 500, max: 5000 },
      { name: 'target_accept', type: 'number', label: 'Target Accept Rate', default: 0.95, min: 0.5, max: 1.0, step: 0.05 },
    ],
  },
  {
    type: 'sarimax_reg',
    name: 'SARIMAX',
    description: 'Seasonal ARIMA with exogenous variables',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    deprecated: true,
    deprecationMessage: 'Deprecated: use arima_reg instead. arima_reg supports all SARIMAX features including seasonal components.',
    replacedBy: 'arima_reg',
    params: [
      { name: 'non_seasonal_ar', type: 'integer', label: 'AR Order (p)', default: 1, min: 0, max: 10, tunable: true, tuneRange: [0, 5] },
      { name: 'non_seasonal_differences', type: 'integer', label: 'Differencing (d)', default: 0, min: 0, max: 3, tunable: true, tuneRange: [0, 2] },
      { name: 'non_seasonal_ma', type: 'integer', label: 'MA Order (q)', default: 1, min: 0, max: 10, tunable: true, tuneRange: [0, 5] },
      { name: 'seasonal_ar', type: 'integer', label: 'Seasonal AR (P)', default: 0, min: 0, max: 5, tunable: true, tuneRange: [0, 2] },
      { name: 'seasonal_differences', type: 'integer', label: 'Seasonal Diff (D)', default: 0, min: 0, max: 2 },
      { name: 'seasonal_ma', type: 'integer', label: 'Seasonal MA (Q)', default: 0, min: 0, max: 5, tunable: true, tuneRange: [0, 2] },
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period (m)', default: 12, min: 1, max: 365 },
    ],
  },
  {
    type: 'prophet_reg',
    name: 'Prophet',
    description: 'Facebook Prophet time series model',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'prophet', label: 'Prophet', package: 'prophet' }],
    defaultEngine: 'prophet',
    params: [
      { name: 'growth', type: 'select', label: 'Growth', default: 'linear', options: [
        { value: 'linear', label: 'Linear' },
        { value: 'logistic', label: 'Logistic' },
        { value: 'flat', label: 'Flat' },
      ]},
      { name: 'cap', type: 'number', label: 'Carrying Capacity (cap)', min: 0, description: 'Upper bound written onto every row when growth is logistic. Required for logistic growth.' },
      { name: 'floor', type: 'number', label: 'Floor', min: 0, description: 'Lower bound written onto every row when growth is logistic. Optional.' },
      { name: 'n_changepoints', type: 'integer', label: 'Number of Changepoints', min: 0, max: 100, tunable: true, tuneRange: [5, 50], description: 'Auto (frequency/length-adaptive): blank → the library scales the changepoint count to history length at fit time (≈5 monthly/medium, up to 25 for long daily) so each segment is data-supported. Set a value to override.' },
      { name: 'changepoint_range', type: 'number', label: 'Changepoint Range', min: 0, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 0.95], description: 'Auto (length-adaptive): blank → the library pulls changepoints back to the first 70% on short series (0.8 for medium/long) so the trend does not chase the last volatile points. Set a value to override.' },
      { name: 'seasonality_prior_scale', type: 'number', label: 'Seasonality Prior Scale', min: 0.01, max: 100, tunable: true, tuneRange: [0.1, 50], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library tightens the seasonal-flexibility prior at fit time (≈3 monthly/medium, up to 10 for long daily; floor 1) where few cycles are observed. Set a value to override.' },
      { name: 'changepoint_prior_scale', type: 'number', label: 'Changepoint Prior Scale', min: 0.001, max: 0.5, tunable: true, tuneRange: [0.001, 0.5], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library shrinks the trend-flexibility prior at fit time (≈0.02 monthly/medium, up to Prophet’s 0.05 for long daily) — the dominant overfit knob for Prophet. Set a value to override.' },
      { name: 'seasonality_mode', type: 'select', label: 'Seasonality Mode', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ]},
    ],
  },
  {
    type: 'exp_smoothing',
    name: 'Exponential Smoothing (ETS)',
    description: 'Error-Trend-Seasonality models',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }, { name: 'pymc', label: 'PyMC', package: 'pymc' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'error', type: 'select', label: 'Error Type', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ]},
      { name: 'trend', type: 'select', label: 'Trend Type', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
        { value: 'none', label: 'None' },
      ]},
      { name: 'season', type: 'select', label: 'Seasonal Type', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
        { value: 'none', label: 'None' },
      ]},
      { name: 'damping', type: 'boolean', label: 'Damped Trend', description: 'Auto (length-adaptive): leave unset → the library damps the trend on short/medium series (the safer default against explosive extrapolation) and leaves it undamped on long series. Toggle to override. Only applies when a trend is set.' },
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', default: 12, min: 2, max: 365 },
      // 04-H1: smooth_level / smooth_trend / smooth_seasonal removed — the
      // exp_smoothing factory rejects them (TypeError) and the statsmodels
      // engine never reads them.
    ],
  },
  {
    type: 'seasonal_reg',
    name: 'Seasonal Decomposition',
    description: 'STL decomposition-based forecasting',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'seasonal_period_1', type: 'integer', label: 'Seasonal Period 1', min: 2, max: 365, description: 'Primary seasonal period (required)' },
      { name: 'seasonal_period_2', type: 'integer', label: 'Seasonal Period 2', min: 2, max: 365, description: 'Secondary seasonal period (optional)' },
      { name: 'seasonal_period_3', type: 'integer', label: 'Seasonal Period 3', min: 2, max: 365, description: 'Tertiary seasonal period (optional)' },
    ],
  },
  {
    type: 'varmax_reg',
    name: 'VARMAX',
    description: 'Vector ARMA with exogenous variables (multivariate)',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'non_seasonal_ar', type: 'integer', label: 'AR Order (p)', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto (frequency/length-adaptive): blank → the library keeps the conservative p=1 (VAR params grow as k² per lag), allowing p=2 only for long daily multivariate series. Set a value to override.' },
      { name: 'non_seasonal_ma', type: 'integer', label: 'MA Order (q)', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto: blank → the library keeps q=0 (pure VAR); VARMA MA terms are weakly identified and add k² params each. Set a value to override.' },
      { name: 'trend', type: 'select', label: 'Trend', default: 'c', options: [
        { value: 'c', label: 'Constant' },
        { value: 'ct', label: 'Constant + Trend' },
        { value: 'ctt', label: 'Constant + Trend + Trend^2' },
        { value: 'n', label: 'None' },
      ]},
    ],
  },
  {
    type: 'neural_prophet_reg',
    name: 'Neural Prophet',
    description: 'AR-Net deep learning time series forecasting',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'neuralprophet', label: 'NeuralProphet', package: 'neuralprophet' }],
    defaultEngine: 'neuralprophet',
    params: [
      { name: 'growth', type: 'select', label: 'Growth', default: 'linear', options: [
        { value: 'linear', label: 'Linear' },
        { value: 'discontinuous', label: 'Discontinuous' },
        { value: 'off', label: 'Off' },
      ]},
      { name: 'n_changepoints', type: 'integer', label: 'Number of Changepoints', min: 0, max: 100, tunable: true, tuneRange: [0, 50], description: 'Auto (frequency/length-adaptive): blank → the library scales the changepoint count down on short/low-frequency histories at fit time (≈6 monthly/medium, up to 15 for long daily). Set a value to override.' },
      { name: 'changepoints_range', type: 'number', label: 'Changepoint Range', default: 0.8, min: 0, max: 1, tunable: true, tuneRange: [0.5, 0.95] },
      { name: 'seasonality_mode', type: 'select', label: 'Seasonality Mode', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ]},
      { name: 'epochs', type: 'integer', label: 'Epochs', min: 10, max: 1000, tunable: true, tuneRange: [50, 500], description: 'Auto (frequency/length-adaptive): blank → the library trims SGD passes on small-n / low-frequency series (≈60 monthly/medium, up to 100 for long daily) as implicit regularization. Set a value to override.' },
      { name: 'learning_rate', type: 'number', label: 'Learning Rate', min: 0.0001, max: 1, tunable: true, tuneRange: [0.001, 0.5], tuneScale: 'log', description: 'Auto: blank → NeuralProphet’s built-in LR range-finder picks a data-appropriate rate (more robust than a fixed value). Set a value to override.' },
      { name: 'n_lags', type: 'integer', label: 'Number of Lags', default: 0, min: 0, max: 365, tunable: true, tuneRange: [0, 60], description: 'AR-Net is OFF by default (0). Enabling autoregression adds a neural sub-model that overfits short series and changes forecasting semantics — opt in explicitly.' },
    ],
  },
  {
    type: 'tbats_reg',
    name: 'TBATS',
    description: 'Trigonometric seasonality, Box-Cox, ARMA errors, Trend, Seasonal',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsforecast', label: 'statsforecast', package: 'statsforecast' }],
    defaultEngine: 'statsforecast',
    params: [
      // 04-H1: factory param is seasonal_period (singular); the executor also
      // routes it to the statsforecast engine's seasonal_periods spec arg.
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', default: 12, min: 1, max: 365 },
      { name: 'use_box_cox', type: 'boolean', label: 'Use Box-Cox Transform', default: true },
      { name: 'use_trend', type: 'boolean', label: 'Use Trend', default: true },
      { name: 'use_arma_errors', type: 'boolean', label: 'Use ARMA Errors', default: true },
    ],
  },
  {
    type: 'adam_reg',
    name: 'ADAM',
    description: 'Joint ETS + ARIMA + regression state-space model with a selectable error distribution',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'smooth', label: 'smooth', package: 'smooth' }],
    defaultEngine: 'smooth',
    params: [
      // error/trend/season/distribution ARE adam_reg() factory kwargs.
      // 'auto' maps to ADAM's "Z" (select by information criterion).
      // ADAM has no "none" error component, so it is not offered.
      { name: 'error', type: 'select', label: 'Error Component', default: 'auto', options: [
        { value: 'auto', label: 'Auto (select by IC)' },
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ], description: 'ETS error component' },
      { name: 'trend', type: 'select', label: 'Trend Component', default: 'auto', options: [
        { value: 'auto', label: 'Auto (select by IC)' },
        { value: 'none', label: 'None' },
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
        { value: 'damped_additive', label: 'Damped Additive' },
        { value: 'damped_multiplicative', label: 'Damped Multiplicative' },
        { value: 'damped', label: 'Damped (type selected)' },
      ], description: 'ETS trend component' },
      { name: 'season', type: 'select', label: 'Seasonal Component', default: 'auto', options: [
        { value: 'auto', label: 'Auto (select by IC)' },
        { value: 'none', label: 'None' },
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ], description: 'ETS seasonal component' },
      { name: 'distribution', type: 'select', label: 'Error Distribution', default: 'default', options: [
        { value: 'default', label: 'Default (from error type)' },
        { value: 'normal', label: 'Normal' },
        { value: 'laplace', label: 'Laplace' },
        { value: 's', label: 'S' },
        { value: 'gnorm', label: 'Generalised Normal' },
        { value: 'lognormal', label: 'Log-Normal' },
        { value: 'inverse_gaussian', label: 'Inverse Gaussian' },
        { value: 'gamma', label: 'Gamma' },
      ], description: 'Distribution the likelihood is maximised under — also determines the prediction intervals. Heavy-tailed (Laplace/S) for outlier-prone series; positive-support (Gamma/Log-Normal/Inverse Gaussian) for strictly positive data.' },
      // The ARIMA component estimated JOINTLY with the ETS states. The factory
      // takes one `orders` dict, so the executor folds these three ints into
      // { ar, i, ma } (catalog_params.py). Names mirror arima_reg's.
      { name: 'non_seasonal_ar', type: 'integer', label: 'ARIMA AR Order (p)', default: 0, min: 0, max: 5, tunable: true, tuneRange: [0, 3], description: 'Fitted jointly with the ETS states; p=d=q=0 means no ARIMA component' },
      { name: 'non_seasonal_differences', type: 'integer', label: 'ARIMA Differencing (d)', default: 0, min: 0, max: 2, tunable: true, tuneRange: [0, 2] },
      { name: 'non_seasonal_ma', type: 'integer', label: 'ARIMA MA Order (q)', default: 0, min: 0, max: 5, tunable: true, tuneRange: [0, 3] },
      // seasonal_period / ic are ENGINE-only args (read from spec.args by the
      // smooth engine) — routed via ENGINE_EXTRA_ARGS, not factory kwargs.
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', min: 1, max: 365, description: 'ADAM lags; blank = inferred from the date column frequency' },
      { name: 'ic', type: 'select', label: 'Information Criterion', default: 'AICc', options: [
        { value: 'AIC', label: 'AIC' },
        { value: 'AICc', label: 'AICc' },
        { value: 'BIC', label: 'BIC' },
        { value: 'BICc', label: 'BICc' },
      ], description: 'Criterion used for component selection' },
    ],
  },
  {
    type: 'theta_reg',
    name: 'Theta Method',
    description: 'Theta method for time series forecasting',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsforecast', label: 'statsforecast', package: 'statsforecast' }],
    defaultEngine: 'statsforecast',
    params: [
      // 04-H1: `theta` removed — the theta_reg factory/engine has no theta
      // knob (it raised TypeError when set).
      { name: 'decomposition_type', type: 'select', label: 'Decomposition', default: 'multiplicative', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ]},
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', default: 1, min: 1, max: 365 },
    ],
  },
  {
    type: 'croston_reg',
    name: 'Croston Method',
    description: 'Croston method for intermittent demand forecasting',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsforecast', label: 'statsforecast', package: 'statsforecast' }],
    defaultEngine: 'statsforecast',
    params: [
      { name: 'method', type: 'select', label: 'Method', default: 'classic', options: [
        { value: 'classic', label: 'Classic' },
        { value: 'optimized', label: 'Optimized' },
        { value: 'sba', label: 'SBA (Syntetos-Boylan)' },
        { value: 'tsb', label: 'TSB (Teunter-Syntetos-Babai)' },
      ]},
      { name: 'alpha', type: 'number', label: 'Alpha', min: 0.01, max: 1, step: 0.01, description: 'SES smoothing in (0, 1]. For classic/sba/tsb. Ignored by optimized, which fits its own alphas.' },
    ],
  },
  {
    type: 'stl_reg',
    name: 'STL Decomposition',
    description: 'Seasonal-Trend decomposition using LOESS with ARIMA residual model',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', default: 12, min: 2, max: 365, description: 'e.g. 12=monthly, 4=quarterly, 7=daily-weekly' },
      { name: 'trend_deg', type: 'integer', label: 'Trend Degree', default: 1, min: 0, max: 1, step: 1, description: '0=constant, 1=linear' },
      { name: 'seasonal_deg', type: 'integer', label: 'Seasonal Degree', default: 1, min: 0, max: 1, step: 1, description: '0=constant, 1=linear' },
      { name: 'robust', type: 'boolean', label: 'Robust Fitting', default: false, description: 'Down-weight outliers using robust LOESS (slower)' },
    ],
  },
  {
    type: 'auto_ces',
    name: 'Auto CES',
    description: 'Complex Exponential Smoothing with automatic model selection',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsforecast', label: 'statsforecast', package: 'statsforecast' }],
    defaultEngine: 'statsforecast',
    params: [
      { name: 'season_length', type: 'integer', label: 'Seasonal Period', min: 1, max: 365, description: 'Leave blank for no seasonality (e.g. 12=monthly, 7=daily-weekly)' },
      { name: 'model', type: 'select', label: 'CES Model Type', default: 'Z', options: [
        { value: 'Z', label: 'Auto-select (Z)' },
        { value: 'N', label: 'Simple / No Seasonality (N)' },
        { value: 'S', label: 'Seasonal (S)' },
        { value: 'P', label: 'Polynomial Trend (P)' },
        { value: 'F', label: 'Full (F)' },
      ]},
    ],
  },
  {
    type: 'auto_theta',
    name: 'Auto Theta',
    description: 'Theta method with automatic theta selection',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsforecast', label: 'statsforecast', package: 'statsforecast' }],
    defaultEngine: 'statsforecast',
    params: [
      { name: 'season_length', type: 'integer', label: 'Seasonal Period', min: 1, max: 365, description: 'Leave blank for no seasonality (e.g. 12=monthly, 7=daily-weekly)' },
      { name: 'decomposition_type', type: 'select', label: 'Decomposition', default: 'multiplicative', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ]},
    ],
  },
  {
    type: 'garch_reg',
    name: 'GARCH',
    description: 'Conditional-variance (volatility) forecast: GARCH, GJR, EGARCH, APARCH, FIGARCH or HARCH. Formula predictors enter the mean equation and need future values. Requires the optional arch extra.',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'arch', label: 'arch', package: 'arch' }, { name: 'pymc', label: 'PyMC', package: 'pymc' }],
    defaultEngine: 'arch',
    params: [
      { name: 'p', type: 'integer', label: 'ARCH Order (p)', default: 1, min: 1, max: 5 },
      { name: 'q', type: 'integer', label: 'GARCH Order (q)', default: 1, min: 0, max: 5 },
      { name: 'o', type: 'integer', label: 'Asymmetry Order (o)', default: 0, min: 0, max: 2, description: '1 gives GJR-GARCH' },
      { name: 'mean', type: 'select', label: 'Mean Model', default: 'constant', options: [
        { value: 'constant', label: 'Constant' },
        { value: 'zero', label: 'Zero' },
        { value: 'ar', label: 'Autoregressive' },
      ]},
      { name: 'ar_lags', type: 'integer', label: 'AR Lags', default: 1, min: 1, max: 10, description: 'Used when the mean model is autoregressive' },
      { name: 'vol', type: 'select', label: 'Variance Model', default: 'garch', description: 'FIGARCH needs p, q <= 1 and o = 0; HARCH uses lags 1..p', options: [
        { value: 'garch', label: 'GARCH' },
        { value: 'gjr', label: 'GJR-GARCH' },
        { value: 'egarch', label: 'EGARCH' },
        { value: 'aparch', label: 'APARCH' },
        { value: 'figarch', label: 'FIGARCH' },
        { value: 'harch', label: 'HARCH' },
      ]},
      { name: 'distribution', type: 'select', label: 'Error Distribution', default: 'normal', options: [
        { value: 'normal', label: 'Normal' },
        { value: 't', label: 'Student-t' },
        { value: 'skewt', label: 'Skewed Student-t' },
        { value: 'ged', label: 'Generalised Error (GED)' },
      ]},
      { name: 'return_type', type: 'select', label: 'Return Transform', default: 'none', options: [
        { value: 'none', label: 'Already a return' },
        { value: 'log_return', label: 'Log return (positive prices)' },
        { value: 'diff', label: 'Price difference' },
      ]},
    ],
  },
  {
    type: 'markov_switch_reg',
    name: 'Markov Switching',
    description: 'Hamilton regime-switching regression. Order 0 is Markov regression; a positive order is a Markov autoregression.',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'k_regimes', type: 'integer', label: 'Regimes', default: 2, min: 2, max: 5 },
      { name: 'order', type: 'integer', label: 'AR Order', default: 0, min: 0, max: 5 },
      { name: 'switching_variance', type: 'boolean', label: 'Switching Variance', default: true },
      { name: 'switching_exog', type: 'boolean', label: 'Switching Slopes', default: true },
      { name: 'search_reps', type: 'integer', label: 'Random Starts', default: 10, min: 1, max: 50 },
    ],
  },
  {
    type: 'unobs_comp_reg',
    name: 'Unobserved Components',
    description: 'Structural time-series model: stochastic level and trend, optional season and AR.',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'level', type: 'select', label: 'Level Specification', default: 'local level', options: [
        { value: 'local level', label: 'Local level' },
        { value: 'local linear trend', label: 'Local linear trend' },
        { value: 'smooth trend', label: 'Smooth trend' },
        { value: 'random walk', label: 'Random walk' },
        { value: 'random walk with drift', label: 'Random walk with drift' },
        { value: 'deterministic trend', label: 'Deterministic trend' },
        { value: 'irregular', label: 'Irregular' },
      ]},
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', min: 2, max: 365, description: 'Blank means no seasonal component' },
      { name: 'stochastic_seasonal', type: 'boolean', label: 'Stochastic Seasonal', default: true },
      { name: 'autoregressive', type: 'integer', label: 'AR Order', min: 1, max: 5, description: 'Blank means no AR errors' },
    ],
  },
  {
    type: 'neural_forecast_reg',
    name: 'N-HiTS',
    description: 'Window-to-window neural forecaster. Requires the neural extra (torch) and is not installed on the default Space image.',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'nhits', label: 'N-HiTS', package: 'neuralforecast' }],
    defaultEngine: 'nhits',
    params: [
      { name: 'horizon', type: 'integer', label: 'Horizon', default: 12, min: 1, max: 365, description: 'Structural forecast length the network is built for' },
      { name: 'input_size', type: 'integer', label: 'Lookback', min: 1, max: 1024, description: 'Blank uses 3 times the horizon' },
      { name: 'max_steps', type: 'integer', label: 'Training Steps', default: 200, min: 1, max: 5000 },
      { name: 'learn_rate', type: 'number', label: 'Learning Rate', default: 0.001, min: 0.00001, max: 1, step: 0.0001 },
      { name: 'scaler_type', type: 'select', label: 'Scaler', default: 'standard', options: [
        { value: 'standard', label: 'Standard' },
        { value: 'robust', label: 'Robust' },
        { value: 'minmax', label: 'Min-max' },
        { value: 'identity', label: 'Identity' },
        { value: 'revin', label: 'RevIN' },
        { value: 'boxcox', label: 'Box-Cox' },
      ]},
      { name: 'random_seed', type: 'integer', label: 'Random Seed', default: 1, min: 0, max: 99999 },
    ],
  },
];

// ============================================
// Hybrid Models
// ============================================
const HYBRID_MODELS: ModelDefinition[] = [
  {
    type: 'arima_boost',
    name: 'ARIMA + XGBoost',
    description: 'ARIMA residuals boosted with XGBoost',
    category: 'Hybrid',
    mode: 'regression',
    engines: [
      { name: 'hybrid_arima_xgboost', label: 'Manual ARIMA+XGB', package: 'py-parsnip' },
      { name: 'hybrid_auto_arima_xgboost', label: 'Auto ARIMA+XGB (Recommended)', package: 'py-parsnip' },
      { name: 'hybrid_arima_lightgbm', label: 'Manual ARIMA+LightGBM', package: 'lightgbm' },
      { name: 'hybrid_auto_arima_lightgbm', label: 'Auto ARIMA+LightGBM', package: 'lightgbm' },
      { name: 'hybrid_arima_catboost', label: 'Manual ARIMA+CatBoost', package: 'catboost' },
      { name: 'hybrid_auto_arima_catboost', label: 'Auto ARIMA+CatBoost', package: 'catboost' },
    ],
    defaultEngine: 'hybrid_auto_arima_xgboost',
    params: [
      { name: 'non_seasonal_ar', type: 'integer', label: 'AR Order (p) / Max AR', default: 1, min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Manual engine: exact AR order. Auto engine: max AR order to search.' },
      { name: 'non_seasonal_differences', type: 'integer', label: 'Differencing (d) / Max d', default: 0, min: 0, max: 3, tunable: true, tuneRange: [0, 2], description: 'Manual engine: exact differencing. Auto engine: max differencing to search.' },
      { name: 'non_seasonal_ma', type: 'integer', label: 'MA Order (q) / Max MA', default: 1, min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Manual engine: exact MA order. Auto engine: max MA order to search.' },
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', min: 1, max: 365, description: 'e.g. 12 for monthly, 7 for daily. Required for seasonal models.' },
      { name: 'seasonal_ar', type: 'integer', label: 'Seasonal AR (P) / Max P', default: 0, min: 0, max: 5, tunable: true, tuneRange: [0, 2], description: 'Manual engine: exact seasonal AR. Auto engine: max seasonal AR to search.' },
      { name: 'seasonal_differences', type: 'integer', label: 'Seasonal Diff (D) / Max D', default: 0, min: 0, max: 2, tunable: true, tuneRange: [0, 1], description: 'Manual engine: exact seasonal diff. Auto engine: max seasonal diff to search.' },
      { name: 'seasonal_ma', type: 'integer', label: 'Seasonal MA (Q) / Max Q', default: 0, min: 0, max: 5, tunable: true, tuneRange: [0, 2], description: 'Manual engine: exact seasonal MA. Auto engine: max seasonal MA to search.' },
      { name: 'trees', type: 'integer', label: 'XGB Trees', min: 10, max: 2000, tunable: true, tuneRange: [100, 1000], description: 'Auto (frequency/length-adaptive): blank → the library caps the round ceiling on the short residual series at fit time (≈300 monthly/medium, up to ~800 for long daily). Safe with early stopping on. Set a value to override.' },
      { name: 'tree_depth', type: 'integer', label: 'XGB Tree Depth', min: 1, max: 20, tunable: true, tuneRange: [3, 10], description: 'Auto (frequency/length-adaptive): blank → the library uses shallow stumps on the residual series at fit time (≈2 short/monthly, up to ~4 long daily). Depth on a hybrid residual series is the textbook overfit driver. Set a value to override.' },
      { name: 'learn_rate', type: 'number', label: 'XGB Learning Rate', min: 0.01, max: 1, step: 0.01, tunable: true, tuneRange: [0.01, 0.3], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library lowers learn_rate at fit time (≈0.04 monthly/medium, up to 0.08 long daily). Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'XGB Min Child Weight', min: 1, max: 100, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency/length-adaptive): blank → the library raises the leaf floor at fit time (≈6 monthly/medium, up to 10 short, down to 3 long daily) so a leaf cannot fit a single residual point. Set a value to override.' },
      { name: 'sample_size', type: 'number', label: 'XGB Row Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library resolves the row subsample at fit time (≈0.8–0.85, relaxing toward 1.0 on very short residual series). Set a value to override.' },
      { name: 'mtry', type: 'number', label: 'XGB Column Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library keeps colsample near-full on scarce stage-2 predictors (≈0.8–0.9). Set a value to override.' },
      { name: 'loss_reduction', type: 'number', label: 'XGB Min Loss Reduction', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto (frequency/length-adaptive): blank → the library resolves a small min-split-gain on short series at fit time (≈0.3 monthly/medium, 0 long daily). Set a value to override. CatBoost has no equivalent and ignores it.', unsupportedEngines: ['hybrid_arima_catboost', 'hybrid_auto_arima_catboost'] },
      // 04-H1: stop_iter is honored by the Auto ARIMA engines only (routed via
      // set_args by the executor); the manual engines ignore it.
      { name: 'stop_iter', type: 'integer', label: 'XGB Early Stopping', min: 1, max: 100, tunable: true, tuneRange: [5, 50], description: 'Auto (frequency/length-adaptive): blank → the library turns early stopping ON at fit time (≈25 monthly/medium, up to 50 long daily) — the highest-leverage fix. Auto ARIMA engines only. Set a positive value to override the patience.', unsupportedEngines: ['hybrid_arima_xgboost', 'hybrid_arima_lightgbm', 'hybrid_arima_catboost'] },
    ],
  },
  {
    type: 'prophet_boost',
    name: 'Prophet + XGBoost',
    description: 'Prophet residuals boosted with XGBoost',
    category: 'Hybrid',
    mode: 'regression',
    engines: [
      { name: 'hybrid_prophet_xgboost', label: 'Hybrid Prophet+XGB', package: 'py-parsnip' },
      { name: 'hybrid_prophet_lightgbm', label: 'Hybrid Prophet+LightGBM', package: 'lightgbm' },
      { name: 'hybrid_prophet_catboost', label: 'Hybrid Prophet+CatBoost', package: 'catboost' },
    ],
    defaultEngine: 'hybrid_prophet_xgboost',
    params: [
      { name: 'growth', type: 'select', label: 'Prophet Growth', default: 'linear', options: [
        { value: 'linear', label: 'Linear' },
        { value: 'logistic', label: 'Logistic' },
      ]},
      { name: 'n_changepoints', type: 'integer', label: 'Changepoints', min: 0, max: 100, tunable: true, tuneRange: [5, 50], description: 'Auto (frequency/length-adaptive): blank → the library scales the changepoint count to history length at fit time (≈8 monthly/medium, up to 25 for long daily; rule ~n_obs/10). Set a value to override.' },
      { name: 'changepoint_range', type: 'number', label: 'Changepoint Range', min: 0, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 0.95], description: 'Auto (length-adaptive): blank → the library pulls changepoints back to the first 70% on short series (0.8 for medium/long) so the trend does not chase the last volatile points. Set a value to override.' },
      { name: 'seasonality_prior_scale', type: 'number', label: 'Seasonality Prior Scale', min: 0.01, max: 100, tunable: true, tuneRange: [0.1, 50], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library tightens the seasonal-flexibility prior at fit time (≈3 monthly/medium, up to 10 for long daily) where few cycles exist. Set a value to override.' },
      { name: 'changepoint_prior_scale', type: 'number', label: 'Changepoint Prior Scale', min: 0.001, max: 0.5, tunable: true, tuneRange: [0.001, 0.5], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library shrinks the Prophet trend-flexibility prior at fit time (≈0.01 monthly/medium, up to 0.05 long daily) — the dominant overfit knob for the base model. Set a value to override.' },
      { name: 'trees', type: 'integer', label: 'XGB Trees', min: 10, max: 2000, tunable: true, tuneRange: [100, 1000], description: 'Auto (frequency/length-adaptive): blank → the library caps the round ceiling on the residual series at fit time (≈300 monthly/medium, up to ~800 long daily). Set a value to override.' },
      { name: 'tree_depth', type: 'integer', label: 'XGB Tree Depth', min: 1, max: 20, tunable: true, tuneRange: [3, 10], description: 'Auto (frequency/length-adaptive): blank → the library uses shallow stumps on the residual series at fit time (≈2 short/monthly, up to ~4 long daily). Set a value to override.' },
      { name: 'learn_rate', type: 'number', label: 'XGB Learning Rate', min: 0.01, max: 1, step: 0.01, tunable: true, tuneRange: [0.01, 0.3], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library lowers learn_rate at fit time (≈0.04 monthly/medium, up to 0.08 long daily). Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'XGB Min Child Weight', min: 1, max: 100, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency/length-adaptive): blank → the library raises the leaf floor at fit time (≈6 monthly/medium, up to 10 short, down to 3 long daily). Set a value to override.' },
      { name: 'sample_size', type: 'number', label: 'XGB Row Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library resolves the row subsample at fit time (≈0.8–0.85, relaxing toward 1.0 on very short residual series). Set a value to override.' },
      { name: 'mtry', type: 'number', label: 'XGB Column Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library keeps colsample near-full on scarce stage-2 predictors (≈0.8–0.9). Set a value to override.' },
      { name: 'loss_reduction', type: 'number', label: 'XGB Min Loss Reduction', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto (frequency/length-adaptive): blank → the library resolves a small min-split-gain on short series at fit time (≈0.3 monthly/medium, 0 long daily). Set a value to override. CatBoost has no equivalent and ignores it.', unsupportedEngines: ['hybrid_prophet_catboost'] },
      // 04-H1: stop_iter removed — neither the prophet_boost factory nor the
      // hybrid_prophet_xgboost engine supports early stopping.
    ],
  },
  {
    type: 'hybrid_model',
    name: 'Custom Hybrid',
    description: 'Combine any two models (residual/weighted/split)',
    category: 'Hybrid',
    mode: 'regression',
    engines: [{ name: 'generic_hybrid', label: 'Generic Hybrid', package: 'py-parsnip' }],
    defaultEngine: 'generic_hybrid',
    params: [
      { name: 'model1', type: 'string', label: 'Model 1 Type', description: 'Type name of first model (e.g. prophet_reg)' },
      { name: 'model2', type: 'string', label: 'Model 2 Type', description: 'Type name of second model (e.g. boost_tree)' },
      { name: 'strategy', type: 'select', label: 'Combination Strategy', default: 'residual', options: [
        { value: 'residual', label: 'Residual Stacking' },
        { value: 'weighted', label: 'Weighted Average' },
        { value: 'split', label: 'Train/Test Split' },
      ]},
      { name: 'weight1', type: 'number', label: 'Model 1 Weight', default: 0.5, min: 0, max: 1, step: 0.05, description: 'Weight for model 1 (weighted strategy)' },
      { name: 'weight2', type: 'number', label: 'Model 2 Weight', default: 0.5, min: 0, max: 1, step: 0.05, description: 'Weight for model 2 (weighted strategy)' },
      { name: 'split_point', type: 'number', label: 'Split Point', description: 'Row index for train/test split (split strategy)' },
      { name: 'blend_predictions', type: 'boolean', label: 'Blend Predictions', default: true },
    ],
  },
  {
    type: 'lm_boost',
    name: 'LM Boost',
    description: 'Linear Regression + Gradient Boosting hybrid — linear model captures linear patterns, boosting captures non-linear residuals',
    category: 'Hybrid',
    mode: 'regression',
    engines: [
      { name: 'hybrid_lm_xgboost', label: 'XGBoost', package: 'xgboost' },
      { name: 'hybrid_lm_lightgbm', label: 'LightGBM', package: 'lightgbm' },
      { name: 'hybrid_lm_catboost', label: 'CatBoost', package: 'catboost' },
    ],
    defaultEngine: 'hybrid_lm_xgboost',
    params: [
      { name: 'penalty', type: 'number', label: 'Regularization Penalty', min: 0, max: 10, step: 0.1, tunable: true, tuneRange: [0.001, 10], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library applies a small ridge-leaning penalty to the linear base at fit time (≈0.5 monthly/medium, fading to ≈0.01 long daily) so volatile residuals are not handed to the boosting stage. Set a value to override; 0=OLS.' },
      { name: 'mixture', type: 'number', label: 'L1/L2 Mix', min: 0, max: 1, step: 0.1, tunable: true, tuneRange: [0, 1], description: 'Auto: blank → pure L2 (Ridge, mixture=0) — shrinks rather than zeroes coefficients, the safer default. 0=Ridge, 1=Lasso, between=ElasticNet. Set a value to override.' },
      { name: 'intercept', type: 'boolean', label: 'Fit Intercept', default: true },
      { name: 'trees', type: 'integer', label: 'Boosting Trees', min: 1, max: 2000, tunable: true, tuneRange: [50, 500], description: 'Auto (frequency/length-adaptive): blank → the library caps the round ceiling on the residual series at fit time. Safe with early stopping on. Set a value to override.' },
      { name: 'tree_depth', type: 'integer', label: 'Max Tree Depth', min: 1, max: 20, tunable: true, tuneRange: [2, 10], description: 'Auto (frequency/length-adaptive): blank → the library uses shallow stumps on the residual series at fit time (≈2 short/monthly, up to ~4 long daily). Set a value to override.' },
      { name: 'learn_rate', type: 'number', label: 'Learning Rate', min: 0.001, max: 1.0, step: 0.01, tunable: true, tuneRange: [0.001, 0.3], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library lowers learn_rate at fit time (≈0.04 monthly/medium, up to 0.08 long daily). Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'Min Child Weight', min: 1, max: 100, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency/length-adaptive): blank → the library raises the leaf floor at fit time (≈6 monthly/medium, up to 10 short, down to 3 long daily). Set a value to override.' },
      { name: 'sample_size', type: 'number', label: 'Subsample Ratio', min: 0.1, max: 1.0, step: 0.05, tunable: true, tuneRange: [0.5, 1.0], description: 'Auto (frequency/length-adaptive): blank → the library resolves the row subsample at fit time (≈0.8–0.85, relaxing toward 1.0 on very short series). Set a value to override.' },
      { name: 'mtry', type: 'number', label: 'Feature Sample Ratio', min: 0.1, max: 1.0, step: 0.05, tunable: true, tuneRange: [0.3, 1.0], description: 'Auto (frequency/length-adaptive): blank → the library keeps colsample near-full on scarce stage-2 predictors (≈0.8–0.9). Set a value to override.' },
      { name: 'loss_reduction', type: 'number', label: 'XGB Min Loss Reduction', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto (frequency/length-adaptive): blank → the library resolves a small min-split-gain on short series at fit time (≈0.3 monthly/medium, 0 long daily). Set a value to override.' },
      { name: 'stop_iter', type: 'integer', label: 'Early Stopping Rounds', min: 1, max: 100, tunable: true, tuneRange: [5, 50], description: 'Auto (frequency/length-adaptive): blank → the library turns early stopping ON at fit time (≈25 monthly/medium, up to 50 long daily). Set a positive value to override the patience.' },
    ],
  },
  {
    type: 'ets_boost',
    name: 'ETS + XGBoost',
    description: 'Exponential Smoothing residuals boosted with XGBoost',
    category: 'Hybrid',
    mode: 'regression',
    engines: [{ name: 'hybrid_ets_xgboost', label: 'Hybrid ETS+XGB', package: 'py-parsnip' }],
    defaultEngine: 'hybrid_ets_xgboost',
    params: [
      { name: 'error', type: 'select', label: 'Error Type', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
      ]},
      { name: 'trend', type: 'select', label: 'Trend Type', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
        { value: 'none', label: 'None' },
      ]},
      { name: 'season', type: 'select', label: 'Seasonal Type', default: 'additive', options: [
        { value: 'additive', label: 'Additive' },
        { value: 'multiplicative', label: 'Multiplicative' },
        { value: 'none', label: 'None' },
      ]},
      { name: 'damping', type: 'boolean', label: 'Damped Trend', default: false },
      // 04-H1: the hybrid_ets_xgboost engine reads `season_period` (no "al")
      // from spec.args; the executor routes it via set_args.
      { name: 'season_period', type: 'integer', label: 'Seasonal Period', default: 12, min: 2, max: 365 },
      { name: 'smooth_level', type: 'number', label: 'Alpha (Level)', min: 0.01, max: 0.99, step: 0.05, tunable: true, tuneRange: [0.01, 0.99], description: 'Leave blank for auto-optimized' },
      { name: 'smooth_trend', type: 'number', label: 'Beta (Trend)', min: 0.01, max: 0.99, step: 0.05, tunable: true, tuneRange: [0.01, 0.99], description: 'Leave blank for auto-optimized' },
      { name: 'smooth_seasonal', type: 'number', label: 'Gamma (Seasonal)', min: 0.01, max: 0.99, step: 0.05, tunable: true, tuneRange: [0.01, 0.99], description: 'Leave blank for auto-optimized' },
      { name: 'trees', type: 'integer', label: 'XGB Trees', min: 10, max: 2000, tunable: true, tuneRange: [100, 1000], description: 'Auto (frequency/length-adaptive): blank → the library caps the round ceiling on the residual series at fit time. Safe with early stopping on. Set a value to override.' },
      { name: 'tree_depth', type: 'integer', label: 'XGB Tree Depth', min: 1, max: 20, tunable: true, tuneRange: [3, 10], description: 'Auto (frequency/length-adaptive): blank → the library uses shallow stumps on the residual series at fit time (≈2 short/monthly, up to ~4 long daily). Set a value to override.' },
      { name: 'learn_rate', type: 'number', label: 'XGB Learning Rate', min: 0.01, max: 1, step: 0.01, tunable: true, tuneRange: [0.01, 0.3], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library lowers learn_rate at fit time (≈0.04 monthly/medium, up to 0.08 long daily). Standardises the aggressive 0.3 ets_boost default. Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'XGB Min Child Weight', min: 1, max: 100, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency/length-adaptive): blank → the library raises the leaf floor at fit time (≈6 monthly/medium, up to 10 short, down to 3 long daily). Set a value to override.' },
      { name: 'sample_size', type: 'number', label: 'XGB Row Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library resolves the row subsample at fit time (≈0.8–0.85, relaxing toward 1.0 on very short series). Set a value to override.' },
      { name: 'mtry', type: 'number', label: 'XGB Column Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library keeps colsample near-full on scarce stage-2 predictors (≈0.8–0.9). Set a value to override.' },
      { name: 'loss_reduction', type: 'number', label: 'XGB Min Loss Reduction', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto (frequency/length-adaptive): blank → the library resolves a small min-split-gain on short series at fit time (≈0.3 monthly/medium, 0 long daily). Set a value to override.' },
      { name: 'stop_iter', type: 'integer', label: 'XGB Early Stopping', min: 1, max: 100, tunable: true, tuneRange: [5, 50], description: 'Auto (frequency/length-adaptive): blank → the library turns early stopping ON at fit time (≈25 monthly/medium, up to 50 long daily). Set a positive value to override the patience.' },
    ],
  },
  {
    type: 'lm_gam',
    name: 'LM + GAM',
    description: 'Linear model captures linear structure; GAM corrects smooth non-linear residuals',
    category: 'Hybrid',
    mode: 'regression',
    engines: [{ name: 'hybrid_lm_gam', label: 'Hybrid LM+GAM', package: 'py-parsnip' }],
    defaultEngine: 'hybrid_lm_gam',
    params: [
      { name: 'penalty', type: 'number', label: 'LM Regularization', default: 0, min: 0, max: 10, step: 0.01, tunable: true, tuneRange: [0.001, 5], tuneScale: 'log', description: '0=OLS, >0 activates Ridge/Lasso/ElasticNet' },
      { name: 'mixture', type: 'number', label: 'L1/L2 Mix', default: 0, min: 0, max: 1, step: 0.1, tunable: true, tuneRange: [0, 1], description: '0=Ridge, 1=Lasso, between=ElasticNet' },
      { name: 'intercept', type: 'boolean', label: 'Fit Intercept', default: true },
      { name: 'n_splines', type: 'integer', label: 'GAM Splines per Term', default: 10, min: 4, max: 50, tunable: true, tuneRange: [4, 25] },
      { name: 'select_splines', type: 'boolean', label: 'Auto-tune GAM Lambda', default: false, description: 'Use gridsearch to tune GAM regularization' },
    ],
  },
  {
    type: 'gam_boost',
    name: 'GAM + XGBoost',
    description: 'Generalized Additive Model residuals boosted with XGBoost',
    category: 'Hybrid',
    mode: 'regression',
    engines: [{ name: 'hybrid_gam_xgboost', label: 'Hybrid GAM+XGB', package: 'py-parsnip' }],
    defaultEngine: 'hybrid_gam_xgboost',
    params: [
      { name: 'adjust_deg_free', type: 'number', label: 'GAM Degrees of Freedom', min: 1, max: 50, tunable: true, tuneRange: [4, 25], description: 'Auto (frequency/length-adaptive): blank → the library scales the GAM basis-function count to length at fit time (≈8 monthly/medium, up to ~15 for long daily; floor 4) so the base smoother does not interpolate short series. Set a value to override.' },
      { name: 'trees', type: 'integer', label: 'XGB Trees', min: 10, max: 2000, tunable: true, tuneRange: [100, 1000], description: 'Auto (frequency/length-adaptive): blank → the library caps the round ceiling on the residual series at fit time. Safe with early stopping on. Set a value to override.' },
      { name: 'tree_depth', type: 'integer', label: 'XGB Tree Depth', min: 1, max: 20, tunable: true, tuneRange: [3, 10], description: 'Auto (frequency/length-adaptive): blank → the library uses shallow stumps on the residual series at fit time (≈2 short/monthly, up to ~4 long daily). Set a value to override.' },
      { name: 'learn_rate', type: 'number', label: 'XGB Learning Rate', min: 0.01, max: 1, step: 0.01, tunable: true, tuneRange: [0.01, 0.3], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library lowers learn_rate at fit time (≈0.04 monthly/medium, up to 0.08 long daily). Standardises the aggressive 0.3 gam_boost default. Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'XGB Min Child Weight', min: 1, max: 100, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency/length-adaptive): blank → the library raises the leaf floor at fit time (≈6 monthly/medium, up to 10 short, down to 3 long daily). Set a value to override.' },
      { name: 'sample_size', type: 'number', label: 'XGB Row Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library resolves the row subsample at fit time (≈0.8–0.85, relaxing toward 1.0 on very short series). Set a value to override.' },
      { name: 'mtry', type: 'number', label: 'XGB Column Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library keeps colsample near-full on scarce stage-2 predictors (≈0.8–0.9). Set a value to override.' },
      { name: 'loss_reduction', type: 'number', label: 'XGB Min Loss Reduction', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto (frequency/length-adaptive): blank → the library resolves a small min-split-gain on short series at fit time (≈0.3 monthly/medium, 0 long daily). Set a value to override.' },
      { name: 'stop_iter', type: 'integer', label: 'XGB Early Stopping', min: 1, max: 100, tunable: true, tuneRange: [5, 50], description: 'Auto (frequency/length-adaptive): blank → the library turns early stopping ON at fit time (≈25 monthly/medium, up to 50 long daily). Set a positive value to override the patience.' },
    ],
  },
  {
    type: 'stl_boost',
    name: 'STL + XGBoost',
    description: 'STL Decomposition residuals boosted with XGBoost',
    category: 'Hybrid',
    mode: 'regression',
    engines: [{ name: 'hybrid_stl_xgboost', label: 'Hybrid STL+XGB', package: 'py-parsnip' }],
    defaultEngine: 'hybrid_stl_xgboost',
    params: [
      // 04-H1: factory param is season_period (was seasonal_period, which
      // raised TypeError in the stl_boost factory).
      { name: 'season_period', type: 'integer', label: 'Seasonal Period', default: 12, min: 2, max: 365 },
      { name: 'trees', type: 'integer', label: 'XGB Trees', min: 10, max: 2000, tunable: true, tuneRange: [100, 1000], description: 'Auto (frequency/length-adaptive): blank → the library caps the round ceiling on the residual series at fit time. Safe with early stopping on. Set a value to override.' },
      { name: 'tree_depth', type: 'integer', label: 'XGB Tree Depth', min: 1, max: 20, tunable: true, tuneRange: [3, 10], description: 'Auto (frequency/length-adaptive): blank → the library uses shallow stumps on the residual series at fit time (≈2 short/monthly, up to ~4 long daily). Set a value to override.' },
      { name: 'learn_rate', type: 'number', label: 'XGB Learning Rate', min: 0.01, max: 1, step: 0.01, tunable: true, tuneRange: [0.01, 0.3], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library lowers learn_rate at fit time (≈0.04 monthly/medium, up to 0.08 long daily). Set a value to override.' },
      { name: 'min_n', type: 'integer', label: 'XGB Min Child Weight', min: 1, max: 100, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency/length-adaptive): blank → the library raises the leaf floor at fit time (≈6 monthly/medium, up to 10 short, down to 3 long daily). Set a value to override.' },
      { name: 'sample_size', type: 'number', label: 'XGB Row Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library resolves the row subsample at fit time (≈0.8–0.85, relaxing toward 1.0 on very short series). Set a value to override.' },
      { name: 'mtry', type: 'number', label: 'XGB Column Subsample', min: 0.1, max: 1, step: 0.05, tunable: true, tuneRange: [0.5, 1], description: 'Auto (frequency/length-adaptive): blank → the library keeps colsample near-full on scarce stage-2 predictors (≈0.8–0.9). Set a value to override.' },
      { name: 'loss_reduction', type: 'number', label: 'XGB Min Loss Reduction', min: 0, max: 10, tunable: true, tuneRange: [0, 5], description: 'Auto (frequency/length-adaptive): blank → the library resolves a small min-split-gain on short series at fit time (≈0.3 monthly/medium, 0 long daily). Set a value to override.' },
      { name: 'stop_iter', type: 'integer', label: 'XGB Early Stopping', min: 1, max: 100, tunable: true, tuneRange: [5, 50], description: 'Auto (frequency/length-adaptive): blank → the library turns early stopping ON at fit time (≈25 monthly/medium, up to 50 long daily). Set a positive value to override the patience.' },
    ],
  },
  {
    type: 'nnetar_reg',
    name: 'NNETAR',
    description: 'Neural network autoregression on lags (sklearn MLP)',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'non_seasonal_ar', type: 'integer', label: 'AR Order', default: 2, min: 1, max: 30 },
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', default: 0, min: 0, max: 366, description: '0 means no seasonal lags' },
      { name: 'seasonal_ar', type: 'integer', label: 'Seasonal AR Order', default: 1, min: 0, max: 6 },
      { name: 'hidden_units', type: 'integer', label: 'Hidden Units', default: 2, min: 1, max: 32 },
      { name: 'decay', type: 'number', label: 'Weight Decay', default: 0.1, min: 0, max: 10 },
      { name: 'repeats', type: 'integer', label: 'Repeats', default: 1, min: 1, max: 10 },
    ],
  },
  {
    type: 'vecm_reg',
    name: 'VECM',
    description: 'Vector error-correction model for cointegrated series',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'k_ar_diff', type: 'integer', label: 'Lagged Differences', default: 1, min: 0, max: 6 },
      { name: 'coint_rank', type: 'integer', label: 'Cointegration Rank', default: 1, min: 1, max: 6 },
      { name: 'deterministic', type: 'select', label: 'Deterministic Terms', default: 'n', options: [{ value: 'n', label: 'None' }, { value: 'co', label: 'Constant outside' }, { value: 'ci', label: 'Constant inside' }, { value: 'lo', label: 'Linear trend outside' }, { value: 'li', label: 'Linear trend inside' }] },
    ],
  },
  {
    type: 'garch_multivariate_reg',
    name: 'Multivariate GARCH (DCC/CCC)',
    description: 'Multivariate GARCH with constant (CCC) or dynamic (DCC) conditional correlation. Multivariate outcome (y1 + y2 ~ date). Requires the optional arch extra.',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'mgarch', label: 'arch + scipy', package: 'arch' }],
    defaultEngine: 'mgarch',
    params: [
      { name: 'type', type: 'select', label: 'Correlation Model', default: 'dcc', options: [{ value: 'dcc', label: 'Dynamic (DCC)' }, { value: 'ccc', label: 'Constant (CCC)' }] },
      { name: 'p', type: 'integer', label: 'ARCH Order (p)', default: 1, min: 1, max: 3 },
      { name: 'q', type: 'integer', label: 'GARCH Order (q)', default: 1, min: 1, max: 3 },
      { name: 'a_order', type: 'integer', label: 'DCC a Order', default: 1, min: 1, max: 3 },
      { name: 'b_order', type: 'integer', label: 'DCC b Order', default: 1, min: 1, max: 3 },
      { name: 'distribution', type: 'select', label: 'Error Distribution', default: 'normal', options: [{ value: 'normal', label: 'Normal' }, { value: 't', label: 'Student-t' }] },
    ],
  },
  {
    type: 'stoch_vol_reg',
    name: 'Stochastic Volatility',
    description: 'Bayesian stochastic volatility (AR(1) latent log-variance; PyMC)',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'pymc', label: 'PyMC', package: 'pymc' }],
    defaultEngine: 'pymc',
    params: [
      { name: 'mean', type: 'select', label: 'Mean Model', default: 'constant', options: [{ value: 'constant', label: 'Constant' }, { value: 'zero', label: 'Zero' }] },
      { name: 'distribution', type: 'select', label: 'Error Distribution', default: 'normal', options: [{ value: 'normal', label: 'Normal' }, { value: 't', label: 'Student-t' }] },
      { name: 'return_type', type: 'select', label: 'Return Transform', default: 'none', description: 'none = outcome is already a return; log_return needs strictly positive prices', options: [{ value: 'none', label: 'None' }, { value: 'log_return', label: 'Log return' }, { value: 'diff', label: 'Difference' }] },
      { name: 'draws', type: 'integer', label: 'MCMC Draws', default: 1000, min: 500, max: 10000 },
      { name: 'chains', type: 'integer', label: 'Number of Chains', default: 4, min: 1, max: 8 },
      { name: 'tune', type: 'integer', label: 'Tuning Samples', default: 1000, min: 500, max: 5000 },
      { name: 'target_accept', type: 'number', label: 'Target Accept Rate', default: 0.95, min: 0.5, max: 1.0, step: 0.05 },
    ],
  },
  {
    type: 'arfima_reg',
    name: 'ARFIMA',
    description: 'ARFIMA(p,d,q) long-memory model with fractional d (Whittle/CSS maximum likelihood)',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'mle', label: 'MLE (Whittle/CSS)', package: 'scipy' }],
    defaultEngine: 'mle',
    params: [
      { name: 'non_seasonal_ar', type: 'integer', label: 'AR Order (p)', default: 0, min: 0, max: 5 },
      { name: 'non_seasonal_ma', type: 'integer', label: 'MA Order (q)', default: 0, min: 0, max: 5 },
      { name: 'non_seasonal_differences', type: 'integer', label: 'Integer Differencing', default: 0, min: 0, max: 2 },
      { name: 'method', type: 'select', label: 'Estimation Method', default: 'whittle', options: [{ value: 'whittle', label: 'Whittle' }, { value: 'css', label: 'CSS' }] },
    ],
  },
  {
    type: 'dynamic_factor_reg',
    name: 'Dynamic Factor',
    description: 'Dynamic factor model for a small panel of series',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'k_factors', type: 'integer', label: 'Factors', default: 1, min: 1, max: 5 },
      { name: 'factor_order', type: 'integer', label: 'Factor AR Order', default: 1, min: 1, max: 5 },
      { name: 'error_order', type: 'integer', label: 'Error AR Order', default: 0, min: 0, max: 4 },
    ],
  },
  {
    type: 'temporal_hierarchy',
    name: 'Temporal Hierarchy',
    description: 'Two-level temporal hierarchy reconciled from seasonal naive',
    category: 'Time Series',
    mode: 'regression',
    engines: [{ name: 'parsnip', label: 'parsnip', package: 'py-parsnip' }],
    defaultEngine: 'parsnip',
    params: [
      { name: 'seasonal_period', type: 'integer', label: 'Seasonal Period', default: 12, min: 2, max: 366 },
      { name: 'agg_period', type: 'integer', label: 'Aggregate Period', default: 3, min: 2, max: 120, description: 'Must divide the seasonal period' },
      { name: 'method', type: 'select', label: 'Reconciliation', default: 'bottom_up', options: [{ value: 'bottom_up', label: 'Bottom up' }, { value: 'average', label: 'Average with aggregate' }] },
    ],
  },
];

// ============================================
// Recursive Models
// ============================================
const RECURSIVE_MODELS: ModelDefinition[] = [
  {
    type: 'recursive_reg',
    name: 'Recursive Regression',
    description: 'Multi-step forecasting. skforecast is recursive; skforecast_direct is ForecasterDirect; skforecast_multiseries is one global model across series_col.',
    category: 'Recursive',
    mode: 'regression',
    engines: [
      { name: 'skforecast', label: 'skforecast recursive', package: 'skforecast' },
      { name: 'skforecast_direct', label: 'skforecast direct', package: 'skforecast' },
      { name: 'skforecast_multiseries', label: 'skforecast multi-series', package: 'skforecast' },
    ],
    defaultEngine: 'skforecast',
    params: [
      { name: 'lags', type: 'integer', label: 'Number of Lags', min: 1, max: 365, tunable: true, tuneRange: [3, 30], description: 'Auto (frequency-adaptive): blank → the library pins lags to ~1 seasonal cycle of the detected frequency at fit time (≈12 monthly, 7–28 daily, 4 quarterly). Set a value to override.' },
      { name: 'differentiation', type: 'integer', label: 'Differentiation Order', default: 0, min: 0, max: 2 },
      { name: 'steps', type: 'integer', label: 'Direct horizon', default: 3, min: 1, max: 60, unsupportedEngines: ['skforecast', 'skforecast_multiseries'], description: 'Steps ForecasterDirect trains. The forecast horizon cannot exceed this.' },
      { name: 'series_col', type: 'string', label: 'Series column', default: 'id', unsupportedEngines: ['skforecast', 'skforecast_direct'], description: 'Panel id column for the multi-series engine.' },
    ],
  },
  {
    type: 'window_reg',
    name: 'Window Regression',
    description: 'Direct multi-step forecasting with sliding window',
    category: 'Recursive',
    mode: 'regression',
    engines: [{ name: 'parsnip', label: 'parsnip', package: 'py-parsnip' }],
    defaultEngine: 'parsnip',
    params: [
      { name: 'window_size', type: 'integer', label: 'Window Size', min: 1, max: 365, tunable: true, tuneRange: [3, 30], description: 'Auto (frequency-adaptive): blank → the library aligns the window to ~1 seasonal cycle of the detected frequency at fit time (≈3–12 monthly, 7 daily, 4 weekly/quarterly). A larger window is smoother. Set a value to override.' },
      { name: 'method', type: 'select', label: 'Aggregation Method', default: 'mean', options: [
        { value: 'mean', label: 'Mean' },
        { value: 'median', label: 'Median' },
        { value: 'weighted', label: 'Weighted' },
      ]},
      { name: 'weights', type: 'select', label: 'Weight Scheme', default: 'uniform', options: [
        { value: 'uniform', label: 'Uniform' },
        { value: 'exponential', label: 'Exponential' },
        { value: 'linear', label: 'Linear' },
      ]},
      { name: 'min_periods', type: 'integer', label: 'Min Periods', default: 1, min: 1, max: 100 },
    ],
  },
];

// ============================================
// Special Models
// ============================================
const SPECIAL_MODELS: ModelDefinition[] = [
  {
    type: 'manual_reg',
    name: 'Manual Model',
    description: 'Manually specify prediction coefficients',
    category: 'Special',
    mode: 'regression',
    engines: [{ name: 'parsnip', label: 'parsnip', package: 'py-parsnip' }],
    defaultEngine: 'parsnip',
    params: [
      { name: 'coefficients', type: 'string', label: 'Coefficients', description: 'JSON dict of variable:coefficient pairs, e.g. {"x1": 0.5, "x2": -0.3}' },
      { name: 'intercept', type: 'number', label: 'Intercept', default: 0 },
    ],
  },
  {
    type: 'rule_fit',
    name: 'RuleFit',
    description: 'Rule ensemble model',
    category: 'Special',
    mode: 'both',
    engines: [{ name: 'imodels', label: 'imodels', package: 'imodels' }],
    defaultEngine: 'imodels',
    params: [
      { name: 'max_rules', type: 'integer', label: 'Max Rules', min: 10, max: 1000, tunable: true, tuneRange: [50, 500], description: 'Auto (frequency/length-adaptive): blank → the library caps the rule count at fit time (≈12 monthly/medium, up to ~40 long daily). The L1 penalty does the final selection. Set a value to override.' },
      { name: 'tree_depth', type: 'integer', label: 'Tree Depth', min: 2, max: 20, tunable: true, tuneRange: [2, 10], description: 'Auto (frequency/length-adaptive): blank → the library uses shallow rule trees at fit time (≈2 short/monthly, up to 3 medium/long daily) to limit interaction order. Set a value to override.' },
      { name: 'penalty', type: 'number', label: 'Penalty', min: 0, max: 10, tunable: true, tuneRange: [0.01, 5], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library applies real L1 selection at fit time (≈0.05 monthly/medium, heavier on short, lighter long daily) — the single most important RuleFit overfit fix vs the unregularized default. Set a value to override.' },
      { name: 'tree_generator', type: 'select', label: 'Tree Generator', default: 'random_forest', options: [
        { value: 'xgboost', label: 'XGBoost' },
        { value: 'random_forest', label: 'Random Forest' },
      ]},
    ],
  },
  {
    type: 'cubist_rules',
    name: 'Cubist',
    description: 'Cubist rule-based model trees with committees and neighbour correction (cubist extra)',
    category: 'Special',
    mode: 'regression',
    engines: [{ name: 'cubist', label: 'cubist', package: 'cubist' }],
    defaultEngine: 'cubist',
    params: [
      { name: 'committees', type: 'integer', label: 'Committees', default: 1, min: 1, max: 100, tunable: true, tuneRange: [1, 100] },
      { name: 'neighbors', type: 'integer', label: 'Neighbors', default: 0, min: 0, max: 9, tunable: true, tuneRange: [0, 9] },
      { name: 'max_rules', type: 'integer', label: 'Max Rules', min: 1, max: 1000, tunable: true, tuneRange: [1, 100], description: 'Blank = no cap on the rule count.' },
    ],
  },
  {
    type: 'C5_rules',
    name: 'C5 Rules',
    description: 'C5-style rule-set classifier with boosting (pure-Python re-implementation, not the C5.0 binary)',
    category: 'Special',
    mode: 'classification',
    engines: [{ name: 'c5', label: 'C5-style (Python)', package: 'py-parsnip' }],
    defaultEngine: 'c5',
    params: [
      { name: 'trees', type: 'integer', label: 'Boosting Trials', default: 1, min: 1, max: 100, tunable: true, tuneRange: [1, 100] },
      { name: 'min_n', type: 'integer', label: 'Min Cases', default: 2, min: 1, max: 100, tunable: true, tuneRange: [1, 100] },
    ],
  },
  {
    type: 'pls',
    name: 'Partial Least Squares',
    description: 'PLS regression. Classification is PLS-DA on class indicators.',
    category: 'Special',
    mode: 'both',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'num_comp', type: 'integer', label: 'Number of Components', min: 1, max: 50, tunable: true, tuneRange: [1, 20], description: 'Auto (frequency/length-adaptive): blank → the library resolves the latent-component count at fit time (≈2 monthly/medium, up to 5 for long daily; floor 1–2). Each component adds a latent direction. Set a value to override.' },
      { name: 'predictor_prop', type: 'number', label: 'Predictor Proportion', default: 1.0, min: 0, max: 1, step: 0.1, description: 'Proportion of predictors to use' },
    ],
  },
  {
    type: 'panel_reg',
    name: 'Panel Regression',
    description: 'Panel/grouped data with fixed or random effects',
    category: 'Special',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'random_effects', type: 'select', label: 'Random Effects', default: 'intercept', options: [
        { value: 'intercept', label: 'Random Intercepts' },
        { value: 'slope', label: 'Random Slopes' },
        { value: 'both', label: 'Intercepts + Slopes' },
        { value: 'none', label: 'None (Fixed Effects Only)' },
      ], description: 'Type of random effects: intercept (default), slope, both, or none' },
      { name: 'penalty', type: 'number', label: 'Penalty', default: 0, min: 0, max: 10, tunable: true, tuneRange: [0, 5] },
      { name: 'intercept', type: 'boolean', label: 'Include Intercept', default: true },
      { name: 'slope_var', type: 'string', label: 'Slope Variable', description: 'Predictor column for random slopes. Required when Random Effects is Slope or Intercepts + Slopes.' },
    ],
  },
  {
    type: 'survival_reg',
    name: 'Survival Regression',
    description: 'Censored regression (Weibull/lognormal/loglogistic AFT or Cox). Mode is censored. Quantiles use type="quantile"; intervals use type="pred_int". proportional_hazards() is dist="cox". Requires the survival extra.',
    category: 'Special',
    mode: 'censored',
    engines: [{ name: 'lifelines', label: 'lifelines', package: 'lifelines' }],
    defaultEngine: 'lifelines',
    params: [
      { name: 'dist', type: 'select', label: 'Distribution', default: 'weibull', options: [
        { value: 'weibull', label: 'Weibull AFT' },
        { value: 'lognormal', label: 'Log-normal AFT' },
        { value: 'loglogistic', label: 'Log-logistic AFT' },
        { value: 'cox', label: 'Cox proportional hazards' },
      ], description: 'Cox coefficients are log hazard ratios, not AFT time effects' },
      { name: 'penalty', type: 'number', label: 'Penalty', min: 0, max: 10, step: 0.01, description: 'Elastic-net style penalizer. Blank uses 0.' },
    ],
  },
];

// ============================================
// Bayesian Models
// ============================================
const BAYESIAN_MODELS: ModelDefinition[] = [
  {
    type: 'poisson_bayes',
    name: 'Bayesian Poisson',
    description: 'Bayesian Poisson regression with PyMC',
    category: 'Bayesian',
    mode: 'regression',
    engines: [{ name: 'pymc', label: 'PyMC', package: 'pymc' }],
    defaultEngine: 'pymc',
    params: [
      { name: 'draws', type: 'integer', label: 'MCMC Draws', default: 2000, min: 500, max: 10000 },
      { name: 'chains', type: 'integer', label: 'Number of Chains', default: 4, min: 1, max: 8 },
      { name: 'tune', type: 'integer', label: 'Tuning Samples', default: 1000, min: 500, max: 5000 },
      { name: 'target_accept', type: 'number', label: 'Target Accept Rate', default: 0.8, min: 0.5, max: 1.0, step: 0.05 },
    ],
  },
  {
    type: 'logistic_bayes',
    name: 'Bayesian Logistic',
    description: 'Bayesian logistic regression with PyMC',
    category: 'Bayesian',
    mode: 'classification',
    engines: [{ name: 'pymc', label: 'PyMC', package: 'pymc' }],
    defaultEngine: 'pymc',
    params: [
      { name: 'draws', type: 'integer', label: 'MCMC Draws', default: 2000, min: 500, max: 10000 },
      { name: 'chains', type: 'integer', label: 'Number of Chains', default: 4, min: 1, max: 8 },
      { name: 'tune', type: 'integer', label: 'Tuning Samples', default: 1000, min: 500, max: 5000 },
      { name: 'target_accept', type: 'number', label: 'Target Accept Rate', default: 0.8, min: 0.5, max: 1.0, step: 0.05 },
    ],
  },
];

// ============================================
// Classification Models
// ============================================
const CLASSIFICATION_MODELS: ModelDefinition[] = [
  {
    type: 'logistic_reg',
    name: 'Logistic Regression',
    description: 'Logistic regression. type=class and type=prob. Binomial glm() uses the same prediction contract.',
    category: 'Classification',
    mode: 'classification',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'penalty', type: 'number', label: 'Penalty', min: 0, max: 10, tunable: true, tuneRange: [0.001, 1], tuneScale: 'log', description: 'Regularization amount. Blank keeps C=1. 0 is unpenalized. Positive values map to C=1/penalty.' },
      { name: 'mixture', type: 'number', label: 'Mixture', min: 0, max: 1, step: 0.05, description: 'Elastic-net mix. 0 is L2. Above 0 uses the saga solver.' },
    ],
  },
  {
    type: 'naive_bayes',
    name: 'Naive Bayes',
    description: 'Gaussian Naive Bayes classifier — assumes feature independence',
    category: 'Classification',
    mode: 'classification',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      // 04-H1: factory param is `smoothness` (the sklearn engine maps it to
      // GaussianNB var_smoothing); `var_smoothing` raised TypeError.
      { name: 'smoothness', type: 'number', label: 'Variance Smoothing', default: 1e-9, min: 1e-12, max: 1e-3, tunable: true, tuneRange: [1e-12, 1e-3], tuneScale: 'log', description: 'Portion of the largest variance added for numerical stability (maps to GaussianNB var_smoothing)' },
    ],
  },
  {
    type: 'discrim_linear',
    name: 'Linear Discriminant Analysis',
    description: 'Gaussian classifier with one shared covariance matrix — linear decision boundaries',
    category: 'Classification',
    mode: 'classification',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'penalty', type: 'number', label: 'Shrinkage Penalty', min: 0, max: 1, step: 0.05, tunable: true, tuneRange: [0, 1], description: 'Covariance shrinkage in [0, 1] (maps to sklearn shrinkage). Supplying it switches the solver from svd to lsqr, the only solver that can apply shrinkage.' },
      // Only 'shrink_cov' is implementable on sklearn's LDA. R's
      // 'diagonal'/'min_distance'/'shrink_mean' (sparsediscrim) raise a
      // ValueError at fit time, so they are deliberately not offered.
      { name: 'regularization_method', type: 'select', label: 'Regularization Method', options: [{ value: 'shrink_cov', label: 'Shrink Covariance' }], description: "'shrink_cov' shrinks the covariance estimate — Ledoit-Wolf (shrinkage='auto') with no penalty, otherwise the explicit penalty amount." },
    ],
  },
  {
    type: 'discrim_quad',
    name: 'Quadratic Discriminant Analysis',
    description: 'Gaussian classifier with a per-class covariance matrix — quadratic decision boundaries',
    category: 'Classification',
    mode: 'classification',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'regularization', type: 'number', label: 'Regularization', min: 0, max: 1, step: 0.05, tunable: true, tuneRange: [0, 1], description: 'Per-class covariance regularization in [0, 1] (maps to sklearn reg_param). Use it when a class has fewer observations than predictors.' },
    ],
  },
];

// ============================================
// Causal Models
// ============================================
const CAUSAL_MODELS: ModelDefinition[] = [
  {
    type: 'causal_forest',
    name: 'Causal Forest',
    description: 'Heterogeneous treatment effect estimation via CausalForestDML',
    category: 'Causal',
    mode: 'regression',
    engines: [{ name: 'econml', label: 'EconML', package: 'econml' }],
    defaultEngine: 'econml',
    params: [
      // 04-H4: treatment_col is consumed by the EXECUTOR (it renames the
      // chosen column to `treatment` before fitting) — never by the factory.
      { name: 'treatment_col', type: 'string', label: 'Treatment Column', description: 'Binary 0/1 column holding the treatment assignment (required)' },
      { name: 'n_estimators', type: 'integer', label: 'Number of Estimators', default: 100, min: 10, max: 1000, tunable: true, tuneRange: [50, 500] },
      { name: 'max_depth', type: 'integer', label: 'Max Depth', default: 6, min: 1, max: 20, tunable: true, tuneRange: [3, 15] },
      { name: 'min_samples_leaf', type: 'integer', label: 'Min Samples Leaf', default: 5, min: 1, max: 100, tunable: true, tuneRange: [1, 50] },
    ],
  },
  {
    type: 'tlearner_reg',
    name: 'T-Learner',
    description: 'Separate outcome models per treatment arm; CATE = mu_1(x) - mu_0(x). Requires a binary treatment column.',
    category: 'Causal',
    mode: 'regression',
    engines: [{ name: 'py_causal', label: 'py-causal', package: 'py_causal' }],
    defaultEngine: 'py_causal',
    params: [
      { name: 'treatment_col', type: 'string', label: 'Treatment Column', description: 'Binary 0/1 column holding the treatment assignment (required)' },
    ],
  },
  {
    type: 'slearner_reg',
    name: 'S-Learner',
    description: 'Single outcome model with treatment as a feature; CATE via treatment toggle. Requires a binary treatment column.',
    category: 'Causal',
    mode: 'regression',
    engines: [{ name: 'py_causal', label: 'py-causal', package: 'py_causal' }],
    defaultEngine: 'py_causal',
    params: [
      { name: 'treatment_col', type: 'string', label: 'Treatment Column', description: 'Binary 0/1 column holding the treatment assignment (required)' },
    ],
  },
  {
    type: 'xlearner_reg',
    name: 'X-Learner',
    description: 'Imputed treatment-effect models combined by a propensity weight. Requires a binary treatment column.',
    category: 'Causal',
    mode: 'regression',
    engines: [{ name: 'py_causal', label: 'py-causal', package: 'py_causal' }],
    defaultEngine: 'py_causal',
    params: [
      { name: 'treatment_col', type: 'string', label: 'Treatment Column', description: 'Binary 0/1 column holding the treatment assignment (required)' },
    ],
  },
  {
    type: 'rlearner_reg',
    name: 'R-Learner',
    description: 'Residual-on-residual (Robinson) treatment-effect estimation. Requires a binary treatment column.',
    category: 'Causal',
    mode: 'regression',
    engines: [{ name: 'py_causal', label: 'py-causal', package: 'py_causal' }],
    defaultEngine: 'py_causal',
    params: [
      { name: 'treatment_col', type: 'string', label: 'Treatment Column', description: 'Binary 0/1 column holding the treatment assignment (required)' },
      { name: 'n_folds', type: 'integer', label: 'Cross-fitting Folds', default: 2, min: 2, max: 10, description: 'Cross-fitting folds for nuisance models' },
      { name: 'propensity_clip', type: 'number', label: 'Propensity Clip', default: 0.01, min: 0, max: 0.5, step: 0.01, description: 'Clip propensity scores to [clip, 1-clip] for stability' },
    ],
  },
];

// ============================================
// Robust Models
// ============================================
const ROBUST_MODELS: ModelDefinition[] = [
  {
    type: 'huber_reg',
    name: 'Huber Regression',
    description: 'Robust linear regression — quadratic loss near zero, linear loss in the tails',
    category: 'Robust',
    mode: 'regression',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'epsilon', type: 'number', label: 'Epsilon (outlier threshold)', default: 1.35, min: 1, max: 10, step: 0.05, tunable: true, tuneRange: [1, 3], description: 'Residuals beyond this are treated as outliers (linear loss). 1.35 = 95% efficiency for normal errors.' },
      { name: 'penalty', type: 'number', label: 'L2 Penalty (alpha)', min: 0, max: 10, step: 0.01, tunable: true, tuneRange: [0.0001, 1], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library raises the L2 strength on short/low-frequency series at fit time (≈0.003 monthly/medium, down to sklearn’s 0.0001 for long daily). Set a value to override.' },
    ],
  },
  {
    type: 'quantile_reg',
    name: 'Quantile Regression',
    description: 'Estimate conditional quantiles of the response (robust median / prediction intervals)',
    category: 'Robust',
    mode: 'regression',
    engines: [{ name: 'sklearn', label: 'scikit-learn', package: 'sklearn' }],
    defaultEngine: 'sklearn',
    params: [
      { name: 'quantile', type: 'number', label: 'Quantile', default: 0.5, min: 0, max: 1, step: 0.05, tunable: true, tuneRange: [0.05, 0.95], description: '0.5 = median, 0.1 = 10th percentile, 0.9 = 90th percentile' },
      { name: 'penalty', type: 'number', label: 'L1 Penalty (alpha)', min: 0, max: 10, step: 0.01, tunable: true, tuneRange: [0.0001, 1], tuneScale: 'log', description: 'Auto (frequency/length-adaptive): blank → the library adds light L1 on short/low-frequency series at fit time (≈0.01 monthly/medium, 0 for long daily). Set a value to override.' },
      { name: 'mode', type: 'select', label: 'Mode', options: [{ value: 'regression', label: 'Regression' }, { value: 'quantile regression', label: 'Quantile regression' }], description: 'Leave blank for a single quantile. Quantile regression returns one column per level.' },
      { name: 'quantile_levels', type: 'string', label: 'Quantile levels', description: 'Comma-separated levels for quantile regression mode, e.g. 0.1,0.5,0.9.' },
    ],
  },
  {
    type: 'robust_reg',
    name: 'Robust Regression (M-estimators)',
    description: 'M-estimator robust regression that downweights observations with large residuals',
    category: 'Robust',
    mode: 'regression',
    engines: [{ name: 'statsmodels', label: 'statsmodels', package: 'statsmodels' }],
    defaultEngine: 'statsmodels',
    params: [
      { name: 'm_estimator', type: 'select', label: 'M-Estimator', default: 'huber', options: [
        { value: 'huber', label: 'Huber (default)' },
        { value: 'bisquare', label: 'Bisquare (Tukey)' },
        { value: 'hampel', label: 'Hampel' },
        { value: 'andrews', label: 'Andrews' },
        { value: 'ramsay', label: 'Ramsay' },
        { value: 'talwar', label: 'Talwar' },
        { value: 'trimmed_mean', label: 'Trimmed Mean' },
      ]},
    ],
  },
];

// ============================================
// Export All Categories
// ============================================
const HAND_MODEL_CATEGORIES: ModelCategory[] = [
  {
    name: 'Baseline',
    icon: 'Baseline',
    description: 'Simple baseline models',
    models: BASELINE_MODELS,
  },
  {
    name: 'Linear',
    icon: 'TrendingUp',
    description: 'Linear and GLM models',
    models: LINEAR_MODELS,
  },
  {
    name: 'Tree-Based',
    icon: 'TreeDeciduous',
    description: 'Decision tree models',
    models: TREE_MODELS,
  },
  {
    name: 'Boosting',
    icon: 'Zap',
    description: 'Gradient boosting models',
    models: BOOSTING_MODELS,
  },
  {
    name: 'SVM',
    icon: 'Maximize',
    description: 'Support Vector Machines',
    models: SVM_MODELS,
  },
  {
    name: 'Instance-Based',
    icon: 'Brain',
    description: 'K-NN, MARS, and Neural Networks',
    models: INSTANCE_MODELS,
  },
  {
    name: 'Time Series',
    icon: 'Clock',
    description: 'ARIMA, Prophet, ETS, etc.',
    models: TIME_SERIES_MODELS,
  },
  {
    name: 'Hybrid',
    icon: 'Combine',
    description: 'Combined models',
    models: HYBRID_MODELS,
  },
  {
    name: 'Recursive',
    icon: 'Repeat',
    description: 'Multi-step forecasting',
    models: RECURSIVE_MODELS,
  },
  {
    name: 'Special',
    icon: 'Star',
    description: 'Rule-based and special models',
    models: SPECIAL_MODELS,
  },
  {
    name: 'Bayesian',
    icon: 'Sigma',
    description: 'Probabilistic models',
    models: BAYESIAN_MODELS,
  },
  {
    name: 'Classification',
    icon: 'Tag',
    description: 'Classification-only models',
    models: CLASSIFICATION_MODELS,
  },
  {
    name: 'Causal',
    icon: 'GitBranch',
    description: 'Causal inference models',
    models: CAUSAL_MODELS,
  },
  {
    name: 'Robust',
    icon: 'Shield',
    description: 'Outlier-resistant regression models',
    models: ROBUST_MODELS,
  },
];

/** Short catalog keys used only when a library model has no hand-written entry. */
const CATALOG_DISPLAY_CATEGORY: Record<string, string> = {
  baseline: 'Baseline',
  linear: 'Linear',
  tree: 'Tree-Based',
  boosting: 'Boosting',
  svm: 'SVM',
  instance: 'Instance-Based',
  timeseries: 'Time Series',
  hybrid: 'Hybrid',
  panel: 'Special',
  recursive: 'Recursive',
  special: 'Special',
  bayesian: 'Bayesian',
  causal: 'Causal',
  classification: 'Classification',
  discriminant: 'Classification',
  survival: 'Special',
  deprecated: 'Time Series',
};

function mergeEngineDefs(
  existing: EngineDefinition[],
  catalogEngines: string[],
): EngineDefinition[] {
  const catalogSet = new Set(catalogEngines);
  const kept = existing.filter((engine) => catalogSet.has(engine.name));
  const keptNames = new Set(kept.map((engine) => engine.name));
  const added = catalogEngines
    .filter((name) => !keptNames.has(name))
    .map((name) => ({ name, label: name, package: name }));
  return [...kept, ...added];
}

function syncHandModel(model: ModelDefinition, engines: string[]): ModelDefinition {
  const merged = mergeEngineDefs(model.engines, engines);
  const defaultEngine = merged.some((engine) => engine.name === model.defaultEngine)
    ? model.defaultEngine
    : (merged[0]?.name ?? model.defaultEngine);
  return { ...model, engines: merged, defaultEngine };
}

function stubModel(row: { name: string; engines: string[]; category: string }): ModelDefinition {
  const category = CATALOG_DISPLAY_CATEGORY[row.category] ?? 'Special';
  const mode: ModelDefinition['mode'] =
    row.category === 'classification' || row.category === 'discriminant'
      ? 'classification'
      : row.category === 'survival'
        ? 'censored'
        : 'regression';
  return {
    type: row.name,
    name: row.name,
    description: row.name,
    category,
    mode,
    engines: row.engines.map((name) => ({ name, label: name, package: name })),
    defaultEngine: row.engines[0] ?? '',
    params: [],
    ...(row.category === 'deprecated' ? { deprecated: true } : {}),
  };
}

function categoriesFromCatalog(categories: ModelCategory[]): ModelCategory[] {
  const catalogByName = new Map(CATALOG_MODELS.map((row) => [row.name, row]));
  const seen = new Set<string>();
  const next = categories.map((category) => ({
    ...category,
    models: category.models.flatMap((model) => {
      const row = catalogByName.get(model.type);
      if (!row) return [];
      seen.add(model.type);
      return [syncHandModel(model, row.engines)];
    }),
  }));
  for (const row of CATALOG_MODELS) {
    if (seen.has(row.name)) continue;
    const label = CATALOG_DISPLAY_CATEGORY[row.category] ?? 'Special';
    const stub = stubModel(row);
    const bucket = next.find((category) => category.name === label);
    if (bucket) {
      bucket.models.push(stub);
    } else {
      next.push({ name: label, icon: 'Star', description: label, models: [stub] });
    }
    seen.add(row.name);
  }
  return next;
}

export const MODEL_CATEGORIES: ModelCategory[] = categoriesFromCatalog(HAND_MODEL_CATEGORIES);

// Flatten all models for easy lookup
export const ALL_MODELS: ModelDefinition[] = MODEL_CATEGORIES.flatMap(cat => cat.models);

// UX-7: Deprecated models (e.g. sarimax_reg) must stay defined in ALL_MODELS so that
// getModelDefinition() can still resolve historical results, code generation, and the
// QuickDocs modal — but they should NOT be offered as a selectable choice in the model
// picker. SELECTABLE_MODELS is the filtered list the picker should enumerate.
// (The picker in UnifiedWorkflowBuilder.tsx should switch from ALL_MODELS to
// SELECTABLE_MODELS / getSelectableModelsByCategory — see file-ownership note.)
export const SELECTABLE_MODELS: ModelDefinition[] = ALL_MODELS.filter(m => !m.deprecated);

// Get model by type — resolves against the full catalog (including deprecated models)
// so existing/historical results and code generation continue to work.
export function getModelDefinition(type: string): ModelDefinition | undefined {
  return ALL_MODELS.find(m => m.type === type);
}

// Get models by category (full catalog, including deprecated)
export function getModelsByCategory(category: string): ModelDefinition[] {
  return ALL_MODELS.filter(m => m.category === category);
}

// Get selectable (non-deprecated) models by category — for the model picker.
export function getSelectableModelsByCategory(category: string): ModelDefinition[] {
  return SELECTABLE_MODELS.filter(m => m.category === category);
}

// Total model count (full catalog, including deprecated entries — preserved for
// backwards compatibility with existing consumers/tests).
export const TOTAL_MODEL_COUNT = ALL_MODELS.length;

// Selectable model count (excludes deprecated entries like sarimax_reg) — for the picker.
export const SELECTABLE_MODEL_COUNT = SELECTABLE_MODELS.length;
