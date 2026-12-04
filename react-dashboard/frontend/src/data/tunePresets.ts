/**
 * Per-Model Tune Presets
 * Quick-start configurations for hyperparameter tuning per model type.
 * "quick" enables 2-3 most impactful params; "full" enables all tunable params.
 */

export interface TunePreset {
  id: 'none' | 'quick' | 'full';
  label: string;
  description: string;
}

export const TUNE_PRESET_OPTIONS: TunePreset[] = [
  { id: 'none', label: 'No Tune', description: 'All parameters fixed at defaults' },
  { id: 'quick', label: 'Quick', description: 'Tune 2-3 most impactful parameters' },
  { id: 'full', label: 'Full', description: 'Tune all tunable parameters' },
];

// Maps model type -> preset id -> list of param names to enable tuning on
export const MODEL_TUNE_PRESETS: Record<string, { quick: string[]; full: string[] }> = {
  // Linear & GLM
  linear_reg: { quick: ['penalty', 'mixture'], full: ['penalty', 'mixture'] },
  poisson_reg: { quick: ['penalty'], full: ['penalty'] },
  gen_additive_mod: { quick: ['adjust_deg_free'], full: ['adjust_deg_free'] },

  // Tree-based
  decision_tree: { quick: ['tree_depth', 'min_n'], full: ['tree_depth', 'min_n', 'cost_complexity'] },
  rand_forest: { quick: ['trees', 'min_n'], full: ['trees', 'min_n', 'mtry'] },
  bag_tree: { quick: ['trees', 'min_n'], full: ['trees', 'min_n', 'cost_complexity', 'tree_depth'] },
  extra_trees: { quick: ['n_estimators', 'max_depth'], full: ['n_estimators', 'max_depth', 'min_samples_leaf'] },

  // Gradient boosting
  boost_tree: {
    quick: ['trees', 'learn_rate', 'tree_depth'],
    full: ['trees', 'learn_rate', 'tree_depth', 'min_n', 'sample_size', 'mtry', 'loss_reduction', 'reg_alpha', 'reg_lambda', 'stop_iter'],
  },

  // SVM
  svm_rbf: { quick: ['cost', 'rbf_sigma'], full: ['cost', 'rbf_sigma', 'margin'] },
  svm_poly: { quick: ['cost', 'degree'], full: ['cost', 'degree', 'scale_factor', 'margin'] },
  svm_linear: { quick: ['cost'], full: ['cost', 'margin'] },

  // Instance-based
  nearest_neighbor: { quick: ['neighbors'], full: ['neighbors'] },
  mars: { quick: ['num_terms', 'prod_degree'], full: ['num_terms', 'prod_degree'] },
  mlp: { quick: ['hidden_units', 'learn_rate'], full: ['hidden_units', 'learn_rate', 'penalty', 'epochs'] },

  // Time series
  arima_reg: {
    quick: ['non_seasonal_ar', 'non_seasonal_ma'],
    full: ['non_seasonal_ar', 'non_seasonal_ma', 'non_seasonal_differences', 'seasonal_ar', 'seasonal_ma', 'seasonal_differences'],
  },
  prophet_reg: {
    quick: ['n_changepoints', 'changepoint_prior_scale'],
    full: ['n_changepoints', 'changepoint_prior_scale', 'seasonality_prior_scale', 'changepoint_range'],
  },

  // Hybrid models
  arima_boost: {
    quick: ['trees', 'learn_rate', 'tree_depth'],
    full: ['non_seasonal_ar', 'non_seasonal_ma', 'non_seasonal_differences', 'seasonal_ar', 'seasonal_ma', 'seasonal_differences', 'trees', 'learn_rate', 'tree_depth', 'min_n', 'sample_size', 'mtry', 'loss_reduction', 'stop_iter'],
  },
  prophet_boost: {
    quick: ['n_changepoints', 'trees', 'learn_rate'],
    full: ['n_changepoints', 'changepoint_range', 'seasonality_prior_scale', 'changepoint_prior_scale', 'trees', 'learn_rate', 'tree_depth', 'min_n', 'sample_size', 'mtry', 'loss_reduction', 'stop_iter'],
  },
  lm_boost: {
    quick: ['trees', 'learn_rate'],
    full: ['penalty', 'mixture', 'trees', 'learn_rate', 'tree_depth', 'min_n', 'sample_size', 'mtry', 'loss_reduction', 'stop_iter'],
  },
  ets_boost: {
    quick: ['trees', 'learn_rate'],
    full: ['smooth_level', 'smooth_trend', 'smooth_seasonal', 'trees', 'learn_rate', 'tree_depth', 'min_n', 'sample_size', 'mtry', 'loss_reduction', 'stop_iter'],
  },
  gam_boost: {
    quick: ['trees', 'learn_rate', 'adjust_deg_free'],
    full: ['adjust_deg_free', 'trees', 'learn_rate', 'tree_depth', 'min_n', 'sample_size', 'mtry', 'loss_reduction', 'stop_iter'],
  },
  stl_boost: {
    quick: ['trees', 'learn_rate'],
    full: ['trees', 'learn_rate', 'tree_depth', 'min_n', 'sample_size', 'mtry', 'loss_reduction', 'stop_iter'],
  },
  lm_gam: {
    quick: ['penalty', 'n_splines'],
    full: ['penalty', 'mixture', 'n_splines', 'select_splines'],
  },

  // Recursive / Window
  recursive_reg: { quick: ['lags'], full: ['lags'] },
  window_reg: { quick: ['window_size'], full: ['window_size'] },

  // Special
  rule_fit: { quick: ['max_rules', 'tree_depth'], full: ['max_rules', 'tree_depth', 'penalty'] },
  pls: { quick: ['num_comp'], full: ['num_comp'] },
  naive_bayes: { quick: ['smoothness'], full: ['smoothness'] },
};
