/**
 * Tests for recipeSteps.ts — verifies catalogue completeness and correctness
 * against the py-tidymodels library (py_recipes/steps/, py_recipes/recipe.py).
 *
 * Checks:
 * 1. All critical step types are present in ALL_STEPS
 * 2. Critical default fixes (data leakage prevention)
 *    - step_rolling: closed='left'
 *    - step_expanding: exclude_current=true
 * 3. Critical param name fixes
 *    - step_lag: 'lags' param (not 'lag')
 *    - step_lead: 'leads' param (not 'lead')
 *    - step_ewm: 'statistics' param (not 'span' only / not 'statistics' singular)
 *    - step_expanding: 'statistics' param (not 'statistic')
 *    - step_stationary: 'test' param (not 'method')
 *    - step_detect_regime: model default 'l2' (not 'rbf')
 * 4. Critical Python name fixes
 *    - step_vif (not step_select_vif)
 *    - step_pvalue (not step_select_pvalue)
 *    - step_boruta (not step_select_boruta)
 *    - step_rfe (not step_select_rfe)
 *    - step_select_genetic_algorithm (not step_select_genetic)
 * 5. Missing steps added
 *    - Encoding: step_integer, step_other, step_novel, step_unknown
 *    - Time Series: step_deseasonalize, step_detrend
 *    - Feature Selection: step_vip, step_select_lasso, step_select_ridge, step_select_elastic_net
 * 6. No duplicate step types
 * 7. getStepDefinition() helper works
 * 8. STEP_CATEGORIES covers every step in ALL_STEPS
 */

import { describe, it, expect } from 'vitest';
import { CATALOG_STEPS } from '../generatedCatalog';
import {
  ALL_STEPS,
  STEP_CATEGORIES,
  TOTAL_STEP_COUNT,
  getStepDefinition,
  getStepsByCategory,
} from '../recipeSteps';

// ---------------------------------------------------------------------------
// 1. Critical steps present
// ---------------------------------------------------------------------------

const REQUIRED_STEP_TYPES = [
  // Imputation
  'step_impute_mean',
  'step_impute_median',
  'step_impute_mode',
  'step_impute_knn',
  'step_impute_bag',
  'step_impute_linear',
  'step_impute_roll',
  'step_impute_mice',
  'step_indicate_na',
  // Normalization
  'step_normalize',
  'step_center',
  'step_scale',
  'step_range',
  // Encoding
  'step_dummy',
  'step_integer',       // Was missing — maps to categorical_extended.StepInteger
  'step_other',         // Was missing — maps to categorical_extended.StepOther
  'step_novel',         // Was missing — maps to categorical_extended.StepNovel
  'step_unknown',       // Was missing — maps to categorical_extended.StepUnknown
  'step_target_encode', // Target encoding via sklearn TargetEncoder
  'step_woe',           // Weight of Evidence encoding for binary targets
  'step_indicate_na',
  // Feature Engineering
  'step_poly',
  'step_interact',
  'step_bs',
  // Dimension Reduction
  'step_pca',
  'step_ica',
  'step_kpca',
  'step_pca_sparse',
  'step_umap',
  'step_pls',
  'step_lencode_bayes',
  'step_lencode_glm',
  'step_lencode_mixed',
  // Time Series (critical)
  'step_lag',
  'step_lead',
  'step_diff',
  'step_pct_change',
  'step_rolling',
  'step_ewm',
  'step_expanding',
  'step_date',
  'step_holiday',
  'step_fourier',
  'step_stationary',
  'step_detect_regime',
  'step_deseasonalize', // Was missing
  'step_detrend',       // Was missing
  // Feature Selection — correct Python names
  'step_zv',
  'step_nzv',
  'step_corr',
  'step_lincomb',
  'step_filter_missing',
  'step_vif',           // Was wrongly named step_select_vif
  'step_pvalue',        // Was wrongly named step_select_pvalue
  'step_select_shap',
  'step_select_permutation',
  'step_boruta',        // Was wrongly named step_select_boruta
  'step_rfe',           // Was wrongly named step_select_rfe
  'step_vip',           // Was missing entirely
  'step_select_genetic_algorithm', // Was wrongly named step_select_genetic
  'step_filter_anova',
  'step_filter_rf_importance',
  'step_filter_mutual_info',
  // 04-H3 (2026-06-12): step_select_ensemble / consensus_boruta / monotonic /
  // screening / regime_aware / aggregator removed from the catalog — they have
  // no py_recipes implementation and crashed every run that included them.
  'step_select_lasso',  // Was missing
  'step_select_two_stage',
  'step_select_ridge',  // Was missing
  'step_select_elastic_net', // Was missing
  'step_select_granger',
  // ST5 (review finding): 7 real backend FS steps that were unreachable from
  // the palette (present in py_recipes/recipe.py + workflow_executor.py
  // dispatch, but absent from this catalog).
  'step_select_fold_aware_importance',
  'step_select_block_permutation',
  'step_select_ts_stability',
  'step_select_hsic_lasso',
  'step_select_for_model',
  'step_select_knockoff',
  'step_select_grouped',
  // Causal Selection
  'step_select_pcmci',
  'step_select_varlingam',
  // Financial
  'step_trend',
  'step_volatility',
  'step_oscillators',
  'step_risk',
  'step_fractional_diff',
  // Row Operations
  'step_naomit',
  'step_rm',
];

describe('recipeSteps catalogue', () => {
  it('contains all required step types', () => {
    const allTypes = new Set(ALL_STEPS.map(s => s.type));
    const missing = REQUIRED_STEP_TYPES.filter(t => !allTypes.has(t));
    expect(missing).toEqual([]);
  });

  // ---------------------------------------------------------------------------
  // 2. Data leakage prevention defaults
  // ---------------------------------------------------------------------------

  it('step_rolling has closed=left default (prevents data leakage)', () => {
    const step = getStepDefinition('step_rolling');
    expect(step).toBeDefined();
    const closedParam = step!.params.find(p => p.name === 'closed');
    expect(closedParam).toBeDefined();
    expect(closedParam!.default).toBe('left');
  });

  it('step_expanding has exclude_current=true default (prevents data leakage)', () => {
    const step = getStepDefinition('step_expanding');
    expect(step).toBeDefined();
    const excludeParam = step!.params.find(p => p.name === 'exclude_current');
    expect(excludeParam).toBeDefined();
    expect(excludeParam!.default).toBe(true);
  });

  // ---------------------------------------------------------------------------
  // 3. Param name fixes
  // ---------------------------------------------------------------------------

  it('step_lag uses "lags" param (list of ints), not "lag" (range)', () => {
    const step = getStepDefinition('step_lag');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'lags');
    expect(param).toBeDefined();
    // Ensure the old wrong param name is gone
    const wrongParam = step!.params.find(p => p.name === 'lag');
    expect(wrongParam).toBeUndefined();
  });

  it('step_lead uses "leads" param (list of ints), not "lead" (range)', () => {
    const step = getStepDefinition('step_lead');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'leads');
    expect(param).toBeDefined();
    // Ensure the old wrong param name is gone
    const wrongParam = step!.params.find(p => p.name === 'lead');
    expect(wrongParam).toBeUndefined();
  });

  it('step_ewm uses "statistics" param (plural) matching Python API', () => {
    const step = getStepDefinition('step_ewm');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'statistics');
    expect(param).toBeDefined();
  });

  it('step_expanding uses "statistics" param (plural) matching Python API', () => {
    const step = getStepDefinition('step_expanding');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'statistics');
    expect(param).toBeDefined();
    // Old single-select param 'statistic' should be gone
    const wrongParam = step!.params.find(p => p.name === 'statistic');
    expect(wrongParam).toBeUndefined();
  });

  it('step_stationary uses "test" param (adf/kpss/both), not "method"', () => {
    const step = getStepDefinition('step_stationary');
    expect(step).toBeDefined();
    const testParam = step!.params.find(p => p.name === 'test');
    expect(testParam).toBeDefined();
    const options = testParam!.options?.map(o => o.value);
    expect(options).toContain('adf');
    expect(options).toContain('kpss');
    expect(options).toContain('both');
  });

  it('step_impute_linear uses columns/limit/limit_direction (not the stale "predictors" param) and defaults to all_numeric_predictors', () => {
    // Regression: the catalog entry used to describe a nonexistent "linear
    // regression imputation using predictor columns" step with a `predictors`
    // param that both backend dispatch paths silently ignored (a dead param),
    // and columnSelector: 'all_outcomes' — a value useRecipeState.ts buildStep()
    // doesn't handle, so new steps defaulted to columns:[] (empty custom
    // selection), tripping the backend's "'columns' parameter is required"
    // validation and making "can't select all_numeric" the user's experience.
    // The real py_recipes.Recipe.step_impute_linear(columns, limit,
    // limit_direction) is linear INTERPOLATION.
    const step = getStepDefinition('step_impute_linear');
    expect(step).toBeDefined();
    expect(step!.columnSelector).toBe('all_numeric_predictors');

    const paramNames = step!.params.map((p) => p.name);
    expect(paramNames).toEqual(['limit', 'limit_direction']);
    expect(paramNames).not.toContain('predictors');

    const limitDirection = step!.params.find((p) => p.name === 'limit_direction');
    expect(limitDirection!.default).toBe('both');
    expect(limitDirection!.options?.map((o) => o.value)).toEqual(['forward', 'backward', 'both']);
  });

  it('step_detect_regime has default model="l2" (not "rbf")', () => {
    const step = getStepDefinition('step_detect_regime');
    expect(step).toBeDefined();
    const modelParam = step!.params.find(p => p.name === 'model');
    expect(modelParam).toBeDefined();
    expect(modelParam!.default).toBe('l2');
    // l2 should be an available option
    const options = modelParam!.options?.map(o => o.value);
    expect(options).toContain('l2');
    expect(options).toContain('rbf');
  });

  it('step_detect_regime has min_size param', () => {
    const step = getStepDefinition('step_detect_regime');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'min_size');
    expect(param).toBeDefined();
  });

  // ---------------------------------------------------------------------------
  // 4. Python name fixes — wrong names must NOT exist; correct names must exist
  // ---------------------------------------------------------------------------

  it('uses step_vif (not step_select_vif)', () => {
    expect(getStepDefinition('step_vif')).toBeDefined();
    expect(getStepDefinition('step_select_vif')).toBeUndefined();
  });

  it('uses step_pvalue (not step_select_pvalue)', () => {
    expect(getStepDefinition('step_pvalue')).toBeDefined();
    expect(getStepDefinition('step_select_pvalue')).toBeUndefined();
  });

  it('uses step_boruta (not step_select_boruta)', () => {
    expect(getStepDefinition('step_boruta')).toBeDefined();
    expect(getStepDefinition('step_select_boruta')).toBeUndefined();
  });

  it('uses step_rfe (not step_select_rfe)', () => {
    expect(getStepDefinition('step_rfe')).toBeDefined();
    expect(getStepDefinition('step_select_rfe')).toBeUndefined();
  });

  it('uses step_select_genetic_algorithm (not step_select_genetic)', () => {
    expect(getStepDefinition('step_select_genetic_algorithm')).toBeDefined();
    expect(getStepDefinition('step_select_genetic')).toBeUndefined();
  });

  // ---------------------------------------------------------------------------
  // 5. Newly added steps have required params
  // ---------------------------------------------------------------------------

  it('step_impute_mice has max_iter and random_state params', () => {
    const step = getStepDefinition('step_impute_mice');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'max_iter')).toBeDefined();
    expect(step!.params.find(p => p.name === 'random_state')).toBeDefined();
  });

  it('step_target_encode is supervised with smooth param', () => {
    const step = getStepDefinition('step_target_encode');
    expect(step).toBeDefined();
    expect(step!.supervised).toBe(true);
    expect(step!.params.find(p => p.name === 'smooth')).toBeDefined();
  });

  it('step_woe is supervised with min_bin_size param', () => {
    const step = getStepDefinition('step_woe');
    expect(step).toBeDefined();
    expect(step!.supervised).toBe(true);
    expect(step!.params.find(p => p.name === 'min_bin_size')).toBeDefined();
  });

  it('step_integer has zero_based param', () => {
    const step = getStepDefinition('step_integer');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'zero_based');
    expect(param).toBeDefined();
    expect(param!.default).toBe(true);
  });

  it('step_other has threshold and other_label params', () => {
    const step = getStepDefinition('step_other');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'threshold')).toBeDefined();
    expect(step!.params.find(p => p.name === 'other_label')).toBeDefined();
  });

  it('step_novel has novel_label param', () => {
    const step = getStepDefinition('step_novel');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'novel_label')).toBeDefined();
  });

  it('step_unknown has unknown_label param', () => {
    const step = getStepDefinition('step_unknown');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'unknown_label')).toBeDefined();
  });

  it('step_deseasonalize has period and model params', () => {
    const step = getStepDefinition('step_deseasonalize');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'period')).toBeDefined();
    expect(step!.params.find(p => p.name === 'model')).toBeDefined();
  });

  it('step_detrend has method param', () => {
    const step = getStepDefinition('step_detrend');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'method');
    expect(param).toBeDefined();
  });

  // PM-07: library Recipe.step_detrend(columns, method='linear', breakpoints=0)
  // accepts method in ['linear','constant'] ONLY and has NO 'order' param.
  // The old UI offered 'polynomial'/'hp_filter' (which raise ValueError) and an
  // 'order' integer the library lacks (silently dropped by the backend).
  it('step_detrend method options match library-accepted values only', () => {
    const step = getStepDefinition('step_detrend');
    expect(step).toBeDefined();
    const methodParam = step!.params.find(p => p.name === 'method');
    expect(methodParam).toBeDefined();
    expect(methodParam!.type).toBe('select');
    const offered = (methodParam!.options ?? []).map(o => o.value).sort();
    // Library: StepDetrend.__post_init__ valid_methods = ['linear', 'constant']
    expect(offered).toEqual(['constant', 'linear']);
    // Rejected methods must NOT be offered (they raise ValueError in the library)
    expect(offered).not.toContain('polynomial');
    expect(offered).not.toContain('hp_filter');
  });

  it('step_detrend exposes breakpoints param and no library-absent order param', () => {
    const step = getStepDefinition('step_detrend');
    expect(step).toBeDefined();
    // 'order' is not part of Recipe.step_detrend's signature and was silently dropped
    expect(step!.params.find(p => p.name === 'order')).toBeUndefined();
    // 'breakpoints' is the real piecewise-detrend param (int/list)
    const breakpoints = step!.params.find(p => p.name === 'breakpoints');
    expect(breakpoints).toBeDefined();
    expect(breakpoints!.type).toBe('integer');
    expect(breakpoints!.default).toBe(0);
  });

  it('step_vip has outcome, threshold, and num_comp params', () => {
    const step = getStepDefinition('step_vip');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'outcome')).toBeDefined();
    expect(step!.params.find(p => p.name === 'threshold')).toBeDefined();
    expect(step!.params.find(p => p.name === 'num_comp')).toBeDefined();
  });

  it('step_boruta has outcome param (required by Python)', () => {
    const step = getStepDefinition('step_boruta');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'outcome');
    expect(param).toBeDefined();
    expect(param!.required).toBe(true);
  });

  it('step_rfe has outcome and step params (matching Python API)', () => {
    const step = getStepDefinition('step_rfe');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'outcome')).toBeDefined();
    expect(step!.params.find(p => p.name === 'step')).toBeDefined();
  });

  it('step_vif has threshold and optional outcome params', () => {
    const step = getStepDefinition('step_vif');
    expect(step).toBeDefined();
    const thresholdParam = step!.params.find(p => p.name === 'threshold');
    expect(thresholdParam).toBeDefined();
    expect(thresholdParam!.default).toBe(10);
  });

  it('step_pvalue has outcome, threshold, and model_type params', () => {
    const step = getStepDefinition('step_pvalue');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'outcome')).toBeDefined();
    expect(step!.params.find(p => p.name === 'threshold')).toBeDefined();
    expect(step!.params.find(p => p.name === 'model_type')).toBeDefined();
  });

  it('step_filter_anova has outcome param (required by Python)', () => {
    const step = getStepDefinition('step_filter_anova');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'outcome');
    expect(param).toBeDefined();
    expect(param!.required).toBe(true);
  });

  it('step_filter_rf_importance has outcome and trees params', () => {
    const step = getStepDefinition('step_filter_rf_importance');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'outcome')).toBeDefined();
    expect(step!.params.find(p => p.name === 'trees')).toBeDefined();
  });

  it('step_filter_mutual_info has outcome param', () => {
    const step = getStepDefinition('step_filter_mutual_info');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'outcome');
    expect(param).toBeDefined();
    expect(param!.required).toBe(true);
  });

  it('step_select_genetic_algorithm has outcome param', () => {
    const step = getStepDefinition('step_select_genetic_algorithm');
    expect(step).toBeDefined();
    const param = step!.params.find(p => p.name === 'outcome');
    expect(param).toBeDefined();
    expect(param!.required).toBe(true);
  });

  it('step_select_pcmci has outcome param (required by Python)', () => {
    const step = getStepDefinition('step_select_pcmci');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'outcome')).toBeDefined();
  });

  it('step_select_varlingam has outcome param (required by Python)', () => {
    const step = getStepDefinition('step_select_varlingam');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'outcome')).toBeDefined();
  });

  // ---------------------------------------------------------------------------
  // 5c. Parity-fix (2026-06-23) — step_outlier enabled + 4 missing FS steps
  // ---------------------------------------------------------------------------

  it('step_outlier is ENABLED — Recipe.step_outlier() exists (parity fix 2026-06-23)', () => {
    const step = getStepDefinition('step_outlier');
    expect(step).toBeDefined();
    expect(step!.disabled).toBeFalsy();
  });

  it('step_outlier has n_neighbors param matching library signature', () => {
    const step = getStepDefinition('step_outlier');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'n_neighbors')).toBeDefined();
  });

  it('step_outlier strategy does NOT offer "remove" — row removal corrupts truth/prediction alignment (leakage guard, mirrors step_detrend rejected-methods test)', () => {
    const step = getStepDefinition('step_outlier');
    expect(step).toBeDefined();
    const strategy = step!.params.find(p => p.name === 'strategy');
    expect(strategy).toBeDefined();
    const values = (strategy!.options ?? []).map(o => o.value);
    expect(values).not.toContain('remove');
    // the alignment-preserving strategies remain offered
    expect(values).toEqual(expect.arrayContaining(['flag', 'cap', 'impute']));
  });

  it('step_predictors_best and step_predictors_desirability expose filtro scores', () => {
    const best = getStepDefinition('step_predictors_best');
    const desirability = getStepDefinition('step_predictors_desirability');
    expect(best).toBeDefined();
    expect(desirability).toBeDefined();
    expect(best!.supervised).toBe(true);
    expect(desirability!.supervised).toBe(true);
    expect(best!.disabled).toBeFalsy();
    expect(desirability!.disabled).toBeFalsy();
    expect(best!.params.find((param) => param.name === 'scores')?.default).toBe('corr');
    expect(desirability!.params.find((param) => param.name === 'scores')?.default).toBe(
      'corr,variance,mutual_info',
    );
    expect(best!.params.find((param) => param.name === 'top_n')).toBeDefined();
    expect(desirability!.params.find((param) => param.name === 'prop_terms')).toBeDefined();
  });

  it('step_select_autocorr_filter is present and enabled', () => {
    const step = getStepDefinition('step_select_autocorr_filter');
    expect(step).toBeDefined();
    expect(step!.disabled).toBeFalsy();
    expect(step!.supervised).toBe(true);
    expect(step!.params.find(p => p.name === 'threshold')).toBeDefined();
    expect(step!.params.find(p => p.name === 'max_lag_ccf')).toBeDefined();
  });

  it('step_select_domain_constraints is present and enabled', () => {
    const step = getStepDefinition('step_select_domain_constraints');
    expect(step).toBeDefined();
    expect(step!.disabled).toBeFalsy();
    expect(step!.params.find(p => p.name === 'on_violation')).toBeDefined();
  });

  it('step_select_purged_background_shap is present and enabled', () => {
    const step = getStepDefinition('step_select_purged_background_shap');
    expect(step).toBeDefined();
    expect(step!.disabled).toBeFalsy();
    expect(step!.supervised).toBe(true);
    expect(step!.params.find(p => p.name === 'n_features_to_select')).toBeDefined();
    expect(step!.params.find(p => p.name === 'n_background')).toBeDefined();
    expect(step!.params.find(p => p.name === 'embargo_rows')).toBeDefined();
  });

  it('step_select_sage is present and enabled', () => {
    const step = getStepDefinition('step_select_sage');
    expect(step).toBeDefined();
    expect(step!.disabled).toBeFalsy();
    expect(step!.supervised).toBe(true);
    expect(step!.params.find(p => p.name === 'loss')).toBeDefined();
    expect(step!.params.find(p => p.name === 'n_permutations')).toBeDefined();
    expect(step!.params.find(p => p.name === 'embargo_rows')).toBeDefined();
  });

  it('step_select_lasso has outcome and alpha params', () => {
    const step = getStepDefinition('step_select_lasso');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'outcome')).toBeDefined();
    expect(step!.params.find(p => p.name === 'alpha')).toBeDefined();
  });

  it('step_select_ridge has outcome and alpha params', () => {
    const step = getStepDefinition('step_select_ridge');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'outcome')).toBeDefined();
    expect(step!.params.find(p => p.name === 'alpha')).toBeDefined();
  });

  it('step_select_elastic_net has outcome, alpha, and l1_ratio params', () => {
    const step = getStepDefinition('step_select_elastic_net');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'outcome')).toBeDefined();
    expect(step!.params.find(p => p.name === 'alpha')).toBeDefined();
    expect(step!.params.find(p => p.name === 'l1_ratio')).toBeDefined();
  });

  // ---------------------------------------------------------------------------
  // 5b. ST5 — 7 previously-unreachable backend feature-selection steps
  // ---------------------------------------------------------------------------
  // These exist in py_recipes/recipe.py and have dedicated dispatch branches in
  // react-dashboard/backend/services/workflow_executor.py, but were missing from
  // this catalog so users could not select them. Each is supervised (the backend
  // supplies `outcome` from the formula) and categorised under Feature Selection.

  const ST5_STEP_TYPES = [
    'step_select_fold_aware_importance',
    'step_select_block_permutation',
    'step_select_ts_stability',
    'step_select_hsic_lasso',
    'step_select_for_model',
    'step_select_knockoff',
    'step_select_grouped',
  ];

  it('all 7 ST5 feature-selection steps are present in the catalog', () => {
    const allTypes = new Set(ALL_STEPS.map(s => s.type));
    const missing = ST5_STEP_TYPES.filter(t => !allTypes.has(t));
    expect(missing).toEqual([]);
  });

  it('all 7 ST5 steps are well-formed (Feature Selection category, supervised, description + params)', () => {
    for (const type of ST5_STEP_TYPES) {
      const step = getStepDefinition(type);
      expect(step, `${type} should be defined`).toBeDefined();
      expect(step!.category, `${type} category`).toBe('Feature Selection');
      expect(step!.supervised, `${type} supervised`).toBe(true);
      // Real, non-trivial description (grounded in the backend docstring)
      expect(step!.description.length, `${type} description`).toBeGreaterThan(20);
      // Each exposes a real param schema
      expect(step!.params.length, `${type} params`).toBeGreaterThan(0);
      // Every param is well-formed: has a name, type, and label
      for (const p of step!.params) {
        expect(p.name, `${type} param name`).toBeTruthy();
        expect(p.type, `${type} param type`).toBeTruthy();
        expect(p.label, `${type} param label`).toBeTruthy();
      }
      // Supervised FS steps surface the required outcome column (sibling pattern)
      const outcome = step!.params.find(p => p.name === 'outcome');
      expect(outcome, `${type} outcome param`).toBeDefined();
      expect(outcome!.required, `${type} outcome required`).toBe(true);
    }
  });

  it('ST5 step param schemas match the backend executor knobs', () => {
    // Param names the executor reads from step_params (workflow_executor.py).
    const expected: Record<string, string[]> = {
      step_select_fold_aware_importance: ['method', 'guard', 'n_splits', 'holdout_frac', 'threshold'],
      step_select_block_permutation: ['block_size', 'n_repeats', 'fdr_method', 'alpha'],
      step_select_ts_stability: ['cv_folds', 'frequency_threshold', 'pool_mode'],
      step_select_hsic_lasso: ['n_features', 'B', 'M', 'kernel'],
      step_select_for_model: ['model_type', 'top_n', 'vif_threshold', 'adf_p_threshold'],
      step_select_knockoff: ['fdr_level', 'ko_type', 'statistic', 'seed'],
      step_select_grouped: ['group_col', 'top_n', 'pool_mode', 'min_global_features', 'min_local_features'],
    };
    for (const [type, names] of Object.entries(expected)) {
      const step = getStepDefinition(type);
      expect(step, `${type} should be defined`).toBeDefined();
      const got = new Set(step!.params.map(p => p.name));
      for (const n of names) {
        expect(got.has(n), `${type} should expose param "${n}"`).toBe(true);
      }
    }
  });

  it('getStepsByCategory("Feature Selection") includes all 7 ST5 steps', () => {
    const fsTypes = new Set(getStepsByCategory('Feature Selection').map(s => s.type));
    for (const type of ST5_STEP_TYPES) {
      expect(fsTypes.has(type), `Feature Selection should include ${type}`).toBe(true);
    }
  });

  // ---------------------------------------------------------------------------
  // 5d. 8 new causal steps — present, enabled, and well-formed
  // ---------------------------------------------------------------------------

  const NEW_CAUSAL_STEP_TYPES = [
    'step_select_transfer_entropy',
    'step_select_causal_impact',
    'step_select_ccm',
    'step_select_ci_tests',
    'step_select_ges',
    'step_select_dynotears',
    'step_select_dowhy',
    'step_select_iv',
  ] as const;

  it('all 8 new causal steps are present in catalog', () => {
    const allTypes = new Set(ALL_STEPS.map(s => s.type));
    const missing = NEW_CAUSAL_STEP_TYPES.filter(t => !allTypes.has(t));
    expect(missing).toEqual([]);
  });

  it('all 8 new causal steps are ENABLED (not disabled)', () => {
    for (const type of NEW_CAUSAL_STEP_TYPES) {
      const step = getStepDefinition(type);
      expect(step, `${type} should be defined`).toBeDefined();
      expect(step!.disabled, `${type} should not be disabled`).toBeFalsy();
    }
  });

  it('all 8 new causal steps are supervised with outcome param and non-trivial description', () => {
    for (const type of NEW_CAUSAL_STEP_TYPES) {
      const step = getStepDefinition(type);
      expect(step, `${type} should be defined`).toBeDefined();
      expect(step!.supervised, `${type} should be supervised`).toBe(true);
      const outcome = step!.params.find(p => p.name === 'outcome');
      expect(outcome, `${type} should have outcome param`).toBeDefined();
      expect(outcome!.required, `${type} outcome param should be required`).toBe(true);
      expect(step!.description.length, `${type} description length`).toBeGreaterThan(30);
    }
  });

  it('new causal step params match real signatures', () => {
    // Spot-check critical params against the actual method signatures.
    const checks: Array<[string, string[]]> = [
      ['step_select_transfer_entropy', ['k', 'embedding_dim', 'delay', 'significance_level', 'n_permutations']],
      ['step_select_causal_impact', ['intervention_index', 'prior_level_sd', 'n_samples']],
      ['step_select_ccm', ['embedding_dim', 'tau']],
      ['step_select_ci_tests', ['alpha', 'conditioning_set_size']],
      ['step_select_ges', ['score_type', 'max_parents']],
      ['step_select_dynotears', ['max_lag', 'lambda_1', 'lambda_2', 'max_iter']],
      ['step_select_dowhy', ['method']],
      ['step_select_iv', ['treatment_col', 'min_f_stat']],
    ];
    for (const [type, expectedParams] of checks) {
      const step = getStepDefinition(type);
      expect(step, `${type} should be defined`).toBeDefined();
      const got = new Set(step!.params.map(p => p.name));
      for (const param of expectedParams) {
        expect(got.has(param), `${type} should have param '${param}'`).toBe(true);
      }
    }
  });

  it('all new causal steps are in the Causal Selection category', () => {
    const causalTypes = new Set(getStepsByCategory('Causal Selection').map(s => s.type));
    for (const type of NEW_CAUSAL_STEP_TYPES) {
      expect(causalTypes.has(type), `Causal Selection category should include ${type}`).toBe(true);
    }
  });

  // ---------------------------------------------------------------------------
  // 6. No duplicate step types
  // ---------------------------------------------------------------------------

  it('has no duplicate step types', () => {
    const types = ALL_STEPS.map(s => s.type);
    const uniqueTypes = new Set(types);
    expect(types.length).toBe(uniqueTypes.size);
  });

  it('every catalog type is a non-empty string', () => {
    for (const step of ALL_STEPS) {
      expect(typeof step.type).toBe('string');
      expect(step.type.length).toBeGreaterThan(0);
      expect(step.type.startsWith('step_')).toBe(true);
    }
  });

  // ---------------------------------------------------------------------------
  // 7. Helper functions work correctly
  // ---------------------------------------------------------------------------

  it('getStepDefinition returns correct step for valid type', () => {
    const step = getStepDefinition('step_rolling');
    expect(step).toBeDefined();
    expect(step!.type).toBe('step_rolling');
    expect(step!.category).toBe('Time Series');
  });

  it('getStepDefinition returns undefined for unknown type', () => {
    const step = getStepDefinition('step_nonexistent');
    expect(step).toBeUndefined();
  });

  it('getStepsByCategory returns correct steps', () => {
    const tsSteps = getStepsByCategory('Time Series');
    expect(tsSteps.length).toBeGreaterThan(0);
    expect(tsSteps.every(s => s.category === 'Time Series')).toBe(true);
  });

  // ---------------------------------------------------------------------------
  // 8. STEP_CATEGORIES covers every step in ALL_STEPS
  // ---------------------------------------------------------------------------

  it('every step in ALL_STEPS is covered by STEP_CATEGORIES', () => {
    const categorisedTypes = new Set(
      STEP_CATEGORIES.flatMap(cat => cat.steps.map(s => s.type))
    );
    const uncategorised = ALL_STEPS.filter(s => !categorisedTypes.has(s.type));
    expect(uncategorised).toEqual([]);
  });

  it('TOTAL_STEP_COUNT matches ALL_STEPS length', () => {
    expect(TOTAL_STEP_COUNT).toBe(ALL_STEPS.length);
  });

  it('offers every generated catalog step, and stamps supervised when the catalog says so', () => {
    for (const row of CATALOG_STEPS) {
      const step = getStepDefinition(row.name);
      expect(step, row.name).toBeDefined();
      if (row.supervised) {
        expect(step!.supervised, row.name).toBe(true);
      }
    }
  });

  // ---------------------------------------------------------------------------
  // 9. Step count sanity check
  // ---------------------------------------------------------------------------

  it('has at least 60 steps (library has 119 step classes)', () => {
    expect(ALL_STEPS.length).toBeGreaterThanOrEqual(60);
  });

  // ---------------------------------------------------------------------------
  // 10. Step_normalize requires explicit column selector
  // ---------------------------------------------------------------------------

  it('step_normalize selects numeric PREDICTORS (never the outcome — leak fix)', () => {
    const step = getStepDefinition('step_normalize');
    expect(step).toBeDefined();
    expect(step!.columnSelector).toBeDefined();
    // Must be all_numeric_predictors (NOT all_numeric): scaling the outcome
    // leaks/corrupts the target. Same fix as the library StepNormalize default.
    expect(step!.columnSelector).toBe('all_numeric_predictors');
  });

  it('value-scaling steps (center/scale/range) also exclude the outcome', () => {
    for (const t of ['step_center', 'step_scale', 'step_range']) {
      const step = getStepDefinition(t);
      expect(step, t).toBeDefined();
      expect(step!.columnSelector, t).toBe('all_numeric_predictors');
    }
  });

  // ---------------------------------------------------------------------------
  // 11. Explicitly unsupported steps (raise ValueError in executor) are disabled
  // ---------------------------------------------------------------------------

  const DISABLED_STEP_TYPES = [
    // step_target replaced by active step_target_encode — no longer disabled
    // step_bin now maps to step_discretize — no longer disabled
    'step_sample',   // row sampling — no Python backend, raises ValueError
    'step_filter',   // row filtering — no Python backend, raises ValueError
    'step_slice',    // row slicing — no Python backend, raises ValueError
    'step_arrange',  // row sorting — no Python backend, raises ValueError
    'step_shuffle',  // row shuffling — no Python backend, raises ValueError
  ];

  it('all explicitly unsupported steps have disabled=true', () => {
    for (const type of DISABLED_STEP_TYPES) {
      const step = getStepDefinition(type);
      expect(step, `${type} should be defined`).toBeDefined();
      expect(step!.disabled, `${type} should have disabled=true`).toBe(true);
    }
  });

  it('all unsupported step descriptions start with "[Not available]"', () => {
    for (const type of DISABLED_STEP_TYPES) {
      const step = getStepDefinition(type);
      expect(step, `${type} should be defined`).toBeDefined();
      expect(
        step!.description.startsWith('[Not available]'),
        `${type} description should start with "[Not available]" but got: "${step!.description}"`
      ).toBe(true);
    }
  });

  it('enabled steps do not have disabled=true', () => {
    // Spot-check well-known working steps
    const enabledTypes = [
      'step_normalize', 'step_lag', 'step_dummy', 'step_pca',
      'step_naomit', 'step_rm', 'step_corr',
    ];
    for (const type of enabledTypes) {
      const step = getStepDefinition(type);
      expect(step, `${type} should be defined`).toBeDefined();
      expect(step!.disabled, `${type} should not be disabled`).toBeFalsy();
    }
  });

  // ---------------------------------------------------------------------------
  // 12. I13 — PM-02..05 field/description alignment + dead 'delay' field removal
  // ---------------------------------------------------------------------------

  // step_permutation_entropy(columns, window, order, normalize, date_col,
  // group_col, prefix) — the library has NO 'delay' param. The old UI 'delay'
  // field was silently dropped by the backend executor (it forwards only
  // order/window). Removing it prevents users configuring a no-op knob.
  it('step_permutation_entropy has NO dead "delay" param (not in library signature)', () => {
    const step = getStepDefinition('step_permutation_entropy');
    expect(step).toBeDefined();
    expect(step!.params.find(p => p.name === 'delay')).toBeUndefined();
  });

  it('step_permutation_entropy keeps the library-backed "order" param', () => {
    const step = getStepDefinition('step_permutation_entropy');
    expect(step).toBeDefined();
    const order = step!.params.find(p => p.name === 'order');
    expect(order).toBeDefined();
    expect(order!.default).toBe(3);
  });

  // PM-02: step_dt_features(outcome, columns, ...) — outcome is a required
  // positional arg supplied by the backend from the formula. The UI cannot let
  // users add new params here, so the requirement must be surfaced in the text.
  it('step_dt_features description notes the required outcome (supervised)', () => {
    const step = getStepDefinition('step_dt_features');
    expect(step).toBeDefined();
    expect(step!.supervised).toBe(true);
    expect(step!.description.toLowerCase()).toContain('outcome');
  });

  // PM-03: step_dt_discretiser(outcome, columns, ...) — same outcome contract.
  it('step_dt_discretiser description notes the required outcome (supervised)', () => {
    const step = getStepDefinition('step_dt_discretiser');
    expect(step).toBeDefined();
    expect(step!.supervised).toBe(true);
    expect(step!.description.toLowerCase()).toContain('outcome');
  });

  // PM-04: step_weight_time_decay(date_col, decay_rate, ...) — date_col is a
  // required positional arg (from the date role); the UI 'decay' field maps to
  // the library 'decay_rate'. Both facts must be visible in the descriptions.
  it('step_weight_time_decay description notes the required date column', () => {
    const step = getStepDefinition('step_weight_time_decay');
    expect(step).toBeDefined();
    expect(step!.description.toLowerCase()).toContain('date');
    const decay = step!.params.find(p => p.name === 'decay');
    expect(decay).toBeDefined();
    expect(decay!.description?.toLowerCase()).toContain('decay_rate');
  });

  // PM-05: step_clean_anomalies(date_column, value_columns, ...) — date_column
  // is a required positional arg (from the date role).
  it('step_clean_anomalies description notes the required date column', () => {
    const step = getStepDefinition('step_clean_anomalies');
    expect(step).toBeDefined();
    expect(step!.description.toLowerCase()).toContain('date');
  });
});
