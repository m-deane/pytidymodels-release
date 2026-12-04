/**
 * Workflow Templates
 * Pre-configured recipe and model combinations for common use cases
 */

import type { RecipeConfig, ModelConfig } from '../store/workflowStore';

export interface WorkflowTemplate {
  id: string;
  name: string;
  description: string;
  category: 'beginner' | 'time-series' | 'ml' | 'advanced' | 'custom';
  difficulty: 'easy' | 'medium' | 'hard';
  recipes: Omit<RecipeConfig, 'id'>[];
  models: Omit<ModelConfig, 'id'>[];
  tags: string[];
  /** I8: Expected data characteristics for this template */
  bestFor?: string;
  /** I8: Rough execution time estimate for 1000 rows */
  estimatedTime?: string;
  /** I8: What outputs/metrics this template produces */
  expectedOutputs?: string;
}

// ============================================
// Template Definitions
// ============================================

export const WORKFLOW_TEMPLATES: WorkflowTemplate[] = [
  // Beginner Templates
  {
    id: 'quick-start-linear',
    name: 'Quick Start: Linear Regression',
    description: 'Simple linear regression with basic preprocessing. Great for getting started.',
    category: 'beginner',
    difficulty: 'easy',
    tags: ['beginner', 'linear', 'quick'],
    bestFor: 'Tabular data with numeric predictors',
    estimatedTime: '~10s for 1000 rows',
    expectedOutputs: 'RMSE, MAE, R2; coefficients with p-values',
    recipes: [
      {
        name: 'Basic Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-normalize',
            type: 'step_normalize',
            name: 'Normalize',
            category: 'Normalization',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Linear Regression',
        type: 'linear_reg',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
    ],
  },
  {
    id: 'quick-start-tree',
    name: 'Quick Start: Decision Tree',
    description: 'Decision tree with default settings. Easy to interpret results.',
    category: 'beginner',
    difficulty: 'easy',
    tags: ['beginner', 'tree', 'interpretable'],
    bestFor: 'Any tabular data; handles missing values',
    estimatedTime: '~5s for 1000 rows',
    expectedOutputs: 'RMSE, MAE, R2; feature importances',
    recipes: [
      {
        name: 'Basic Recipe',
        formula: 'outcome ~ .',
        steps: [],
      },
    ],
    models: [
      {
        name: 'Decision Tree',
        type: 'decision_tree',
        engine: 'sklearn',
        params: [
          { name: 'max_depth', value: 10, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  // Time Series Templates
  {
    id: 'ts-arima-basic',
    name: 'Time Series: ARIMA',
    description: 'Classic ARIMA model for univariate time series forecasting.',
    category: 'time-series',
    difficulty: 'easy',
    tags: ['time-series', 'arima', 'forecasting'],
    bestFor: 'Time series with date column; daily/weekly/monthly frequency',
    estimatedTime: '~15s for 1000 rows',
    expectedOutputs: 'RMSE, MAE, MAPE; forecast with confidence intervals',
    recipes: [
      {
        name: 'Time Series Recipe',
        formula: 'outcome ~ .',
        steps: [],
      },
    ],
    models: [
      {
        name: 'ARIMA',
        type: 'arima_reg',
        engine: 'statsmodels',
        params: [
          { name: 'p', value: 1, tune: true, tuneRange: [0, 5] },
          { name: 'd', value: 1, tune: false },
          { name: 'q', value: 1, tune: true, tuneRange: [0, 5] },
        ],
        enabled: true,
      },
    ],
  },
  {
    id: 'ts-prophet',
    name: 'Time Series: Prophet',
    description: 'Facebook Prophet for time series with seasonality and holidays.',
    category: 'time-series',
    difficulty: 'easy',
    tags: ['time-series', 'prophet', 'seasonality'],
    bestFor: 'Time series with strong seasonality; daily frequency works best',
    estimatedTime: '~20s for 1000 rows',
    expectedOutputs: 'RMSE, MAE, MAPE; trend/seasonality decomposition',
    recipes: [
      {
        name: 'Prophet Recipe',
        formula: 'outcome ~ .',
        steps: [],
      },
    ],
    models: [
      {
        name: 'Prophet',
        type: 'prophet_reg',
        engine: 'prophet',
        params: [
          { name: 'seasonality_mode', value: 'multiplicative', tune: false },
          { name: 'changepoint_prior_scale', value: 0.05, tune: true, tuneRange: [0.001, 0.5] },
        ],
        enabled: true,
      },
    ],
  },
  {
    id: 'ts-with-lags',
    name: 'Time Series: Lag Features + XGBoost',
    description: 'Machine learning approach to time series with engineered lag features.',
    category: 'time-series',
    difficulty: 'medium',
    tags: ['time-series', 'xgboost', 'feature-engineering'],
    bestFor: 'Time series with multiple numeric features; 100+ rows recommended',
    estimatedTime: '~30s for 1000 rows (with tuning)',
    expectedOutputs: 'RMSE, MAE, R2; feature importances, SHAP values',
    recipes: [
      {
        name: 'Lag Feature Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag-1',
            type: 'step_lag',
            name: 'Lag Features',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1' },
            enabled: true,
          },
          {
            id: 'step-lag-7',
            type: 'step_lag',
            name: 'Weekly Lag',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lag: 7 },
            enabled: true,
          },
          {
            id: 'step-normalize',
            type: 'step_normalize',
            name: 'Normalize',
            category: 'Normalization',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'n_estimators', value: 100, tune: true, tuneRange: [50, 500] },
          { name: 'max_depth', value: 6, tune: true, tuneRange: [3, 10] },
          { name: 'learning_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3] },
        ],
        enabled: true,
      },
    ],
  },

  // ML Templates
  {
    id: 'ml-random-forest',
    name: 'ML: Random Forest Ensemble',
    description: 'Robust random forest with feature normalization.',
    category: 'ml',
    difficulty: 'medium',
    tags: ['ml', 'ensemble', 'random-forest'],
    bestFor: 'Tabular data with numeric/categorical features; handles missing values',
    estimatedTime: '~20s for 1000 rows (with tuning)',
    expectedOutputs: 'RMSE, MAE, R2; feature importances, SHAP values',
    recipes: [
      {
        name: 'ML Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-impute',
            type: 'step_impute_median',
            name: 'Impute Missing',
            category: 'Imputation',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Random Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [
          { name: 'n_estimators', value: 100, tune: true, tuneRange: [50, 500] },
          { name: 'max_depth', value: 10, tune: true, tuneRange: [5, 30] },
          { name: 'min_samples_split', value: 2, tune: false },
        ],
        enabled: true,
      },
    ],
  },
  {
    id: 'ml-gradient-boosting',
    name: 'ML: Gradient Boosting Comparison',
    description: 'Compare XGBoost, LightGBM, and CatBoost side by side.',
    category: 'ml',
    difficulty: 'medium',
    tags: ['ml', 'boosting', 'comparison'],
    bestFor: 'Tabular data with 100+ rows; best for structured data',
    estimatedTime: '~1 min for 1000 rows (3 models with tuning)',
    expectedOutputs: 'RMSE, MAE, R2 per engine; side-by-side comparison',
    recipes: [
      {
        name: 'Boosting Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-impute',
            type: 'step_impute_median',
            name: 'Impute Missing',
            category: 'Imputation',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'n_estimators', value: 100, tune: true, tuneRange: [50, 300] },
          { name: 'max_depth', value: 6, tune: true, tuneRange: [3, 10] },
          { name: 'learning_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3] },
        ],
        enabled: true,
      },
      {
        name: 'LightGBM',
        type: 'boost_tree',
        engine: 'lightgbm',
        params: [
          { name: 'n_estimators', value: 100, tune: true, tuneRange: [50, 300] },
          { name: 'max_depth', value: 6, tune: true, tuneRange: [3, 10] },
          { name: 'learning_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3] },
        ],
        enabled: true,
      },
      {
        name: 'CatBoost',
        type: 'boost_tree',
        engine: 'catboost',
        params: [
          { name: 'n_estimators', value: 100, tune: true, tuneRange: [50, 300] },
          { name: 'max_depth', value: 6, tune: true, tuneRange: [3, 10] },
          { name: 'learning_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3] },
        ],
        enabled: true,
      },
    ],
  },

  // Advanced Templates
  {
    id: 'advanced-full-comparison',
    name: 'Advanced: Full Model Comparison',
    description: 'Compare 5 model types with comprehensive preprocessing. For thorough analysis.',
    category: 'advanced',
    difficulty: 'hard',
    tags: ['advanced', 'comparison', 'comprehensive'],
    bestFor: 'Time series data with date column and multiple features',
    estimatedTime: '~2-5 min for 1000 rows (5 models with tuning)',
    expectedOutputs: 'Full metric suite; coefficients; SHAP; model ranking',
    recipes: [
      {
        name: 'Full Feature Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-impute',
            type: 'step_impute_median',
            name: 'Impute Missing',
            category: 'Imputation',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
          {
            id: 'step-normalize',
            type: 'step_normalize',
            name: 'Normalize',
            category: 'Normalization',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
          {
            id: 'step-lag-1',
            type: 'step_lag',
            name: 'Lag 1',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1' },
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Linear Regression',
        type: 'linear_reg',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
      {
        name: 'Random Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [
          { name: 'n_estimators', value: 100, tune: true, tuneRange: [50, 200] },
          { name: 'max_depth', value: 10, tune: true, tuneRange: [5, 20] },
        ],
        enabled: true,
      },
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'n_estimators', value: 100, tune: true, tuneRange: [50, 200] },
          { name: 'max_depth', value: 6, tune: true, tuneRange: [3, 10] },
        ],
        enabled: true,
      },
      {
        name: 'ARIMA',
        type: 'arima_reg',
        engine: 'statsmodels',
        params: [
          { name: 'p', value: 1, tune: true, tuneRange: [0, 3] },
          { name: 'd', value: 1, tune: false },
          { name: 'q', value: 1, tune: true, tuneRange: [0, 3] },
        ],
        enabled: true,
      },
      {
        name: 'Prophet',
        type: 'prophet_reg',
        engine: 'prophet',
        params: [],
        enabled: true,
      },
    ],
  },
  {
    id: 'advanced-hybrid',
    name: 'Advanced: Hybrid Time Series',
    description: 'Combines ARIMA with XGBoost for capturing both linear and non-linear patterns.',
    category: 'advanced',
    difficulty: 'hard',
    tags: ['advanced', 'hybrid', 'time-series'],
    bestFor: 'Time series with both trend and non-linear components; date column required',
    estimatedTime: '~1-2 min for 1000 rows',
    expectedOutputs: 'RMSE, MAE, MAPE; hybrid forecast with ARIMA+XGBoost residuals',
    recipes: [
      {
        name: 'Hybrid Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag-1',
            type: 'step_lag',
            name: 'Lag Features',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1' },
            enabled: true,
          },
          {
            id: 'step-date',
            type: 'step_date',
            name: 'Date Features',
            category: 'Time Series',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'ARIMA + XGBoost Hybrid',
        type: 'arima_boost',
        engine: 'hybrid_arima_xgboost',
        params: [
          { name: 'non_seasonal_ar', value: 1, tune: true, tuneRange: [0, 3] },
          { name: 'non_seasonal_differences', value: 1, tune: false },
          { name: 'non_seasonal_ma', value: 1, tune: true, tuneRange: [0, 3] },
          { name: 'trees', value: 100, tune: true, tuneRange: [50, 200] },
        ],
        enabled: true,
      },
    ],
  },

  // Nested/Global Modeling
  {
    id: 'nested-per-group',
    name: 'Per-Group Time Series',
    description: 'Fit separate models per group with time series preprocessing. Ideal for multi-store/multi-product forecasting.',
    category: 'time-series',
    difficulty: 'medium',
    tags: ['nested', 'grouped', 'time-series', 'per-group'],
    bestFor: 'Grouped/panel data with date and group columns (e.g., multi-store)',
    estimatedTime: '~30s-2 min per group (depends on group count)',
    expectedOutputs: 'RMSE, MAE per group; per-group forecasts and comparisons',
    recipes: [
      {
        name: 'Time Series Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag',
            type: 'step_lag',
            name: 'Lag Features',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1' },
            enabled: true,
          },
          {
            id: 'step-rolling',
            type: 'step_rolling',
            name: 'Rolling Stats',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { window: 7, stats: 'mean,std', closed: 'left' },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [],
        enabled: true,
      },
      {
        name: 'Random Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
    ],
  },

  // Bayesian Workflow
  {
    id: 'bayesian-regression',
    name: 'Bayesian Regression',
    description: 'Bayesian linear regression with PyMC. Get posterior distributions and credible intervals for coefficients.',
    category: 'advanced',
    difficulty: 'hard',
    tags: ['bayesian', 'pymc', 'uncertainty', 'credible-intervals'],
    bestFor: 'Small-medium datasets where uncertainty quantification matters',
    estimatedTime: '~1-3 min for 1000 rows (MCMC sampling)',
    expectedOutputs: 'Posterior distributions; credible intervals; convergence diagnostics',
    recipes: [
      {
        name: 'Standard Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-normalize',
            type: 'step_normalize',
            name: 'Normalize',
            category: 'Normalization',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Bayesian Poisson',
        type: 'poisson_bayes',
        engine: 'pymc',
        params: [
          { name: 'draws', value: 1000, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  // Financial Technical Analysis
  {
    id: 'financial-technical',
    name: 'Financial Technical Analysis',
    description: 'Technical indicators (MACD, RSI, Bollinger Bands) with gradient boosting for financial time series.',
    category: 'advanced',
    difficulty: 'hard',
    tags: ['financial', 'technical-analysis', 'indicators', 'trading'],
    bestFor: 'Financial time series with OHLCV data; daily frequency',
    estimatedTime: '~30s-1 min for 1000 rows',
    expectedOutputs: 'RMSE, MAE; technical indicator features; SHAP analysis',
    recipes: [
      {
        name: 'Technical Analysis Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-oscillators',
            type: 'step_oscillators',
            name: 'Oscillators (MACD + RSI)',
            category: 'Financial',
            columns: 'all_numeric_predictors',
            params: { indicators: 'macd,rsi', fast_period: 12, slow_period: 26, signal_period: 9, rsi_window: 14 },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'LightGBM',
        type: 'boost_tree',
        engine: 'lightgbm',
        params: [],
        enabled: true,
      },
    ],
  },

  // Conformal Prediction
  {
    id: 'conformal-prediction',
    name: 'Conformal Prediction Intervals',
    description: 'Get distribution-free prediction intervals with coverage guarantees using conformal prediction.',
    category: 'advanced',
    difficulty: 'medium',
    tags: ['conformal', 'uncertainty', 'prediction-intervals', 'coverage'],
    recipes: [
      {
        name: 'Standard Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-normalize',
            type: 'step_normalize',
            name: 'Normalize',
            category: 'Normalization',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
          {
            id: 'step-corr',
            type: 'step_corr',
            name: 'Remove Correlated',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { threshold: 0.9 },
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Random Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [],
        enabled: true,
      },
    ],
  },

  // ============================================
  // BE10: New Templates
  // ============================================

  // Template: Monthly Time Series
  {
    id: 'ts-monthly-seasonal',
    name: 'Monthly Time Series Forecasting',
    description: 'ARIMA, Prophet, and ETS for monthly time series with seasonal decomposition features. Ideal for business KPIs, revenue, and demand.',
    category: 'time-series',
    difficulty: 'medium',
    tags: ['time-series', 'monthly', 'seasonal', 'arima', 'prophet', 'ets'],
    bestFor: 'Monthly frequency data with clear seasonality (12+ months of history)',
    estimatedTime: '~1-2 min for 1000 rows (3 models)',
    expectedOutputs: 'RMSE, MAE, MAPE per model; seasonal decomposition; forecast comparison',
    recipes: [
      {
        name: 'Monthly Seasonal Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-fourier',
            type: 'step_fourier',
            name: 'Fourier Features',
            category: 'Time Series',
            columns: 'all_predictors',
            params: { period: 12, K: 4 },
            enabled: true,
          },
          {
            id: 'step-lag-12',
            type: 'step_lag',
            name: 'Yearly Lag',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '12' },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'ARIMA (auto)',
        type: 'arima_reg',
        engine: 'auto_arima',
        params: [
          { name: 'seasonal_period', value: 12, tune: false },
        ],
        enabled: true,
      },
      {
        name: 'Prophet',
        type: 'prophet_reg',
        engine: 'prophet',
        params: [
          { name: 'seasonality_mode', value: 'multiplicative', tune: false },
        ],
        enabled: true,
      },
      {
        name: 'ETS',
        type: 'exp_smoothing',
        engine: 'statsmodels',
        params: [
          { name: 'seasonal_period', value: 12, tune: false },
          { name: 'season', value: 'additive', tune: false },
          { name: 'trend', value: 'additive', tune: false },
        ],
        enabled: true,
      },
    ],
  },

  // Template: Daily High-Frequency
  {
    id: 'ts-daily-high-freq',
    name: 'Daily High-Frequency Forecasting',
    description: 'ML-driven approach to daily time series with lag, rolling, and date features. Combines XGBoost and LightGBM for robust daily predictions.',
    category: 'time-series',
    difficulty: 'medium',
    tags: ['time-series', 'daily', 'high-frequency', 'feature-engineering'],
    bestFor: 'Daily data with 90+ days of history; works well with exogenous features',
    estimatedTime: '~30s-1 min for 1000 rows (2 models with features)',
    expectedOutputs: 'RMSE, MAE, R2; feature importances; daily forecast',
    recipes: [
      {
        name: 'Daily Feature Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag-1',
            type: 'step_lag',
            name: 'Lag 1 Day',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1' },
            enabled: true,
          },
          {
            id: 'step-lag-7',
            type: 'step_lag',
            name: 'Lag 7 Days',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '7' },
            enabled: true,
          },
          {
            id: 'step-rolling-7',
            type: 'step_rolling',
            name: 'Rolling 7-Day Stats',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { window: 7, stats: 'mean,std', closed: 'left' },
            enabled: true,
          },
          {
            id: 'step-rolling-28',
            type: 'step_rolling',
            name: 'Rolling 28-Day Mean',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { window: 28, stats: 'mean', closed: 'left' },
            enabled: true,
          },
          {
            id: 'step-date',
            type: 'step_date',
            name: 'Date Features',
            category: 'Time Series',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'trees', value: 500, tune: true, tuneRange: [100, 1000] },
          { name: 'tree_depth', value: 6, tune: true, tuneRange: [3, 10] },
          { name: 'learn_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3] },
        ],
        enabled: true,
      },
      {
        name: 'LightGBM',
        type: 'boost_tree',
        engine: 'lightgbm',
        params: [
          { name: 'trees', value: 500, tune: true, tuneRange: [100, 1000] },
          { name: 'tree_depth', value: 6, tune: true, tuneRange: [3, 10] },
          { name: 'learn_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3] },
        ],
        enabled: true,
      },
    ],
  },

  // Template: Grouped/Panel Data
  {
    id: 'grouped-panel-ts',
    name: 'Grouped/Panel Time Series',
    description: 'Per-group models with group-aware recipe preprocessing. Use with nested fit mode for multi-store, multi-product, or multi-region forecasting.',
    category: 'time-series',
    difficulty: 'hard',
    tags: ['grouped', 'panel', 'nested', 'per-group', 'time-series'],
    bestFor: 'Data with group column (store, product, region) and 30+ rows per group',
    estimatedTime: '~1-3 min (depends on number of groups and group sizes)',
    expectedOutputs: 'Per-group RMSE, MAE; per-group forecasts; group comparison',
    recipes: [
      {
        name: 'Panel Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag-1',
            type: 'step_lag',
            name: 'Lag 1',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1' },
            enabled: true,
          },
          {
            id: 'step-lag-7',
            type: 'step_lag',
            name: 'Lag 7',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '7' },
            enabled: true,
          },
          {
            id: 'step-rolling',
            type: 'step_rolling',
            name: 'Rolling 7-Period Stats',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { window: 7, stats: 'mean,std', closed: 'left' },
            enabled: true,
          },
          {
            id: 'step-normalize',
            type: 'step_normalize',
            name: 'Normalize',
            category: 'Normalization',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Random Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [
          { name: 'trees', value: 100, tune: false },
          { name: 'min_n', value: 5, tune: false },
        ],
        enabled: true,
      },
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'trees', value: 200, tune: false },
          { name: 'tree_depth', value: 6, tune: false },
          { name: 'learn_rate', value: 0.1, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  // Template: Feature-Rich Tabular Regression
  {
    id: 'ml-feature-rich-tabular',
    name: 'Feature-Rich Tabular Regression',
    description: 'Linear, Random Forest, and XGBoost with full feature preprocessing: imputation, normalization, encoding, and correlation filtering.',
    category: 'ml',
    difficulty: 'medium',
    tags: ['ml', 'tabular', 'feature-engineering', 'preprocessing', 'comparison'],
    bestFor: 'Tabular data with mixed numeric/categorical features; moderate to large datasets',
    estimatedTime: '~30s-2 min for 1000 rows (3 models with preprocessing)',
    expectedOutputs: 'RMSE, MAE, R2 per model; feature importances; model ranking',
    recipes: [
      {
        name: 'Full Preprocessing Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-impute-median',
            type: 'step_impute_median',
            name: 'Impute Numeric',
            category: 'Imputation',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
          {
            id: 'step-impute-mode',
            type: 'step_impute_mode',
            name: 'Impute Categorical',
            category: 'Imputation',
            columns: 'all_nominal',
            params: {},
            enabled: true,
          },
          {
            id: 'step-dummy',
            type: 'step_dummy',
            name: 'One-Hot Encoding',
            category: 'Encoding',
            columns: 'all_nominal',
            params: { one_hot: false },
            enabled: true,
          },
          {
            id: 'step-corr',
            type: 'step_corr',
            name: 'Remove Highly Correlated',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { threshold: 0.9 },
            enabled: true,
          },
          {
            id: 'step-normalize',
            type: 'step_normalize',
            name: 'Normalize',
            category: 'Normalization',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Linear Regression',
        type: 'linear_reg',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
      {
        name: 'Random Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [
          { name: 'trees', value: 200, tune: true, tuneRange: [50, 500] },
          { name: 'min_n', value: 5, tune: true, tuneRange: [1, 20] },
        ],
        enabled: true,
      },
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'trees', value: 300, tune: true, tuneRange: [100, 800] },
          { name: 'tree_depth', value: 6, tune: true, tuneRange: [3, 10] },
          { name: 'learn_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3] },
        ],
        enabled: true,
      },
    ],
  },

  // Template: Quick Baseline Comparison
  {
    id: 'baseline-quick-comparison',
    name: 'Quick Baseline Comparison',
    description: 'Null model, naive, and linear regression for fast benchmarking. Use this first to establish baselines before trying complex models.',
    category: 'beginner',
    difficulty: 'easy',
    tags: ['beginner', 'baseline', 'benchmark', 'quick', 'comparison'],
    bestFor: 'Any data -- always run this first to set a baseline for comparison',
    estimatedTime: '~5-10s for 1000 rows (3 simple models)',
    expectedOutputs: 'RMSE, MAE, R2 for each baseline; helps set expectations for complex models',
    recipes: [
      {
        name: 'Minimal Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-impute',
            type: 'step_impute_median',
            name: 'Impute Missing',
            category: 'Imputation',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Null Model (Mean)',
        type: 'null_model',
        engine: 'parsnip',
        params: [
          { name: 'strategy', value: 'mean', tune: false },
        ],
        enabled: true,
      },
      {
        name: 'Naive (Last Value)',
        type: 'naive_reg',
        engine: 'parsnip',
        params: [
          { name: 'strategy', value: 'naive', tune: false },
        ],
        enabled: true,
      },
      {
        name: 'Linear Regression',
        type: 'linear_reg',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
    ],
  },

  // Template: Advanced Boosting Ensemble
  {
    id: 'ml-advanced-boosting',
    name: 'Advanced Boosting Ensemble',
    description: 'XGBoost, LightGBM, and CatBoost with extensive tuning parameters. Best for structured tabular data where prediction accuracy is paramount.',
    category: 'ml',
    difficulty: 'hard',
    tags: ['ml', 'boosting', 'ensemble', 'tuning', 'xgboost', 'lightgbm', 'catboost'],
    bestFor: 'Tabular data with 500+ rows; structured features; when accuracy matters most',
    estimatedTime: '~2-5 min for 1000 rows (3 models with extensive tuning)',
    expectedOutputs: 'RMSE, MAE, R2 per engine; detailed parameter sensitivity; feature importances',
    recipes: [
      {
        name: 'Boosting Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-impute',
            type: 'step_impute_median',
            name: 'Impute Missing',
            category: 'Imputation',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
          {
            id: 'step-dummy',
            type: 'step_dummy',
            name: 'Encode Categoricals',
            category: 'Encoding',
            columns: 'all_nominal',
            params: { one_hot: false },
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'XGBoost (tuned)',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'trees', value: 500, tune: true, tuneRange: [200, 2000] },
          { name: 'tree_depth', value: 6, tune: true, tuneRange: [3, 12] },
          { name: 'learn_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3], tuneScale: 'log' },
          { name: 'min_n', value: 1, tune: true, tuneRange: [1, 15] },
          { name: 'sample_size', value: 0.8, tune: true, tuneRange: [0.5, 1.0] },
          { name: 'mtry', value: 0.8, tune: true, tuneRange: [0.5, 1.0] },
        ],
        enabled: true,
      },
      {
        name: 'LightGBM (tuned)',
        type: 'boost_tree',
        engine: 'lightgbm',
        params: [
          { name: 'trees', value: 500, tune: true, tuneRange: [200, 2000] },
          { name: 'tree_depth', value: 6, tune: true, tuneRange: [3, 12] },
          { name: 'learn_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3], tuneScale: 'log' },
          { name: 'min_n', value: 1, tune: true, tuneRange: [1, 15] },
          { name: 'sample_size', value: 0.8, tune: true, tuneRange: [0.5, 1.0] },
        ],
        enabled: true,
      },
      {
        name: 'CatBoost (tuned)',
        type: 'boost_tree',
        engine: 'catboost',
        params: [
          { name: 'trees', value: 500, tune: true, tuneRange: [200, 2000] },
          { name: 'tree_depth', value: 6, tune: true, tuneRange: [3, 10] },
          { name: 'learn_rate', value: 0.1, tune: true, tuneRange: [0.01, 0.3], tuneScale: 'log' },
          { name: 'min_n', value: 1, tune: true, tuneRange: [1, 15] },
        ],
        enabled: true,
      },
    ],
  },

  // Template: Seasonal Decomposition Pipeline
  {
    id: 'ts-seasonal-decomposition',
    name: 'Seasonal Decomposition Pipeline',
    description: 'STL decomposition with Fourier features and ARIMA. Ideal for data with strong seasonal patterns that need to be modeled explicitly.',
    category: 'time-series',
    difficulty: 'medium',
    tags: ['time-series', 'seasonal', 'stl', 'decomposition', 'fourier'],
    bestFor: 'Time series with strong seasonality (weekly, monthly, yearly patterns)',
    estimatedTime: '~30s-1 min for 1000 rows (2 models)',
    expectedOutputs: 'RMSE, MAE, MAPE; trend/seasonal/residual decomposition; forecast',
    recipes: [
      {
        name: 'Seasonal Decomposition Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-fourier',
            type: 'step_fourier',
            name: 'Fourier Seasonal Terms',
            category: 'Time Series',
            columns: 'all_predictors',
            params: { period: 12, K: 4 },
            enabled: true,
          },
          {
            id: 'step-lag-1',
            type: 'step_lag',
            name: 'Lag 1',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1' },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'STL + ARIMA',
        type: 'stl_reg',
        engine: 'statsmodels',
        params: [
          { name: 'seasonal_period', value: 12, tune: false },
          { name: 'trend_deg', value: 1, tune: false },
          { name: 'seasonal_deg', value: 1, tune: false },
        ],
        enabled: true,
      },
      {
        name: 'ARIMA (seasonal)',
        type: 'arima_reg',
        engine: 'auto_arima',
        params: [
          { name: 'seasonal_period', value: 12, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  // ============================================
  // Time Series Feature Selection Templates
  // ============================================

  {
    id: 'ts-feature-select-stat-filter',
    name: 'TS Feature Selection: Statistical Filter',
    description:
      'Cheap univariate/statistical feature filtering for time series — VIF for multicollinearity, then a p-value significance filter. A fast first pass before expensive wrapper methods.',
    category: 'time-series',
    difficulty: 'medium',
    tags: ['time-series', 'feature-selection', 'vif', 'p-value', 'filter'],
    bestFor: 'Wide multivariate panels with many candidate lag/rolling features and a linear downstream model',
    estimatedTime: '~15-30s for 1000 rows',
    expectedOutputs: 'RMSE, MAE, R2; retained feature list; VIF/p-value diagnostics',
    recipes: [
      {
        name: 'Statistical Filter Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag',
            type: 'step_lag',
            name: 'Lag Features',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1,7,14' },
            enabled: true,
          },
          {
            id: 'step-rolling',
            type: 'step_rolling',
            name: 'Rolling Statistics',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { window: 7, stats: 'mean', closed: 'left' },
            enabled: true,
          },
          {
            id: 'step-vif',
            type: 'step_vif',
            name: 'VIF Filter',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { threshold: 10, method: 'standard' },
            enabled: true,
          },
          {
            id: 'step-pvalue',
            type: 'step_pvalue',
            name: 'P-Value Filter',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { threshold: 0.05, model_type: 'auto' },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Linear Regression',
        type: 'linear_reg',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
    ],
  },

  {
    id: 'ts-feature-select-model-importance',
    name: 'TS Feature Selection: Model-Based Importance',
    description:
      'VIF pre-filter followed by Boruta all-relevant feature importance — for tree/ensemble downstream models where interactions and nonlinearity matter more than linear significance.',
    category: 'time-series',
    difficulty: 'medium',
    tags: ['time-series', 'feature-selection', 'boruta', 'wrapper', 'model-based'],
    bestFor: 'Many candidate lag/rolling/date features feeding a tree-based model',
    estimatedTime: '~1-3 min for 1000 rows (Boruta is iterative)',
    expectedOutputs: 'RMSE, MAE, R2; retained feature list; feature importances',
    recipes: [
      {
        name: 'Model-Based Importance Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag',
            type: 'step_lag',
            name: 'Lag Features',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1,7,14' },
            enabled: true,
          },
          {
            id: 'step-rolling',
            type: 'step_rolling',
            name: 'Rolling Statistics',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { window: 7, stats: 'mean', closed: 'left' },
            enabled: true,
          },
          {
            id: 'step-vif',
            type: 'step_vif',
            name: 'VIF Filter',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { threshold: 10, method: 'standard' },
            enabled: true,
          },
          {
            id: 'step-boruta',
            type: 'step_boruta',
            name: 'Boruta Selection',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { max_iter: 100, perc: 100, alpha: 0.05 },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Random Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [
          { name: 'trees', value: 100, tune: false },
          { name: 'min_n', value: 5, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  {
    id: 'ts-feature-select-stability-robust',
    name: 'TS Feature Selection: Stability-Robust (Leak-Safe)',
    description:
      'Leakage-aware selection for autocorrelated series — block-permutation importance (preserves temporal dependence while breaking signal) followed by stability selection across rolling time-series CV folds. Slower but far more trustworthy out-of-sample than plain permutation importance on TS data.',
    category: 'time-series',
    difficulty: 'hard',
    tags: ['time-series', 'feature-selection', 'stability', 'block-permutation', 'leak-safe'],
    bestFor: 'Autocorrelated series where features should only be trusted if consistently important across rolling folds',
    estimatedTime: '~2-5 min for 1000 rows (rolling CV + repeated permutations)',
    expectedOutputs: 'RMSE, MAE, R2; features retained across >=70% of CV folds',
    recipes: [
      {
        name: 'Stability-Robust Selection Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag',
            type: 'step_lag',
            name: 'Lag Features',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1,7,14' },
            enabled: true,
          },
          {
            id: 'step-rolling',
            type: 'step_rolling',
            name: 'Rolling Statistics',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { window: 7, stats: 'mean', closed: 'left' },
            enabled: true,
          },
          {
            id: 'step-block-permutation',
            type: 'step_select_block_permutation',
            name: 'Block Permutation Selection',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { block_size: 'auto', n_repeats: 30, fdr_method: 'by', alpha: 0.10 },
            enabled: true,
          },
          {
            id: 'step-ts-stability',
            type: 'step_select_ts_stability',
            name: 'TS Stability Selection',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { cv_folds: 5, initial: 100, assess: 20, frequency_threshold: 0.7, top_n: 10, pool_mode: 'independent' },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'trees', value: 200, tune: false },
          { name: 'tree_depth', value: 6, tune: false },
          { name: 'learn_rate', value: 0.1, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  {
    id: 'ts-feature-select-panel',
    name: 'TS Feature Selection: Panel-Aware (Grouped)',
    description:
      "Group-aware lag/rolling construction followed by two-phase grouped selection — a global feature set across all groups, pruned per group. Set the Group By param on the lag/rolling steps and the Group Column on the selection step after loading if your group column differs from the workflow's configured group role.",
    category: 'time-series',
    difficulty: 'hard',
    tags: ['time-series', 'feature-selection', 'grouped', 'panel', 'nested'],
    bestFor: 'Multi-store/multi-product/multi-region panels with 30+ rows per group',
    estimatedTime: '~1-3 min (depends on group count)',
    expectedOutputs: 'RMSE, MAE, R2; global + per-group retained feature lists',
    recipes: [
      {
        name: 'Panel-Aware Selection Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag',
            type: 'step_lag',
            name: 'Lag Features (per-group)',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1,7,14' },
            enabled: true,
          },
          {
            id: 'step-rolling',
            type: 'step_rolling',
            name: 'Rolling Statistics (per-group)',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { window: 7, stats: 'mean', closed: 'left' },
            enabled: true,
          },
          {
            id: 'step-vif',
            type: 'step_vif',
            name: 'VIF Filter',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { threshold: 10, method: 'standard' },
            enabled: true,
          },
          {
            id: 'step-select-grouped',
            type: 'step_select_grouped',
            name: 'Grouped Selection (Panel)',
            category: 'Feature Selection',
            columns: 'all_numeric_predictors',
            params: { top_n: 10, pool_mode: 'pooled_then_prune', min_global_features: 3, min_local_features: 1 },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Random Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [
          { name: 'trees', value: 100, tune: false },
          { name: 'min_n', value: 5, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  // ============================================
  // Time Series Feature Engineering Templates
  // ============================================

  {
    id: 'ts-feature-engineer-calendar-seasonal',
    name: 'TS Feature Engineering: Calendar & Seasonality',
    description:
      'Deterministic calendar-arithmetic feature construction — date parts, holiday indicators, and Fourier seasonal terms — paired with a seasonal ARIMA model that consumes explicit seasonal structure well.',
    category: 'time-series',
    difficulty: 'easy',
    tags: ['time-series', 'feature-engineering', 'calendar', 'seasonality', 'fourier', 'holiday'],
    bestFor: 'Series with clear calendar-driven seasonality (weekly/yearly) and a model that benefits from explicit seasonal terms',
    estimatedTime: '~10-20s for 1000 rows',
    expectedOutputs: 'RMSE, MAE, R2; date/holiday/Fourier feature columns',
    recipes: [
      {
        name: 'Calendar & Seasonality Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-date',
            type: 'step_date',
            name: 'Date Features',
            category: 'Time Series',
            columns: 'all_predictors',
            params: { features: 'all' },
            enabled: true,
          },
          {
            id: 'step-holiday',
            type: 'step_holiday',
            name: 'Holiday Features',
            category: 'Time Series',
            columns: 'all_predictors',
            params: { country: 'US' },
            enabled: true,
          },
          {
            id: 'step-fourier',
            type: 'step_fourier',
            name: 'Fourier Features',
            category: 'Time Series',
            columns: 'all_predictors',
            params: { period: 365, K: 3 },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Auto ARIMA (seasonal)',
        type: 'arima_reg',
        engine: 'auto_arima',
        params: [
          { name: 'seasonal_period', value: 12, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  {
    id: 'ts-feature-engineer-rolling-windows',
    name: 'TS Feature Engineering: Rolling & EWM Windows',
    description:
      'Leak-safe trailing-window feature construction — rolling mean/std and exponentially-weighted moving statistics — paired with a random forest that can exploit multiple correlated window features without needing them linearly independent.',
    category: 'time-series',
    difficulty: 'medium',
    tags: ['time-series', 'feature-engineering', 'rolling', 'ewm', 'window', 'volatility'],
    bestFor: 'Noisy series where smoothed-level and local-volatility window features help a nonlinear model capture short-term dynamics',
    estimatedTime: '~15-30s for 1000 rows',
    expectedOutputs: 'RMSE, MAE, R2; rolling mean/std and EWM feature columns',
    recipes: [
      {
        name: 'Rolling & EWM Windows Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-rolling',
            type: 'step_rolling',
            name: 'Rolling Statistics',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { window: 7, stats: 'mean,std', closed: 'left' },
            enabled: true,
          },
          {
            id: 'step-ewm',
            type: 'step_ewm',
            name: 'Exponential Moving Average',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { span: 10, statistics: 'mean,std' },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Random Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [
          { name: 'trees', value: 200, tune: false },
          { name: 'min_n', value: 5, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  {
    id: 'ts-feature-engineer-stationarity',
    name: 'TS Feature Engineering: Stationarity & Decomposition',
    description:
      'ADF-driven stationarity transform followed by STL deseasonalization — removes trend and seasonal structure before fitting, which is exactly what a linear model needs to avoid biased coefficients on a non-stationary series.',
    category: 'time-series',
    difficulty: 'medium',
    tags: ['time-series', 'feature-engineering', 'stationarity', 'deseasonalize', 'adf', 'stl'],
    bestFor: 'Non-stationary series with trend and/or seasonality feeding a linear downstream model',
    estimatedTime: '~20-40s for 1000 rows (STL decomposition)',
    expectedOutputs: 'RMSE, MAE, R2; stationarity-transformed and deseasonalized feature columns',
    recipes: [
      {
        name: 'Stationarity & Decomposition Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-stationary',
            type: 'step_stationary',
            name: 'Stationarity Transform',
            category: 'Time Series',
            columns: 'all_numeric_predictors',
            params: { test: 'adf', max_diff: 2, alpha: 0.05, suffix: '_diff', keep_original: true },
            enabled: true,
          },
          {
            id: 'step-deseasonalize',
            type: 'step_deseasonalize',
            name: 'Deseasonalize',
            category: 'Time Series',
            columns: 'all_numeric_predictors',
            params: { period: 12, model: 'additive', method: 'stl' },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'Linear Regression',
        type: 'linear_reg',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
    ],
  },

  {
    id: 'ts-feature-engineer-anomaly-robust',
    name: 'TS Feature Engineering: Anomaly/Outlier Prep',
    description:
      'Hampel rolling-MAD despiking (leak-safe trailing window) followed by structural-break/regime detection — flags and cleans spikes and regime shifts before fitting, paired with a boosted-tree model for the remaining nonlinear structure.',
    category: 'time-series',
    difficulty: 'hard',
    tags: ['time-series', 'feature-engineering', 'hampel', 'anomaly', 'regime', 'robust'],
    bestFor: 'Series with occasional spikes or structural breaks feeding a boosted-tree model',
    estimatedTime: '~20-40s for 1000 rows',
    expectedOutputs: 'RMSE, MAE, R2; despiked columns and a regime indicator column',
    recipes: [
      {
        name: 'Anomaly/Outlier Prep Recipe',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-hampel',
            type: 'step_hampel',
            name: 'Hampel Despiker',
            category: 'Outlier Handling',
            columns: 'all_numeric_predictors',
            params: { window: 7, n_sigmas: 3.0, strategy: 'flag', center: false },
            enabled: true,
          },
          {
            id: 'step-detect-regime',
            type: 'step_detect_regime',
            name: 'Regime Detection',
            category: 'Time Series',
            columns: 'all_numeric_predictors',
            params: { model: 'l2', n_bkps: 3, penalty: 3.0, min_size: 10 },
            enabled: true,
          },
          {
            id: 'step-naomit',
            type: 'step_naomit',
            name: 'Remove NAs',
            category: 'Row Operations',
            columns: 'all_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'trees', value: 200, tune: false },
          { name: 'tree_depth', value: 6, tune: false },
          { name: 'learn_rate', value: 0.1, tune: false },
        ],
        enabled: true,
      },
    ],
  },

  // ============================================
  // Testing Templates: Quick Test & Full Test
  // ============================================

  // Quick Test: One representative step per category + linear_reg
  {
    id: 'quick-test',
    name: 'Quick Test: All Categories',
    description: 'One representative recipe step from each category with a linear model. Fast smoke test covering imputation, normalization, encoding, feature engineering, time series, dimension reduction, feature selection, outlier handling, and row operations.',
    category: 'advanced',
    difficulty: 'easy',
    tags: ['test', 'quick', 'all-categories', 'linear', 'smoke-test'],
    bestFor: 'Testing that all recipe step categories work with your data',
    estimatedTime: '~5-10s for 1000 rows',
    expectedOutputs: 'RMSE, MAE, R2; coefficients with p-values',
    recipes: [
      {
        name: 'Quick Test Recipe',
        formula: 'outcome ~ .',
        steps: [
          // Imputation
          { id: 'qt-impute', type: 'step_impute_median', name: 'Impute Median', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
          // Normalization
          { id: 'qt-normalize', type: 'step_normalize', name: 'Normalize', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
          // Encoding
          { id: 'qt-dummy', type: 'step_dummy', name: 'Dummy Variables', category: 'Encoding', columns: 'all_nominal', params: {}, enabled: true },
          // Feature Engineering
          { id: 'qt-poly', type: 'step_poly', name: 'Polynomial', category: 'Feature Engineering', columns: 'all_numeric_predictors', params: { degree: 2 }, enabled: true },
          // Time Series
          { id: 'qt-lag', type: 'step_lag', name: 'Lag 1,7', category: 'Time Series', columns: 'all_numeric', params: { lags: '1,7' }, enabled: true },
          // Feature Selection
          { id: 'qt-zv', type: 'step_zv', name: 'Zero Variance', category: 'Feature Selection', columns: 'all_predictors', params: {}, enabled: true },
          { id: 'qt-corr', type: 'step_corr', name: 'Correlation Filter', category: 'Feature Selection', columns: 'all_numeric_predictors', params: { threshold: 0.95 }, enabled: true },
          // Outlier Handling
          { id: 'qt-outlier', type: 'step_outlier', name: 'Outlier Detection', category: 'Outlier Handling', columns: 'all_numeric_predictors', params: { method: 'iqr', strategy: 'cap', factor: 1.5 }, enabled: true },
          // Row Operations (must be last)
          { id: 'qt-naomit', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
        ],
      },
    ],
    models: [
      {
        name: 'Linear Regression',
        type: 'linear_reg',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
    ],
  },

  // Full Test: One recipe per step × linear_reg — every step gets its own recipe
  {
    id: 'full-test',
    name: 'Full Test: All Recipe Steps',
    description: 'Comprehensive test with one recipe per recipe step, all crossed with a linear model. Tests every preprocessing step individually: 6 imputation, 9 normalization, 5 encoding, 7 feature engineering, 14 time series, 4 dimension reduction, 12 feature selection, 6 financial, and 3 outlier handling methods.',
    category: 'advanced',
    difficulty: 'hard',
    tags: ['test', 'full', 'comprehensive', 'all-steps', 'linear'],
    bestFor: 'Thorough testing of every recipe step with your data',
    estimatedTime: '~2-5 min for 1000 rows (66 recipes × 1 model)',
    expectedOutputs: 'RMSE, MAE, R2 per recipe; compare which preprocessing helps most',
    recipes: [
      // ── Imputation (6 recipes: one per numeric imputer, each with mode + indicate_na) ──
      { name: 'imp_mean', formula: 'outcome ~ .', steps: [
        { id: 'ft-im1-a', type: 'step_impute_mean', name: 'Impute Mean', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im1-b', type: 'step_impute_mode', name: 'Impute Mode', category: 'Imputation', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-im1-c', type: 'step_indicate_na', name: 'Indicate NA', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im1-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'imp_median', formula: 'outcome ~ .', steps: [
        { id: 'ft-im2-a', type: 'step_impute_median', name: 'Impute Median', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im2-b', type: 'step_impute_mode', name: 'Impute Mode', category: 'Imputation', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-im2-c', type: 'step_indicate_na', name: 'Indicate NA', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im2-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'imp_knn', formula: 'outcome ~ .', steps: [
        { id: 'ft-im3-a', type: 'step_impute_knn', name: 'Impute KNN', category: 'Imputation', columns: 'all_numeric_predictors', params: { neighbors: 5 }, enabled: true },
        { id: 'ft-im3-b', type: 'step_impute_mode', name: 'Impute Mode', category: 'Imputation', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-im3-c', type: 'step_indicate_na', name: 'Indicate NA', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im3-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'imp_bag', formula: 'outcome ~ .', steps: [
        { id: 'ft-im4-a', type: 'step_impute_bag', name: 'Impute Bagging', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im4-b', type: 'step_impute_mode', name: 'Impute Mode', category: 'Imputation', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-im4-c', type: 'step_indicate_na', name: 'Indicate NA', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im4-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'imp_linear', formula: 'outcome ~ .', steps: [
        { id: 'ft-im5-a', type: 'step_impute_linear', name: 'Impute Linear', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im5-b', type: 'step_impute_mode', name: 'Impute Mode', category: 'Imputation', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-im5-c', type: 'step_indicate_na', name: 'Indicate NA', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im5-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'imp_rolling', formula: 'outcome ~ .', steps: [
        { id: 'ft-im6-a', type: 'step_impute_roll', name: 'Impute Rolling', category: 'Imputation', columns: 'all_numeric_predictors', params: { window: 3, statistic: 'mean' }, enabled: true },
        { id: 'ft-im6-b', type: 'step_impute_mode', name: 'Impute Mode', category: 'Imputation', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-im6-c', type: 'step_indicate_na', name: 'Indicate NA', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im6-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'imp_mice', formula: 'outcome ~ .', steps: [
        { id: 'ft-im7-a', type: 'step_impute_mice', name: 'MICE Imputation', category: 'Imputation', columns: 'all_numeric_predictors', params: { max_iter: 10, random_state: 42 }, enabled: true },
        { id: 'ft-im7-b', type: 'step_impute_mode', name: 'Impute Mode', category: 'Imputation', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-im7-c', type: 'step_indicate_na', name: 'Indicate NA', category: 'Imputation', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-im7-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},

      // ── Normalization (9 recipes: one per transform) ──
      { name: 'norm_normalize', formula: 'outcome ~ .', steps: [
        { id: 'ft-no1-a', type: 'step_normalize', name: 'Normalize', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-no1-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'norm_center', formula: 'outcome ~ .', steps: [
        { id: 'ft-no2-a', type: 'step_center', name: 'Center', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-no2-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'norm_scale', formula: 'outcome ~ .', steps: [
        { id: 'ft-no3-a', type: 'step_scale', name: 'Scale', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-no3-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'norm_range', formula: 'outcome ~ .', steps: [
        { id: 'ft-no4-a', type: 'step_range', name: 'Range [0,1]', category: 'Normalization', columns: 'all_numeric_predictors', params: { min: 0, max: 1 }, enabled: true },
        { id: 'ft-no4-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'norm_log', formula: 'outcome ~ .', steps: [
        { id: 'ft-no5-a', type: 'step_log', name: 'Log Transform', category: 'Normalization', columns: 'all_numeric_predictors', params: { base: 10, offset: 1 }, enabled: true },
        { id: 'ft-no5-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'norm_sqrt', formula: 'outcome ~ .', steps: [
        { id: 'ft-no6-a', type: 'step_sqrt', name: 'Square Root', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-no6-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'norm_boxcox', formula: 'outcome ~ .', steps: [
        { id: 'ft-no7-a', type: 'step_boxcox', name: 'Box-Cox', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-no7-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'norm_yeojohnson', formula: 'outcome ~ .', steps: [
        { id: 'ft-no8-a', type: 'step_yeojohnson', name: 'Yeo-Johnson', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-no8-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'norm_percentile', formula: 'outcome ~ .', steps: [
        { id: 'ft-no9-a', type: 'step_percentile', name: 'Percentile', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-no9-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},

      // ── Encoding (5 recipes: 3 categorical + 2 numeric) ──
      { name: 'enc_dummy', formula: 'outcome ~ .', steps: [
        { id: 'ft-en1-a', type: 'step_dummy', name: 'Dummy Variables', category: 'Encoding', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-en1-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'enc_onehot', formula: 'outcome ~ .', steps: [
        { id: 'ft-en2-a', type: 'step_one_hot', name: 'One-Hot Encode', category: 'Encoding', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-en2-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'enc_integer', formula: 'outcome ~ .', steps: [
        { id: 'ft-en3-a', type: 'step_integer', name: 'Integer Encode', category: 'Encoding', columns: 'all_nominal', params: {}, enabled: true },
        { id: 'ft-en3-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'enc_bin', formula: 'outcome ~ .', steps: [
        { id: 'ft-en4-a', type: 'step_bin', name: 'Binning', category: 'Encoding', columns: 'all_numeric_predictors', params: { num_breaks: 5, method: 'quantile' }, enabled: true },
        { id: 'ft-en4-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'enc_discretize', formula: 'outcome ~ .', steps: [
        { id: 'ft-en5-a', type: 'step_discretize', name: 'Discretize', category: 'Encoding', columns: 'all_numeric_predictors', params: { num_breaks: 4 }, enabled: true },
        { id: 'ft-en5-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},

      // ── Feature Engineering (7 recipes: one per method) ──
      { name: 'feat_poly', formula: 'outcome ~ .', steps: [
        { id: 'ft-fe1-a', type: 'step_poly', name: 'Polynomial', category: 'Feature Engineering', columns: 'all_numeric_predictors', params: { degree: 2 }, enabled: true },
        { id: 'ft-fe1-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'feat_interact', formula: 'outcome ~ .', steps: [
        { id: 'ft-fe2-a', type: 'step_interact', name: 'Interactions', category: 'Feature Engineering', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-fe2-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'feat_ratio', formula: 'outcome ~ .', steps: [
        { id: 'ft-fe3-a', type: 'step_ratio', name: 'Ratios', category: 'Feature Engineering', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-fe3-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'feat_spline', formula: 'outcome ~ .', steps: [
        { id: 'ft-fe4-a', type: 'step_spline', name: 'Splines', category: 'Feature Engineering', columns: 'all_numeric_predictors', params: { deg_free: 5 }, enabled: true },
        { id: 'ft-fe4-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'feat_bspline', formula: 'outcome ~ .', steps: [
        { id: 'ft-fe5-a', type: 'step_bs', name: 'B-Splines', category: 'Feature Engineering', columns: 'all_numeric_predictors', params: { deg_free: 5, degree: 3 }, enabled: true },
        { id: 'ft-fe5-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'feat_harmonic', formula: 'outcome ~ .', steps: [
        { id: 'ft-fe6-a', type: 'step_harmonic', name: 'Harmonic', category: 'Feature Engineering', columns: 'all_numeric_predictors', params: { frequency: 12 }, enabled: true },
        { id: 'ft-fe6-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'feat_nspline', formula: 'outcome ~ .', steps: [
        { id: 'ft-fe7-a', type: 'step_ns', name: 'Natural Splines', category: 'Feature Engineering', columns: 'all_numeric_predictors', params: { df: 5 }, enabled: true },
        { id: 'ft-fe7-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},

      // ── Time Series (14 recipes: one per TS feature) ──
      { name: 'ts_lag', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts1-a', type: 'step_lag', name: 'Lag 1,7,14', category: 'Time Series', columns: 'all_numeric', params: { lags: '1,7,14' }, enabled: true },
        { id: 'ft-ts1-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_lead', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts2-a', type: 'step_lead', name: 'Lead 1', category: 'Time Series', columns: 'all_numeric', params: { lags: '1' }, enabled: true },
        { id: 'ft-ts2-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_diff', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts3-a', type: 'step_diff', name: 'Difference', category: 'Time Series', columns: 'all_numeric', params: { lag: 1 }, enabled: true },
        { id: 'ft-ts3-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_pct_change', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts4-a', type: 'step_pct_change', name: 'Pct Change', category: 'Time Series', columns: 'all_numeric', params: { periods: 1 }, enabled: true },
        { id: 'ft-ts4-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_rolling', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts5-a', type: 'step_rolling', name: 'Rolling Mean 7', category: 'Time Series', columns: 'all_numeric', params: { window: 7, stats: 'mean' }, enabled: true },
        { id: 'ft-ts5-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_ewm', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts6-a', type: 'step_ewm', name: 'EWM Span 7', category: 'Time Series', columns: 'all_numeric', params: { span: 7, statistics: 'mean' }, enabled: true },
        { id: 'ft-ts6-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_expanding', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts7-a', type: 'step_expanding', name: 'Expanding Mean', category: 'Time Series', columns: 'all_numeric', params: { statistics: 'mean' }, enabled: true },
        { id: 'ft-ts7-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_date', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts8-a', type: 'step_date', name: 'Date Features', category: 'Time Series', columns: 'all_predictors', params: {}, enabled: true },
        { id: 'ft-ts8-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_holiday', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts9-a', type: 'step_holiday', name: 'Holiday Flag', category: 'Time Series', columns: 'all_predictors', params: { country: 'US' }, enabled: true },
        { id: 'ft-ts9-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_fourier', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts10-a', type: 'step_fourier', name: 'Fourier K=4', category: 'Time Series', columns: 'all_predictors', params: { period: 12, K: 4 }, enabled: true },
        { id: 'ft-ts10-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_signature', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts11-a', type: 'step_timeseries_signature', name: 'TS Signature', category: 'Time Series', columns: 'all_predictors', params: {}, enabled: true },
        { id: 'ft-ts11-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_stationary', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts12-a', type: 'step_stationary', name: 'Stationary', category: 'Time Series', columns: 'all_numeric_predictors', params: { test: 'adf' }, enabled: true },
        { id: 'ft-ts12-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_deseason', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts13-a', type: 'step_deseasonalize', name: 'Deseasonalize', category: 'Time Series', columns: 'all_numeric_predictors', params: { period: 12 }, enabled: true },
        { id: 'ft-ts13-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'ts_detrend', formula: 'outcome ~ .', steps: [
        { id: 'ft-ts14-a', type: 'step_detrend', name: 'Detrend', category: 'Time Series', columns: 'all_numeric_predictors', params: { method: 'linear' }, enabled: true },
        { id: 'ft-ts14-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},

      // ── Dimension Reduction (4 recipes: each with normalize pre-step) ──
      { name: 'dimred_pca', formula: 'outcome ~ .', steps: [
        { id: 'ft-dr1-n', type: 'step_normalize', name: 'Normalize', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-dr1-a', type: 'step_pca', name: 'PCA', category: 'Dimension Reduction', columns: 'all_numeric_predictors', params: { num_comp: 5 }, enabled: true },
        { id: 'ft-dr1-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'dimred_ica', formula: 'outcome ~ .', steps: [
        { id: 'ft-dr2-n', type: 'step_normalize', name: 'Normalize', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-dr2-a', type: 'step_ica', name: 'ICA', category: 'Dimension Reduction', columns: 'all_numeric_predictors', params: { num_comp: 5 }, enabled: true },
        { id: 'ft-dr2-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'dimred_kpca', formula: 'outcome ~ .', steps: [
        { id: 'ft-dr3-n', type: 'step_normalize', name: 'Normalize', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-dr3-a', type: 'step_kpca', name: 'Kernel PCA', category: 'Dimension Reduction', columns: 'all_numeric_predictors', params: { num_comp: 5, kernel: 'rbf' }, enabled: true },
        { id: 'ft-dr3-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'dimred_pls', formula: 'outcome ~ .', steps: [
        { id: 'ft-dr4-n', type: 'step_normalize', name: 'Normalize', category: 'Normalization', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-dr4-a', type: 'step_pls', name: 'PLS', category: 'Dimension Reduction', columns: 'all_numeric_predictors', params: { num_comp: 5 }, enabled: true },
        { id: 'ft-dr4-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},

      // ── Feature Selection (12 recipes: one per selector) ──
      { name: 'sel_zv', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs1-a', type: 'step_zv', name: 'Zero Variance', category: 'Feature Selection', columns: 'all_predictors', params: {}, enabled: true },
        { id: 'ft-fs1-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_nzv', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs2-a', type: 'step_nzv', name: 'Near-Zero Variance', category: 'Feature Selection', columns: 'all_predictors', params: {}, enabled: true },
        { id: 'ft-fs2-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_corr', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs3-a', type: 'step_corr', name: 'Correlation Filter', category: 'Feature Selection', columns: 'all_numeric_predictors', params: { threshold: 0.95 }, enabled: true },
        { id: 'ft-fs3-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_lincomb', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs4-a', type: 'step_lincomb', name: 'Linear Combos', category: 'Feature Selection', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-fs4-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_missing', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs5-a', type: 'step_filter_missing', name: 'Missing Filter', category: 'Feature Selection', columns: 'all_predictors', params: { threshold: 0.5 }, enabled: true },
        { id: 'ft-fs5-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_vif', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs6-a', type: 'step_vif', name: 'VIF Filter', category: 'Feature Selection', columns: 'all_numeric_predictors', params: { threshold: 10 }, enabled: true },
        { id: 'ft-fs6-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_pvalue', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs7-a', type: 'step_pvalue', name: 'P-Value Filter', category: 'Feature Selection', columns: 'all_numeric_predictors', params: { threshold: 0.05 }, enabled: true },
        { id: 'ft-fs7-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_boruta', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs8-a', type: 'step_boruta', name: 'Boruta', category: 'Feature Selection', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-fs8-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_rfe', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs9-a', type: 'step_rfe', name: 'RFE', category: 'Feature Selection', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-fs9-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_lasso', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs10-a', type: 'step_select_lasso', name: 'Lasso Select', category: 'Feature Selection', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-fs10-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_ridge', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs11-a', type: 'step_select_ridge', name: 'Ridge Select', category: 'Feature Selection', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-fs11-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'sel_elastic_net', formula: 'outcome ~ .', steps: [
        { id: 'ft-fs12-a', type: 'step_select_elastic_net', name: 'Elastic Net Select', category: 'Feature Selection', columns: 'all_numeric_predictors', params: {}, enabled: true },
        { id: 'ft-fs12-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},

      // ── Financial (6 recipes: one per indicator type) ──
      { name: 'fin_trend', formula: 'outcome ~ .', steps: [
        { id: 'ft-fi1-a', type: 'step_trend', name: 'Trend (ADX)', category: 'Financial', columns: 'all_numeric_predictors', params: { adx_periods: [14] }, enabled: true },
        { id: 'ft-fi1-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'fin_volatility', formula: 'outcome ~ .', steps: [
        { id: 'ft-fi2-a', type: 'step_volatility', name: 'Volatility (Bollinger)', category: 'Financial', columns: 'all_numeric_predictors', params: { window: 20 }, enabled: true },
        { id: 'ft-fi2-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'fin_oscillators', formula: 'outcome ~ .', steps: [
        { id: 'ft-fi3-a', type: 'step_oscillators', name: 'Oscillators (RSI/MACD)', category: 'Financial', columns: 'all_numeric_predictors', params: { window: 14 }, enabled: true },
        { id: 'ft-fi3-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'fin_risk', formula: 'outcome ~ .', steps: [
        { id: 'ft-fi4-a', type: 'step_risk', name: 'Risk Measures', category: 'Financial', columns: 'all_numeric_predictors', params: { drawdown: true, hurst: false, hurst_window: 100 }, enabled: true },
        { id: 'ft-fi4-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'fin_fracdiff', formula: 'outcome ~ .', steps: [
        { id: 'ft-fi5-a', type: 'step_fractional_diff', name: 'Fractional Diff', category: 'Financial', columns: 'all_numeric_predictors', params: { d: 0.5 }, enabled: true },
        { id: 'ft-fi5-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'fin_ewm_vol', formula: 'outcome ~ .', steps: [
        { id: 'ft-fi6-a', type: 'step_volatility_ewm', name: 'EWM Volatility', category: 'Financial', columns: 'all_numeric_predictors', params: { span: 20 }, enabled: true },
        { id: 'ft-fi6-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},

      // ── Outlier Handling (3 recipes: one per method) ──
      { name: 'outlier_iqr', formula: 'outcome ~ .', steps: [
        { id: 'ft-ol1-a', type: 'step_outlier', name: 'Outlier (IQR)', category: 'Outlier Handling', columns: 'all_numeric_predictors', params: { method: 'iqr', strategy: 'cap', factor: 1.5 }, enabled: true },
        { id: 'ft-ol1-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'outlier_winsorize', formula: 'outcome ~ .', steps: [
        { id: 'ft-ol2-a', type: 'step_winsorizer', name: 'Winsorize', category: 'Outlier Handling', columns: 'all_numeric_predictors', params: { capping_method: 'iqr', tail: 'both', fold: 1.5 }, enabled: true },
        { id: 'ft-ol2-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
      { name: 'outlier_trimmer', formula: 'outcome ~ .', steps: [
        { id: 'ft-ol3-a', type: 'step_outlier_trimmer', name: 'Outlier Trimmer', category: 'Outlier Handling', columns: 'all_numeric_predictors', params: { capping_method: 'iqr', tail: 'both', fold: 1.5 }, enabled: true },
        { id: 'ft-ol3-z', type: 'step_naomit', name: 'Remove NAs', category: 'Row Operations', columns: 'all_predictors', params: {}, enabled: true },
      ]},
    ],
    models: [
      {
        name: 'Linear Regression',
        type: 'linear_reg',
        engine: 'sklearn',
        params: [],
        enabled: true,
      },
    ],
  },

  // R15: curated setups. In-memory constants — not recipe JSON.
  {
    id: 'core-tabular',
    name: 'Core tabular',
    description: 'Linear regression, XGBoost, LightGBM, CatBoost, and RuleFit with leak-safe normalisation.',
    category: 'ml',
    difficulty: 'medium',
    tags: ['tabular', 'boosting', 'interpretable', 'template'],
    bestFor: 'Numeric tabular regression with a mix of linear and tree models',
    estimatedTime: '~1 min for 1000 rows',
    expectedOutputs: 'RMSE, MAE, R2 across five model families',
    recipes: [
      {
        name: 'Normalise predictors',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-normalize',
            type: 'step_normalize',
            name: 'Normalize',
            category: 'Normalization',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      { name: 'Linear Regression', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true },
      {
        name: 'XGBoost',
        type: 'boost_tree',
        engine: 'xgboost',
        params: [
          { name: 'trees', value: 100, tune: false },
          { name: 'tree_depth', value: 4, tune: false },
          { name: 'learn_rate', value: 0.1, tune: false },
        ],
        enabled: true,
      },
      {
        name: 'LightGBM',
        type: 'boost_tree',
        engine: 'lightgbm',
        params: [
          { name: 'trees', value: 100, tune: false },
          { name: 'tree_depth', value: 4, tune: false },
          { name: 'learn_rate', value: 0.1, tune: false },
        ],
        enabled: true,
      },
      {
        name: 'CatBoost',
        type: 'boost_tree',
        engine: 'catboost',
        params: [
          { name: 'trees', value: 100, tune: false },
          { name: 'tree_depth', value: 4, tune: false },
          { name: 'learn_rate', value: 0.1, tune: false },
        ],
        enabled: true,
      },
      {
        name: 'RuleFit',
        type: 'rule_fit',
        engine: 'imodels',
        params: [
          { name: 'max_rules', value: 10, tune: false },
          { name: 'tree_depth', value: 3, tune: false },
        ],
        enabled: true,
      },
    ],
  },
  {
    id: 'hybrid-ts',
    name: 'Hybrid TS',
    description: 'lm_boost, arima_boost, lm_gam, and gam_boost with target lags and leak-safe normalisation.',
    category: 'time-series',
    difficulty: 'hard',
    tags: ['time-series', 'hybrid', 'lags', 'template'],
    bestFor: 'A dated series where a linear or seasonal base leaves structured residuals',
    estimatedTime: '~2 min for 1000 rows',
    expectedOutputs: 'RMSE, MAE, R2 and a forecast from each hybrid',
    recipes: [
      {
        name: 'Lags and normalise',
        formula: 'outcome ~ .',
        steps: [
          {
            id: 'step-lag',
            type: 'step_lag',
            name: 'Lag Features',
            category: 'Time Series',
            columns: 'all_numeric',
            params: { lags: '1,7' },
            enabled: true,
          },
          {
            id: 'step-normalize',
            type: 'step_normalize',
            name: 'Normalize',
            category: 'Normalization',
            columns: 'all_numeric_predictors',
            params: {},
            enabled: true,
          },
        ],
      },
    ],
    models: [
      {
        name: 'LM + Boost',
        type: 'lm_boost',
        engine: 'hybrid_lm_xgboost',
        params: [
          { name: 'trees', value: 100, tune: false },
          { name: 'tree_depth', value: 3, tune: false },
          { name: 'learn_rate', value: 0.1, tune: false },
        ],
        enabled: true,
      },
      {
        name: 'ARIMA + Boost',
        type: 'arima_boost',
        engine: 'hybrid_arima_xgboost',
        params: [
          { name: 'non_seasonal_ar', value: 1, tune: false },
          { name: 'trees', value: 100, tune: false },
          { name: 'tree_depth', value: 3, tune: false },
          { name: 'learn_rate', value: 0.1, tune: false },
        ],
        enabled: true,
      },
      {
        name: 'LM + GAM',
        type: 'lm_gam',
        engine: 'hybrid_lm_gam',
        params: [{ name: 'n_splines', value: 6, tune: false }],
        enabled: true,
      },
      {
        name: 'GAM + Boost',
        type: 'gam_boost',
        engine: 'hybrid_gam_xgboost',
        params: [
          { name: 'trees', value: 100, tune: false },
          { name: 'tree_depth', value: 3, tune: false },
          { name: 'learn_rate', value: 0.1, tune: false },
        ],
        enabled: true,
      },
    ],
  },
];

// ============================================
// Template Categories
// ============================================

export const TEMPLATE_CATEGORIES = [
  { id: 'beginner', name: 'Beginner', description: 'Simple configurations to get started' },
  { id: 'time-series', name: 'Time Series', description: 'Specialized for forecasting' },
  { id: 'ml', name: 'Machine Learning', description: 'Traditional ML approaches' },
  { id: 'advanced', name: 'Advanced', description: 'Complex multi-model setups' },
  { id: 'custom', name: 'My Templates', description: 'Your saved workflow templates' },
];

// ============================================
// Helper Functions
// ============================================

export function getTemplateById(id: string): WorkflowTemplate | undefined {
  return WORKFLOW_TEMPLATES.find(t => t.id === id);
}

export function getTemplatesByCategory(category: string): WorkflowTemplate[] {
  return WORKFLOW_TEMPLATES.filter(t => t.category === category);
}

export function getDifficultyColor(difficulty: 'easy' | 'medium' | 'hard'): string {
  switch (difficulty) {
    case 'easy':
      return 'text-emerald-400 bg-emerald-500/20';
    case 'medium':
      return 'text-amber-400 bg-amber-500/20';
    case 'hard':
      return 'text-red-400 bg-red-500/20';
  }
}
