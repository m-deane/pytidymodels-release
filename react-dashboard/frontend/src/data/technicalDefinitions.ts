/**
 * Technical Definitions
 * Provides user-friendly explanations for technical metrics and terms
 */

export interface TermDefinition {
  term: string;
  shortName?: string;
  description: string;
  formula?: string;
  interpretation?: string;
  goodRange?: string;
  higherIsBetter?: boolean;
}

// ============================================
// Regression Metrics
// ============================================
export const METRIC_DEFINITIONS: Record<string, TermDefinition> = {
  rmse: {
    term: 'Root Mean Squared Error',
    shortName: 'RMSE',
    description: 'Measures the average magnitude of prediction errors. Penalizes large errors more heavily than MAE.',
    formula: '√(Σ(actual - predicted)² / n)',
    interpretation: 'Represents the standard deviation of residuals in the same units as the target variable.',
    goodRange: 'Lower is better. Compare to the standard deviation of your target variable.',
    higherIsBetter: false,
  },
  mae: {
    term: 'Mean Absolute Error',
    shortName: 'MAE',
    description: 'The average absolute difference between predicted and actual values.',
    formula: 'Σ|actual - predicted| / n',
    interpretation: 'Easy to interpret - the typical error in the same units as your target.',
    goodRange: 'Lower is better. More robust to outliers than RMSE.',
    higherIsBetter: false,
  },
  mape: {
    term: 'Mean Absolute Percentage Error',
    shortName: 'MAPE',
    description: 'The average percentage difference between predicted and actual values.',
    formula: '100 × Σ|actual - predicted| / |actual| / n',
    interpretation: 'Expresses error as a percentage, useful for comparing across different scales.',
    goodRange: '<10% excellent, 10-20% good, 20-50% reasonable, >50% inaccurate',
    higherIsBetter: false,
  },
  smape: {
    term: 'Symmetric Mean Absolute Percentage Error',
    shortName: 'SMAPE',
    description: 'A symmetric version of MAPE that handles zeros better.',
    formula: '100 × Σ|actual - predicted| / (|actual| + |predicted|) / n',
    interpretation: 'Ranges from 0% to 200%. More stable than MAPE when values are near zero.',
    goodRange: '<10% excellent, 10-25% good, 25-50% reasonable',
    higherIsBetter: false,
  },
  r_squared: {
    term: 'R-squared (Coefficient of Determination)',
    shortName: 'R²',
    description: 'The proportion of variance in the target explained by the model.',
    formula: '1 - (SS_residual / SS_total)',
    interpretation: 'Indicates how well the model fits the data. 1.0 = perfect fit, 0 = no better than mean.',
    goodRange: '>0.9 excellent, 0.7-0.9 good, 0.5-0.7 moderate, <0.5 poor',
    higherIsBetter: true,
  },
  rsq: {
    term: 'R-squared',
    shortName: 'R²',
    description: 'The proportion of variance in the target explained by the model.',
    formula: '1 - (SS_residual / SS_total)',
    interpretation: 'Higher values indicate better fit. Can be negative for very poor models.',
    goodRange: '>0.9 excellent, 0.7-0.9 good, 0.5-0.7 moderate',
    higherIsBetter: true,
  },
  adj_r_squared: {
    term: 'Adjusted R-squared',
    shortName: 'Adj R²',
    description: 'R² adjusted for the number of predictors to penalize model complexity.',
    formula: '1 - (1-R²)(n-1)/(n-p-1)',
    interpretation: 'More reliable than R² when comparing models with different numbers of features.',
    goodRange: 'Same as R² but accounts for model complexity.',
    higherIsBetter: true,
  },
  mda: {
    term: 'Mean Directional Accuracy',
    shortName: 'MDA',
    description: 'The percentage of times the model correctly predicts the direction of change.',
    formula: '% of (sign(actual_change) = sign(predicted_change))',
    interpretation: 'Useful for time series - measures if model captures trends correctly.',
    goodRange: '>50% (better than random), >60% good, >70% excellent',
    higherIsBetter: true,
  },
  mase: {
    term: 'Mean Absolute Scaled Error',
    shortName: 'MASE',
    description: 'Error scaled by the in-sample naive forecast error. Scale-independent.',
    formula: 'MAE / MAE_naive',
    interpretation: 'MASE < 1 means the model outperforms a naive (random walk) forecast.',
    goodRange: '<1 better than naive, <0.5 excellent',
    higherIsBetter: false,
  },
};

// ============================================
// Model Diagnostics
// ============================================
export const DIAGNOSTIC_DEFINITIONS: Record<string, TermDefinition> = {
  durbin_watson: {
    term: 'Durbin-Watson Statistic',
    shortName: 'D-W',
    description: 'Tests for autocorrelation in residuals. Important for time series models.',
    formula: 'Σ(e_t - e_{t-1})² / Σe_t²',
    interpretation: 'Ranges 0-4. Value of 2 indicates no autocorrelation.',
    goodRange: '1.5-2.5 acceptable, 1.8-2.2 ideal',
    higherIsBetter: undefined, // Target is 2
  },
  ljung_box: {
    term: 'Ljung-Box Test p-value',
    shortName: 'LB p-value',
    description: 'Tests whether residuals are independently distributed (no autocorrelation).',
    interpretation: 'High p-value (>0.05) suggests residuals are white noise (good).',
    goodRange: 'p > 0.05 (no significant autocorrelation)',
    higherIsBetter: true,
  },
  shapiro_wilk: {
    term: 'Shapiro-Wilk Test p-value',
    shortName: 'SW p-value',
    description: 'Tests whether residuals follow a normal distribution.',
    interpretation: 'High p-value (>0.05) suggests residuals are normally distributed.',
    goodRange: 'p > 0.05 (residuals are normal)',
    higherIsBetter: true,
  },
};

// ============================================
// Coefficient Statistics
// ============================================
export const COEFFICIENT_DEFINITIONS: Record<string, TermDefinition> = {
  coefficient: {
    term: 'Coefficient (Beta)',
    description: 'The estimated effect of a predictor on the outcome, holding other variables constant.',
    interpretation: 'A 1-unit increase in the predictor leads to this change in the outcome.',
  },
  importance: {
    term: 'Feature importance',
    description:
      'How much the tree model relies on this predictor: the total reduction in split impurity it provides, summed over the trees.',
    interpretation:
      'Higher means the model uses the predictor more. It has no sign and is not an effect size, so there is no standard error or p-value.',
  },
  std_error: {
    term: 'Standard Error',
    shortName: 'Std Err',
    description: 'The standard deviation of the coefficient estimate.',
    interpretation: 'Smaller values indicate more precise estimates.',
    goodRange: 'Relative to coefficient magnitude',
  },
  p_value: {
    term: 'P-value',
    description: 'The probability of observing this coefficient if the true effect were zero.',
    interpretation: 'Small values suggest the predictor is statistically significant.',
    goodRange: 'p < 0.05 typically considered significant',
    higherIsBetter: false,
  },
  vif: {
    term: 'Variance Inflation Factor',
    shortName: 'VIF',
    description: 'Measures how much the variance of a coefficient is inflated due to multicollinearity.',
    formula: '1 / (1 - R²_j)',
    interpretation: 'High VIF indicates the predictor is correlated with other predictors.',
    goodRange: 'VIF < 5 acceptable, VIF < 10 tolerable, VIF > 10 problematic',
    higherIsBetter: false,
  },
  t_statistic: {
    term: 'T-statistic',
    shortName: 't-stat',
    description: 'The ratio of the coefficient to its standard error.',
    formula: 'coefficient / std_error',
    interpretation: '|t| > 2 typically indicates statistical significance.',
  },
  z_statistic: {
    term: 'Z-statistic',
    shortName: 'z-stat',
    description: 'Similar to t-statistic but for large samples or certain model types.',
    formula: 'coefficient / std_error',
    interpretation: '|z| > 1.96 indicates significance at 95% confidence.',
  },
  conf_interval: {
    term: 'Confidence Interval',
    shortName: 'CI',
    description: 'The range of values within which the true coefficient likely falls.',
    interpretation: '95% CI means we are 95% confident the true value is in this range.',
    goodRange: 'Narrower intervals indicate more precise estimates',
  },
};

// ============================================
// Model Configuration Terms
// ============================================
export const MODEL_TERMS: Record<string, TermDefinition> = {
  cross_validation: {
    term: 'Cross-Validation',
    shortName: 'CV',
    description: 'A technique to evaluate models by training on subsets and testing on held-out data.',
    interpretation: 'Helps estimate how well the model will perform on unseen data.',
  },
  time_series_cv: {
    term: 'Time Series Cross-Validation',
    description: 'CV that respects temporal order - always trains on past data and tests on future.',
    interpretation: 'Prevents data leakage in time series by never using future data for training.',
  },
  train_test_split: {
    term: 'Train/Test Split',
    description: 'Divides data into training (for fitting) and test (for evaluation) sets.',
    interpretation: 'Common ratio is 80/20 or 70/30.',
  },
  hyperparameter: {
    term: 'Hyperparameter',
    description: 'A parameter set before training that controls the learning process.',
    interpretation: 'Examples: learning rate, tree depth, regularization strength.',
  },
  tuning: {
    term: 'Hyperparameter Tuning',
    description: 'The process of finding the best hyperparameter values for a model.',
    interpretation: 'Methods include grid search, random search, and Bayesian optimization.',
  },
  regularization: {
    term: 'Regularization',
    description: 'A technique to prevent overfitting by penalizing complex models.',
    interpretation: 'L1 (Lasso) encourages sparsity, L2 (Ridge) shrinks coefficients.',
  },
  conformal_prediction: {
    term: 'Conformal Prediction',
    description: 'A method for generating prediction intervals with guaranteed coverage.',
    interpretation: 'If you set α=0.05, the true value will fall within the interval 95% of the time.',
  },
};

// ============================================
// Fit Mode Definitions
// ============================================
export const FIT_MODE_DEFINITIONS: Record<string, TermDefinition> = {
  standard: {
    term: 'Standard Fit',
    description: 'Fits a single model on all data without grouping.',
    interpretation: 'Best for homogeneous data without distinct groups.',
  },
  nested: {
    term: 'Nested (Per-Group) Fit',
    description: 'Fits a separate model for each group in the data.',
    interpretation: 'Best when groups behave differently (e.g., different stores, regions).',
  },
  global: {
    term: 'Global Fit',
    description: 'Fits a single model that includes group as a feature.',
    interpretation: 'Shares information across groups while accounting for group differences.',
  },
  forecast_horizon: {
    term: 'Forecast horizon',
    shortName: 'h',
    description:
      'How far ahead to forecast. An integer from 1 to 365, or a phrase such as "1 year" counted from the training dates at the series frequency.',
    interpretation:
      'A daily phrase that includes 29 February is 366 steps. The 365 cap applies only to a raw integer.',
  },
  conf_method: {
    term: 'Interval method',
    shortName: 'conf_method',
    description:
      'How a forecast interval is built when a coverage is set. Auto tries split conformal and then the model interval. conformal_split uses split conformal only. conformal_default uses the model interval only.',
    interpretation: 'Shown only when an interval coverage is selected. Auto leaves the method unset.',
  },
  keep_data: {
    term: 'Keep source columns',
    description: 'Copies columns from the future and reference frames onto the forecast rows.',
    interpretation: 'Off by default, so the forecast frame keeps its usual columns.',
  },
  arrange_index: {
    term: 'Arrange actuals first',
    description: 'Sorts reference rows ahead of forecast rows.',
    interpretation: 'Off by default, so the row order stays as the forecast was built.',
  },
};

// ============================================
// Helper function to get definition
// ============================================
export function getDefinition(term: string): TermDefinition | undefined {
  const normalizedTerm = term.toLowerCase().replace(/[^a-z0-9_]/g, '_');
  return (
    METRIC_DEFINITIONS[normalizedTerm] ||
    DIAGNOSTIC_DEFINITIONS[normalizedTerm] ||
    COEFFICIENT_DEFINITIONS[normalizedTerm] ||
    MODEL_TERMS[normalizedTerm] ||
    FIT_MODE_DEFINITIONS[normalizedTerm]
  );
}

// ============================================
// Get tooltip content for a metric
// ============================================
export function getMetricTooltip(metricKey: string): string {
  const def = METRIC_DEFINITIONS[metricKey] || getDefinition(metricKey);
  if (!def) return metricKey;

  let tooltip = def.description;
  if (def.goodRange) {
    tooltip += ` ${def.goodRange}`;
  }
  return tooltip;
}
