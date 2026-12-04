/**
 * Metric Tooltip Component
 * Provides beginner-friendly explanations for technical metrics and terms
 */

import { HelpCircle } from 'lucide-react';
import { Tooltip } from './Tooltip';
import { formatMda, isMdaMetric } from '../../utils/metricCalculations';

// ============================================
// Metric Definitions
// ============================================

const METRIC_DEFINITIONS: Record<
  string,
  {
    label: string;
    short: string;
    description: string;
    interpretation: string;
    goodRange?: string;
  }
> = {
  // Performance Metrics
  rmse: {
    label: 'RMSE',
    short: 'Root Mean Squared Error',
    description:
      'Measures the average difference between predicted and actual values, with larger errors weighted more heavily.',
    interpretation: 'Lower is better. In the same units as your target variable.',
    goodRange: 'Depends on your data scale',
  },
  mae: {
    label: 'MAE',
    short: 'Mean Absolute Error',
    description:
      'The average absolute difference between predictions and actual values. More robust to outliers than RMSE.',
    interpretation: 'Lower is better. In the same units as your target variable.',
    goodRange: 'Depends on your data scale',
  },
  mape: {
    label: 'MAPE',
    short: 'Mean Absolute Percentage Error',
    description:
      'Average percentage difference between predictions and actuals. Good for comparing across different scales.',
    interpretation: 'Lower is better. Expressed as a percentage.',
    goodRange: '< 10% excellent, 10-20% good, > 20% needs improvement',
  },
  smape: {
    label: 'SMAPE',
    short: 'Symmetric Mean Absolute Percentage Error',
    description:
      'Like MAPE but symmetric, avoiding issues when actual values are near zero. Ranges from 0% to 200%.',
    interpretation: 'Lower is better. Less sensitive to outliers than MAPE.',
    goodRange: '< 10% excellent, 10-25% good, > 25% needs improvement',
  },
  rsq: {
    label: 'R²',
    short: 'R-squared (Coefficient of Determination)',
    description:
      'The proportion of variance in the target variable explained by your model. Ranges from 0 to 1 (can be negative for very poor models).',
    interpretation: 'Higher is better. 1.0 = perfect predictions, 0 = no better than mean.',
    goodRange: '> 0.9 excellent, 0.7-0.9 good, 0.5-0.7 moderate, < 0.5 weak',
  },
  mda: {
    label: 'MDA',
    short: 'Mean Directional Accuracy',
    description:
      'Percentage of times the model correctly predicts the direction of change (up or down).',
    interpretation: 'Higher is better. 50% = random guessing, 100% = perfect direction.',
    goodRange: '> 60% useful, > 70% good, > 80% excellent',
  },

  // Residual Diagnostics
  durbin_watson: {
    label: 'Durbin-Watson',
    short: 'Durbin-Watson Statistic',
    description:
      'Tests for autocorrelation in residuals. Important for time series models to check if errors are independent.',
    interpretation: '2.0 = no autocorrelation, < 2 = positive, > 2 = negative autocorrelation.',
    goodRange: '1.5-2.5 acceptable, close to 2.0 ideal',
  },
  ljung_box_p: {
    label: 'Ljung-Box p-value',
    short: 'Ljung-Box Test',
    description:
      'Tests whether residuals are independently distributed (no autocorrelation patterns).',
    interpretation: 'p > 0.05 = no significant autocorrelation (good).',
    goodRange: 'p > 0.05',
  },
  jarque_bera_p: {
    label: 'Jarque-Bera p-value',
    short: 'Jarque-Bera Test',
    description: 'Tests if residuals follow a normal distribution (bell curve).',
    interpretation: 'p > 0.05 = residuals are approximately normal (good).',
    goodRange: 'p > 0.05',
  },
  shapiro_wilk_p: {
    label: 'Shapiro-Wilk p-value',
    short: 'Shapiro-Wilk Test',
    description: 'Another test for normality of residuals, often more powerful for smaller samples.',
    interpretation: 'p > 0.05 = residuals are approximately normal (good).',
    goodRange: 'p > 0.05',
  },

  // Additional Performance Metrics
  rse: {
    label: 'RSE',
    short: 'Residual Standard Error',
    description:
      'Estimate of the standard deviation of the residuals. Measures the typical size of prediction errors.',
    interpretation: 'Lower is better. In the same units as your target variable.',
    goodRange: 'Depends on your data scale',
  },
  adj_rsq: {
    label: 'Adjusted R²',
    short: 'Adjusted R-squared',
    description:
      'R² adjusted for the number of predictors. Penalizes adding variables that do not improve the model.',
    interpretation: 'Higher is better. More reliable than R² when comparing models with different numbers of predictors.',
    goodRange: '> 0.9 excellent, 0.7-0.9 good, < 0.7 moderate',
  },
  mase: {
    label: 'MASE',
    short: 'Mean Absolute Scaled Error',
    description:
      'MAE scaled by the in-sample naive forecast error. Scale-independent, making it ideal for comparing across series.',
    interpretation: 'Lower is better. < 1 means better than naive forecast.',
    goodRange: '< 1 better than naive, < 0.5 excellent',
  },

  // Model Complexity
  aic: {
    label: 'AIC',
    short: 'Akaike Information Criterion',
    description:
      'Balances model fit against complexity. Penalizes models with more parameters to prevent overfitting.',
    interpretation: 'Lower is better. Compare between models, not absolute value.',
    goodRange: 'Relative - compare models',
  },
  bic: {
    label: 'BIC',
    short: 'Bayesian Information Criterion',
    description:
      'Similar to AIC but with stronger penalty for complexity. Favors simpler models.',
    interpretation: 'Lower is better. More conservative than AIC.',
    goodRange: 'Relative - compare models',
  },

  // Coefficient Diagnostics
  vif: {
    label: 'VIF',
    short: 'Variance Inflation Factor',
    description:
      'Measures multicollinearity - how much predictor variables are correlated with each other.',
    interpretation: 'High VIF means the variable is correlated with others, making coefficients unstable.',
    goodRange: '< 5 acceptable, < 10 concerning, > 10 severe multicollinearity',
  },
  p_value: {
    label: 'p-value',
    short: 'Statistical Significance',
    description:
      'Probability of observing this coefficient if the true effect is zero. Tests if the variable matters.',
    interpretation: 'Lower = more confident the variable has real effect.',
    goodRange: '< 0.05 significant, < 0.01 highly significant',
  },
  std_error: {
    label: 'Std Error',
    short: 'Standard Error',
    description: 'Uncertainty in the coefficient estimate. Smaller = more precise estimate.',
    interpretation: 'Coefficient ± 2×StdError gives approximate 95% confidence interval.',
    goodRange: 'Small relative to coefficient',
  },
  t_stat: {
    label: 't-statistic',
    short: 't-statistic',
    description:
      'Coefficient divided by its standard error. Measures how many standard errors away from zero.',
    interpretation: '|t| > 2 generally indicates significance at 5% level.',
    goodRange: '|t| > 2 for significance',
  },

  // Cross-Validation
  cv_rmse: {
    label: 'CV RMSE',
    short: 'Cross-Validation RMSE',
    description:
      'Average RMSE across all cross-validation folds. Better estimate of out-of-sample performance.',
    interpretation: 'Lower is better. More reliable than single train/test split.',
    goodRange: 'Depends on your data scale',
  },
  cv_rsq: {
    label: 'CV R²',
    short: 'Cross-Validation R²',
    description:
      'Average R² across all cross-validation folds. More realistic estimate of model quality.',
    interpretation: 'Higher is better. May be lower than training R².',
    goodRange: 'Close to train R² indicates stable model',
  },

  // Conformal Prediction
  coverage: {
    label: 'Coverage',
    short: 'Prediction Interval Coverage',
    description:
      'Percentage of actual values that fall within the prediction intervals.',
    interpretation: 'Should match target confidence level (e.g., 95%).',
    goodRange: 'Close to target (e.g., 95% for 95% intervals)',
  },
  interval_width: {
    label: 'Interval Width',
    short: 'Average Prediction Interval Width',
    description: 'Average width of prediction intervals. Narrower = more precise predictions.',
    interpretation: 'Narrower is better, but must maintain coverage.',
    goodRange: 'Balance precision with coverage',
  },
};

// ============================================
// Terms and Concepts
// ============================================

const CONCEPT_DEFINITIONS: Record<
  string,
  {
    term: string;
    description: string;
    example?: string;
  }
> = {
  cross_validation: {
    term: 'Cross-Validation',
    description:
      'Technique to evaluate model performance by training on different subsets of data and testing on the held-out portion. More reliable than a single train/test split.',
    example: '5-fold CV trains 5 models, each using 80% of data for training.',
  },
  overfitting: {
    term: 'Overfitting',
    description:
      'When a model memorizes the training data too well and fails to generalize to new data. Usually indicated by high training accuracy but poor test accuracy.',
  },
  underfitting: {
    term: 'Underfitting',
    description:
      'When a model is too simple to capture the patterns in the data. Both training and test accuracy are poor.',
  },
  hyperparameter: {
    term: 'Hyperparameter',
    description:
      'Settings that control model behavior, set before training (e.g., tree depth, learning rate). Tuned via cross-validation.',
  },
  conformal_prediction: {
    term: 'Conformal Prediction',
    description:
      'Method for creating prediction intervals with guaranteed coverage probability. Provides uncertainty estimates for model predictions.',
  },
  time_series_cv: {
    term: 'Time Series CV',
    description:
      'Cross-validation adapted for time series data, where training data always comes before test data to avoid data leakage.',
  },
  workflow: {
    term: 'Workflow',
    description:
      'A complete modeling pipeline combining data preprocessing (recipe), model specification, and fitting procedure.',
  },
  recipe: {
    term: 'Recipe',
    description:
      'A preprocessing pipeline defining transformations applied to data before modeling (e.g., normalization, encoding, feature engineering).',
  },
};

// ============================================
// MetricTooltip Component
// ============================================

export interface MetricTooltipProps {
  metric: string;
  showLabel?: boolean;
  size?: 'sm' | 'md' | 'lg';
  position?: 'top' | 'bottom' | 'left' | 'right';
}

export function MetricTooltip({
  metric,
  showLabel = false,
  size = 'sm',
  position = 'top',
}: MetricTooltipProps) {
  const definition = METRIC_DEFINITIONS[metric.toLowerCase().replace(/[-\s]/g, '_')];

  if (!definition) {
    return showLabel ? <span>{metric}</span> : null;
  }

  const sizeClass = size === 'sm' ? 'w-3.5 h-3.5' : size === 'md' ? 'w-4 h-4' : 'w-5 h-5';

  const tooltipContent = (
    <div className="space-y-2 max-w-xs">
      <div>
        <div className="font-semibold text-[var(--text-primary)]">{definition.short}</div>
        <div className="text-[var(--text-secondary)] text-xs mt-1">{definition.description}</div>
      </div>
      <div className="border-t border-[var(--border-primary)] pt-2 space-y-1">
        <div className="text-xs">
          <span className="text-[var(--accent-text)] font-medium">Interpretation: </span>
          <span className="text-[var(--text-secondary)]">{definition.interpretation}</span>
        </div>
        {definition.goodRange && (
          <div className="text-xs">
            <span className="text-[var(--info-text)] font-medium">Good range: </span>
            <span className="text-[var(--text-secondary)]">{definition.goodRange}</span>
          </div>
        )}
      </div>
    </div>
  );

  if (showLabel) {
    return (
      <Tooltip content={tooltipContent} position={position} maxWidth={350}>
        <span className="inline-flex items-center gap-1 cursor-help border-b border-dotted border-[var(--text-muted)]">
          {definition.label}
          <HelpCircle className={`${sizeClass} text-[var(--text-muted)]`} />
        </span>
      </Tooltip>
    );
  }

  return (
    <Tooltip content={tooltipContent} position={position} maxWidth={350}>
      <button
        type="button"
        className="inline-flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-secondary)] transition-colors"
        aria-label={`Help for ${definition.label}`}
      >
        <HelpCircle className={sizeClass} />
      </button>
    </Tooltip>
  );
}

// ============================================
// ConceptTooltip Component
// ============================================

export interface ConceptTooltipProps {
  concept: string;
  children: React.ReactNode;
  position?: 'top' | 'bottom' | 'left' | 'right';
}

export function ConceptTooltip({ concept, children, position = 'top' }: ConceptTooltipProps) {
  const definition = CONCEPT_DEFINITIONS[concept.toLowerCase().replace(/[-\s]/g, '_')];

  if (!definition) {
    return <>{children}</>;
  }

  const tooltipContent = (
    <div className="space-y-2 max-w-xs">
      <div className="font-semibold text-[var(--text-primary)]">{definition.term}</div>
      <div className="text-[var(--text-secondary)] text-sm">{definition.description}</div>
      {definition.example && (
        <div className="text-xs text-[var(--text-muted)] italic">Example: {definition.example}</div>
      )}
    </div>
  );

  return (
    <Tooltip content={tooltipContent} position={position} maxWidth={350}>
      <span className="cursor-help border-b border-dotted border-[var(--text-muted)]">
        {children}
      </span>
    </Tooltip>
  );
}

// ============================================
// MetricLabel with Tooltip
// ============================================

export interface MetricLabelProps {
  metric: string;
  value?: number | string;
  unit?: string;
  className?: string;
}

export function MetricLabel({ metric, value, unit, className = '' }: MetricLabelProps) {
  const definition = METRIC_DEFINITIONS[metric.toLowerCase().replace(/[-\s]/g, '_')];
  const label = definition?.label || metric;

  return (
    <div className={`inline-flex items-center gap-1.5 ${className}`}>
      <span className="text-[var(--text-secondary)]">{label}</span>
      {definition && <MetricTooltip metric={metric} size="sm" />}
      {value !== undefined && (
        <>
          <span className="text-[var(--text-muted)]">:</span>
          <span className="font-medium text-[var(--text-primary)]">
            {typeof value === 'number' ? (isMdaMetric(metric) ? formatMda(value) : value.toFixed(4)) : value}
            {unit && <span className="text-[var(--text-muted)] ml-0.5">{unit}</span>}
          </span>
        </>
      )}
    </div>
  );
}
