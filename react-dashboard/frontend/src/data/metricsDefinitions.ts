/**
 * Complete Metrics Definitions
 * All 22 predictive metrics + 4 diagnostic tests from py-yardstick
 */

export interface MetricDefinition {
  id: string;
  name: string;
  description: string;
  category: 'regression' | 'classification';
  higherIsBetter: boolean;
  range: string;
  formula?: string;
}

// ============================================
// Regression Metrics
// ============================================
export const REGRESSION_METRICS: MetricDefinition[] = [
  {
    id: 'rmse',
    name: 'RMSE',
    description: 'Root Mean Squared Error - Standard measure of prediction error magnitude',
    category: 'regression',
    higherIsBetter: false,
    range: '[0, ∞)',
    formula: '√(Σ(y - ŷ)² / n)',
  },
  {
    id: 'mae',
    name: 'MAE',
    description: 'Mean Absolute Error - Average absolute difference between predictions and actuals',
    category: 'regression',
    higherIsBetter: false,
    range: '[0, ∞)',
    formula: 'Σ|y - ŷ| / n',
  },
  {
    id: 'mape',
    name: 'MAPE',
    description: 'Mean Absolute Percentage Error - Percentage-based error metric',
    category: 'regression',
    higherIsBetter: false,
    range: '[0, ∞)',
    formula: '(Σ|y - ŷ| / |y|) / n × 100%',
  },
  {
    id: 'smape',
    name: 'SMAPE',
    description: 'Symmetric Mean Absolute Percentage Error - Bounded percentage error',
    category: 'regression',
    higherIsBetter: false,
    range: '[0, 200%]',
    formula: '(Σ|y - ŷ| / (|y| + |ŷ|)) / n × 200%',
  },
  {
    id: 'rsq',
    name: 'R²',
    description: 'Coefficient of Determination - Proportion of variance explained',
    category: 'regression',
    higherIsBetter: true,
    range: '(-∞, 1]',
    formula: '1 - SS_res / SS_tot',
  },
  {
    id: 'rsq_adj',
    name: 'Adjusted R²',
    description: 'R² adjusted for number of predictors - Penalizes model complexity',
    category: 'regression',
    higherIsBetter: true,
    range: '(-∞, 1]',
    formula: '1 - (1 - R²)(n - 1) / (n - p - 1)',
  },
  {
    id: 'rse',
    name: 'RSE',
    description: 'Relative Squared Error - Normalized squared error',
    category: 'regression',
    higherIsBetter: false,
    range: '[0, ∞)',
    formula: 'Σ(y - ŷ)² / Σ(y - ȳ)²',
  },
  {
    id: 'mase',
    name: 'MASE',
    description: 'Mean Absolute Scaled Error - Scale-free error relative to naive forecast',
    category: 'regression',
    higherIsBetter: false,
    range: '[0, ∞)',
    formula: 'MAE / MAE_naive',
  },
  {
    id: 'mda',
    name: 'MDA',
    description: 'Mean Directional Accuracy - Proportion of correct direction predictions',
    category: 'regression',
    higherIsBetter: true,
    range: '[0, 1]',
    formula: 'Σ I(sign(Δy) = sign(Δŷ)) / n',
  },
  {
    id: 'rsq_trad',
    name: 'R² (Traditional)',
    description: 'Traditional R-squared using training set mean',
    category: 'regression',
    higherIsBetter: true,
    range: '(-∞, 1]',
    formula: '1 - SS_res / SS_tot (training mean)',
  },
  {
    id: 'crps',
    name: 'CRPS',
    description: 'Continuous Ranked Probability Score - Quality of probabilistic forecasts',
    category: 'regression',
    higherIsBetter: false,
    range: '[0, ∞)',
    formula: 'E|F⁻¹(u) - y|',
  },
  {
    id: 'pinball_loss',
    name: 'Pinball Loss',
    description: 'Quantile regression loss - Evaluates quantile forecast accuracy',
    category: 'regression',
    higherIsBetter: false,
    range: '[0, ∞)',
    formula: 'max(τ(y-ŷ), (τ-1)(y-ŷ))',
  },
];

// ============================================
// Classification Metrics
// ============================================
export const CLASSIFICATION_METRICS: MetricDefinition[] = [
  {
    id: 'accuracy',
    name: 'Accuracy',
    description: 'Proportion of correct predictions',
    category: 'classification',
    higherIsBetter: true,
    range: '[0, 1]',
    formula: '(TP + TN) / (TP + TN + FP + FN)',
  },
  {
    id: 'precision',
    name: 'Precision',
    description: 'Proportion of positive predictions that are correct',
    category: 'classification',
    higherIsBetter: true,
    range: '[0, 1]',
    formula: 'TP / (TP + FP)',
  },
  {
    id: 'recall',
    name: 'Recall',
    description: 'Proportion of actual positives correctly identified (Sensitivity)',
    category: 'classification',
    higherIsBetter: true,
    range: '[0, 1]',
    formula: 'TP / (TP + FN)',
  },
  {
    id: 'f1',
    name: 'F1 Score',
    description: 'Harmonic mean of precision and recall',
    category: 'classification',
    higherIsBetter: true,
    range: '[0, 1]',
    formula: '2 × (Precision × Recall) / (Precision + Recall)',
  },
  {
    id: 'specificity',
    name: 'Specificity',
    description: 'Proportion of actual negatives correctly identified',
    category: 'classification',
    higherIsBetter: true,
    range: '[0, 1]',
    formula: 'TN / (TN + FP)',
  },
  {
    id: 'balanced_accuracy',
    name: 'Balanced Accuracy',
    description: 'Average of recall for each class - Good for imbalanced data',
    category: 'classification',
    higherIsBetter: true,
    range: '[0, 1]',
    formula: '(Sensitivity + Specificity) / 2',
  },
  {
    id: 'mcc',
    name: 'MCC',
    description: 'Matthews Correlation Coefficient - Balanced measure for all confusion matrix quadrants',
    category: 'classification',
    higherIsBetter: true,
    range: '[-1, 1]',
    formula: '(TP×TN - FP×FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))',
  },
  {
    id: 'roc_auc',
    name: 'ROC-AUC',
    description: 'Area Under ROC Curve - Measures ranking ability',
    category: 'classification',
    higherIsBetter: true,
    range: '[0, 1]',
    formula: 'Area under TPR vs FPR curve',
  },
  {
    id: 'log_loss',
    name: 'Log Loss',
    description: 'Logarithmic loss - Penalizes confident wrong predictions',
    category: 'classification',
    higherIsBetter: false,
    range: '[0, ∞)',
    formula: '-Σ(y log(p) + (1-y) log(1-p)) / n',
  },
  {
    id: 'brier_score',
    name: 'Brier Score',
    description: 'Mean squared probability error - Measures calibration',
    category: 'classification',
    higherIsBetter: false,
    range: '[0, 1]',
    formula: 'Σ(p - y)² / n',
  },
];

// ============================================
// Diagnostic Metrics
// ============================================
export const DIAGNOSTIC_METRICS: MetricDefinition[] = [
  {
    id: 'durbin_watson',
    name: 'Durbin-Watson',
    description: 'Test for autocorrelation in residuals',
    category: 'regression',
    higherIsBetter: false,
    range: '[0, 4]',
    formula: 'Σ(eₜ - eₜ₋₁)² / Σeₜ²',
  },
  {
    id: 'ljung_box',
    name: 'Ljung-Box',
    description: 'Test for overall significance of autocorrelations',
    category: 'regression',
    higherIsBetter: false,
    range: 'p-value [0, 1]',
  },
  {
    id: 'shapiro_wilk',
    name: 'Shapiro-Wilk',
    description: 'Test for normality of residuals',
    category: 'regression',
    higherIsBetter: false,
    range: 'p-value [0, 1]',
  },
  {
    id: 'adf_test',
    name: 'ADF Test',
    description: 'Augmented Dickey-Fuller test for stationarity',
    category: 'regression',
    higherIsBetter: false,
    range: 'p-value [0, 1]',
  },
];

// All metrics combined
export const ALL_METRICS: MetricDefinition[] = [...REGRESSION_METRICS, ...CLASSIFICATION_METRICS, ...DIAGNOSTIC_METRICS];

// Get metric by ID
export function getMetricDefinition(id: string): MetricDefinition | undefined {
  return ALL_METRICS.find(m => m.id === id);
}

// Default metrics for regression
export const DEFAULT_REGRESSION_METRICS = ['rmse', 'rsq', 'mae'];

// Default metrics for classification
export const DEFAULT_CLASSIFICATION_METRICS = ['accuracy', 'roc_auc', 'f1'];
