/**
 * Data-Aware Preset Detector
 * Analyzes uploaded data characteristics and returns relevant workflow presets
 * that can be applied with one click from the Data Summary card.
 */

import { WORKFLOW_TEMPLATES, type WorkflowTemplate } from '../data/workflowTemplates';

// ============================================
// Types
// ============================================

export interface DataCharacteristics {
  outcomeColumn: string | null;
  dateColumn: string | null;
  groupColumn: string | null;
  rowCount: number;
  columnCount: number;
}

export interface SmartPreset {
  id: string;
  label: string;
  description: string;
  category: 'baseline' | 'timeseries' | 'ml' | 'grouped' | 'advanced';
  templateId: string;
  template: WorkflowTemplate;
  priority: number;
  reason: string;
}

// ============================================
// Preset Definitions
// ============================================

interface PresetRule {
  id: string;
  label: string;
  description: string;
  category: SmartPreset['category'];
  templateId: string;
  priority: number;
  /** Return a reason string if this preset applies, or null to skip */
  match: (chars: DataCharacteristics) => string | null;
}

const PRESET_RULES: PresetRule[] = [
  // ---- Baseline (always relevant) ----
  {
    id: 'baseline',
    label: 'Quick Baseline',
    description: 'Null model + naive + linear regression for benchmarking',
    category: 'baseline',
    templateId: 'baseline-quick-comparison',
    priority: 0,
    match: (c) => c.outcomeColumn ? 'Establish baseline metrics first' : null,
  },

  // ---- Beginner ----
  {
    id: 'linear',
    label: 'Linear Regression',
    description: 'Simple linear regression with normalization',
    category: 'ml',
    templateId: 'quick-start-linear',
    priority: 10,
    match: (c) => (!c.dateColumn && !c.groupColumn && c.outcomeColumn) ? 'Tabular data detected' : null,
  },
  {
    id: 'tree',
    label: 'Decision Tree',
    description: 'Decision tree — easy to interpret, handles missing values',
    category: 'ml',
    templateId: 'quick-start-tree',
    priority: 11,
    match: (c) => (!c.dateColumn && !c.groupColumn && c.outcomeColumn) ? 'Tabular data detected' : null,
  },

  // ---- Time Series (date column, no group) ----
  {
    id: 'ts-arima',
    label: 'ARIMA',
    description: 'Classic ARIMA for univariate time series forecasting',
    category: 'timeseries',
    templateId: 'ts-arima-basic',
    priority: 20,
    match: (c) => (c.dateColumn && c.outcomeColumn) ? `Date column "${c.dateColumn}" detected` : null,
  },
  {
    id: 'ts-prophet',
    label: 'Prophet',
    description: 'Prophet for time series with seasonality and holidays',
    category: 'timeseries',
    templateId: 'ts-prophet',
    priority: 21,
    match: (c) => (c.dateColumn && c.outcomeColumn) ? `Date column "${c.dateColumn}" detected` : null,
  },
  {
    id: 'ts-xgboost',
    label: 'TS + XGBoost',
    description: 'Lag features + XGBoost for ML-driven time series',
    category: 'timeseries',
    templateId: 'ts-with-lags',
    priority: 22,
    match: (c) => (c.dateColumn && c.outcomeColumn && c.columnCount >= 3) ? 'Time series with multiple features' : null,
  },
  {
    id: 'ts-daily',
    label: 'Daily Forecasting',
    description: 'Lag + rolling + date features with XGBoost and LightGBM',
    category: 'timeseries',
    templateId: 'ts-daily-high-freq',
    priority: 23,
    match: (c) => (c.dateColumn && c.outcomeColumn && c.rowCount >= 90) ? 'Sufficient data for daily features' : null,
  },
  {
    id: 'ts-monthly',
    label: 'Monthly Seasonal',
    description: 'ARIMA + Prophet + ETS for monthly forecasting',
    category: 'timeseries',
    templateId: 'ts-monthly-seasonal',
    priority: 24,
    match: (c) => (c.dateColumn && c.outcomeColumn) ? 'Time series with seasonality' : null,
  },
  {
    id: 'ts-seasonal',
    label: 'Seasonal Decomposition',
    description: 'STL decomposition with Fourier features and ARIMA',
    category: 'timeseries',
    templateId: 'ts-seasonal-decomposition',
    priority: 25,
    match: (c) => (c.dateColumn && c.outcomeColumn) ? 'Seasonal patterns in time series' : null,
  },

  // ---- Grouped/Panel ----
  {
    id: 'grouped-ts',
    label: 'Per-Group TS',
    description: 'Per-group models with nested fit — multi-store/product/region',
    category: 'grouped',
    templateId: 'grouped-panel-ts',
    priority: 15,
    match: (c) => (c.dateColumn && c.groupColumn && c.outcomeColumn) ? `Group column "${c.groupColumn}" + date detected` : null,
  },
  {
    id: 'nested-per-group',
    label: 'Per-Group XGBoost',
    description: 'Per-group lag + rolling features with XGBoost + Random Forest',
    category: 'grouped',
    templateId: 'nested-per-group',
    priority: 16,
    match: (c) => (c.dateColumn && c.groupColumn && c.outcomeColumn) ? `Grouped time series data` : null,
  },

  // ---- ML (no date) ----
  {
    id: 'ml-forest',
    label: 'Random Forest',
    description: 'Random forest with imputation — robust for tabular data',
    category: 'ml',
    templateId: 'ml-random-forest',
    priority: 30,
    match: (c) => (!c.dateColumn && c.outcomeColumn) ? 'Tabular regression' : null,
  },
  {
    id: 'ml-boosting',
    label: 'Boosting Battle',
    description: 'XGBoost vs LightGBM vs CatBoost comparison',
    category: 'ml',
    templateId: 'ml-gradient-boosting',
    priority: 31,
    match: (c) => (!c.dateColumn && c.outcomeColumn && c.rowCount >= 200) ? 'Sufficient data for boosting' : null,
  },
  {
    id: 'ml-tabular',
    label: 'Full Tabular',
    description: 'Linear + RF + XGBoost with full preprocessing pipeline',
    category: 'ml',
    templateId: 'ml-feature-rich-tabular',
    priority: 32,
    match: (c) => (!c.dateColumn && c.outcomeColumn && c.columnCount >= 5) ? 'Multiple features for preprocessing' : null,
  },

  // ---- Advanced ----
  {
    id: 'full-comparison',
    label: 'Full Model Comparison',
    description: '5 models: Linear, RF, XGBoost, ARIMA, Prophet with lag features',
    category: 'advanced',
    templateId: 'advanced-full-comparison',
    priority: 40,
    match: (c) => (c.dateColumn && c.outcomeColumn) ? 'Comprehensive time series analysis' : null,
  },
  {
    id: 'hybrid',
    label: 'Hybrid TS',
    description: 'ARIMA + XGBoost hybrid for linear + non-linear patterns',
    category: 'advanced',
    templateId: 'advanced-hybrid',
    priority: 41,
    match: (c) => (c.dateColumn && c.outcomeColumn) ? 'Hybrid time series approach' : null,
  },
  {
    id: 'advanced-boosting',
    label: 'Advanced Boosting',
    description: 'XGBoost + LightGBM + CatBoost with extensive tuning',
    category: 'advanced',
    templateId: 'ml-advanced-boosting',
    priority: 42,
    match: (c) => (c.outcomeColumn && c.rowCount >= 500) ? 'Sufficient data for deep tuning' : null,
  },
  {
    id: 'conformal',
    label: 'Conformal Intervals',
    description: 'RF + XGBoost with distribution-free prediction intervals',
    category: 'advanced',
    templateId: 'conformal-prediction',
    priority: 43,
    match: (c) => (c.outcomeColumn && c.rowCount >= 200) ? 'Uncertainty quantification' : null,
  },
  {
    id: 'financial',
    label: 'Financial Technical',
    description: 'MACD, RSI, Bollinger Bands with LightGBM',
    category: 'advanced',
    templateId: 'financial-technical',
    priority: 44,
    match: (c) => (c.dateColumn && c.outcomeColumn && c.columnCount >= 4) ? 'Financial time series indicators' : null,
  },
];

// ============================================
// Detection Function
// ============================================

/**
 * Detect all relevant presets for the given data characteristics.
 * Returns all matching presets sorted by priority (lowest first).
 */
export function detectDataPresets(chars: DataCharacteristics): SmartPreset[] {
  if (!chars.outcomeColumn) return [];

  const presets: SmartPreset[] = [];

  for (const rule of PRESET_RULES) {
    const reason = rule.match(chars);
    if (!reason) continue;

    const template = WORKFLOW_TEMPLATES.find(t => t.id === rule.templateId);
    if (!template) continue;

    presets.push({
      id: rule.id,
      label: rule.label,
      description: rule.description,
      category: rule.category,
      templateId: rule.templateId,
      template,
      priority: rule.priority,
      reason,
    });
  }

  return presets.sort((a, b) => a.priority - b.priority);
}

// ============================================
// Category Styling
// ============================================

const CATEGORY_STYLES: Record<SmartPreset['category'], { bg: string; text: string; border: string; hover: string }> = {
  baseline: {
    bg: 'bg-emerald-500/15',
    text: 'text-emerald-400',
    border: 'border-emerald-500/25',
    hover: 'hover:bg-emerald-500/25',
  },
  timeseries: {
    bg: 'bg-blue-500/15',
    text: 'text-blue-400',
    border: 'border-blue-500/25',
    hover: 'hover:bg-blue-500/25',
  },
  ml: {
    bg: 'bg-violet-500/15',
    text: 'text-violet-400',
    border: 'border-violet-500/25',
    hover: 'hover:bg-violet-500/25',
  },
  grouped: {
    bg: 'bg-amber-500/15',
    text: 'text-amber-400',
    border: 'border-amber-500/25',
    hover: 'hover:bg-amber-500/25',
  },
  advanced: {
    bg: 'bg-rose-500/15',
    text: 'text-rose-400',
    border: 'border-rose-500/25',
    hover: 'hover:bg-rose-500/25',
  },
};

export function getPresetStyle(category: SmartPreset['category']): string {
  const s = CATEGORY_STYLES[category];
  return `${s.bg} ${s.text} ${s.border} ${s.hover}`;
}

export function getPresetCategoryLabel(category: SmartPreset['category']): string {
  switch (category) {
    case 'baseline': return 'Baseline';
    case 'timeseries': return 'Time Series';
    case 'ml': return 'Machine Learning';
    case 'grouped': return 'Grouped/Panel';
    case 'advanced': return 'Advanced';
  }
}

/** Get unique categories from a preset list, preserving priority order */
export function getPresetCategories(presets: SmartPreset[]): SmartPreset['category'][] {
  const seen = new Set<SmartPreset['category']>();
  const cats: SmartPreset['category'][] = [];
  for (const p of presets) {
    if (!seen.has(p.category)) {
      seen.add(p.category);
      cats.push(p.category);
    }
  }
  return cats;
}
