/**
 * Enh 5: classification-first metric defaults.
 */
import { describe, it, expect } from 'vitest';
import {
  inferTaskType,
  defaultMetricsForTask,
  DEFAULT_REGRESSION_METRICS,
  DEFAULT_CLASSIFICATION_METRICS,
} from '../metricCalculations';

describe('inferTaskType', () => {
  it('returns regression for null or undefined column info', () => {
    expect(inferTaskType(null)).toBe('regression');
    expect(inferTaskType(undefined)).toBe('regression');
  });

  it('detects categorical dtypes as classification', () => {
    expect(inferTaskType({ dtype: 'object' })).toBe('classification');
    expect(inferTaskType({ dtype: 'category' })).toBe('classification');
    expect(inferTaskType({ dtype: 'bool' })).toBe('classification');
    expect(inferTaskType({ dtype: 'string[pyarrow]' })).toBe('classification');
  });

  it('flags low-cardinality integer targets as classification', () => {
    expect(inferTaskType({ dtype: 'int64', unique_count: 3 })).toBe('classification');
    expect(inferTaskType({ dtype: 'Int8', unique_count: 5 })).toBe('classification');
  });

  it('keeps continuous float targets as regression even if unique_count is small', () => {
    expect(inferTaskType({ dtype: 'float64', unique_count: 5 })).toBe('regression');
  });

  it('defaults to regression for wide-range integer targets', () => {
    expect(inferTaskType({ dtype: 'int64', unique_count: 5000 })).toBe('regression');
    expect(inferTaskType({ dtype: 'float64' })).toBe('regression');
  });

  it('exposes the correct default metric sets', () => {
    expect(defaultMetricsForTask('regression')).toEqual([...DEFAULT_REGRESSION_METRICS]);
    expect(defaultMetricsForTask('classification')).toEqual([
      ...DEFAULT_CLASSIFICATION_METRICS,
    ]);
    // Regression set matches the existing dashboard default.
    expect(DEFAULT_REGRESSION_METRICS).toEqual(['rmse', 'mae', 'rsq']);
    // Classification set is {accuracy, precision, recall, f1} per the plan.
    expect(DEFAULT_CLASSIFICATION_METRICS).toEqual([
      'accuracy',
      'precision',
      'recall',
      'f1',
    ]);
  });
});
