/**
 * Tests for useGlobalFilters helper functions.
 * Verifies the pure filter functions that apply global dashboard filters
 * to outputs, model stats, and coefficients.
 */

import { describe, it, expect } from 'vitest';
import {
  applyGlobalFiltersToOutputs,
  applyGlobalFiltersToStats,
  applyGlobalFiltersToCoefficients,
} from '../useGlobalFilters';
import type { OutputRow, ModelStats, CoefficientRow } from '../../types/modelResults';

// ============================================
// Test Data
// ============================================

const mockOutputs: OutputRow[] = [
  { model_id: 'lr_1', model: 'linear_reg', wflow_id: 'wf1', actuals: 10, fitted: 9, residuals: 1, split: 'train', date: '2024-01-15', group: 'US' },
  { model_id: 'lr_1', model: 'linear_reg', wflow_id: 'wf1', actuals: 12, fitted: 11, residuals: 1, split: 'test', date: '2024-06-15', group: 'US' },
  { model_id: 'bt_1', model: 'boost_tree', wflow_id: 'wf2', actuals: 10, fitted: 10, residuals: 0, split: 'train', date: '2024-01-15', group: 'UK' },
  { model_id: 'bt_1', model: 'boost_tree', wflow_id: 'wf2', actuals: 12, fitted: 11.5, residuals: 0.5, split: 'test', date: '2024-06-15', group: 'UK' },
  { model_id: 'rf_1', model: 'rand_forest', wflow_id: 'wf3', actuals: 10, fitted: 9.5, residuals: 0.5, split: 'test', date: '2024-03-15' },
];

const mockStats: ModelStats[] = [
  { model_id: 'lr_1', model: 'linear_reg', wflow_id: 'wf1', group: 'US', test_rmse: 1.5 },
  { model_id: 'bt_1', model: 'boost_tree', wflow_id: 'wf2', group: 'UK', test_rmse: 0.8 },
  { model_id: 'rf_1', model: 'rand_forest', wflow_id: 'wf3', test_rmse: 1.2 },
];

const mockCoefficients: CoefficientRow[] = [
  { model_id: 'lr_1', model: 'linear_reg', wflow_id: 'wf1', variable: 'x1', coefficient: 0.5, group: 'US' },
  { model_id: 'lr_1', model: 'linear_reg', wflow_id: 'wf1', variable: 'x2', coefficient: 0.3, group: 'US' },
  { model_id: 'bt_1', model: 'boost_tree', wflow_id: 'wf2', variable: 'x1', coefficient: 0.7, group: 'UK' },
];

// ============================================
// Tests
// ============================================

describe('applyGlobalFiltersToOutputs', () => {
  it('should return all outputs when no filters are active', () => {
    const result = applyGlobalFiltersToOutputs(mockOutputs, [], [], null, null);
    expect(result).toHaveLength(5);
  });

  it('should filter by selected models', () => {
    const result = applyGlobalFiltersToOutputs(mockOutputs, ['linear_reg'], [], null, null);
    expect(result).toHaveLength(2);
    expect(result.every(r => r.model === 'linear_reg')).toBe(true);
  });

  it('should filter by multiple selected models', () => {
    const result = applyGlobalFiltersToOutputs(mockOutputs, ['linear_reg', 'boost_tree'], [], null, null);
    expect(result).toHaveLength(4);
  });

  it('should filter by group', () => {
    const result = applyGlobalFiltersToOutputs(mockOutputs, [], ['US'], null, null);
    // US group (2) + no-group row (1, passes because it has no group) = 3
    expect(result).toHaveLength(3);
  });

  it('should filter by date range (start only)', () => {
    const result = applyGlobalFiltersToOutputs(mockOutputs, [], [], '2024-03-01', null);
    // Only dates >= 2024-03-01: June rows (2) + March row (1) = 3
    expect(result).toHaveLength(3);
  });

  it('should filter by date range (end only)', () => {
    const result = applyGlobalFiltersToOutputs(mockOutputs, [], [], null, '2024-03-31');
    // Only dates <= 2024-03-31: Jan rows (2) + March row (1) = 3
    expect(result).toHaveLength(3);
  });

  it('should filter by date range (start and end)', () => {
    const result = applyGlobalFiltersToOutputs(mockOutputs, [], [], '2024-02-01', '2024-05-01');
    // Only March row
    expect(result).toHaveLength(1);
    expect(result[0].date).toBe('2024-03-15');
  });

  it('should combine model and date filters', () => {
    const result = applyGlobalFiltersToOutputs(mockOutputs, ['linear_reg'], [], '2024-05-01', null);
    expect(result).toHaveLength(1);
    expect(result[0].split).toBe('test');
  });

  it('should combine model, group, and date filters', () => {
    const result = applyGlobalFiltersToOutputs(mockOutputs, ['boost_tree'], ['UK'], null, null);
    expect(result).toHaveLength(2);
    expect(result.every(r => r.model === 'boost_tree' && r.group === 'UK')).toBe(true);
  });
});

describe('applyGlobalFiltersToStats', () => {
  it('should return all stats when no filters are active', () => {
    const result = applyGlobalFiltersToStats(mockStats, [], []);
    expect(result).toHaveLength(3);
  });

  it('should filter by selected models', () => {
    const result = applyGlobalFiltersToStats(mockStats, ['linear_reg'], []);
    expect(result).toHaveLength(1);
    expect(result[0].model).toBe('linear_reg');
  });

  it('should filter by group', () => {
    const result = applyGlobalFiltersToStats(mockStats, [], ['US']);
    // US group (1) + no-group (1, passes) = 2
    expect(result).toHaveLength(2);
  });

  it('should combine model and group filters', () => {
    const result = applyGlobalFiltersToStats(mockStats, ['boost_tree'], ['UK']);
    expect(result).toHaveLength(1);
    expect(result[0].model_id).toBe('bt_1');
  });

  it('should return empty array for non-matching model', () => {
    const result = applyGlobalFiltersToStats(mockStats, ['nonexistent_model'], []);
    expect(result).toHaveLength(0);
  });
});

describe('applyGlobalFiltersToCoefficients', () => {
  it('should return all coefficients when no filters are active', () => {
    const result = applyGlobalFiltersToCoefficients(mockCoefficients, [], []);
    expect(result).toHaveLength(3);
  });

  it('should filter by selected models', () => {
    const result = applyGlobalFiltersToCoefficients(mockCoefficients, ['linear_reg'], []);
    expect(result).toHaveLength(2);
    expect(result.every(c => c.model === 'linear_reg')).toBe(true);
  });

  it('should filter by group', () => {
    const result = applyGlobalFiltersToCoefficients(mockCoefficients, [], ['UK']);
    expect(result).toHaveLength(1);
    expect(result[0].model_id).toBe('bt_1');
  });
});
