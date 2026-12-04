/**
 * Tests for MetricSlicerPanel component
 */

import { describe, it, expect } from 'vitest';
import { filterModelsBySlicers } from '../filterModelsBySlicers';
import type { ModelStats } from '../../../types/modelResults';

describe('MetricSlicerPanel', () => {
  describe('filterModelsBySlicers', () => {
    const mockModels: ModelStats[] = [
      {
        model_id: 'model1',
        model: 'Model 1',
        wflow_id: 'wf1',
        test_smape: 10.5,
        test_rmse: 2.3,
        test_rsq: 0.85,
        durbin_watson: 1.9,
        max_p_value: 0.03,
      },
      {
        model_id: 'model2',
        model: 'Model 2',
        wflow_id: 'wf1',
        test_smape: 15.2,
        test_rmse: 3.1,
        test_rsq: 0.75,
        durbin_watson: 2.1,
        max_p_value: 0.08,
      },
      {
        model_id: 'model3',
        model: 'Model 3',
        wflow_id: 'wf1',
        test_smape: 8.7,
        test_rmse: 1.9,
        test_rsq: 0.92,
        durbin_watson: 2.0,
        max_p_value: 0.01,
      },
    ];

    it('should return all models when no filters applied', () => {
      const result = filterModelsBySlicers(mockModels, {});
      expect(result).toHaveLength(3);
      expect(result).toEqual(mockModels);
    });

    it('should filter by single metric range', () => {
      const slicerRanges = {
        test_smape: [0, 12] as [number, number],
      };

      const result = filterModelsBySlicers(mockModels, slicerRanges);
      expect(result).toHaveLength(2);
      expect(result.map((m) => m.model_id)).toEqual(['model1', 'model3']);
    });

    it('should filter by multiple metric ranges', () => {
      const slicerRanges = {
        test_smape: [0, 12] as [number, number],
        test_rsq: [0.8, 1.0] as [number, number],
      };

      const result = filterModelsBySlicers(mockModels, slicerRanges);
      expect(result).toHaveLength(2);
      expect(result.map((m) => m.model_id)).toEqual(['model1', 'model3']);
    });

    it('should handle models with missing values', () => {
      const modelsWithMissing: ModelStats[] = [
        ...mockModels,
        {
          model_id: 'model4',
          model: 'Model 4',
          wflow_id: 'wf1',
          test_smape: undefined,
          test_rsq: 0.88,
        },
      ];

      const slicerRanges = {
        test_smape: [0, 12] as [number, number],
      };

      const result = filterModelsBySlicers(modelsWithMissing, slicerRanges);

      // Models with missing values should pass through
      expect(result).toHaveLength(3);
      expect(result.map((m) => m.model_id)).toContain('model4');
    });

    it('should filter out models outside all ranges', () => {
      const slicerRanges = {
        test_smape: [0, 10] as [number, number],
        test_rsq: [0.9, 1.0] as [number, number],
      };

      const result = filterModelsBySlicers(mockModels, slicerRanges);
      expect(result).toHaveLength(1);
      expect(result[0].model_id).toBe('model3');
    });

    it('should handle edge case where min equals max', () => {
      const slicerRanges = {
        test_smape: [10.5, 10.5] as [number, number],
      };

      const result = filterModelsBySlicers(mockModels, slicerRanges);
      expect(result).toHaveLength(1);
      expect(result[0].model_id).toBe('model1');
    });

    it('should return empty array when no models match filters', () => {
      const slicerRanges = {
        test_smape: [100, 200] as [number, number],
      };

      const result = filterModelsBySlicers(mockModels, slicerRanges);
      expect(result).toHaveLength(0);
    });

    it('should handle multiple overlapping filters correctly', () => {
      const slicerRanges = {
        test_smape: [8, 11] as [number, number],
        test_rmse: [1.8, 2.4] as [number, number],
        durbin_watson: [1.8, 2.0] as [number, number],
      };

      const result = filterModelsBySlicers(mockModels, slicerRanges);
      expect(result).toHaveLength(2);
      expect(result.map((m) => m.model_id).sort()).toEqual(['model1', 'model3']);
    });
  });
});
