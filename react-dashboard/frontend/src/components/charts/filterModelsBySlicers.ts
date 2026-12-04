import type { ModelStats } from '../../types/modelResults';

/**
 * Filter models by slicer ranges
 */
export function filterModelsBySlicers(
  models: ModelStats[],
  slicerRanges: Record<string, [number, number]>,
): ModelStats[] {
  if (Object.keys(slicerRanges).length === 0) {
    return models;
  }

  return models.filter((model) => {
    return Object.entries(slicerRanges).every(([metric, [min, max]]) => {
      const value = (model as unknown as Record<string, unknown>)[metric];

      // Allow models with missing values to pass through
      if (value === undefined || value === null || typeof value !== 'number' || isNaN(value)) {
        return true;
      }

      return value >= min && value <= max;
    });
  });
}
