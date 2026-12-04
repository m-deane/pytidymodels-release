/**
 * Model Details filters: choices come from the run's model rows, and a filter
 * with nothing to choose between is not shown.
 */
import { describe, it, expect } from 'vitest';

import { detailsFilterOptions, visibleDetailsFilters } from '../modelDetailsHelpers';

const twoModelRun = [
  { wflow_id: 'formula_1_linear_reg', model: 'linear_reg', model_id: 'formula_1_linear_reg', group: 'global' },
  { wflow_id: 'formula_1_arima_reg', model: 'arima_reg', model_id: 'formula_1_arima_reg', group: 'global' },
];

describe('detailsFilterOptions', () => {
  it('lists the model types of the run', () => {
    expect(detailsFilterOptions(twoModelRun).modelTypes).toEqual(['linear_reg', 'arima_reg']);
  });

  it('does not offer the label of an ungrouped fit as a group', () => {
    expect(detailsFilterOptions(twoModelRun).groups).toEqual([]);
    expect(
      detailsFilterOptions([
        { wflow_id: 'w', model: 'linear_reg', model_id: 'w', group: 'Algeria' },
        { wflow_id: 'w', model: 'linear_reg', model_id: 'w', group: 'Denmark' },
        { wflow_id: 'w', model: 'linear_reg', model_id: 'w', group: null },
        { wflow_id: 'w', model: 'linear_reg', model_id: 'w', group: '-' },
      ]).groups,
    ).toEqual(['Algeria', 'Denmark']);
  });

  it('lists each value once', () => {
    const options = detailsFilterOptions([...twoModelRun, ...twoModelRun]);
    expect(options.workflows).toHaveLength(2);
    expect(options.modelIds).toHaveLength(2);
  });
});

describe('visibleDetailsFilters', () => {
  it('hides a filter with fewer than two values', () => {
    const visibility = visibleDetailsFilters(detailsFilterOptions(twoModelRun));
    expect(visibility).toEqual({
      workflow: true,
      modelType: true,
      modelId: true,
      group: false,
      any: true,
    });
  });

  it('shows nothing for a one-model run', () => {
    const visibility = visibleDetailsFilters(detailsFilterOptions(twoModelRun.slice(0, 1)));
    expect(visibility.any).toBe(false);
    expect(visibility.modelType).toBe(false);
  });

  it('keeps a filter that holds a value, so it can be cleared', () => {
    const visibility = visibleDetailsFilters(detailsFilterOptions(twoModelRun.slice(0, 1)), {
      modelType: 'arima_reg',
    });
    expect(visibility.modelType).toBe(true);
    expect(visibility.any).toBe(true);
  });
});
