import { describe, it, expect } from 'vitest';
import {
  FORECAST_RECOMMENDED,
  TABULAR_RECOMMENDED,
  recommendedModelTypes,
} from '../recommendedModels';

describe('recommendedModelTypes', () => {
  it('returns the forecasting set when a date column is present', () => {
    expect(recommendedModelTypes(true)).toEqual(FORECAST_RECOMMENDED);
    expect(recommendedModelTypes(true)).toHaveLength(4);
  });

  it('returns the tabular set otherwise', () => {
    expect(recommendedModelTypes(false)).toEqual(TABULAR_RECOMMENDED);
    expect(recommendedModelTypes(false)).not.toContain('arima_reg');
  });
});
