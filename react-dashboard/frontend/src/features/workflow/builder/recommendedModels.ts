/**
 * Short default for the model gallery.
 * A date column means a small forecasting set. Otherwise a small tabular set.
 * "All categories" in the gallery is how the full catalog is reached.
 */

export const FORECAST_RECOMMENDED = ['naive_reg', 'exp_smoothing', 'arima_reg', 'prophet_reg'] as const;

export const TABULAR_RECOMMENDED = ['naive_reg', 'linear_reg', 'rand_forest', 'boost_tree'] as const;

export function recommendedModelTypes(hasDate: boolean): readonly string[] {
  return hasDate ? FORECAST_RECOMMENDED : TABULAR_RECOMMENDED;
}
