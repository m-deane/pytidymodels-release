/**
 * The one display name of each metric.
 *
 * Every page that prints a metric's name reads it here, so RMSE is "RMSE" on
 * Model Details, Model Comparison, Tuning, Backtest and Reports alike, and a
 * metric scoped to a split is "Test RMSE", "Train RMSE" or "CV RMSE" (never
 * "Te RMSE" or "rmse").
 */

/** Names of the metrics the app and the library report, keyed by their id. */
const METRIC_NAMES: Record<string, string> = {
  rmse: 'RMSE',
  mse: 'MSE',
  mae: 'MAE',
  mape: 'MAPE',
  smape: 'SMAPE',
  mase: 'MASE',
  wape: 'WAPE',
  mda: 'MDA',
  me: 'ME',
  rsq: 'R²',
  r2: 'R²',
  r_squared: 'R²',
  adj_rsq: 'Adj R²',
  adj_r_squared: 'Adj R²',
  durbin_watson: 'Durbin-Watson',
  aic: 'AIC',
  bic: 'BIC',
  hqic: 'HQIC',
  vif: 'VIF',
  // The dashboard's default rank: mean of RMSE, MAE and MAPE ranks.
  rank_composite: 'Rank score',
};

const SPLIT_NAMES: Record<string, string> = { test: 'Test', train: 'Train', cv: 'CV' };

function unscopedName(id: string): string {
  const known = METRIC_NAMES[id];
  if (known) return known;
  // An id with no entry reads as words: "ljung_box_p" -> "Ljung Box P".
  return id
    .split('_')
    .filter(Boolean)
    .map((word) => METRIC_NAMES[word] ?? SPLIT_NAMES[word] ?? word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ');
}

/**
 * Display name of a metric id, with or without a split prefix:
 * "rmse" -> "RMSE", "test_rmse" -> "Test RMSE", "cv_rsq" -> "CV R²",
 * "r_squared" -> "R²", "durbin_watson" -> "Durbin-Watson".
 */
export function metricTitle(id: string): string {
  const key = id.trim().toLowerCase();
  if (!key) return id;
  const scoped = /^(test|train|cv)_(.+)$/.exec(key);
  if (scoped && !METRIC_NAMES[key]) return `${SPLIT_NAMES[scoped[1]]} ${unscopedName(scoped[2])}`;
  return unscopedName(key);
}
