/**
 * Formula Validation Utilities
 * Client-side formula validation for real-time feedback
 */

export interface FormulaValidationResult {
  valid: boolean;
  errors: string[];
  warnings: string[];
  parsed: {
    outcome: string;
    predictors: string[];
  } | null;
}

/**
 * Validate a formula string against available column names.
 * Provides instant client-side validation without backend calls.
 *
 * @param excludedColumns Optional set of columns to drop when expanding `.`
 *        so the predictor count matches the PredictorPicker's "N/N selected"
 *        label (M-P3-2 — skip id/group/exclude roles + the date column).
 */
export function validateFormula(
  formula: string,
  availableColumns: string[],
  dateColumn?: string | null,
  excludedColumns?: Iterable<string> | null,
): FormulaValidationResult {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (!formula || !formula.trim()) {
    return { valid: false, errors: ['Formula is empty'], warnings: [], parsed: null };
  }

  const trimmed = formula.trim();

  // Must contain ~
  if (!trimmed.includes('~')) {
    return {
      valid: false,
      errors: ["Formula must contain '~' separating outcome from predictors (e.g., 'y ~ x1 + x2')"],
      warnings: [],
      parsed: null,
    };
  }

  // A second '~' is a syntax error; never silently truncate the right-hand side.
  const tildeCount = trimmed.split('~').length - 1;
  const tildeAt = trimmed.indexOf('~');
  const outcomeStr = trimmed.slice(0, tildeAt).trim();
  const rhs = trimmed.slice(tildeAt + 1).trim();

  // Validate outcome
  if (!outcomeStr) {
    errors.push("No outcome variable specified before '~'");
  } else if (availableColumns.length > 0 && !availableColumns.includes(outcomeStr)) {
    errors.push(`Outcome variable '${outcomeStr}' not found in data columns`);
  }

  // Structural (syntax) validation of the right-hand side
  const syntaxErrors: string[] = [];
  if (tildeCount > 1) {
    syntaxErrors.push("Formula must contain exactly one '~'");
  }
  if (!rhs) {
    syntaxErrors.push("No predictors specified after '~'");
  } else {
    let depth = 0;
    let balanced = true;
    let termStart = 0;
    const topLevelTerms: string[] = [];
    for (let i = 0; i < rhs.length; i++) {
      const ch = rhs[i];
      if (ch === '(') depth++;
      else if (ch === ')') {
        depth--;
        if (depth < 0) balanced = false;
      } else if (ch === '+' && depth === 0) {
        topLevelTerms.push(rhs.slice(termStart, i).trim());
        termStart = i + 1;
      }
    }
    topLevelTerms.push(rhs.slice(termStart).trim());
    if (depth !== 0) balanced = false;
    if (!balanced) {
      syntaxErrors.push('Unbalanced parentheses in formula');
    }
    if (topLevelTerms.length > 1 && topLevelTerms.some(t => t === '')) {
      syntaxErrors.push("Empty term around '+' (leading, trailing or doubled '+')");
    }
    if (/[-]\s*$/.test(rhs)) {
      syntaxErrors.push("Trailing '-' with no term after it");
    }
  }
  if (syntaxErrors.length > 0) {
    return {
      valid: false,
      errors: [...errors, ...syntaxErrors],
      warnings,
      parsed: null,
    };
  }

  // Resolve predictors
  // M-P3-2: align the "Valid formula - N predictors" count with the
  // PredictorPicker's "N/N selected" count by excluding the date column
  // and any id/group/exclude-role columns when expanding `.` — the
  // library auto-drops datetime cols for `.`, so the user-visible count
  // must match.
  const excludedSet = new Set(excludedColumns ?? []);
  const nonOutcomeCols = availableColumns.filter(
    c => c !== outcomeStr && c !== dateColumn && !excludedSet.has(c),
  );
  let resolvedPredictors: string[] = [];

  if (rhs === '.') {
    resolvedPredictors = nonOutcomeCols;
  } else if (rhs) {
    // Split on + but also handle "- term" patterns that may not have a preceding +
    // e.g., ". - date" or "x1 + x2 - x3"
    const rawTerms = rhs.split('+').map(t => t.trim()).filter(Boolean);
    // Further split terms that contain " - " (subtraction without +)
    const terms: string[] = [];
    for (const raw of rawTerms) {
      // Check for embedded subtraction: ". - date" or "term1 - term2"
      const subParts = raw.split(/\s+-\s+/);
      terms.push(subParts[0].trim());
      for (let i = 1; i < subParts.length; i++) {
        terms.push(`- ${subParts[i].trim()}`);
      }
    }

    for (const term of terms) {
      if (term.startsWith('- ') || term.startsWith('-')) continue;
      if (term.startsWith('I(')) {
        // I() expression - extract referenced columns
        const inner = term.endsWith(')') ? term.slice(2, -1) : term.slice(2);
        for (const col of availableColumns) {
          if (inner.includes(col)) {
            resolvedPredictors.push(col);
          }
        }
        continue;
      }
      if (term === '.') {
        // Dot with exclusions
        const exclusions = terms
          .filter(t => t.startsWith('- ') || t.startsWith('-'))
          .map(t => t.replace(/^-\s*/, ''));
        resolvedPredictors = nonOutcomeCols.filter(c => !exclusions.includes(c));
        break;
      }
      // Regular predictor
      if (availableColumns.length > 0) {
        if (availableColumns.includes(term)) {
          resolvedPredictors.push(term);
        } else if (term !== '') {
          errors.push(`Predictor '${term}' not found in data columns`);
        }
      }
    }
  }

  // Deduplicate
  resolvedPredictors = [...new Set(resolvedPredictors)];

  // Warnings
  if (resolvedPredictors.length === 0 && rhs && rhs !== '.' && errors.length === 0 && availableColumns.length > 0) {
    warnings.push('No predictors resolved - check column names');
  }

  if (resolvedPredictors.length > 50) {
    warnings.push(`Large number of predictors (${resolvedPredictors.length}) may slow model fitting`);
  }

  // Check if date column is accidentally included as predictor
  if (dateColumn && resolvedPredictors.includes(dateColumn) && rhs !== '.') {
    warnings.push(`Date column '${dateColumn}' included as predictor - datetime columns are auto-excluded with '.' notation`);
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    parsed: {
      outcome: outcomeStr,
      predictors: resolvedPredictors,
    },
  };
}

/**
 * Known time series model types that require a date column.
 */
export const TIME_SERIES_MODEL_TYPES = new Set([
  'arima_reg',
  'prophet_reg',
  'neural_prophet_reg',
  'exp_smoothing',
  'seasonal_reg',
  'varmax_reg',
  'tbats_reg',
  'theta_reg',
  'croston_reg',
  'arima_boost',
  'prophet_boost',
  'recursive_reg',
  'sarimax_reg',
  'stl_reg',
  'window_reg',
]);

/**
 * Model types that cannot be fitted without a date column: every engine of
 * the type takes the raw-data path and is handed the date column by the
 * library, which raises when the data has none. `window_reg` and
 * `survival_reg` also take the raw path but do not need one.
 *
 * `react-dashboard/tests/test_validate_date_required_models.py` checks this
 * list against the engine registry.
 */
export const DATE_REQUIRED_MODEL_TYPES = new Set([
  'adam_reg',
  'arfima_reg',
  'arima_boost',
  'arima_reg',
  'auto_ces',
  'auto_theta',
  'chronos_reg',
  'croston_reg',
  'dynamic_factor_reg',
  'dynamic_reg',
  'ets_boost',
  'exp_smoothing',
  'garch_multivariate_reg',
  'garch_reg',
  'markov_switch_reg',
  'neural_forecast_reg',
  'neural_prophet_reg',
  'nnetar_reg',
  'prophet_boost',
  'prophet_reg',
  'recursive_reg',
  'sarimax_reg',
  'seasonal_reg',
  'stl_boost',
  'stl_reg',
  'stoch_vol_reg',
  'tbats_reg',
  'temporal_hierarchy',
  'theta_reg',
  'unobs_comp_reg',
  'varmax_reg',
  'vecm_reg',
]);

/** Whether any of a file's columns was read as a date (dtype `datetime64[ns]`). */
export function hasDateTypedColumn(
  columns: ReadonlyArray<{ dtype?: string }> | undefined,
): boolean {
  return (columns ?? []).some((c) => typeof c.dtype === 'string' && c.dtype.startsWith('datetime'));
}

/** The blocking reason for a model that needs a date column the dataset lacks. */
export function dateRequiredMessage(modelName: string): string {
  return `${modelName} needs a date column. Assign one on the Data tab, or disable this model.`;
}

/**
 * Models that benefit from larger datasets.
 */
export const LARGE_DATASET_MODEL_TYPES = new Set([
  'boost_tree',
  'rand_forest',
  'bag_tree',
  'mlp',
  'neural_prophet_reg',
]);

export interface ModelCompatibilityWarning {
  modelName: string;
  type: 'error' | 'warning' | 'info';
  message: string;
}

/**
 * Check model compatibility with the current data configuration.
 *
 * `hasDateTypedColumn` says whether the file holds a date-typed column at all.
 * A model that needs a date column is an error (it blocks the run) only when
 * no date column is assigned and the file has none the run could pick up.
 */
export function checkModelCompatibility(
  models: Array<{ name: string; type: string; enabled: boolean }>,
  dateColumn: string | null,
  rowCount: number | null,
  fileHasDateColumn = false,
): ModelCompatibilityWarning[] {
  const warnings: ModelCompatibilityWarning[] = [];
  const enabledModels = models.filter(m => m.enabled);

  for (const model of enabledModels) {
    // TS models without date column
    if (DATE_REQUIRED_MODEL_TYPES.has(model.type) && !dateColumn && !fileHasDateColumn) {
      warnings.push({
        modelName: model.name,
        type: 'error',
        message: dateRequiredMessage(model.name),
      });
    } else if (
      (TIME_SERIES_MODEL_TYPES.has(model.type) || DATE_REQUIRED_MODEL_TYPES.has(model.type)) &&
      !dateColumn
    ) {
      warnings.push({
        modelName: model.name,
        type: 'warning',
        message: `${model.name} is a time series model and typically requires a date column`,
      });
    }

    // Large dataset models with small data
    if (LARGE_DATASET_MODEL_TYPES.has(model.type) && rowCount !== null && rowCount < 50) {
      warnings.push({
        modelName: model.name,
        type: 'warning',
        message: `${model.name} may underperform with fewer than 50 rows (have ${rowCount})`,
      });
    }
  }

  // Too many models warning
  if (enabledModels.length > 10) {
    warnings.push({
      modelName: 'All Models',
      type: 'info',
      message: `${enabledModels.length} models selected - execution may take a long time`,
    });
  }

  return warnings;
}

/**
 * Resolve a `n_jobs`-style worker setting into an effective worker count.
 * Mirrors the Python loky semantics + OOM guard in
 * `py_workflows/parallel_utils.py`:
 *   - `1`/`0`/`undefined` → sequential (1)
 *   - `-1` → all cores
 *   - `-2` → all cores minus one
 *   - any positive N → N (capped at the available cores)
 *
 * @param parallelWorkers the configured `n_jobs` value
 * @param hardwareConcurrency overridable core count (defaults to the browser's)
 */
export function resolveEffectiveWorkers(
  parallelWorkers: number | undefined,
  hardwareConcurrency?: number,
): number {
  const cores = Math.max(
    1,
    hardwareConcurrency ??
      (typeof navigator !== 'undefined' && navigator.hardwareConcurrency
        ? navigator.hardwareConcurrency
        : 4),
  );
  if (parallelWorkers == null || parallelWorkers === 0 || parallelWorkers === 1) return 1;
  if (parallelWorkers === -1) return cores;
  if (parallelWorkers === -2) return Math.max(1, cores - 1);
  if (parallelWorkers < 0) return Math.max(1, cores - 1);
  return Math.max(1, Math.min(parallelWorkers, cores));
}

/**
 * Estimate execution time in seconds based on data size and model count.
 *
 * F-BL-11: the wall-clock estimate divides the total serial fit-time by the
 * resolved parallel-worker count so a user who sets `n_jobs=8` sees a shorter
 * estimate. The result is floored at the slowest single fit (one fit can never
 * be faster than itself, regardless of worker count).
 */
export function estimateExecutionTime(
  rowCount: number,
  columnCount: number,
  modelCount: number,
  cvFolds: number,
  hasTuning: boolean,
  tunableParamCount: number,
  gridSize: number,
  /** Pre-computed total fits from the store (preferred over recalculating) */
  precomputedTotalFits?: number,
  /** Configured `n_jobs` worker setting (F-BL-11); 1/undefined = sequential. */
  parallelWorkers?: number,
): { seconds: number; label: string } {
  // Base time per model fit: roughly proportional to data size
  const baseTimePerFit = Math.max(0.5, (rowCount / 1000) * (columnCount / 10) * 0.3);

  let totalFits: number;
  if (precomputedTotalFits != null && precomputedTotalFits > 0) {
    // Use pre-computed total fits from the store (avoids exponential blowup)
    totalFits = precomputedTotalFits;
  } else {
    // Fallback: estimate conservatively. gridSize is points PER parameter,
    // but the actual grid is capped. Use gridSize directly as the tuning multiplier
    // (not gridSize^params which causes overflow).
    totalFits = modelCount * cvFolds;
    if (hasTuning && tunableParamCount > 0) {
      totalFits *= Math.min(gridSize * tunableParamCount, 500);
    }
  }

  // F-BL-11: parallelise the fit work across the resolved worker count.
  const effectiveWorkers = resolveEffectiveWorkers(parallelWorkers);
  const fitWork = baseTimePerFit * totalFits;
  const parallelFitWork = fitWork / effectiveWorkers;
  // Floor at a single fit — parallelism can never make one fit faster.
  const flooredFitWork = Math.max(parallelFitWork, baseTimePerFit);

  // Rough seconds estimate (with overhead)
  const seconds = Math.max(5, Math.ceil(flooredFitWork + 5));

  if (seconds < 60) {
    return { seconds, label: `~${seconds}s` };
  } else if (seconds < 3600) {
    const minutes = Math.ceil(seconds / 60);
    return { seconds, label: `~${minutes} min` };
  } else {
    const hours = Math.round(seconds / 3600 * 10) / 10;
    return { seconds, label: `~${hours} hr` };
  }
}
