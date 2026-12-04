import { describe, it, expect } from 'vitest';
import {
  validateFormula,
  checkModelCompatibility,
  estimateExecutionTime,
  resolveEffectiveWorkers,
  TIME_SERIES_MODEL_TYPES,
  hasDateTypedColumn,
  LARGE_DATASET_MODEL_TYPES,
} from '../formulaValidation';

// ============================================
// validateFormula tests
// ============================================

describe('validateFormula', () => {
  const columns = ['sales', 'price', 'promo', 'date', 'store_id'];

  it('should validate a simple valid formula', () => {
    const result = validateFormula('sales ~ price + promo', columns);
    expect(result.valid).toBe(true);
    expect(result.errors).toHaveLength(0);
    expect(result.parsed?.outcome).toBe('sales');
    expect(result.parsed?.predictors).toEqual(['price', 'promo']);
  });

  it('should validate dot notation', () => {
    const result = validateFormula('sales ~ .', columns);
    expect(result.valid).toBe(true);
    expect(result.parsed?.predictors).toEqual(['price', 'promo', 'date', 'store_id']);
  });

  it('should reject formula without tilde', () => {
    const result = validateFormula('sales price', columns);
    expect(result.valid).toBe(false);
    expect(result.errors).toContain(
      "Formula must contain '~' separating outcome from predictors (e.g., 'y ~ x1 + x2')"
    );
  });

  it('should reject empty formula', () => {
    const result = validateFormula('', columns);
    expect(result.valid).toBe(false);
    expect(result.errors).toContain('Formula is empty');
  });

  it('should flag missing outcome variable', () => {
    const result = validateFormula('nonexistent ~ price', columns);
    expect(result.valid).toBe(false);
    expect(result.errors[0]).toContain("'nonexistent' not found");
  });

  it('should flag missing predictor', () => {
    const result = validateFormula('sales ~ missing_col + price', columns);
    expect(result.valid).toBe(false);
    expect(result.errors[0]).toContain("'missing_col' not found");
  });

  it('should handle I() transformations', () => {
    const result = validateFormula('sales ~ price + I(price**2)', columns);
    expect(result.valid).toBe(true);
    expect(result.parsed?.predictors).toContain('price');
  });

  it('should handle dot with exclusions', () => {
    const result = validateFormula('sales ~ . - date', columns);
    expect(result.valid).toBe(true);
    expect(result.parsed?.predictors).not.toContain('date');
    expect(result.parsed?.predictors).toContain('price');
  });

  it('should reject an empty right-hand side', () => {
    // R cannot parse `y ~` either; an empty RHS blocks the run (spec builder-run-gating-fixes AC4a).
    const result = validateFormula('sales ~ ', columns);
    expect(result.valid).toBe(false);
    expect(result.errors).toContain("No predictors specified after '~'");
  });

  it('should warn about date column as predictor', () => {
    const result = validateFormula('sales ~ date + price', columns, 'date');
    expect(result.valid).toBe(true);
    expect(result.warnings.length).toBeGreaterThan(0);
    expect(result.warnings[0]).toContain('date');
  });

  it('should warn about large predictor count', () => {
    const manyCols = Array.from({ length: 60 }, (_, i) => `col_${i}`);
    const result = validateFormula('col_0 ~ .', manyCols);
    expect(result.valid).toBe(true);
    expect(result.warnings.some(w => w.includes('Large number'))).toBe(true);
  });

  it('should work with no columns (syntax-only validation)', () => {
    const result = validateFormula('y ~ x1 + x2', []);
    expect(result.valid).toBe(true);
    expect(result.parsed?.outcome).toBe('y');
  });

  it('should handle empty outcome before tilde', () => {
    const result = validateFormula(' ~ price', columns);
    expect(result.valid).toBe(false);
    expect(result.errors).toContain("No outcome variable specified before '~'");
  });

  // ------------------------------------------------------------------
  // M-P3-2 regressions — predictor count must match PredictorPicker.
  // ------------------------------------------------------------------
  describe('M-P3-2: predictor count aligns with PredictorPicker', () => {
    it('excludes the date column when expanding `.`', () => {
      const result = validateFormula('sales ~ .', columns, 'date');
      expect(result.parsed?.predictors).not.toContain('date');
      // 5 total cols, drop outcome (sales) + date → 3 predictors.
      expect(result.parsed?.predictors).toEqual(['price', 'promo', 'store_id']);
    });

    it('excludes group/id/exclude-role columns when expanding `.`', () => {
      // Phase 3 example: 20 cols with outcome=refinery_kbd, date=date,
      // group=country. Expect 20 - 3 = 17 predictors.
      const cols = [
        'refinery_kbd', 'date', 'country',
        'p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9',
        'p10', 'p11', 'p12', 'p13', 'p14', 'p15', 'p16', 'p17',
      ];
      const result = validateFormula(
        'refinery_kbd ~ .',
        cols,
        'date',
        ['country'],
      );
      expect(result.parsed?.predictors).toHaveLength(17);
      expect(result.parsed?.predictors).not.toContain('country');
      expect(result.parsed?.predictors).not.toContain('date');
      expect(result.parsed?.predictors).not.toContain('refinery_kbd');
    });

    it('excluded-columns param is optional (backward compatibility)', () => {
      const result = validateFormula('sales ~ .', columns);
      // No date or excluded cols → all non-outcome cols included.
      expect(result.parsed?.predictors).toEqual(['price', 'promo', 'date', 'store_id']);
    });
  });
});

// ============================================
// checkModelCompatibility tests
// ============================================

describe('checkModelCompatibility', () => {
  it('blocks a model that needs a date column when the file has none', () => {
    const models = [
      { name: 'ARIMA', type: 'arima_reg', enabled: true },
      { name: 'Linear', type: 'linear_reg', enabled: true },
    ];
    const warnings = checkModelCompatibility(models, null, 1000);
    expect(warnings).toEqual([
      {
        modelName: 'ARIMA',
        type: 'error',
        message: 'ARIMA needs a date column. Assign one on the Data tab, or disable this model.',
      },
    ]);
  });

  it('covers date-needing models the older time-series list left out', () => {
    for (const type of ['garch_reg', 'nnetar_reg', 'adam_reg', 'vecm_reg', 'dynamic_reg']) {
      const [w] = checkModelCompatibility([{ name: type, type, enabled: true }], null, 1000);
      expect(w.type).toBe('error');
    }
  });

  it('only notes it when the file has a date column that is not assigned', () => {
    const models = [{ name: 'ARIMA', type: 'arima_reg', enabled: true }];
    const warnings = checkModelCompatibility(models, null, 1000, true);
    expect(warnings).toHaveLength(1);
    expect(warnings[0].type).toBe('warning');
  });

  it('does not block window_reg, which fits without a date column', () => {
    const models = [{ name: 'Window', type: 'window_reg', enabled: true }];
    const warnings = checkModelCompatibility(models, null, 1000);
    expect(warnings).toHaveLength(1);
    expect(warnings[0].type).toBe('warning');
  });

  it('reads a date-typed column from the parsed dtypes', () => {
    expect(hasDateTypedColumn([{ dtype: 'float64' }, { dtype: 'datetime64[ns]' }])).toBe(true);
    expect(hasDateTypedColumn([{ dtype: 'float64' }, { dtype: 'object' }])).toBe(false);
    expect(hasDateTypedColumn(undefined)).toBe(false);
  });

  it('should not warn about TS models when date column exists', () => {
    const models = [
      { name: 'ARIMA', type: 'arima_reg', enabled: true },
    ];
    const warnings = checkModelCompatibility(models, 'date', 1000);
    expect(warnings.length).toBe(0);
  });

  it('should warn about tree models with small datasets', () => {
    const models = [
      { name: 'XGBoost', type: 'boost_tree', enabled: true },
    ];
    const warnings = checkModelCompatibility(models, 'date', 30);
    expect(warnings.length).toBe(1);
    expect(warnings[0].message).toContain('fewer than 50 rows');
  });

  it('should warn when many models selected', () => {
    const models = Array.from({ length: 12 }, (_, i) => ({
      name: `Model ${i}`,
      type: 'linear_reg',
      enabled: true,
    }));
    const warnings = checkModelCompatibility(models, 'date', 1000);
    expect(warnings.some(w => w.message.includes('12 models'))).toBe(true);
  });

  it('should skip disabled models', () => {
    const models = [
      { name: 'ARIMA', type: 'arima_reg', enabled: false },
    ];
    const warnings = checkModelCompatibility(models, null, 1000);
    expect(warnings.length).toBe(0);
  });

  it('should not warn when row count is null', () => {
    const models = [
      { name: 'XGBoost', type: 'boost_tree', enabled: true },
    ];
    const warnings = checkModelCompatibility(models, 'date', null);
    expect(warnings.length).toBe(0);
  });
});

// ============================================
// estimateExecutionTime tests
// ============================================

describe('estimateExecutionTime', () => {
  it('should return seconds label for small workloads', () => {
    const result = estimateExecutionTime(100, 5, 1, 3, false, 0, 5);
    expect(result.seconds).toBeGreaterThan(0);
    expect(result.label).toMatch(/~\d+s/);
  });

  it('should return minutes label for larger workloads', () => {
    const result = estimateExecutionTime(10000, 20, 5, 5, true, 1, 5);
    expect(result.seconds).toBeGreaterThan(60);
    expect(result.label).toMatch(/~\d+ min/);
  });

  it('should increase with more models', () => {
    const small = estimateExecutionTime(1000, 10, 1, 5, false, 0, 5);
    const large = estimateExecutionTime(1000, 10, 5, 5, false, 0, 5);
    expect(large.seconds).toBeGreaterThan(small.seconds);
  });

  it('should increase with tuning', () => {
    const noTune = estimateExecutionTime(1000, 10, 1, 5, false, 0, 5);
    const withTune = estimateExecutionTime(1000, 10, 1, 5, true, 2, 10);
    expect(withTune.seconds).toBeGreaterThan(noTune.seconds);
  });

  // F-BL-11: the estimate divides the serial fit-time by the resolved worker
  // count, so more workers => a smaller (or equal, when floored) estimate.
  it('should shrink with more parallel workers', () => {
    // Large precomputed fit count so the per-fit floor doesn't dominate.
    const sequential = estimateExecutionTime(20000, 20, 5, 5, true, 2, 10, 4000, 1);
    const parallel = estimateExecutionTime(20000, 20, 5, 5, true, 2, 10, 4000, 4);
    expect(parallel.seconds).toBeLessThan(sequential.seconds);
  });

  it('should treat n_jobs=1 / undefined identically (sequential)', () => {
    const undef = estimateExecutionTime(20000, 20, 5, 5, true, 2, 10, 4000);
    const one = estimateExecutionTime(20000, 20, 5, 5, true, 2, 10, 4000, 1);
    expect(undef.seconds).toBe(one.seconds);
  });
});

describe('resolveEffectiveWorkers', () => {
  it('treats 1 / 0 / undefined as sequential', () => {
    expect(resolveEffectiveWorkers(1, 8)).toBe(1);
    expect(resolveEffectiveWorkers(0, 8)).toBe(1);
    expect(resolveEffectiveWorkers(undefined, 8)).toBe(1);
  });

  it('resolves -1 to all cores and -2 to cores-1', () => {
    expect(resolveEffectiveWorkers(-1, 8)).toBe(8);
    expect(resolveEffectiveWorkers(-2, 8)).toBe(7);
  });

  it('caps a positive count at the available cores', () => {
    expect(resolveEffectiveWorkers(4, 8)).toBe(4);
    expect(resolveEffectiveWorkers(16, 8)).toBe(8);
  });
});

// ============================================
// Constants tests
// ============================================

describe('TIME_SERIES_MODEL_TYPES', () => {
  it('should include known time series model types', () => {
    expect(TIME_SERIES_MODEL_TYPES.has('arima_reg')).toBe(true);
    expect(TIME_SERIES_MODEL_TYPES.has('prophet_reg')).toBe(true);
    expect(TIME_SERIES_MODEL_TYPES.has('exp_smoothing')).toBe(true);
    expect(TIME_SERIES_MODEL_TYPES.has('tbats_reg')).toBe(true);
  });

  it('should not include non-TS models', () => {
    expect(TIME_SERIES_MODEL_TYPES.has('linear_reg')).toBe(false);
    expect(TIME_SERIES_MODEL_TYPES.has('boost_tree')).toBe(false);
  });
});

describe('LARGE_DATASET_MODEL_TYPES', () => {
  it('should include tree-based and neural models', () => {
    expect(LARGE_DATASET_MODEL_TYPES.has('boost_tree')).toBe(true);
    expect(LARGE_DATASET_MODEL_TYPES.has('rand_forest')).toBe(true);
    expect(LARGE_DATASET_MODEL_TYPES.has('mlp')).toBe(true);
  });
});
