/**
 * Tests for Code Generator utility functions.
 *
 * Verifies that each section generator produces syntactically valid Python
 * code fragments matching the py-tidymodels API conventions from CLAUDE.md.
 */

import { describe, it, expect } from 'vitest';
import {
  generateDataLoading,
  generateRecipe,
  generateModel,
  generateWorkflow,
  generateSplit,
  generateCV,
  generateTuning,
  generateExecution,
  generateEvaluation,
  generateForecasting,
  generateConformal,
  generateInterpretation,
  generateReconciliation,
  generateImports,
  generateFullScript,
  type CodeSection,
} from '../codeGenerator';
import { formatTimeSeriesValue } from '../timeSeriesFormatters';

// ---------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------

function assertSection(section: CodeSection, expectedId: string, partialContent: string) {
  expect(section.sectionId).toBe(expectedId);
  expect(section.code).toContain(partialContent);
}

const baseDataConfig = {
  outcomeColumn: 'y',
  dateColumn: 'date',
  groupColumn: '',
  splitType: 'time' as const,
  trainTestSplit: 0.8,
  fileName: '',
  columns: [] as string[],
  columnsLoaded: false,
};

const baseWfConfig = {
  name: 'test_workflow',
  fitMode: 'standard' as const,
  cvFolds: 5,
  tuningMethod: 'none' as const,
  tuningGridSize: 10,
  tuningMaxIterations: 20,
  raceBurnIn: 4,
  raceConfidence: 0.05,
  raceMinMargin: 0.05,
  simAnnealRestart: true,
  simAnnealCooling: 0.9,
  primaryMetric: 'rmse',
  metrics: ['rmse', 'rsq', 'mae'] as string[],
  parallelWorkers: 1,
};

const baseTSConfig = {
  splitType: 'time' as const,
  useExplicitDates: false,
  initial: 100,
  assess: 12,
  skip: 0,
  slices: 1,
  cumulative: false,
  trainTestSplit: 0.8,
  cvEnabled: true,
  // 'rows' → bare integer windows (matches the run-payload formatter where
  // 'rows' returns the raw number rather than a "<n> <unit>" string).
  windowUnit: 'rows' as const,
};

// ---------------------------------------------------------------
// Data Loading
// ---------------------------------------------------------------

describe('generateDataLoading', () => {
  it('generates basic CSV read', () => {
    const section = generateDataLoading(baseDataConfig);
    assertSection(section, 'data', 'pd.read_csv');
  });

  it('includes date parsing when dateColumn is set', () => {
    const section = generateDataLoading(baseDataConfig);
    expect(section.code).toContain('pd.to_datetime');
    expect(section.code).toContain('"date"');
    expect(section.code).toContain('sort_values');
  });

  it('uses custom filename', () => {
    const section = generateDataLoading(baseDataConfig, 'my_data.csv');
    expect(section.code).toContain('"my_data.csv"');
  });

  it('omits date parsing when no date column', () => {
    const config = { ...baseDataConfig, dateColumn: '' };
    const section = generateDataLoading(config);
    expect(section.code).not.toContain('pd.to_datetime');
  });

  it('includes group column comment', () => {
    const config = { ...baseDataConfig, groupColumn: 'store_id' };
    const section = generateDataLoading(config);
    expect(section.code).toContain('Group column: store_id');
  });

  it('emits select_vintage when an as-of date is set', () => {
    const config = {
      ...baseDataConfig,
      groupColumn: 'region',
      asOf: { vintageColumn: 'as_of_date', asOfDate: '2024-06-30', selection: 'latest' as const },
    };
    const section = generateDataLoading(config);
    expect(section.code).toContain('select_vintage');
    expect(section.code).toContain('as_of_col="as_of_date"');
    expect(section.code).toContain('vintage_date="2024-06-30"');
    expect(section.code).toContain('date_column="date"');
    expect(section.code).toContain('group_by="region"');
    const imports = generateImports({
      models: [],
      recipes: [],
      dataConfig: config,
      workflowSetConfig: baseWfConfig,
    });
    expect(imports.code).toContain('from py_backtest.vintage_utils import select_vintage');
  });
});

// ---------------------------------------------------------------
// Recipe Generation
// ---------------------------------------------------------------

describe('generateRecipe', () => {
  it('returns placeholder when no recipes configured', () => {
    const section = generateRecipe([]);
    expect(section.code).toContain('No recipes configured');
  });

  it('generates single recipe with formula', () => {
    const recipes = [{
      name: 'Basic Recipe',
      formula: 'y ~ x1 + x2',
      steps: [],
    }];
    const section = generateRecipe(recipes);
    expect(section.code).toContain('Recipe("y ~ x1 + x2")');
    expect(section.code).toContain('recipe = (');
  });

  it('keeps a multi-line recipe name inside one comment line', () => {
    const section = generateRecipe([
      { name: 'Basic\nimport os\r\nos.system("x")', formula: 'y ~ x1', steps: [] },
    ]);
    const lines = section.code.split('\n');
    expect(lines).toContain('# Basic import os os.system("x")');
    expect(lines.some((line) => line.trim().startsWith('import os'))).toBe(false);
    expect(lines.some((line) => line.trim().startsWith('os.system'))).toBe(false);
  });

  it('escapes quotes, backslashes and line breaks in formulas, columns and parameters', () => {
    const section = generateRecipe([
      {
        name: 'R',
        formula: 'y ~ x")\nimport os\n("',
        steps: [
          {
            type: 'step_lag',
            columns: ['a"b', 'c\\'],
            enabled: true,
            params: { lags: [1], prefix: 'p\\", evil="1' },
          },
        ],
      },
    ]);
    expect(section.code).toContain('Recipe("y ~ x\\")\\nimport os\\n(\\"")');
    expect(section.code).toContain('"a\\"b"');
    expect(section.code).toContain('"c\\\\"');
    expect(section.code).toContain('"p\\\\\\", evil=\\"1"');
    expect(section.code.split('\n').some((line) => line.trim().startsWith('import os'))).toBe(false);
  });

  it('emits a variable-shortlist provenance comment when stamped', () => {
    const recipes = [{
      name: 'Formula 1: x1 + x2',
      formula: 'y ~ x1 + x2',
      steps: [],
      sourceShortlist: {
        id: 'shortlist-1',
        familyId: 'fam',
        version: 2,
        name: 'Linear screen',
        stage: 'after VIF',
      },
    }];
    const section = generateRecipe(recipes);
    expect(section.code).toContain(
      '# Variable shortlist: Linear screen · v2 · after VIF [shortlist-1]',
    );
  });

  it('generates step_lag with lags= parameter (CLAUDE.md convention)', () => {
    const recipes = [{
      name: 'TS Recipe',
      formula: 'y ~ .',
      steps: [{
        type: 'step_lag',
        columns: ['x1'],
        enabled: true,
        params: { lags: [1, 7, 14] },
      }],
    }];
    const section = generateRecipe(recipes);
    expect(section.code).toContain('step_lag');
    expect(section.code).toContain('lags=[1, 7, 14]');
  });

  it('generates step_ewm with statistics= parameter (CLAUDE.md convention)', () => {
    const recipes = [{
      name: 'EWM Recipe',
      formula: 'y ~ .',
      steps: [{
        type: 'step_ewm',
        columns: 'all_numeric',
        enabled: true,
        params: { statistics: ['mean', 'std'] },
      }],
    }];
    const section = generateRecipe(recipes);
    expect(section.code).toContain('statistics=["mean", "std"]');
    // 'all_numeric' exports as all_numeric(): the export must reproduce the
    // selector the backend executor ran (all_numeric includes the outcome).
    expect(section.code).toContain('all_numeric()');
  });

  it('generates step_stationary with test= parameter (CLAUDE.md convention)', () => {
    const recipes = [{
      name: 'Stationary Recipe',
      formula: 'y ~ .',
      steps: [{
        type: 'step_stationary',
        columns: ['x1'],
        enabled: true,
        params: { test: 'adf' },
      }],
    }];
    const section = generateRecipe(recipes);
    expect(section.code).toContain('test="adf"');
  });

  it('skips disabled steps', () => {
    const recipes = [{
      name: 'Recipe',
      formula: 'y ~ .',
      steps: [
        { type: 'step_normalize', columns: 'all_numeric', enabled: false, params: {} },
        { type: 'step_center', columns: 'all_numeric', enabled: true, params: {} },
      ],
    }];
    const section = generateRecipe(recipes);
    expect(section.code).not.toContain('step_normalize');
    expect(section.code).toContain('step_center');
  });

  it('generates multiple recipes with indexed variable names', () => {
    const recipes = [
      { name: 'Recipe A', formula: 'y ~ x1', steps: [] },
      { name: 'Recipe B', formula: 'y ~ x1 + x2', steps: [] },
    ];
    const section = generateRecipe(recipes);
    expect(section.code).toContain('recipe_1 = (');
    expect(section.code).toContain('recipe_2 = (');
  });

  it('converts column selector constants to Python functions', () => {
    const recipes = [{
      name: 'Recipe',
      formula: 'y ~ .',
      steps: [
        { type: 'step_normalize', columns: 'all_numeric', enabled: true, params: {} },
        { type: 'step_dummy', columns: 'all_nominal', enabled: true, params: {} },
      ],
    }];
    const section = generateRecipe(recipes);
    // Store names map 1:1 to the py_recipes selector the backend runs
    // (workflow_executor.resolve_selector_name): all_numeric -> all_numeric(),
    // all_nominal -> all_nominal(). The export must reproduce the run.
    expect(section.code).toContain('all_numeric()');
    expect(section.code).toContain('all_nominal()');
    expect(section.code).not.toContain('all_numeric_predictors()');
    expect(section.code).not.toContain('all_nominal_predictors()');
  });

  it('keeps all_numeric_predictors / all_nominal_predictors mapped to themselves', () => {
    const recipes = [{
      name: 'Recipe',
      formula: 'y ~ .',
      steps: [
        { type: 'step_normalize', columns: 'all_numeric_predictors', enabled: true, params: {} },
        { type: 'step_dummy', columns: 'all_nominal_predictors', enabled: true, params: {} },
      ],
    }];
    const section = generateRecipe(recipes);
    expect(section.code).toContain('step_normalize(columns=all_numeric_predictors())');
    expect(section.code).toContain('all_nominal_predictors()');
  });
});

// ---------------------------------------------------------------
// Model Generation
// ---------------------------------------------------------------

describe('generateModel', () => {
  it('returns placeholder when no models enabled', () => {
    const section = generateModel([]);
    expect(section.code).toContain('No models configured');
  });

  it('generates single model with engine', () => {
    const models = [{
      type: 'linear_reg',
      name: 'Linear Regression',
      engine: 'sklearn',
      enabled: true,
      params: [],
    }];
    const section = generateModel(models);
    expect(section.code).toContain('model_spec = linear_reg().set_engine("sklearn")');
  });

  it('generates model with tune() parameters', () => {
    const models = [{
      type: 'boost_tree',
      name: 'XGBoost',
      engine: 'xgboost',
      enabled: true,
      params: [
        { name: 'trees', value: 500, tune: false },
        { name: 'learn_rate', value: undefined, tune: true },
        { name: 'tree_depth', value: undefined, tune: true },
      ],
    }];
    const section = generateModel(models);
    expect(section.code).toContain('trees=500');
    expect(section.code).toContain('learn_rate=tune()');
    expect(section.code).toContain('tree_depth=tune()');
    expect(section.code).toContain('.set_engine("xgboost")');
  });

  it('generates multiple models with indexed names', () => {
    const models = [
      { type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] },
      { type: 'rand_forest', name: 'RF', engine: 'sklearn', enabled: true, params: [] },
    ];
    const section = generateModel(models);
    expect(section.code).toContain('model_1 = ');
    expect(section.code).toContain('model_2 = ');
  });

  it('skips disabled models', () => {
    const models = [
      { type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: false, params: [] },
      { type: 'rand_forest', name: 'RF', engine: 'sklearn', enabled: true, params: [] },
    ];
    const section = generateModel(models);
    expect(section.code).not.toContain('linear_reg');
    expect(section.code).toContain('model_spec = rand_forest');
  });
});

// ---------------------------------------------------------------
// Workflow Generation
// ---------------------------------------------------------------

describe('generateWorkflow', () => {
  it('generates single workflow for 1 recipe + 1 model', () => {
    const recipes = [{ name: 'R1', formula: 'y ~ .', steps: [] }];
    const models = [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }];
    const section = generateWorkflow(recipes, models);
    expect(section.code).toContain('Workflow()');
    expect(section.code).toContain('.add_recipe(recipe)');
    expect(section.code).toContain('.add_model(model_spec)');
    expect(section.code).not.toContain('WorkflowSet');
  });

  it('generates WorkflowSet for multiple models', () => {
    const recipes = [{ name: 'R1', formula: 'y ~ .', steps: [] }];
    const models = [
      { type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] },
      { type: 'rand_forest', name: 'RF', engine: 'sklearn', enabled: true, params: [] },
    ];
    const section = generateWorkflow(recipes, models);
    expect(section.code).toContain('WorkflowSet.from_cross');
    expect(section.code).toContain('"LM": model_1');
    expect(section.code).toContain('"RF": model_2');
    // from_cross takes `recipes=` (there is no `preprocessors` argument).
    expect(section.code).toContain('recipes={');
    expect(section.code).not.toContain('preprocessors');
  });

  it('generates WorkflowSet for multiple recipes', () => {
    const recipes = [
      { name: 'Simple', formula: 'y ~ x1', steps: [] },
      { name: 'Full', formula: 'y ~ .', steps: [] },
    ];
    const models = [
      { type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] },
    ];
    const section = generateWorkflow(recipes, models);
    expect(section.code).toContain('WorkflowSet.from_cross');
    expect(section.code).toContain('"Simple": recipe_1');
    expect(section.code).toContain('"Full": recipe_2');
  });
});

// ---------------------------------------------------------------
// Split Generation
// ---------------------------------------------------------------

describe('generateSplit', () => {
  it('generates time-based split with date column', () => {
    const section = generateSplit(baseDataConfig, baseTSConfig);
    expect(section.code).toContain('initial_time_split');
    expect(section.code).toContain('date_column="date"');
    expect(section.code).toContain('prop=0.8');
  });

  it('generates standard split for non-time data', () => {
    const config = { ...baseDataConfig, splitType: 'random' as const };
    const section = generateSplit(config);
    expect(section.code).toContain('initial_split(df, prop=0.8)');
    expect(section.code).not.toContain('initial_time_split');
  });

  it('includes train/test extraction', () => {
    const section = generateSplit(baseDataConfig);
    expect(section.code).toContain('train_data = split.training()');
    expect(section.code).toContain('test_data = split.testing()');
  });

  // Explicit-date parity: when useExplicitDates is on and all four dates are
  // present, the code must emit initial_time_split(train_start=..., test_end=...)
  // mirroring py_rsample.initial_time_split's explicit-date signature — NOT prop.
  it('emits explicit-date initial_time_split when useExplicitDates is on with all four dates', () => {
    const tsConfig = {
      ...baseTSConfig,
      useExplicitDates: true,
      trainStartDate: '2020-01-01',
      trainEndDate: '2021-12-31',
      testStartDate: '2022-01-01',
      testEndDate: '2022-06-30',
    };
    const section = generateSplit(baseDataConfig, tsConfig);
    expect(section.code).toContain('initial_time_split');
    expect(section.code).toContain('date_column="date"');
    expect(section.code).toContain('train_start="2020-01-01"');
    expect(section.code).toContain('train_end="2021-12-31"');
    expect(section.code).toContain('test_start="2022-01-01"');
    expect(section.code).toContain('test_end="2022-06-30"');
    // The proportion is overridden by explicit dates — no prop= when dates win.
    expect(section.code).not.toContain('prop=');
  });

  it('falls back to prop-based split when useExplicitDates is on but a date is missing', () => {
    const tsConfig = {
      ...baseTSConfig,
      useExplicitDates: true,
      trainStartDate: '2020-01-01',
      trainEndDate: '2021-12-31',
      testStartDate: '2022-01-01',
      // testEndDate missing → cannot use explicit dates
    };
    const section = generateSplit(baseDataConfig, tsConfig);
    expect(section.code).toContain('initial_time_split(df, prop=0.8');
    expect(section.code).not.toContain('train_start=');
  });

  it('uses tsConfig.splitType=random to emit initial_split even when dataConfig says time', () => {
    const tsConfig = { ...baseTSConfig, splitType: 'random' as const };
    const section = generateSplit(baseDataConfig, tsConfig);
    expect(section.code).toContain('initial_split(df, prop=0.8)');
    expect(section.code).not.toContain('initial_time_split');
  });
});

// ---------------------------------------------------------------
// CV Generation
// ---------------------------------------------------------------

describe('generateCV', () => {
  it('generates time_series_cv for time data', () => {
    const section = generateCV(baseDataConfig, baseTSConfig);
    expect(section.code).toContain('time_series_cv');
    expect(section.code).toContain('initial=100');
    expect(section.code).toContain('assess=12');
  });

  it('includes optional parameters when set', () => {
    const tsConfig = { ...baseTSConfig, skip: 2, slices: 4, cumulative: true };
    const section = generateCV(baseDataConfig, tsConfig);
    expect(section.code).toContain('skip=2');
    // py_rsample.time_series_cv uses `slice_limit=`, not `slices=`.
    expect(section.code).toContain('slice_limit=4');
    expect(section.code).not.toContain('slices=4');
    expect(section.code).toContain('cumulative=True');
  });

  // Parity: the run payload (workflowExecutionService) ALWAYS sends skip,
  // slice_limit, and cumulative. The generated code must match that exactly,
  // even at default values, so a copy-pasted script reproduces the run.
  it('always emits skip=, slice_limit=, and cumulative= for round-trip parity', () => {
    // baseTSConfig: skip=0, slices=1, cumulative=false
    const section = generateCV(baseDataConfig, baseTSConfig);
    expect(section.code).toContain('skip=0');
    expect(section.code).toContain('slice_limit=1');
    expect(section.code).toContain('cumulative=False');
  });

  // Parity: period units must be emitted as quoted "<n> <unit>" strings,
  // matching the formatTimeSeriesValue mapping used to build the payload.
  it('unit-formats initial/assess/skip for non-row window units', () => {
    const tsConfig = {
      ...baseTSConfig,
      initial: 2,
      assess: 3,
      skip: 1,
      slices: 6,
      cumulative: true,
      windowUnit: 'years' as const,
    };
    const section = generateCV(baseDataConfig, tsConfig);
    expect(section.code).toContain('initial="2 years"');
    expect(section.code).toContain('assess="3 years"');
    expect(section.code).toContain('skip="1 years"');
    expect(section.code).toContain('slice_limit=6');
    expect(section.code).toContain('cumulative=True');
  });

  // Per-field units override the shared windowUnit, mirroring the payload's
  // initialUnit/assessUnit/skipUnit || windowUnit fallback.
  it('honours per-field units (initialUnit/assessUnit/skipUnit) over windowUnit', () => {
    const tsConfig = {
      ...baseTSConfig,
      initial: 1,
      assess: 3,
      skip: 0,
      windowUnit: 'months' as const,
      initialUnit: 'years' as const,
      assessUnit: 'months' as const,
      skipUnit: 'rows' as const,
    };
    const section = generateCV(baseDataConfig, tsConfig);
    expect(section.code).toContain('initial="1 years"');
    expect(section.code).toContain('assess="3 months"');
    // skipUnit='rows' → bare integer, not a string.
    expect(section.code).toContain('skip=0');
    expect(section.code).not.toContain('skip="0 rows"');
  });

  it('generates vfold_cv for non-time data', () => {
    const config = { ...baseDataConfig, splitType: 'random' as const };
    const section = generateCV(config, undefined, baseWfConfig);
    expect(section.code).toContain('vfold_cv(train_data, v=5, seed=42)');
  });

  it('uses tsConfig.splitType to choose vfold_cv vs time_series_cv', () => {
    // dataConfig says time, but the panel says random → vfold_cv path.
    const tsConfig = { ...baseTSConfig, splitType: 'random' as const };
    const section = generateCV(baseDataConfig, tsConfig, baseWfConfig);
    expect(section.code).toContain('vfold_cv(train_data, v=5, seed=42)');
    expect(section.code).not.toContain('time_series_cv');
  });
});

// ---------------------------------------------------------------
// Tuning Generation
// ---------------------------------------------------------------

describe('generateTuning', () => {
  it('generates fit_resamples when no tuning needed', () => {
    const models = [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }];
    const section = generateTuning(baseWfConfig, models, [{ name: 'R1', formula: 'y ~ .', steps: [] }]);
    expect(section.code).toContain('fit_resamples');
    expect(section.code).toContain('metric_set(rmse, r_squared, mae)');
  });

  it('generates tune_grid when tuning method is grid', () => {
    const config = { ...baseWfConfig, tuningMethod: 'grid' as const };
    const models = [{
      type: 'boost_tree', name: 'XGB', engine: 'xgboost', enabled: true,
      params: [{ name: 'trees', value: undefined, tune: true }],
    }];
    const section = generateTuning(config, models, [{ name: 'R1', formula: 'y ~ .', steps: [] }]);
    expect(section.code).toContain('tune_grid');
    expect(section.code).toContain('grid=10');
    // An integer grid is expanded from param_info; without it tune_grid raises
    // "param_info required when grid is an integer or None".
    expect(section.code).toContain('param_info = {');
    expect(section.code).toContain('param_info=param_info');
  });

  it('generates tune_bayes with BayesControl and an explicit param_info dict', () => {
    const config = { ...baseWfConfig, tuningMethod: 'bayes' as const, tuningMaxIterations: 30 };
    const models = [{
      type: 'boost_tree', name: 'XGB', engine: 'xgboost', enabled: true,
      params: [{ name: 'trees', value: undefined, tune: true, tuneRange: [50, 500] as [number, number] }],
    }];
    const section = generateTuning(config, models, [{ name: 'R1', formula: 'y ~ .', steps: [] }]);
    expect(section.code).toContain('tune_bayes');
    expect(section.code).toContain('BayesControl(n_iter=30)');
    expect(section.code).toContain('control=control');
    // Regression: tune_bayes raises ValueError("param_info is required for
    // Bayesian optimization") when param_info is omitted -- the generated
    // script previously never emitted it at all, so every exported bayes
    // script was broken on the first run.
    expect(section.code).toContain("param_info = {");
    expect(section.code).toContain("'trees': {'range': (50, 500)");
    expect(section.code).toContain('param_info=param_info');
  });

  it('generates tune_race_anova with RaceControl and an explicit param_info dict', () => {
    const config = { ...baseWfConfig, tuningMethod: 'race_anova' as const };
    const models = [{
      type: 'boost_tree', name: 'XGB', engine: 'xgboost', enabled: true,
      params: [{ name: 'trees', value: undefined, tune: true, tuneRange: [50, 500] as [number, number] }],
    }];
    const section = generateTuning(config, models, [{ name: 'R1', formula: 'y ~ .', steps: [] }]);
    expect(section.code).toContain('tune_race_anova');
    expect(section.code).toContain('RaceControl');
    // RaceControl has no `verbose` field (it is `verbose_elim`); passing it
    // raises TypeError.
    expect(section.code).not.toContain('verbose=True');
    expect(section.code).toContain('grid=10');
    // Regression: tune_race_anova also raises ValueError when param_info and
    // grid are both omitted/None.
    expect(section.code).toContain('param_info = {');
    expect(section.code).toContain('param_info=param_info');
  });

  it('generates tune_sim_anneal with SimAnnealControl and an explicit param_info dict', () => {
    const config = { ...baseWfConfig, tuningMethod: 'sim_anneal' as const, simAnnealRestart: false, simAnnealCooling: 0.85 };
    const models = [{
      type: 'boost_tree', name: 'XGB', engine: 'xgboost', enabled: true,
      params: [{ name: 'trees', value: undefined, tune: true, tuneRange: [50, 500] as [number, number] }],
    }];
    const section = generateTuning(config, models, [{ name: 'R1', formula: 'y ~ .', steps: [] }]);
    expect(section.code).toContain('tune_sim_anneal');
    expect(section.code).toContain('SimAnnealControl');
    expect(section.code).toContain('restart_after=None');
    expect(section.code).toContain('cooling_rate=0.85');
    // The iteration budget is a field of the control, not a tune_sim_anneal
    // argument (`iter=` raises TypeError).
    expect(section.code).toContain('control.max_iter = 20');
    expect(section.code).not.toMatch(/\biter=/);
    // Regression: tune_sim_anneal raises ValueError("param_info is required
    // for simulated annealing") when omitted.
    expect(section.code).toContain('param_info = {');
    expect(section.code).toContain('param_info=param_info');
  });

  it('generates tune_genetic with an explicit param_info dict', () => {
    const config = { ...baseWfConfig, tuningMethod: 'genetic' as const };
    const models = [{
      type: 'boost_tree', name: 'XGB', engine: 'xgboost', enabled: true,
      params: [{ name: 'trees', value: undefined, tune: true, tuneRange: [50, 500] as [number, number] }],
    }];
    const section = generateTuning(config, models, [{ name: 'R1', formula: 'y ~ .', steps: [] }]);
    expect(section.code).toContain('tune_genetic');
    // Regression: tune_genetic raises ValueError("param_info is required for
    // genetic algorithm tuning") when omitted.
    expect(section.code).toContain('param_info = {');
    expect(section.code).toContain('param_info=param_info');
  });

  it('generates tune_random with size= (not the nonexistent grid= kwarg) and param_info', () => {
    const config = { ...baseWfConfig, tuningMethod: 'random' as const, tuningGridSize: 15 };
    const models = [{
      type: 'boost_tree', name: 'XGB', engine: 'xgboost', enabled: true,
      params: [{ name: 'trees', value: undefined, tune: true, tuneRange: [50, 500] as [number, number] }],
    }];
    const section = generateTuning(config, models, [{ name: 'R1', formula: 'y ~ .', steps: [] }]);
    expect(section.code).toContain('tune_random');
    // Regression: tune_random's signature is (workflow, resamples,
    // param_info=None, size=20, ...) -- there is no `grid=` kwarg at all, so
    // `tune_random(..., grid=15, ...)` raised TypeError immediately.
    expect(section.code).toContain('size=15');
    expect(section.code).not.toContain('grid=15');
    expect(section.code).toContain('param_info=param_info');
  });

  it('calls wf_set.tune_bayes()/wf_set.tune_grid() (not the broken free-function-on-WorkflowSet form) for multi-model sets', () => {
    const bayesConfig = { ...baseWfConfig, tuningMethod: 'bayes' as const };
    const gridConfig = { ...baseWfConfig, tuningMethod: 'grid' as const };
    const models = [
      { type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [{ name: 'penalty', value: undefined, tune: true, tuneRange: [0.001, 1.0] as [number, number] }] },
      { type: 'decision_tree', name: 'Tree', engine: 'sklearn', enabled: true, params: [{ name: 'tree_depth', value: undefined, tune: true, tuneRange: [2, 10] as [number, number] }] },
    ];
    const recipes = [{ name: 'R1', formula: 'y ~ .', steps: [] }];

    const bayesSection = generateTuning(bayesConfig, models, recipes);
    // Regression: WorkflowSet has no `.fit()`/`.preprocessor`, so the free
    // function `tune_bayes(wf_set, ...)` fails -- must call the wf_set
    // method instead.
    expect(bayesSection.code).toContain('wf_set.tune_bayes(');
    expect(bayesSection.code).not.toMatch(/tune_bayes\(\s*wf_set,/);

    const gridSection = generateTuning(gridConfig, models, recipes);
    expect(gridSection.code).toContain('wf_set.tune_grid(');
    expect(gridSection.code).not.toMatch(/tune_grid\(\s*wf_set,/);
  });

  it('calls wf_set.tune_X() method-call syntax for multi-model race/sim_anneal/genetic/random tuning (WorkflowSet methods now exist for all 7 tuners)', () => {
    const models = [
      { type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [{ name: 'penalty', value: undefined, tune: true, tuneRange: [0.001, 1.0] as [number, number] }] },
      { type: 'decision_tree', name: 'Tree', engine: 'sklearn', enabled: true, params: [{ name: 'tree_depth', value: undefined, tune: true, tuneRange: [2, 10] as [number, number] }] },
    ];
    const recipes = [{ name: 'R1', formula: 'y ~ .', steps: [] }];

    for (const method of ['random', 'race_anova', 'race_win_loss', 'sim_anneal', 'genetic'] as const) {
      const config = { ...baseWfConfig, tuningMethod: method };
      const section = generateTuning(config, models, recipes);
      expect(section.code).toContain(`wf_set.tune_${method}(`);
      // No free-function call, no manual per-workflow loop -- WorkflowSet
      // exposes all 7 tuning methods as methods now.
      expect(section.code).not.toMatch(new RegExp(`tune_${method}\\(\\s*wf_set,`));
      expect(section.code).not.toContain('for wflow_id, wf in wf_set.workflows.items():');
    }
  });
});

// ---------------------------------------------------------------
// Execution Generation
// ---------------------------------------------------------------

describe('generateExecution', () => {
  it('generates standard fit for single workflow', () => {
    const models = [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }];
    const recipes = [{ name: 'R1', formula: 'y ~ .', steps: [] }];
    const section = generateExecution(baseWfConfig, baseDataConfig, models, recipes);
    expect(section.code).toContain('workflow.fit(train_data)');
    expect(section.code).toContain('predictions = final_fit.predict(test_data)');
  });

  it('generates nested fit with group column', () => {
    const config = { ...baseWfConfig, fitMode: 'nested' as const };
    const data = { ...baseDataConfig, groupColumn: 'store' };
    const models = [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }];
    const recipes = [{ name: 'R1', formula: 'y ~ .', steps: [] }];
    const section = generateExecution(config, data, models, recipes);
    expect(section.code).toContain('workflow.fit_nested');
    expect(section.code).toContain('group_col="store"');
  });

  it('generates global fit with group column', () => {
    const config = { ...baseWfConfig, fitMode: 'global' as const };
    const data = { ...baseDataConfig, groupColumn: 'region' };
    const models = [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }];
    const recipes = [{ name: 'R1', formula: 'y ~ .', steps: [] }];
    const section = generateExecution(config, data, models, recipes);
    expect(section.code).toContain('workflow.fit_global');
    expect(section.code).toContain('group_col="region"');
  });

  it('includes n_jobs for nested mode with parallel workers', () => {
    const config = { ...baseWfConfig, fitMode: 'nested' as const, parallelWorkers: -1 };
    const data = { ...baseDataConfig, groupColumn: 'store' };
    const models = [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }];
    const recipes = [{ name: 'R1', formula: 'y ~ .', steps: [] }];
    const section = generateExecution(config, data, models, recipes);
    expect(section.code).toContain('n_jobs=-1');
  });
});

// ---------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------

describe('generateEvaluation', () => {
  it('generates metric_set with configured metrics', () => {
    const section = generateEvaluation(baseWfConfig);
    expect(section.code).toContain('metric_set(rmse, r_squared, mae)');
    expect(section.code).toContain('extract_outputs()');
  });

  it('uses default metrics when none configured', () => {
    const config = { ...baseWfConfig, metrics: [] };
    const section = generateEvaluation(config);
    expect(section.code).toContain('from py_yardstick import metric_set, rmse, r_squared, mae');
  });

  it('C2: emits test-split scoring block when dataConfig has an outcome column', () => {
    const section = generateEvaluation(baseWfConfig, baseDataConfig);
    // Must attach test predictions and produce a combined train+test stats frame.
    expect(section.code).toContain('final_fit.predict(test_data)');
    expect(section.code).toContain('test_data["y"]');
    expect(section.code).toContain("test_preds['split'] = 'test'");
    expect(section.code).toContain('pd.concat([train_stats, test_stats]');
    expect(section.code).toContain('final_stats');
  });

  it('C2: skips the test-split block when no outcome column is known', () => {
    const section = generateEvaluation(baseWfConfig);
    expect(section.code).not.toContain("test_preds['split'] = 'test'");
  });
});

// ---------------------------------------------------------------
// Forecasting
// ---------------------------------------------------------------

describe('generateForecasting', () => {
  it('generates forecast for time series data', () => {
    const section = generateForecasting(baseDataConfig, baseTSConfig);
    expect(section.code).toContain('forecast(horizon=12)');
  });

  it('returns empty code for non-time-series data', () => {
    const config = { ...baseDataConfig, splitType: 'random' as const };
    const section = generateForecasting(config);
    expect(section.code).toBe('');
  });
});

// ---------------------------------------------------------------
// Conformal Prediction
// ---------------------------------------------------------------

describe('generateConformal', () => {
  it('generates conformal prediction code when enabled', () => {
    const section = generateConformal({ enabled: true, alpha: 0.05, method: 'auto' });
    expect(section.code).toContain('conformal_predict');
    expect(section.code).toContain('alpha=0.05');
    expect(section.code).toContain('method="auto"');
    expect(section.code).toContain('95%');
  });

  it('returns empty code when disabled', () => {
    const section = generateConformal({ enabled: false, alpha: 0.05, method: 'auto' });
    expect(section.code).toBe('');
  });

  it('returns empty code when undefined', () => {
    const section = generateConformal(undefined);
    expect(section.code).toBe('');
  });
});

// ---------------------------------------------------------------
// Interpretation
// ---------------------------------------------------------------

describe('generateInterpretation', () => {
  it('generates SHAP explanation code as method calls (no standalone import)', () => {
    const section = generateInterpretation();
    expect(section.code).not.toContain('from py_interpret import');
    expect(section.code).toContain('final_fit.explain(test_data)');
    expect(section.code).toContain('final_fit.explain_plot(test_data, plot_type="summary")');
  });
});

// ---------------------------------------------------------------
// Reconciliation
// ---------------------------------------------------------------

describe('generateReconciliation', () => {
  it('generates reconciliation code when group column is set', () => {
    const config = { ...baseDataConfig, groupColumn: 'store_id' };
    const section = generateReconciliation(config);
    expect(section.code).toContain('HierarchySpec');
    expect(section.code).toContain('"store_id"');
    expect(section.code).toContain('reconcile');
    expect(section.code).toContain('from py_reconcile.methods import MinTrace');
    expect(section.code).toContain('method=MinTrace("mint_shrink")');
  });

  it('returns empty code when no group column', () => {
    const section = generateReconciliation(baseDataConfig);
    expect(section.code).toBe('');
  });
});

// ---------------------------------------------------------------
// Imports
// ---------------------------------------------------------------

describe('generateImports', () => {
  it('includes pandas and numpy', () => {
    const section = generateImports({
      models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
      recipes: [],
      dataConfig: baseDataConfig,
      workflowSetConfig: baseWfConfig,
    });
    expect(section.code).toContain('import pandas as pd');
    expect(section.code).toContain('import numpy as np');
  });

  it('imports tune when models have tune params', () => {
    const section = generateImports({
      models: [{
        type: 'boost_tree', name: 'XGB', engine: 'xgboost', enabled: true,
        params: [{ name: 'trees', value: undefined, tune: true }],
      }],
      recipes: [],
      dataConfig: baseDataConfig,
      workflowSetConfig: { ...baseWfConfig, tuningMethod: 'grid' as const },
    });
    // tune() is a py_tune marker, not a py_parsnip export -- `from
    // py_parsnip import tune` used to be emitted here and raised
    // ImportError immediately since py_parsnip has no such name.
    expect(section.code).toContain('from py_tune import tune');
    expect(section.code).not.toContain('from py_parsnip import tune');
    expect(section.code).toContain('from py_tune import tune_grid');
  });

  it('imports Recipe and selectors when recipes are configured', () => {
    const section = generateImports({
      models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
      recipes: [{
        name: 'R1',
        formula: 'y ~ .',
        steps: [{ type: 'step_normalize', columns: 'all_numeric', enabled: true, params: {} }],
      }],
      dataConfig: baseDataConfig,
      workflowSetConfig: baseWfConfig,
    });
    expect(section.code).toContain('from py_recipes import Recipe');
    // Import matches the emitted selector: 'all_numeric' -> all_numeric
    // (what the backend runs), not all_numeric_predictors.
    expect(section.code).toContain('from py_recipes.selectors import all_numeric');
    expect(section.code).not.toContain('all_numeric_predictors');
  });

  it('imports the selector used by an object-form {type: "all_numeric"} column', () => {
    const section = generateImports({
      models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
      recipes: [{
        name: 'R1',
        formula: 'y ~ .',
        steps: [{
          type: 'step_normalize',
          columns: { type: 'all_numeric' } as unknown as 'all_numeric',
          enabled: true,
          params: {},
        }],
      }],
      dataConfig: baseDataConfig,
      workflowSetConfig: baseWfConfig,
    });
    expect(section.code).toContain('from py_recipes.selectors import all_numeric');
  });

  it('imports WorkflowSet when multiple models', () => {
    const section = generateImports({
      models: [
        { type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] },
        { type: 'rand_forest', name: 'RF', engine: 'sklearn', enabled: true, params: [] },
      ],
      recipes: [{ name: 'R1', formula: 'y ~ .', steps: [] }],
      dataConfig: baseDataConfig,
      workflowSetConfig: baseWfConfig,
    });
    expect(section.code).toContain('from py_workflowsets import WorkflowSet');
  });

  it('imports time series split for time data', () => {
    const section = generateImports({
      models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
      recipes: [],
      dataConfig: baseDataConfig,
      workflowSetConfig: baseWfConfig,
      timeSeriesSplitConfig: baseTSConfig,
    });
    expect(section.code).toContain('initial_time_split');
    expect(section.code).toContain('time_series_cv');
  });
});

// ---------------------------------------------------------------
// Shared time-series formatter (source of truth for codegen + payload)
// ---------------------------------------------------------------

describe('formatTimeSeriesValue', () => {
  it('returns the raw number for the rows unit', () => {
    expect(formatTimeSeriesValue(30, 'rows')).toBe(30);
    expect(formatTimeSeriesValue(0, 'rows')).toBe(0);
  });

  it('returns a "<value> <unit>" string for period units', () => {
    expect(formatTimeSeriesValue(2, 'years')).toBe('2 years');
    expect(formatTimeSeriesValue(3, 'months')).toBe('3 months');
    expect(formatTimeSeriesValue(7, 'days')).toBe('7 days');
    expect(formatTimeSeriesValue(4, 'weeks')).toBe('4 weeks');
  });
});

// ---------------------------------------------------------------
// Full Script Generation
// ---------------------------------------------------------------

describe('generateFullScript', () => {
  it('generates a complete script with all non-empty sections', () => {
    const result = generateFullScript({
      dataConfig: baseDataConfig,
      recipes: [{ name: 'Basic', formula: 'y ~ x1 + x2', steps: [] }],
      models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
      workflowSetConfig: baseWfConfig,
      timeSeriesSplitConfig: baseTSConfig,
      fileName: 'sales.csv',
    });

    expect(result.sections.length).toBeGreaterThan(5);
    expect(result.fullCode).toContain('py-tidymodels workflow');
    expect(result.fullCode).toContain('pd.read_csv("sales.csv")');
    expect(result.fullCode).toContain('Recipe("y ~ x1 + x2")');
    expect(result.fullCode).toContain('linear_reg()');
    expect(result.fullCode).toContain('initial_time_split');
    expect(result.fullCode).toContain('fit_resamples');
  });

  it('includes optional sections when requested', () => {
    const result = generateFullScript({
      dataConfig: { ...baseDataConfig, groupColumn: 'store' },
      recipes: [{ name: 'R1', formula: 'y ~ .', steps: [] }],
      models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
      workflowSetConfig: baseWfConfig,
      includeOptional: true,
    });

    expect(result.fullCode).toContain('explain');
    expect(result.fullCode).toContain('HierarchySpec');
  });

  it('excludes optional sections by default', () => {
    const result = generateFullScript({
      dataConfig: baseDataConfig,
      recipes: [{ name: 'R1', formula: 'y ~ .', steps: [] }],
      models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
      workflowSetConfig: baseWfConfig,
    });

    expect(result.fullCode).not.toContain('explain');
    expect(result.fullCode).not.toContain('HierarchySpec');
  });
});

describe('step_eix imports', () => {
  it('imports StepEIX and the chosen booster', () => {
    const section = generateImports({
      models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
      recipes: [{
        name: 'R1', formula: 'y ~ .',
        steps: [{ type: 'step_eix', columns: 'all_predictors', enabled: true, params: { engine: 'xgboost' } }],
      }],
      dataConfig: baseDataConfig,
      workflowSetConfig: baseWfConfig,
    });
    expect(section.code).toContain('from py_recipes.steps.interaction_detection import StepEIX');
    expect(section.code).toContain('from xgboost import XGBRegressor');
  });
});

// ---------------------------------------------------------------
// The generated calls exist in the library
// ---------------------------------------------------------------
//
// Each shape below was run end to end with the project Python against
// _md/__data/preem.csv; these tests pin the calls that made the scripts run.

const LM = { type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] };
const RF = { type: 'rand_forest', name: 'RF', engine: 'sklearn', enabled: true, params: [] };
const XGB_TUNED = {
  type: 'boost_tree', name: 'XGB', engine: 'xgboost', enabled: true,
  params: [{ name: 'trees', value: undefined, tune: true, tuneRange: [50, 500] as [number, number] }],
};
const R1 = { name: 'R1', formula: 'y ~ .', steps: [] };

describe('workflow-set scripts', () => {
  it('an untuned set evaluates with the set\'s own fit_resamples method', () => {
    const section = generateTuning(baseWfConfig, [LM, RF], [R1]);
    expect(section.code).toContain('results = wf_set.fit_resamples(');
    expect(section.code).not.toContain('fit_resamples(\n    wf_set');
  });

  it('a single untuned workflow uses the fit_resamples function', () => {
    const section = generateTuning(baseWfConfig, [LM], [R1]);
    expect(section.code).toContain('results = fit_resamples(\n    workflow,');
  });

  it('the "fit_resamples" method evaluates without a search even when a parameter is marked', () => {
    const config = { ...baseWfConfig, tuningMethod: 'fit_resamples' as const };
    const section = generateTuning(config, [XGB_TUNED], [R1]);
    expect(section.code).toContain('results = fit_resamples(');
    expect(section.code).not.toContain('param_info');
  });

  it('a set ranks workflows and looks the best one up by id', () => {
    const section = generateExecution(baseWfConfig, baseDataConfig, [LM, RF], [R1]);
    expect(section.code).toContain('ranked = results.rank_results(metric="rmse")');
    expect(section.code).toContain('best_id = ranked.iloc[0]["wflow_id"]');
    expect(section.code).toContain('best_workflow = wf_set[best_id]');
    expect(section.code).toContain('final_fit = best_workflow.fit(train_data)');
    // A WorkflowSetResults has neither show_best() nor select_best().
    expect(section.code).not.toContain('show_best');
    expect(section.code).not.toContain('results.select_best');
    expect(section.code).not.toContain('finalize_workflow');
  });

  it('a tuned set finalizes the best workflow with that workflow\'s own tune results', () => {
    const config = { ...baseWfConfig, tuningMethod: 'grid' as const };
    const section = generateExecution(config, baseDataConfig, [LM, XGB_TUNED], [R1]);
    expect(section.code).toContain('best_params = results.get_fit(best_id).select_best(metric="rmse")');
    expect(section.code).toContain('best_workflow = finalize_workflow(best_workflow, best_params)');
  });

  it('ranks on the library\'s metric name', () => {
    const config = { ...baseWfConfig, primaryMetric: 'rsq' };
    const section = generateExecution(config, baseDataConfig, [LM, RF], [R1]);
    expect(section.code).toContain('rank_results(metric="r_squared")');
  });

  it('a tuned set keys param_info by workflow id and holds only that model\'s parameters', () => {
    const config = { ...baseWfConfig, tuningMethod: 'bayes' as const };
    const section = generateTuning(config, [LM, XGB_TUNED], [R1]);
    expect(section.code).toContain('"R1_XGB": {');
    expect(section.code).toContain("'trees': {'range': (50, 500)");
    expect(section.code).not.toContain('"R1_LM"');
    expect(section.code).toContain('results = wf_set.tune_bayes(');
    expect(section.code).toContain('param_info=param_info');
    // The untuned workflow is called out as absent from the results.
    expect(section.code).toMatch(/nothing marked to tune is not part of the search/);
  });

  it('grid search on a set builds one grid per tuned workflow', () => {
    const config = { ...baseWfConfig, tuningMethod: 'grid' as const, tuningGridSize: 4 };
    const section = generateTuning(config, [LM, XGB_TUNED], [R1]);
    expect(section.code).toContain('wf_id: grid_regular(spec, levels=4)');
    expect(section.code).toContain('for wf_id, spec in param_info.items()');
    expect(section.code).toContain('results = wf_set.tune_grid(');
    expect(section.code).toContain('grid=grid,');
  });

  it('racing on a set gives every workflow a grid entry', () => {
    const config = { ...baseWfConfig, tuningMethod: 'race_win_loss' as const, tuningGridSize: 4 };
    const section = generateTuning(config, [LM, XGB_TUNED], [R1]);
    expect(section.code).toContain('grid = {wf_id: grid.get(wf_id, 4) for wf_id in wf_set.workflow_ids}');
    expect(section.code).toContain('results = wf_set.tune_race_win_loss(');
  });

  it('an enforced Max Grid Size samples the grid down; a warn-only limit leaves it whole', () => {
    const twoParams = {
      ...XGB_TUNED,
      params: [
        ...XGB_TUNED.params,
        { name: 'tree_depth', value: undefined, tune: true, tuneRange: [2, 8] as [number, number] },
      ],
    };
    const enforced = { ...baseWfConfig, tuningMethod: 'grid' as const, maxGridSize: 50, enforceMaxGridSize: true };
    const code = generateTuning(enforced, [twoParams], [R1]).code;
    expect(code).toContain('g = grid_regular(param_info, levels=10)');
    expect(code).toContain('grid = g.sample(n=min(len(g), 50), random_state=42)');
    expect(code).toContain('grid=grid,');

    const warnOnly = { ...enforced, enforceMaxGridSize: false };
    const whole = generateTuning(warnOnly, [twoParams], [R1]).code;
    expect(whole).toContain('grid=10,');
    expect(whole).not.toContain('.sample(');
  });
});

describe('a tuned single workflow is finalized before the final fit', () => {
  it('fills the tune() placeholders with the selected parameters', () => {
    const config = { ...baseWfConfig, tuningMethod: 'grid' as const };
    const section = generateExecution(config, baseDataConfig, [XGB_TUNED], [R1]);
    expect(section.code).toContain('best_params = results.select_best(metric="rmse")');
    expect(section.code).toContain('final_workflow = finalize_workflow(workflow, best_params)');
    expect(section.code).toContain('final_fit = final_workflow.fit(train_data)');
    expect(section.code).not.toContain('final_fit = workflow.fit(train_data)');
  });

  it('an untuned single workflow is fitted as it is', () => {
    const section = generateExecution(baseWfConfig, baseDataConfig, [LM], [R1]);
    expect(section.code).toContain('final_fit = workflow.fit(train_data)');
    expect(section.code).not.toContain('finalize_workflow');
  });
});

describe('imports follow the calls the script makes', () => {
  const importsFor = (wf: typeof baseWfConfig, models: unknown[]) =>
    generateImports({
      models: models as never,
      recipes: [R1] as never,
      dataConfig: baseDataConfig as never,
      workflowSetConfig: wf as never,
    }).code;

  it('a single untuned workflow imports fit_resamples; a set does not', () => {
    expect(importsFor(baseWfConfig, [LM])).toContain('from py_tune import fit_resamples');
    expect(importsFor(baseWfConfig, [LM, RF])).not.toContain('fit_resamples');
  });

  it('a tuned run imports finalize_workflow, and grid_regular only when a grid is built', () => {
    const grid = { ...baseWfConfig, tuningMethod: 'grid' as const };
    const single = importsFor(grid, [XGB_TUNED]);
    expect(single).toContain('from py_tune import finalize_workflow');
    expect(single).toContain('from py_tune import tune_grid');
    expect(single).not.toContain('grid_regular');

    const set = importsFor(grid, [LM, XGB_TUNED]);
    expect(set).toContain('from py_tune import grid_regular');
    // The set calls wf_set.tune_grid(...), so the free function is not imported.
    expect(set).not.toContain('import tune_grid');
  });
});

describe('forecast() is emitted only when it can run', () => {
  const ARIMA = { type: 'arima_reg', name: 'ARIMA', engine: 'statsmodels', enabled: true, params: [] };

  it('gives guidance only, with no live call, when the formula has predictors', () => {
    const code = generateForecasting(baseDataConfig, baseTSConfig, [LM] as never, [R1] as never).code;
    const live = code.split('\n').filter((line) => !line.trim().startsWith('#'));
    expect(live.join('\n')).not.toContain('forecast(');
    expect(code).toContain('new_data=new_data');
  });

  it('gives guidance only for an autoregressive model whose formula still has predictors', () => {
    const code = generateForecasting(baseDataConfig, baseTSConfig, [ARIMA] as never, [R1] as never).code;
    expect(code.split('\n').filter((line) => !line.trim().startsWith('#')).join('\n')).not.toContain('forecast(');
  });

  it('emits the live call for an autoregressive model on a date-only formula', () => {
    const recipes = [{ name: 'R1', formula: 'y ~ date', steps: [] }];
    const code = generateForecasting(baseDataConfig, baseTSConfig, [ARIMA] as never, recipes as never).code;
    expect(code).toContain('forecast_df = final_fit.forecast(horizon=12)');
    expect(code).toContain('print(forecast_df)');
  });

  it('gives guidance only for a non-autoregressive model even on a date-only formula', () => {
    const recipes = [{ name: 'R1', formula: 'y ~ date', steps: [] }];
    const code = generateForecasting(baseDataConfig, baseTSConfig, [LM] as never, recipes as never).code;
    expect(code.split('\n').filter((line) => !line.trim().startsWith('#')).join('\n')).not.toContain('forecast(');
  });
});

describe('expected signs and prediction adjustments', () => {
  const noPost = { clipLower: '', clipUpper: '', roundDigits: '', threshold: '', positiveClass: '', negativeClass: '', calibrate: '', calibrationProp: '', buffer: '' };

  it('emits nothing when neither is set', () => {
    const code = generateWorkflow([R1] as never, [LM] as never, { expectedSigns: {}, postprocessor: noPost }).code;
    expect(code).not.toContain('add_expected_signs');
    expect(code).not.toContain('add_postprocessor');
    expect(generateWorkflow([R1] as never, [LM] as never).code).not.toMatch(/add_expected_signs|add_postprocessor/);
  });

  it('chains both calls on a single workflow', () => {
    const code = generateWorkflow([R1] as never, [LM] as never, {
      expectedSigns: { price: -1, promo: 1 },
      postprocessor: { ...noPost, clipLower: '0', roundDigits: '2' },
    }).code;
    expect(code).toContain('    .add_model(model_spec)\n    .add_expected_signs({"price": -1, "promo": 1})\n    .add_postprocessor(clip=(0, None), round=2)\n)');
  });

  it('applies both to every workflow of a set', () => {
    const code = generateWorkflow([R1] as never, [LM, RF] as never, {
      expectedSigns: { price: -1 },
      postprocessor: { ...noPost, clipUpper: '100' },
    }).code;
    expect(code).toContain('for wf_id, wf in list(wf_set.workflows.items()):');
    expect(code).toContain('    wf_set.workflows[wf_id] = wf.add_expected_signs({"price": -1}).add_postprocessor(clip=(None, 100))');
  });

  it('writes class labels by the executor\'s rule and omits them without a threshold', () => {
    const withThreshold = generateWorkflow([R1] as never, [LM] as never, {
      expectedSigns: {},
      postprocessor: { ...noPost, threshold: '0.5', positiveClass: '1', negativeClass: 'no', calibrate: 'isotonic', calibrationProp: '0.2', buffer: '0.1' },
    }).code;
    expect(withThreshold).toContain(
      '.add_postprocessor(threshold=0.5, positive_class=1, negative_class="no", calibrate="isotonic", calibration_prop=0.2, buffer=0.1)',
    );
    const labelsOnly = generateWorkflow([R1] as never, [LM] as never, {
      expectedSigns: {},
      postprocessor: { ...noPost, positiveClass: 'yes' },
    }).code;
    expect(labelsOnly).not.toContain('add_postprocessor');
  });

  it('reaches the full script through modelConfig', () => {
    const result = generateFullScript({
      dataConfig: baseDataConfig as never,
      recipes: [R1] as never,
      models: [LM] as never,
      workflowSetConfig: baseWfConfig as never,
      timeSeriesSplitConfig: baseTSConfig as never,
      modelConfig: { expectedSigns: { x1: 1 }, postprocessor: { ...noPost, clipLower: '0' } },
    });
    expect(result.fullCode).toContain('.add_expected_signs({"x1": 1})');
    expect(result.fullCode).toContain('.add_postprocessor(clip=(0, None))');
  });
});

describe('a parameter marked to tune while no search runs', () => {
  const marked = {
    type: 'boost_tree', name: 'XGB', engine: 'xgboost', enabled: true,
    params: [
      { name: 'trees', value: 300, tune: true, tuneRange: [50, 500] as [number, number] },
      { name: 'tree_depth', value: undefined, tune: true, tuneRange: [2, 8] as [number, number] },
    ],
  };

  it('generateModel writes the value (or leaves the default) instead of a placeholder', () => {
    const code = generateModel([marked] as never, false).code;
    expect(code).toContain('boost_tree(trees=300)');
    expect(code).not.toContain('tune()');
    // Default behaviour (a search runs) is unchanged.
    expect(generateModel([marked] as never).code).toContain('boost_tree(trees=tune(), tree_depth=tune())');
  });

  it('the full script with tuning off has no tune() placeholder, import or search', () => {
    const result = generateFullScript({
      dataConfig: baseDataConfig as never,
      recipes: [R1] as never,
      models: [marked] as never,
      workflowSetConfig: baseWfConfig as never,
      timeSeriesSplitConfig: baseTSConfig as never,
    });
    expect(result.fullCode).not.toContain('tune()');
    expect(result.fullCode).not.toContain('from py_tune import tune\n');
    expect(result.fullCode).not.toContain('finalize_workflow');
    expect(result.fullCode).toContain('results = fit_resamples(');
    expect(result.fullCode).toContain('final_fit = workflow.fit(train_data)');
  });

  it('the full script with a search keeps the placeholders and finalizes them', () => {
    const result = generateFullScript({
      dataConfig: baseDataConfig as never,
      recipes: [R1] as never,
      models: [marked] as never,
      workflowSetConfig: { ...baseWfConfig, tuningMethod: 'bayes' } as never,
      timeSeriesSplitConfig: baseTSConfig as never,
    });
    expect(result.fullCode).toContain('from py_tune import tune\n');
    expect(result.fullCode).toContain('boost_tree(trees=tune(), tree_depth=tune())');
    expect(result.fullCode).toContain('final_workflow = finalize_workflow(workflow, best_params)');
  });
});
