/**
 * Section A regression: split_config + cv serialization in convertToAPIConfig.
 *
 * The TrainTestSplitPanel collects three single-split shapes and a walk-forward
 * toggle. Before this fix the bridge hardcoded
 *   split_config = { type: 'initial_time_split', prop }
 * and never serialized explicit dates, splitType, or an `enabled` flag for the
 * walk-forward block — so a user could fill all four dates, pick a random split,
 * or run walk-forward-only, and get silently downgraded behaviour.
 *
 * These tests assert the live payload now reflects the panel config:
 *   1. proportion + time split   → { type: 'initial_time_split', prop }
 *   2. proportion + random split → { type: 'initial_split', prop }
 *   3. explicit dates (all four) → { type: 'initial_time_split', train_start... } (no prop)
 *   4. explicit dates toggled but incomplete → falls back to proportion
 *   5. walk-forward on → cv.enabled === true with unit-formatted windows
 */
import { describe, it, expect } from 'vitest';
import { convertToAPIConfig, type GenerationConfig } from '../workflowExecutionService';
import type {
  DataConfig,
  WorkflowSetConfig,
  TimeSeriesSplitConfig,
} from '../../store/workflowStore';

// ---------------------------------------------------------------------------
// Minimal-but-real fixtures. Only the split / cv-relevant fields matter for
// these assertions; the rest are filled with valid defaults so convertToAPIConfig
// runs end-to-end without touching unrelated branches.
// ---------------------------------------------------------------------------

function makeDataConfig(overrides: Partial<DataConfig> = {}): DataConfig {
  return {
    selectedFileId: 'file-123',
    columnRoles: [
      { column: 'y', role: 'outcome' },
      { column: 'x1', role: 'predictor' },
    ] as DataConfig['columnRoles'],
    dateColumn: 'date',
    outcomeColumn: 'y',
    groupColumn: null,
    excludedGroups: [],
    trainTestSplit: 0.8,
    splitType: 'time',
    nanHandling: { enabled: false } as DataConfig['nanHandling'],
    ...overrides,
  };
}

function makeWorkflowSetConfig(): WorkflowSetConfig {
  return {
    name: 'test-run',
    mode: 'cross',
    fitMode: 'standard',
    cvFolds: 5,
    tuningMethod: 'none',
    tuningGridSize: 5,
    tuningMaxIterations: 50,
    maxModelFits: 1000,
    maxGridSize: 50,
    metrics: ['rmse'],
    primaryMetric: 'rmse',
    parallelWorkers: 1,
    randomSeed: 42,
    perGroupPrep: true,
    prePrepRecipes: false,
    raceBurnIn: 4,
    raceConfidence: 0.05,
    raceMinMargin: 0.05,
    simAnnealRestart: true,
    simAnnealCooling: 0.9,
    geneticPopulationSize: 50,
    geneticCrossoverRate: 0.8,
    geneticMutationRate: 0.1,
    geneticEliteCount: 2,
    geneticSelection: 'tournament',
    geneticCrossover: 'uniform',
    useRawEvaluator: false,
    enforceMaxGridSize: true,
    verbose: true,
    suppressWarnings: false,
    showProgress: false,
    minGroupSize: 30,
    allowPooledFallback: false,
    flattenFolds: false,
  };
}

function makeTimeSeriesSplitConfig(
  overrides: Partial<TimeSeriesSplitConfig> = {}
): TimeSeriesSplitConfig {
  return {
    trainTestSplit: 0.8,
    splitType: 'time',
    useExplicitDates: false,
    cvEnabled: false,
    initial: 100,
    assess: 30,
    skip: 0,
    slices: 5,
    cumulative: false,
    windowUnit: 'rows',
    ...overrides,
  };
}

function makeConfig(
  timeSeriesSplitConfig?: TimeSeriesSplitConfig,
  dataConfig?: DataConfig,
  cvConfig?: { method: string; params: Record<string, unknown> },
): GenerationConfig {
  return {
    dataConfig: dataConfig ?? makeDataConfig(),
    recipes: [],
    models: [],
    workflowSetConfig: makeWorkflowSetConfig(),
    timeSeriesSplitConfig,
    cvConfig: cvConfig as GenerationConfig['cvConfig'],
    parsedData: null,
    fileId: 'file-123',
  };
}

describe('convertToAPIConfig — split_config serialization', () => {
  it('serializes a proportion + time split to initial_time_split with prop', () => {
    const ts = makeTimeSeriesSplitConfig({ splitType: 'time', trainTestSplit: 0.75 });
    const api = convertToAPIConfig(makeConfig(ts));

    expect(api.split_config).toEqual({ type: 'initial_time_split', prop: 0.75 });
    expect(api.split_config.train_start).toBeUndefined();
  });

  it('serializes a proportion + random split to initial_split with prop', () => {
    const ts = makeTimeSeriesSplitConfig({ splitType: 'random', trainTestSplit: 0.7 });
    const api = convertToAPIConfig(makeConfig(ts));

    expect(api.split_config).toEqual({ type: 'initial_split', prop: 0.7 });
  });

  it('serializes explicit dates (all four present) without prop', () => {
    const ts = makeTimeSeriesSplitConfig({
      useExplicitDates: true,
      trainStartDate: '2020-01-01',
      trainEndDate: '2022-12-31',
      testStartDate: '2023-01-01',
      testEndDate: '2023-12-31',
    });
    const api = convertToAPIConfig(makeConfig(ts));

    expect(api.split_config).toEqual({
      type: 'initial_time_split',
      train_start: '2020-01-01',
      train_end: '2022-12-31',
      test_start: '2023-01-01',
      test_end: '2023-12-31',
    });
    // No prop is sent in explicit-date mode — the dates fully determine the split.
    expect(api.split_config.prop).toBeUndefined();
  });

  it('explicit dates win over a random splitType (dates imply a time split)', () => {
    const ts = makeTimeSeriesSplitConfig({
      splitType: 'random',
      useExplicitDates: true,
      trainStartDate: '2020-01-01',
      trainEndDate: '2022-12-31',
      testStartDate: '2023-01-01',
      testEndDate: '2023-12-31',
    });
    const api = convertToAPIConfig(makeConfig(ts));

    expect(api.split_config.type).toBe('initial_time_split');
    expect(api.split_config.train_start).toBe('2020-01-01');
  });

  it('falls back to proportion when explicit dates are toggled but incomplete', () => {
    const ts = makeTimeSeriesSplitConfig({
      useExplicitDates: true,
      trainStartDate: '2020-01-01',
      trainEndDate: '2022-12-31',
      // testStartDate / testEndDate missing
    });
    const api = convertToAPIConfig(makeConfig(ts));

    expect(api.split_config).toEqual({ type: 'initial_time_split', prop: 0.8 });
    expect(api.split_config.train_start).toBeUndefined();
  });

  it('prefers timeSeriesSplitConfig.trainTestSplit over the legacy DataConfig value', () => {
    const ts = makeTimeSeriesSplitConfig({ splitType: 'time', trainTestSplit: 0.6 });
    const dc = makeDataConfig({ trainTestSplit: 0.9 });
    const api = convertToAPIConfig(makeConfig(ts, dc));

    expect(api.split_config).toEqual({ type: 'initial_time_split', prop: 0.6 });
  });

  it('falls back to DataConfig split fields when no timeSeriesSplitConfig is supplied', () => {
    const dc = makeDataConfig({ splitType: 'random', trainTestSplit: 0.65 });
    const api = convertToAPIConfig(makeConfig(undefined, dc));

    expect(api.split_config).toEqual({ type: 'initial_split', prop: 0.65 });
  });
});

describe('convertToAPIConfig — walk-forward cv serialization', () => {
  it('marks cv enabled and unit-formats windows when walk-forward is on', () => {
    const ts = makeTimeSeriesSplitConfig({
      cvEnabled: true,
      initial: 2,
      assess: 3,
      skip: 1,
      slices: 7,
      cumulative: true,
      windowUnit: 'years',
      initialUnit: 'years',
      assessUnit: 'months',
      skipUnit: 'months',
    });
    const api = convertToAPIConfig(makeConfig(ts));

    expect(api.cv.type).toBe('time_series_cv');
    expect(api.cv.enabled).toBe(true);
    expect(api.cv.initial).toBe('2 years');
    expect(api.cv.assess).toBe('3 months');
    expect(api.cv.skip).toBe('1 months');
    expect(api.cv.slices).toBe(7);
    expect(api.cv.cumulative).toBe(true);
    expect(api.cv.include_cv_metrics).toBe(false);
  });

  it('forwards include_cv_metrics when the walk-forward toggle is on', () => {
    const ts = makeTimeSeriesSplitConfig({
      cvEnabled: true,
      includeCvMetrics: true,
    });
    const api = convertToAPIConfig(makeConfig(ts));

    expect(api.cv.enabled).toBe(true);
    expect(api.cv.include_cv_metrics).toBe(true);
  });

  it('emits raw row counts (no unit string) when the unit is rows', () => {
    const ts = makeTimeSeriesSplitConfig({
      cvEnabled: true,
      initial: 120,
      assess: 30,
      skip: 0,
      slices: 4,
      windowUnit: 'rows',
    });
    const api = convertToAPIConfig(makeConfig(ts));

    expect(api.cv.enabled).toBe(true);
    expect(api.cv.initial).toBe(120);
    expect(api.cv.assess).toBe(30);
    expect(api.cv.skip).toBe(0);
  });

  it('sends enabled: false when cross-validation is off and nothing needs folds', () => {
    const ts = makeTimeSeriesSplitConfig({ cvEnabled: false });

    expect(convertToAPIConfig(makeConfig(ts)).cv).toMatchObject({
      type: 'vfold_cv',
      enabled: false,
    });
    // The store's default method is time_series_cv, a type the executor
    // validates on unless told not to.
    const walkForward = convertToAPIConfig(
      makeConfig(ts, undefined, { method: 'time_series_cv', params: {} }),
    );
    expect(walkForward.cv.type).toBe('time_series_cv');
    expect(walkForward.cv.enabled).toBe(false);
  });

  it('leaves enabled unset with cross-validation off when the run needs folds', () => {
    const cv = { method: 'time_series_cv', params: {} };
    const off = makeTimeSeriesSplitConfig({ cvEnabled: false });

    const asked = makeConfig(
      makeTimeSeriesSplitConfig({ cvEnabled: false, includeCvMetrics: true }),
      undefined,
      cv,
    );
    expect(convertToAPIConfig(asked).cv.enabled).toBeUndefined();
    expect(convertToAPIConfig(asked).cv.include_cv_metrics).toBe(true);

    const resamples = makeConfig(off, undefined, cv);
    resamples.workflowSetConfig = { ...resamples.workflowSetConfig, tuningMethod: 'fit_resamples' };
    expect(convertToAPIConfig(resamples).cv.enabled).toBeUndefined();

    const tuned = makeConfig(off, undefined, cv);
    tuned.models = [
      {
        id: 'm1',
        name: 'forest',
        type: 'rand_forest',
        engine: 'sklearn',
        enabled: true,
        params: [{ name: 'trees', value: 100, tune: true, tuneRange: [50, 200] }],
      },
    ] as GenerationConfig['models'];
    expect(convertToAPIConfig(tuned).cv.enabled).toBeUndefined();

    // A tuned parameter on a disabled model does not keep the folds.
    const disabled = makeConfig(off, undefined, cv);
    disabled.models = tuned.models.map((m) => ({ ...m, enabled: false }));
    expect(convertToAPIConfig(disabled).cv.enabled).toBe(false);
  });

  it('forwards vfold repeats/strata and initial_time_split lag (DASH-CV-PARAMS)', () => {
    const ts = makeTimeSeriesSplitConfig({ cvEnabled: false });
    const api = convertToAPIConfig(
      makeConfig(ts, undefined, {
        method: 'vfold_cv',
        params: { v: 5, repeats: 3, strata: true },
      }),
    );
    expect(api.cv.type).toBe('vfold_cv');
    expect(api.cv.repeats).toBe(3);
    // Boolean stratified → outcome column name when available
    expect(api.cv.strata).toBe('y');

    const apiLag = convertToAPIConfig(
      makeConfig(ts, undefined, {
        method: 'initial_time_split',
        params: { prop: 0.7, lag: 4 },
      }),
    );
    expect(apiLag.cv.type).toBe('initial_time_split');
    expect(apiLag.cv.lag).toBe(4);
    expect(apiLag.cv.prop).toBe(0.7);
  });

  it('omits date_window unless a cut is set, then forwards it', () => {
    const ts = makeTimeSeriesSplitConfig({ splitType: 'time', trainTestSplit: 0.8 });
    expect(convertToAPIConfig(makeConfig(ts)).date_window).toBeUndefined();

    const api = convertToAPIConfig(
      makeConfig(
        ts,
        makeDataConfig({
          groupColumn: 'region',
          dateWindow: { trimToCommonStart: true, startDate: '2020-07-01', endDate: null },
        }),
      ),
    );
    expect(api.date_window).toEqual({
      date_column: 'date',
      group_column: 'region',
      start: '2020-07-01',
      end: undefined,
      trim_to_common_start: true,
    });
  });

  it('omits as_of unless a vintage column and date are set', () => {
    const ts = makeTimeSeriesSplitConfig({ splitType: 'time', trainTestSplit: 0.8 });
    expect(convertToAPIConfig(makeConfig(ts)).as_of).toBeUndefined();

    const api = convertToAPIConfig(
      makeConfig(
        ts,
        makeDataConfig({
          groupColumn: 'region',
          columnRoles: [
            { column: 'y', role: 'outcome' },
            { column: 'x1', role: 'predictor' },
            { column: 'as_of_date', role: 'vintage' },
          ],
          asOf: { vintageColumn: 'as_of_date', asOfDate: '2024-06-30', selection: 'latest' },
        }),
      ),
    );
    expect(api.as_of).toEqual({
      vintage_column: 'as_of_date',
      as_of_date: '2024-06-30',
      selection: 'latest',
      date_column: 'date',
      group_column: 'region',
    });
    expect(api.column_roles.predictors).not.toContain('as_of_date');
    expect(api.column_roles.exclude).toContain('as_of_date');
  });
});

describe('convertToAPIConfig — postprocessor', () => {
  it('sends clip, round, and threshold and omits blank fields', () => {
    const api = convertToAPIConfig({
      ...makeConfig(),
      modelConfig: {
        expectedSigns: { x1: -1 },
        postprocessor: {
          clipLower: '0',
          clipUpper: '',
          roundDigits: '2',
          threshold: '0.5',
          positiveClass: 'yes',
          negativeClass: '',
          calibrate: '',
          calibrationProp: '',
          buffer: '',
        },
      },
    });
    expect(api.expected_signs).toEqual({ x1: -1 });
    expect(api.postprocessor).toEqual({
      clip_lower: 0,
      round: 2,
      threshold: 0.5,
      positive_class: 'yes',
    });
  });

  it('omits the postprocessor when every adjustment is blank', () => {
    const api = convertToAPIConfig({
      ...makeConfig(),
      modelConfig: {
        expectedSigns: {},
        postprocessor: {
          clipLower: '',
          clipUpper: '',
          roundDigits: '',
          threshold: '',
          positiveClass: '1',
          negativeClass: '0',
          calibrate: '',
          calibrationProp: '',
          buffer: '',
        },
      },
    });
    expect(api.postprocessor).toBeUndefined();
  });

  it('sends calibration method, proportion, and equivocal buffer', () => {
    const api = convertToAPIConfig({
      ...makeConfig(),
      modelConfig: {
        expectedSigns: {},
        postprocessor: {
          clipLower: '',
          clipUpper: '',
          roundDigits: '',
          threshold: '0.5',
          positiveClass: '',
          negativeClass: '',
          calibrate: 'isotonic',
          calibrationProp: '0.2',
          buffer: '0.1',
        },
      },
    });
    expect(api.postprocessor).toEqual({
      threshold: 0.5,
      calibrate: 'isotonic',
      calibration_prop: 0.2,
      buffer: 0.1,
    });
  });
});

describe('convertToAPIConfig — data file name', () => {
  it('sends the file name so a run on an unsaved upload can name its file', () => {
    const api = convertToAPIConfig({ ...makeConfig(), fileName: 'jodi_crude_5.csv' });
    expect(api.data_file_name).toBe('jodi_crude_5.csv');
  });

  it('leaves the field out when the name is not known', () => {
    expect('data_file_name' in convertToAPIConfig(makeConfig())).toBe(false);
  });
});
