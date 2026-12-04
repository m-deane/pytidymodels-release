/**
 * The builder snapshot a run carries, the check a stored snapshot goes
 * through, and the comparison of the builder with the open run's settings.
 */

import { describe, it, expect } from 'vitest';

import {
  builderFingerprint,
  builderStateForSubmission,
  builderStateOf,
  builderVersusRun,
  MAX_BUILDER_STATE_CHARS,
  stableStringify,
  usableBuilderState,
} from '../builderState';

const BUILDER = {
  dataConfig: { selectedFileId: 'file-1', outcomeColumn: 'y', dateColumn: 'date', groupColumn: null, trainTestSplit: 0.8 },
  recipes: [{ id: 'recipe-1', name: 'Base', formula: 'y ~ x1 + x2', steps: [{ id: 's1', type: 'step_normalize', columns: { type: 'all_numeric_predictors' }, params: {} }] }],
  models: [
    { id: 'model-1', name: 'Linear', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true },
    { id: 'model-2', name: 'Forest', type: 'rand_forest', engine: 'sklearn', params: [], enabled: false },
  ],
  workflowSetConfig: { name: 'My set', mode: 'cross', fitMode: 'standard', tuningMethod: 'none', metrics: ['rmse'] },
  cvConfig: { type: 'time_series_cv' },
  timeSeriesSplitConfig: { trainTestSplit: 0.8, cvEnabled: false },
  // Not part of the builder's settings: never stored with a run.
  parsedData: { data: [{ y: 1 }] },
  executionStatus: { status: 'running' },
  files: [{ id: 'file-1' }],
};

describe('builder snapshot', () => {
  it('holds the builder slices only, as plain data', () => {
    const snapshot = builderStateOf(BUILDER);
    expect(Object.keys(snapshot)).toEqual([
      'dataConfig',
      'recipes',
      'models',
      'workflowSetConfig',
      'cvConfig',
      'timeSeriesSplitConfig',
    ]);
    expect(snapshot.recipes).toEqual(BUILDER.recipes);
    expect(snapshot.recipes).not.toBe(BUILDER.recipes);
  });

  it('is not sent when it is larger than the server stores', () => {
    expect(builderStateForSubmission(BUILDER)).toEqual(builderStateOf(BUILDER));
    const huge = { ...BUILDER, recipes: [{ id: 'r', formula: 'y ~ x', steps: [], note: 'x'.repeat(MAX_BUILDER_STATE_CHARS) }] };
    expect(builderStateForSubmission(huge)).toBeUndefined();
  });

  it('restores a well-formed stored recipe and model list, rebuilt field by field', () => {
    const usable = usableBuilderState({
      recipes: BUILDER.recipes,
      models: [
        {
          id: 'model-1',
          name: 'Forest',
          type: 'rand_forest',
          engine: 'sklearn',
          params: [{ name: 'trees', value: 200, tune: true, tuneRange: [50, 500], tuneScale: 'linear', extra: 'x' }],
          enabled: true,
          surprise: 'dropped',
        },
      ],
    });
    expect(usable.recipes).toEqual([
      {
        id: 'recipe-1',
        name: 'Base',
        formula: 'y ~ x1 + x2',
        steps: [expect.objectContaining({ id: 's1', type: 'step_normalize', params: {}, enabled: true })],
      },
    ]);
    expect(usable.models).toEqual([
      {
        id: 'model-1',
        name: 'Forest',
        type: 'rand_forest',
        engine: 'sklearn',
        params: [{ name: 'trees', value: 200, tune: true, tuneRange: [50, 500], tuneScale: 'linear' }],
        enabled: true,
      },
    ]);
  });

  // The exported Python script writes step types, model types and parameter
  // names unquoted, so a stored run must not be able to choose that text.
  it.each([
    ['a step type that is not a step name', { type: 'step_normalize()\nimport os\nos.system("x")\nrec.step_center' }],
    ['a step type with a call in it', { type: 'step_normalize(); __import__("os")' }],
    ['a step parameter name that is not an identifier', { type: 'step_normalize', params: { 'x=1); evil(': 1 } }],
    ['a step that is not an object', 'step_normalize'],
  ])('does not restore recipes holding %s', (_label, step) => {
    const usable = usableBuilderState({
      recipes: [{ id: 'r', name: 'Base', formula: 'y ~ x', steps: [step] }],
      models: BUILDER.models,
    });
    expect(usable).not.toHaveProperty('recipes');
    expect(usable.models).toHaveLength(2);
  });

  it('keeps a well-formed shortlist source on a restored recipe and drops a malformed one', () => {
    const source = { id: 'sl-1', familyId: 'fam-1', version: 2, name: 'Core drivers', stage: 'final' };
    const recipe = { id: 'r', name: 'Base', formula: 'y ~ x', steps: [] };
    const kept = usableBuilderState({ recipes: [{ ...recipe, sourceShortlist: { ...source, extra: 1 } }] });
    expect(kept.recipes).toEqual([{ ...recipe, sourceShortlist: source }]);
    const dropped = usableBuilderState({ recipes: [{ ...recipe, sourceShortlist: { ...source, name: 'a\nb' } }] });
    expect(dropped.recipes).toEqual([recipe]);
  });

  it('does not restore recipes whose formula holds a line break', () => {
    expect(usableBuilderState({ recipes: [{ id: 'r', formula: 'y ~ x\nimport os', steps: [] }] })).toEqual({});
  });

  it.each([
    ['an unknown model type', { type: 'linear_reg(); __import__("os").system("x"); linear_reg' }],
    ['a model type that is not in the catalogue', { type: 'os_system' }],
    ['an engine with code in it', { engine: 'sklearn"); evil(' }],
    ['a parameter name that is not an identifier', { params: [{ name: 'penalty=1); evil(', value: 1, tune: false }] }],
    ['a parameter value that is an object', { params: [{ name: 'penalty', value: { a: 1 }, tune: false }] }],
    ['a parameter value with a line break', { params: [{ name: 'penalty', value: 'a\nb', tune: false }] }],
  ])('does not restore models holding %s', (_label, change) => {
    const usable = usableBuilderState({
      recipes: BUILDER.recipes,
      models: [{ id: 'm', name: 'Linear', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true, ...change }],
    });
    expect(usable).not.toHaveProperty('models');
    expect(usable.recipes).toHaveLength(1);
  });

  it('drops slices of the wrong shape from a stored snapshot', () => {
    expect(usableBuilderState(null)).toEqual({});
    expect(usableBuilderState('text')).toEqual({});
    const usable = usableBuilderState({
      dataConfig: { outcomeColumn: 'y' },
      recipes: 'not a list',
      models: [{ id: 'm', type: 'linear_reg' }, 'bad entry'],
      workflowSetConfig: ['not', 'an', 'object'],
      cvConfig: { type: 'vfold_cv' },
      somethingElse: { a: 1 },
    });
    expect(usable).toEqual({ dataConfig: { outcomeColumn: 'y' }, cvConfig: { type: 'vfold_cv' } });
    expect(usableBuilderState({ recipes: [], models: [] })).toEqual({});
  });
});

describe('builder against the open run', () => {
  it('ignores key order', () => {
    expect(stableStringify({ b: 1, a: [{ d: 2, c: 3 }] })).toBe(stableStringify({ a: [{ c: 3, d: 2 }], b: 1 }));
  });

  it('matches while only display state differs', () => {
    const snapshot = builderStateOf(BUILDER);
    const renamed = {
      ...BUILDER,
      recipes: [{ ...BUILDER.recipes[0], id: 'recipe-9', name: 'Renamed' }],
      workflowSetConfig: { ...BUILDER.workflowSetConfig, name: 'Another name' },
      // A disabled model takes no part in a run.
      models: [BUILDER.models[0]],
    };
    expect(builderFingerprint(renamed)).toBe(builderFingerprint(snapshot));
    expect(builderVersusRun(renamed, { dataFileId: 'file-1', builderState: snapshot })).toBe('matches');
  });

  it('is a draft once anything that changes the run differs', () => {
    const run = { dataFileId: 'file-1', builderState: builderStateOf(BUILDER) };
    const changes: Array<Record<string, unknown>> = [
      { recipes: [{ ...BUILDER.recipes[0], formula: 'y ~ x1' }] },
      { recipes: [{ ...BUILDER.recipes[0], steps: [] }] },
      { models: [{ ...BUILDER.models[0], type: 'decision_tree' }] },
      { models: [BUILDER.models[0], { ...BUILDER.models[1], enabled: true }] },
      { workflowSetConfig: { ...BUILDER.workflowSetConfig, tuningMethod: 'grid' } },
      { dataConfig: { ...BUILDER.dataConfig, selectedFileId: 'file-2' } },
      { dataConfig: { ...BUILDER.dataConfig, outcomeColumn: 'z' } },
      { timeSeriesSplitConfig: { trainTestSplit: 0.7, cvEnabled: false } },
    ];
    for (const change of changes) {
      expect(builderVersusRun({ ...BUILDER, ...change }, run)).toBe('draft');
    }
  });

  it('does not compare a slice the run was submitted without', () => {
    // The builder submits a run without its legacy CV slice, so the run never read it.
    const { cvConfig: _unsent, ...sent } = builderStateOf(BUILDER);
    void _unsent;
    const run = { dataFileId: 'file-1', builderState: sent };
    expect(builderVersusRun(BUILDER, run)).toBe('matches');
    expect(builderVersusRun({ ...BUILDER, cvConfig: { type: 'vfold_cv' } }, run)).toBe('matches');
    expect(builderVersusRun({ ...BUILDER, models: [{ ...BUILDER.models[0], engine: 'statsmodels' }] }, run)).toBe('draft');
  });

  it('compares an older run on its dataset alone', () => {
    const older = { dataFileId: 'file-1', builderState: null };
    expect(builderVersusRun(BUILDER, older)).toBe('unknown');
    expect(builderVersusRun({ ...BUILDER, dataConfig: { selectedFileId: 'file-2' } }, older)).toBe('draft');
    expect(builderVersusRun({ ...BUILDER, dataConfig: { selectedFileId: null } }, older)).toBe('draft');
    expect(builderVersusRun(BUILDER, { dataFileId: null, builderState: null })).toBe('unknown');
    expect(builderVersusRun(BUILDER, undefined)).toBe('unknown');
  });
});
