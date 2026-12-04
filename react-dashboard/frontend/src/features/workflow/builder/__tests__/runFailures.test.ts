/**
 * Wording for workflows that failed in a run that otherwise finished.
 */
import { describe, it, expect } from 'vitest';
import {
  completedLabel,
  failureLine,
  modelNameForWorkflow,
  modelsTrainedLabel,
  plainFailureReason,
  runFailures,
  runIssuesToastMessage,
} from '../runFailures';

const MODELS = [
  { name: 'Linear Regression', type: 'linear_reg', enabled: true },
  { name: 'ARIMA', type: 'arima_reg', enabled: true },
  { name: 'ARIMA + Boost', type: 'arima_boost', enabled: true },
  { name: 'Boosted Trees', type: 'boost_tree', enabled: true },
  { name: 'Random Forest', type: 'rand_forest', enabled: true },
  { name: 'Random Forest 2', type: 'rand_forest', enabled: true },
];

const NO_DATE =
  'No datetime column found in data or original_training_data. Please specify date_col explicitly. Available columns in data: [x1, x2, y]';

describe('modelNameForWorkflow', () => {
  it('names the model, not the workflow id', () => {
    expect(modelNameForWorkflow('formula_1_arima_reg', MODELS)).toBe('ARIMA');
    expect(modelNameForWorkflow('recipe_1_linear_reg', MODELS)).toBe('Linear Regression');
  });

  it('takes the longest matching type and the numbered duplicate', () => {
    expect(modelNameForWorkflow('formula_1_arima_boost', MODELS)).toBe('ARIMA + Boost');
    expect(modelNameForWorkflow('recipe_1_rand_forest_2', MODELS)).toBe('Random Forest 2');
  });

  it('keeps the group of a per-group failure', () => {
    expect(modelNameForWorkflow('formula_1_arima_reg__Germany', MODELS)).toBe('ARIMA (Germany)');
  });

  it('falls back to the id when no configured model matches', () => {
    expect(modelNameForWorkflow('tuning', MODELS)).toBe('tuning');
  });
});

describe('plainFailureReason', () => {
  it('says what to do about a missing date column', () => {
    const reason = plainFailureReason(NO_DATE);
    expect(reason).toContain('needs a date column');
    expect(reason).not.toContain('original_training_data');
    expect(reason).not.toContain('date_col');
  });

  it('keeps the first sentence and drops the exception class', () => {
    expect(plainFailureReason('ValueError: Too few rows to fit.   Got 3 rows, need 10.')).toBe(
      'Too few rows to fit.',
    );
    expect(plainFailureReason('')).toBe('It could not be fitted.');
    expect(plainFailureReason('x'.repeat(400)).length).toBeLessThanOrEqual(201);
  });
});

describe('runFailures', () => {
  const errors = [
    { wflow_id: 'formula_1_arima_reg', error: NO_DATE },
    { wflow_id: 'run', error: 'Groups were skipped.', kind: 'warning' },
  ];

  it('lists failures only, as "<model display name>: <reason>"', () => {
    const failures = runFailures(errors, MODELS);
    expect(failures).toHaveLength(1);
    expect(failureLine(failures[0])).toMatch(/^ARIMA: It needs a date column/);
    expect(runFailures(undefined, MODELS)).toEqual([]);
  });

  it('puts the model and reason, not the workflow id, in the toast', () => {
    const message = runIssuesToastMessage(runFailures(errors, MODELS), ['Groups were skipped.']);
    expect(message).toContain('1 failed. ARIMA: It needs a date column');
    expect(message).toContain('1 warning: Groups were skipped.');
    expect(message).not.toContain('formula_1_arima_reg');
  });
});

describe('labels', () => {
  it('counts in the singular and the plural', () => {
    expect(modelsTrainedLabel(1)).toBe('1 model trained');
    expect(modelsTrainedLabel(2)).toBe('2 models trained');
    expect(completedLabel(0)).toBe('Completed');
    expect(completedLabel(1)).toBe('Completed with 1 failure');
    expect(completedLabel(3)).toBe('Completed with 3 failures');
  });
});
