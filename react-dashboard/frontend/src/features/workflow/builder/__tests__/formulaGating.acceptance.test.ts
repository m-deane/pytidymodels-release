import { describe, expect, test } from 'vitest';

import type { ModelConfig, RecipeConfig } from '../../../../store/workflowStore';
import { validateFormula } from '../../../../utils/formulaValidation';
import { validateWorkflowConfig } from '../runExecution';

// Spec builder-gating-fixes, AC4 (report 08, finding 5).
const COLS = ['date', 'x1', 'y'];

describe('AC4a: validateFormula rejects malformed formulas', () => {
  test.each(['y ~ ~ + (', 'y ~', 'y ~ x1 +', 'y ~ (x1', 'y ~ x1)'])('%s is invalid', (f) => {
    expect(validateFormula(f, COLS).valid).toBe(false);
  });

  test.each(['y ~ .', 'y ~ x1', 'y ~ . - date', 'y ~ x1 + I(x1**2)'])('%s stays valid', (f) => {
    expect(validateFormula(f, COLS).valid).toBe(true);
  });
});

describe('AC4b: an invalid recipe formula blocks the run', () => {
  const dataConfig = { selectedFileId: 'f1', outcomeColumn: 'y', dateColumn: null };
  const models = [
    { id: 'm1', name: 'Linear Regression', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true },
  ] as unknown as ModelConfig[];
  const rows = Array.from({ length: 60 }, (_, i) => ({ x1: i, y: 2 * i }));
  const file = { parsedData: { data: rows, columnInfo: [{ name: 'x1' }, { name: 'y' }] }, rows: rows.length };
  const recipe = (formula: string) => [{ id: 'r1', name: 'R1', formula, steps: [] }] as unknown as RecipeConfig[];

  test('unknown column makes isValid false and names the recipe', () => {
    const v = validateWorkflowConfig(dataConfig, models, recipe('y ~ nope'), file);
    expect(v.isValid).toBe(false);
    expect(v.errors.some((e) => e.includes('R1'))).toBe(true);
  });

  test('a valid formula adds no recipe error', () => {
    const v = validateWorkflowConfig(dataConfig, models, recipe('y ~ x1'), file);
    expect(v.errors.some((e) => e.includes('R1'))).toBe(false);
  });

  test('nested fit without a group column blocks Start', () => {
    const v = validateWorkflowConfig(
      dataConfig,
      models,
      recipe('y ~ x1'),
      file,
      undefined,
      'none',
      'nested',
      null,
    );
    expect(v.isValid).toBe(false);
    expect(v.errors).toContain('Grouping column is required before a nested or global fit');
  });

  test('nested fit with a group column does not add that error', () => {
    const v = validateWorkflowConfig(
      { ...dataConfig, groupColumn: 'store' },
      models,
      recipe('y ~ x1'),
      file,
      undefined,
      'none',
      'nested',
      'store',
    );
    expect(v.errors).not.toContain('Grouping column is required before a nested or global fit');
  });
});
