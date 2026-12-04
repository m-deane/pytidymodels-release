/**
 * C-P3-1 & C-P3-3 regression tests.
 *
 * C-P3-1: pySelector must handle object-form column selectors
 *         ({type: 'all_outcomes'} / {type: 'specific', columns:[...]}) without
 *         stringifying to "[object Object]".
 *
 * C-P3-3: step_lag / step_lead must coerce CSV-string lag values into int[]
 *         so the emitted Python call is lags=[1,3,12] not lags="1,3,12".
 */
import { describe, it, expect } from 'vitest';
import { pySelector, generateRecipe } from '../codeGenerator';
import type { RecipeConfig, StepConfig } from '../../store/workflowStore';

describe('C-P3-1: pySelector object-form selectors', () => {
  it('recognises {type: "all_outcomes"} and emits all_outcomes()', () => {
    const out = pySelector({ type: 'all_outcomes' } as unknown as StepConfig['columns']);
    expect(out).toBe('all_outcomes()');
    expect(out).not.toContain('[object Object]');
  });

  // The export must reproduce what the backend ran: the executor resolves
  // 'all_numeric' to py_recipes all_numeric() (INCLUDES the outcome), so the
  // export emits all_numeric(), not all_numeric_predictors().
  it('recognises {type: "all_numeric"} and emits all_numeric() (matches backend)', () => {
    expect(pySelector({ type: 'all_numeric' } as unknown as StepConfig['columns'])).toBe('all_numeric()');
  });

  it('recognises {type: "all_numeric_predictors"} (library name)', () => {
    expect(pySelector({ type: 'all_numeric_predictors' } as unknown as StepConfig['columns'])).toBe('all_numeric_predictors()');
  });

  it('recognises {type: "all_predictors"}', () => {
    expect(pySelector({ type: 'all_predictors' } as unknown as StepConfig['columns'])).toBe('all_predictors()');
  });

  // Same rule: the backend runs all_nominal() for 'all_nominal'.
  it('recognises {type: "all_nominal"} -> all_nominal() and library name all_nominal_predictors', () => {
    expect(pySelector({ type: 'all_nominal' } as unknown as StepConfig['columns'])).toBe('all_nominal()');
    expect(pySelector({ type: 'all_nominal_predictors' } as unknown as StepConfig['columns'])).toBe('all_nominal_predictors()');
  });

  it('unwraps {type: "specific", columns: [...]} to an array literal', () => {
    const out = pySelector({ type: 'specific', columns: ['brent', 'wti'] } as unknown as StepConfig['columns']);
    expect(out).toBe('["brent", "wti"]');
  });

  it('falls back to quoted string for unknown shapes (legacy safety net)', () => {
    const out = pySelector('unknown_selector' as unknown as StepConfig['columns']);
    expect(out).toBe('"unknown_selector"');
  });

  it('handles a plain array of column names unchanged', () => {
    expect(pySelector(['a', 'b', 'c'])).toBe('["a", "b", "c"]');
  });

  it('template-loaded step never emits "[object Object]" in generated code', () => {
    // Smoke test: simulate the template-loaded time-series-features recipe
    // the Phase 3 agent flagged as broken.
    const recipe: RecipeConfig = {
      enabled: true,
      name: 'Test',
      formula: 'y ~ .',
      steps: [
        {
          enabled: true,
          type: 'step_lag',
          columns: { type: 'all_outcomes' } as unknown as StepConfig['columns'],
          params: { lags: [1, 7, 14] },
        },
        {
          enabled: true,
          type: 'step_date',
          columns: { type: 'specific', columns: ['date'] } as unknown as StepConfig['columns'],
          params: { features: ['year', 'month'] },
        },
      ],
    } as unknown as RecipeConfig;
    const section = generateRecipe([recipe]);
    expect(section.code).not.toContain('[object Object]');
    expect(section.code).toContain('all_outcomes()');
    expect(section.code).toContain('["date"]');
  });
});

describe('C-P4-1: FS-step snippets never emit positional selector', () => {
  function buildFSRecipe(stepType: string, params: Record<string, unknown>): RecipeConfig {
    return {
      enabled: true,
      name: 'Test',
      formula: 'y ~ .',
      steps: [
        {
          enabled: true,
          type: stepType,
          columns: { type: 'all_predictors' } as unknown as StepConfig['columns'],
          params,
        },
      ],
    } as unknown as RecipeConfig;
  }

  it('drops the selector entirely for step_boruta (no columns param in library)', () => {
    const section = generateRecipe([buildFSRecipe('step_boruta', {
      outcome: 'y',
      max_iter: 50,
    })]);
    // Must NOT emit all_predictors() as a positional — it would collide with outcome.
    expect(section.code).not.toContain('step_boruta(all_predictors()');
    // But should still emit outcome= kwarg.
    expect(section.code).toContain('outcome="y"');
  });

  it('drops the selector for step_rfe', () => {
    const section = generateRecipe([buildFSRecipe('step_rfe', {
      outcome: 'y',
      n_features: 8,
    })]);
    expect(section.code).not.toContain('step_rfe(all_predictors()');
    expect(section.code).toContain('outcome="y"');
  });

  it('drops the selector for step_vip', () => {
    const section = generateRecipe([buildFSRecipe('step_vip', {
      outcome: 'y',
      threshold: 1.0,
    })]);
    expect(section.code).not.toContain('step_vip(all_predictors()');
  });

  it('drops the selector for step_select_permutation', () => {
    const section = generateRecipe([buildFSRecipe('step_select_permutation', {
      outcome: 'y',
      model: 'rf',
    })]);
    expect(section.code).not.toContain('step_select_permutation(all_predictors()');
  });

  it('step_vif keeps the selector (library supports columns=)', () => {
    const section = generateRecipe([buildFSRecipe('step_vif', {
      threshold: 10,
    })]);
    // Selector present, but as kwarg, not positional:
    expect(section.code).toContain('columns=all_predictors()');
    // Must NOT be positional (which would collide with `threshold`):
    expect(section.code).not.toMatch(/step_vif\(all_predictors\(\)\s*,/);
  });

  it('step_pvalue keeps columns= but still puts it as a kwarg', () => {
    const section = generateRecipe([buildFSRecipe('step_pvalue', {
      outcome: 'y',
      threshold: 0.05,
    })]);
    expect(section.code).toContain('columns=all_predictors()');
  });

  it('step_date uses column= (singular), not columns=', () => {
    const section = generateRecipe([buildFSRecipe('step_date', {
      features: ['year', 'month'],
    })]);
    expect(section.code).toMatch(/step_date\(column=/);
    expect(section.code).not.toContain('step_date(columns=');
  });

  it('step_fourier uses date_column= kwarg', () => {
    const section = generateRecipe([buildFSRecipe('step_fourier', {
      period: 12,
      K: 3,
    })]);
    expect(section.code).toContain('date_column=');
  });
});

describe('C-P3-3: step_lag / step_lead CSV-string → int list coercion', () => {
  function buildRecipeWith(params: Record<string, unknown>, stepType = 'step_lag'): RecipeConfig {
    return {
      enabled: true,
      name: 'Test',
      formula: 'y ~ .',
      steps: [
        {
          enabled: true,
          type: stepType,
          columns: ['brent', 'wti'],
          params,
        },
      ],
    } as unknown as RecipeConfig;
  }

  it('converts lag CSV string "1,3,12" into a Python int list', () => {
    const section = generateRecipe([buildRecipeWith({ lags: '1,3,12' })]);
    expect(section.code).toContain('lags=[1, 3, 12]');
    expect(section.code).not.toContain('lags="1,3,12"');
    expect(section.code).not.toMatch(/lags='[^']*'/);
  });

  it('accepts legacy `lag` key and still emits lags=[...] list form', () => {
    const section = generateRecipe([buildRecipeWith({ lag: '2,4,6' })]);
    expect(section.code).toContain('lags=[2, 4, 6]');
  });

  it('passes an int[] value through untouched', () => {
    const section = generateRecipe([buildRecipeWith({ lags: [1, 7, 14] })]);
    expect(section.code).toContain('lags=[1, 7, 14]');
  });

  it('drops non-numeric fragments from a mixed CSV string', () => {
    const section = generateRecipe([buildRecipeWith({ lags: '1, abc, 3' })]);
    expect(section.code).toContain('lags=[1, 3]');
  });

  it('applies the same coercion to step_lead', () => {
    const section = generateRecipe([buildRecipeWith({ leads: '1,2,3' }, 'step_lead')]);
    expect(section.code).toContain('leads=[1, 2, 3]');
    expect(section.code).not.toContain('leads="1,2,3"');
  });
});

describe('all_numeric export reproduces the backend selector', () => {
  it('a step with columns "all_numeric" exports all_numeric() (outcome-inclusive, as run)', () => {
    const recipe = {
      name: 'r',
      formula: 'y ~ .',
      steps: [{ type: 'step_lag', columns: 'all_numeric', enabled: true, params: { lags: [1] } }],
    } as unknown as RecipeConfig;
    const code = generateRecipe([recipe]).code;
    expect(code).toContain('columns=all_numeric()');
    expect(code).not.toContain('all_numeric_predictors()');
  });
});

describe('step_eix export', () => {
  it('emits an unfitted booster with fit_in_prep=True and the right imports', () => {
    const recipe = {
      name: 'r',
      formula: 'y ~ .',
      steps: [{
        type: 'step_eix', columns: 'all_predictors', enabled: true,
        params: { engine: 'lightgbm', trees: 40, tree_depth: 2, option: 'both', top_n: 5 },
      }],
    } as unknown as RecipeConfig;
    const code = generateRecipe([recipe]).code;
    expect(code).toContain('.add_step(StepEIX(tree_model=LGBMRegressor(n_estimators=40, max_depth=2');
    expect(code).toContain('outcome="y"');
    expect(code).toContain('top_n=5');
    expect(code).toContain('fit_in_prep=True');
    expect(code).not.toContain('columns=');
  });
});
