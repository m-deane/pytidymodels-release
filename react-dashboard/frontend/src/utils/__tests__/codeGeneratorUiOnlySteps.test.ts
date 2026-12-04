/**
 * Report row 13: UI-only step ids must export the real py_recipes call(s) the
 * backend (recipe_build.py explicit branch) runs, never a Recipe method that
 * does not exist.
 *
 * fixtures/recipe-methods.json is `sorted(n for n in dir(Recipe) if
 * n.startswith('step_'))` from the py_recipes installed in the dashboard venv.
 */
import { describe, it, expect } from 'vitest';
import { generateRecipe, generateFullScript } from '../codeGenerator';
import { ALL_STEPS } from '../../data/recipeSteps';
import type { RecipeConfig, StepConfig } from '../../store/workflowStore';
import recipeMethods from './fixtures/recipe-methods.json';

const REAL_METHODS = new Set<string>(recipeMethods as string[]);

function recipeWith(
  type: string,
  params: Record<string, unknown> = {},
  columns: StepConfig['columns'] = 'all_numeric_predictors' as StepConfig['columns'],
): RecipeConfig {
  return {
    enabled: true,
    name: 'T',
    formula: 'y ~ .',
    steps: [{ enabled: true, type, columns, params }],
  } as unknown as RecipeConfig;
}

const code = (type: string, params?: Record<string, unknown>, columns?: StepConfig['columns']) =>
  generateRecipe([recipeWith(type, params, columns)]).code;

describe('every UI step id exports a real Recipe method', () => {
  it('fixture is non-trivial', () => {
    expect(REAL_METHODS.size).toBeGreaterThan(150);
    expect(REAL_METHODS.has('step_rolling')).toBe(true);
  });

  it.each(ALL_STEPS.map((s) => s.type))('%s', (type) => {
    const def = ALL_STEPS.find((s) => s.type === type)!;
    const params: Record<string, unknown> = {};
    for (const p of def.params) if (p.default !== undefined) params[p.name] = p.default;
    const out = code(type, params);
    const methods = [...out.matchAll(/^\s+\.(step_\w+)\(/gm)].map((m) => m[1]);
    for (const m of methods) {
      expect(REAL_METHODS.has(m), `${type} emitted unknown Recipe method ${m}`).toBe(true);
    }
  });
});

describe('indicator steps export what the backend runs', () => {
  it('step_sma -> step_rolling(window, stats=["mean"])', () => {
    const out = code('step_sma', { period: 10 });
    expect(out).toContain('.step_rolling(columns=all_numeric_predictors(), window=10, stats=["mean"])');
  });
  it('step_ema -> step_ewm(span, statistics=["mean"]); span wins over period', () => {
    expect(code('step_ema', { period: 10 })).toContain('.step_ewm(columns=all_numeric_predictors(), span=10, statistics=["mean"])');
    expect(code('step_ema', { period: 10, span: 7 })).toContain('span=7');
  });
  it('step_rsi -> step_oscillators(rsi only)', () => {
    const out = generateRecipe([recipeWith('step_rsi', { period: 9 }, ['close'] as StepConfig['columns'])], {
      dateColumn: 'date',
    }).code;
    expect(out).toContain('.step_oscillators(date_col="date", close_col="close", rsi_periods=[9], macd=False)');
  });
  it('step_macd -> step_oscillators(macd only)', () => {
    const out = generateRecipe(
      [recipeWith('step_macd', { fast_period: 5, slow_period: 20, signal_period: 4 }, ['close'] as StepConfig['columns'])],
      { dateColumn: 'date', groupColumn: 'grp' },
    ).code;
    expect(out).toContain(
      '.step_oscillators(date_col="date", close_col="close", group_col="grp", rsi_periods=None, macd=True, macd_fast=5, macd_slow=20, macd_signal=4)',
    );
  });
  it('step_bollinger -> step_volatility(bbands only)', () => {
    const out = generateRecipe(
      [recipeWith('step_bollinger', { period: 15, std_dev: 2.5 }, ['close'] as StepConfig['columns'])],
      { dateColumn: 'date' },
    ).code;
    expect(out).toContain(
      '.step_volatility(date_col="date", close_col="close", bbands=True, bbands_period=15, bbands_std=2.5, atr=False)',
    );
  });
  it('step_atr -> step_volatility(atr only) with high/low', () => {
    const out = generateRecipe(
      [recipeWith('step_atr', { period: 7, high_col: 'hi', low_col: 'lo' }, ['close'] as StepConfig['columns'])],
      { dateColumn: 'date' },
    ).code;
    expect(out).toContain(
      '.step_volatility(date_col="date", close_col="close", high_col="hi", low_col="lo", atr=True, atr_periods=[7], bbands=False)',
    );
  });
  it('step_adx -> step_trend(adx=True)', () => {
    const out = generateRecipe(
      [recipeWith('step_adx', { period: 7, high_col: 'hi', low_col: 'lo' }, ['close'] as StepConfig['columns'])],
      { dateColumn: 'date' },
    ).code;
    expect(out).toContain(
      '.step_trend(date_col="date", close_col="close", high_col="hi", low_col="lo", adx=True, adx_periods=[7])',
    );
  });
});

describe('encoding / selection aliases export what the backend runs', () => {
  it('step_ordinal -> step_integer', () => {
    expect(code('step_ordinal', {}, 'all_nominal' as StepConfig['columns'])).toContain('.step_integer(columns=all_nominal())');
  });
  it('step_target -> step_target_encode(columns, outcome, smooth)', () => {
    expect(code('step_target', {}, 'all_nominal' as StepConfig['columns'])).toContain(
      '.step_target_encode(columns=all_nominal(), outcome="y", smooth="auto")',
    );
  });
  it('step_bin -> step_discretize(num_breaks, method)', () => {
    expect(code('step_bin', { num_breaks: 8, method: 'width' })).toContain(
      '.step_discretize(columns=all_numeric_predictors(), num_breaks=8, method="width")',
    );
  });
  it('step_corr -> step_select_corr(outcome, threshold) with no selector', () => {
    const out = code('step_corr', { threshold: 0.8 });
    expect(out).toContain('.step_select_corr(outcome="y", threshold=0.8)');
    expect(out).not.toContain('all_numeric_predictors()');
  });
  it('step_spline_b -> step_bs, one call per explicit column, df/degree', () => {
    const out = code('step_spline_b', { deg_free: 5, degree: 3 }, ['a', 'b'] as StepConfig['columns']);
    expect(out).toContain('.step_bs(column="a", df=5, degree=3)');
    expect(out).toContain('.step_bs(column="b", df=5, degree=3)');
  });
  it('step_spline -> step_ns(column=...) per explicit column (single-column signature)', () => {
    const out = code('step_spline', { deg_free: 4 }, ['a'] as StepConfig['columns']);
    expect(out).toContain('.step_ns(column="a", df=4)');
  });
});

describe('row operations export pandas before the recipe, not fake methods', () => {
  const pre = (type: string, params: Record<string, unknown>, columns?: StepConfig['columns']) => {
    const out = code(type, params, columns);
    expect(out).not.toMatch(new RegExp(`\\.${type}\\(`));
    expect(out.indexOf('Recipe(')).toBeGreaterThan(out.indexOf(`# ${type}`));
    return out;
  };
  it('step_filter -> df.query', () => {
    expect(pre('step_filter', { condition: 'sales > 0' })).toContain('df = df.query("sales > 0")');
  });
  it('step_slice -> df.iloc[start:end]', () => {
    expect(pre('step_slice', { start: 5, end: 50 })).toContain('df = df.iloc[5:50].reset_index(drop=True)');
  });
  it('step_arrange -> sort_values on explicit columns', () => {
    expect(pre('step_arrange', { descending: true }, ['a', 'b'] as StepConfig['columns'])).toContain(
      'df = df.sort_values(by=["a", "b"], ascending=False).reset_index(drop=True)',
    );
  });
  it('step_sample -> df.sample', () => {
    expect(pre('step_sample', { size: 100, replace: true })).toContain('df = df.sample(n=100, replace=True).reset_index(drop=True)');
  });
  it('step_shuffle -> df.sample(frac=1, random_state=seed)', () => {
    expect(pre('step_shuffle', { seed: 3 })).toContain('df = df.sample(frac=1, random_state=3).reset_index(drop=True)');
  });
  it('a disabled-row-op recipe still renders the recipe chain unchanged', () => {
    const out = code('step_filter', { condition: 'a > 1' });
    expect(out).toContain('recipe = (');
    expect(out).toContain('Recipe("y ~ .")');
  });
});

describe('full script wires dateColumn/groupColumn into indicator steps', () => {
  it('uses dataConfig.dateColumn', () => {
    const script = generateFullScript({
      dataConfig: {
        outcomeColumn: 'y', dateColumn: 'dt', groupColumn: '', splitType: 'time',
        trainTestSplit: 0.8, fileName: '', columns: [], columnsLoaded: false,
      },
      recipes: [recipeWith('step_rsi', {}, ['close'] as StepConfig['columns'])],
      models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
      workflowSetConfig: {
        name: 'w', fitMode: 'standard', cvFolds: 5, tuningMethod: 'none', tuningGridSize: 10,
        tuningMaxIterations: 20, raceBurnIn: 4, raceConfidence: 0.05, raceMinMargin: 0.05,
        simAnnealRestart: true, simAnnealCooling: 0.9, primaryMetric: 'rmse',
        metrics: ['rmse'], parallelWorkers: 1,
      },
    } as never);
    expect(script.fullCode).toContain('date_col="dt"');
  });
});
