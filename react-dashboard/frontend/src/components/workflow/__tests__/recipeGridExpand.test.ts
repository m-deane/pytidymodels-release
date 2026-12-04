/**
 * recipeGridExpand — pure cross-product engine.
 *
 * Asserts the count helper + materialiser reproduce the numbers the python
 * proving test (generate_recipe_combinations / count_recipe_combinations)
 * produces:
 *   - 1 × 2 × 2 = 4 (stage-alternative cross)
 *   - 2 × 3 = 6
 *   - StepPCA(num_comp=3) vs StepPCA(num_comp=5) → 2 distinct param-bearing
 *     recipes, each carrying its num_comp in steps[]
 *   - 2 × 2 pca×lag = 4 with all four param pairs present
 *   - [step, None] doubling + an all-skip 0-step base recipe
 *   - StepLag(lags="1,7") vs StepLag(lags="1,7,14") carried distinctly
 */
import { describe, it, expect } from 'vitest';
import {
  paramCombos,
  paramComboCount,
  stageOptions,
  computeRecipeGridCount,
  expandRecipeGrid,
} from '../recipeGridExpand';
import type { GridAlternative, GridStage, RecipeGridSpec } from '../recipeGridTypes';

// ---------- builders ----------

let counter = 0;
function id(): string {
  return `id-${counter++}`;
}

function stepAlt(stepType: string, params: GridAlternative['params'] = []): GridAlternative {
  return { id: id(), kind: 'step', stepType, columns: 'all_numeric_predictors', params };
}

function skipAlt(): GridAlternative {
  return { id: id(), kind: 'skip', params: [] };
}

function stage(name: string, alternatives: GridAlternative[]): GridStage {
  return { id: id(), name, alternatives };
}

function singleParam(name: string, value: number | string): GridAlternative['params'][number] {
  return { name, mode: 'single', value, values: [value] };
}

function multiParam(
  name: string,
  values: (number | string)[],
): GridAlternative['params'][number] {
  return { name, mode: 'multi', value: values[0], values };
}

// ============================================================
// paramCombos / paramComboCount
// ============================================================

describe('paramCombos / paramComboCount', () => {
  it('a single-mode param yields one combo carrying its value', () => {
    const alt = stepAlt('step_pca', [singleParam('num_comp', 5)]);
    const combos = paramCombos(alt);
    expect(combos).toEqual([{ num_comp: 5 }]);
    expect(paramComboCount(alt)).toBe(1);
  });

  it('a multi-mode param explodes into one combo per value', () => {
    const alt = stepAlt('step_pca', [multiParam('num_comp', [3, 5])]);
    const combos = paramCombos(alt);
    expect(combos).toEqual([{ num_comp: 3 }, { num_comp: 5 }]);
    expect(paramComboCount(alt)).toBe(2);
  });

  it('two multi params multiply (2 × 2 = 4) with all pairs present', () => {
    const alt = stepAlt('step_pca', [
      multiParam('num_comp', [3, 5]),
      multiParam('threshold', [0.8, 0.9]),
    ]);
    const combos = paramCombos(alt);
    expect(paramComboCount(alt)).toBe(4);
    expect(combos).toHaveLength(4);
    expect(combos).toEqual(
      expect.arrayContaining([
        { num_comp: 3, threshold: 0.8 },
        { num_comp: 3, threshold: 0.9 },
        { num_comp: 5, threshold: 0.8 },
        { num_comp: 5, threshold: 0.9 },
      ]),
    );
  });

  it('keeps CSV string param values verbatim (lags "1,7" vs "1,7,14")', () => {
    const alt = stepAlt('step_lag', [multiParam('lags', ['1,7', '1,7,14'])]);
    const combos = paramCombos(alt);
    expect(combos).toEqual([{ lags: '1,7' }, { lags: '1,7,14' }]);
  });

  it('a skip alternative contributes exactly one option', () => {
    expect(paramComboCount(skipAlt())).toBe(1);
  });
});

// ============================================================
// stageOptions
// ============================================================

describe('stageOptions', () => {
  it('[StepNormalize, StepRange] → 2 step options', () => {
    const s = stage('scale', [stepAlt('step_normalize'), stepAlt('step_range')]);
    const opts = stageOptions(s);
    expect(opts).toHaveLength(2);
    expect(opts.every((o) => o !== null)).toBe(true);
  });

  it('[StepPCA(3), StepPCA(5)] → 2 distinct param-bearing options', () => {
    const s = stage('reduce', [
      stepAlt('step_pca', [singleParam('num_comp', 3)]),
      stepAlt('step_pca', [singleParam('num_comp', 5)]),
    ]);
    const opts = stageOptions(s);
    expect(opts).toHaveLength(2);
    expect(opts.map((o) => (o ? o.params.num_comp : null))).toEqual([3, 5]);
  });

  it('[StepNormalize, None] → 2 options, the second a null skip', () => {
    const s = stage('scale', [stepAlt('step_normalize'), skipAlt()]);
    const opts = stageOptions(s);
    expect(opts).toHaveLength(2);
    expect(opts[1]).toBeNull();
  });

  it('one alternative with a 2-value multi param → 2 options', () => {
    const s = stage('reduce', [stepAlt('step_pca', [multiParam('num_comp', [3, 5])])]);
    expect(stageOptions(s)).toHaveLength(2);
  });
});

// ============================================================
// computeRecipeGridCount
// ============================================================

describe('computeRecipeGridCount', () => {
  it('1 × 2 × 2 = 4 (single-step, 2-alt, 2-alt stages)', () => {
    const stages = [
      stage('a', [stepAlt('step_normalize')]),
      stage('b', [stepAlt('step_pca'), stepAlt('step_ica')]),
      stage('c', [stepAlt('step_log'), skipAlt()]),
    ];
    expect(computeRecipeGridCount(stages)).toBe(4);
  });

  it('2 × 3 = 6', () => {
    const stages = [
      stage('a', [stepAlt('step_normalize'), stepAlt('step_range')]),
      stage('b', [stepAlt('step_pca'), stepAlt('step_ica'), skipAlt()]),
    ];
    expect(computeRecipeGridCount(stages)).toBe(6);
  });

  it('a 2-value multi param makes a single alternative count as 2 options', () => {
    const stages = [stage('reduce', [stepAlt('step_pca', [multiParam('num_comp', [3, 5])])])];
    expect(computeRecipeGridCount(stages)).toBe(2);
  });

  it('2 × 2 pca×lag = 4 (two single-alt stages each with a 2-value sweep)', () => {
    const stages = [
      stage('reduce', [stepAlt('step_pca', [multiParam('num_comp', [3, 5])])]),
      stage('lag', [stepAlt('step_lag', [multiParam('lags', ['1,7', '1,7,14'])])]),
    ];
    expect(computeRecipeGridCount(stages)).toBe(4);
  });

  it('[step, None] doubles a stage (skip = +1 option)', () => {
    const stages = [stage('scale', [stepAlt('step_normalize'), skipAlt()])];
    expect(computeRecipeGridCount(stages)).toBe(2);
  });
});

// ============================================================
// expandRecipeGrid — the headline: populated steps[]
// ============================================================

describe('expandRecipeGrid', () => {
  const spec = (stages: GridStage[]): RecipeGridSpec => ({ formula: 'y ~ .', stages });

  it('1 × 2 × 2 = 4 → exactly 4 RecipeConfigs', () => {
    const recipes = expandRecipeGrid(
      spec([
        stage('a', [stepAlt('step_normalize')]),
        stage('b', [stepAlt('step_pca'), stepAlt('step_ica')]),
        stage('c', [stepAlt('step_log'), skipAlt()]),
      ]),
    );
    expect(recipes).toHaveLength(4);
    recipes.forEach((r) => expect(r.formula).toBe('y ~ .'));
  });

  it('every generated recipe carries the spec formula', () => {
    const recipes = expandRecipeGrid({
      formula: 'sales ~ price + promo',
      stages: [stage('scale', [stepAlt('step_normalize')])],
    });
    expect(recipes.map((r) => r.formula)).toEqual(['sales ~ price + promo']);
  });

  it('param VALUES produce DISTINCT recipes carrying those params in steps[]', () => {
    // The headline: StepPCA(num_comp=3) vs StepPCA(num_comp=5).
    const recipes = expandRecipeGrid(
      spec([stage('reduce', [stepAlt('step_pca', [multiParam('num_comp', [3, 5])])])]),
    );
    expect(recipes).toHaveLength(2);
    // Each recipe has ONE populated step carrying its own num_comp.
    const numComps = recipes.map((r) => {
      expect(r.steps).toHaveLength(1);
      expect(r.steps[0].type).toBe('step_pca');
      return r.steps[0].params.num_comp;
    });
    expect(numComps.sort()).toEqual([3, 5]);
  });

  it('2 × 2 pca×lag = 4 with all four (num_comp, lags) pairs in steps[]', () => {
    const recipes = expandRecipeGrid(
      spec([
        stage('reduce', [stepAlt('step_pca', [multiParam('num_comp', [3, 5])])]),
        stage('lag', [stepAlt('step_lag', [multiParam('lags', ['1,7', '1,7,14'])])]),
      ]),
    );
    expect(recipes).toHaveLength(4);
    const pairs = recipes.map((r) => {
      const pca = r.steps.find((s) => s.type === 'step_pca');
      const lag = r.steps.find((s) => s.type === 'step_lag');
      return `${pca?.params.num_comp}|${lag?.params.lags}`;
    });
    expect(pairs.sort()).toEqual(['3|1,7', '3|1,7,14', '5|1,7', '5|1,7,14']);
  });

  it('a [step, None] stage produces with-step AND without-step variants', () => {
    const recipes = expandRecipeGrid(
      spec([stage('scale', [stepAlt('step_normalize'), skipAlt()])]),
    );
    expect(recipes).toHaveLength(2);
    const stepCounts = recipes.map((r) => r.steps.length).sort();
    expect(stepCounts).toEqual([0, 1]); // one WITH the step, one WITHOUT
    // The with-step variant carries the populated normalize step.
    const withStep = recipes.find((r) => r.steps.length === 1)!;
    expect(withStep.steps[0].type).toBe('step_normalize');
    // The skip variant is a valid base recipe with zero steps.
    const baseRecipe = recipes.find((r) => r.steps.length === 0)!;
    expect(baseRecipe.steps).toEqual([]);
    expect(baseRecipe.name).toMatch(/base \(no steps\)/);
  });

  it('an all-skip grid yields a single 0-step base recipe', () => {
    const recipes = expandRecipeGrid(spec([stage('scale', [skipAlt()])]));
    expect(recipes).toHaveLength(1);
    expect(recipes[0].steps).toEqual([]);
  });

  it('CSV lags "1,7" vs "1,7,14" are carried distinctly into steps[]', () => {
    const recipes = expandRecipeGrid(
      spec([stage('lag', [stepAlt('step_lag', [multiParam('lags', ['1,7', '1,7,14'])])])]),
    );
    expect(recipes.map((r) => r.steps[0].params.lags).sort()).toEqual(['1,7', '1,7,14']);
  });

  it('populated steps carry leak-safe columns + enabled + a name', () => {
    const recipes = expandRecipeGrid(
      spec([stage('scale', [stepAlt('step_normalize', [])])]),
    );
    const s = recipes[0].steps[0];
    expect(s.columns).toBe('all_numeric_predictors');
    expect(s.enabled).toBe(true);
    expect(s.name).toBeTruthy();
    expect(s.id).toBeTruthy();
  });

  it('drops an empty-string "outcome" param instead of sending it verbatim (seedGridParams has no dataset context, so a required outcome param can only default to \'\')', () => {
    // step_boruta/step_rfe/step_vip-style: grid seeding has no dataset
    // context, so `outcome` seeds to '' by defaultParamValue. Sending
    // `outcome: ''` would win over the backend's own
    // `step_params.get('outcome', outcome_col)` fallback (the key IS
    // present), silently misconfiguring the step. It must be dropped so the
    // backend falls back to the real workflow outcome.
    const recipes = expandRecipeGrid(
      spec([stage('select', [stepAlt('step_boruta', [singleParam('outcome', '')])])]),
    );
    expect(recipes[0].steps[0].params).not.toHaveProperty('outcome');
  });

  it('keeps a genuinely-set outcome param', () => {
    const recipes = expandRecipeGrid(
      spec([stage('select', [stepAlt('step_boruta', [singleParam('outcome', 'sales')])])]),
    );
    expect(recipes[0].steps[0].params.outcome).toBe('sales');
  });

  it('recipe names are disambiguated by a numeric prefix', () => {
    const recipes = expandRecipeGrid(
      spec([stage('reduce', [stepAlt('step_pca', [multiParam('num_comp', [3, 5])])])]),
    );
    expect(recipes[0].name).toMatch(/^Recipe 1:/);
    expect(recipes[1].name).toMatch(/^Recipe 2:/);
    expect(recipes[0].name).not.toBe(recipes[1].name);
  });
});

// ============================================================
// Hard cap (perf/crash guardrail)
// ============================================================

describe('expandRecipeGrid — hard cap', () => {
  it('throws instead of materialising a grid past RECIPE_GRID_HARD_CAP', () => {
    // Two stages, each sweeping 200 values -> 200 x 200 = 40,000 recipes,
    // comfortably past RECIPE_GRID_HARD_CAP (20,000) -- a size that would
    // hang or crash the tab if actually materialised.
    const bigValues = Array.from({ length: 200 }, (_, i) => i);
    const stages = [
      stage('a', [stepAlt('step_pca', [multiParam('num_comp', bigValues)])]),
      stage('b', [stepAlt('step_pca', [multiParam('num_comp', bigValues)])]),
    ];
    expect(computeRecipeGridCount(stages)).toBe(40_000);
    expect(() => expandRecipeGrid({ formula: 'y ~ .', stages })).toThrow(/hard limit|40000|40,000/i);
  });

  it('does not throw for a grid at or below the hard cap', () => {
    const stages = [stage('reduce', [stepAlt('step_pca', [multiParam('num_comp', [3, 5])])])];
    expect(() => expandRecipeGrid({ formula: 'y ~ .', stages })).not.toThrow();
  });
});
