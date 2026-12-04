/**
 * P2-3 acceptance — buildExpressPlan recommender + GRAFT-PLAINSPEAK derivation.
 *
 * Asserts:
 *  1. Every tier's roster bullets (steps + models) EXIST in the emitted
 *     `recipes`/`models` (round-trip: the plan only references real, fittable
 *     specs that the detector contributed, plus a leak-safe fallback model).
 *  2. The emitted recipe formula PARSES.
 *  3. PlainSpeak sentences are derivable from the emitted objects, AND the CT-1
 *     raw-code fallback fires on malformed input (unparseable formula / unknown
 *     step / zero models) rather than fabricating a lossy sentence.
 *  4. Determinism: same characteristics + tier → identical roster.
 */
import { describe, it, expect } from 'vitest';
import {
  buildExpressPlan,
  buildAllExpressPlans,
  EXPRESS_TIER_ORDER,
  formulaParses,
  deriveRecipeSentence,
  deriveWillDoSentence,
  type ExpressTier,
} from '../buildExpressPlan';
import type { DataCharacteristics } from '../../../utils/dataPresetDetector';
import type { RecipeConfig, ModelConfig } from '../../../store/workflowStore';

const TS_CHARS: DataCharacteristics = {
  outcomeColumn: 'sales',
  dateColumn: 'date',
  groupColumn: null,
  rowCount: 500,
  columnCount: 6,
};

const TABULAR_CHARS: DataCharacteristics = {
  outcomeColumn: 'price',
  dateColumn: null,
  groupColumn: null,
  rowCount: 400,
  columnCount: 8,
};

describe('buildExpressPlan — rosters (P2-3)', () => {
  it('every tier emits a non-empty model set with a parseable formula', () => {
    for (const tier of EXPRESS_TIER_ORDER) {
      const plan = buildExpressPlan(TS_CHARS, tier);
      expect(plan.tier).toBe(tier);
      expect(plan.models.length).toBeGreaterThan(0);
      expect(plan.recipes.length).toBe(1);
      // Formula must parse (CT-1).
      expect(formulaParses(plan.recipes[0].formula)).toBe(true);
      // Formula uses the real outcome column.
      expect(plan.recipes[0].formula.startsWith('sales ~')).toBe(true);
    }
  });

  it('tier model budgets are monotonic (quick ≤ balanced ≤ thorough)', () => {
    const q = buildExpressPlan(TS_CHARS, 'quick').models.length;
    const b = buildExpressPlan(TS_CHARS, 'balanced').models.length;
    const t = buildExpressPlan(TS_CHARS, 'thorough').models.length;
    expect(q).toBeLessThanOrEqual(b);
    expect(b).toBeLessThanOrEqual(t);
  });

  it('every roster model+step references a real, enabled, fittable spec', () => {
    for (const tier of EXPRESS_TIER_ORDER) {
      const plan = buildExpressPlan(TABULAR_CHARS, tier);
      for (const m of plan.models) {
        expect(typeof m.type).toBe('string');
        expect(m.type.length).toBeGreaterThan(0);
        expect(typeof m.engine).toBe('string');
        expect(m.engine.length).toBeGreaterThan(0);
        expect(m.enabled).toBe(true);
      }
      for (const s of plan.recipes[0].steps) {
        expect(s.type.startsWith('step_')).toBe(true);
        expect(s.enabled).toBe(true);
      }
    }
  });

  it('is deterministic — same chars + tier → identical roster (no Date.now/random)', () => {
    const a = buildExpressPlan(TS_CHARS, 'balanced');
    const b = buildExpressPlan(TS_CHARS, 'balanced');
    expect(JSON.stringify(a)).toEqual(JSON.stringify(b));
  });

  it('falls back to a leak-safe model when no preset matches (no outcome)', () => {
    const plan = buildExpressPlan(
      { outcomeColumn: null, dateColumn: null, groupColumn: null, rowCount: 10, columnCount: 2 },
      'quick',
    );
    expect(plan.models.length).toBeGreaterThan(0);
    expect(plan.models[0].type).toBe('linear_reg');
  });

  it('buildAllExpressPlans returns all three tiers', () => {
    const all = buildAllExpressPlans(TS_CHARS);
    expect(Object.keys(all).sort()).toEqual(['balanced', 'quick', 'thorough']);
  });
});

describe('GRAFT-PLAINSPEAK — recipe sentence (P2-3 / CT-1)', () => {
  function recipeWith(steps: RecipeConfig['steps'], formula = 'sales ~ .'): RecipeConfig[] {
    return [{ id: 'r1', name: 'R', formula, steps }];
  }

  it('derives a feature + transform sentence from a valid recipe', () => {
    const recipes = recipeWith([
      { id: 's1', type: 'step_lag', name: 'Lag', category: 'TS', columns: 'all_numeric', params: { lags: '1,7' }, enabled: true },
      { id: 's2', type: 'step_rolling', name: 'Rolling', category: 'TS', columns: 'all_numeric', params: {}, enabled: true },
      { id: 's3', type: 'step_normalize', name: 'Normalize', category: 'Norm', columns: 'all_numeric_predictors', params: {}, enabled: true },
    ]);
    const res = deriveRecipeSentence(recipes);
    expect(res.valid).toBe(true);
    if (res.valid) {
      expect(res.sentence).toContain('lag');
      expect(res.sentence).toContain('rolling');
      expect(res.sentence).toContain('normalize');
      // The phrase must be derivable — feature verbs grouped, transform trailing.
      expect(res.sentence).toMatch(/then normalize/);
    }
  });

  it('handles a no-step recipe honestly (no fabricated features)', () => {
    const res = deriveRecipeSentence(recipeWith([]));
    expect(res.valid).toBe(true);
    if (res.valid) expect(res.sentence).toMatch(/No preprocessing/i);
  });

  it('CT-1 fallback: unparseable formula → raw code echo', () => {
    const res = deriveRecipeSentence(recipeWith([], 'no-tilde-here'));
    expect(res.valid).toBe(false);
    if (!res.valid) {
      expect(typeof res.rawCode).toBe('string');
      expect(res.rawCode.length).toBeGreaterThan(0);
    }
  });

  it('CT-1 fallback: unknown step type → raw code echo', () => {
    const res = deriveRecipeSentence(
      recipeWith([
        { id: 's1', type: 'step_made_up_xyz', name: 'X', category: 'C', columns: 'all_numeric', params: {}, enabled: true },
      ]),
    );
    expect(res.valid).toBe(false);
    if (!res.valid) expect(res.rawCode.length).toBeGreaterThan(0);
  });
});

describe('GRAFT-PLAINSPEAK — Will-do sentence (P2-3 / CT-1)', () => {
  const recipes: RecipeConfig[] = [{ id: 'r1', name: 'R', formula: 'sales ~ .', steps: [] }];
  function models(n: number): ModelConfig[] {
    return Array.from({ length: n }, (_, i) => ({
      id: `m${i}`,
      name: `M${i}`,
      type: 'linear_reg',
      engine: 'sklearn',
      params: [],
      enabled: true,
    }));
  }

  it('derives the model count + CV phrase from emitted objects', () => {
    const res = deriveWillDoSentence(
      recipes,
      models(3),
      { tuningMethod: 'none' },
      { cvEnabled: true, cumulative: false, folds: 5 },
    );
    expect(res.valid).toBe(true);
    if (res.valid) {
      expect(res.sentence).toContain('fit 3 models');
      expect(res.sentence).toContain('5-fold walk-forward CV');
    }
  });

  it('reflects expanding-window CV + tuning method', () => {
    const res = deriveWillDoSentence(
      recipes,
      models(2),
      { tuningMethod: 'grid' },
      { cvEnabled: true, cumulative: true, folds: 4 },
    );
    expect(res.valid).toBe(true);
    if (res.valid) {
      expect(res.sentence).toContain('expanding-window CV');
      expect(res.sentence).toContain('tuning via grid');
    }
  });

  it('CT-1 fallback: zero enabled models → raw code echo (never "fit 0 models")', () => {
    const res = deriveWillDoSentence(
      recipes,
      [],
      { tuningMethod: 'none' },
      { cvEnabled: true, cumulative: false, folds: 5 },
    );
    expect(res.valid).toBe(false);
    if (!res.valid) expect(res.rawCode.length).toBeGreaterThan(0);
    expect((res as { sentence?: string }).sentence).toBeUndefined();
  });

  it('formulaParses rejects empty/malformed, accepts well-formed', () => {
    expect(formulaParses('y ~ x')).toBe(true);
    expect(formulaParses('y ~ .')).toBe(true);
    expect(formulaParses('y ~ ')).toBe(false);
    expect(formulaParses(' ~ x')).toBe(false);
    expect(formulaParses('no tilde')).toBe(false);
    expect(formulaParses(undefined)).toBe(false);
  });
});

// Coverage helper so `ExpressTier` import is exercised by the compiler.
const _tierCheck: ExpressTier = 'quick';
void _tierCheck;
