/**
 * Tests for modelDefinitions.ts — verifies catalogue completeness against
 * the py-parsnip library as of v0.8.x.
 *
 * Checks:
 * 1. All expected model types are present in ALL_MODELS
 * 2. New models (extra_trees, naive_bayes, stl_reg) have correct params
 * 3. linear_reg has penalty + mixture with tunable ranges and no hard default
 * 4. naive_reg has seasonal_period with correct description
 * 5. No duplicate model types
 * 6. getModelDefinition() resolves correctly
 * 7. MODEL_CATEGORIES covers every model in ALL_MODELS
 */

import { describe, it, expect } from 'vitest';
import { CATALOG_MODELS } from '../generatedCatalog';
import {
  ALL_MODELS,
  MODEL_CATEGORIES,
  TOTAL_MODEL_COUNT,
  getModelDefinition,
  getModelsByCategory,
} from '../modelDefinitions';

// ---------------------------------------------------------------------------
// 1. Complete library coverage
// ---------------------------------------------------------------------------

describe('modelDefinitions catalogue completeness', () => {
  const modelTypes = ALL_MODELS.map((m) => m.type);

  it('matches the generated catalog model names', () => {
    const catalogNames = CATALOG_MODELS.map((row) => row.name);
    expect(new Set(modelTypes)).toEqual(new Set(catalogNames));
    expect(modelTypes).toHaveLength(catalogNames.length);
  });

  it('keeps catalog engines, preserving a hand-written default when it is still valid', () => {
    for (const row of CATALOG_MODELS) {
      const model = getModelDefinition(row.name);
      expect(model, row.name).toBeDefined();
      const names = model!.engines.map((engine) => engine.name);
      expect(new Set(names), row.name).toEqual(new Set(row.engines));
      expect(names, row.name).toContain(model!.defaultEngine);
    }
  });

  it('has no duplicate model types', () => {
    const seen = new Set<string>();
    const duplicates: string[] = [];
    for (const type of modelTypes) {
      if (seen.has(type)) duplicates.push(type);
      seen.add(type);
    }
    expect(duplicates, 'Duplicate model types found').toHaveLength(0);
  });

  it('TOTAL_MODEL_COUNT matches ALL_MODELS length', () => {
    expect(TOTAL_MODEL_COUNT).toBe(ALL_MODELS.length);
  });

  it('every model in ALL_MODELS belongs to a category', () => {
    const categorisedTypes = MODEL_CATEGORIES.flatMap((c) =>
      c.models.map((m) => m.type)
    );
    for (const m of ALL_MODELS) {
      expect(
        categorisedTypes,
        `Model ${m.type} not reachable via MODEL_CATEGORIES`
      ).toContain(m.type);
    }
  });
});

// ---------------------------------------------------------------------------
// 2. extra_trees
// ---------------------------------------------------------------------------

describe('extra_trees model definition', () => {
  const model = getModelDefinition('extra_trees');

  it('exists in the catalogue', () => {
    expect(model).toBeDefined();
  });

  it('category is Tree-Based', () => {
    expect(model?.category).toBe('Tree-Based');
  });

  it('mode is both (regression + classification)', () => {
    expect(model?.mode).toBe('both');
  });

  it('engine is sklearn', () => {
    expect(model?.defaultEngine).toBe('sklearn');
    expect(model?.engines.map((e) => e.name)).toContain('sklearn');
  });

  it('has trees param with correct tune range and auto default (frequency-adaptive)', () => {
    const p = model?.params.find((p) => p.name === 'trees');
    expect(p).toBeDefined();
    expect(p?.tunable).toBe(true);
    // 2026-06-14: trees is resolver-owned — no static default so a blank field
    // sends None and the library resolves a length-adaptive value at fit time.
    expect(p?.default).toBeUndefined();
    expect(p?.tuneRange).toEqual([50, 500]);
  });

  it('has min_n param with tune range [2, 40] and auto default (frequency-adaptive)', () => {
    const p = model?.params.find((p) => p.name === 'min_n');
    expect(p).toBeDefined();
    expect(p?.tunable).toBe(true);
    // 2026-06-14: min_n is resolver-owned — no static default (auto).
    expect(p?.default).toBeUndefined();
    expect(p?.tuneRange).toEqual([2, 40]);
  });

  it('has mtry param with tune range [1, 20] and no hard default (null-like)', () => {
    const p = model?.params.find((p) => p.name === 'mtry');
    expect(p).toBeDefined();
    expect(p?.tunable).toBe(true);
    expect(p?.tuneRange).toEqual([1, 20]);
    // mtry has no forced default — should be undefined/omitted
    expect(p?.default).toBeUndefined();
  });
});

// ---------------------------------------------------------------------------
// 3. naive_bayes
// ---------------------------------------------------------------------------

describe('naive_bayes model definition', () => {
  const model = getModelDefinition('naive_bayes');

  it('exists in the catalogue', () => {
    expect(model).toBeDefined();
  });

  it('category is Classification', () => {
    expect(model?.category).toBe('Classification');
  });

  it('mode is classification only', () => {
    expect(model?.mode).toBe('classification');
  });

  it('engine is sklearn', () => {
    expect(model?.defaultEngine).toBe('sklearn');
  });

  it('has smoothness param as tunable with log scale', () => {
    const p = model?.params.find((p) => p.name === 'smoothness');
    expect(p).toBeDefined();
    expect(p?.tunable).toBe(true);
    expect(p?.tuneScale).toBe('log');
    expect(p?.default).toBe(1e-9);
  });

  it('smoothness tune range spans [1e-12, 1e-3]', () => {
    const p = model?.params.find((p) => p.name === 'smoothness');
    expect(p?.tuneRange).toEqual([1e-12, 1e-3]);
  });

  it('Classification category is present in MODEL_CATEGORIES', () => {
    const cat = MODEL_CATEGORIES.find((c) => c.name === 'Classification');
    expect(cat).toBeDefined();
    expect(cat?.models.map((m) => m.type)).toContain('naive_bayes');
  });
});

// ---------------------------------------------------------------------------
// 4. stl_reg
// ---------------------------------------------------------------------------

describe('stl_reg model definition', () => {
  const model = getModelDefinition('stl_reg');

  it('exists in the catalogue', () => {
    expect(model).toBeDefined();
  });

  it('category is Time Series', () => {
    expect(model?.category).toBe('Time Series');
  });

  it('mode is regression', () => {
    expect(model?.mode).toBe('regression');
  });

  it('engine is statsmodels', () => {
    expect(model?.defaultEngine).toBe('statsmodels');
  });

  it('has seasonal_period param defaulting to 12', () => {
    const p = model?.params.find((p) => p.name === 'seasonal_period');
    expect(p).toBeDefined();
    expect(p?.default).toBe(12);
    expect(p?.min).toBe(2);
  });

  it('has trend_deg as integer with default 1, min 0, max 1', () => {
    const p = model?.params.find((p) => p.name === 'trend_deg');
    expect(p).toBeDefined();
    expect(p?.type).toBe('integer');
    expect(p?.default).toBe(1);
    expect(p?.min).toBe(0);
    expect(p?.max).toBe(1);
  });

  it('has seasonal_deg as integer with default 1, min 0, max 1', () => {
    const p = model?.params.find((p) => p.name === 'seasonal_deg');
    expect(p).toBeDefined();
    expect(p?.type).toBe('integer');
    expect(p?.default).toBe(1);
    expect(p?.min).toBe(0);
    expect(p?.max).toBe(1);
  });

  it('has robust boolean param defaulting to false', () => {
    const p = model?.params.find((p) => p.name === 'robust');
    expect(p).toBeDefined();
    expect(p?.type).toBe('boolean');
    expect(p?.default).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// 5. linear_reg — penalty and mixture updates
// ---------------------------------------------------------------------------

describe('linear_reg penalty and mixture params', () => {
  const model = getModelDefinition('linear_reg');

  it('exists in the catalogue', () => {
    expect(model).toBeDefined();
  });

  it('has a penalty param', () => {
    const p = model?.params.find((p) => p.name === 'penalty');
    expect(p).toBeDefined();
  });

  it('penalty is tunable with log scale', () => {
    const p = model?.params.find((p) => p.name === 'penalty');
    expect(p?.tunable).toBe(true);
    expect(p?.tuneScale).toBe('log');
  });

  it('penalty tune range spans [0.001, 10.0]', () => {
    const p = model?.params.find((p) => p.name === 'penalty');
    expect(p?.tuneRange).toEqual([0.001, 10.0]);
  });

  it('penalty description mentions OLS, Ridge, and Lasso', () => {
    const p = model?.params.find((p) => p.name === 'penalty');
    expect(p?.description).toMatch(/OLS/);
    expect(p?.description).toMatch(/Ridge/);
    expect(p?.description).toMatch(/Lasso/);
  });

  it('penalty has no hard default (null/undefined = OLS)', () => {
    const p = model?.params.find((p) => p.name === 'penalty');
    expect(p?.default).toBeUndefined();
  });

  it('has a mixture param', () => {
    const p = model?.params.find((p) => p.name === 'mixture');
    expect(p).toBeDefined();
  });

  it('mixture is tunable with range [0, 1]', () => {
    const p = model?.params.find((p) => p.name === 'mixture');
    expect(p?.tunable).toBe(true);
    expect(p?.tuneRange).toEqual([0.0, 1.0]);
  });

  it('mixture has no hard default (null/undefined = no regularisation)', () => {
    const p = model?.params.find((p) => p.name === 'mixture');
    expect(p?.default).toBeUndefined();
  });
});

// ---------------------------------------------------------------------------
// 6. naive_reg — seasonal_period description
// ---------------------------------------------------------------------------

describe('naive_reg seasonal_period param', () => {
  const model = getModelDefinition('naive_reg');

  it('has a seasonal_period param', () => {
    const p = model?.params.find((p) => p.name === 'seasonal_period');
    expect(p).toBeDefined();
  });

  it('description mentions monthly and quarterly examples', () => {
    const p = model?.params.find((p) => p.name === 'seasonal_period');
    expect(p?.description).toMatch(/12/);
    expect(p?.description).toMatch(/4/);
  });
});

// ---------------------------------------------------------------------------
// 7. getModelDefinition and getModelsByCategory helpers
// ---------------------------------------------------------------------------

describe('catalogue lookup helpers', () => {
  it('getModelDefinition returns correct model for known type', () => {
    const m = getModelDefinition('boost_tree');
    expect(m?.type).toBe('boost_tree');
    expect(m?.name).toBe('Boosted Trees');
  });

  it('getModelDefinition returns undefined for unknown type', () => {
    expect(getModelDefinition('does_not_exist')).toBeUndefined();
  });

  it('getModelsByCategory returns correct models for Tree-Based', () => {
    const treeBased = getModelsByCategory('Tree-Based');
    const types = treeBased.map((m) => m.type);
    expect(types).toContain('decision_tree');
    expect(types).toContain('rand_forest');
    expect(types).toContain('bag_tree');
    expect(types).toContain('extra_trees');
  });

  it('getModelsByCategory returns only classification models for Classification', () => {
    const classificationModels = getModelsByCategory('Classification');
    expect(classificationModels.map((m) => m.type)).toContain('naive_bayes');
    for (const m of classificationModels) {
      expect(m.mode).toBe('classification');
    }
  });

  it('getModelsByCategory returns stl_reg for Time Series', () => {
    const ts = getModelsByCategory('Time Series');
    expect(ts.map((m) => m.type)).toContain('stl_reg');
  });
});
