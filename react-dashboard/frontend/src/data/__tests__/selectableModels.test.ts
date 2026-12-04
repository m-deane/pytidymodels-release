/**
 * UX-7 regression test — deprecated models (sarimax_reg) must be excluded from
 * the selectable model picker, while remaining resolvable in the full catalog
 * for historical results / code generation / QuickDocs.
 */
import { describe, it, expect } from 'vitest';
import {
  ALL_MODELS,
  SELECTABLE_MODELS,
  SELECTABLE_MODEL_COUNT,
  TOTAL_MODEL_COUNT,
  getModelDefinition,
  getSelectableModelsByCategory,
} from '../modelDefinitions';

describe('UX-7: deprecated models excluded from the picker', () => {
  it('SELECTABLE_MODELS omits every deprecated model', () => {
    expect(SELECTABLE_MODELS.every((m) => !m.deprecated)).toBe(true);
  });

  it('sarimax_reg is NOT selectable but is still resolvable', () => {
    expect(SELECTABLE_MODELS.find((m) => m.type === 'sarimax_reg')).toBeUndefined();

    // Still present in the full catalog for historical results / codegen.
    const def = getModelDefinition('sarimax_reg');
    expect(def).toBeDefined();
    expect(def!.deprecated).toBe(true);
    expect(def!.replacedBy).toBe('arima_reg');
  });

  it('SELECTABLE_MODEL_COUNT equals ALL minus deprecated count', () => {
    const deprecatedCount = ALL_MODELS.filter((m) => m.deprecated).length;
    expect(deprecatedCount).toBeGreaterThan(0); // sarimax_reg at minimum
    expect(SELECTABLE_MODEL_COUNT).toBe(TOTAL_MODEL_COUNT - deprecatedCount);
  });

  it('getSelectableModelsByCategory never returns a deprecated model', () => {
    const tsModels = getSelectableModelsByCategory('Time Series');
    expect(tsModels.length).toBeGreaterThan(0);
    expect(tsModels.find((m) => m.type === 'sarimax_reg')).toBeUndefined();
    // arima_reg (the replacement) remains selectable.
    expect(tsModels.find((m) => m.type === 'arima_reg')).toBeDefined();
  });
});
