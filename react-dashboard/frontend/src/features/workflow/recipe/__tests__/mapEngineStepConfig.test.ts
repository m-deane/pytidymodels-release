/**
 * mapEngineStepConfig — unit tests for the engine→library param/column mapping
 * that powers the "Recommend steps" one-click add.
 *
 * Covers each KNOWN mismatch in CLAUDE.md's API conventions:
 *   • step_rolling  statistics(array) → stats(comma-joined string)  [KEY + VALUE]
 *   • step_lag      lags(array)       → lags(comma-joined string)   [VALUE]
 *   • step_lead     leads(array)      → leads(comma-joined string)  [VALUE]
 *   • step_expanding/step_ewm statistics(array) → statistics(string)[VALUE]
 *   • step_filter_missing threshold(fraction 0.2) → 20 (percentage) [UNIT ×100]
 *   • step_poly     degree(number)    → degree(number)              [MATCH]
 *   • step_corr     threshold(number) → threshold(number)           [MATCH]
 * Plus: unknown keys are DROPPED, columns are parsed to a string[] (or selector
 * token passed through), and a rec with no params/columns yields `undefined`.
 */
import { describe, it, expect } from 'vitest';
import { mapEngineStepConfig } from '../mapEngineStepConfig';
import type { RecipeRecommendation } from '../../../../api/recipes';

function rec(partial: Partial<RecipeRecommendation> & { step: string }): RecipeRecommendation {
  return { reason: '', params: null, columns: null, ...partial };
}

describe('mapEngineStepConfig — param key map', () => {
  it('step_rolling: renames statistics→stats and joins the array', () => {
    const out = mapEngineStepConfig(
      rec({ step: 'step_rolling', params: { statistics: ['mean', 'std'], window: 7 } }),
    );
    expect(out?.params).toEqual({ stats: 'mean,std', window: 7 });
    // The engine key must NOT leak through unrenamed.
    expect(out?.params).not.toHaveProperty('statistics');
  });

  it('step_lag: joins lags array to a comma-joined string (key unchanged)', () => {
    const out = mapEngineStepConfig(rec({ step: 'step_lag', params: { lags: [1, 7, 14] } }));
    expect(out?.params).toEqual({ lags: '1,7,14' });
  });

  it('step_lead: joins leads array to a comma-joined string (key unchanged)', () => {
    const out = mapEngineStepConfig(rec({ step: 'step_lead', params: { leads: [1, 7] } }));
    expect(out?.params).toEqual({ leads: '1,7' });
  });

  it('step_expanding: joins the statistics array (same key, value shape changes)', () => {
    const out = mapEngineStepConfig(
      rec({ step: 'step_expanding', params: { statistics: ['mean', 'std'] } }),
    );
    expect(out?.params).toEqual({ statistics: 'mean,std' });
  });

  it('step_ewm: joins the statistics array (same key)', () => {
    const out = mapEngineStepConfig(
      rec({ step: 'step_ewm', params: { statistics: ['mean', 'var'] } }),
    );
    expect(out?.params).toEqual({ statistics: 'mean,var' });
  });

  it('step_filter_missing: converts the threshold fraction (0.2) to a percentage (20)', () => {
    const out = mapEngineStepConfig(rec({ step: 'step_filter_missing', params: { threshold: 0.2 } }));
    expect(out?.params).toEqual({ threshold: 20 });
  });

  it('step_filter_missing: leaves an already-percentage threshold (>1) untouched', () => {
    const out = mapEngineStepConfig(rec({ step: 'step_filter_missing', params: { threshold: 50 } }));
    expect(out?.params).toEqual({ threshold: 50 });
  });

  it('step_poly: passes degree through unchanged (key + value match)', () => {
    const out = mapEngineStepConfig(rec({ step: 'step_poly', params: { degree: 3 } }));
    expect(out?.params).toEqual({ degree: 3 });
  });

  it('step_corr: passes the threshold through unchanged (key + value match)', () => {
    const out = mapEngineStepConfig(rec({ step: 'step_corr', params: { threshold: 0.85 } }));
    expect(out?.params).toEqual({ threshold: 0.85 });
  });
});

describe('mapEngineStepConfig — unknown / empty handling', () => {
  it('drops engine params the catalog does not declare for the step', () => {
    const out = mapEngineStepConfig(
      rec({ step: 'step_lag', params: { lags: [1, 7], bogus_key: 'nope', other: 42 } }),
    );
    expect(out?.params).toEqual({ lags: '1,7' });
    expect(out?.params).not.toHaveProperty('bogus_key');
    expect(out?.params).not.toHaveProperty('other');
  });

  it('drops null/undefined param values even when the key is known', () => {
    const out = mapEngineStepConfig(
      rec({ step: 'step_rolling', params: { statistics: ['mean'], window: null } }),
    );
    expect(out?.params).toEqual({ stats: 'mean' });
    expect(out?.params).not.toHaveProperty('window');
  });

  it('returns undefined params when an unknown step type is recommended', () => {
    const out = mapEngineStepConfig(
      rec({ step: 'step_does_not_exist', params: { foo: 'bar' } }),
    );
    // No catalog def ⇒ no usable params; with no columns the whole result is undefined.
    expect(out).toBeUndefined();
  });

  it('returns undefined when the rec carries neither params nor columns', () => {
    expect(mapEngineStepConfig(rec({ step: 'step_normalize' }))).toBeUndefined();
    expect(
      mapEngineStepConfig(rec({ step: 'step_normalize', params: {}, columns: null })),
    ).toBeUndefined();
  });
});

describe('mapEngineStepConfig — columns mapping', () => {
  it('parses a comma-joined real-column string into a string[] (tolerates spaces)', () => {
    const out = mapEngineStepConfig(rec({ step: 'step_date', columns: 'order_date, ship_date' }));
    expect(out?.columns).toEqual(['order_date', 'ship_date']);
  });

  it('parses a comma-joined string with no spaces', () => {
    const out = mapEngineStepConfig(rec({ step: 'step_lag', columns: 'sales,qty', params: { lags: [1] } }));
    expect(out?.columns).toEqual(['sales', 'qty']);
    expect(out?.params).toEqual({ lags: '1' });
  });

  it('passes a known selector token through verbatim (never split)', () => {
    const out = mapEngineStepConfig(rec({ step: 'step_lag', columns: 'all_numeric', params: { lags: [1, 7] } }));
    expect(out?.columns).toBe('all_numeric');
  });

  it('leaves columns undefined when the rec.columns is null or empty', () => {
    expect(mapEngineStepConfig(rec({ step: 'step_lag', columns: null, params: { lags: [1] } }))?.columns).toBeUndefined();
    expect(mapEngineStepConfig(rec({ step: 'step_lag', columns: '   ', params: { lags: [1] } }))?.columns).toBeUndefined();
  });
});
