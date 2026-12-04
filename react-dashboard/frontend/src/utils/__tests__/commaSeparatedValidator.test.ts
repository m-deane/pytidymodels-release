/**
 * L-P3-3 regression — the Lag/Lead values free-text input must flag
 * malformed comma-separated ints inline. Before this fix, entering
 * "1,3,abc" in the Recipe Pipeline step card was silently accepted and
 * propagated to Show-Code as a literal string, eventually crashing the
 * round-tripped snippet.
 */
import { describe, it, expect } from 'vitest';
import {
  validateCommaSeparatedInts,
  COMMA_SEPARATED_INT_PARAMS,
} from '../commaSeparatedValidator';

describe('L-P3-3: validateCommaSeparatedInts', () => {
  it('accepts a simple int list', () => {
    const r = validateCommaSeparatedInts('1,3,12');
    expect(r.valid).toBe(true);
    expect(r.parsed).toEqual([1, 3, 12]);
    expect(r.error).toBeUndefined();
  });

  it('accepts a single int', () => {
    const r = validateCommaSeparatedInts('7');
    expect(r.valid).toBe(true);
    expect(r.parsed).toEqual([7]);
  });

  it('tolerates whitespace around commas', () => {
    const r = validateCommaSeparatedInts('1, 7 ,14');
    expect(r.valid).toBe(true);
    expect(r.parsed).toEqual([1, 7, 14]);
  });

  it('accepts empty / null / undefined as "no value"', () => {
    for (const raw of ['', null, undefined, '   ']) {
      const r = validateCommaSeparatedInts(raw as string | null | undefined);
      expect(r.valid).toBe(true);
      expect(r.parsed).toEqual([]);
      expect(r.error).toBeUndefined();
    }
  });

  it('rejects "1,3,abc" (alphabetic segment) — the Phase 3 case', () => {
    const r = validateCommaSeparatedInts('1,3,abc', 'Lag Values');
    expect(r.valid).toBe(false);
    expect(r.error).toBeDefined();
    expect(r.error).toContain('Lag Values');
    expect(r.error).toContain('"1,3,abc"');
    expect(r.parsed).toBeUndefined();
  });

  it('rejects trailing comma', () => {
    const r = validateCommaSeparatedInts('1,3,');
    expect(r.valid).toBe(false);
  });

  it('rejects leading comma', () => {
    const r = validateCommaSeparatedInts(',1,3');
    expect(r.valid).toBe(false);
  });

  it('rejects double comma', () => {
    const r = validateCommaSeparatedInts('1,,3');
    expect(r.valid).toBe(false);
  });

  it('rejects negative numbers (library expects positive lag offsets)', () => {
    const r = validateCommaSeparatedInts('1,-3');
    expect(r.valid).toBe(false);
  });

  it('rejects floats', () => {
    const r = validateCommaSeparatedInts('1.5,3');
    expect(r.valid).toBe(false);
  });

  it('accepts zero (valid lag offset)', () => {
    const r = validateCommaSeparatedInts('0,1,7');
    expect(r.valid).toBe(true);
    expect(r.parsed).toEqual([0, 1, 7]);
  });

  it('uses a custom param label in the error message', () => {
    const r = validateCommaSeparatedInts('abc', 'Lead Values');
    expect(r.valid).toBe(false);
    expect(r.error).toContain('Lead Values');
  });

  it('accepts a raw number[] (curated presets / backend templates store lags this way) instead of crashing on .trim()', () => {
    const r = validateCommaSeparatedInts([1, 3, 12]);
    expect(r.valid).toBe(true);
    expect(r.parsed).toEqual([1, 3, 12]);
  });

  it('treats an empty array the same as "no value"', () => {
    const r = validateCommaSeparatedInts([]);
    expect(r.valid).toBe(true);
    expect(r.parsed).toEqual([]);
  });
});

describe('L-P3-3: COMMA_SEPARATED_INT_PARAMS', () => {
  it('includes lags and leads', () => {
    expect(COMMA_SEPARATED_INT_PARAMS.has('lags')).toBe(true);
    expect(COMMA_SEPARATED_INT_PARAMS.has('leads')).toBe(true);
  });

  it('excludes string-list params that aren\'t int lists', () => {
    // stats / statistics / functions are string lists, not int lists —
    // they shouldn't hit the int validator.
    expect(COMMA_SEPARATED_INT_PARAMS.has('stats')).toBe(false);
    expect(COMMA_SEPARATED_INT_PARAMS.has('statistics')).toBe(false);
    expect(COMMA_SEPARATED_INT_PARAMS.has('functions')).toBe(false);
  });
});
