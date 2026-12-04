/**
 * Variable shortlist — screening names → Formula Grid slot hydration.
 */
import { describe, it, expect } from 'vitest';
import {
  selectableCoefficientVariables,
  isInterceptTerm,
  hydrateSlotsFromShortlist,
  MAX_FORMULA_GRID_SLOTS,
  sanitizeShortlistVariables,
  formatShortlistLabel,
  groupShortlistFamilies,
  diffShortlistVariables,
  mergeCoefficientSelection,
  assessShortlistCompatibility,
  collectShortlistCandidates,
  provenanceFromShortlist,
  stampFromRecipes,
} from '../variableShortlist';

let idSeq = 0;
function idFactory(): string {
  idSeq += 1;
  return `id-${idSeq}`;
}

describe('selectableCoefficientVariables', () => {
  it('drops Intercept, (Intercept), const, blanks, and exact-zero terms', () => {
    const names = selectableCoefficientVariables([
      { variable: 'Intercept', coefficient: 1.2 },
      { variable: '(Intercept)', coefficient: 0.4 },
      { variable: 'const', coefficient: 0.1 },
      { term: 'promo', coefficient: 0.5 },
      { variable: 'price', coefficient: 0 },
      { variable: 'lag_sales', estimate: 0.8 },
      { variable: '  ', coefficient: 1 },
      { variable: 'promo', coefficient: 0.9 },
    ]);
    expect(names).toEqual(['promo', 'lag_sales']);
  });

  it('keeps near-zero coefficients (only exact 0 is dropped)', () => {
    expect(
      selectableCoefficientVariables([{ variable: 'x', coefficient: 1e-12 }]),
    ).toEqual(['x']);
  });
});

describe('isInterceptTerm', () => {
  it('matches common intercept spellings case-insensitively', () => {
    expect(isInterceptTerm('Intercept')).toBe(true);
    expect(isInterceptTerm('(Intercept)')).toBe(true);
    expect(isInterceptTerm('CONSTANT')).toBe(true);
    expect(isInterceptTerm('promo')).toBe(false);
  });
});

describe('hydrateSlotsFromShortlist', () => {
  it('all-together: one slot, one group, every variable, one formula', () => {
    idSeq = 0;
    const h = hydrateSlotsFromShortlist(['a', 'b', 'c'], 'all-together', idFactory);
    expect(h.alwaysOn).toEqual([]);
    expect(h.slots).toHaveLength(1);
    expect(h.slots[0].groups).toHaveLength(1);
    expect(h.slots[0].groups[0].variables).toEqual(['a', 'b', 'c']);
    expect(h.slots[0].includeNone).toBe(false);
    expect(h.formulaCount).toBe(1);
  });

  it('optional-slots: one include/omit slot per variable (2^n)', () => {
    idSeq = 0;
    const h = hydrateSlotsFromShortlist(['a', 'b', 'c'], 'optional-slots', idFactory);
    expect(h.slots).toHaveLength(3);
    expect(h.slots.every((s) => s.includeNone)).toBe(true);
    expect(h.slots.map((s) => s.groups[0].variables[0])).toEqual(['a', 'b', 'c']);
    expect(h.formulaCount).toBe(8);
    expect(h.alwaysOn).toEqual([]);
  });

  it('optional-slots overflow past 6 slots pins extras as always-on', () => {
    idSeq = 0;
    const vars = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
    const h = hydrateSlotsFromShortlist(vars, 'optional-slots', idFactory);
    expect(h.slots).toHaveLength(MAX_FORMULA_GRID_SLOTS);
    expect(h.alwaysOn).toEqual(['g', 'h']);
    expect(h.formulaCount).toBe(64);
    expect(h.note).toMatch(/extra/);
  });

  it('alternatives: one slot, each variable as its own group (n formulas)', () => {
    idSeq = 0;
    const h = hydrateSlotsFromShortlist(['a', 'b', 'c'], 'alternatives', idFactory);
    expect(h.slots).toHaveLength(1);
    expect(h.slots[0].groups.map((g) => g.variables)).toEqual([['a'], ['b'], ['c']]);
    expect(h.slots[0].includeNone).toBe(false);
    expect(h.formulaCount).toBe(3);
  });

  it('strips intercept names from the shortlist before hydrating', () => {
    idSeq = 0;
    const h = hydrateSlotsFromShortlist(['Intercept', 'x1'], 'all-together', idFactory);
    expect(h.slots[0].groups[0].variables).toEqual(['x1']);
  });
});

describe('sanitize / format / group / diff', () => {
  it('sanitizeShortlistVariables drops intercept, blanks, and duplicates', () => {
    expect(sanitizeShortlistVariables([' promo ', 'Intercept', 'promo', '', 'price'])).toEqual([
      'promo',
      'price',
    ]);
  });

  it('formatShortlistLabel includes version, stage, and count', () => {
    expect(
      formatShortlistLabel({
        name: 'Linear screen',
        version: 3,
        stage: 'after VIF',
        variables: ['a', 'b'],
      }),
    ).toBe('Linear screen · v3 · after VIF (2 vars)');
  });

  it('groupShortlistFamilies sorts versions descending and families by recency', () => {
    const families = groupShortlistFamilies([
      {
        id: 'a1',
        familyId: 'fam-a',
        name: 'A',
        version: 1,
        savedAt: '2026-01-01T00:00:00.000Z',
        outcome: 'y',
        variables: ['x'],
      },
      {
        id: 'a2',
        familyId: 'fam-a',
        name: 'A',
        version: 2,
        stage: 'vif',
        savedAt: '2026-01-02T00:00:00.000Z',
        outcome: 'y',
        variables: ['x', 'z'],
      },
      {
        id: 'b1',
        familyId: 'fam-b',
        name: 'B',
        version: 1,
        savedAt: '2026-02-01T00:00:00.000Z',
        outcome: 'y',
        variables: ['q'],
      },
    ]);
    expect(families.map((f) => f.familyId)).toEqual(['fam-b', 'fam-a']);
    expect(families[1].versions.map((v) => v.version)).toEqual([2, 1]);
    expect(families[1].latest.id).toBe('a2');
  });

  it('diffShortlistVariables reports added and removed', () => {
    expect(diffShortlistVariables(['a', 'b', 'c'], ['b', 'd'])).toEqual({
      added: ['d'],
      removed: ['a', 'c'],
    });
  });
});

describe('mergeCoefficientSelection', () => {
  it('keeps overlapping names when the table changes', () => {
    expect(mergeCoefficientSelection(['promo', 'noise'], ['promo', 'price'])).toEqual(['promo']);
  });

  it('falls back to all selectable names when nothing overlaps', () => {
    expect(mergeCoefficientSelection(['gone'], ['a', 'b'])).toEqual(['a', 'b']);
  });
});

describe('assessShortlistCompatibility', () => {
  it('flags outcome mismatch and unknown names against known columns', () => {
    const result = assessShortlistCompatibility(
      { outcome: 'sales', variables: ['promo', 'lag_1'], source: { fileId: 'old' } },
      { outcome: 'demand', knownColumns: ['promo', 'price'], fileId: 'new' },
    );
    expect(result.outcomeMismatch).toBe(true);
    expect(result.fileMismatch).toBe(true);
    expect(result.unknownVariables).toEqual(['lag_1']);
  });

  it('does not flag unknown names when no columns are known yet', () => {
    const result = assessShortlistCompatibility(
      { outcome: 'sales', variables: ['lag_1'] },
      { outcome: 'sales', knownColumns: [] },
    );
    expect(result.outcomeMismatch).toBe(false);
    expect(result.unknownVariables).toEqual([]);
  });
});

describe('collectShortlistCandidates', () => {
  it('keeps file/role predictors and lists bake-created names separately', () => {
    const result = collectShortlistCandidates({
      fileColumns: [
        { name: 'sales', dtype: 'float64' },
        { name: 'promo', dtype: 'float64' },
        { name: 'date', dtype: 'datetime64[ns]' },
      ],
      rolePredictors: ['promo'],
      outcome: 'sales',
      dateColumn: 'date',
      bakeNewColumns: ['sales_lag_1', 'promo'],
    });
    expect(result.available).toEqual(['promo']);
    expect(result.recipeCreated).toEqual(['sales_lag_1']);
  });
});

describe('provenance / stamp', () => {
  it('provenanceFromShortlist fills familyId and version defaults', () => {
    expect(provenanceFromShortlist({ id: 's1', name: 'Screen' })).toEqual({
      id: 's1',
      familyId: 's1',
      version: 1,
      name: 'Screen',
      stage: undefined,
    });
  });

  it('stampFromRecipes reads the first recipe with sourceShortlist', () => {
    expect(
      stampFromRecipes([
        { sourceShortlist: { id: 's1', name: 'Screen', version: 2, stage: 'after VIF' } },
      ]),
    ).toEqual({ shortlistId: 's1', shortlistLabel: 'Screen · v2 · after VIF' });
    expect(stampFromRecipes([{}])).toEqual({});
  });
});
