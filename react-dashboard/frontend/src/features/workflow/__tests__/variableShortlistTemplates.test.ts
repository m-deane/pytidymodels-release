/**
 * Variable-shortlist templates — store round-trip + persistence.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import {
  saveVariableShortlist,
  saveNextShortlistVersion,
  getSavedVariableShortlists,
  getVariableShortlistById,
  deleteVariableShortlist,
  deleteVariableShortlistFamily,
  updateVariableShortlist,
  saveRecipeTemplate,
  getSavedRecipeTemplates,
  readUnifiedTemplates,
  TEMPLATES_KEY,
} from '../templateStore';

describe('variable-shortlist templates', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it('saves and lists a shortlist, tagged type: variable-shortlist', () => {
    const saved = saveVariableShortlist('Screened', 'sales', ['promo', 'price'], {
      modelName: 'linear_reg',
      modelId: 'm1',
    });

    expect(saved.id).toMatch(/^shortlist-/);
    expect(saved.variables).toEqual(['promo', 'price']);
    expect(saved.outcome).toBe('sales');
    expect(saved.source?.modelName).toBe('linear_reg');

    const listed = getSavedVariableShortlists();
    expect(listed).toHaveLength(1);
    expect(listed[0].name).toBe('Screened');

    const raw = JSON.parse(localStorage.getItem(TEMPLATES_KEY) as string);
    expect(
      raw.some(
        (t: { type: string; name: string }) =>
          t.type === 'variable-shortlist' && t.name === 'Screened',
      ),
    ).toBe(true);
  });

  it('copies the variables array on save (source mutation does not leak in)', () => {
    const vars = ['a', 'b'];
    saveVariableShortlist('Immutable', 'y', vars);
    vars.push('c');
    expect(getSavedVariableShortlists()[0].variables).toEqual(['a', 'b']);
  });

  it('overwrite-on-existingId keeps the id', () => {
    const first = saveVariableShortlist('V1', 'y', ['a']);
    const second = saveVariableShortlist('V2', 'y', ['a', 'b'], undefined, first.id);
    expect(second.id).toBe(first.id);
    expect(getSavedVariableShortlists()).toHaveLength(1);
    expect(getSavedVariableShortlists()[0].variables).toEqual(['a', 'b']);
  });

  it('getVariableShortlistById returns null for a missing id', () => {
    expect(getVariableShortlistById('nope')).toBeNull();
  });

  it('rename + delete are durable', () => {
    const saved = saveVariableShortlist('Old', 'y', ['a']);
    expect(updateVariableShortlist(saved.id, { name: 'New' })).toBe(true);
    expect(getVariableShortlistById(saved.id)?.name).toBe('New');

    deleteVariableShortlist(saved.id);
    expect(getSavedVariableShortlists()).toHaveLength(0);
    expect(readUnifiedTemplates().some((t) => t.id === saved.id)).toBe(false);
  });

  it('coexists with recipe templates without disturbing them', () => {
    saveRecipeTemplate('A Recipe', { id: 'r', name: 'r', formula: 'y ~ x', steps: [] });
    saveVariableShortlist('A Shortlist', 'y', ['x']);

    expect(getSavedRecipeTemplates().map((r) => r.name)).toEqual(['A Recipe']);
    expect(getSavedVariableShortlists().map((s) => s.name)).toEqual(['A Shortlist']);
  });

  it('new shortlists start a family at version 1', () => {
    const saved = saveVariableShortlist('Screen', 'y', ['a', 'b']);
    expect(saved.familyId).toBe(saved.id);
    expect(saved.version).toBe(1);
    expect(saved.parentId).toBeUndefined();
  });

  it('saveNextShortlistVersion keeps familyId and increments version', () => {
    const v1 = saveVariableShortlist('Screen', 'y', ['a', 'b', 'c'], undefined, undefined, {
      stage: 'initial',
    });
    const v2 = saveNextShortlistVersion(v1.id, {
      variables: ['a', 'b'],
      stage: 'after VIF',
      notes: 'dropped c',
    });
    expect(v2).not.toBeNull();
    expect(v2!.familyId).toBe(v1.familyId);
    expect(v2!.version).toBe(2);
    expect(v2!.parentId).toBe(v1.id);
    expect(v2!.variables).toEqual(['a', 'b']);
    expect(v2!.stage).toBe('after VIF');
    expect(getSavedVariableShortlists()).toHaveLength(2);
    expect(getVariableShortlistById(v1.id)?.variables).toEqual(['a', 'b', 'c']);
  });

  it('overwrite keeps familyId and version (does not fork)', () => {
    const v1 = saveVariableShortlist('Screen', 'y', ['a']);
    const v2 = saveNextShortlistVersion(v1.id, { variables: ['a', 'b'], stage: 'round 2' });
    const overwritten = saveVariableShortlist('Screen', 'y', ['a', 'b', 'z'], undefined, v2!.id, {
      stage: 'round 2 edited',
    });
    expect(overwritten.id).toBe(v2!.id);
    expect(overwritten.familyId).toBe(v1.familyId);
    expect(overwritten.version).toBe(2);
    expect(getSavedVariableShortlists()).toHaveLength(2);
  });

  it('normalises legacy shortlists missing familyId/version', () => {
    localStorage.setItem(
      TEMPLATES_KEY,
      JSON.stringify([
        {
          type: 'variable-shortlist',
          id: 'shortlist-legacy',
          name: 'Legacy',
          savedAt: '2026-01-01T00:00:00.000Z',
          outcome: 'y',
          variables: ['x'],
        },
      ]),
    );
    const listed = getSavedVariableShortlists();
    expect(listed).toHaveLength(1);
    expect(listed[0].familyId).toBe('shortlist-legacy');
    expect(listed[0].version).toBe(1);
  });

  it('deleteVariableShortlistFamily removes every version in the lineage', () => {
    const v1 = saveVariableShortlist('Screen', 'y', ['a']);
    saveNextShortlistVersion(v1.id, { variables: ['a', 'b'] });
    deleteVariableShortlistFamily(v1.familyId);
    expect(getSavedVariableShortlists()).toHaveLength(0);
  });
});
