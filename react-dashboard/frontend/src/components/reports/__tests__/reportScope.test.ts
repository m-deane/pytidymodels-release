/**
 * Which fits a report tile describes (reportScope.ts).
 */
import { describe, expect, it } from 'vitest';
import {
  cutNote,
  fitLabel,
  fitNote,
  groupLabel,
  modelIdsIn,
  modelLabeller,
  resolveScope,
  rowsInScopeGroup,
} from '../reportScope';

const row = (model_id: string, group?: string | null) => ({ model_id, model: model_id, group });

describe('resolveScope', () => {
  it('treats "global", "-", blank and missing groups as an ungrouped run', () => {
    const scope = resolveScope(
      [row('m1', 'global'), row('m1', undefined)],
      [row('m1', '-'), row('m1', ''), row('m1', null)],
      ['global'],
    );
    expect(scope).toEqual({ grouped: false, groups: [], group: null, groupNote: null });
  });

  it('names the only group of a grouped run', () => {
    const scope = resolveScope([row('m1', 'Denmark')], [row('m1', 'Denmark')], ['Algeria', 'Denmark', 'Italy']);
    expect(scope.grouped).toBe(true);
    expect(scope.groups).toEqual(['Denmark']);
    expect(scope.group).toBe('Denmark');
    expect(scope.groupNote).toBe('Denmark');
  });

  it('takes the first group in the selector order and says how many there are', () => {
    const scope = resolveScope(
      [row('m1', 'Italy'), row('m1', 'Denmark'), row('m1', 'Algeria')],
      [],
      ['Algeria', 'Denmark', 'Italy'],
    );
    expect(scope.groups).toEqual(['Algeria', 'Denmark', 'Italy']);
    expect(scope.group).toBe('Algeria');
    expect(scope.groupNote).toBe('Algeria · 1 of 3 groups');
  });

  it('keeps groups the selector does not list, after the listed ones', () => {
    const scope = resolveScope([row('m1', 'Zed'), row('m1', 'B')], [row('m1', 'A')], ['B']);
    expect(scope.groups).toEqual(['B', 'Zed', 'A']);
  });
});

describe('rowsInScopeGroup', () => {
  const rows = [row('m1', 'A'), row('m2', 'A'), row('m1', 'B'), row('m3', undefined)];

  it('returns every row on an ungrouped run', () => {
    const scope = resolveScope([], [], []);
    expect(rowsInScopeGroup(rows, scope)).toBe(rows);
  });

  it("returns the scope group's own rows", () => {
    const scope = resolveScope(rows, [], ['A', 'B']);
    expect(rowsInScopeGroup(rows, scope).map((r) => r.model_id)).toEqual(['m1', 'm2']);
  });

  it('falls back to pooled rows when the group has none of its own', () => {
    const pooled = [row('m1', undefined), row('m2', 'global')];
    const scope = resolveScope([], [row('m1', 'A')], ['A']);
    expect(rowsInScopeGroup(pooled, scope).map((r) => r.model_id)).toEqual(['m1', 'm2']);
  });
});

describe('labels and notes', () => {
  it('uses the model name while it belongs to one id', () => {
    const label = modelLabeller([
      { model_id: 'rec_a | linear_reg', model: 'linear_reg' },
      { model_id: 'rec_a | decision_tree', model: 'decision_tree' },
    ]);
    expect(label('rec_a | linear_reg')).toBe('linear_reg');
    expect(label('rec_a | decision_tree')).toBe('decision_tree');
    expect(label('unknown')).toBe('unknown');
  });

  it('falls back to the id when two ids share a name', () => {
    const label = modelLabeller([
      { model_id: 'rec_a | linear_reg', model: 'linear_reg' },
      { model_id: 'rec_b | linear_reg', model: 'linear_reg' },
      { model_id: 'rec_a | decision_tree', model: 'decision_tree' },
    ]);
    expect(label('rec_a | linear_reg')).toBe('rec_a | linear_reg');
    expect(label('rec_b | linear_reg')).toBe('rec_b | linear_reg');
    expect(label('rec_a | decision_tree')).toBe('decision_tree');
  });

  it('lists model ids once, in row order', () => {
    const rows = [row('m2'), row('m1'), row('m2')];
    expect(modelIdsIn(rows)).toEqual(['m2', 'm1']);
    expect(modelIdsIn([])).toEqual([]);
  });

  it('joins the model and group parts of a fit note', () => {
    const scope = resolveScope([row('m1', 'A'), row('m1', 'B')], [], ['A', 'B']);
    expect(fitNote(scope, 'linear_reg', 2)).toBe('linear_reg · 1 of 2 models · A · 1 of 2 groups');
    expect(fitNote(scope, 'linear_reg', 1)).toBe('linear_reg · A · 1 of 2 groups');
    expect(fitNote(resolveScope([], [], []), 'linear_reg', 1)).toBe('linear_reg');
    expect(fitNote(resolveScope([], [], []), null, 0)).toBeNull();
  });

  it('names a group, or the pooled fit, on a fit label', () => {
    expect(fitLabel('linear_reg', 'Algeria', true)).toBe('linear_reg · Algeria');
    expect(fitLabel('linear_reg', 'Algeria', false)).toBe('linear_reg');
    expect(fitLabel('linear_reg', 'global', true)).toBe('linear_reg · pooled · all groups');
    expect(groupLabel(undefined)).toBe('pooled · all groups');
    expect(groupLabel('Italy')).toBe('Italy');
  });

  it('states a cut and stays silent without one', () => {
    expect(cutNote(200, 640, 'fits')).toBe('Showing first 200 of 640 fits');
    expect(cutNote(27, 27, 'rows')).toBeNull();
  });
});
