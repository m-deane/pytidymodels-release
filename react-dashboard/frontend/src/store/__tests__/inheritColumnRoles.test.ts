import { describe, expect, it } from 'vitest';
import {
  formatSavedRoles,
  inheritColumnRoles,
  type ColumnRoleEntry,
} from '../columnRoles';

const parent: ColumnRoleEntry[] = [
  { column: 'date', role: 'date' },
  { column: 'region', role: 'group' },
  { column: 'sales', role: 'outcome' },
  { column: 'price', role: 'predictor' },
  { column: 'promo', role: 'predictor' },
];

describe('inheritColumnRoles', () => {
  it('keeps outcome, date, group, and surviving predictors and drops the removed column', () => {
    const child = inheritColumnRoles(parent, ['date', 'region', 'sales', 'price']);
    expect(child).toEqual([
      { column: 'date', role: 'date' },
      { column: 'region', role: 'group' },
      { column: 'sales', role: 'outcome' },
      { column: 'price', role: 'predictor' },
    ]);
    expect(child?.map((entry) => entry.column)).not.toContain('promo');
  });

  it('turns a surviving column that had no role into a predictor', () => {
    const roles = parent.filter((entry) => entry.column !== 'price');
    const child = inheritColumnRoles(roles, ['date', 'region', 'sales', 'price']);
    expect(child?.find((entry) => entry.column === 'price')).toEqual({
      column: 'price',
      role: 'predictor',
    });
  });

  it('does not keep a column marked exclude', () => {
    const roles: ColumnRoleEntry[] = [
      ...parent.filter((entry) => entry.column !== 'promo'),
      { column: 'promo', role: 'exclude' },
    ];
    const child = inheritColumnRoles(roles, ['date', 'region', 'sales', 'price']);
    expect(child?.some((entry) => entry.column === 'promo')).toBe(false);
  });

  it('returns null when the parent has no roles so the caller can auto-detect', () => {
    expect(inheritColumnRoles([], ['date', 'sales'])).toBeNull();
  });
});

describe('formatSavedRoles', () => {
  it('renders role=column pairs for the sidebar', () => {
    expect(
      formatSavedRoles([
        { column: 'sales', role: 'outcome' },
        { column: 'date', role: 'date' },
      ]),
    ).toBe('outcome=sales · date=date');
  });
});
