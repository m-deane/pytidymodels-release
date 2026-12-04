/**
 * The Grouping Column select keeps every column it offered, puts the likely
 * series keys first and says why the others are unlikely.
 */
import { describe, expect, it } from 'vitest';
import { buildGroupColumnOptions, unlikelyGroupReason } from '../groupColumnOptions';

const col = (name: string, dtype: string, uniqueCount: number) => ({ name, dtype, uniqueCount });

describe('buildGroupColumnOptions', () => {
  it('marks every column of a 40-row float file as unlikely, and hides none', () => {
    // tabular_nodate.csv: x1, x2 and y are floats with a different value per row.
    const options = buildGroupColumnOptions(
      [col('x1', 'float64', 40), col('x2', 'float64', 40), col('y', 'float64', 40)],
      { outcomeColumn: 'y', rowCount: 40 },
    );
    expect(options.map((o) => o.value)).toEqual(['x1', 'x2', 'y']);
    expect(options.map((o) => o.label)).toEqual([
      'x1 (40 groups) · unlikely: a different value on every row',
      'x2 (40 groups) · unlikely: a different value on every row',
      'y (40 groups) · unlikely: the target',
    ]);
  });

  it('ranks a real group column ahead of the date, as-of, target and price columns', () => {
    // vintage_sales.csv with a store key added in the middle of the file.
    const options = buildGroupColumnOptions(
      [
        col('date', 'datetime64[ns]', 2),
        col('as_of_date', 'datetime64[ns]', 4),
        col('sales', 'float64', 4),
        col('store', 'object', 3),
        col('price', 'float64', 2),
        col('tier', 'int64', 2),
      ],
      { outcomeColumn: 'sales', dateColumn: 'date', vintageColumn: 'as_of_date', rowCount: 8 },
    );
    expect(options.map((o) => o.value)).toEqual([
      'store',
      'tier',
      'date',
      'as_of_date',
      'sales',
      'price',
    ]);
    expect(options.slice(0, 2).map((o) => o.label)).toEqual(['store (3 groups)', 'tier (2 groups)']);
    expect(options.slice(2).map((o) => o.unlikelyReason)).toEqual([
      'the date column',
      'the as-of column',
      'the target',
      'continuous values',
    ]);
  });

  it('leaves a plain group column unmarked', () => {
    // refinery_margins.csv: country is the only candidate.
    const options = buildGroupColumnOptions(
      [col('date', 'datetime64[ns]', 192), col('country', 'object', 10), col('margin', 'float64', 1900)],
      { outcomeColumn: 'margin', dateColumn: 'date', rowCount: 1920 },
    );
    expect(options).toEqual([{ value: 'country', label: 'country (10 groups)' }]);
  });

  it('keeps the candidate rule: text columns, or 2 to 50 distinct values', () => {
    const options = buildGroupColumnOptions(
      [col('constant', 'int64', 1), col('id', 'int64', 500), col('name', 'object', 500)],
      { rowCount: 1000 },
    );
    expect(options.map((o) => o.value)).toEqual(['name']);
  });
});

describe('unlikelyGroupReason', () => {
  it('flags a date-typed column even when no date role is assigned', () => {
    expect(unlikelyGroupReason(col('when', 'datetime64[ns]', 12))).toBe('a date');
  });

  it('does not flag an integer or text key', () => {
    expect(unlikelyGroupReason(col('store_id', 'int64', 12), { rowCount: 500 })).toBeNull();
    expect(unlikelyGroupReason(col('country', 'object', 10), { rowCount: 500 })).toBeNull();
  });
});
