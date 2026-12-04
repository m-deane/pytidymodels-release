import { describe, expect, it } from 'vitest';
import {
  appendAsOfParams,
  asOfBody,
  mixedAsOfWarning,
  observationDateColumn,
  previewPath,
  suggestVintageColumn,
  vintageBounds,
} from '../asOf';

describe('observationDateColumn', () => {
  const columnInfo = [
    { name: 'as_of_date', dtype: 'datetime64[ns]' },
    { name: 'date', dtype: 'datetime64[ns]' },
    { name: 'sales', dtype: 'float64' },
  ];

  it('is the first datetime column that is not the vintage column', () => {
    expect(observationDateColumn(columnInfo, undefined, 'as_of_date')).toBe('date');
    expect(observationDateColumn(columnInfo, undefined, 'date')).toBe('as_of_date');
    // No vintage column: the first datetime column, as before.
    expect(observationDateColumn(columnInfo, undefined, null)).toBe('as_of_date');
  });

  it('falls back to a column with a parsed date range', () => {
    const textDates = [
      { name: 'as_of_date', dtype: 'datetime64[ns]' },
      { name: 'period', dtype: 'object' },
    ];
    const ranges = {
      as_of_date: { minDate: '2024-01-01', maxDate: '2024-08-01' },
      period: { minDate: '2023-01-01', maxDate: '2023-12-01' },
    };
    expect(observationDateColumn(textDates, ranges, 'as_of_date')).toBe('period');
  });

  it('is null when no other column is a date', () => {
    const onlyVintage = [
      { name: 'as_of_date', dtype: 'datetime64[ns]' },
      { name: 'sales', dtype: 'float64' },
    ];
    expect(observationDateColumn(onlyVintage, { as_of_date: {} }, 'as_of_date')).toBeNull();
    expect(observationDateColumn(null, null, 'as_of_date')).toBeNull();
  });
});

describe('as-of helpers', () => {
  it('suggests as_of_date, realtime_start, and vintage', () => {
    expect(suggestVintageColumn(['date', 'sales', 'as_of_date'])).toBe('as_of_date');
    expect(suggestVintageColumn(['realtime_start', 'value'])).toBe('realtime_start');
    expect(suggestVintageColumn(['price', 'vintage'])).toBe('vintage');
    expect(suggestVintageColumn(['date', 'sales'])).toBeNull();
  });

  it('omits the request body until both a column and a date are set', () => {
    expect(asOfBody(null, 'date', null)).toBeUndefined();
    expect(
      asOfBody({ vintageColumn: 'as_of_date', asOfDate: null, selection: 'latest' }, 'date', null),
    ).toBeUndefined();
    expect(
      asOfBody(
        { vintageColumn: 'as_of_date', asOfDate: '2024-06-30', selection: 'latest' },
        'date',
        'region',
      ),
    ).toEqual({
      as_of: {
        vintage_column: 'as_of_date',
        as_of_date: '2024-06-30',
        selection: 'latest',
      },
      date_column: 'date',
      group_column: 'region',
    });
  });

  it('adds the snapshot to a preview path only when it is active', () => {
    expect(previewPath('file-1', 500, {})).toBe('/data/preview/file-1?rows=500');
    const params = new URLSearchParams({ rows: '20' });
    appendAsOfParams(
      params,
      { vintageColumn: 'as_of_date', asOfDate: '2024-06-30', selection: 'exact' },
      'date',
      null,
    );
    expect(params.get('as_of_date')).toBe('2024-06-30');
    expect(params.get('as_of_selection')).toBe('exact');
    expect(params.get('vintage_column')).toBe('as_of_date');
  });

  it('warns only when compared runs used different dates', () => {
    expect(mixedAsOfWarning(['2024-06-30', '2024-06-30'])).toBeNull();
    expect(mixedAsOfWarning(['2024-06-30', null])).toBeNull();
    expect(mixedAsOfWarning(['2024-06-30', '2024-09-30'])).toBe(
      'Compared runs used different as-of snapshots.',
    );
  });

  it('bounds the date picker to vintages present', () => {
    expect(vintageBounds(['2024-03-01T00:00:00', '2024-01-01', 'not-a-date'])).toEqual({
      min: '2024-01-01',
      max: '2024-03-01',
    });
  });
});
