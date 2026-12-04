import { afterEach, describe, expect, it } from 'vitest';
import { cellDateParts, cellDay, cellNumber, cellTimestamp, minMax, withoutMissingCells } from '../cellValues';

describe('cellNumber', () => {
  it('reads a missing, blank or non-numeric cell as NaN, never as 0', () => {
    for (const missing of [null, undefined, '', ' ', 'abc', Infinity, -Infinity, NaN, {}, []]) {
      expect(cellNumber(missing), String(missing)).toBeNaN();
    }
  });

  it('keeps real numbers, including zero', () => {
    expect(cellNumber(0)).toBe(0);
    expect(cellNumber('0')).toBe(0);
    expect(cellNumber('12.5')).toBe(12.5);
    expect(cellNumber(' -3 ')).toBe(-3);
    expect(cellNumber(7)).toBe(7);
  });
});

describe('withoutMissingCells', () => {
  it('drops the key of a null cell and of a blank numeric cell', () => {
    const rows = [{ date: '2023-01-01', a: null, b: '', c: 'x', label: '' }];
    const [row] = withoutMissingCells(rows, ['a', 'b']);
    expect(row).toEqual({ date: '2023-01-01', c: 'x', label: '' });
    expect('a' in row).toBe(false);
    expect('b' in row).toBe(false);
    // The input row is not changed.
    expect(rows[0]).toEqual({ date: '2023-01-01', a: null, b: '', c: 'x', label: '' });
  });

  it('drops a non-numeric cell in a numeric column', () => {
    expect(withoutMissingCells([{ a: 'n/a', b: 1 }], ['a', 'b'])).toEqual([{ b: 1 }]);
  });

  it('returns a complete row as the same object', () => {
    const complete = { a: 0, b: 2, label: 'x' };
    expect(withoutMissingCells([complete], ['a', 'b'])[0]).toBe(complete);
  });
});

describe('dates are read as written, in every time zone', () => {
  const original = process.env.TZ;
  afterEach(() => {
    process.env.TZ = original;
  });

  for (const zone of ['Europe/Stockholm', 'America/Los_Angeles', 'UTC']) {
    it(`first of the month stays on the first in ${zone}`, () => {
      process.env.TZ = zone;
      for (const stored of ['2006-01-01T00:00:00', '2006-01-01', '2006-01-01 00:00:00']) {
        expect(cellDay(stored), stored).toBe('2006-01-01');
        expect(cellTimestamp(stored), stored).toBe('2006-01-01');
        expect(cellDateParts(stored), stored).toEqual({ year: 2006, month: 1, quarter: 1 });
      }
      expect(cellDay(new Date(2006, 0, 1))).toBe('2006-01-01');
      expect(cellDay('2006-12')).toBe('2006-12-01');
    });
  }

  it('keeps a time of day and sorts as text in time order', () => {
    expect(cellTimestamp('2024-03-05T14:30:00')).toBe('2024-03-05 14:30:00');
    expect(cellTimestamp('2024-03-05 14:30')).toBe('2024-03-05 14:30:00');
    const stamps = ['2024-03-05T14:30:00', '2024-03-05', '2023-12-31T23:59:59'].map(cellTimestamp) as string[];
    expect([...stamps].sort()).toEqual(['2023-12-31 23:59:59', '2024-03-05', '2024-03-05 14:30:00']);
  });

  it('gives the quarter of each month', () => {
    expect(cellDateParts('2021-04-01')?.quarter).toBe(2);
    expect(cellDateParts('2021-09-30')?.quarter).toBe(3);
    expect(cellDateParts('2021-12-01')?.quarter).toBe(4);
  });

  it('returns null for a cell that is not a date', () => {
    for (const value of [null, undefined, '', 'not a date', '2024-13-01']) {
      expect(cellDay(value)).toBeNull();
      expect(cellTimestamp(value)).toBeNull();
      expect(cellDateParts(value)).toBeNull();
    }
  });
});

describe('minMax', () => {
  it('handles more values than a spread call accepts', () => {
    const values = Array.from({ length: 200_000 }, (_, i) => i - 50_000);
    values[1234] = NaN;
    values[199_999] = -7;
    expect(minMax(values)).toEqual({ min: -50_000, max: 149_998 });
    expect(minMax(Float64Array.from([3, 1, 2]))).toEqual({ min: 1, max: 3 });
  });

  it('returns null when nothing is finite', () => {
    expect(minMax([])).toBeNull();
    expect(minMax([NaN, Infinity])).toBeNull();
  });
});
