/**
 * Unit tests for ForecastPanel CSV → new_data records helper (N2).
 */
import { describe, it, expect } from 'vitest';
import { parseCsvToRecords } from '../../../utils/parseCsvToRecords';

describe('parseCsvToRecords', () => {
  it('parses a simple numeric CSV into row objects', () => {
    const rows = parseCsvToRecords('date,x1\n2021-01-01,1.5\n2021-01-02,2.0\n');
    expect(rows).toEqual([
      { date: '2021-01-01', x1: 1.5 },
      { date: '2021-01-02', x1: 2.0 },
    ]);
  });

  it('rejects ragged rows', () => {
    expect(() => parseCsvToRecords('a,b\n1\n')).toThrow(/columns/);
  });

  it('returns empty for header-only input', () => {
    expect(parseCsvToRecords('a,b\n')).toEqual([]);
  });
});
