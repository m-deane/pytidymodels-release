import { describe, it, expect } from 'vitest';
import { variableReportPath } from '../variableReport';

describe('variableReportPath', () => {
  it('names the column and the optional EDA keys', () => {
    const path = variableReportPath('file 1', {
      variable: 'price',
      target: 'sales',
      dateColumn: 'date',
      groupColumn: 'store',
    });
    expect(path.startsWith('/data/variable-report/file%201?')).toBe(true);
    const query = new URLSearchParams(path.split('?')[1]);
    expect(query.get('var')).toBe('price');
    expect(query.get('target')).toBe('sales');
    expect(query.get('date_col')).toBe('date');
    expect(query.get('group_col')).toBe('store');
  });
});
