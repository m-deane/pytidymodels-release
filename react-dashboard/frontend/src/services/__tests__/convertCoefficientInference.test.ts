/**
 * A model with no inference (Ridge, SVM, PLS, trees) must read as "no
 * p-value" on the live-session path, not as "p < 0.001".
 *
 * The rows below are the coefficient frame of linear_reg(penalty=0.5,
 * mixture=0) / sklearn fitted on the Algeria rows of
 * _md/__data/refinery_margins.csv (first 80%), serialised the way the API
 * sends them: std_error, p_value and t_stat are NaN in the library and null
 * in JSON.
 */
import { describe, expect, it } from 'vitest';

import { convertFromAPIResponse } from '../workflowExecutionService';
import {
  coefficientReportCells,
  formatPValueCell,
  isFeatureImportanceSet,
} from '../../features/dashboard/modelDetailsHelpers';

const RIDGE_ROWS = [
  { variable: 'Intercept', coefficient: 629.5943970647 },
  { variable: 'brent', coefficient: -8.4069905948 },
  { variable: 'dubai', coefficient: 5.4603938168 },
  { variable: 'wti', coefficient: 2.5189345947 },
  { variable: 'brent_cracking_nw_europe', coefficient: -14.5575949746 },
].map((row) => ({
  ...row,
  std_error: null,
  p_value: null,
  t_stat: null,
  vif: null,
  model: 'linear_reg',
  model_id: 'formula_1_linear_reg',
  wflow_id: 'formula_1_linear_reg',
  group: 'global',
}));

const CONFIG = {
  workflowSetConfig: { name: 'ridge', cvFolds: 5, tuningMethod: 'none', metrics: ['rmse'] },
  models: [{ id: 'm1', type: 'linear_reg', enabled: true }],
} as unknown as Parameters<typeof convertFromAPIResponse>[3];

describe('convertFromAPIResponse: coefficient inference', () => {
  const { coefficients } = convertFromAPIResponse([], RIDGE_ROWS, [], CONFIG);

  it('keeps null std error, p-value and t-statistic missing instead of 0', () => {
    expect(coefficients).toHaveLength(5);
    for (const row of coefficients) {
      expect(row.std_error).toBeUndefined();
      expect(row.p_value).toBeUndefined();
      expect(row.t_stat).toBeUndefined();
    }
    expect(coefficients[1].coefficient).toBeCloseTo(-8.407, 3);
  });

  it('shows a dash in the table and the PDF, never 0.0000 or <0.001', () => {
    expect(isFeatureImportanceSet(coefficients, 'linear_reg')).toBe(false);
    for (const row of coefficients) {
      expect(formatPValueCell(row.p_value)).toBe('—');
      const cells = coefficientReportCells(row, false);
      expect(cells.stdError).toBe('—');
      expect(cells.pValue).toBe('—');
      expect(cells.vif).toBe('—');
    }
    expect(coefficientReportCells(coefficients[1], false).value).toBe('-8.4070');
  });

  it('keeps real inference values, including an exact zero p-value', () => {
    const [ols] = convertFromAPIResponse(
      [],
      [{ ...RIDGE_ROWS[0], std_error: 12.5, p_value: 0, t_stat: 50.4 }],
      [],
      CONFIG,
    ).coefficients;
    expect(ols.std_error).toBe(12.5);
    expect(ols.p_value).toBe(0);
    expect(ols.t_stat).toBe(50.4);
    expect(formatPValueCell(ols.p_value)).toBe('<0.001');
  });
});
