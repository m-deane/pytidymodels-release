/**
 * Regression test: aggregateModelStats must not coerce null p_value/vif
 * (JSON-sanitized np.nan from engines with no frequentist significance
 * stats — rand_forest, prophet_reg, hybrid_*, causal_forest, etc.) into
 * fabricated numeric stats.
 *
 * Before the fix, `.filter((p): p is number => p !== undefined)` let
 * `null` values through (null !== undefined), and Math.max/Math.min/`<`
 * then coerced `null` to `0` — producing max_p_value=0 ("maximally
 * significant"), max_vif=0 ("zero multicollinearity"), and
 * num_significant_coefs equal to the full coefficient count, none of
 * which are real. calculateRankScore then rewarded these fabricated
 * zeros with a perfect p-value score.
 */
import { describe, it, expect } from 'vitest';
import { aggregateModelStats, calculateRankScore } from '../resultsStore';
import type { OutputRow, StatRow, CoefficientRow } from '../../types/modelResults';

describe('aggregateModelStats: null p_value/vif (no-significance engines)', () => {
  const outputs: OutputRow[] = [
    {
      model_id: 'rf_sklearn',
      model: 'rand_forest',
      wflow_id: 'wf1',
      split: 'test',
      actuals: 10,
      fitted: 9,
      residuals: 1,
    } as OutputRow,
  ];
  const stats: StatRow[] = [];
  // rand_forest/prophet_reg/hybrid_* engines emit p_value/vif as np.nan,
  // which the backend sanitizes to JSON null (RFC 8259) before persisting.
  const coefficients: CoefficientRow[] = [
    { model_id: 'rf_sklearn', model: 'rand_forest', wflow_id: 'wf1', variable: 'x1', coefficient: 0.4, p_value: null, vif: null },
    { model_id: 'rf_sklearn', model: 'rand_forest', wflow_id: 'wf1', variable: 'x2', coefficient: 0.2, p_value: null, vif: null },
  ];

  it('reports max/min/mean p_value and vif as undefined, not a fabricated 0', () => {
    const [result] = aggregateModelStats(outputs, stats, coefficients);

    expect(result.max_p_value).toBeUndefined();
    expect(result.min_p_value).toBeUndefined();
    expect(result.mean_p_value).toBeUndefined();
    expect(result.max_vif).toBeUndefined();
    expect(result.mean_vif).toBeUndefined();
  });

  it('does not count null p_values as significant (p < 0.05)', () => {
    const [result] = aggregateModelStats(outputs, stats, coefficients);

    expect(result.num_significant_coefs).toBe(0);
  });

  it('does not award a perfect p-value rank score for an unavailable p_value', () => {
    const [result] = aggregateModelStats(outputs, stats, coefficients);
    const weights = { test_smape: 0, test_rsq: 0, durbin_watson: 0, max_p_value: 1 };

    const score = calculateRankScore(result, weights);

    // A model with no p-values has no p-value component: the component is
    // dropped from the weighted sum and from the total weight, so with nothing
    // else weighted there is no score at all (it used to score a perfect 1).
    expect(result.max_p_value).toBeUndefined();
    expect(score).toBeNaN();
  });

  it('still computes real numeric p_value/vif stats for engines that report them', () => {
    const mixedCoefs: CoefficientRow[] = [
      { model_id: 'lm_sklearn', model: 'linear_reg', wflow_id: 'wf2', variable: 'x1', coefficient: 0.4, p_value: 0.01, vif: 1.2 },
      { model_id: 'lm_sklearn', model: 'linear_reg', wflow_id: 'wf2', variable: 'x2', coefficient: 0.2, p_value: 0.2, vif: 3.4 },
    ];
    const lmOutputs: OutputRow[] = [
      { model_id: 'lm_sklearn', model: 'linear_reg', wflow_id: 'wf2', split: 'test', actuals: 10, fitted: 9, residuals: 1 } as OutputRow,
    ];

    const [result] = aggregateModelStats(lmOutputs, stats, mixedCoefs);

    expect(result.max_p_value).toBeCloseTo(0.2);
    expect(result.min_p_value).toBeCloseTo(0.01);
    expect(result.mean_p_value).toBeCloseTo(0.105);
    expect(result.max_vif).toBeCloseTo(3.4);
    expect(result.num_significant_coefs).toBe(1);
  });
});
