/**
 * The composite score ranks Durbin-Watson by its distance from 2.
 *
 * Durbin-Watson is 2 when residuals are not autocorrelated; values toward 0
 * (positive autocorrelation) and toward 4 (negative) are both worse. The
 * composite treated it as lower-is-better, so the most autocorrelated model
 * (0.3) scored 100 and the clean one (2.0) scored about half.
 */

import { describe, it, expect } from 'vitest';
import {
  computeCompositeScores,
  getGradientColor,
  isMetricLowerBetter,
  metricRankingValue,
} from '../helpers';
import type { RankedModel } from '../../../../types/modelResults';

const model = (model_id: string, durbin_watson: number | undefined, test_rmse = 1): RankedModel =>
  ({ model_id, model: 'linear_reg', wflow_id: model_id, rank: 1, rank_score: 0, durbin_watson, test_rmse }) as RankedModel;

const DW_ONLY = [{ metric: 'durbin_watson', weight: 1 }];

describe('metricRankingValue', () => {
  it('ranks Durbin-Watson on its distance from 2, lower being better', () => {
    expect(metricRankingValue('durbin_watson', 2)).toBe(0);
    expect(metricRankingValue('durbin_watson', 0.3)).toBeCloseTo(1.7, 10);
    expect(metricRankingValue('durbin_watson', 3.7)).toBeCloseTo(1.7, 10);
    expect(isMetricLowerBetter('durbin_watson')).toBe(true);
  });

  it('leaves every other metric as it is', () => {
    expect(metricRankingValue('test_rmse', 0.3)).toBe(0.3);
    expect(metricRankingValue('test_rsq', 0.9)).toBe(0.9);
  });
});

describe('computeCompositeScores: Durbin-Watson', () => {
  it('scores the model nearest 2 highest and the most autocorrelated lowest', () => {
    const scores = computeCompositeScores(
      [model('positive_autocorr', 0.3), model('clean', 2.0), model('negative_autocorr', 3.6)],
      DW_ONLY,
    );
    expect(scores.clean).toBe(100);
    expect(scores.positive_autocorr).toBe(0);
    // 3.6 is 1.6 from 2, a little better than 0.3 (1.7 from 2).
    expect(scores.negative_autocorr).toBeCloseTo(100 * (1 - 1.6 / 1.7), 1);
    expect(scores.negative_autocorr).toBeLessThan(10);
  });

  it('scores equal distances on either side of 2 the same', () => {
    const scores = computeCompositeScores([model('low', 1.5), model('high', 2.5), model('far', 0.5)], DW_ONLY);
    expect(scores.low).toBe(100);
    expect(scores.high).toBe(100);
    expect(scores.far).toBe(0);
  });

  it('agrees with the cell colours about which Durbin-Watson is best', () => {
    const range = { min: 0.3, max: 3.6 };
    const best = getGradientColor(2.0, 'durbin_watson', range);
    const scores = computeCompositeScores(
      [model('a', 0.3), model('b', 2.0), model('c', 3.6)],
      DW_ONLY,
    );
    const top = Object.entries(scores).sort((x, y) => y[1] - x[1])[0][0];
    expect(top).toBe('b');
    expect(getGradientColor(0.3, 'durbin_watson', range)).not.toBe(best);
  });

  it('no longer pushes the worst residuals up a mixed-weight composite', () => {
    // Equal RMSE, so only Durbin-Watson separates the two models.
    const scores = computeCompositeScores(
      [model('autocorrelated', 0.3, 1), model('clean', 2.0, 1)],
      [
        { metric: 'test_rmse', weight: 1 },
        { metric: 'durbin_watson', weight: 1 },
      ],
    );
    expect(scores.clean).toBeGreaterThan(scores.autocorrelated);
  });

  it('skips a model with no Durbin-Watson and keeps other metrics on their own value', () => {
    const scores = computeCompositeScores([model('none', undefined, 1), model('some', 2.0, 3)], [
      { metric: 'test_rmse', weight: 1 },
    ]);
    expect(scores.none).toBe(100);
    expect(scores.some).toBe(0);
  });
});
