/**
 * CV Folds view: one chartable series per stored fold metric, with folds named
 * by their stored id and, when the run recorded them, their dates.
 */
import { describe, it, expect } from 'vitest';

import type { LeaderboardRowDTO } from '../../../types/modelResults';
import {
  activeCvFoldMetric,
  cvFoldLabel,
  cvFoldMetricName,
  cvFoldSeriesByMetric,
} from '../modelDetailsHelpers';

function row(extra: Partial<LeaderboardRowDTO>): LeaderboardRowDTO {
  return {
    rank: 1,
    model_id: 'formula_1_boost_tree',
    model: 'boost_tree',
    wflow_id: 'formula_1_boost_tree',
    cvTrajectory: [40, 52, 47],
    cvTrajectoryMetric: 'rmse',
    cvTrajectoryStatus: 'per_fold',
    ...extra,
  } as LeaderboardRowDTO;
}

describe('cvFoldLabel', () => {
  it('reads a stored fold id as a fold number', () => {
    expect(cvFoldLabel({ fold: 'Fold02' }, 1)).toBe('Fold 2');
    expect(cvFoldLabel({ fold: 'Fold10' }, 1)).toBe('Fold 10');
  });

  it('keeps any other stored id and numbers a fold that has none', () => {
    expect(cvFoldLabel({ fold: 'Repeat1_Fold02' }, 3)).toBe('Repeat1_Fold02');
    expect(cvFoldLabel({ fold: null }, 3)).toBe('Fold 3');
  });

  it('adds the dates the fold was scored on when the run recorded them', () => {
    expect(
      cvFoldLabel(
        { fold: 'Fold01', start: '2019-01-01T00:00:00', end: '2019-12-01T00:00:00' },
        1,
      ),
    ).toBe('Fold 1<br>2019-01-01 to 2019-12-01');
    expect(cvFoldLabel({ fold: 'Fold01', start: '2019-01-01T00:00:00', end: null }, 1)).toBe(
      'Fold 1',
    );
  });
});

describe('cvFoldSeriesByMetric', () => {
  it('gives one series per stored metric', () => {
    const series = cvFoldSeriesByMetric(
      row({
        cvFolds: {
          rmse: [
            { fold: 'Fold01', value: 40 },
            { fold: 'Fold02', value: 52 },
            { fold: 'Fold03', value: 47 },
          ],
          r_squared: [
            { fold: 'Fold01', value: 0.8, start: '2019-01-01', end: '2019-06-01', n: 6 },
            { fold: 'Fold02', value: 0.7, start: '2019-07-01', end: '2019-12-01', n: 6 },
          ],
        },
      }),
    );
    expect(Object.keys(series)).toEqual(['rmse', 'r_squared']);
    expect(series.rmse).toEqual([
      { fold: 'Fold 1', value: 40 },
      { fold: 'Fold 2', value: 52 },
      { fold: 'Fold 3', value: 47 },
    ]);
    expect(series.r_squared[1]).toEqual({
      fold: 'Fold 2<br>2019-07-01 to 2019-12-01',
      value: 0.7,
    });
  });

  it('falls back to the single trajectory of a row without stored fold points', () => {
    expect(cvFoldSeriesByMetric(row({ cvFolds: null }))).toEqual({
      rmse: [
        { fold: 'Fold 1', value: 40 },
        { fold: 'Fold 2', value: 52 },
        { fold: 'Fold 3', value: 47 },
      ],
    });
  });

  it('gives nothing for a row with no fold data', () => {
    expect(cvFoldSeriesByMetric(null)).toEqual({});
    expect(
      cvFoldSeriesByMetric(row({ cvTrajectory: null, cvTrajectoryStatus: 'pending' })),
    ).toEqual({});
  });
});

describe('activeCvFoldMetric', () => {
  const series = { rmse: [{ fold: 'Fold 1', value: 1 }], mae: [{ fold: 'Fold 1', value: 2 }] };

  it('keeps the chosen metric while the model has it', () => {
    expect(activeCvFoldMetric(series, 'mae', 'rmse')).toBe('mae');
  });

  it("starts on the run's own fold metric, and returns to it for a model without the chosen one", () => {
    expect(activeCvFoldMetric(series, null, 'rmse')).toBe('rmse');
    expect(activeCvFoldMetric(series, 'smape', 'mae')).toBe('mae');
    expect(activeCvFoldMetric(series, null, 'smape')).toBe('rmse');
    expect(activeCvFoldMetric({}, 'rmse', 'rmse')).toBeNull();
  });
});

describe('cvFoldMetricName', () => {
  it('names metrics as the rest of the page does', () => {
    expect(cvFoldMetricName('rmse')).toBe('RMSE');
    expect(cvFoldMetricName('r_squared')).toBe('R²');
    expect(cvFoldMetricName('quantile_score')).toBe('QUANTILE SCORE');
  });
});
