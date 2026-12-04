/**
 * MDA is one unit in the stores, a fraction in [0, 1], and one text on
 * screen, a percentage written by `formatMda`.
 *
 * The browser's own recomputation returns a fraction. The server writes MDA
 * in two units, told apart by where a row comes from: an engine's own
 * train/test stats (rows that name the engine's model type) are on the 0 to
 * 100 scale, and everything scored by py_yardstick (the executor's holdout
 * rows, CV rows, CV summaries) is a fraction. The stat rows below are shaped
 * like the rows stored result files hold.
 */

import { describe, it, expect } from 'vitest';
import { aggregateModelStats, serverMdaFraction } from '../resultsStore';
import {
  calculateMetric,
  formatMda,
  isMdaMetric,
  mdaAsPercent,
} from '../../utils/metricCalculations';
import {
  computeCompositeScores,
  formatMetricValue,
  getMetricColor,
} from '../../features/dashboard/model-comparison/helpers';
import { getMetricColor as thresholdColor } from '../../utils/metricThresholds';
import type { OutputRow, RankedModel, StatRow } from '../../types/modelResults';

const row = (
  model_id: string,
  split: 'train' | 'test',
  actuals: number,
  fitted: number,
  group?: string,
): OutputRow =>
  ({
    model_id,
    model: 'linear_reg',
    wflow_id: 'wf1',
    split,
    actuals,
    fitted,
    residuals: actuals - fitted,
    group,
  }) as OutputRow;

/** An engine's own stat row (`extract_outputs()`): names the model type, 0 to 100. */
const engineStat = (
  model_id: string,
  split: 'train' | 'test',
  value: number,
  group: string = 'global',
): StatRow =>
  ({ model_id, model: 'linear_reg', wflow_id: 'wf1', metric: 'mda', split, value, group }) as StatRow;

/** The executor's holdout row, scored by py_yardstick: no model type, a fraction. */
const holdoutStat = (model_id: string, value: number): StatRow =>
  ({ model_id, model: null, wflow_id: 'wf1', metric: 'mda', split: 'test', value, group: null }) as unknown as StatRow;

/** A CV row, scored by py_yardstick: a fraction. */
const cvStat = (model_id: string, value: number): StatRow =>
  ({ model_id, model: 'linear_reg', wflow_id: 'wf1', metric: 'mda', split: 'cv', value }) as StatRow;

// Five train rows whose fitted values get 3 of the 4 directions right.
const TRAIN = [
  row('m', 'train', 1, 1),
  row('m', 'train', 2, 2),
  row('m', 'train', 3, 3),
  row('m', 'train', 2, 4),
  row('m', 'train', 3, 5),
];
const TEST = [row('m', 'test', 4, 4), row('m', 'test', 5, 5), row('m', 'test', 6, 6)];

// 51 test rows with 50 direction changes, 31 of them called right: 0.62.
const HOLDOUT_62: OutputRow[] = (() => {
  const rows: OutputRow[] = [row('m', 'test', 0, 0)];
  let actual = 0;
  let fitted = 0;
  for (let i = 0; i < 50; i += 1) {
    actual += 1;
    fitted += i < 31 ? 1 : -1;
    rows.push(row('m', 'test', actual, fitted));
  }
  return rows;
})();

describe('calculateMetric: MDA', () => {
  it('returns a fraction in [0, 1]', () => {
    expect(calculateMetric([1, 2, 3, 2, 3], [1, 2, 3, 4, 5], 'mda')).toBe(0.75);
    expect(calculateMetric([1, 2, 3], [1, 2, 3], 'mda')).toBe(1);
    expect(calculateMetric([1, 2, 3], [3, 2, 1], 'mda')).toBe(0);
  });

  it('is missing when there are fewer than two pairs', () => {
    expect(Number.isNaN(calculateMetric([1], [1], 'mda'))).toBe(true);
  });
});

describe('formatMda', () => {
  it('writes a fraction as a percentage', () => {
    expect(formatMda(0.62)).toBe('62.0%');
    expect(formatMda(1)).toBe('100.0%');
    expect(formatMda(0)).toBe('0.0%');
  });

  it('writes a fraction of 0.008 as 0.8%, not 0.008% and not 80%', () => {
    expect(formatMda(0.008)).toBe('0.8%');
  });

  it('writes a missing value as a dash', () => {
    expect(formatMda(null)).toBe('-');
    expect(formatMda(undefined)).toBe('-');
    expect(formatMda(NaN)).toBe('-');
  });

  it('knows which metric keys are an MDA', () => {
    for (const key of ['mda', 'train_mda', 'test_mda', 'cv_mda', 'MDA']) {
      expect(isMdaMetric(key)).toBe(true);
    }
    for (const key of ['mdae', 'test_mae', 'rmse', 'mda_rank']) {
      expect(isMdaMetric(key)).toBe(false);
    }
  });

  it('gives the 0 to 100 number for an axis', () => {
    expect(mdaAsPercent(0.62)).toBeCloseTo(62, 10);
  });
});

describe('serverMdaFraction', () => {
  it('passes a py_yardstick row through unchanged', () => {
    expect(serverMdaFraction(holdoutStat('m', 0.62), 0.62)).toBe(0.62);
    expect(serverMdaFraction(cvStat('m', 0.3), 0.3)).toBe(0.3);
    const summary = { ...cvStat('m', 0.3), split: undefined } as unknown as StatRow;
    expect(serverMdaFraction(summary, 0.3)).toBe(0.3);
  });

  it('reads an engine row on its 0 to 100 scale', () => {
    expect(serverMdaFraction(engineStat('m', 'train', 62), 62)).toBeCloseTo(0.62, 12);
    expect(serverMdaFraction(engineStat('m', 'test', 56.75, 'Germany'), 56.75)).toBeCloseTo(0.5675, 12);
  });

  it('decides by the row, not by the size of the number', () => {
    // 0.8 from an engine is 0.8 in a hundred; 0.8 from yardstick is 80 in a hundred.
    expect(serverMdaFraction(engineStat('m', 'test', 0.8), 0.8)).toBeCloseTo(0.008, 12);
    expect(serverMdaFraction(holdoutStat('m', 0.8), 0.8)).toBe(0.8);
    // A yardstick 1.0 (every direction right) stays 1.0.
    expect(serverMdaFraction(holdoutStat('m', 1), 1)).toBe(1);
  });
});

describe('aggregateModelStats: MDA unit', () => {
  it('shows a server 0.62 and the value recomputed from the same rows as the same text', () => {
    const [fromServer] = aggregateModelStats([...TRAIN, ...HOLDOUT_62], [holdoutStat('m', 0.62)], []);
    const [recomputed] = aggregateModelStats([...TRAIN, ...HOLDOUT_62], [], []);

    expect(fromServer.test_mda_provenance).toBe('holdout');
    expect(recomputed.test_mda_provenance).toBe('recomputed_holdout');
    expect(fromServer.test_mda).toBe(0.62);
    expect(recomputed.test_mda).toBeCloseTo(0.62, 12);

    expect(formatMetricValue(fromServer.test_mda, 'test_mda')).toBe('62.0%');
    expect(formatMetricValue(recomputed.test_mda, 'test_mda')).toBe('62.0%');
  });

  it('holds train, test and CV MDA of one model as fractions', () => {
    const stats = [engineStat('m', 'train', 75), holdoutStat('m', 0.18), cvStat('m', 0.3)];
    const [model] = aggregateModelStats([...TRAIN, ...TEST], stats, []);

    expect(model.train_mda).toBe(0.75);
    expect(model.test_mda).toBe(0.18);
    expect(model.test_mda_provenance).toBe('holdout');
    expect(model.cv_mda).toBe(0.3);
  });

  it('reads an engine train stat as a fraction when there are no output rows', () => {
    const [model] = aggregateModelStats([], [engineStat('m', 'train', 59), holdoutStat('m', 0.18)], []);
    expect(model.train_mda).toBeCloseTo(0.59, 12);
    expect(model.test_mda).toBe(0.18);
  });

  it('keeps an engine MDA of 0.8 in a hundred as 0.8%', () => {
    const [model] = aggregateModelStats([], [engineStat('m', 'test', 0.8, 'north')], []);
    expect(model.test_mda).toBeCloseTo(0.008, 12);
    expect(formatMetricValue(model.test_mda, 'test_mda')).toBe('0.8%');
  });

  it('holds a CV-only MDA as a fraction in the CV column', () => {
    const cvOnly = { ...cvStat('m', 0.3), split: undefined, value: null, mean: 0.3 } as unknown as StatRow;
    const [model] = aggregateModelStats(TRAIN, [cvOnly], []);
    expect(model.test_mda).toBeNull();
    expect(model.cv_mda).toBe(0.3);
  });

  // A pooled model scored by yardstick beside a nested model whose per-group
  // stats come from the engine.
  const MIXED_OUTPUTS = [
    ...TRAIN.map((o) => ({ ...o, model_id: 'pooled' })),
    ...TRAIN.map((o) => ({ ...o, model_id: 'nested', group: 'north' })),
    ...TRAIN.map((o) => ({ ...o, model_id: 'nested', group: 'south' })),
  ];
  const MIXED_STATS = [
    holdoutStat('pooled', 0.92),
    engineStat('nested', 'test', 62.16, 'north'),
    engineStat('nested', 'test', 34.21, 'south'),
  ];

  it('puts yardstick and engine rows of one column in one unit', () => {
    const models = aggregateModelStats(MIXED_OUTPUTS, MIXED_STATS, []);
    const testMda = Object.fromEntries(models.map((m) => [m.group ?? m.model_id, m.test_mda]));

    expect(testMda.pooled).toBe(0.92);
    expect(testMda.north).toBeCloseTo(0.6216, 12);
    expect(testMda.south).toBeCloseTo(0.3421, 12);
    for (const value of Object.values(testMda)) {
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThanOrEqual(1);
    }

    const ranked = [...models].sort((a, b) => (b.test_mda ?? 0) - (a.test_mda ?? 0));
    expect(ranked.map((m) => m.group ?? m.model_id)).toEqual(['pooled', 'north', 'south']);
  });
});

describe('MDA in the comparison helpers', () => {
  it('formats every MDA column as the same percentage text', () => {
    for (const key of ['train_mda', 'test_mda', 'cv_mda', 'mda']) {
      expect(formatMetricValue(0.590909, key)).toBe('59.1%');
    }
  });

  it('colours a fraction against fraction thresholds', () => {
    const good = getMetricColor(0.75, 'train_mda', false);
    const poor = getMetricColor(0.0789, 'train_mda', false);
    expect(poor).not.toBe(good);
    expect(getMetricColor(0.18, 'test_mda', false)).toBe(poor);
    expect(getMetricColor(0.55, 'test_mda', false)).not.toBe(good);
    expect(getMetricColor(0.55, 'test_mda', false)).not.toBe(poor);
  });

  it('agrees with the Model Details thresholds at the same fractions', () => {
    expect(thresholdColor('mda', 0.75)).toBe(getMetricColor(0.75, 'mda', false));
    expect(thresholdColor('mda', 0.55)).toBe(getMetricColor(0.55, 'mda', false));
    expect(thresholdColor('mda', 0.18)).toBe(getMetricColor(0.18, 'mda', false));
  });

  it('ranks a composite on test MDA by the real accuracy across both kinds of row', () => {
    const outputs = [
      ...TRAIN.map((o) => ({ ...o, model_id: 'yardstick_92' })),
      ...TRAIN.map((o) => ({ ...o, model_id: 'engine_62' })),
      ...TRAIN.map((o) => ({ ...o, model_id: 'engine_34' })),
    ];
    const stats = [
      holdoutStat('yardstick_92', 0.92),
      engineStat('engine_62', 'test', 62.16),
      engineStat('engine_34', 'test', 34.21),
    ];
    const models = aggregateModelStats(outputs, stats, []) as unknown as RankedModel[];
    const scores = computeCompositeScores(models, [{ metric: 'test_mda', weight: 1 }]);
    expect(scores.yardstick_92).toBe(100);
    expect(scores.engine_34).toBe(0);
    expect(scores.engine_62).toBeGreaterThan(0);
    expect(scores.engine_62).toBeLessThan(100);
  });
});
