/**
 * The dashboard's default ranking rule: the equal-weight mean of each model's
 * normalised ranks on RMSE, MAE and MAPE, from test rows (then CV, then
 * train), never a residual diagnostic.
 *
 * REVIEW_RUN is the run a review found: decision_tree is the least accurate
 * of four models on every test metric, but its Durbin-Watson statistic is the
 * closest to 2 and no model has coefficient p-values. An old default
 * composite (30% sMAPE, 30% R², 20% Durbin-Watson, 20% p-value) put it first.
 */
import { describe, expect, it } from 'vitest';
import { calculateRankScore, rankModels, useResultsStore } from '../../store/resultsStore';
import {
  computeCompositeScores,
  describeCompositeWeights,
} from '../../features/dashboard/model-comparison/helpers';
import {
  DEFAULT_LEADERBOARD_METRIC,
  buildLeaderboardRows,
} from '../../features/leaderboard/leaderboardTypes';
import { pickBestModelId } from '../../components/dashboard/whatif/useScoringContext';
import type { ModelStats, WorkflowResult } from '../../types/modelResults';
import {
  describeRankingBasis,
  rankModelsComposite,
  rankingBasisFromKey,
  resolveRankingBasis,
} from '../modelRanking';

function holdoutModel(
  id: string,
  test: { rmse: number; mae: number; smape: number; rsq: number; mda: number },
  durbin_watson: number,
): ModelStats {
  return {
    model_id: id,
    model: id,
    wflow_id: `wf_${id}`,
    test_rmse: test.rmse,
    test_mae: test.mae,
    test_smape: test.smape,
    test_rsq: test.rsq,
    test_mda: test.mda,
    test_rmse_provenance: 'holdout',
    test_mae_provenance: 'holdout',
    test_smape_provenance: 'holdout',
    test_rsq_provenance: 'holdout',
    test_mda_provenance: 'holdout',
    durbin_watson,
    // No coefficient p-values: max_p_value stays undefined.
  };
}

const REVIEW_RUN: ModelStats[] = [
  holdoutModel('decision_tree', { rmse: 50.15, mae: 37.39, smape: 13.77, rsq: -0.33, mda: 0.289 }, 1.6),
  holdoutModel('linear_reg', { rmse: 44.1, mae: 33.0, smape: 12.2, rsq: -0.03, mda: 0.45 }, 0.88),
  holdoutModel('rand_forest', { rmse: 46.8, mae: 34.9, smape: 12.9, rsq: -0.16, mda: 0.4 }, 1.07),
  holdoutModel('boost_tree', { rmse: 47.9, mae: 35.6, smape: 13.1, rsq: -0.21, mda: 0.37 }, 0.95),
];

const OLD_DEFAULT_WEIGHTS = { test_smape: 30, test_rsq: 30, durbin_watson: 20, max_p_value: 20 };

/** A model with holdout RMSE, MAE and (when given) MAPE. */
function tm(id: string, rmse: number, mae: number, mape?: number, group?: string): ModelStats {
  return {
    model_id: id,
    model: id,
    wflow_id: id,
    group,
    test_rmse: rmse,
    test_mae: mae,
    test_rmse_provenance: 'holdout',
    test_mae_provenance: 'holdout',
    ...(mape === undefined ? {} : { test_mape: mape, test_mape_provenance: 'holdout' as const }),
  };
}

// Hand-computed: ranks (1 = best) and their 0..1 scaling (rank - 1) / (n - 1).
//            RMSE           MAE            MAPE           mean
//   a   10 -> 1 -> 0     9 -> 3 -> 1    30 -> 3 -> 1     2/3
//   b   11 -> 2 -> .5    7 -> 1 -> 0    20 -> 2 -> .5    1/3
//   c   12 -> 3 -> 1     8 -> 2 -> .5   10 -> 1 -> 0     1/2
const HAND = [tm('a', 10, 9, 30), tm('b', 11, 7, 20), tm('c', 12, 8, 10)];

describe('default rank: mean of RMSE, MAE and MAPE ranks', () => {
  it('orders models by the hand-computed mean normalised rank', () => {
    const ranked = rankModels(HAND);

    expect(ranked.map((m) => m.model_id)).toEqual(['b', 'c', 'a']);
    expect(ranked.map((m) => m.rank)).toEqual([1, 2, 3]);
    expect(ranked[0].rank_score).toBeCloseTo(1 / 3, 10);
    expect(ranked[1].rank_score).toBeCloseTo(1 / 2, 10);
    expect(ranked[2].rank_score).toBeCloseTo(2 / 3, 10);
    expect(ranked[0].rank_metric).toBe('composite_test');
    expect(ranked[0].rank_metrics_used).toEqual(['test_rmse', 'test_mae', 'test_mape']);
  });

  it('says what it averages, with equal weights and the rows used', () => {
    const basis = resolveRankingBasis(HAND);

    expect(basis.caption).toBe('Rank: mean of RMSE, MAE, MAPE ranks, equal weights, test rows');
    expect(basis.label).toBe('Rank score (test rows)');
    expect(basis.columns).toEqual(['test_rmse', 'test_mae', 'test_mape']);
    expect(basis.note).toBeNull();
    const text = describeRankingBasis(basis);
    expect(text).toContain('Rank: mean of RMSE, MAE, MAPE ranks, equal weights, test rows');
    expect(text).toContain('never ranked on a metric it lacks');
    expect(text).toContain('then the lower RMSE, then the model name');
  });

  it('does not let Durbin-Watson or p-values move the rank', () => {
    const withBetterDiagnostics = REVIEW_RUN.map((m) =>
      m.model_id === 'decision_tree' ? { ...m, durbin_watson: 2, max_p_value: 0 } : m,
    );

    expect(rankModels(withBetterDiagnostics).at(-1)?.model_id).toBe('decision_tree');
    expect(rankModels(REVIEW_RUN).map((m) => m.model_id)).toEqual([
      'linear_reg',
      'rand_forest',
      'boost_tree',
      'decision_tree',
    ]);
  });

  it('takes no part from R²', () => {
    const stats = [
      holdoutModel('high_rsq', { rmse: 9, mae: 9, smape: 9, rsq: 0.9, mda: 0.5 }, 2),
      holdoutModel('low_error', { rmse: 1, mae: 1, smape: 1, rsq: 0.2, mda: 0.5 }, 2),
    ];

    expect(rankModels(stats).map((m) => m.model_id)).toEqual(['low_error', 'high_rsq']);
  });

  it('leaves out a metric no model has and says so', () => {
    // REVIEW_RUN has no MAPE at all.
    const basis = resolveRankingBasis(REVIEW_RUN);

    expect(basis.caption).toBe('Rank: mean of RMSE, MAE ranks, equal weights, test rows');
    expect(basis.note).toBe('No model has MAPE on these rows, so it takes no part.');
  });

  it('gives a model with none of the metrics rank 0 and lists it last', () => {
    const stats: ModelStats[] = [
      { model_id: 'cv_only', model: 'cv_only', wflow_id: 'w', test_rmse: null, test_rmse_provenance: 'cv_mean', cv_rmse: 1 },
      ...REVIEW_RUN,
    ];

    const ranked = rankModels(stats);

    expect(ranked.at(-1)).toMatchObject({ model_id: 'cv_only', rank: 0 });
    expect(Number.isNaN(ranked.at(-1)!.rank_score)).toBe(true);
    expect(ranked[0]).toMatchObject({ model_id: 'linear_reg', rank: 1 });
  });
});

describe('a model missing MAPE', () => {
  // Hand-computed. MAPE is ranked among e and f only.
  //            RMSE           MAE            MAPE          mean
  //   d   10 -> 1 -> 0     9 -> 3 -> 1     -             (0 + 1) / 2      = 1/2
  //   e   12 -> 3 -> 1     7 -> 1 -> 0    10 -> 1 -> 0   (1 + 0 + 0) / 3  = 1/3
  //   f   11 -> 2 -> .5    8 -> 2 -> .5   20 -> 2 -> 1   (.5 + .5 + 1) / 3 = 2/3
  const stats = [tm('d', 10, 9), tm('e', 12, 7, 10), tm('f', 11, 8, 20)];

  it('is ranked only on the metrics it has, among the models that have them', () => {
    const ranked = rankModels(stats);

    expect(ranked.map((m) => m.model_id)).toEqual(['e', 'd', 'f']);
    const d = ranked.find((m) => m.model_id === 'd')!;
    expect(d.rank_score).toBeCloseTo(1 / 2, 10);
    expect(d.rank_metrics_used).toEqual(['test_rmse', 'test_mae']);
    expect(ranked.find((m) => m.model_id === 'e')!.rank_score).toBeCloseTo(1 / 3, 10);
    expect(ranked.find((m) => m.model_id === 'f')!.rank_score).toBeCloseTo(2 / 3, 10);
  });

  it('is named in the note', () => {
    expect(resolveRankingBasis(stats).note).toBe('d has no MAPE, so its score averages RMSE, MAE only.');
  });
});

describe('ties', () => {
  it('equal values share the average rank', () => {
    // RMSE 5, 5, 9: the two 5s share ranks 1 and 2 -> 1.5 -> scaled 0.25.
    // MAE and MAPE are level for all three: each shares rank 2 -> scaled 0.5.
    const ranked = rankModels([tm('p', 5, 1, 1), tm('q', 5, 1, 1), tm('r', 9, 1, 1)]);

    expect(ranked.find((m) => m.model_id === 'p')!.rank_score).toBeCloseTo((0.25 + 0.5 + 0.5) / 3, 10);
    expect(ranked.find((m) => m.model_id === 'r')!.rank_score).toBeCloseTo((1 + 0.5 + 0.5) / 3, 10);
  });

  it('an equal score goes to the lower RMSE', () => {
    // x: best RMSE, worst MAE; y: the reverse. Both score 1/2.
    const ranked = rankModels([tm('y', 2, 1), tm('x', 1, 2)]);

    expect(ranked[0].rank_score).toBe(ranked[1].rank_score);
    expect(ranked.map((m) => m.model_id)).toEqual(['x', 'y']);
  });

  it('an equal score goes to the model scored on more metrics, before RMSE', () => {
    // Hand-computed three-way tie at 0.5:
    //            RMSE          MAE (t, z)    MAPE (t, z)       mean
    //   s    2 -> 2 -> .5      -             -                 .5 / 1           = 0.5
    //   t    1 -> 1 -> 0     3 -> 2 -> 1   5 -> 1.5 -> .5     (0 + 1 + .5) / 3 = 0.5
    //   z    3 -> 3 -> 1     1 -> 1 -> 0   5 -> 1.5 -> .5     (1 + 0 + .5) / 3 = 0.5
    const ranked = rankModels([
      { model_id: 's', model: 's', wflow_id: 's', test_rmse: 2, test_rmse_provenance: 'holdout' },
      tm('z', 3, 1, 5),
      tm('t', 1, 3, 5),
    ]);

    expect(ranked.map((m) => m.rank_score)).toEqual([0.5, 0.5, 0.5]);
    // t and z are scored on three metrics, s on one: s has a lower RMSE than
    // z but comes after it. Between t and z the lower RMSE wins.
    expect(ranked.map((m) => m.model_id)).toEqual(['t', 'z', 's']);
    expect(ranked.map((m) => m.rank)).toEqual([1, 2, 3]);
  });

  it('identical models are ordered by model id, whatever the input order', () => {
    const forward = rankModels([tm('m_b', 4, 4, 4), tm('m_a', 4, 4, 4)]);
    const backward = rankModels([tm('m_a', 4, 4, 4), tm('m_b', 4, 4, 4)]);

    expect(forward.map((m) => m.model_id)).toEqual(['m_a', 'm_b']);
    expect(backward.map((m) => m.model_id)).toEqual(['m_a', 'm_b']);
    expect(forward.map((m) => m.rank)).toEqual([1, 2]);
  });
});

describe('row-source fallback', () => {
  it('falls back to the CV means and says so', () => {
    const cvOnly: ModelStats[] = [
      { model_id: 'a', model: 'a', wflow_id: 'a', test_rmse: null, test_rmse_provenance: 'cv_mean', cv_rmse: 5, cv_mae: 5, train_rmse: 1 },
      { model_id: 'b', model: 'b', wflow_id: 'b', test_rmse: null, test_rmse_provenance: 'cv_mean', cv_rmse: 3, cv_mae: 4, train_rmse: 2 },
    ];

    const { ranked, basis } = rankModelsComposite(cvOnly);

    expect(basis.split).toBe('cv');
    expect(basis.caption).toBe('Rank: mean of RMSE, MAE ranks, equal weights, cross-validation means');
    expect(basis.note).toContain('cross-validation means');
    expect(ranked.map((m) => m.model_id)).toEqual(['b', 'a']);
    expect(ranked[0].rank_metric).toBe('composite_cv');
  });

  it('falls back to the training rows last and says so', () => {
    const trainOnly: ModelStats[] = [
      { model_id: 'a', model: 'a', wflow_id: 'a', train_rmse: 4, train_mae: 4, train_mape: 4 },
      { model_id: 'b', model: 'b', wflow_id: 'b', train_rmse: 2, train_mae: 2, train_mape: 2 },
    ];

    const { ranked, basis } = rankModelsComposite(trainOnly);

    expect(basis.split).toBe('train');
    expect(basis.label).toBe('Rank score (training rows)');
    expect(basis.note).toContain('training scores');
    expect(ranked[0].model_id).toBe('b');
  });

  it('does not rank a test value that was not scored on held-out rows', () => {
    const unproven: ModelStats[] = [{ model_id: 'a', model: 'a', wflow_id: 'a', test_rmse: 1 }];

    expect(rankModels(unproven)[0].rank).toBe(0);
  });

  it('rebuilds a basis from the field a ranked row carries', () => {
    expect(rankingBasisFromKey('composite_cv')).toMatchObject({ label: 'Rank score (cross-validation means)' });
    expect(rankingBasisFromKey('composite_test', ['test_rmse', 'test_mae'])?.caption).toBe(
      'Rank: mean of RMSE, MAE ranks, equal weights, test rows',
    );
    expect(rankingBasisFromKey('test_rmse')).toBeNull();
    expect(rankingBasisFromKey('rank_score')).toBeNull();
    expect(rankingBasisFromKey(undefined)).toBeNull();
  });
});

describe('composite scores drop a component the model has no value for', () => {
  it('fixed-weight composite: a missing p-value earns nothing', () => {
    const [tree] = REVIEW_RUN;

    // sMAPE 13.77 -> 0.3115, R² -0.33 -> 0, Durbin-Watson 1.6 -> 0.8. The
    // p-value component is absent, so the total weight is 80, not 100.
    const score = calculateRankScore(tree, OLD_DEFAULT_WEIGHTS);

    expect(score).toBeCloseTo((0.3115 * 30 + 0 * 30 + 0.8 * 20) / 80, 4);
    // The old rule scored the missing p-value as a perfect 20 points: 0.453.
    expect(score).toBeLessThan(0.45);
  });

  it('fixed-weight composite: a missing Durbin-Watson is not scored as 2', () => {
    const noDw = { ...REVIEW_RUN[0], durbin_watson: undefined };

    expect(calculateRankScore(noDw, OLD_DEFAULT_WEIGHTS)).toBeCloseTo((0.3115 * 30) / 60, 4);
  });

  it('custom composite: the missing metric leaves numerator and denominator', () => {
    const ranked = rankModels([
      { ...REVIEW_RUN[1], max_p_value: 0.01 },
      { ...REVIEW_RUN[0], max_p_value: 0.4 },
      // Best RMSE of the three and no p-value at all.
      { ...holdoutModel('no_pvalues', { rmse: 40, mae: 30, smape: 11, rsq: 0.1, mda: 0.5 }, 1) },
    ]);

    const scores = computeCompositeScores(ranked, [
      { metric: 'test_rmse', weight: 50 },
      { metric: 'max_p_value', weight: 50 },
    ]);

    // Scored on RMSE alone, where it is the best of the three: 100, not the
    // 50 a missing p-value used to leave it with.
    expect(scores.no_pvalues).toBe(100);
    expect(scores.linear_reg).toBeGreaterThan(scores.decision_tree);
  });

  it('custom composite: a model with none of the metrics has no score', () => {
    const ranked = rankModels(REVIEW_RUN);

    expect(computeCompositeScores(ranked, [{ metric: 'max_p_value', weight: 100 }])).toEqual({});
  });

  it('names what the composite column is made of', () => {
    expect(
      describeCompositeWeights([
        { metric: 'test_rmse', weight: 30 },
        { metric: 'test_rsq', weight: 20 },
        { metric: 'max_vif', weight: 0 },
      ]),
    ).toBe('Composite: 60% Test RMSE, 40% Test R²');
  });
});

describe('one rule for the podium, Summary Statistics, the leaderboard and What-If / Optimise', () => {
  it('the leaderboard opens on the rank score, in the same order and with the same ranks', () => {
    const ranked = rankModels(HAND);

    expect(DEFAULT_LEADERBOARD_METRIC).toBe('rank_composite');
    const rows = buildLeaderboardRows(HAND, DEFAULT_LEADERBOARD_METRIC, { search: '', group: '' });
    expect(rows.map((r) => r.model_id)).toEqual(ranked.map((m) => m.model_id));
    expect(rows.map((r) => r.rank)).toEqual(ranked.map((m) => m.rank));
    expect(rows.map((r) => r.primaryValue)).toEqual(ranked.map((m) => m.rank_score));
  });

  it('the leaderboard keeps ranking each group among itself', () => {
    const stats = [
      tm('a', 10, 9, 30, 'north'),
      tm('b', 11, 7, 20, 'north'),
      tm('a', 100, 100, 100, 'south'),
      tm('b', 200, 200, 200, 'south'),
    ];

    const rows = buildLeaderboardRows(stats, DEFAULT_LEADERBOARD_METRIC, { search: '', group: '' });

    // north: a = (0 + 1 + 1) / 3, b = (1 + 0 + 0) / 3, so b leads.
    expect(rows.map((r) => `${r.group}:${r.model_id}:${r.rank}`)).toEqual([
      'north:b:1',
      'north:a:2',
      'south:a:1',
      'south:b:2',
    ]);
  });

  it('the What-If / Optimise default is the composite rank 1, not the lowest RMSE', () => {
    // HAND: 'a' has the lowest RMSE, 'b' is rank 1 on the composite.
    const result = {
      id: 'hand-run',
      name: 'hand run',
      timestamp: new Date(),
      outputs: [],
      stats: [],
      coefficients: [],
      modelStats: HAND,
      filterOptions: { workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [], years: [], months: [] },
      primaryMetric: 'rmse',
    } as unknown as WorkflowResult;
    useResultsStore.setState({ results: [result], activeResultId: 'hand-run' });
    try {
      // The filters useScoringContext passes.
      const ranked = useResultsStore.getState().getRankedModels({
        workflows: [], groups: [], models: [], modelTypes: [], modelGroups: [], splits: [], years: [], months: [],
        selectedVariables: [], excludeVariables: [], variableFilterMode: 'ANY', includeContains: '', excludeContains: '',
      });
      const available = ['a', 'b', 'c'];
      const types = { a: 'linear_reg', b: 'rand_forest', c: 'boost_tree' };

      expect(pickBestModelId(ranked, available, types, false)).toBe('b');
      expect(pickBestModelId(ranked, available, types, true)).toBe('b');
    } finally {
      useResultsStore.setState({ results: [], activeResultId: null });
    }
  });
});
