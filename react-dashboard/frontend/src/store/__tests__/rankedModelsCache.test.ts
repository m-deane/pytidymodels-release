/**
 * PERF regression: getRankedModels() memoizes its filter + sort + rank pass.
 *
 * getRankedModels is called on every render of ModelComparisonTabNew and
 * WhatIfPanel. It now returns a STABLE array reference while the active result,
 * and the applied filters are unchanged — so a re-render
 * or sort click does not re-rank from scratch (and downstream useMemo identity
 * checks short-circuit). Any mutation of the result set invalidates the cache.
 *
 * These tests pin both halves of the contract:
 *   - cache HIT: identical inputs → same reference, correct content.
 *   - cache MISS / invalidation: different filters, different active result,
 *     and addResult/removeResult/clearResults each return fresh, correct data.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { useResultsStore, _resetRankedModelsCacheForTests } from '../resultsStore';
import type { WorkflowResult, ModelStats } from '../../types/modelResults';

function mkStat(id: string, rmse: number, rsq: number): ModelStats {
  return {
    model_id: id,
    model: 'linear_reg',
    wflow_id: `wf_${id}`,
    test_rmse: rmse,
    test_rmse_provenance: 'holdout',
    test_rsq: rsq,
    test_rsq_provenance: 'holdout',
    test_smape: 5,
    test_smape_provenance: 'holdout',
    durbin_watson: 2,
    max_p_value: 0.01,
  };
}

function mkResult(id: string, stats: ModelStats[]): WorkflowResult {
  return {
    id,
    name: id,
    timestamp: new Date(),
    outputs: [],
    coefficients: [],
    stats: [],
    modelStats: stats,
    config: { cvFolds: 0, tuningMethod: 'none', metrics: ['rmse'] },
    filterOptions: {
      workflows: [],
      groups: [],
      models: [],
      modelTypes: [],
      modelGroups: [],
      splits: [],
    },
  };
}

describe('getRankedModels memo cache', () => {
  beforeEach(() => {
    useResultsStore.getState().clearResults();
    _resetRankedModelsCacheForTests();
  });

  it('returns a stable reference for identical inputs (cache hit)', () => {
    const result = mkResult('r1', [
      mkStat('a', 10, 0.9),
      mkStat('b', 20, 0.5),
    ]);
    useResultsStore.getState().addResult(result);

    const first = useResultsStore.getState().getRankedModels({});
    const second = useResultsStore.getState().getRankedModels({});

    expect(second).toBe(first); // same array reference, not just deep-equal
    expect(first).toHaveLength(2);
    // The lower test RMSE ranks 'a' first.
    expect(first[0].model_id).toBe('a');
    expect(first[0].rank).toBe(1);
  });

  it('returns a fresh reference when the filters change (cache miss)', () => {
    useResultsStore.getState().addResult(
      mkResult('r1', [mkStat('a', 10, 0.9), mkStat('b', 20, 0.5)])
    );

    const base = useResultsStore.getState().getRankedModels({});
    const filtered = useResultsStore.getState().getRankedModels({ workflows: ['wf_b'] });

    expect(filtered).not.toBe(base);
    expect(filtered.map((m) => m.model_id)).toEqual(['b']);
  });

  it("ranks on the shared rank score, whatever the run's primary metric", () => {
    // 'a' has the lower RMSE, 'b' the higher R². R² takes no part in the rank.
    const stats = [mkStat('a', 10, 0.5), mkStat('b', 20, 0.9)];
    useResultsStore.getState().addResult({ ...mkResult('r1', stats), primaryMetric: 'r_squared' });

    const ranked = useResultsStore.getState().getRankedModels({});

    expect(ranked.map((m) => m.model_id)).toEqual(['a', 'b']);
    expect(ranked[0].rank_metric).toBe('composite_test');
  });

  it('invalidates the cache when a new result is added', () => {
    useResultsStore.getState().addResult(
      mkResult('r1', [mkStat('a', 10, 0.9)])
    );
    const firstRanked = useResultsStore.getState().getRankedModels({});
    expect(firstRanked).toHaveLength(1);

    // Adding a result switches activeResultId AND mutates the result set.
    useResultsStore.getState().addResult(
      mkResult('r2', [mkStat('x', 1, 0.99), mkStat('y', 2, 0.98)])
    );
    const afterAdd = useResultsStore.getState().getRankedModels({});

    expect(afterAdd).not.toBe(firstRanked);
    expect(afterAdd).toHaveLength(2);
    expect(afterAdd.map((m) => m.model_id).sort()).toEqual(['x', 'y']);
  });

  it('returns the new active result after setActiveResult', () => {
    useResultsStore.getState().addResult(
      mkResult('r1', [mkStat('a', 10, 0.9)])
    );
    useResultsStore.getState().addResult(
      mkResult('r2', [mkStat('x', 1, 0.99), mkStat('y', 2, 0.98)])
    );

    // Prime cache on r2 (current active), then switch back to r1.
    useResultsStore.getState().getRankedModels({});
    useResultsStore.getState().setActiveResult('r1');
    const r1Ranked = useResultsStore.getState().getRankedModels({});

    expect(r1Ranked).toHaveLength(1);
    expect(r1Ranked[0].model_id).toBe('a');
  });

  it('returns an empty array after clearResults', () => {
    useResultsStore.getState().addResult(
      mkResult('r1', [mkStat('a', 10, 0.9)])
    );
    useResultsStore.getState().getRankedModels({});
    useResultsStore.getState().clearResults();

    const ranked = useResultsStore.getState().getRankedModels({});
    expect(ranked).toHaveLength(0);
  });
});
