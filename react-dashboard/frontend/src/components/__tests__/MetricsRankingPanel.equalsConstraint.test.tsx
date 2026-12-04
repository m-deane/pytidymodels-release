/**
 * Regression test: the '=' constraint operator must flag models whose
 * metric value equals the threshold, matching the rendered UI copy
 * "{N} models violate {metric} = {threshold}" and the direct-comparison
 * pattern used by every other operator ('>', '<', '>=', '<='). Previously
 * the '=' branch used `Math.abs(val - threshold) > 1e-9`, which flagged
 * models that do NOT equal the threshold and excluded the one that does.
 */

import { describe, it, expect, vi } from 'vitest';
import { render } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  MetricsRankingPanel,
  type MetricConstraint,
} from '../dashboard/MetricsRankingPanel';
import type { ModelStats, RankedModel } from '../../types/modelResults';

function makeModel(id: string, test_rmse: number): RankedModel {
  return {
    model_id: id,
    model: id,
    wflow_id: id,
    test_rmse,
    rank: 1,
    rank_score: 0,
  } as RankedModel;
}

const modelStats: ModelStats[] = [
  { model_id: 'a', model: 'a', wflow_id: 'a', test_rmse: 5 },
  { model_id: 'b', model: 'b', wflow_id: 'b', test_rmse: 6 },
  { model_id: 'c', model: 'c', wflow_id: 'c', test_rmse: 7 },
];

const rankedModels: RankedModel[] = [
  makeModel('a', 5),
  makeModel('b', 6),
  makeModel('c', 7),
];

const equalsConstraint: MetricConstraint = {
  id: 'c_1',
  metric: 'test_rmse',
  operator: '=',
  threshold: 5,
  enabled: true,
};

function renderPanel(constraints: MetricConstraint[], onConstraintViolators: (ids: string[]) => void) {
  return render(
    <MetricsRankingPanel
      modelStats={modelStats}
      onFilterChange={vi.fn()}
      selectedMetrics={[]}
      onSelectedMetricsChange={vi.fn()}
      customWeights={[]}
      onWeightChange={vi.fn()}
      onAddWeight={vi.fn()}
      onRemoveWeight={vi.fn()}
      customRankingEnabled={false}
      onCustomRankingEnabledChange={vi.fn()}
      constraints={constraints}
      onConstraintsChange={vi.fn()}
      rankedModels={rankedModels}
      onConstraintViolators={onConstraintViolators}
    />
  );
}

describe('MetricsRankingPanel — "=" constraint operator (equality-is-violation)', () => {
  it('flags only the model whose metric value equals the threshold', () => {
    const onConstraintViolators = vi.fn();
    renderPanel([equalsConstraint], onConstraintViolators);

    const lastCallArgs = onConstraintViolators.mock.calls.at(-1)?.[0] as string[];
    expect(lastCallArgs).toEqual(['a']);
    expect(lastCallArgs).not.toContain('b');
    expect(lastCallArgs).not.toContain('c');
  });

  it('matches the direct-comparison pattern of the other operators (e.g. ">")', () => {
    const onConstraintViolators = vi.fn();
    renderPanel(
      [{ ...equalsConstraint, id: 'c_2', operator: '>', threshold: 5 }],
      onConstraintViolators
    );

    const lastCallArgs = onConstraintViolators.mock.calls.at(-1)?.[0] as string[];
    expect(lastCallArgs.sort()).toEqual(['b', 'c']);
  });
});
