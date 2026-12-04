/**
 * Tests for <PerGroupErrorChart> (UI redesign deferral 4, data-gated).
 * Mocks react-plotly.js so the figure props are captured without the Plotly
 * canvas runtime. Locks in the honesty guarantees: one real bar per
 * (model, group) value, no zero-fill for missing values, and an explicit
 * empty-state when the run is not grouped.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import React from 'react';
import { render } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { RankedModel } from '../../../types/modelResults';

const captured: { value: { data?: unknown[]; layout?: Record<string, unknown> } | null } = {
  value: null,
};
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: (props: { data?: unknown[]; layout?: Record<string, unknown> }) => {
    captured.value = props;
    return React.createElement('div', { 'data-testid': 'plotly-chart' });
  },
}));

import { PerGroupErrorChart } from '../PerGroupErrorChart';

type Bar = { name?: string; x?: string[]; y?: number[]; type?: string };

function model(overrides: Partial<RankedModel>): RankedModel {
  return {
    model_id: 'm',
    model: 'linear_reg',
    wflow_id: 'w',
    rank: 1,
    rank_score: 0,
    ...overrides,
  } as RankedModel;
}

// Two models across two groups, each with a real test_rmse.
const grouped: RankedModel[] = [
  model({ model_id: 'lr::DE', model: 'linear_reg', wflow_id: 'w1', group: 'Germany', test_rmse: 184.8 }),
  model({ model_id: 'rf::DE', model: 'rand_forest', wflow_id: 'w2', group: 'Germany', test_rmse: 235.3 }),
  model({ model_id: 'lr::IT', model: 'linear_reg', wflow_id: 'w1', group: 'Italy', test_rmse: 120.1 }),
  model({ model_id: 'rf::IT', model: 'rand_forest', wflow_id: 'w2', group: 'Italy', test_rmse: 150.9 }),
];

describe('PerGroupErrorChart', () => {
  beforeEach(() => {
    captured.value = null;
  });

  it('renders an empty-state (no Plot) when the run is not grouped', () => {
    const ungrouped = [model({ model_id: 'lr', test_rmse: 10 })];
    const { queryByTestId, getByRole } = render(
      <PerGroupErrorChart models={ungrouped} metric="rmse" split="test" isDark />
    );
    expect(queryByTestId('plotly-chart')).toBeNull();
    expect(getByRole('status')).toBeInTheDocument();
  });

  it('emits one grouped-bar trace per model, keyed by group on the x-axis', () => {
    const { getByTestId } = render(
      <PerGroupErrorChart models={grouped} metric="rmse" split="test" isDark />
    );
    expect(getByTestId('plotly-chart')).toBeInTheDocument();
    const data = (captured.value?.data ?? []) as Bar[];
    expect(data).toHaveLength(2);
    const lr = data.find((d) => d.name === 'linear_reg');
    const rf = data.find((d) => d.name === 'rand_forest');
    expect(lr?.type).toBe('bar');
    // Groups are sorted alphabetically: Germany, Italy.
    expect(lr?.x).toEqual(['Germany', 'Italy']);
    expect(lr?.y).toEqual([184.8, 120.1]);
    expect(rf?.y).toEqual([235.3, 150.9]);
    expect(captured.value?.layout?.barmode).toBe('group');
  });

  it('omits (never zero-fills) groups with no real value for a model', () => {
    // rand_forest has no value for Italy -> Italy bar must be absent, not 0.
    const sparse: RankedModel[] = [
      model({ model: 'linear_reg', wflow_id: 'w1', group: 'Germany', test_rmse: 184.8 }),
      model({ model: 'rand_forest', wflow_id: 'w2', group: 'Germany', test_rmse: 235.3 }),
      model({ model: 'linear_reg', wflow_id: 'w1', group: 'Italy', test_rmse: 120.1 }),
      model({ model: 'rand_forest', wflow_id: 'w2', group: 'Italy', test_rmse: undefined }),
    ];
    render(<PerGroupErrorChart models={sparse} metric="rmse" split="test" isDark />);
    const data = (captured.value?.data ?? []) as Bar[];
    const rf = data.find((d) => d.name === 'rand_forest');
    expect(rf?.x).toEqual(['Germany']);
    expect(rf?.y).toEqual([235.3]);
    expect(rf?.y).not.toContain(0);
  });

  it('reads the selected split + metric (train_mae) from the rows', () => {
    const rows: RankedModel[] = [
      model({ model: 'linear_reg', group: 'Germany', train_mae: 42 }),
      model({ model: 'linear_reg', group: 'Italy', train_mae: 17 }),
    ];
    render(<PerGroupErrorChart models={rows} metric="mae" split="train" isDark />);
    const data = (captured.value?.data ?? []) as Bar[];
    const lr = data.find((d) => d.name === 'linear_reg');
    expect(lr?.y).toEqual([42, 17]);
  });

  it('falls back to an empty-state when grouped rows lack the selected metric', () => {
    const noMetric: RankedModel[] = [
      model({ model: 'linear_reg', group: 'Germany', test_rmse: 1 }),
      model({ model: 'linear_reg', group: 'Italy', test_rmse: 2 }),
    ];
    const { queryByTestId, getByRole } = render(
      // request smape which these rows do not carry
      <PerGroupErrorChart models={noMetric} metric="smape" split="test" isDark />
    );
    expect(queryByTestId('plotly-chart')).toBeNull();
    expect(getByRole('status')).toBeInTheDocument();
  });
});
