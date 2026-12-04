/**
 * Tests for the shared <ForecastActualsChart> (roadmap Phase 3, B3 / MD-D /
 * RP-C). Mocks react-plotly.js so the figure props are captured without the
 * Plotly canvas runtime.
 */
import { describe, it, expect, vi } from 'vitest';
import React from 'react';
import { render } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { OutputRow } from '../../../types/modelResults';

// Capture the props Plotly receives. SafePlot wraps react-plotly.js's default.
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

import { ForecastActualsChart } from '../ForecastActualsChart';

const rows: OutputRow[] = [
  { date: '2024-01-01', actuals: 10, fitted: 9.5, residuals: 0.5, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'train' },
  { date: '2024-01-02', actuals: 12, fitted: 11.8, residuals: 0.2, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'train' },
  { date: '2024-01-03', actuals: 11, fitted: 11.2, residuals: -0.2, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test' },
  { date: '2024-01-04', actuals: 13, fitted: 12.7, residuals: 0.3, model_id: 'm1', model: 'linear', wflow_id: 'w1', split: 'test' },
];

describe('ForecastActualsChart', () => {
  it('renders an empty-state (no Plot) when there are no outputs', () => {
    const { queryByTestId, getByRole } = render(
      <ForecastActualsChart outputs={[]} isDark />
    );
    expect(queryByTestId('plotly-chart')).toBeNull();
    expect(getByRole('status')).toBeInTheDocument();
  });

  it('emits a bold actual line + a fitted line + a glow shadow', () => {
    captured.value = null;
    const { getByTestId, getByRole } = render(<ForecastActualsChart outputs={rows} isDark />);
    expect(getByTestId('plotly-chart')).toBeInTheDocument();
    expect(getByRole('group')).toHaveClass('ipad-landscape-bleed');
    const legend = captured.value?.layout?.legend as { orientation?: string; y?: number } | undefined;
    expect(legend?.orientation).toBe('h');
    expect(legend?.y ?? 0).toBeLessThan(0);
    const data = (captured.value?.data ?? []) as Array<{ name?: string; legendrank?: number }>;
    const names = data.map((d) => d.name);
    expect(names).toContain('Actual');
    expect(names).toContain('_actual_shadow');
    // Actual is forced first in the legend.
    const actual = data.find((d) => d.name === 'Actual');
    expect(actual?.legendrank).toBe(-1);
  });

  it('shades the train/test split via layout shapes', () => {
    captured.value = null;
    render(<ForecastActualsChart outputs={rows} isDark />);
    const shapes = (captured.value?.layout?.shapes ?? []) as unknown[];
    // Two background rects + one boundary line.
    expect(shapes.length).toBe(3);
  });
});
