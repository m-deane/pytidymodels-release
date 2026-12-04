/**
 * Tests for <CVFoldChart> — both genuine-data modes.
 *
 * Mocks react-plotly.js (which SafePlot wraps) so the figure props are captured
 * without the Plotly canvas runtime. Locks in the honesty guarantee for the new
 * per-fold metric mode: one bar per REAL validation fold plus a mean reference
 * line — never a fabricated fold series.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import React from 'react';
import { render } from '@testing-library/react';
import '@testing-library/jest-dom';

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

import { CVFoldChart } from '../CVFoldChart';

type Trace = { name?: string; type?: string; x?: unknown[]; y?: number[]; mode?: string };

describe('CVFoldChart', () => {
  beforeEach(() => {
    captured.value = null;
  });

  it('renders an empty-state (no Plot) when neither folds nor foldMetrics are given', () => {
    const { queryByTestId, getByText } = render(<CVFoldChart />);
    expect(queryByTestId('plotly-chart')).toBeNull();
    expect(getByText(/No fold data available/i)).toBeInTheDocument();
  });

  describe('per-fold metric mode', () => {
    it('emits one bar per genuine fold + a mean reference line', () => {
      const { getByTestId } = render(
        <CVFoldChart
          foldMetrics={[
            { fold: 'Fold 1', value: 1.2 },
            { fold: 'Fold 2', value: 0.9 },
            { fold: 'Fold 3', value: 1.5 },
          ]}
          foldMetricLabel="RMSE"
        />,
      );
      expect(getByTestId('plotly-chart')).toBeInTheDocument();

      const data = (captured.value?.data ?? []) as Trace[];
      const bar = data.find((d) => d.type === 'bar');
      const mean = data.find((d) => d.type === 'scatter');

      // The bar trace carries exactly the three real per-fold values (no extra
      // synthesised folds, no averaging away of the per-fold detail).
      expect(bar?.y).toEqual([1.2, 0.9, 1.5]);
      expect(bar?.x).toEqual(['Fold 1', 'Fold 2', 'Fold 3']);
      expect(bar?.name).toBe('RMSE');

      // The mean line is flat at the arithmetic mean of the real values.
      const expectedMean = (1.2 + 0.9 + 1.5) / 3;
      expect(mean?.mode).toBe('lines');
      expect(mean?.y).toEqual([expectedMean, expectedMean, expectedMean]);
    });

    it('labels numeric folds as "Fold N"', () => {
      render(
        <CVFoldChart foldMetrics={[{ fold: 1, value: 2 }, { fold: 2, value: 3 }]} />,
      );
      const data = (captured.value?.data ?? []) as Trace[];
      const bar = data.find((d) => d.type === 'bar');
      expect(bar?.x).toEqual(['Fold 1', 'Fold 2']);
    });

    it('makes room for a dated fold label and keeps the hover name on one line', () => {
      render(
        <CVFoldChart
          foldMetrics={[
            { fold: 'Fold 1<br>2024-01-01 to 2024-03-31', value: 2 },
            { fold: 'Fold 2<br>2024-04-01 to 2024-06-30', value: 3 },
          ]}
        />,
      );
      const data = (captured.value?.data ?? []) as Array<Trace & { customdata?: string[] }>;
      const bar = data.find((d) => d.type === 'bar');
      expect(bar?.customdata).toEqual([
        'Fold 1, 2024-01-01 to 2024-03-31',
        'Fold 2, 2024-04-01 to 2024-06-30',
      ]);
      const margin = captured.value?.layout?.margin as { b: number };
      expect(margin.b).toBeGreaterThan(70);
    });

    it('prefers per-fold metric mode over time-series mode when both are passed', () => {
      render(
        <CVFoldChart
          foldMetrics={[{ fold: 'Fold 1', value: 0.5 }]}
          folds={[{ fold: 1, dates: ['2024-01-01'], actual: [1], predicted: [1.1] }]}
        />,
      );
      const data = (captured.value?.data ?? []) as Trace[];
      // The metric (bar) trace wins; the time-series "Actuals"/"Fold 1" line
      // traces are NOT emitted.
      expect(data.some((d) => d.type === 'bar')).toBe(true);
      expect(data.some((d) => d.name === 'Actuals')).toBe(false);
    });
  });

  describe('time-series mode (existing contract preserved)', () => {
    it('emits a dashed actuals line + one line per fold', () => {
      render(
        <CVFoldChart
          folds={[
            { fold: 1, dates: ['2024-01-01', '2024-01-02'], actual: [1, 2], predicted: [1.1, 1.9] },
            { fold: 2, dates: ['2024-01-03', '2024-01-04'], actual: [3, 4], predicted: [3.2, 3.9] },
          ]}
        />,
      );
      const data = (captured.value?.data ?? []) as Trace[];
      const names = data.map((d) => d.name);
      expect(names).toContain('Actuals');
      expect(names).toContain('Fold 1');
      expect(names).toContain('Fold 2');
    });
  });
});
