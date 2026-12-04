/**
 * Tests for <CalibrationChart> (UI redesign residual R1).
 * Mocks react-plotly.js so the figure props are captured without the Plotly
 * canvas runtime. Locks in the honesty guarantees: one curve per model from REAL
 * coverage records, a y=x perfect-calibration reference, and an explicit
 * empty-state when no usable calibration data is present.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import React from 'react';
import { render } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { CalibrationRecord } from '../CalibrationChart';
// R1 contract: the chart must accept the canonical result-payload type verbatim.
import type { CalibrationRecord as PayloadCalibrationRecord } from '../../../types/modelResults';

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

import { CalibrationChart } from '../CalibrationChart';

type Trace = { name?: string; x?: number[]; y?: number[]; mode?: string };

const records: CalibrationRecord[] = [
  { model_id: 'lr', alpha: 0.1, nominal_coverage: 0.9, coverage: 0.88, interval_width: 3.2, winkler_score: 4.1, n: 24 },
  { model_id: 'lr', alpha: 0.2, nominal_coverage: 0.8, coverage: 0.79, interval_width: 2.4, winkler_score: 3.0, n: 24 },
  { model_id: 'rf', alpha: 0.1, nominal_coverage: 0.9, coverage: 0.95, interval_width: 5.0, winkler_score: 5.5, n: 24 },
  { model_id: 'rf', alpha: 0.2, nominal_coverage: 0.8, coverage: 0.84, interval_width: 4.0, winkler_score: 4.2, n: 24 },
];

describe('CalibrationChart', () => {
  beforeEach(() => {
    captured.value = null;
  });

  it('renders an empty-state (no Plot) when there are no records', () => {
    const { queryByTestId, getByRole } = render(
      <CalibrationChart records={[]} isDark />
    );
    expect(queryByTestId('plotly-chart')).toBeNull();
    expect(getByRole('status')).toBeInTheDocument();
  });

  it('renders an empty-state when every coverage is null (no fabrication)', () => {
    const nullCov: CalibrationRecord[] = [
      { model_id: 'lr', alpha: 0.1, nominal_coverage: 0.9, coverage: null, n: 0 },
    ];
    const { queryByTestId } = render(<CalibrationChart records={nullCov} isDark />);
    expect(queryByTestId('plotly-chart')).toBeNull();
  });

  it('plots one curve per model plus a y=x reference line', () => {
    render(<CalibrationChart records={records} isDark />);
    const data = (captured.value?.data ?? []) as Trace[];
    // 2 model curves + 1 perfect-calibration diagonal.
    expect(data.length).toBe(3);
    const names = data.map((t) => t.name);
    expect(names).toContain('lr');
    expect(names).toContain('rf');
    expect(names).toContain('Perfect calibration');
  });

  it('uses real coverage values (no interpolation) on the curve', () => {
    render(<CalibrationChart records={records} isDark />);
    const data = (captured.value?.data ?? []) as Trace[];
    const lr = data.find((t) => t.name === 'lr');
    expect(lr).toBeTruthy();
    // Sorted by nominal ascending: 0.8 then 0.9 → coverage 0.79 then 0.88.
    expect(lr?.x).toEqual([0.8, 0.9]);
    expect(lr?.y).toEqual([0.79, 0.88]);
  });

  it('formats the axes as percentages', () => {
    render(<CalibrationChart records={records} isDark />);
    const layout = captured.value?.layout as Record<string, { tickformat?: string }>;
    expect(layout.xaxis?.tickformat).toBe('.0%');
    expect(layout.yaxis?.tickformat).toBe('.0%');
  });

  it('does NOT zero-fill: a null-coverage point is dropped, valid points stay', () => {
    // Same model, one valid record and one with null coverage. The null point
    // must vanish (not become y=0), leaving a single-point curve from real data.
    const partial: CalibrationRecord[] = [
      { model_id: 'lr', alpha: 0.1, nominal_coverage: 0.9, coverage: 0.88, n: 24 },
      { model_id: 'lr', alpha: 0.2, nominal_coverage: 0.8, coverage: null, n: 24 },
    ];
    render(<CalibrationChart records={partial} isDark />);
    const data = (captured.value?.data ?? []) as Trace[];
    const lr = data.find((t) => t.name === 'lr');
    expect(lr).toBeTruthy();
    // Only the real (0.9, 0.88) point survives; no fabricated (0.8, 0) point.
    expect(lr?.x).toEqual([0.9]);
    expect(lr?.y).toEqual([0.88]);
    expect(lr?.y).not.toContain(0);
  });

  it('accepts the canonical result-payload CalibrationRecord type verbatim', () => {
    // Binds the chart contract to the backend-emitted shape in modelResults.ts.
    // If that type drifts from what the chart consumes, this stops compiling.
    const payload: PayloadCalibrationRecord[] = [
      { model_id: 'lr | linear_reg', wflow_id: 'lr', alpha: 0.1, nominal_coverage: 0.9, coverage: 0.857, interval_width: 1.94, winkler_score: 2.41, n: 28 },
      { model_id: 'lr | linear_reg', wflow_id: 'lr', alpha: 0.2, nominal_coverage: 0.8, coverage: 0.785, interval_width: 1.52, winkler_score: 2.1, n: 28 },
    ];
    render(<CalibrationChart records={payload} isDark />);
    const data = (captured.value?.data ?? []) as Trace[];
    const curve = data.find((t) => t.name === 'lr | linear_reg');
    expect(curve).toBeTruthy();
    // Real coverage values, sorted by nominal ascending — no interpolation.
    expect(curve?.x).toEqual([0.8, 0.9]);
    expect(curve?.y).toEqual([0.785, 0.857]);
  });
});
