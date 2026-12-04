/**
 * Trace-cap regression for <ForecastActualsChart> (perf opt: cap Plotly fitted
 * traces to top-N instead of N+2 unbounded traces for N selected models).
 *
 * Plotly degrades sharply past ~50 traces, so when hundreds of models are
 * selected the chart must NOT push one trace per model. The guarantees verified
 * here:
 *
 *   1. With ~100 selected models the rendered trace count is bounded to
 *      cap + 2 (the actuals line + its glow shadow are always drawn on top of
 *      the capped slice of fitted lines), NOT N + 2.
 *   2. The "top N of M" affordance (banner) is present so the remaining models
 *      are never silently dropped — only deferred behind a control.
 *   3. A small selection (<= cap) renders every model with no banner and no
 *      capping (cap is inert below the threshold).
 *
 * This is the companion to ForecastActualsChart.test.tsx and reuses the same
 * react-plotly.js capture mock so the figure's `data` (the trace array) can be
 * asserted without the Plotly canvas runtime.
 */
import { describe, it, expect, vi } from 'vitest';
import React from 'react';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { OutputRow } from '../../../types/modelResults';

// Capture the props Plotly receives. SafePlot wraps react-plotly.js's default.
// The most recent (committed) render's props remain in `captured.value`.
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

import { ForecastActualsChart, DEFAULT_MAX_MODEL_TRACES } from '../ForecastActualsChart';

/**
 * Build N models × 4 rows each (2 train + 2 test). Each model has a distinct
 * test residual so the chart's best-first RMSE ranking is well-defined.
 */
function makeOutputs(nModels: number): OutputRow[] {
  const rows: OutputRow[] = [];
  for (let m = 0; m < nModels; m++) {
    const modelId = `model_${String(m).padStart(3, '0')}`;
    // Larger model index → larger residual magnitude → worse (later) rank.
    const resid = 0.1 + m * 0.01;
    rows.push(
      { date: '2024-01-01', actuals: 10, fitted: 9.5, residuals: 0.5, model_id: modelId, model: modelId, wflow_id: `w${m}`, split: 'train' },
      { date: '2024-01-02', actuals: 12, fitted: 11.8, residuals: 0.2, model_id: modelId, model: modelId, wflow_id: `w${m}`, split: 'train' },
      { date: '2024-01-03', actuals: 11, fitted: 11.2, residuals: resid, model_id: modelId, model: modelId, wflow_id: `w${m}`, split: 'test' },
      { date: '2024-01-04', actuals: 13, fitted: 12.7, residuals: resid, model_id: modelId, model: modelId, wflow_id: `w${m}`, split: 'test' },
    );
  }
  return rows;
}

function modelIds(n: number): string[] {
  return Array.from({ length: n }, (_, m) => `model_${String(m).padStart(3, '0')}`);
}

describe('ForecastActualsChart trace cap', () => {
  it('caps rendered traces at cap + 2 for ~100 selected models (not N + 2)', () => {
    captured.value = null;
    const N = 100;
    render(
      <ForecastActualsChart
        outputs={makeOutputs(N)}
        selectedModels={modelIds(N)}
        isDark
      />,
    );

    const data = (captured.value?.data ?? []) as Array<{ name?: string }>;
    const total = data.length;

    // Hard ceiling: capped fitted lines + actuals line + glow shadow.
    const cap = DEFAULT_MAX_MODEL_TRACES;
    expect(total).toBeLessThanOrEqual(cap + 2);
    // And it must be far below the un-capped N + 2 (= 102) it would be otherwise.
    expect(total).toBeLessThan(N + 2);

    // The actuals overlay (line + glow) is always present on top of the cap.
    const names = data.map((d) => d.name);
    expect(names).toContain('Actual');
    expect(names).toContain('_actual_shadow');

    // Exactly `cap` model (fitted) traces survive — the two non-model traces are
    // the actual line and its shadow.
    const modelTraces = data.filter((d) => d.name !== 'Actual' && d.name !== '_actual_shadow');
    expect(modelTraces.length).toBe(cap);
  });

  it('shows the "top N of M" cap affordance when capped', () => {
    render(
      <ForecastActualsChart
        outputs={makeOutputs(100)}
        selectedModels={modelIds(100)}
        isDark
      />,
    );
    // The visible "showing top N of M" banner + its raise-the-cap controls.
    expect(screen.getByTestId('forecast-trace-cap-banner')).toBeInTheDocument();
    expect(screen.getByTestId('forecast-trace-cap-show-more')).toBeInTheDocument();
    expect(screen.getByTestId('forecast-trace-cap-show-all')).toBeInTheDocument();
    // Banner text surfaces both the shown count and the full total.
    const banner = screen.getByTestId('forecast-trace-cap-banner');
    expect(banner).toHaveTextContent(/Showing top/i);
    expect(banner).toHaveTextContent(String(DEFAULT_MAX_MODEL_TRACES)); // top N
    expect(banner).toHaveTextContent('100'); // of M
  });

  it('does not cap (no banner) when the selection is at or below the cap', () => {
    captured.value = null;
    const N = 5; // well below DEFAULT_MAX_MODEL_TRACES
    render(
      <ForecastActualsChart
        outputs={makeOutputs(N)}
        selectedModels={modelIds(N)}
        isDark
      />,
    );
    const data = (captured.value?.data ?? []) as Array<{ name?: string }>;
    const modelTraces = data.filter((d) => d.name !== 'Actual' && d.name !== '_actual_shadow');
    // Every selected model rendered — nothing deferred.
    expect(modelTraces.length).toBe(N);
    // No cap affordance for a small, fully-rendered selection.
    expect(screen.queryByTestId('forecast-trace-cap-banner')).toBeNull();
  });
});
