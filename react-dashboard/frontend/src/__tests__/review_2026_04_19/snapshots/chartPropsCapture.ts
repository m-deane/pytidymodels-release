/**
 * Test helper for M-S3 snapshot tests.
 *
 * Mocks `react-plotly.js` so we can capture the `{ data, layout, config }`
 * props every chart renders with, without requiring a real canvas. Tests
 * call `captureChartProps(<Chart {...props} />)` and snapshot the returned
 * object.
 */
import React, { type ReactElement } from 'react';
import { render } from '@testing-library/react';
import { vi } from 'vitest';

export interface CapturedChartProps {
  data: unknown;
  layout: unknown;
  config?: unknown;
}

/**
 * Install a mock for react-plotly.js that stores its last-received props
 * on a module-scoped variable. Must be called once before any test in the
 * file (Vitest's `vi.mock` hoists so we wire the mock at import time; the
 * helper just exposes the captured props).
 */
const captured: { value: CapturedChartProps | null } = { value: null };

export function setLastProps(p: CapturedChartProps): void {
  captured.value = p;
}

export function getLastProps(): CapturedChartProps {
  if (!captured.value) {
    throw new Error(
      'chartPropsCapture: no props captured yet. Did the component render Plot?',
    );
  }
  return captured.value;
}

export function resetProps(): void {
  captured.value = null;
}

/**
 * Render a chart component and return the `{ data, layout, config }` props
 * that reached the mocked `<Plot>`. Asserts something was captured.
 */
export function captureChartProps(element: ReactElement): CapturedChartProps {
  resetProps();
  render(element);
  return getLastProps();
}

/** Stable JSON-serializable projection for snapshots. Strips React-specific
 *  fields that would churn without adding signal (e.g. `key`/functions). */
export function stableProjection(props: CapturedChartProps): unknown {
  return JSON.parse(
    JSON.stringify(props, (_k, v) => {
      if (typeof v === 'function') return '[Function]';
      if (v instanceof Error) return v.message;
      return v;
    }),
  );
}

// Helper used inside vi.mock factories to build the fake Plot component.
// Exported so every snapshot test can share the same mock body.
export function createPlotMock() {
  return {
    __esModule: true,
    default: (props: CapturedChartProps) => {
      setLastProps(props);
      return React.createElement('div', {
        'data-testid': 'plotly-chart',
        'data-trace-count': Array.isArray(props.data) ? props.data.length : 0,
      });
    },
  };
}

// Re-export vi.mock boilerplate so tests can just import { installPlotlyMock }.
export function installPlotlyMock(): void {
  // Tests should call `vi.mock('react-plotly.js', () => createPlotMock())`
  // directly at the top of the file — vi.mock is hoisted and must be in the
  // test file, not inside a helper. This function is a no-op placeholder
  // kept for forwards compat.
  void vi;
}
