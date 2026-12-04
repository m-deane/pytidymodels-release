/**
 * M-S3: Snapshot tests for components/visualizations/*.
 *
 * Mocks `react-plotly.js` and snapshots the pre-hydration `{ data, layout,
 * config }` props each visualization emits.
 */
import { describe, it, expect, vi } from 'vitest';
import React from 'react';
import { render } from '@testing-library/react';

const captured: { value: unknown } = { value: null };
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: (props: unknown) => {
    captured.value = props;
    return React.createElement('div', { 'data-testid': 'plotly-chart' });
  },
}));

import { ALEPlot, CategoricalALEPlot } from '../../../components/visualizations/ALEPlot';
import { ICEPlot, CenteredICEPlot } from '../../../components/visualizations/ICEPlot';
import { PDPPlot } from '../../../components/visualizations/PDPPlot';

function snap(name: string, element: React.ReactElement): void {
  captured.value = null;
  render(element);
  expect(captured.value, `Viz "${name}" did not render a Plot`).toBeTruthy();
  const clean = JSON.parse(
    JSON.stringify(captured.value, (_k, v) =>
      typeof v === 'function' ? '[Function]' : v,
    ),
  );
  expect(clean).toMatchSnapshot();
}

describe('M-S3: components/visualizations/* pre-hydration snapshots', () => {
  it('ALEPlot — continuous feature', () => {
    snap(
      'ALEPlot',
      <ALEPlot
        data={{
          feature: 'x1',
          bins: [0, 1, 2, 3, 4],
          aleValues: [0, 0.2, 0.4, 0.3, 0.1],
          binCounts: [5, 5, 5, 5, 5],
        }}
        theme="dark"
      />,
    );
  });

  it('ALEPlot — with confidence interval', () => {
    snap(
      'ALEPlot:with-CI',
      <ALEPlot
        data={{
          feature: 'x1',
          bins: [0, 1, 2, 3],
          aleValues: [0, 0.3, 0.5, 0.2],
          confidenceInterval: {
            lower: [-0.1, 0.2, 0.4, 0.1],
            upper: [0.1, 0.4, 0.6, 0.3],
          },
        }}
        showConfidenceInterval
      />,
    );
  });

  it('CategoricalALEPlot', () => {
    snap(
      'CategoricalALEPlot',
      <CategoricalALEPlot
        data={{
          feature: 'region',
          categories: ['US', 'EU', 'APAC'],
          aleValues: [0.1, -0.2, 0.4],
          counts: [100, 80, 60],
        }}
      />,
    );
  });

  it('ICEPlot', () => {
    snap(
      'ICEPlot',
      <ICEPlot
        feature="x1"
        iceLines={[
          { instanceId: '1', values: [0, 1, 2], predictions: [0.1, 0.5, 0.9] },
          { instanceId: '2', values: [0, 1, 2], predictions: [0.2, 0.6, 1.0] },
        ]}
        pdpLine={{ values: [0, 1, 2], predictions: [0.15, 0.55, 0.95] }}
      />,
    );
  });

  it('CenteredICEPlot', () => {
    snap(
      'CenteredICEPlot',
      <CenteredICEPlot
        feature="x1"
        iceLines={[
          { instanceId: '1', values: [0, 1, 2], predictions: [0.1, 0.5, 0.9] },
          { instanceId: '2', values: [0, 1, 2], predictions: [0.2, 0.6, 1.0] },
        ]}
      />,
    );
  });

  it('PDPPlot — continuous feature', () => {
    snap(
      'PDPPlot',
      <PDPPlot
        data={[
          {
            feature: 'x1',
            values: [0, 1, 2, 3],
            pdpValues: [0.1, 0.3, 0.6, 0.9],
          },
        ]}
        theme="dark"
      />,
    );
  });
});
