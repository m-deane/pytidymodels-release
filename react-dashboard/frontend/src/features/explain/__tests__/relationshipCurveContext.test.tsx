/**
 * A relationship curve names what it predicts, shows where the data is and
 * carries the server's caveats.
 *
 * Before: the PDP y-axis read "Partial Dependence" and the ICE y-axis
 * "Prediction" whatever the outcome, no plot showed the observed feature
 * values, and nothing warned about a feature that moves with another input.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import React from 'react';
import { render } from '@testing-library/react';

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

import { ICEPlot } from '../../../components/visualizations/ICEPlot';
import { SimplePDPPlot } from '../../../components/visualizations/PDPPlot';
import { rugLayout, rugTrace, rugValues } from '../../../components/visualizations/rug';
import {
  relationshipAxisTitles,
  relationshipCaveats,
  relationshipRugNote,
} from '../relationshipHelpers';

type Trace = { yaxis?: string; x?: number[]; name?: string };
type Axis = { title?: unknown; domain?: number[]; visible?: boolean };

const axisTitle = (axis: Axis | undefined) =>
  typeof axis?.title === 'string' ? axis.title : (axis?.title as { text?: string })?.text;

describe('relationshipAxisTitles', () => {
  it('names the outcome on the y-axis and the feature on the x-axis', () => {
    expect(relationshipAxisTitles('PDP', 'price', 'sales')).toEqual({
      x: 'price',
      y: 'Average predicted sales',
    });
    expect(relationshipAxisTitles('ICE', 'price', 'sales').y).toBe('Predicted sales');
    expect(relationshipAxisTitles('ALE', 'price', 'sales').y).toBe('Change in predicted sales');
  });

  it('falls back to plain words when the outcome is not known', () => {
    expect(relationshipAxisTitles('PDP', 'price', null).y).toBe('Average prediction');
    expect(relationshipAxisTitles('ICE', 'price', ' ').y).toBe('Prediction');
    expect(relationshipAxisTitles('ALE', 'price').y).toBe('Accumulated Local Effect');
  });
});

describe('rug helpers', () => {
  it('keeps finite values only and draws nothing without them', () => {
    expect(rugValues([1, null, Number.NaN, 3])).toEqual([1, 3]);
    expect(rugTrace('price', [], 'grey')).toBeNull();
    expect(rugTrace('price', undefined, 'grey')).toBeNull();
    expect(rugLayout(false)).toEqual({});
  });

  it('puts the ticks on their own hidden axis below the curve', () => {
    const trace = rugTrace('price', [10, 20], 'grey') as Trace;
    expect(trace.x).toEqual([10, 20]);
    expect(trace.yaxis).toBe('y2');
    const layout = rugLayout(true);
    expect(layout.yaxis2?.visible).toBe(false);
    expect(layout.yaxisDomain?.[0]).toBeGreaterThan(layout.yaxis2?.domain?.[1] ?? 1);
  });

  it('explains the rug in one sentence, and says nothing without one', () => {
    expect(relationshipRugNote('price', [1, 2, 3])).toMatch(/values of price in the 3 rows/);
    expect(relationshipRugNote('price', [])).toBeNull();
    expect(relationshipRugNote('price', null)).toBeNull();
  });
});

describe('relationshipCaveats', () => {
  it('keeps each message once and drops empty ones', () => {
    expect(
      relationshipCaveats([
        { code: 'correlated_features', message: 'price moves closely with cost.' },
        { code: 'correlated_features', message: 'price moves closely with cost.' },
        { code: 'small_sample', message: ' ' },
        null,
      ]),
    ).toEqual([{ code: 'correlated_features', message: 'price moves closely with cost.' }]);
    expect(relationshipCaveats(undefined)).toEqual([]);
  });
});

describe('plots', () => {
  beforeEach(() => {
    captured.value = null;
  });

  it('PDP: titled axes and a rug of the observed values', () => {
    render(
      <SimplePDPPlot
        feature="price"
        values={[10, 20, 30]}
        pdpValues={[80, 70, 60]}
        yAxisTitle="Average predicted sales"
        observedValues={[11, 12, 29]}
      />,
    );
    const layout = captured.value?.layout as { xaxis: Axis; yaxis: Axis; yaxis2?: Axis };
    expect(axisTitle(layout.xaxis)).toBe('price');
    expect(axisTitle(layout.yaxis)).toBe('Average predicted sales');
    const rug = (captured.value?.data as Trace[]).find((t) => t.yaxis === 'y2');
    expect(rug?.x).toEqual([11, 12, 29]);
    expect(layout.yaxis2?.visible).toBe(false);
    expect(layout.yaxis.domain?.[0]).toBeGreaterThan(0);
  });

  it('PDP without observed values is drawn with no rug axis', () => {
    render(<SimplePDPPlot feature="price" values={[10, 20]} pdpValues={[80, 70]} />);
    const layout = captured.value?.layout as { yaxis: Axis; yaxis2?: Axis };
    expect(layout.yaxis2).toBeUndefined();
    expect(layout.yaxis.domain).toBeUndefined();
    expect((captured.value?.data as Trace[]).some((t) => t.yaxis === 'y2')).toBe(false);
  });

  it('ICE: titled y-axis and a rug', () => {
    render(
      <ICEPlot
        feature="price"
        iceLines={[{ instanceId: 0, values: [10, 20], predictions: [80, 70] }]}
        pdpLine={{ values: [10, 20], predictions: [80, 70] }}
        yAxisTitle="Predicted sales"
        observedValues={[12, 18]}
      />,
    );
    const layout = captured.value?.layout as { xaxis: Axis; yaxis: Axis; yaxis2?: Axis };
    expect(axisTitle(layout.xaxis)).toBe('price');
    expect(axisTitle(layout.yaxis)).toBe('Predicted sales');
    expect((captured.value?.data as Trace[]).find((t) => t.yaxis === 'y2')?.x).toEqual([12, 18]);
  });
});
