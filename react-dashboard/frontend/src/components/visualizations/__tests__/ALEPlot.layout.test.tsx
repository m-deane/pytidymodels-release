/**
 * The ALE chart Model Details draws (showHistogram={false}, no bin counts)
 * must not hand Plotly an `yaxis2: undefined` key: Plotly then draws nothing
 * and the Relationships view shows an empty panel.
 *
 * The values are the ALE response of /api/results/{job}/pdp/formula_1_linear_reg
 * (variable=brent, plot_type=ALE) for linear_reg on the Algeria rows of
 * _md/__data/refinery_margins.csv (first five bins).
 */
import { describe, expect, it, vi } from 'vitest';
import React from 'react';
import { render } from '@testing-library/react';

const captured: { layout: Record<string, unknown> | null } = { layout: null };
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: (props: { layout: Record<string, unknown> }) => {
    captured.layout = props.layout;
    return React.createElement('div', { 'data-testid': 'plotly-chart' });
  },
}));

import { ALEPlot } from '../ALEPlot';

const ALE = {
  feature: 'brent',
  bins: [28.062, 36.573, 41.328, 43.071, 48.029],
  aleValues: [239.2512734518089, 175.4162280864987, 159.14157677404435, 146.05109637054855, 75.61184467554679],
};

describe('ALEPlot layout', () => {
  it('omits the secondary axis entirely when there is no histogram', () => {
    render(<ALEPlot data={ALE} height={400} showHistogram={false} />);
    expect(captured.layout).not.toBeNull();
    expect(Object.prototype.hasOwnProperty.call(captured.layout, 'yaxis2')).toBe(false);
    expect((captured.layout!.font as { size: number }).size).toBeGreaterThanOrEqual(12);
  });

  it('keeps the secondary axis for the bin-count histogram', () => {
    render(<ALEPlot data={{ ...ALE, binCounts: [4, 6, 5, 7, 3] }} height={400} showHistogram />);
    expect(captured.layout!.yaxis2).toMatchObject({ overlaying: 'y', side: 'right' });
  });
});
