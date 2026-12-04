import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import React from 'react';
import { render, screen, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { EdaResponse } from '../../../api/featureSelection';

/**
 * The Feature Selection EDA heatmap is the Data Exploration heatmap: the same
 * component, so the same colours (blue negative, red positive) and the value
 * printed in each cell.
 */
interface Trace {
  type?: string;
  z?: (number | null)[][];
  zmin?: number;
  zmax?: number;
  colorscale?: unknown;
  reversescale?: boolean;
  text?: string[][];
  hovertext?: string[][];
}
const plots: Array<{ data?: Trace[] }> = [];
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: (props: { data?: Trace[] }) => {
    plots.push(props);
    return React.createElement('div', { 'data-testid': 'plotly-chart' });
  },
}));

import { CorrelationHeatmap } from '../../../components/charts/FeatureCharts';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { EdaPanel } from '../EdaPanel';

const EDA: EdaResponse = {
  rows: 120,
  columns: [],
  correlation: {
    columns: ['brent', 'wti', 'flat'],
    matrix: [
      [1, 0.97, null],
      [0.97, 1, null],
      [null, null, null],
    ],
  },
  vif: null,
  warnings: [],
};

function heatmaps(): Trace[] {
  return plots.flatMap((p) => p.data ?? []).filter((t) => t.type === 'heatmap');
}

beforeEach(() => {
  plots.length = 0;
  useFeatureSelectionStore.getState().resetAll();
});

afterEach(() => cleanup());

describe('Feature Selection EDA correlation heatmap', () => {
  it('draws with the Data Exploration colour scale: blue at -1, red at +1', () => {
    render(
      <CorrelationHeatmap
        data={[
          { var1: 'a', var2: 'a', correlation: 1 },
          { var1: 'a', var2: 'b', correlation: -0.4 },
          { var1: 'b', var2: 'a', correlation: -0.4 },
          { var1: 'b', var2: 'b', correlation: 1 },
        ]}
      />,
    );
    const explore = heatmaps()[0];
    cleanup();
    plots.length = 0;

    useFeatureSelectionStore.setState({ fileId: 'f1', eda: EDA, edaLoading: false, edaError: null });
    render(<EdaPanel />);
    expect(screen.getByTestId('fs-correlation-chart')).toBeInTheDocument();
    const fs = heatmaps()[0];

    expect(fs.colorscale).toEqual(explore.colorscale);
    expect(fs.reversescale).toBeUndefined();
    expect(fs.zmin).toBe(-1);
    expect(fs.zmax).toBe(1);
    const scale = fs.colorscale as [number, string][];
    // Low end blue, high end red.
    expect(scale[0]).toEqual([0, '#3b82f6']);
    expect(scale[scale.length - 1]).toEqual([1, '#ef4444']);
  });

  it('prints the value in each cell and leaves a missing correlation blank', () => {
    useFeatureSelectionStore.setState({ fileId: 'f1', eda: EDA, edaLoading: false, edaError: null });
    render(<EdaPanel />);
    const fs = heatmaps()[0];
    expect(fs.z).toEqual(EDA.correlation!.matrix);
    expect(fs.text).toEqual([
      ['1.00', '0.97', ''],
      ['0.97', '1.00', ''],
      ['', '', ''],
    ]);
    expect(fs.hovertext![0][1]).toBe('brent vs wti<br>r = 0.9700');
    expect(fs.hovertext![0][2]).toContain('no correlation');
  });
});
