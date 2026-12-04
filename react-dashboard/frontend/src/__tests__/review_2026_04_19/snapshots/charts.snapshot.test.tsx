/**
 * M-S3: Snapshot tests for components/charts/*.
 *
 * Mocks `react-plotly.js` so every chart's `{ data, layout, config }` props
 * are captured synchronously and snapshotted. This pins the pre-hydration
 * figure config without dragging Plotly's canvas runtime into jsdom.
 */
import { describe, it, expect, vi } from 'vitest';
import React from 'react';
import { render } from '@testing-library/react';

// --- Mocks -----------------------------------------------------------------

// Every test file that imports a chart must ship its own `vi.mock` for
// `react-plotly.js`. Vitest hoists the mock to the top of the module.
const captured: { value: unknown } = { value: null };
vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: (props: unknown) => {
    captured.value = props;
    return React.createElement('div', { 'data-testid': 'plotly-chart' });
  },
}));

// Dummy theme store — some charts read `theme` and we want it deterministic.
vi.mock('../../../store/themeStore', () => ({
  useThemeStore: (selector: (s: { theme: string }) => unknown) =>
    selector({ theme: 'dark' }),
}));

// --- Imports (after mocks) -------------------------------------------------
import { HexbinPlotChart } from '../../../components/charts/HexbinPlotChart';
import { BoxPlotChart } from '../../../components/charts/BoxPlotChart';
import { ViolinPlotChart } from '../../../components/charts/ViolinPlotChart';
import { DensityPlotChart } from '../../../components/charts/DensityPlotChart';
import { StripPlotChart } from '../../../components/charts/StripPlotChart';
import { ContourPlotChart } from '../../../components/charts/ContourPlotChart';
import { QQPlotChart } from '../../../components/charts/QQPlotChart';
import { RegressionPlotChart } from '../../../components/charts/RegressionPlotChart';
import { JointPlotChart } from '../../../components/charts/JointPlotChart';
import { AggregatedBarChart } from '../../../components/charts/AggregatedBarChart';
import { EDAResidualPlotChart } from '../../../components/charts/EDAResidualPlotChart';
import { CorrelationPairsChart } from '../../../components/charts/CorrelationPairsChart';
import { ForecastComponentsChart } from '../../../components/charts/ForecastComponentsChart';
import { PredictionIntervalBands } from '../../../components/charts/PredictionIntervalBands';
import { ModelComparisonHeatmap } from '../../../components/charts/ModelComparisonHeatmap';
import { ParallelCoordinatesChart } from '../../../components/charts/ParallelCoordinatesChart';
import { CVFoldChart } from '../../../components/charts/CVFoldChart';
import { PairPlotChart } from '../../../components/charts/PairPlotChart';

// --- Helpers ---------------------------------------------------------------

function snap(name: string, element: React.ReactElement): void {
  captured.value = null;
  render(element);
  expect(captured.value, `Chart "${name}" did not render a Plot`).toBeTruthy();
  // Stable projection — drop React-specific / function fields.
  const clean = JSON.parse(
    JSON.stringify(captured.value, (_k, v) =>
      typeof v === 'function' ? '[Function]' : v,
    ),
  );
  expect(clean).toMatchSnapshot();
}

const bivariate = Array.from({ length: 10 }, (_, i) => ({
  x: i,
  y: i * 2 + (i % 2) * 0.5,
  z: i * 3,
  region: i < 5 ? 'US' : 'EU',
}));

const univariate = Array.from({ length: 10 }, (_, i) => ({
  col: i + (i % 3) * 0.2,
  region: i < 5 ? 'US' : 'EU',
}));

const foreDates = ['2020-01-01', '2020-02-01', '2020-03-01'];

// --- Tests -----------------------------------------------------------------

describe('M-S3: components/charts/* pre-hydration snapshots', () => {
  it('HexbinPlotChart', () => {
    snap('HexbinPlotChart', <HexbinPlotChart data={bivariate} xColumn="x" yColumn="y" />);
  });

  it('BoxPlotChart — ungrouped', () => {
    snap('BoxPlotChart:ungrouped', <BoxPlotChart data={univariate} column="col" />);
  });

  it('BoxPlotChart — grouped', () => {
    snap(
      'BoxPlotChart:grouped',
      <BoxPlotChart data={univariate} column="col" groupColumn="region" />,
    );
  });

  it('ViolinPlotChart — ungrouped', () => {
    snap('ViolinPlotChart:ungrouped', <ViolinPlotChart data={univariate} column="col" />);
  });

  it('ViolinPlotChart — grouped', () => {
    snap(
      'ViolinPlotChart:grouped',
      <ViolinPlotChart data={univariate} column="col" groupColumn="region" />,
    );
  });

  it('DensityPlotChart', () => {
    snap('DensityPlotChart', <DensityPlotChart data={univariate} column="col" />);
  });

  it('StripPlotChart', () => {
    snap(
      'StripPlotChart',
      <StripPlotChart data={univariate} column="col" categoryColumn="region" />,
    );
  });

  it('ContourPlotChart', () => {
    snap('ContourPlotChart', <ContourPlotChart data={bivariate} xColumn="x" yColumn="y" />);
  });

  it('QQPlotChart', () => {
    snap('QQPlotChart', <QQPlotChart data={univariate} column="col" />);
  });

  it('RegressionPlotChart', () => {
    snap(
      'RegressionPlotChart',
      <RegressionPlotChart data={bivariate} xColumn="x" yColumn="y" />,
    );
  });

  it('JointPlotChart', () => {
    snap('JointPlotChart', <JointPlotChart data={bivariate} xColumn="x" yColumn="y" />);
  });

  it('AggregatedBarChart — mean', () => {
    snap(
      'AggregatedBarChart:mean',
      <AggregatedBarChart
        data={univariate}
        categoryColumn="region"
        valueColumn="col"
        aggregation="mean"
      />,
    );
  });

  it('AggregatedBarChart — sum', () => {
    snap(
      'AggregatedBarChart:sum',
      <AggregatedBarChart
        data={univariate}
        categoryColumn="region"
        valueColumn="col"
        aggregation="sum"
      />,
    );
  });

  it('EDAResidualPlotChart', () => {
    snap(
      'EDAResidualPlotChart',
      <EDAResidualPlotChart data={bivariate} xColumn="x" yColumn="y" />,
    );
  });

  it('CorrelationPairsChart', () => {
    snap(
      'CorrelationPairsChart',
      <CorrelationPairsChart data={bivariate} columns={['x', 'y', 'z']} />,
    );
  });

  it('ForecastComponentsChart', () => {
    snap(
      'ForecastComponentsChart',
      <ForecastComponentsChart
        dates={foreDates}
        components={{ trend: [1, 2, 3], seasonality: [0.1, 0.2, 0.3] }}
      />,
    );
  });

  it('PredictionIntervalBands', () => {
    snap(
      'PredictionIntervalBands',
      <PredictionIntervalBands
        dates={foreDates}
        pred={[1, 2, 3]}
        predLower={[0.5, 1.5, 2.5]}
        predUpper={[1.5, 2.5, 3.5]}
      />,
    );
  });

  it('ModelComparisonHeatmap', () => {
    snap(
      'ModelComparisonHeatmap',
      <ModelComparisonHeatmap
        models={[
          { name: 'linear_reg', metrics: { rmse: 1.0, mae: 0.8 } },
          { name: 'rand_forest', metrics: { rmse: 0.9, mae: 0.7 } },
        ]}
      />,
    );
  });

  it('ParallelCoordinatesChart', () => {
    snap(
      'ParallelCoordinatesChart',
      <ParallelCoordinatesChart
        models={[
          { name: 'a', metrics: { rmse: 1, mae: 0.8, rsq: 0.5 } },
          { name: 'b', metrics: { rmse: 0.9, mae: 0.7, rsq: 0.6 } },
        ]}
      />,
    );
  });

  it('CVFoldChart', () => {
    snap(
      'CVFoldChart',
      <CVFoldChart
        folds={[
          {
            fold: 1,
            dates: foreDates,
            actual: [1, 2, 3],
            predicted: [1.1, 1.9, 3.2],
          },
        ]}
      />,
    );
  });

  it('PairPlotChart', () => {
    snap('PairPlotChart', <PairPlotChart data={bivariate} columns={['x', 'y']} />);
  });
});
