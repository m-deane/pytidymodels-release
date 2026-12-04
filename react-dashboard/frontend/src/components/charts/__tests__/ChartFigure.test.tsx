/**
 * ChartFigure + chartSummary (UI redesign Phase 4 #3 / doc 04 §1.8).
 *
 * Locks in the chart accessibility wrapper: every chart is a
 * <figure role="group" aria-label> with an off-screen .sr-only data summary,
 * so a non-sighted analyst gets the figure's key facts.
 */
import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ChartFigure } from '../ChartFigure';
import { forecastSummary, seriesSummary, distributionSummary } from '../chartSummary';
import type { OutputRow } from '../../../types/modelResults';

function makeRows(): OutputRow[] {
  return [
    { date: '2020-01-01', actuals: 10, fitted: 9, residuals: 1, split: 'train', model_id: 'm1', model: 'ARIMA' } as OutputRow,
    { date: '2020-02-01', actuals: 12, fitted: 13, residuals: -1, split: 'train', model_id: 'm1', model: 'ARIMA' } as OutputRow,
    { date: '2020-03-01', actuals: 15, fitted: 14, residuals: 1, split: 'test', model_id: 'm1', model: 'ARIMA' } as OutputRow,
  ];
}

describe('ChartFigure', () => {
  it('renders a figure with role=group and the accessible label', () => {
    render(
      <ChartFigure label="Forecast vs actuals" summary="RMSE 1.0, 3 points">
        <div data-testid="plot" />
      </ChartFigure>
    );
    const fig = screen.getByRole('group', { name: 'Forecast vs actuals' });
    expect(fig.tagName.toLowerCase()).toBe('figure');
    expect(fig).toHaveClass('chart-figure', 'ipad-landscape-bleed');
    expect(fig.querySelector('.chart-portrait-legend')).toBeTruthy();
    expect(screen.getByTestId('plot')).toBeInTheDocument();
  });

  it('injects the sr-only summary text', () => {
    render(
      <ChartFigure label="Chart" summary="RMSE 1.0, 3 points">
        <div />
      </ChartFigure>
    );
    const summary = screen.getByText('RMSE 1.0, 3 points');
    expect(summary).toHaveClass('sr-only');
  });

  it('omits the summary paragraph when none is supplied', () => {
    const { container } = render(
      <ChartFigure label="Chart">
        <div />
      </ChartFigure>
    );
    expect(container.querySelector('p.sr-only')).toBeNull();
  });
});

describe('chartSummary helpers', () => {
  it('forecastSummary reports model count, point count and date range', () => {
    const s = forecastSummary(makeRows());
    expect(s).toMatch(/Forecast vs actual/);
    expect(s).toMatch(/3 points/);
    expect(s).toMatch(/2020-01-01 to 2020-03-01/);
  });

  it('forecastSummary writes "series" for one model and for several', () => {
    const rows = makeRows();
    expect(forecastSummary(rows)).toMatch(/^Forecast vs actual for 1 fitted series over 3 points/);
    const two = [...rows, { ...rows[0], model_id: 'm2' }];
    expect(forecastSummary(two)).toMatch(/^Forecast vs actual for 2 fitted series over 4 points/);
    expect(forecastSummary(two, { showResiduals: true })).toMatch(/^Residuals for 2 residual series over 4 points/);
  });

  it('forecastSummary switches to residuals language', () => {
    const s = forecastSummary(makeRows(), { showResiduals: true });
    expect(s).toMatch(/Residuals/);
  });

  it('forecastSummary handles empty data', () => {
    expect(forecastSummary([])).toBe('No data available.');
  });

  it('seriesSummary reports series count, points and value range', () => {
    const s = seriesSummary(['a', 'b'], [1, 2, 3, 4]);
    expect(s).toMatch(/2 series/);
    expect(s).toMatch(/4 points/);
    expect(s).toMatch(/values 1 to 4/);
  });

  it('distributionSummary reports n, range, mean and median', () => {
    const s = distributionSummary('Residuals', [1, 2, 3, 4, 5]);
    expect(s).toMatch(/5 values/);
    expect(s).toMatch(/range 1 to 5/);
    expect(s).toMatch(/mean 3/);
    expect(s).toMatch(/median 3/);
  });

  it('distributionSummary handles no finite values', () => {
    expect(distributionSummary('X', [NaN, Infinity])).toBe('X: no data.');
  });
});
