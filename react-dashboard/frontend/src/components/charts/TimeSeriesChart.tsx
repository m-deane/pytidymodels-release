/**
 * Time Series Chart Component
 * Displays actuals vs fitted values over time with train/test split
 *
 * Chrome (paper/plot bg, font, gridlines, axis colours) comes from the central
 * palette bridge via SafePlot. Series colours come from the live `--series-*`
 * tokens (read through the bridge, keyed on the active palette) so the lines
 * track whatever Orbital palette is active. The train/test split line uses the
 * muted on-surface token; the residual zero line keeps its semantic red but is
 * read so it stays legible on every palette.
 */

import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import type { OutputRow } from '../../types/modelResults';
import { ChartFigure } from './ChartFigure';
import { forecastSummary, distributionSummary } from './chartSummary';
import { getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

interface TimeSeriesChartProps {
  data: OutputRow[];
  title?: string;
  height?: number;
  theme?: 'dark' | 'light';
}

export function TimeSeriesChart({
  data,
  title = 'Forecast vs Actuals',
  height = 400,
}: TimeSeriesChartProps) {
  // Subscribe to the active palette and re-read the live tokens keyed on it so
  // series colours track `data-orbital-theme` switches.
  const palette = useOrbitalTheme((s) => s.theme);
  const series = useMemo(() => {
    const t = getPlotlyThemeTokens();
    return {
      palette,
      actuals: t.colorway[0],
      trainFitted: t.colorway[2],
      testFitted: t.colorway[1],
      splitLine: t.textMuted,
    };
  }, [palette]);

  if (!data.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No data available
      </div>
    );
  }

  const trainData = data.filter(d => d.split === 'train');
  const testData = data.filter(d => d.split === 'test');

  // Helper to convert date to Plotly-compatible format (null for undefined)
  const toPlotlyDate = (date: string | Date | undefined): string | Date | null => date ?? null;

  const traces: Plotly.Data[] = [
    // Actuals line
    {
      x: data.map(d => toPlotlyDate(d.date)),
      y: data.map(d => d.actuals),
      type: 'scatter',
      mode: 'lines',
      name: 'Actuals',
      line: { color: series.actuals, width: 2 },
      hovertemplate: '<b>Actual</b><br>Date: %{x}<br>Value: %{y:.2f}<extra></extra>',
    },
    // Train fitted
    {
      x: trainData.map(d => toPlotlyDate(d.date)),
      y: trainData.map(d => d.fitted),
      type: 'scatter',
      mode: 'lines',
      name: 'Fitted (Train)',
      line: { color: series.trainFitted, width: 1.5 },
      hovertemplate: '<b>Fitted (Train)</b><br>Date: %{x}<br>Value: %{y:.2f}<extra></extra>',
    },
    // Test fitted
    {
      x: testData.map(d => toPlotlyDate(d.date)),
      y: testData.map(d => d.fitted),
      type: 'scatter',
      mode: 'lines',
      name: 'Fitted (Test)',
      line: { color: series.testFitted, width: 1.5 },
      hovertemplate: '<b>Fitted (Test)</b><br>Date: %{x}<br>Value: %{y:.2f}<extra></extra>',
    },
  ];

  // Add train/test split line
  if (trainData.length && testData.length) {
    const splitDate = toPlotlyDate(trainData[trainData.length - 1].date);
    traces.push({
      x: [splitDate, splitDate],
      y: [Math.min(...data.map(d => Math.min(d.actuals, d.fitted))) - 50,
          Math.max(...data.map(d => Math.max(d.actuals, d.fitted))) + 50],
      type: 'scatter',
      mode: 'lines',
      name: 'Train/Test Split',
      line: { color: series.splitLine, width: 1, dash: 'dash' },
      showlegend: true,
    });
  }

  const layout: Partial<Plotly.Layout> = {
    title: {
      text: title,
      font: { size: 14 },
    },
    xaxis: {
      title: 'Date',
    },
    yaxis: {
      title: 'Value',
    },
    legend: {
      orientation: 'h',
      y: -0.15,
      x: 0.5,
      xanchor: 'center',
    },
    margin: { l: 60, r: 20, t: 40, b: 60 },
    hovermode: 'x unified',
    height,
  };

  return (
    <ChartFigure label={title} summary={forecastSummary(data)}>
      <SafePlot
        data={traces}
        layout={layout}
        config={{
          displayModeBar: true,
          responsive: true,
          toImageButtonOptions: {
            format: 'png',
            filename: 'time_series_chart',
          },
        }}
        style={{ width: '100%', height }}
      />
    </ChartFigure>
  );
}

/**
 * Residuals Time Series Chart
 */
export function ResidualsChart({
  data,
  title = 'Residuals over Time',
  height = 200,
}: Omit<TimeSeriesChartProps, 'showResiduals'>) {
  // Subscribe to the active palette and re-read the live tokens keyed on it so
  // series colours track `data-orbital-theme` switches.
  const palette = useOrbitalTheme((s) => s.theme);
  const series = useMemo(() => {
    const t = getPlotlyThemeTokens();
    return {
      palette,
      train: t.colorway[2],
      test: t.colorway[1],
      // Zero line stays semantically red — pull a series token close to red so it
      // reads on every palette (light included) rather than a fixed dark hex.
      zero: t.colorway[5],
    };
  }, [palette]);

  if (!data.length) {
    return (
      <div className="flex items-center justify-center h-32 text-[var(--text-muted)]">
        No data available
      </div>
    );
  }

  const trainData = data.filter(d => d.split === 'train');
  const testData = data.filter(d => d.split === 'test');

  // Helper to convert date to Plotly-compatible format (null for undefined)
  const toPlotlyDate = (date: string | Date | undefined): string | Date | null => date ?? null;

  const traces: Plotly.Data[] = [
    {
      x: trainData.map(d => toPlotlyDate(d.date)),
      y: trainData.map(d => d.residuals),
      type: 'scatter',
      mode: 'lines',
      name: 'Train Residuals',
      line: { color: series.train, width: 1 },
    },
    {
      x: testData.map(d => toPlotlyDate(d.date)),
      y: testData.map(d => d.residuals),
      type: 'scatter',
      mode: 'lines',
      name: 'Test Residuals',
      line: { color: series.test, width: 1 },
    },
    // Zero line
    {
      x: [toPlotlyDate(data[0].date), toPlotlyDate(data[data.length - 1].date)],
      y: [0, 0],
      type: 'scatter',
      mode: 'lines',
      name: 'Zero',
      line: { color: series.zero, width: 1, dash: 'dash' },
      showlegend: false,
    },
  ];

  const layout: Partial<Plotly.Layout> = {
    title: { text: title, font: { size: 12 } },
    font: { size: 10 },
    yaxis: { title: 'Residual' },
    legend: { orientation: 'h', y: -0.3, x: 0.5, xanchor: 'center' },
    margin: { l: 50, r: 20, t: 30, b: 40 },
    height,
  };

  return (
    <ChartFigure
      label={title}
      summary={distributionSummary('Residuals over time', data.map((d) => d.residuals))}
    >
      <SafePlot
        data={traces}
        layout={layout}
        config={{ displayModeBar: false, responsive: true }}
        style={{ width: '100%', height }}
      />
    </ChartFigure>
  );
}
