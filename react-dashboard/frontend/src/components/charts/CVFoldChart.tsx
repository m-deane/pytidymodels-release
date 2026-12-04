/**
 * CVFoldChart - Cross-validation / walk-forward fold visualization.
 *
 * Two genuine-data modes (both fed only from real backend output — never
 * fabricated):
 *
 *  1. Time-series mode (`folds`): actuals as a dashed line + per-fold fitted
 *     lines in different colours. Used when per-fold prediction series are
 *     available.
 *  2. Per-fold metric mode (`foldMetrics`): one bar per validation fold showing
 *     the genuine per-fold metric value (e.g. RMSE per Fold01…FoldNN). This is
 *     the shape the executor actually persists for walk-forward CV
 *     (`cv_fold_metrics` → leaderboard `cvTrajectory`), so the Model Details
 *     view can surface the validation slices a user configured.
 *
 * Palette chrome (paper/plot background, font, axis grid/line colours) comes from
 * the central bridge through SafePlot. Per-fold line colours are drawn from the
 * active palette's `--series-*` colourway (read live, keyed on the palette) and the
 * actuals line uses the palette on-surface text token, so every series follows the
 * active theme.
 */

import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import { getPlotlyThemeTokens } from './plotlyTheme';
import { MODEBAR_TITLE_MARGIN_TOP, plotConfig, titleBelowModebar } from './plotTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

export interface CVFoldData {
  fold: number;
  dates: string[];
  actual: number[];
  predicted: number[];
}

/** A single genuine per-fold validation metric value. */
export interface CVFoldMetricPoint {
  /** Fold label as persisted by the backend (e.g. "Fold01") or a 1-based index. */
  fold: string | number;
  /** The real metric value for this fold (no averaging / interpolation). */
  value: number;
}

export interface CVFoldChartProps {
  /** Time-series mode: per-fold actual/predicted series. */
  folds?: CVFoldData[];
  /** Per-fold metric mode: genuine per-fold validation metric values. */
  foldMetrics?: CVFoldMetricPoint[];
  /** Base metric label for per-fold metric mode (e.g. "RMSE"). */
  foldMetricLabel?: string;
  title?: string;
  height?: number;
}

export function CVFoldChart({
  folds,
  foldMetrics,
  foldMetricLabel = 'Metric',
  title = 'Cross-Validation Folds',
  height = 400,
}: CVFoldChartProps) {
  const palette = useOrbitalTheme((s) => s.theme);

  // Pull the live palette colourway + on-surface text colour. `getPlotlyThemeTokens()`
  // reads live CSS tokens off the document root, so `palette` is the intended recompute
  // trigger even though the linter can't see the dependency statically.
  const { foldColors, actualsColor } = useMemo(() => {
    const tokens = getPlotlyThemeTokens();
    return { foldColors: tokens.colorway, actualsColor: tokens.text };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [palette]);

  // ---------------------------------------------------------------------------
  // Per-fold metric mode (genuine walk-forward / CV validation slices)
  // ---------------------------------------------------------------------------
  if (foldMetrics && foldMetrics.length > 0) {
    const labels = foldMetrics.map((p, i) =>
      typeof p.fold === 'number' ? `Fold ${p.fold}` : String(p.fold) || `Fold ${i + 1}`,
    );
    const values = foldMetrics.map((p) => p.value);
    const barColor = foldColors[0];

    const metricTrace: Plotly.Data = {
      x: labels,
      y: values,
      type: 'bar',
      name: foldMetricLabel,
      marker: { color: barColor },
      hovertemplate: `<b>%{customdata}</b><br>${foldMetricLabel}: %{y:.4f}<extra></extra>`,
      // One-line fold name for the hover box (the axis label may hold a line break).
      customdata: labels.map((label) => label.replace('<br>', ', ')),
    };

    // Mean reference line across the genuine per-fold values.
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const meanTrace: Plotly.Data = {
      x: labels,
      y: labels.map(() => mean),
      type: 'scatter',
      mode: 'lines',
      name: `Mean ${foldMetricLabel}`,
      line: { color: actualsColor, width: 1.5, dash: 'dash' },
      hovertemplate: `<b>Mean</b><br>${foldMetricLabel}: %{y:.4f}<extra></extra>`,
    };

    // A fold labelled with its dates takes two lines under the axis.
    const twoLineLabels = labels.some((label) => label.includes('<br>'));
    const metricLayout: Partial<Plotly.Layout> = {
      title: titleBelowModebar(title, { size: 14 }),
      xaxis: { title: 'Validation Fold', automargin: true },
      yaxis: { title: foldMetricLabel },
      legend: { orientation: 'h', y: twoLineLabels ? -0.32 : -0.2, x: 0.5, xanchor: 'center' },
      margin: { l: 60, r: 20, t: MODEBAR_TITLE_MARGIN_TOP, b: twoLineLabels ? 96 : 70 },
      height,
    };

    return (
      <SafePlot
        data={[metricTrace, meanTrace]}
        layout={metricLayout}
        config={plotConfig()}
        style={{ width: '100%', height }}
      />
    );
  }

  // ---------------------------------------------------------------------------
  // Time-series mode (per-fold actual / predicted series)
  // ---------------------------------------------------------------------------
  if (!folds || !folds.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No fold data available
      </div>
    );
  }

  const traces: Plotly.Data[] = [];

  // Collect all actuals across folds for the dashed actuals line
  const allDates = new Map<string, number>();
  folds.forEach((fold) => {
    fold.dates.forEach((date, i) => {
      if (typeof fold.actual[i] === 'number' && !isNaN(fold.actual[i])) {
        allDates.set(date, fold.actual[i]);
      }
    });
  });

  const sortedActuals = Array.from(allDates.entries()).sort(([a], [b]) =>
    a.localeCompare(b)
  );

  // Actuals line (dashed)
  if (sortedActuals.length > 0) {
    traces.push({
      x: sortedActuals.map(([d]) => d),
      y: sortedActuals.map(([, v]) => v),
      type: 'scatter',
      mode: 'lines',
      name: 'Actuals',
      line: { color: actualsColor, width: 2, dash: 'dash' },
      hovertemplate: '<b>Actual</b><br>Date: %{x}<br>Value: %{y:.2f}<extra></extra>',
    });
  }

  // Per-fold fitted lines
  folds.forEach((fold, idx) => {
    const color = foldColors[idx % foldColors.length];
    traces.push({
      x: fold.dates,
      y: fold.predicted,
      type: 'scatter',
      mode: 'lines',
      name: `Fold ${fold.fold}`,
      line: { color, width: 1.5 },
      hovertemplate: `<b>Fold ${fold.fold}</b><br>Date: %{x}<br>Predicted: %{y:.2f}<extra></extra>`,
    });
  });

  const layout: Partial<Plotly.Layout> = {
    title: titleBelowModebar(title, { size: 14 }),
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
    margin: { l: 60, r: 20, t: MODEBAR_TITLE_MARGIN_TOP, b: 60 },
    hovermode: 'x unified',
    height,
  };

  return (
    <SafePlot
      data={traces}
      layout={layout}
      config={plotConfig()}
      style={{ width: '100%', height }}
    />
  );
}
