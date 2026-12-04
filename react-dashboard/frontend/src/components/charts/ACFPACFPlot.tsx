/**
 * ACF/PACF Diagnostic Plot Component
 * Calculates autocorrelation and partial autocorrelation from residuals client-side.
 * Displays bar charts with 95% confidence bands.
 */

import { useState, useMemo } from 'react';
import { SafePlot as Plot } from './SafePlot';
import type { OutputRow } from '../../types/modelResults';
import { usePlotlyThemeLayout, deepMergeLayout, getPlotlyThemeTokens } from './plotlyTheme';
import { computeACF, computePACF } from './autocorrelation';
import { CHART_TEXT_SIZE, MODEBAR_TITLE_MARGIN_TOP, cardPlotConfig, titleBelowModebar } from './plotTheme';

interface ACFPACFPlotProps {
  outputs: OutputRow[];
  modelId: string;
  maxLags?: number;
  /** Retained for API compatibility; colours now come from the active theme tokens. */
  isDark?: boolean;
  height?: number;
}

/** Read a semantic CSS token off the document root, with a dark-theme fallback. */
function readThemeColor(name: string, fallback: string): string {
  if (typeof document === 'undefined' || typeof getComputedStyle === 'undefined') {
    return fallback;
  }
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value.length > 0 ? value : fallback;
}

export function ACFPACFPlot({
  outputs,
  modelId,
  maxLags: maxLagsProp = 20,
  height = 280,
}: ACFPACFPlotProps) {
  const [maxLags, setMaxLags] = useState(maxLagsProp);
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Data-mark colours from the active theme: normal correlation bars use the
  // accent/success token; bars and the CI band lines that EXCEED the 95% band use
  // the destructive token (semantic "significant"). Recompute on palette switch.
  const { bar, ci } = useMemo(() => {
    const t = getPlotlyThemeTokens();
    return {
      bar: readThemeColor('--success', t.accent),
      ci: readThemeColor('--destructive', '#ef4444'),
    };
    // themeKey is the intended trigger: tokens are read off the live DOM, so the
    // palette key is what must re-run this memo on a palette switch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [themeKey]);

  // Extract residuals for the selected model, sorted by date
  const residuals = useMemo(() => {
    const modelOutputs = outputs
      .filter((o) => o.model_id === modelId && o.date)
      .sort((a, b) => new Date(a.date!).getTime() - new Date(b.date!).getTime());
    return modelOutputs.map((o) => o.residuals);
  }, [outputs, modelId]);

  // Compute ACF and PACF
  const { acfValues, pacfValues, confidenceBand } = useMemo(() => {
    if (residuals.length < 4) {
      return { acfValues: [], pacfValues: [], confidenceBand: 0 };
    }

    const effectiveLags = Math.min(maxLags, Math.floor(residuals.length / 2) - 1);
    const acf = computeACF(residuals, effectiveLags);
    const pacf = computePACF(acf, effectiveLags);

    // 95% confidence band: +/- 1.96 / sqrt(n)
    const ci = 1.96 / Math.sqrt(residuals.length);

    return {
      acfValues: acf.slice(1), // Skip lag 0 (always 1)
      pacfValues: pacf.slice(1), // Skip lag 0 (always 1)
      confidenceBand: ci,
    };
  }, [residuals, maxLags]);

  if (residuals.length < 4) {
    return (
      <div className="flex items-center justify-center text-[var(--text-muted)] py-8" style={{ height }}>
        Insufficient data for ACF/PACF (need at least 4 observations)
      </div>
    );
  }

  const lags = acfValues.map((_, i) => i + 1);
  const maxLag = lags.length > 0 ? Math.max(...lags) : 1;

  const makePlot = (title: string, values: number[]) => {
    const traces: Plotly.Data[] = [
      {
        x: lags,
        y: values,
        type: 'bar',
        marker: {
          color: values.map((v) =>
            Math.abs(v) > confidenceBand ? ci : bar
          ),
        },
        hovertemplate: 'Lag %{x}<br>Correlation: %{y:.4f}<extra></extra>',
      },
      // Upper confidence band
      {
        x: [0, maxLag + 1],
        y: [confidenceBand, confidenceBand],
        type: 'scatter',
        mode: 'lines',
        line: { color: ci, dash: 'dash', width: 1 },
        showlegend: false,
        hoverinfo: 'skip' as const,
      },
      // Lower confidence band
      {
        x: [0, maxLag + 1],
        y: [-confidenceBand, -confidenceBand],
        type: 'scatter',
        mode: 'lines',
        line: { color: ci, dash: 'dash', width: 1 },
        showlegend: false,
        hoverinfo: 'skip' as const,
      },
    ];

    // Chrome (bg, font, axis grid/line/tick) comes from the themed layout; only
    // chart-specific keys (titles, ranges, ticks) are set here and win the merge.
    const layout: Partial<Plotly.Layout> = deepMergeLayout(themedLayout, {
      title: titleBelowModebar(title, { size: 14 }),
      font: { size: CHART_TEXT_SIZE },
      xaxis: {
        title: 'Lag',
        dtick: Math.max(1, Math.floor(maxLag / 10)),
      },
      yaxis: {
        title: 'Correlation',
        range: [-1, 1],
        zeroline: true,
      },
      margin: { l: 50, r: 20, t: MODEBAR_TITLE_MARGIN_TOP, b: 40 },
      height,
      showlegend: false,
      bargap: 0.3,
    });

    return (
      <Plot
        key={themeKey}
        data={traces}
        layout={layout}
        config={cardPlotConfig()}
        style={{ width: '100%' }}
      />
    );
  };

  return (
    <div>
      <div className="flex items-center gap-3 mb-2">
        <label className="text-sm text-[var(--text-muted)]">Max Lags:</label>
        <input
          type="range"
          min={5}
          max={Math.min(50, Math.floor(residuals.length / 2) - 1)}
          value={maxLags}
          onChange={(e) => setMaxLags(Number(e.target.value))}
          className="w-32 accent-emerald-500"
        />
        <span className="text-sm font-mono text-[var(--text-primary)]">{maxLags}</span>
        <span className="text-xs text-[var(--text-muted)] ml-2">
          n={residuals.length}, 95% CI = ±{confidenceBand.toFixed(3)}
        </span>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div>{makePlot('Autocorrelation Function (ACF)', acfValues)}</div>
        <div>{makePlot('Partial Autocorrelation Function (PACF)', pacfValues)}</div>
      </div>
    </div>
  );
}
