/**
 * MetricSlicer Component - Power BI style metric range filter
 *
 * Features:
 * - Mini histogram showing distribution of metric values
 * - Range slider with min/max numeric inputs
 * - Robust range calculation using percentiles (clip_percentile=2.0)
 * - Proper formatting of metric names (train_smape → Train SMAPE)
 * - Theme-aware styling (dark/light)
 * - KDE overlay when histogram has few bins (optional)
 * - Reset button to reset to full range
 */

import { useState, useMemo, useCallback } from 'react';
import { calculateRobustRange } from './metricSlicerMath';
import { minMax } from '../../utils/cellValues';
import { SafePlot as Plot } from './SafePlot';
import { getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
type Data = Plotly.Data;
type Layout = Plotly.Layout;
type Config = Plotly.Config;

/** Add an alpha channel to a hex/rgb token so dimmed/overlay marks read on any
 *  palette without hardcoding a colour. Falls back to the raw token when it is
 *  not a 6-digit hex (e.g. already rgba()) so a transparent fallback never breaks. */
function withAlpha(color: string, alpha: number): string {
  const hex = color.trim();
  if (/^#[0-9a-fA-F]{6}$/.test(hex)) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  return hex;
}

interface MetricSlicerProps {
  metricId: string;
  label: string;
  values: number[];
  currentRange: [number, number];
  onRangeChange: (range: [number, number]) => void;
  isDark?: boolean;
  showKDE?: boolean;
  clipPercentile?: number;
}

/**
 * Calculate histogram with adaptive binning
 */
function calculateHistogram(
  values: number[],
  nBins: number = 15,
  displayRange?: [number, number]
): { hist: number[]; binCenters: number[]; binEdges: number[] } {
  if (values.length === 0) {
    return { hist: [], binCenters: [], binEdges: [] };
  }

  // Remove NaN values
  const cleanValues = values.filter(v => !isNaN(v) && isFinite(v));
  if (cleanValues.length === 0) {
    return { hist: [], binCenters: [], binEdges: [] };
  }

  // Clip to display range if provided
  const plotValues = displayRange
    ? cleanValues.map(v => Math.max(displayRange[0], Math.min(displayRange[1], v)))
    : cleanValues;

  const plotRange = minMax(plotValues) ?? { min: 0, max: 0 };
  const histRange: [number, number] = displayRange || [plotRange.min, plotRange.max];

  // Check for skewness - use quantile-based binning for highly skewed data
  let binEdges: number[];
  if (plotValues.length >= 10) {
    const mean = plotValues.reduce((a, b) => a + b, 0) / plotValues.length;
    const variance = plotValues.reduce((s, v) => s + Math.pow(v - mean, 2), 0) / plotValues.length;
    const std = Math.sqrt(variance);
    const range = plotRange.max - plotRange.min;

    // Calculate IQR
    const sorted = [...plotValues].sort((a, b) => a - b);
    const q1 = sorted[Math.floor(sorted.length * 0.25)];
    const q3 = sorted[Math.floor(sorted.length * 0.75)];
    const iqr = q3 - q1;

    // Check if distribution is highly skewed
    const isSkewed = (iqr > 0 && range / iqr > 4) || (mean !== 0 && std / Math.abs(mean) > 1);

    if (isSkewed && plotValues.length >= nBins) {
      // Use quantile-based bin edges
      binEdges = [];
      for (let i = 0; i <= nBins; i++) {
        const percentile = (i / nBins) * 100;
        const idx = Math.floor((percentile / 100) * sorted.length);
        binEdges.push(sorted[Math.min(idx, sorted.length - 1)]);
      }
      // Ensure unique bin edges
      binEdges = Array.from(new Set(binEdges)).sort((a, b) => a - b);
      if (binEdges.length < 3) {
        // Fall back to linear binning
        binEdges = [];
        const step = (histRange[1] - histRange[0]) / nBins;
        for (let i = 0; i <= nBins; i++) {
          binEdges.push(histRange[0] + i * step);
        }
      }
    } else {
      // Use linear binning
      binEdges = [];
      const step = (histRange[1] - histRange[0]) / nBins;
      for (let i = 0; i <= nBins; i++) {
        binEdges.push(histRange[0] + i * step);
      }
    }
  } else {
    // Not enough data, use linear binning
    binEdges = [];
    const step = (histRange[1] - histRange[0]) / nBins;
    for (let i = 0; i <= nBins; i++) {
      binEdges.push(histRange[0] + i * step);
    }
  }

  // Calculate histogram counts
  const hist = new Array(binEdges.length - 1).fill(0);
  plotValues.forEach(value => {
    for (let i = 0; i < binEdges.length - 1; i++) {
      if (value >= binEdges[i] && (value < binEdges[i + 1] || i === binEdges.length - 2)) {
        hist[i]++;
        break;
      }
    }
  });

  // Calculate bin centers
  const binCenters = binEdges.slice(0, -1).map((edge, i) => (edge + binEdges[i + 1]) / 2);

  return { hist, binCenters, binEdges };
}

/**
 * Calculate Gaussian KDE for smooth density estimate
 */
function calculateKDE(values: number[], range: [number, number], nPoints: number = 100): number[] {
  if (values.length < 5) {
    return [];
  }

  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;

  // Calculate bandwidth using Scott's rule
  const mean = sorted.reduce((a, b) => a + b, 0) / n;
  const variance = sorted.reduce((s, v) => s + Math.pow(v - mean, 2), 0) / n;
  const std = Math.sqrt(variance);
  const bandwidth = 1.06 * std * Math.pow(n, -0.2);

  // Generate x values for KDE
  const step = (range[1] - range[0]) / (nPoints - 1);
  const xKDE: number[] = [];
  const yKDE: number[] = [];

  for (let i = 0; i < nPoints; i++) {
    const x = range[0] + i * step;
    xKDE.push(x);

    // Calculate KDE value at x
    let density = 0;
    for (const value of sorted) {
      const z = (x - value) / bandwidth;
      // Gaussian kernel
      density += Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
    }
    yKDE.push(density / (n * bandwidth));
  }

  return yKDE; // Return raw density values
}

export function MetricSlicer({
  metricId: _metricId,
  label,
  values,
  currentRange,
  onRangeChange,
  isDark: _isDark = true,
  showKDE = true,
  clipPercentile = 2.0,
}: MetricSlicerProps) {
  // Subscribe to the active palette so the histogram/KDE colours recompute on a
  // switch. The slicer marks are palette chrome (in-range = accent, out-of-range
  // = muted, KDE overlay = a series token) read live off the tokens.
  const palette = useOrbitalTheme((s) => s.theme);
  const markColors = useMemo(() => {
    const t = getPlotlyThemeTokens();
    return {
      palette,
      inRange: withAlpha(t.accent, 0.85),
      outRange: withAlpha(t.textMuted, 0.3),
      kde: withAlpha(t.colorway[1], 0.8),
    };
  }, [palette]);

  // Calculate display range (robust, outlier-resistant)
  const displayRange = useMemo(
    () => calculateRobustRange(values, clipPercentile),
    [values, clipPercentile]
  );

  // Local state for inputs (to allow typing without immediate validation)
  const [minInput, setMinInput] = useState(currentRange[0].toString());
  const [maxInput, setMaxInput] = useState(currentRange[1].toString());

  // Determine precision based on range
  function getPrecision(range: [number, number]): number {
    const span = range[1] - range[0];
    if (span < 0.1) return 4;
    if (span < 1) return 3;
    if (span < 10) return 2;
    return 1;
  }

  // Reset typed inputs when the external range changes.
  const rangeKey = `${currentRange[0]}:${currentRange[1]}:${displayRange[0]}:${displayRange[1]}`;
  const [prevRangeKey, setPrevRangeKey] = useState(rangeKey);
  if (rangeKey !== prevRangeKey) {
    setPrevRangeKey(rangeKey);
    setMinInput(currentRange[0].toFixed(getPrecision(displayRange)));
    setMaxInput(currentRange[1].toFixed(getPrecision(displayRange)));
  }

  // Calculate histogram
  const { hist, binCenters } = useMemo(
    () => calculateHistogram(values, 15, displayRange),
    [values, displayRange]
  );

  // Calculate KDE if needed
  const shouldShowKDE = showKDE && hist.filter(h => h > 0).length < 8;
  const kdeValues = useMemo(() => {
    if (!shouldShowKDE || values.length < 5) return null;
    try {
      return calculateKDE(values.filter(v => !isNaN(v) && isFinite(v)), displayRange, 100);
    } catch {
      return null;
    }
  }, [shouldShowKDE, values, displayRange]);

  const precision = getPrecision(displayRange);
  const step = useMemo(() => {
    const span = displayRange[1] - displayRange[0];
    if (span <= 0) return 0.01;
    const rawStep = span / 100;
    if (rawStep < 0.001) return 0.0001;
    if (rawStep < 0.01) return 0.001;
    if (rawStep < 0.1) return 0.01;
    if (rawStep < 1) return 0.1;
    return Math.round(rawStep * 10) / 10;
  }, [displayRange]);

  // Create Plotly data
  const plotData = useMemo<Data[]>(() => {
    const data: Data[] = [];

    // Determine bar colors based on selection (palette accent vs muted token).
    const colors = binCenters.map(center => {
      const inRange = center >= currentRange[0] && center <= currentRange[1];
      return inRange ? markColors.inRange : markColors.outRange;
    });

    // Histogram bars
    data.push({
      type: 'bar',
      x: binCenters,
      y: hist,
      marker: {
        color: colors,
        line: { width: 0 },
      },
      hovertemplate: '%{x:.2f}: %{y} models<extra></extra>',
    } as Data);

    // KDE overlay
    if (kdeValues && kdeValues.length > 0) {
      const maxHist = Math.max(...hist);
      const maxKDE = Math.max(...kdeValues);
      const scaledKDE = kdeValues.map(y => (y / maxKDE) * maxHist * 0.9);

      const xKDE: number[] = [];
      const step = (displayRange[1] - displayRange[0]) / (kdeValues.length - 1);
      for (let i = 0; i < kdeValues.length; i++) {
        xKDE.push(displayRange[0] + i * step);
      }

      data.push({
        type: 'scatter',
        mode: 'lines',
        x: xKDE,
        y: scaledKDE,
        line: {
          color: markColors.kde,
          width: 2,
        },
        hoverinfo: 'skip',
        showlegend: false,
      } as Data);
    }

    return data;
  }, [binCenters, hist, currentRange, kdeValues, displayRange, markColors]);

  const layout = useMemo<Partial<Layout>>(() => ({
    height: 50,
    width: 170,
    margin: { l: 0, r: 0, t: 0, b: 0 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    showlegend: false,
    xaxis: {
      showticklabels: false,
      showgrid: false,
      zeroline: false,
      fixedrange: true,
      range: [displayRange[0], displayRange[1]],
    },
    yaxis: {
      showticklabels: false,
      showgrid: false,
      zeroline: false,
      fixedrange: true,
    },
    bargap: 0.1,
  }), [displayRange]);

  const config = useMemo<Partial<Config>>(() => ({
    displayModeBar: false,
    staticPlot: false,
  }), []);

  // Handle input changes
  const handleMinChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    setMinInput(e.target.value);
  }, []);

  const handleMaxChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    setMaxInput(e.target.value);
  }, []);

  // Handle input blur (commit changes)
  const handleMinBlur = useCallback(() => {
    const value = parseFloat(minInput);
    if (!isNaN(value) && isFinite(value)) {
      const newMin = Math.max(displayRange[0], Math.min(currentRange[1], value));
      onRangeChange([newMin, currentRange[1]]);
    } else {
      setMinInput(currentRange[0].toFixed(precision));
    }
  }, [minInput, currentRange, displayRange, onRangeChange, precision]);

  const handleMaxBlur = useCallback(() => {
    const value = parseFloat(maxInput);
    if (!isNaN(value) && isFinite(value)) {
      const newMax = Math.max(currentRange[0], Math.min(displayRange[1], value));
      onRangeChange([currentRange[0], newMax]);
    } else {
      setMaxInput(currentRange[1].toFixed(precision));
    }
  }, [maxInput, currentRange, displayRange, onRangeChange, precision]);

  // Handle slider change
  const handleSliderChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const thumb = e.target;
    const isMin = thumb.name === 'min';
    const value = parseFloat(thumb.value);

    if (isMin) {
      onRangeChange([Math.min(value, currentRange[1]), currentRange[1]]);
    } else {
      onRangeChange([currentRange[0], Math.max(value, currentRange[0])]);
    }
  }, [currentRange, onRangeChange]);

  // Handle reset
  const handleReset = useCallback(() => {
    onRangeChange(displayRange);
  }, [displayRange, onRangeChange]);

  // Theme colors
  const colors = {
    background: 'var(--surface)',
    border: 'var(--border)',
    text: 'var(--on-surface)',
    textMuted: '#94a3b8',
  };

  return (
    <div
      className="metric-slicer"
      style={{
        width: '200px',
        marginRight: '12px',
        marginBottom: '12px',
        backgroundColor: colors.background,
        border: `1px solid ${colors.border}`,
        borderRadius: '4px',
        padding: '12px 10px',
      }}
    >
      {/* Label */}
      <div
        style={{
          fontSize: '12px',
          fontWeight: 'bold',
          color: colors.text,
          marginBottom: '6px',
          textAlign: 'center',
          whiteSpace: 'nowrap',
          overflow: 'hidden',
          textOverflow: 'ellipsis',
        }}
        title={label}
      >
        {label}
      </div>

      {/* Mini histogram */}
      <div style={{ marginBottom: '10px', height: '50px' }}>
        <Plot
          data={plotData}
          layout={layout}
          config={config}
          style={{ width: '100%', height: '100%' }}
        />
      </div>

      {/* Min/Max input row */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: '1fr auto 1fr',
          gap: '4px',
          marginBottom: '8px',
          alignItems: 'center',
        }}
      >
        <input
          type="number"
          value={minInput}
          onChange={handleMinChange}
          onBlur={handleMinBlur}
          step="any"
          style={{
            fontSize: '11px',
            padding: '6px 8px',
            width: '100%',
            minHeight: '34px',
            textAlign: 'center',
            borderRadius: '4px',
            border: `1px solid ${colors.border}`,
            backgroundColor: 'var(--background)',
            color: colors.text,
          }}
        />
        <div
          style={{
            textAlign: 'center',
            fontSize: '12px',
            color: colors.textMuted,
          }}
          aria-hidden="true"
        >
          –
        </div>
        <input
          type="number"
          value={maxInput}
          onChange={handleMaxChange}
          onBlur={handleMaxBlur}
          step="any"
          style={{
            fontSize: '11px',
            padding: '6px 8px',
            width: '100%',
            minHeight: '34px',
            textAlign: 'center',
            borderRadius: '4px',
            border: `1px solid ${colors.border}`,
            backgroundColor: 'var(--background)',
            color: colors.text,
          }}
        />
      </div>

      {/* Range slider - dual thumb */}
      <div style={{ position: 'relative', height: '20px', margin: '0 4px' }}>
        {/* Track background */}
        <div
          style={{
            position: 'absolute',
            top: '50%',
            left: 0,
            right: 0,
            height: '4px',
            transform: 'translateY(-50%)',
            backgroundColor: 'var(--border)',
            borderRadius: '2px',
          }}
        />

        {/* Active track */}
        <div
          style={{
            position: 'absolute',
            top: '50%',
            left: `${((currentRange[0] - displayRange[0]) / (displayRange[1] - displayRange[0])) * 100}%`,
            right: `${100 - ((currentRange[1] - displayRange[0]) / (displayRange[1] - displayRange[0])) * 100}%`,
            height: '4px',
            transform: 'translateY(-50%)',
            backgroundColor: 'var(--accent-text)',
            borderRadius: '2px',
          }}
        />

        {/* Min thumb */}
        <input
          type="range"
          name="min"
          min={displayRange[0]}
          max={displayRange[1]}
          step={step}
          value={currentRange[0]}
          onChange={handleSliderChange}
          style={{
            position: 'absolute',
            width: '100%',
            height: '20px',
            top: 0,
            pointerEvents: 'auto',
            appearance: 'none',
            background: 'transparent',
            cursor: 'pointer',
          }}
          className="range-slider-thumb"
        />

        {/* Max thumb */}
        <input
          type="range"
          name="max"
          min={displayRange[0]}
          max={displayRange[1]}
          step={step}
          value={currentRange[1]}
          onChange={handleSliderChange}
          style={{
            position: 'absolute',
            width: '100%',
            height: '20px',
            top: 0,
            pointerEvents: 'auto',
            appearance: 'none',
            background: 'transparent',
            cursor: 'pointer',
          }}
          className="range-slider-thumb"
        />
      </div>

      {/* Reset button */}
      <button
        onClick={handleReset}
        style={{
          marginTop: '8px',
          width: '100%',
          fontSize: '10px',
          padding: '4px 8px',
          backgroundColor: 'transparent',
          color: 'var(--accent-text)',
          border: `1px solid var(--accent-text)`,
          borderRadius: '4px',
          cursor: 'pointer',
          transition: 'all 0.2s',
        }}
        onMouseEnter={(e) => {
          e.currentTarget.style.backgroundColor =
            'color-mix(in srgb, var(--accent-text) 10%, transparent)';
        }}
        onMouseLeave={(e) => {
          e.currentTarget.style.backgroundColor = 'transparent';
        }}
      >
        Reset
      </button>

      <style>{`
        .range-slider-thumb::-webkit-slider-thumb {
          appearance: none;
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: var(--accent-text);
          cursor: pointer;
          border: 2px solid white;
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3);
        }

        .range-slider-thumb::-moz-range-thumb {
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: var(--accent-text);
          cursor: pointer;
          border: 2px solid white;
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3);
        }

        .range-slider-thumb:focus {
          outline: none;
        }

        .range-slider-thumb:focus::-webkit-slider-thumb {
          box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent-text) 20%, transparent);
        }

        .range-slider-thumb:focus::-moz-range-thumb {
          box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent-text) 20%, transparent);
        }
      `}</style>
    </div>
  );
}

