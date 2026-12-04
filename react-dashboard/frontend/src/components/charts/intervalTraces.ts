import { getPlotlyThemeTokens } from './plotlyTheme';

/**
 * Create Plotly fill-between traces for prediction intervals.
 * Returns an upper line + lower line with fill: 'tonexty' to shade the band.
 * When `color` is omitted it falls back to the active palette's primary series
 * token so the band tracks the theme.
 */
export function createIntervalTraces(
  dates: string[],
  predLower: number[],
  predUpper: number[],
  color = getPlotlyThemeTokens().colorway[0],
  name = 'Prediction Interval',
): Plotly.Data[] {
  const hexToRgba = (hex: string, alpha: number): string => {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  };

  const fillColor = hexToRgba(color, 0.2);

  return [
    {
      x: dates,
      y: predLower,
      type: 'scatter' as const,
      mode: 'lines' as const,
      name: `${name} (lower)`,
      line: { color, width: 0 },
      showlegend: false,
      hovertemplate: `<b>${name} Lower</b><br>%{x}<br>%{y:.2f}<extra></extra>`,
    },
    {
      x: dates,
      y: predUpper,
      type: 'scatter' as const,
      mode: 'lines' as const,
      name,
      fill: 'tonexty' as const,
      fillcolor: fillColor,
      line: { color, width: 0 },
      hovertemplate: `<b>${name} Upper</b><br>%{x}<br>%{y:.2f}<extra></extra>`,
    },
  ];
}
