/**
 * Compute the Plotly layout for the drill-down bar chart. Exported as a pure
 * function so the x-axis rotation threshold is unit-testable.
 *
 * M1: rotate labels to -45° when there are more than 6 groups on the x-axis
 * (the previous threshold of 10 let 7-8 groups overlap on narrow screens).
 */
export function computeDrillDownLayout(
  labels: string[],
  opts: {
    currentGroupCol: string;
    aggLabel: string;
    colors: { paper: string; bg: string; text: string; grid: string };
    title?: string;
    height: number;
  },
): Record<string, unknown> {
  const { currentGroupCol, aggLabel, colors, title, height } = opts;
  const manyLabels = labels.length > 6;
  return {
    paper_bgcolor: colors.paper,
    plot_bgcolor: colors.bg,
    font: { color: colors.text, size: 11 },
    xaxis: {
      title: { text: currentGroupCol },
      gridcolor: colors.grid,
      tickangle: manyLabels ? -45 : 0,
    },
    yaxis: {
      title: { text: aggLabel },
      gridcolor: colors.grid,
    },
    margin: { l: 60, r: 20, t: title ? 35 : 10, b: manyLabels ? 80 : 50 },
    height,
    showlegend: false,
    transition: { duration: 300, easing: 'cubic-in-out' },
  };
}
