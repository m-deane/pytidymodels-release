/**
 * A rug for a relationship curve: one short tick per observed value of the
 * feature, in a thin strip under the plot. It shows where the rows behind the
 * curve actually sit, so a stretch of curve with no ticks under it reads as
 * resting on no data.
 */

/** Share of the plot height the rug strip takes. */
export const RUG_STRIP_HEIGHT = 0.07;
/** Gap between the strip and the curve's own y-axis. */
const RUG_GAP = 0.04;

/** Finite observed values only; a missing list gives none. */
export function rugValues(values: ReadonlyArray<number | null> | null | undefined): number[] {
  return (values ?? []).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
}

/**
 * The rug trace, drawn on its own hidden y-axis (`y2`). Null when there are no
 * observed values, so a curve without them is drawn exactly as before.
 */
export function rugTrace(
  feature: string,
  values: ReadonlyArray<number | null> | null | undefined,
  color: string,
): Plotly.Data | null {
  const x = rugValues(values);
  if (x.length === 0) return null;
  return {
    x,
    y: x.map(() => 0),
    yaxis: 'y2',
    type: 'scatter',
    mode: 'markers',
    name: `Observed ${feature}`,
    marker: { symbol: 'line-ns-open', size: 10, color, line: { width: 1, color } },
    opacity: 0.6,
    showlegend: false,
    hovertemplate: `Observed ${feature}: %{x:.3f}<extra></extra>`,
  } as Plotly.Data;
}

/**
 * Layout pieces for a plot that carries a rug: the curve's y-axis moves up to
 * leave the strip, and `yaxis2` is the strip's hidden axis. Empty without a rug.
 */
export function rugLayout(hasRug: boolean): {
  yaxisDomain?: [number, number];
  yaxis2?: Partial<Plotly.LayoutAxis>;
} {
  if (!hasRug) return {};
  return {
    yaxisDomain: [RUG_STRIP_HEIGHT + RUG_GAP, 1],
    yaxis2: {
      domain: [0, RUG_STRIP_HEIGHT],
      range: [-1, 1],
      visible: false,
      fixedrange: true,
    } as Partial<Plotly.LayoutAxis>,
  };
}
