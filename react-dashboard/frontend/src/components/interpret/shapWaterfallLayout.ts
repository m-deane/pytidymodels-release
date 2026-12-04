/**
 * Layout of the SHAP waterfall.
 *
 * A wide card draws vertical bars with the feature labels on the x-axis. A
 * narrow card (phone width) has no room for one label per bar there, so it
 * draws horizontal bars with each row's label and value on a text line above
 * its bar, using the full width of the card.
 */
import type { WaterfallData } from '../../types';
import { CHART_TEXT_SIZE, MODEBAR_MARGIN_TOP, wrapAxisLabel } from '../charts/plotTheme';

/** Card content width below which the waterfall is drawn with horizontal bars. */
export const NARROW_WATERFALL_WIDTH = 560;

export interface WaterfallRow {
  /** `feature = value`, or the base / prediction row name. */
  label: string;
  /** Bar value: the base, a feature's SHAP contribution, or the prediction. */
  value: number;
  measure: 'absolute' | 'relative' | 'total';
  /** The value as shown next to the bar. */
  text: string;
}

/** Base, then features by |SHAP| descending, then the prediction. */
export function waterfallRows(data: WaterfallData, narrow: boolean): WaterfallRow[] {
  const order = data.features.map((_, i) => i);
  order.sort((a, b) => Math.abs(data.values[b]) - Math.abs(data.values[a]));
  const rows: WaterfallRow[] = [
    {
      label: narrow ? 'Base' : `Base: ${data.base_value.toFixed(2)}`,
      value: data.base_value,
      measure: 'absolute',
      text: data.base_value.toFixed(3),
    },
  ];
  for (const idx of order) {
    const value = data.values[idx];
    rows.push({
      label: `${data.features[idx]} = ${data.feature_values[idx].toFixed(2)}`,
      value,
      measure: 'relative',
      text: (value >= 0 ? '+' : '') + value.toFixed(3),
    });
  }
  rows.push({
    label: narrow ? 'Prediction' : `Prediction: ${data.prediction.toFixed(2)}`,
    value: data.prediction,
    measure: 'total',
    text: data.prediction.toFixed(3),
  });
  return rows;
}

// Pixel sizes of a narrow-layout row: its text lines, then its bar.
const LINE_PX = Math.round(CHART_TEXT_SIZE * 1.3);
const BAR_PX = 14;
const TEXT_GAP_PX = 3;
const ROW_GAP_PX = 12;
const SIDE_MARGIN_PX = 8;
const AXIS_MARGIN_PX = 36;
/** Width budget per character of chart text (wide glyphs included). */
const CHAR_PX = CHART_TEXT_SIZE * 0.62;

export interface NarrowWaterfall {
  /**
   * Bar centre of each row on the y-axis. The axis counts pixels from the top
   * of the plot area (`yRange` is reversed), so rows can differ in height.
   */
  positions: number[];
  /** Bar thickness in y-axis units (pixels). */
  barWidth: number;
  /** Row labels wrapped to the space left of the value text. */
  labels: string[];
  yRange: [number, number];
  height: number;
  margin: { t: number; b: number; l: number; r: number };
  annotations: Array<Record<string, unknown>>;
}

/** Geometry and text annotations of the horizontal (narrow) waterfall. */
export function narrowWaterfall(
  rows: WaterfallRow[],
  containerWidth: number,
  textColor: string,
): NarrowWaterfall {
  const plotWidth = Math.max(120, containerWidth - 2 * SIDE_MARGIN_PX);
  const valueChars = Math.max(...rows.map((r) => r.text.length));
  const labelChars = Math.max(
    8,
    Math.floor((plotWidth - valueChars * CHAR_PX - CHART_TEXT_SIZE) / CHAR_PX),
  );
  const labels = rows.map((r) => wrapAxisLabel(r.label, labelChars));
  const font = { size: CHART_TEXT_SIZE, color: textColor };

  const positions: number[] = [];
  const annotations: Array<Record<string, unknown>> = [];
  let top = 0;
  rows.forEach((row, i) => {
    const barTop = top + labels[i].split('<br>').length * LINE_PX + TEXT_GAP_PX;
    positions.push(barTop + BAR_PX / 2);
    // Both texts end on the line directly above the bar.
    const shared = {
      xref: 'paper',
      yref: 'y',
      y: barTop - TEXT_GAP_PX,
      yanchor: 'bottom',
      showarrow: false,
      font,
    };
    annotations.push(
      { ...shared, x: 0, xanchor: 'left', align: 'left', text: labels[i] },
      { ...shared, x: 1, xanchor: 'right', align: 'right', text: row.text },
    );
    top = barTop + BAR_PX + ROW_GAP_PX;
  });
  const plotHeight = top - ROW_GAP_PX / 2;
  return {
    positions,
    barWidth: BAR_PX,
    labels,
    yRange: [plotHeight, 0],
    height: MODEBAR_MARGIN_TOP + plotHeight + AXIS_MARGIN_PX,
    margin: { t: MODEBAR_MARGIN_TOP, b: AXIS_MARGIN_PX, l: SIDE_MARGIN_PX, r: SIDE_MARGIN_PX },
    annotations,
  };
}
