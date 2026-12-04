/**
 * Heatmap conditional formatting utilities for metric cells.
 *
 * Provides three-color gradient (green → yellow → red) for table cells
 * with automatic normalization and reversal for "higher is better" metrics.
 *
 * Color scale:
 * - #10b981 (emerald-500) - best/low
 * - #eab308 (yellow-500) - medium-low
 * - #f59e0b (amber-500) - medium-high
 * - #ef4444 (red-500) - worst/high
 */

/**
 * RGB color type for interpolation.
 */
interface RGB {
  r: number;
  g: number;
  b: number;
}

/**
 * Column statistics for normalization.
 */
export interface ColumnStats {
  min: number;
  max: number;
}

/**
 * Metrics where higher values are better (green for high, red for low).
 * Includes variations and common abbreviations.
 */
const HIGHER_BETTER_METRICS = [
  'rsq',
  'r_squared',
  'r2',
  'adj_rsq',
  'adj_r_squared',
  'mda',
  'accuracy',
];

/**
 * Determine if a metric should use reversed colors (higher is better).
 *
 * @param metricName - Column or metric name to check
 * @returns True if higher values should be green, false if lower should be green
 *
 * @example
 * isHigherBetter('r_squared') // true
 * isHigherBetter('rmse') // false
 * isHigherBetter('test_rsq') // true
 */
export function isHigherBetter(metricName: string): boolean {
  const lowerName = metricName.toLowerCase();
  return HIGHER_BETTER_METRICS.some(metric => lowerName.includes(metric));
}

/**
 * Interpolate between two RGB colors.
 *
 * @param color1 - Start color
 * @param color2 - End color
 * @param t - Interpolation factor (0-1)
 * @returns Interpolated RGB color
 */
function interpolateColor(color1: RGB, color2: RGB, t: number): RGB {
  return {
    r: Math.round(color1.r + t * (color2.r - color1.r)),
    g: Math.round(color1.g + t * (color2.g - color1.g)),
    b: Math.round(color1.b + t * (color2.b - color1.b)),
  };
}

/**
 * Convert RGB object to CSS rgb string.
 *
 * @param rgb - RGB color object
 * @returns CSS rgb string
 */
function rgbToString(rgb: RGB): string {
  return `rgb(${rgb.r}, ${rgb.g}, ${rgb.b})`;
}

/**
 * Get heatmap background color for a value based on min/max range.
 *
 * Implements 4-color gradient matching Plotly Dash mockup:
 * - 0.0: emerald #10b981 (16, 185, 129)
 * - 0.33: yellow #eab308 (234, 179, 8)
 * - 0.66: amber #f59e0b (245, 158, 11)
 * - 1.0: red #ef4444 (239, 68, 68)
 *
 * @param value - The value to color
 * @param minVal - Minimum value in range
 * @param maxVal - Maximum value in range
 * @param reverse - If true, reverse colors (green=high, red=low) for metrics like R²
 * @returns CSS color string
 *
 * @example
 * getHeatmapColor(0.5, 0, 1, false) // yellow-amber range
 * getHeatmapColor(0.9, 0, 1, true) // emerald (reversed, high is good)
 */
export function getHeatmapColor(
  value: number,
  minVal: number,
  maxVal: number,
  reverse: boolean = false
): string {
  // Handle edge cases
  if (value === null || value === undefined || isNaN(value)) {
    return '#1e293b'; // slate-800 for missing values
  }

  if (maxVal === minVal) {
    return '#1e293b'; // slate-800 for single values
  }

  // Normalize to 0-1 and clamp to valid range
  let normalized = (value - minVal) / (maxVal - minVal);
  normalized = Math.max(0.0, Math.min(1.0, normalized)); // Clamp to [0, 1]

  // Reverse for "higher is better" metrics
  if (reverse) {
    normalized = 1 - normalized;
  }

  // Define gradient colors
  const emerald: RGB = { r: 16, g: 185, b: 129 }; // #10b981
  const yellow: RGB = { r: 234, g: 179, b: 8 }; // #eab308
  const amber: RGB = { r: 245, g: 158, b: 11 }; // #f59e0b
  const red: RGB = { r: 239, g: 68, b: 68 }; // #ef4444

  let color: RGB;

  if (normalized <= 0.33) {
    // Green to Yellow (0.0 - 0.33)
    const t = normalized / 0.33;
    color = interpolateColor(emerald, yellow, t);
  } else if (normalized <= 0.66) {
    // Yellow to Amber (0.33 - 0.66)
    const t = (normalized - 0.33) / 0.33;
    color = interpolateColor(yellow, amber, t);
  } else {
    // Amber to Red (0.66 - 1.0)
    const t = (normalized - 0.66) / 0.34;
    color = interpolateColor(amber, red, t);
  }

  return rgbToString(color);
}

/**
 * Get text color for readability on heatmap background.
 * Uses white text for all colored cells for consistency.
 *
 * @param value - The cell value (used to detect missing values)
 * @param minVal - Minimum value in range
 * @param maxVal - Maximum value in range
 * @returns CSS color string
 *
 * @example
 * getHeatmapTextColor(0.5, 0, 1) // '#ffffff'
 * getHeatmapTextColor(NaN, 0, 1) // '#e2e8f0'
 */
export function getHeatmapTextColor(
  value?: number,
  minVal?: number,
  maxVal?: number
): string {
  // Handle edge cases - use light text on dark neutral background
  if (value === null || value === undefined || isNaN(value)) {
    return '#e2e8f0'; // slate-200 for missing values
  }

  if (minVal !== undefined && maxVal !== undefined && maxVal === minVal) {
    return '#e2e8f0'; // slate-200 for single values
  }

  // White text on all colored cells for consistency with mockup
  return '#ffffff';
}

/**
 * Calculate column statistics (min/max) for normalization.
 * Filters out NaN, null, and undefined values.
 *
 * @param values - Array of numeric values
 * @returns Column statistics or null if no valid values
 *
 * @example
 * getColumnStats([1, 2, 3, NaN, 5]) // { min: 1, max: 5 }
 * getColumnStats([NaN, null]) // null
 */
export function getColumnStats(values: (number | null | undefined)[]): ColumnStats | null {
  const validValues = values.filter(
    v => v !== null && v !== undefined && !isNaN(v)
  ) as number[];

  if (validValues.length === 0) {
    return null;
  }

  return {
    min: Math.min(...validValues),
    max: Math.max(...validValues),
  };
}

/**
 * Apply heatmap styling to a table cell.
 * Combines background color and text color based on value and column statistics.
 *
 * @param value - The cell value
 * @param columnName - Name of the column (used to detect "higher is better" metrics)
 * @param columnStats - Min/max statistics for the column
 * @returns React CSS properties object
 *
 * @example
 * const stats = { min: 0, max: 1 };
 * const style = getHeatmapCellStyle(0.5, 'rmse', stats);
 * // Returns: { backgroundColor: '...', color: '#ffffff' }
 */
export function getHeatmapCellStyle(
  value: number,
  columnName: string,
  columnStats: ColumnStats
): React.CSSProperties {
  // Determine if this metric should be reversed
  const reverse = isHigherBetter(columnName);

  // Get background and text colors
  const backgroundColor = getHeatmapColor(
    value,
    columnStats.min,
    columnStats.max,
    reverse
  );
  const color = getHeatmapTextColor(
    value,
    columnStats.min,
    columnStats.max
  );

  return {
    backgroundColor,
    color,
  };
}

/**
 * Calculate statistics for all numeric columns in a dataset.
 *
 * @param data - Array of row objects
 * @param numericColumns - Array of column names to calculate stats for
 * @returns Map of column name to statistics
 *
 * @example
 * const data = [
 *   { model: 'A', rmse: 0.5, r2: 0.8 },
 *   { model: 'B', rmse: 0.3, r2: 0.9 },
 * ];
 * const stats = calculateAllColumnStats(data, ['rmse', 'r2']);
 * // Returns: Map { 'rmse' => { min: 0.3, max: 0.5 }, 'r2' => { min: 0.8, max: 0.9 } }
 */
export function calculateAllColumnStats<T extends Record<string, unknown>>(
  data: T[],
  numericColumns: string[]
): Map<string, ColumnStats> {
  const statsMap = new Map<string, ColumnStats>();

  for (const column of numericColumns) {
    // Column cells are heterogeneous (numbers plus the odd label/empty);
    // getColumnStats filters non-numeric entries, so we narrow at the call.
    const values = data.map(row => row[column]) as (number | null | undefined)[];
    const stats = getColumnStats(values);

    if (stats !== null) {
      statsMap.set(column, stats);
    }
  }

  return statsMap;
}

/**
 * Parse an `rgb(r, g, b)` string into its numeric channels.
 * Returns null when the string is not a plain `rgb(...)` triple.
 */
function parseRgbString(rgb: string): RGB | null {
  const match = rgb.match(/^rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)$/i);
  if (!match) return null;
  return { r: Number(match[1]), g: Number(match[2]), b: Number(match[3]) };
}

/** Parse `#rgb`, `#rrggbb` or `rgb(r, g, b)` into channels; null for anything else. */
function parseColor(color: string): RGB | null {
  const hex = color.trim().match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
  if (hex) {
    const digits = hex[1].length === 3 ? hex[1].replace(/./g, (c) => c + c) : hex[1];
    const n = parseInt(digits, 16);
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
  }
  return parseRgbString(color.trim());
}

/** WCAG 2 relative luminance of an sRGB colour. */
function relativeLuminance({ r, g, b }: RGB): number {
  const channel = (value: number) => {
    const c = value / 255;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
}

/**
 * WCAG 2 contrast ratio (1 to 21) between two opaque colours given as
 * `#rgb`, `#rrggbb` or `rgb(r, g, b)`. Returns NaN when either cannot be parsed.
 */
export function contrastRatio(colorA: string, colorB: string): number {
  const a = parseColor(colorA);
  const b = parseColor(colorB);
  if (!a || !b) return NaN;
  const la = relativeLuminance(a);
  const lb = relativeLuminance(b);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

/** Dark ink for text on a solid colour fill (slate-900, the `--on-primary` ink). */
export const FILL_TEXT_DARK = '#0f172a';
/** Light ink for text on a solid colour fill. */
export const FILL_TEXT_LIGHT = '#ffffff';

/**
 * Text colour for a label drawn on a solid colour fill (a heat chip): the dark
 * or the light ink, whichever contrasts more with the fill. An unparseable
 * fill gets the dark ink.
 */
export function readableTextOn(fill: string): string {
  const dark = contrastRatio(FILL_TEXT_DARK, fill);
  const light = contrastRatio(FILL_TEXT_LIGHT, fill);
  return light > dark ? FILL_TEXT_LIGHT : FILL_TEXT_DARK;
}

/** Opacity of the Summary Statistics cell wash over the table surface. */
export const HEATMAP_TINT_ALPHA = 0.16;

/**
 * Convert a solid gradient color (`rgb(...)`) into a subtle, legible cell
 * heatmap tint for the Summary Statistics table.
 *
 * The Model Comparison table deliberately avoids white-on-solid-fill cells
 * (per B8/CD-8): instead of a full saturated background we apply a low-alpha
 * wash of the gradient colour plus a colour-matched text tint. This keeps the
 * value-based gradient clearly visible (better -> green wash, worse -> red
 * wash) while keeping the numbers legible: the text moves away from the
 * surface, lighter on a dark theme and darker on a light one, so it holds at
 * least 4.5:1 against the wash in both.
 *
 * Pass `degenerate = true` (single row, or every row sharing a value) to force
 * the neutral, untinted style so a uniform column never reads as "all best".
 *
 * @param gradientColor - `rgb(r, g, b)` string from the column gradient, or null
 * @param degenerate - true when the column has no spread (single/identical values)
 * @param isDark - true on a dark theme (the default), false on a light theme
 * @returns React CSS properties (background + text colour), neutral when no tint applies
 *
 * @example
 * getHeatmapTintStyle('rgb(16, 185, 129)', false)
 * // { backgroundColor: 'rgba(16, 185, 129, 0.16)', color: 'rgb(...)' }
 */
export function getHeatmapTintStyle(
  gradientColor: string | null | undefined,
  degenerate: boolean = false,
  isDark: boolean = true,
): React.CSSProperties {
  if (!gradientColor || degenerate) {
    // Neutral: defer to the cell's inherited token colours.
    return {};
  }

  const rgb = parseRgbString(gradientColor);
  if (!rgb) {
    return {};
  }

  // Low-alpha wash keeps numbers readable without white-on-fill (B8/CD-8).
  const backgroundColor = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${HEATMAP_TINT_ALPHA})`;
  // The text keeps the gradient hue (green-ish = good, red-ish = bad) and is
  // mixed toward white on a dark surface or toward black on a light one, far
  // enough to hold 4.5:1 on the panel, the card and a hovered row.
  const toward = isDark ? 255 : 0;
  const amount = isDark ? 0.5 : 0.6;
  const textTint: RGB = {
    r: Math.round(rgb.r + (toward - rgb.r) * amount),
    g: Math.round(rgb.g + (toward - rgb.g) * amount),
    b: Math.round(rgb.b + (toward - rgb.b) * amount),
  };

  return {
    backgroundColor,
    color: rgbToString(textTint),
  };
}

/**
 * Get neutral background color for non-numeric or invalid cells.
 * Matches the dark theme slate-800 color.
 *
 * @returns CSS color string
 */
export function getNeutralBackgroundColor(): string {
  return '#1e293b'; // slate-800
}

/**
 * Get neutral text color for non-numeric or invalid cells.
 * Matches the dark theme slate-200 color.
 *
 * @returns CSS color string
 */
export function getNeutralTextColor(): string {
  return '#e2e8f0'; // slate-200
}
