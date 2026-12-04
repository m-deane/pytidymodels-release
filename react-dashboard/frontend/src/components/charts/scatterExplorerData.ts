/**
 * Data rules of the scatter plot explorer: which controls each plot type
 * uses, how rows become points, how categories are ordered, and the trend
 * line fits. Pure functions; `ScatterExplorer` draws what they return.
 */
import { cellDateParts, cellNumber, minMax } from '../../utils/cellValues';
import type { QuantileScatterData } from './QuantileScatterChart';

export type PlotType = 'scatter' | 'joint' | 'regression' | 'contour' | 'hexbin' | 'quantile_scatter';
export type Trendline = 'none' | 'ols' | 'lowess';

export const PLOT_TYPE_OPTIONS: Array<{ value: PlotType; label: string }> = [
  { value: 'scatter', label: 'Scatter' },
  { value: 'joint', label: 'Joint' },
  { value: 'regression', label: 'Regression' },
  { value: 'contour', label: 'Contour' },
  { value: 'hexbin', label: 'Hexbin' },
  { value: 'quantile_scatter', label: 'Quantile Scatter' },
];

export const TRENDLINE_OPTIONS: Array<{ value: Trendline; label: string }> = [
  { value: 'none', label: 'None' },
  { value: 'ols', label: 'OLS' },
  { value: 'lowess', label: 'LOWESS' },
];

/** Which of the colour, trend line and facet controls each plot type uses. */
export const PLOT_TYPE_SUPPORT: Record<PlotType, { color: boolean; trendline: boolean; facet: boolean }> = {
  scatter: { color: true, trendline: true, facet: true },
  joint: { color: true, trendline: false, facet: false },
  regression: { color: true, trendline: false, facet: false },
  contour: { color: false, trendline: false, facet: false },
  hexbin: { color: false, trendline: false, facet: false },
  quantile_scatter: { color: false, trendline: false, facet: false },
};

/** A facet split with more values than this is drawn as one plot. */
export const MAX_FACET_PANELS = 20;

/** Whether a facet split with this many values is drawn as panels. */
export function isFacetable(categoryCount: number): boolean {
  return categoryCount >= 1 && categoryCount <= MAX_FACET_PANELS;
}

/** Above this many points the markers are drawn with WebGL. */
export const WEBGL_POINT_THRESHOLD = 20_000;

export interface SplitCategory {
  label: string;
  /** Sort key: numbers sort numerically and before text. */
  order: number | string;
}

/** A way to split rows into categories, offered under Color By and Facet By. */
export interface ExplorerSplit {
  value: string;
  label: string;
  /** `index` is the row's position in the rows handed to `buildPoints`. */
  categoryOf: (row: Record<string, unknown>, index: number) => SplitCategory;
  /** The row columns `categoryOf` reads. Left out when it may read any column. */
  columns?: string[];
}

const UNKNOWN: SplitCategory = { label: 'unknown', order: Number.POSITIVE_INFINITY };
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** Month, Quarter and Year of a date column. */
export function datePartSplits(dateColumn: string): ExplorerSplit[] {
  const part = (pick: (parts: { year: number; month: number; quarter: number }) => SplitCategory) =>
    (row: Record<string, unknown>) => {
      const parts = cellDateParts(row[dateColumn]);
      return parts ? pick(parts) : UNKNOWN;
    };
  return [
    { value: '__month__', label: 'Month', categoryOf: part((p) => ({ label: MONTHS[p.month - 1], order: p.month })) },
    { value: '__quarter__', label: 'Quarter', categoryOf: part((p) => ({ label: `Q${p.quarter}`, order: p.quarter })) },
    { value: '__year__', label: 'Year', categoryOf: part((p) => ({ label: String(p.year), order: p.year })) },
  ].map((split) => ({ ...split, columns: [dateColumn] }));
}

/** The distinct values of one column. */
export function columnSplit(column: string, label: string = column, value: string = column): ExplorerSplit {
  return {
    value,
    label,
    columns: [column],
    categoryOf: (row) => {
      const cell = row[column];
      if (cell === null || cell === undefined || cell === '') return UNKNOWN;
      return { label: String(cell), order: typeof cell === 'number' ? cell : String(cell) };
    },
  };
}

const TEXT_ORDER = new Intl.Collator(undefined, { numeric: true });

/** Category labels in value order: numbers first and numerically, then text. */
export function orderedCategories(categories: Iterable<SplitCategory>): string[] {
  const byLabel = new Map<string, SplitCategory>();
  for (const category of categories) {
    if (!byLabel.has(category.label)) byLabel.set(category.label, category);
  }
  return [...byLabel.values()]
    .sort((a, b) => {
      // Rows with no category value come last.
      if (a === UNKNOWN || b === UNKNOWN) return a === b ? 0 : a === UNKNOWN ? 1 : -1;
      const aNumber = typeof a.order === 'number';
      const bNumber = typeof b.order === 'number';
      if (aNumber && bNumber) return (a.order as number) - (b.order as number);
      if (aNumber !== bNumber) return aNumber ? -1 : 1;
      return TEXT_ORDER.compare(a.order as string, b.order as string);
    })
    .map((category) => category.label);
}

export interface ExplorerPoints {
  x: number[];
  y: number[];
  /** Colour category of each point; empty when no colour split is given. */
  color: string[];
  /** Facet category of each point; empty when no facet split is given. */
  facet: string[];
  colorCategories: string[];
  facetCategories: string[];
}

/** The rows that have both an x and a y value, with their colour and facet categories. */
export function buildPoints(
  rows: Record<string, unknown>[],
  xColumn: string,
  yColumn: string,
  color?: ExplorerSplit | null,
  facet?: ExplorerSplit | null,
): ExplorerPoints {
  const points: ExplorerPoints = { x: [], y: [], color: [], facet: [], colorCategories: [], facetCategories: [] };
  const colors = new Map<string, SplitCategory>();
  const facets = new Map<string, SplitCategory>();
  for (let index = 0; index < rows.length; index += 1) {
    const row = rows[index];
    const x = cellNumber(row[xColumn]);
    const y = cellNumber(row[yColumn]);
    if (Number.isNaN(x) || Number.isNaN(y)) continue;
    points.x.push(x);
    points.y.push(y);
    if (color) {
      const category = color.categoryOf(row, index);
      if (!colors.has(category.label)) colors.set(category.label, category);
      points.color.push(category.label);
    }
    if (facet) {
      const category = facet.categoryOf(row, index);
      if (!facets.has(category.label)) facets.set(category.label, category);
      points.facet.push(category.label);
    }
  }
  points.colorCategories = orderedCategories(colors.values());
  points.facetCategories = orderedCategories(facets.values());
  return points;
}

/** The subset of `points` at `indices`, keeping the category lists. */
export function pickPoints(points: ExplorerPoints, indices: number[]): ExplorerPoints {
  return {
    x: indices.map((i) => points.x[i]),
    y: indices.map((i) => points.y[i]),
    color: points.color.length ? indices.map((i) => points.color[i]) : [],
    facet: points.facet.length ? indices.map((i) => points.facet[i]) : [],
    colorCategories: points.colorCategories,
    facetCategories: points.facetCategories,
  };
}

/** Point indices of each category, in category order. */
export function indicesByCategory(labels: string[], categories: string[]): Map<string, number[]> {
  const groups = new Map<string, number[]>(categories.map((category) => [category, []]));
  for (let i = 0; i < labels.length; i += 1) groups.get(labels[i])?.push(i);
  return groups;
}

export interface OlsFit {
  slope: number;
  intercept: number;
  r2: number;
  xMin: number;
  xMax: number;
}

/** Least-squares line of y on x; null with fewer than two points or a constant x. */
export function olsFit(x: ArrayLike<number>, y: ArrayLike<number>): OlsFit | null {
  const n = x.length;
  if (n < 2) return null;
  let sumX = 0;
  let sumY = 0;
  let sumXY = 0;
  let sumX2 = 0;
  for (let i = 0; i < n; i += 1) {
    sumX += x[i];
    sumY += y[i];
    sumXY += x[i] * y[i];
    sumX2 += x[i] * x[i];
  }
  const denom = n * sumX2 - sumX * sumX;
  if (denom === 0) return null;
  const slope = (n * sumXY - sumX * sumY) / denom;
  const intercept = (sumY - slope * sumX) / n;
  const yMean = sumY / n;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < n; i += 1) {
    ssTot += (y[i] - yMean) ** 2;
    ssRes += (y[i] - (slope * x[i] + intercept)) ** 2;
  }
  const range = minMax(x);
  if (!range) return null;
  return { slope, intercept, r2: ssTot > 0 ? 1 - ssRes / ssTot : 0, xMin: range.min, xMax: range.max };
}

/** Up to this many points the LOWESS curve is evaluated at every point. */
export const LOWESS_EXACT_LIMIT = 5_000;
/** Above the limit the curve is evaluated at this many evenly spaced points in x order. */
export const LOWESS_ANCHORS = 500;

/**
 * LOWESS curve of y on x: at each evaluation point, a straight line fitted to
 * the nearest `span` share of the points with tricube weights, no robustness
 * iterations. Returns the curve in x order; null with fewer than three points.
 */
export function lowessCurve(
  xValues: ArrayLike<number>,
  yValues: ArrayLike<number>,
  span: number = 2 / 3,
): { x: number[]; y: number[] } | null {
  const n = xValues.length;
  if (n < 3) return null;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => xValues[a] - xValues[b]);
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    x[i] = xValues[order[i]];
    y[i] = yValues[order[i]];
  }
  const k = Math.min(n, Math.max(2, Math.floor(span * n + 1e-10)));

  let evaluate: number[];
  if (n <= LOWESS_EXACT_LIMIT) {
    evaluate = Array.from({ length: n }, (_, i) => i);
  } else {
    evaluate = Array.from({ length: LOWESS_ANCHORS }, (_, a) => Math.round((a * (n - 1)) / (LOWESS_ANCHORS - 1)));
  }

  const weights = new Float64Array(n);
  const outX: number[] = [];
  const outY: number[] = [];
  let left = 0;
  let right = k;
  for (const i of evaluate) {
    const xi = x[i];
    // Slide the window of k neighbours until it is centred on x[i].
    while (right < n && xi > (x[left] + x[right]) / 2) {
      left += 1;
      right += 1;
    }
    const radius = Math.max(xi - x[left], x[right - 1] - xi);
    let sumWeights = 0;
    for (let j = left; j < right; j += 1) {
      let weight = 1;
      if (radius > 0) {
        const distance = Math.abs(x[j] - xi) / radius;
        const inner = 1 - distance * distance * distance;
        weight = inner * inner * inner;
      }
      weights[j] = weight;
      sumWeights += weight;
    }
    let fitted = y[i];
    if (sumWeights > 0) {
      let meanX = 0;
      for (let j = left; j < right; j += 1) {
        weights[j] /= sumWeights;
        meanX += weights[j] * x[j];
      }
      let spread = 0;
      for (let j = left; j < right; j += 1) spread += weights[j] * (x[j] - meanX) ** 2;
      fitted = 0;
      for (let j = left; j < right; j += 1) {
        let p = weights[j];
        if (spread > 1e-12) p += (weights[j] * (xi - meanX) * (x[j] - meanX)) / spread;
        fitted += p * y[j];
      }
    }
    outX.push(xi);
    outY.push(fitted);
  }
  return { x: outX, y: outY };
}

/**
 * Points split into `groups` equal-count bands of y (Q1 lowest), for the
 * Quantile Scatter plot. Null when there are fewer points than bands.
 */
export function quantileGroups(
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  groups: number,
): QuantileScatterData | null {
  const n = x.length;
  if (n < groups) return null;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => y[a] - y[b]);
  const groupSize = Math.floor(n / groups);
  const labels = Array.from({ length: groups }, (_, i) => `Q${i + 1}`);
  const result: QuantileScatterData = { points: [], quantile_labels: labels, stats_per_quantile: [] };
  labels.forEach((label, qi) => {
    const start = qi * groupSize;
    const end = qi === groups - 1 ? n : (qi + 1) * groupSize;
    let sumX = 0;
    let sumY = 0;
    for (let i = start; i < end; i += 1) {
      const index = order[i];
      sumX += x[index];
      sumY += y[index];
      result.points.push({ x: x[index], y: y[index], quantile: label, quantile_index: i });
    }
    const count = end - start;
    result.stats_per_quantile.push({
      label,
      n: count,
      x_mean: count > 0 ? sumX / count : null,
      y_mean: count > 0 ? sumY / count : null,
    });
  });
  return result;
}

/** Subplot grid for `count` facet panels: up to `maxColumns` (three) across, 250px a row. */
export function facetGrid(
  count: number,
  maxColumns: number = 3,
): { columns: number; rows: number; height: number } {
  const columns = Math.max(1, Math.min(count, maxColumns));
  const rows = Math.max(1, Math.ceil(count / columns));
  return { columns, rows, height: Math.max(300, rows * 250) };
}
