/**
 * Scatter explorer data rules, checked on the dashboard's own sample files
 * (react-dashboard/backend/sample_data).
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  LOWESS_ANCHORS,
  MAX_FACET_PANELS,
  PLOT_TYPE_OPTIONS,
  PLOT_TYPE_SUPPORT,
  TRENDLINE_OPTIONS,
  buildPoints,
  columnSplit,
  datePartSplits,
  facetGrid,
  indicesByCategory,
  isFacetable,
  lowessCurve,
  olsFit,
  orderedCategories,
  pickPoints,
  quantileGroups,
} from '../scatterExplorerData';

const SAMPLE_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../../../backend/sample_data');

/** Rows as the explore route sends them: numbers as numbers, an empty cell as null. */
function readSample(name: string, numeric: string[]): Record<string, unknown>[] {
  const lines = readFileSync(path.join(SAMPLE_DIR, name), 'utf8').trim().split(/\r?\n/);
  const header = lines[0].split(',');
  return lines.slice(1).map((line) => {
    const cells = line.split(',');
    const row: Record<string, unknown> = {};
    header.forEach((column, i) => {
      const cell = cells[i] ?? '';
      row[column] = cell === '' ? null : numeric.includes(column) ? Number(cell) : cell;
    });
    return row;
  });
}

const refinery = readSample('refinery_margins.csv', ['refinery_kbd', 'brent']);
const [month, quarter, year] = datePartSplits('date');
const country = columnSplit('country');

function jodiByCountry(countries: string[]): Record<string, unknown>[] {
  const byDate = new Map<string, Record<string, unknown>>();
  for (const row of readSample('jodi_crude_production.csv', ['value'])) {
    if (!countries.includes(String(row.country))) continue;
    const date = String(row.date);
    const entry = byDate.get(date) ?? { date, ...Object.fromEntries(countries.map((c) => [c, null])) };
    entry[String(row.country)] = row.value;
    byDate.set(date, entry);
  }
  return [...byDate.values()];
}

function movingAverage(x: number[], y: number[]): number[] {
  const sortedY = x
    .map((value, index) => ({ value, y: y[index] }))
    .sort((a, b) => a.value - b.value)
    .map((p) => p.y);
  const window = Math.max(3, Math.round(sortedY.length * 0.1));
  return sortedY.map((_, i) => {
    const slice = sortedY.slice(Math.max(0, i - Math.floor(window / 2)), Math.min(sortedY.length, i + Math.ceil(window / 2)));
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });
}

describe('buildPoints', () => {
  it('leaves out a month one country did not report and keeps its real zeros', () => {
    const wide = jodiByCountry(['Algeria', 'Argentina']);
    expect(wide).toHaveLength(270);
    const points = buildPoints(wide, 'Argentina', 'Algeria');
    expect(points.x).toHaveLength(252);
    expect(points.y).toHaveLength(252);
    expect(points.x.filter((v) => v === 0)).toHaveLength(29);
  });

  it('orders month colours January to December', () => {
    const points = buildPoints(refinery, 'brent', 'refinery_kbd', month);
    expect(points.x).toHaveLength(1920);
    expect(points.colorCategories).toEqual([
      'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
    ]);
    expect(buildPoints(refinery, 'brent', 'refinery_kbd', quarter).colorCategories).toEqual(['Q1', 'Q2', 'Q3', 'Q4']);
  });

  it('orders years numerically', () => {
    const points = buildPoints(refinery, 'brent', 'refinery_kbd', year);
    expect(points.colorCategories).toEqual(Array.from({ length: 16 }, (_, i) => String(2006 + i)));
  });

  it('facets by country with year colours inside each panel', () => {
    const points = buildPoints(refinery, 'brent', 'refinery_kbd', year, country);
    expect(points.facetCategories).toHaveLength(10);
    expect(isFacetable(points.facetCategories.length)).toBe(true);
    for (const [name, indices] of indicesByCategory(points.facet, points.facetCategories)) {
      const panel = pickPoints(points, indices);
      expect(panel.x, name).toHaveLength(192);
      expect(new Set(panel.color).size, name).toBe(16);
    }
  });

  it('puts a row without a category value under "unknown", last', () => {
    const rows = [
      { x: 1, y: 1, g: 'b' },
      { x: 2, y: 2 },
      { x: 3, y: 3, g: 'a' },
    ];
    expect(buildPoints(rows, 'x', 'y', columnSplit('g')).colorCategories).toEqual(['a', 'b', 'unknown']);
  });
});

describe('orderedCategories', () => {
  it('sorts numbers numerically and numeric text in number order', () => {
    expect(orderedCategories([10, 2, 1].map((n) => ({ label: String(n), order: n })))).toEqual(['1', '2', '10']);
    expect(orderedCategories(['10', '2', '1', 'b', 'a'].map((s) => ({ label: s, order: s })))).toEqual([
      '1', '2', '10', 'a', 'b',
    ]);
  });
});

describe('facets', () => {
  it('draws at most 20 panels', () => {
    expect(isFacetable(MAX_FACET_PANELS)).toBe(true);
    expect(isFacetable(MAX_FACET_PANELS + 1)).toBe(false);
    expect(isFacetable(0)).toBe(false);
    // refinery_kbd has far more than 20 distinct values.
    const points = buildPoints(refinery, 'brent', 'refinery_kbd', null, columnSplit('refinery_kbd'));
    expect(isFacetable(points.facetCategories.length)).toBe(false);
  });

  it('lays panels out three across', () => {
    expect(facetGrid(10)).toEqual({ columns: 3, rows: 4, height: 1000 });
    expect(facetGrid(2)).toEqual({ columns: 2, rows: 1, height: 300 });
    // A narrow explorer stacks its panels.
    expect(facetGrid(10, 1)).toEqual({ columns: 1, rows: 10, height: 2500 });
    expect(facetGrid(5, 2)).toEqual({ columns: 2, rows: 3, height: 750 });
  });
});

describe('plot type support', () => {
  it('says which controls each plot type uses', () => {
    expect(PLOT_TYPE_SUPPORT).toEqual({
      scatter: { color: true, trendline: true, facet: true },
      joint: { color: true, trendline: false, facet: false },
      regression: { color: true, trendline: false, facet: false },
      contour: { color: false, trendline: false, facet: false },
      hexbin: { color: false, trendline: false, facet: false },
      quantile_scatter: { color: false, trendline: false, facet: false },
    });
    expect(PLOT_TYPE_OPTIONS.map((o) => o.label)).toEqual([
      'Scatter', 'Joint', 'Regression', 'Contour', 'Hexbin', 'Quantile Scatter',
    ]);
    expect(TRENDLINE_OPTIONS.map((o) => o.label)).toEqual(['None', 'OLS', 'LOWESS']);
  });
});

describe('lowessCurve', () => {
  // Reference: statsmodels lowess(refinery_kbd, brent, frac=2/3, it=0, delta=0.0).
  it('equals the statsmodels fit on Algeria (192 rows)', () => {
    const algeria = buildPoints(refinery.filter((r) => r.country === 'Algeria'), 'brent', 'refinery_kbd');
    const curve = lowessCurve(algeria.x, algeria.y)!;
    expect(curve.y).toHaveLength(192);
    const expected: Array<[number, number]> = [
      [0, 571.702736], [1, 557.46761], [2, 557.050292], [96, 497.154982], [191, 460.247961],
    ];
    for (const [index, value] of expected) expect(Math.abs(curve.y[index] - value), `y[${index}]`).toBeLessThan(1e-6);
  });

  it('equals the statsmodels fit on all 1,920 rows and is not a moving average', () => {
    const all = buildPoints(refinery, 'brent', 'refinery_kbd');
    const curve = lowessCurve(all.x, all.y)!;
    expect(curve.y).toHaveLength(1920);
    const expected: Array<[number, number]> = [[0, 1209.494771], [960, 1278.554176], [1919, 1263.931417]];
    for (const [index, value] of expected) expect(Math.abs(curve.y[index] - value), `y[${index}]`).toBeLessThan(1e-6);
    expect([...curve.x]).toEqual([...all.x].sort((a, b) => a - b));

    const average = movingAverage(all.x, all.y);
    const gap = Math.max(...curve.y.map((value, i) => Math.abs(value - average[i])));
    expect(gap).toBeGreaterThan(1);
  });

  it('recovers a straight line exactly', () => {
    const x = Array.from({ length: 50 }, (_, i) => i);
    const curve = lowessCurve(x, x.map((v) => 3 * v + 2))!;
    curve.y.forEach((value, i) => expect(value).toBeCloseTo(3 * curve.x[i] + 2, 8));
  });

  it('is evaluated at 500 points above 5,000 rows', () => {
    const n = 20_000;
    const x = Array.from({ length: n }, (_, i) => (i * 37) % n);
    const curve = lowessCurve(x, x.map((v) => Math.sin(v / 2000)))!;
    expect(curve.x).toHaveLength(LOWESS_ANCHORS);
    expect(curve.x[0]).toBe(0);
    expect(curve.x[curve.x.length - 1]).toBe(n - 1);
    expect(curve.y.every(Number.isFinite)).toBe(true);
  });

  it('needs three points and survives a constant x', () => {
    expect(lowessCurve([1, 2], [1, 2])).toBeNull();
    const flat = lowessCurve([1, 1, 1, 1], [1, 2, 3, 6])!;
    expect(flat.y).toHaveLength(4);
    expect(flat.y.every(Number.isFinite)).toBe(true);
  });
});

describe('olsFit', () => {
  it('fits slope, intercept and R squared', () => {
    const fit = olsFit([1, 2, 3, 4], [3, 5, 7, 9])!;
    expect(fit.slope).toBeCloseTo(2, 12);
    expect(fit.intercept).toBeCloseTo(1, 12);
    expect(fit.r2).toBeCloseTo(1, 12);
    expect([fit.xMin, fit.xMax]).toEqual([1, 4]);
  });

  it('returns null for one point or a constant x', () => {
    expect(olsFit([1], [1])).toBeNull();
    expect(olsFit([2, 2, 2], [1, 2, 3])).toBeNull();
  });
});

describe('quantileGroups', () => {
  it('splits by y into equal bands, lowest first', () => {
    const data = quantileGroups([1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1], 4)!;
    expect(data.quantile_labels).toEqual(['Q1', 'Q2', 'Q3', 'Q4']);
    expect(data.stats_per_quantile.map((s) => s.n)).toEqual([2, 2, 2, 2]);
    expect(data.stats_per_quantile[0]).toEqual({ label: 'Q1', n: 2, x_mean: 7.5, y_mean: 1.5 });
    expect(data.points.filter((p) => p.quantile === 'Q4').map((p) => p.y).sort()).toEqual([7, 8]);
  });

  it('needs at least one point per band', () => {
    expect(quantileGroups([1, 2], [1, 2], 4)).toBeNull();
  });
});
