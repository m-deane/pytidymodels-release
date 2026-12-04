/**
 * The Plotly figures behind the tile-scoped report charts (tileFigures.ts).
 */
import { describe, expect, it } from 'vitest';
import type { CoefficientRow, ModelStats, OutputRow } from '../../../types/modelResults';
import { modelLabeller, resolveScope } from '../reportScope';
import { profileRows } from '../datasetProfile';
import {
  actualVsFittedFigure,
  correlationPairs,
  distributionFigure,
  featureImportanceFigure,
  groupedComparisonFigure,
  metricHeatmapFigure,
  missingValuesFigure,
  modelBarFigure,
  podiumFigure,
  residualHistogramFigure,
  residualsVsFittedFigure,
  sortByDate,
  timeSeriesFigure,
  topCorrelationsFigure,
  type TileFigure,
} from '../tileFigures';

type Trace = Record<string, unknown>;
const traces = (figure: TileFigure | null): Trace[] => (figure?.data ?? []) as unknown as Trace[];

/** No NaN, Infinity or undefined anywhere in what the figure draws. */
function expectClean(figure: TileFigure | null) {
  expect(figure).not.toBeNull();
  const text = JSON.stringify({ data: figure?.data, layout: figure?.layout }, (_k, v) =>
    typeof v === 'number' && !Number.isFinite(v) ? `bad:${v}` : v === undefined ? 'bad:undefined' : v,
  );
  expect(text).not.toContain('bad:');
}

const GROUPS = ['Algeria', 'Denmark', 'Italy'];
const MODELS = ['linear_reg', 'decision_tree'];

/** 2 models x 3 groups, with distinct values per fit. */
function groupedStats(): ModelStats[] {
  const out: ModelStats[] = [];
  MODELS.forEach((model, mi) => {
    GROUPS.forEach((group, gi) => {
      out.push({
        model_id: `formula_1_${model} | ${model}`,
        model,
        wflow_id: `formula_1_${model}`,
        group,
        test_rmse: 10 * (gi + 1) + mi,
        test_mae: 8 * (gi + 1) + mi,
        test_rsq: 0.9 - 0.1 * gi - 0.05 * mi,
      });
    });
  });
  return out;
}

const output = (i: number, overrides: Partial<OutputRow> = {}): OutputRow => ({
  date: `2024-01-${String(i + 1).padStart(2, '0')}`,
  actuals: 100 + i,
  fitted: 99 + i,
  residuals: 1,
  model_id: 'm1',
  model: 'linear_reg',
  wflow_id: 'w1',
  split: 'test',
  ...overrides,
});

describe('model bar chart', () => {
  it('draws one series per group with unique model labels in each', () => {
    const stats = groupedStats();
    const figure = modelBarFigure(stats, 'test_rmse', resolveScope(stats, [], GROUPS), modelLabeller(stats));
    const data = traces(figure);
    expect(data.map((t) => t.name)).toEqual(GROUPS);
    for (const trace of data) {
      const x = trace.x as string[];
      expect(x).toEqual(MODELS);
      expect(new Set(x).size).toBe(x.length);
    }
    expect(data[1].y).toEqual([20, 21]);
    expect(figure?.layout.showlegend).toBe(true);
    expectClean(figure);
  });

  it('leaves two bars when one group is left', () => {
    const stats = groupedStats().filter((s) => s.group === 'Denmark');
    const figure = modelBarFigure(stats, 'test_rmse', resolveScope(stats, [], GROUPS), modelLabeller(stats));
    const data = traces(figure);
    expect(data).toHaveLength(1);
    expect(data[0].name).toBe('Denmark');
    expect(data.reduce((n, t) => n + (t.x as string[]).length, 0)).toBe(2);
  });

  it('draws one unnamed series on an ungrouped run and keeps a missing value missing', () => {
    const stats: ModelStats[] = [
      { model_id: 'a', model: 'lm', wflow_id: 'a', test_rmse: 2 },
      { model_id: 'b', model: 'tree', wflow_id: 'b', test_rmse: null },
    ];
    const figure = modelBarFigure(stats, 'test_rmse', resolveScope(stats, [], []), modelLabeller(stats));
    const data = traces(figure);
    expect(data).toHaveLength(1);
    expect(data[0].name).toBe('');
    expect(data[0].y).toEqual([2, null]);
    expect(figure?.layout.showlegend).toBe(false);
  });

  it('has nothing to draw when no fit has the metric', () => {
    const stats: ModelStats[] = [{ model_id: 'a', model: 'lm', wflow_id: 'a' }];
    expect(modelBarFigure(stats, 'test_rmse', resolveScope(stats, [], []), modelLabeller(stats))).toBeNull();
  });

  it('says how many models and groups were left out', () => {
    const stats: ModelStats[] = [];
    for (let m = 0; m < 25; m += 1) {
      for (let g = 0; g < 14; g += 1) {
        stats.push({ model_id: `m${m}`, model: `model_${m}`, wflow_id: `m${m}`, group: `g${g}`, test_rmse: m + g });
      }
    }
    const figure = modelBarFigure(stats, 'test_rmse', resolveScope(stats, [], []), modelLabeller(stats));
    expect(traces(figure)).toHaveLength(12);
    expect((traces(figure)[0].x as string[]).length).toBe(20);
    expect(figure?.note).toBe('Showing first 20 of 25 models. Showing first 12 of 14 groups.');
  });
});

describe('metric heatmap', () => {
  it('labels every fit once and scales colour inside each group', () => {
    const stats = groupedStats();
    const figure = metricHeatmapFigure(stats, resolveScope(stats, [], GROUPS), modelLabeller(stats));
    const [trace] = traces(figure);
    const y = trace.y as string[];
    expect(y).toHaveLength(6);
    expect(new Set(y).size).toBe(6);
    expect(y[0]).toBe('linear_reg · Algeria');
    expect(trace.x).toEqual(['RMSE', 'MAE', 'R2']);
    // In every group linear_reg has the lower RMSE and the higher R2: best = 1.
    const z = trace.z as number[][];
    expect(z[0]).toEqual([1, 1, 1]);
    expect(z[3]).toEqual([0, 0, 0]);
    // Cell text is the real value, not the colour.
    expect((trace.text as string[][])[2][0]).toBe('30.000');
    expectClean(figure);
  });

  it('keeps a missing metric missing', () => {
    const stats: ModelStats[] = [
      { model_id: 'a', model: 'lm', wflow_id: 'a', test_rmse: 1, test_mae: 2 },
      { model_id: 'b', model: 'tree', wflow_id: 'b', test_rmse: 3, test_mae: null },
    ];
    const figure = metricHeatmapFigure(stats, resolveScope(stats, [], []), modelLabeller(stats));
    const [trace] = traces(figure);
    expect(trace.y).toEqual(['lm', 'tree']);
    expect((trace.z as Array<Array<number | null>>)[1]).toEqual([0, null]);
    expect((trace.text as string[][])[1]).toEqual(['3.000', '']);
    // One fit with a value: nothing to rank it against.
    expect((trace.z as Array<Array<number | null>>)[0][1]).toBe(0.5);
  });

  it('writes an MDA fraction as a percentage in the cell and the summary', () => {
    const stats: ModelStats[] = [
      { model_id: 'a', model: 'lm', wflow_id: 'a', test_rmse: 1, test_mda: 0.62 },
      { model_id: 'b', model: 'tree', wflow_id: 'b', test_rmse: 3, test_mda: 0.008 },
    ];
    const figure = metricHeatmapFigure(stats, resolveScope(stats, [], []), modelLabeller(stats));
    const [trace] = traces(figure);
    expect(trace.x).toEqual(['RMSE', 'MDA']);
    expect((trace.text as string[][]).map((r) => r[1])).toEqual(['62.0%', '0.8%']);
    expect(figure?.summary).toContain('MDA 62.0%');
  });

  it('has nothing to draw without a test metric', () => {
    const stats: ModelStats[] = [{ model_id: 'a', model: 'logit', wflow_id: 'a' }];
    expect(metricHeatmapFigure(stats, resolveScope(stats, [], []), modelLabeller(stats))).toBeNull();
  });
});

describe('grouped metric comparison', () => {
  it('draws a negative R-squared downward and never NaN', () => {
    const stats: ModelStats[] = [
      { model_id: 'a', model: 'lm', wflow_id: 'a', test_rmse: 10, test_rsq: 0.5 },
      { model_id: 'b', model: 'tree', wflow_id: 'b', test_rmse: 20, test_rsq: -4.2 },
    ];
    const figure = groupedComparisonFigure(
      stats,
      ['test_rmse', 'test_mae', 'test_rsq'],
      modelLabeller(stats),
    );
    const data = traces(figure);
    // test_mae has no value for any fit, so it gets no series.
    expect(data.map((t) => t.name)).toEqual(['RMSE', 'R2']);
    expect(data[0].y).toEqual([0.5, 1]);
    expect(data[1].y).toEqual([0.5 / 4.2, -1]);
    // Hover carries the real values.
    expect(data[1].customdata).toEqual(['0.5000', '-4.2000']);
    expectClean(figure);
  });

  it('names the group of each fit when groups differ', () => {
    const stats = groupedStats();
    const figure = groupedComparisonFigure(stats, ['test_rmse'], modelLabeller(stats));
    const x = traces(figure)[0].x as string[];
    expect(x).toContain('decision_tree · Italy');
    expect(new Set(x).size).toBe(6);
  });
});

describe('winner podium', () => {
  it('draws the three lowest test RMSE fits as 2nd, 1st, 3rd', () => {
    const stats: ModelStats[] = [
      { model_id: 'a', model: 'lm', wflow_id: 'a', test_rmse: 0.5, test_rsq: 0.9 },
      { model_id: 'b', model: 'rf', wflow_id: 'b', test_rmse: 0.6, test_rsq: 0.8 },
      { model_id: 'c', model: 'xgb', wflow_id: 'c', test_rmse: 0.55, test_rsq: 0.85 },
      { model_id: 'd', model: 'knn', wflow_id: 'd', test_rmse: 0.9, test_rsq: 0.1 },
    ];
    const figure = podiumFigure(stats, modelLabeller(stats));
    const [trace] = traces(figure);
    expect(trace.x).toEqual(['2nd', '1st', '3rd']);
    expect(trace.y).toEqual([2, 3, 1]);
    const text = trace.text as string[];
    expect(text[0]).toContain('xgb');
    expect(text[1]).toContain('lm');
    expect(text[2]).toContain('rf');
    expect(figure?.summary).toContain('1st lm, RMSE 0.500, R2 0.900');
  });

  it('shows -- for a missing score and ranks it last', () => {
    const stats: ModelStats[] = [
      { model_id: 'a', model: 'logit', wflow_id: 'a' },
      { model_id: 'b', model: 'lm', wflow_id: 'b', test_rmse: 1 },
    ];
    const figure = podiumFigure(stats, modelLabeller(stats));
    const [trace] = traces(figure);
    expect(trace.x).toEqual(['2nd', '1st']);
    expect((trace.text as string[])[0]).toContain('logit');
    expect((trace.text as string[])[0]).toContain('RMSE --');
    expectClean(figure);
  });
});

describe('single-fit figures', () => {
  it('plots every row of the fit, with the reference line second', () => {
    const rows = Array.from({ length: 300 }, (_, i) => output(i % 28, { actuals: i, fitted: i + 1, residuals: -1 }));
    const scatter = traces(actualVsFittedFigure(rows));
    expect(scatter[0].x).toHaveLength(300);
    expect(scatter[1].x).toEqual([0, 300]);
    expect(scatter[1].y).toEqual([0, 300]);
    const residuals = traces(residualsVsFittedFigure(rows));
    expect(residuals[0].x).toHaveLength(300);
    expect(residuals[1].y).toEqual([0, 0]);
  });

  it('drops rows without a finite value and reports nothing when none is left', () => {
    const rows = [output(0, { residuals: NaN }), output(1, { residuals: 2 })];
    expect(traces(residualHistogramFigure(rows))[0].x).toEqual([2]);
    expect(residualHistogramFigure([output(0, { residuals: NaN })])).toBeNull();
    expect(residualsVsFittedFigure([output(0, { residuals: NaN })])).toBeNull();
    expect(actualVsFittedFigure([])).toBeNull();
  });

  it('orders the time series by date and keeps every point', () => {
    const rows = Array.from({ length: 120 }, (_, i) => output(0, { date: new Date(2020, 0, 120 - i), actuals: i }));
    const [trace] = traces(timeSeriesFigure(rows));
    expect(trace.y).toHaveLength(120);
    // The latest row came first; in date order its value is last.
    expect((trace.y as number[])[119]).toBe(0);
    expect((trace.y as number[])[0]).toBe(119);
    expect(sortByDate(rows)[0].actuals).toBe(119);
  });

  it('ranks drivers by absolute value and leaves the intercept out', () => {
    const rows = [
      { variable: 'Intercept', coefficient: 600 },
      { variable: 'brent', coefficient: -3 },
      { variable: 'wti', coefficient: 2 },
      { variable: 'dubai', coefficient: null },
    ].map((r) => ({ ...r, model_id: 'm', model: 'lm', wflow_id: 'm' })) as unknown as CoefficientRow[];
    const figure = featureImportanceFigure(rows, false);
    const [trace] = traces(figure);
    // Horizontal bars read top-down, so the largest is last in the arrays.
    expect(trace.y).toEqual(['wti', 'brent']);
    expect(trace.x).toEqual([2, 3]);
    expect(figure?.layout.xaxis).toMatchObject({ title: { text: '|Coefficient|' } });
    expect(featureImportanceFigure(rows, true)?.layout.xaxis).toMatchObject({ title: { text: 'Importance' } });
    expect(featureImportanceFigure([], false)).toBeNull();
  });
});

describe('dataset figures', () => {
  const parsed = {
    columns: ['date', 'a', 'b', 'c', 'flat'],
    data: [] as Record<string, unknown>[],
    dtypes: { date: 'datetime64[ns]', a: 'float64', b: 'float64', c: 'int64', flat: 'int64' },
    columnInfo: [],
    rowCount: 6,
    parseErrors: [],
  };
  const rows = [
    { date: '2024-01-01', a: 1, b: 2, c: 9, flat: 7 },
    { date: '2024-01-02', a: 2, b: 4, c: 7, flat: 7 },
    { date: '2024-01-03', a: 3, b: 6, c: null, flat: 7 },
    { date: '2024-01-04', a: 4, b: 8, c: 4, flat: 7 },
    { date: '2024-01-05', a: 5, b: 10, c: null, flat: 7 },
    { date: '2024-01-06', a: 6, b: 12, c: 1, flat: 7 },
  ];
  const profile = profileRows(parsed, rows);

  it('feeds the shared heatmap one pair per cell, without the constant column', () => {
    const pairs = correlationPairs(profile.correlation);
    expect(profile.correlation?.columns).toEqual(['a', 'b', 'c']);
    expect(profile.correlation?.omitted).toEqual(['flat']);
    expect(pairs?.pairs).toHaveLength(9);
    expect(pairs?.pairs.find((p) => p.var1 === 'a' && p.var2 === 'b')?.correlation).toBeCloseTo(1, 12);
    expect(pairs?.pairs.every((p) => Math.abs(p.correlation) <= 1)).toBe(true);
    expect(correlationPairs(null)).toBeNull();
  });

  it('ranks pairs by |r| with their full names', () => {
    const figure = topCorrelationsFigure(profile.correlation);
    const [trace] = traces(figure);
    const labels = trace.y as string[];
    // Strongest pair is drawn at the top, so it is last in the arrays.
    expect(labels[labels.length - 1]).toBe('a / b');
    expect(labels).toHaveLength(3);
    expect((trace.x as number[])[0]).toBeLessThan(0);
    expectClean(figure);
    expect(topCorrelationsFigure(null)).toBeNull();
  });

  it('names every bar of a narrow chart on its own line, cut to the width', () => {
    const columns = ['brent_cracking_nw_europe', 'brent_hydroskimming_nw_europe', 'dubai_cracking_singapore', 'wti'];
    const matrix = [
      [1, 0.99, 0.9, -0.4],
      [0.99, 1, 0.8, 0.3],
      [0.9, 0.8, 1, 0.2],
      [-0.4, 0.3, 0.2, 1],
    ];
    const figure = topCorrelationsFigure({ columns, matrix, omitted: [] }, { compact: true, labelChars: 30 });
    const [trace] = traces(figure);
    const bars = (trace.x as number[]).length;
    expect(bars).toBe(6);
    // No text on the bars themselves: a long name there is dropped or clipped.
    expect(trace.text).toBeUndefined();
    const annotations = (figure?.layout.annotations ?? []) as Array<Record<string, unknown>>;
    expect(annotations).toHaveLength(bars);
    for (const annotation of annotations) {
      const text = String(annotation.text);
      expect(text).toMatch(/\S \/ \S/);
      expect(text.length).toBeLessThanOrEqual(30);
      expect(annotation).toMatchObject({ xref: 'paper', x: 0, xanchor: 'left', showarrow: false });
    }
    // Strongest pair on top (last), shortened; hover keeps the full names.
    expect(String(annotations[bars - 1].text)).toBe('brent_c\u2026urope / brent_h\u2026urope');
    expect((trace.customdata as string[])[bars - 1]).toBe('brent_cracking_nw_europe / brent_hydroskimming_nw_europe');
    // Each name sits above its own bar and below the next one.
    const y = trace.y as number[];
    annotations.forEach((annotation, i) => {
      expect(annotation.y as number).toBeGreaterThan(y[i] + 0.15);
      expect(annotation.y as number).toBeLessThan(i + 1 - 0.27 - 0.15);
    });
    expectClean(figure);
  });

  it('charts the columns with missing values and their exact counts', () => {
    const figure = missingValuesFigure(profile);
    const [trace] = traces(figure);
    expect(trace.y).toEqual(['c']);
    expect(trace.customdata).toEqual([2]);
    expect((trace.x as number[])[0]).toBeCloseTo((2 / 6) * 100, 10);
    const clean = profileRows(parsed, rows.map((r) => ({ ...r, c: 1 })));
    expect(missingValuesFigure(clean)).toBeNull();
  });

  it('draws a distribution from the profile histogram', () => {
    const column = profile.columns.find((c) => c.name === 'a');
    const figure = distributionFigure(column);
    const [trace] = traces(figure);
    expect((trace.y as number[]).reduce((s, n) => s + n, 0)).toBe(6);
    expect((trace.x as number[])[0]).toBeGreaterThan(1);
    expect((trace.x as number[])[(trace.x as number[]).length - 1]).toBeLessThan(6);
    expect(distributionFigure(profile.columns.find((c) => c.name === 'date'))).toBeNull();
    expect(distributionFigure(undefined)).toBeNull();
  });
});
