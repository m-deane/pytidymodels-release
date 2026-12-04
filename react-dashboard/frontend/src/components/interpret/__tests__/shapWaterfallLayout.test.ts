/**
 * SHAP waterfall layout: row order and the narrow (phone width) geometry.
 *
 * The observation is the first explained Denmark row (2018-10-01) of
 * linear_reg fitted globally on the Algeria + Denmark rows of
 * `_md/__data/refinery_margins.csv`, as the run persisted it.
 */
import { describe, it, expect } from 'vitest';
import type { WaterfallData } from '../../../types';
import { CHART_TEXT_SIZE } from '../../charts/plotTheme';
import { NARROW_WATERFALL_WIDTH, narrowWaterfall, waterfallRows } from '../shapWaterfallLayout';

const DATA: WaterfallData = {
  base_value: 324.4406148983559,
  features: ['brent', 'dubai', 'wti', 'brent_cracking_nw_europe', 'country[T.Denmark]'],
  values: [
    -7.489185758505672, 9.262268229628834, -4.620495429195126, 23.867099450889533,
    -175.4078213843931,
  ],
  feature_values: [80.47, 78.96, 70.75, 2.02, 1.0],
  cumulative: [],
  prediction: 170.05248000678034,
  observation_index: 0,
  model_id: 'formula_1_linear_reg',
};

/** Card content width of the waterfall at a 390px viewport. */
const PHONE_WIDTH = 226;

describe('waterfallRows', () => {
  it('orders base, features by |SHAP| descending, prediction', () => {
    const rows = waterfallRows(DATA, false);
    expect(rows.map((r) => r.label)).toEqual([
      'Base: 324.44',
      'country[T.Denmark] = 1.00',
      'brent_cracking_nw_europe = 2.02',
      'dubai = 78.96',
      'brent = 80.47',
      'wti = 70.75',
      'Prediction: 170.05',
    ]);
    expect(rows.map((r) => r.text)).toEqual([
      '324.441',
      '-175.408',
      '+23.867',
      '+9.262',
      '-7.489',
      '-4.620',
      '170.052',
    ]);
    expect(rows.map((r) => r.measure)).toEqual([
      'absolute',
      'relative',
      'relative',
      'relative',
      'relative',
      'relative',
      'total',
    ]);
  });

  it('names the base and prediction rows without repeating their value when narrow', () => {
    const rows = waterfallRows(DATA, true);
    expect(rows[0].label).toBe('Base');
    expect(rows[rows.length - 1].label).toBe('Prediction');
    expect(rows[0].text).toBe('324.441');
  });
});

describe('narrowWaterfall', () => {
  const rows = waterfallRows(DATA, true);
  const geometry = narrowWaterfall(rows, PHONE_WIDTH, '#e5e7eb');

  it('is used below the narrow threshold only', () => {
    expect(PHONE_WIDTH).toBeLessThan(NARROW_WATERFALL_WIDTH);
    expect(652).toBeGreaterThan(NARROW_WATERFALL_WIDTH);
  });

  it('gives every row a label and a value at chart text size', () => {
    expect(geometry.annotations).toHaveLength(rows.length * 2);
    const texts = geometry.annotations.map((a) => a.text);
    rows.forEach((row, i) => {
      expect(texts[2 * i]).toBe(geometry.labels[i]);
      expect(texts[2 * i + 1]).toBe(row.text);
    });
    for (const a of geometry.annotations) {
      expect((a.font as { size: number }).size).toBe(CHART_TEXT_SIZE);
    }
  });

  it('wraps a long label so its lines and the value share the card width', () => {
    const valueChars = Math.max(...rows.map((r) => r.text.length));
    const charPx = CHART_TEXT_SIZE * 0.62;
    const plotWidth = PHONE_WIDTH - geometry.margin.l - geometry.margin.r;
    for (const label of geometry.labels) {
      for (const line of label.split('<br>')) {
        expect((line.length + valueChars) * charPx).toBeLessThanOrEqual(plotWidth);
      }
    }
    const long = geometry.labels[rows.findIndex((r) => r.label.startsWith('brent_cracking'))];
    expect(long.split('<br>').length).toBeGreaterThan(1);
    expect(long.replace(/<br>/g, '')).toBe('brent_cracking_nw_europe = 2.02');
  });

  it('stacks the rows top to bottom with each text above its own bar', () => {
    const [bottom, top] = geometry.yRange;
    expect(top).toBe(0);
    let previousBarEnd = 0;
    rows.forEach((_, i) => {
      const barStart = geometry.positions[i] - geometry.barWidth / 2;
      const barEnd = geometry.positions[i] + geometry.barWidth / 2;
      const textBottom = geometry.annotations[2 * i].y as number;
      const lines = geometry.labels[i].split('<br>').length;
      const textTop = textBottom - lines * Math.round(CHART_TEXT_SIZE * 1.3);
      expect(textTop).toBeGreaterThanOrEqual(previousBarEnd);
      expect(textBottom).toBeLessThanOrEqual(barStart);
      expect(barEnd).toBeLessThanOrEqual(bottom);
      expect(geometry.annotations[2 * i + 1].y).toBe(textBottom);
      previousBarEnd = barEnd;
    });
    expect(geometry.height).toBe(geometry.margin.t + bottom + geometry.margin.b);
  });

  it('keeps a label on one line when the card is wide enough for it', () => {
    const wider = narrowWaterfall(rows, 500, '#e5e7eb');
    expect(wider.labels.every((l) => !l.includes('<br>'))).toBe(true);
    expect(wider.height).toBeLessThan(geometry.height);
  });
});
