/**
 * A stored output date is shown as that calendar day in every time zone.
 *
 * The backend sends `2024-01-01T00:00:00` with no UTC offset. The conversion
 * parsed it as local time and the results views formatted it with
 * `toISOString()`, which is UTC: east of UTC every observation moved to the
 * previous day (1 January became 31 December in the charts, the daily
 * aggregation, the date filter and the report tiles). West of UTC a date-only
 * string (`2024-01-01`) moved the same way.
 *
 * Each block below sets the process time zone before any date is created.
 */

import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { convertFromAPIResponse } from '../workflowExecutionService';
import { aggregateOutputsByPeriod } from '../../features/dashboard/model-comparison/helpers';
import { applyGlobalFiltersToOutputs } from '../../hooks/useGlobalFilters';
import { forecastSummary } from '../../components/charts/chartSummary';
import { timeSeriesFigure } from '../../components/reports/tileFigures';
import type { OutputRow } from '../../types/modelResults';

const CONFIG = {
  recipes: [],
  models: [],
  workflowSetConfig: {},
} as unknown as Parameters<typeof convertFromAPIResponse>[3];

const base = { model_id: 'm', model: 'linear_reg', wflow_id: 'wf1', split: 'train' };

// Monthly data dated the first of each month, as the backend sends it.
const API_ROWS = [
  { ...base, date: '2024-01-01T00:00:00', actuals: 10, fitted: 9, forecast: 9, residuals: 1 },
  { ...base, date: '2024-02-01T00:00:00', actuals: 20, fitted: 19, forecast: 19, residuals: 1 },
  { ...base, date: '2024-03-01T00:00:00', actuals: 30, fitted: 29, forecast: 29, residuals: 1 },
];

// The same days written without a time, as a date-only column serialises.
const DATE_ONLY_ROWS = API_ROWS.map((row) => ({ ...row, date: row.date.slice(0, 10) }));

const DAYS = ['2024-01-01', '2024-02-01', '2024-03-01'];

const ORIGINAL_TZ = process.env.TZ;

describe.each(['Asia/Tokyo', 'Europe/Stockholm', 'America/Los_Angeles', 'UTC'])(
  'output dates in %s',
  (zone) => {
    beforeAll(() => {
      process.env.TZ = zone;
    });
    afterAll(() => {
      if (ORIGINAL_TZ === undefined) delete process.env.TZ;
      else process.env.TZ = ORIGINAL_TZ;
    });

    const converted = (rows: Array<Record<string, unknown>>): OutputRow[] =>
      convertFromAPIResponse(rows, [], [], CONFIG).outputs;

    it('runs in the zone under test', () => {
      expect(Intl.DateTimeFormat().resolvedOptions().timeZone).toBe(zone);
    });

    it.each([
      ['date-time rows', API_ROWS],
      ['date-only rows', DATE_ONLY_ROWS],
    ])('keeps the stored day in the parsed date: %s', (_label, rows) => {
      const dates = converted(rows).map((o) => o.date as Date);
      expect(dates.map((d) => [d.getFullYear(), d.getMonth() + 1, d.getDate()])).toEqual([
        [2024, 1, 1],
        [2024, 2, 1],
        [2024, 3, 1],
      ]);
    });

    it.each([
      ['date-time rows', API_ROWS],
      ['date-only rows', DATE_ONLY_ROWS],
    ])('daily aggregation is keyed by the stored day: %s', (_label, rows) => {
      const daily = aggregateOutputsByPeriod(converted(rows), 'daily');
      expect(daily.map((o) => o.date)).toEqual(DAYS);
    });

    it('daily aggregation of a stored run (dates kept as backend text) uses the stored day', () => {
      const stored = API_ROWS as unknown as OutputRow[];
      expect(aggregateOutputsByPeriod(stored, 'daily').map((o) => o.date)).toEqual(DAYS);
    });

    it('weekly aggregation starts the week on the stored Sunday', () => {
      // 2024-01-01 is a Monday; its week starts on Sunday 2023-12-31.
      const weekly = aggregateOutputsByPeriod(converted(API_ROWS.slice(0, 1)), 'weekly');
      expect(weekly.map((o) => o.date)).toEqual(['2023-12-31']);
    });

    it.each([
      ['date-time rows', API_ROWS],
      ['date-only rows', DATE_ONLY_ROWS],
    ])('a date filter starting on the first stored day keeps that row: %s', (_label, rows) => {
      const outputs = converted(rows);
      const kept = applyGlobalFiltersToOutputs(outputs, [], [], '2024-01-01', '2024-02-01');
      expect(kept.map((o) => o.actuals)).toEqual([10, 20]);
    });

    it('a date filter ending the day before the first stored day keeps nothing', () => {
      const kept = applyGlobalFiltersToOutputs(converted(API_ROWS), [], [], null, '2023-12-31');
      expect(kept).toEqual([]);
    });

    it('the chart summary names the stored first and last day', () => {
      expect(forecastSummary(converted(API_ROWS))).toContain('from 2024-01-01 to 2024-03-01');
    });

    it('the report time series is drawn at the stored days', () => {
      const figure = timeSeriesFigure(converted(API_ROWS));
      expect((figure!.data[0] as { x: unknown[] }).x).toEqual(DAYS);
    });

    it('an intraday stamp keeps its written time', () => {
      const [row] = converted([{ ...base, date: '2024-01-01T18:30:00', actuals: 1, fitted: 1, residuals: 0 }]);
      const date = row.date as Date;
      expect([date.getDate(), date.getHours(), date.getMinutes()]).toEqual([1, 18, 30]);
      const figure = timeSeriesFigure([row]);
      expect((figure!.data[0] as { x: unknown[] }).x).toEqual(['2024-01-01 18:30:00']);
    });
  },
);
