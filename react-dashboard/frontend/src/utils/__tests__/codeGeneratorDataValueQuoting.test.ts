/**
 * Data-tab values (file name, outcome/date/group columns, split dates, metric,
 * engine, conformal method) reach the generated script as Python string
 * literals. A quote, backslash or newline in any of them must stay inside the
 * literal, and comments must stay on one line.
 */
import { describe, it, expect } from 'vitest';
import { generateFullScript, pyStr } from '../codeGenerator';

const HOSTILE = 'a"b\\c\nzqx';

function script(overrides: Record<string, string>) {
  return generateFullScript({
    dataConfig: {
      outcomeColumn: overrides.outcome ?? 'y',
      dateColumn: overrides.date ?? 'date',
      groupColumn: overrides.group ?? '',
      splitType: 'time' as const,
      trainTestSplit: 0.8,
      fileName: '',
      columns: [],
      columnsLoaded: false,
    },
    recipes: [{ name: 'R1', formula: 'y ~ .', steps: [] }],
    models: [{ type: 'linear_reg', name: 'LM', engine: 'sklearn', enabled: true, params: [] }],
    workflowSetConfig: {
      name: 'wf',
      fitMode: overrides.group ? ('nested' as const) : ('standard' as const),
      cvFolds: 5,
      tuningMethod: 'none' as const,
      tuningGridSize: 10,
      tuningMaxIterations: 20,
      raceBurnIn: 4,
      raceConfidence: 0.05,
      raceMinMargin: 0.05,
      simAnnealRestart: true,
      simAnnealCooling: 0.9,
      primaryMetric: 'rmse',
      metrics: ['rmse', 'rsq', 'mae'],
      parallelWorkers: 1,
    },
    timeSeriesSplitConfig: {
      splitType: 'time' as const,
      useExplicitDates: true,
      trainStartDate: overrides.trainStart ?? '2020-01-01',
      trainEndDate: '2021-01-01',
      testStartDate: '2021-01-02',
      testEndDate: '2021-06-01',
      initial: 100,
      assess: 12,
      skip: 0,
      slices: 1,
      cumulative: false,
      trainTestSplit: 0.8,
      cvEnabled: true,
      windowUnit: 'rows' as const,
    } as never,
    fileName: overrides.file ?? 'data.csv',
    includeOptional: true,
  }).fullCode;
}

describe('data-tab values are quoted as Python literals', () => {
  it('escapes a hostile file name', () => {
    const code = script({ file: HOSTILE });
    expect(code).toContain(`pd.read_csv(${pyStr(HOSTILE)})`);
    expect(code).not.toContain('pd.read_csv("a"b');
  });

  it('escapes a hostile date column everywhere it is used', () => {
    const code = script({ date: HOSTILE });
    expect(code).toContain(`df[${pyStr(HOSTILE)}] = pd.to_datetime(df[${pyStr(HOSTILE)}])`);
    expect(code).toContain(`date_column=${pyStr(HOSTILE)}`);
    expect(code).not.toMatch(/="a"b/);
  });

  it('escapes a hostile group column', () => {
    const code = script({ group: HOSTILE });
    expect(code).not.toMatch(/\["a"b/);
    expect(code).not.toMatch(/group_col="a"b/);
  });

  it('escapes a hostile split date', () => {
    const code = script({ trainStart: HOSTILE });
    expect(code).toContain(`train_start=${pyStr(HOSTILE)}`);
  });

  it('keeps comments that name a column on one line', () => {
    for (const key of ['outcome', 'date', 'group']) {
      const code = script({ [key]: HOSTILE });
      // the newline inside HOSTILE must never start a line with its tail
      expect(code.split('\n').some((l) => l.startsWith('zqx'))).toBe(false);
    }
  });
});
