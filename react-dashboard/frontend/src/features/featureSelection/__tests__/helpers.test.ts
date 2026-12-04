import { describe, it, expect } from 'vitest';
import type { MethodResult, ParamInfo, StabilityRow, StepInfo } from '../../../api/featureSelection';
import {
  MAX_METHODS,
  MAX_STABILITY_FOLDS,
  buildConsensusRows,
  buildRunRequest,
  coerceParamValue,
  NARROW_CHART_WIDTH,
  TICK_CHAR_PX,
  TITLE_CHAR_PX,
  barPlotWidth,
  countStatuses,
  escapeCsvCell,
  fitAxisLabels,
  fitAxisTitle,
  labelCharBudget,
  parallelismText,
  fitCorrelationHeatmap,
  correlationPairs,
  planMethodColumnHeatmap,
  shortenLabel,
  shortenLabels,
  missingRequiredParams,
  resultsToCsv,
  savedDatasetLabels,
  NO_VOTE_CELL,
  selectionMatrix,
  stabilityMatrix,
  validateRunInput,
  type RunInput,
} from '../helpers';
import type { SavedDataset } from '../../../api/datasets';

function mk(partial: Partial<MethodResult> & Pick<MethodResult, 'step'>): MethodResult {
  return {
    status: 'ok',
    error: null,
    kept: [],
    dropped: [],
    scores: {},
    score_label: null,
    elapsed_seconds: 0.5,
    warnings: [],
    code: `rec.${partial.step}()`,
    ...partial,
  };
}

const RESULTS: MethodResult[] = [
  mk({ step: 'step_select_lasso', kept: ['x1', 'x2'], dropped: ['x3'] }),
  mk({ step: 'step_select_corr', kept: ['x2'], dropped: ['x1', 'x3'] }),
  mk({ step: 'step_select_boruta', status: 'error', kept: ['x3'], dropped: [], error: 'worker process exited (code -9) without a result' }),
  mk({ step: 'step_select_rfe', status: 'error', kept: ['x1'], dropped: [], error: 'ImportError: boruta' }),
  mk({ step: 'step_select_vif', status: 'skipped', kept: [], dropped: [] }),
];

describe('buildConsensusRows', () => {
  it('counts keeps over status ok results only', () => {
    const rows = buildConsensusRows(RESULTS, ['x1', 'x2', 'x3']);
    const byCol = Object.fromEntries(rows.map((r) => [r.column, r]));
    // Only the two ok methods count; the error results keeping x3/x1 are ignored.
    expect(byCol.x1.n_kept).toBe(1);
    expect(byCol.x1.kept_by).toEqual(['step_select_lasso']);
    expect(byCol.x2.n_kept).toBe(2);
    expect(byCol.x2.kept_by).toEqual(['step_select_lasso', 'step_select_corr']);
    expect(byCol.x3.n_kept).toBe(0);
    expect(rows.every((r) => r.n_methods === 2)).toBe(true);
  });

  it('sorts by n_kept descending then column name', () => {
    const rows = buildConsensusRows(RESULTS, ['x3', 'x1', 'x2']);
    expect(rows.map((r) => r.column)).toEqual(['x2', 'x1', 'x3']);
  });

  it('includes zero-keep candidates only when passed, and adds columns that appear only in results', () => {
    const noCandidates = buildConsensusRows(RESULTS);
    expect(noCandidates.map((r) => r.column)).toEqual(['x2', 'x1']);
    const extra = buildConsensusRows(
      [mk({ step: 'step_a', kept: ['zz'] })],
      ['a'],
    );
    expect(extra.map((r) => r.column)).toEqual(['zz', 'a']);
    expect(extra.find((r) => r.column === 'a')?.n_kept).toBe(0);
  });

  it('reports n_methods 0 and empty keeps when no method finished ok', () => {
    const rows = buildConsensusRows([mk({ step: 'step_x', status: 'error', kept: ['x1'] })], ['x1']);
    expect(rows).toEqual([{ column: 'x1', n_kept: 0, n_methods: 0, kept_by: [] }]);
  });
});

describe('countStatuses', () => {
  it('tallies each status', () => {
    expect(countStatuses(RESULTS)).toEqual({ ok: 2, error: 2, skipped: 1 });
  });
});

describe('parallelismText', () => {
  it('names one-at-a-time, a fixed worker count and all cores', () => {
    expect(parallelismText(1)).toMatch(/one at a time/);
    expect(parallelismText(4)).toMatch(/^Up to 4 methods run at a time/);
    expect(parallelismText(-1)).toMatch(/up to one per core/);
  });
});

describe('shortenLabel', () => {
  const NAME = 'mean_med_diesel_crack_input1_trade_month_lag2';

  it('keeps a label that fits, and every label while the budget is unknown', () => {
    expect(shortenLabel('x1', 18)).toBe('x1');
    expect(shortenLabel(NAME, NAME.length)).toBe(NAME);
    expect(shortenLabel(NAME, Infinity)).toBe(NAME);
  });

  it('cuts the middle so the start and the lag suffix both survive', () => {
    const short = shortenLabel(NAME, 18);
    expect(short).toHaveLength(18);
    expect(short).toBe('mean_med_\u2026nth_lag2');
    expect(shortenLabel('mean_med_diesel_crack_input1_trade_month_lag3', 18)).not.toBe(short);
  });
});

describe('shortenLabels', () => {
  it('moves the cut for names that would read the same, so each stays distinct', () => {
    const names = ['mean_nwe_ulsfo_crack_trade_month_lag3', 'mean_nwe_hsfo_crack_trade_month_lag3', 'totaltar'];
    // A plain middle cut reads 'mean_nwe_\u2026nth_lag3' for both series.
    expect(shortenLabel(names[0], 18)).toBe(shortenLabel(names[1], 18));
    const short = shortenLabels(names, 18);
    expect(new Set(short).size).toBe(3);
    expect(short.every((t) => t.length <= 18)).toBe(true);
    expect(short[0]).toMatch(/^mean_nwe_u.*lag3$/);
    expect(short[1]).toMatch(/^mean_nwe_h.*lag3$/);
    expect(short[2]).toBe('totaltar');
  });

  it('matches shortenLabel when nothing clashes', () => {
    const names = ['mean_med_diesel_crack_input1_trade_month_lag2', 'new_sweet_sr_margin'];
    expect(shortenLabels(names, 18)).toEqual(names.map((n) => shortenLabel(n, 18)));
    expect(shortenLabels(names, Infinity)).toEqual(names);
  });
});

describe('labelCharBudget and fitAxisLabels', () => {
  it('is unbounded before the width is known and floors at 8 characters', () => {
    expect(labelCharBudget(0, 0.4)).toBe(Infinity);
    expect(labelCharBudget(358, 0.4)).toBe(Math.floor((358 * 0.4) / TICK_CHAR_PX));
    expect(labelCharBudget(50, 0.4)).toBe(8);
  });

  it('pins ticks to the full labels only when one was shortened', () => {
    expect(fitAxisLabels(['a', 'bb'], 18)).toEqual({ text: ['a', 'bb'], px: 2 * TICK_CHAR_PX, axis: {} });
    const long = 'a_very_long_candidate_column_name';
    const fitted = fitAxisLabels(['x1', long], 12);
    expect(fitted.text).toEqual(['x1', 'a_very\u2026_name']);
    expect(fitted.px).toBe(12 * TICK_CHAR_PX);
    expect(fitted.axis).toEqual({ tickmode: 'array', tickvals: [0, 1], ticktext: fitted.text });
  });
});

describe('barPlotWidth and fitAxisTitle', () => {
  it('is unbounded before the width is known; otherwise the labels and margins come off', () => {
    expect(barPlotWidth(0, 120)).toBe(Infinity);
    expect(barPlotWidth(280, 126)).toBe(280 - 126 - 26);
    expect(barPlotWidth(100, 126)).toBe(0);
  });

  it('keeps the full title when it fits across the plot, else the short form', () => {
    const full = 'methods keeping column';
    expect(fitAxisTitle(full, Infinity, 'methods')).toBe(full);
    expect(fitAxisTitle(full, full.length * TITLE_CHAR_PX, 'methods')).toBe(full);
    // The 280 px consensus chart in the hub card: a 124 px plot area.
    expect(fitAxisTitle(full, 124, 'methods')).toBe('methods');
  });

  it('shortens with a middle ellipsis when neither form fits', () => {
    const name = 'mean_med_diesel_crack_input1_trade_month_lag2';
    const title = fitAxisTitle(name, 160);
    expect(title.length).toBeLessThanOrEqual(Math.floor(160 / TITLE_CHAR_PX));
    expect(title.startsWith('mean_med')).toBe(true);
    expect(title.endsWith('lag2')).toBe(true);
    expect(fitAxisTitle('score', 5 * TITLE_CHAR_PX, 'sc')).toBe('score');
    expect(fitAxisTitle('score', 4 * TITLE_CHAR_PX, 'sc')).toBe('sc');
  });
});

describe('fitCorrelationHeatmap', () => {
  const NAMES = Array.from({ length: 18 }, (_, i) => `refinery_cracking_margin_series_${i}`);

  it('uses the wide layout with cell values before the width is known', () => {
    expect(fitCorrelationHeatmap(0, NAMES)).toEqual({
      height: 642,
      showValues: true,
      compact: false,
      showXLabels: true,
    });
  });

  it('is compact on a phone-width chart', () => {
    const fit = fitCorrelationHeatmap(280, NAMES);
    expect(fit.compact).toBe(true);
    expect(fit.showValues).toBe(false);
    // The rows name the columns on a phone; the bottom axis does not repeat them.
    expect(fit.showXLabels).toBe(false);
  });

  it('leaves every row at least 24 px under the top margin and the slanted bottom names', () => {
    for (const count of [9, 18, 25]) {
      const names = Array.from({ length: count }, (_, i) => `refinery_cracking_margin_series_${i}`);
      const fit = fitCorrelationHeatmap(970, names);
      // 60 px of top margin and padding, up to 150 px of bottom names.
      expect((fit.height - 60 - 150) / count).toBeGreaterThanOrEqual(count <= 22 ? 24 : 20);
    }
  });

  it('prints cell values only while each cell is at least 30 px wide', () => {
    const nine = Array.from({ length: 9 }, (_, i) => `x${i}`);
    // 970 px less the 80 px name margin and the 60 px colour bar leaves 92 px a cell.
    expect(fitCorrelationHeatmap(970, nine)).toEqual({
      height: 320,
      showValues: true,
      compact: false,
      showXLabels: true,
    });
    const sixty = Array.from({ length: 60 }, (_, i) => `c${i}`);
    expect(fitCorrelationHeatmap(970, sixty).showValues).toBe(false);
  });

  it('keeps a floor of 320 px for a small matrix', () => {
    expect(fitCorrelationHeatmap(970, ['a', 'b']).height).toBe(320);
  });
});

describe('correlationPairs', () => {
  it('lists every cell and keeps a missing correlation as null, never 0', () => {
    expect(correlationPairs(['a', 'b'], [[1, null], [Number.NaN, 1]])).toEqual([
      { var1: 'a', var2: 'a', correlation: 1 },
      { var1: 'a', var2: 'b', correlation: null },
      { var1: 'b', var2: 'a', correlation: null },
      { var1: 'b', var2: 'b', correlation: 1 },
    ]);
  });
});

describe('savedDatasetLabels', () => {
  const saved = (file_id: string, name: string, rows: number, saved_at: string): SavedDataset => ({
    file_id,
    name,
    original_filename: name,
    saved_at,
    rows,
    columns: 2,
    column_names: ['a', 'b'],
    file_size_bytes: 10,
  });

  it('is "name (N rows)" when every label is distinct', () => {
    expect(
      savedDatasetLabels([
        saved('a1', 'preem.csv', 57, '2026-11-12T03:10:00Z'),
        saved('b2', 'refinery_margins.csv', 1920, '2026-11-12T03:11:00Z'),
      ]),
    ).toEqual(['preem.csv (57 rows)', 'refinery_margins.csv (1920 rows)']);
  });

  it('adds the save time to two saves of one sample, and the file id when the time repeats too', () => {
    const labels = savedDatasetLabels([
      saved('11111111-aaaa', 'preem.csv', 57, '2026-11-12T03:10:05.123456Z'),
      saved('22222222-bbbb', 'preem.csv', 57, '2026-11-12T03:12:40.5Z'),
      saved('33333333-cccc', 'other.csv', 57, '2026-11-12T03:12:40.5Z'),
    ]);
    expect(labels).toEqual([
      'preem.csv (57 rows, saved 2026-11-12 03:10:05 UTC)',
      'preem.csv (57 rows, saved 2026-11-12 03:12:40 UTC)',
      'other.csv (57 rows)',
    ]);
    const same = savedDatasetLabels([
      saved('11111111-aaaa', 'preem.csv', 57, '2026-11-12T03:10:05Z'),
      saved('22222222-bbbb', 'preem.csv', 57, '2026-11-12T03:10:05Z'),
    ]);
    expect(same).toEqual([
      'preem.csv (57 rows, saved 2026-11-12 03:10:05 UTC) [11111111]',
      'preem.csv (57 rows, saved 2026-11-12 03:10:05 UTC) [22222222]',
    ]);
    expect(new Set(same).size).toBe(2);
  });
});

describe('planMethodColumnHeatmap', () => {
  const COLUMNS = Array.from({ length: 8 }, (_, i) => `mean_nwe_ulsfo_crack_trade_month_lag${i}`);
  const METHODS = ['step_vif', 'step_select_corr'];

  it('keeps every label and the old height before the width is measured', () => {
    const plan = planMethodColumnHeatmap(0, METHODS, COLUMNS, 'share of folds');
    expect(plan.narrow).toBe(false);
    expect(plan.y.axis).toEqual({});
    expect(plan.x.tickangle).toBeUndefined();
    expect(plan.height).toBe(COLUMNS.length * 22 + 120);
    expect(plan.colorbar).toEqual({ title: { text: 'share of folds' }, thickness: 12 });
  });

  it('on a phone-width chart shortens labels to 40% of the width and puts the colour bar underneath', () => {
    const width = 358;
    expect(width).toBeLessThan(NARROW_CHART_WIDTH);
    const plan = planMethodColumnHeatmap(width, METHODS, COLUMNS, 'share of folds');
    expect(plan.narrow).toBe(true);
    expect(plan.y.px).toBeLessThanOrEqual(width * 0.4);
    expect(plan.y.axis.tickvals).toEqual(COLUMNS.map((_, i) => i));
    expect(plan.colorbar).toMatchObject({ orientation: 'h', yanchor: 'top', title: { text: 'share of folds', side: 'top' } });
    expect(plan.marginBottom).toBeGreaterThanOrEqual(60);
  });

  it('turns method labels vertical when they do not fit across their cells, and grows the height to match', () => {
    const many = ['step_select_fold_aware_importance', 'step_select_block_permutation', 'step_select_corr', 'step_vif'];
    const plan = planMethodColumnHeatmap(358, many, COLUMNS);
    expect(plan.x.tickangle).toBe(-90);
    // Vertical labels take height, so step names stay whole.
    expect(plan.x.text).toEqual(many);
    expect(plan.height).toBe(COLUMNS.length * 22 + plan.x.px + 20 + plan.marginBottom);
    expect(plan.colorbar).toBeNull();
    const wide = planMethodColumnHeatmap(1100, METHODS, COLUMNS);
    expect(wide.x.tickangle).toBe(0);
    expect(wide.y.axis).toEqual({});
  });
});

describe('escapeCsvCell', () => {
  it('quotes only when needed (RFC 4180)', () => {
    expect(escapeCsvCell('plain')).toBe('plain');
    expect(escapeCsvCell('a,b')).toBe('"a,b"');
    expect(escapeCsvCell('say "hi"')).toBe('"say ""hi"""');
    expect(escapeCsvCell('line\nbreak')).toBe('"line\nbreak"');
    expect(escapeCsvCell(null)).toBe('');
    expect(escapeCsvCell(undefined)).toBe('');
    expect(escapeCsvCell(0)).toBe('0');
  });
});

describe('resultsToCsv', () => {
  it('emits header, one flag per method (blank when not ok), and n_kept', () => {
    const csv = resultsToCsv(RESULTS, ['x1', 'x2', 'x3']);
    const lines = csv.trimEnd().split('\n');
    expect(lines[0]).toBe(
      'column,step_select_lasso,step_select_corr,step_select_boruta,step_select_rfe,step_select_vif,n_kept',
    );
    expect(lines[1]).toBe('x2,1,1,,,,2');
    expect(lines[2]).toBe('x1,1,0,,,,1');
    expect(lines[3]).toBe('x3,0,0,,,,0');
    expect(csv.endsWith('\n')).toBe(true);
  });

  it('header-only when there are no results and no candidates', () => {
    expect(resultsToCsv([])).toBe('column,n_kept\n');
  });

  it('quotes a column name containing a comma', () => {
    const csv = resultsToCsv([mk({ step: 'step_a', kept: ['a,b'] })]);
    expect(csv.split('\n')[1]).toBe('"a,b",1,1');
  });
});

describe('validateRunInput', () => {
  const base: RunInput = {
    fileId: 'f1',
    outcome: 'y',
    dateColumn: null,
    groupColumn: null,
    methods: [{ step: 'step_select_lasso', params: {} }],
  };

  it('accepts a valid input', () => {
    expect(validateRunInput(base)).toEqual([]);
  });

  it('rejects more than MAX_METHODS (25) methods', () => {
    expect(MAX_METHODS).toBe(25);
    const at25 = { ...base, methods: Array.from({ length: 25 }, (_, i) => ({ step: `s${i}`, params: {} })) };
    expect(validateRunInput(at25)).toEqual([]);
    const at26 = { ...base, methods: [...at25.methods, { step: 'extra', params: {} }] };
    expect(validateRunInput(at26)).toEqual(['Select at most 25 methods per run (currently 26).']);
  });

  it('reports missing dataset, outcome and methods', () => {
    const errs = validateRunInput({ ...base, fileId: null, outcome: null, methods: [] });
    expect(errs).toContain('Choose a dataset first.');
    expect(errs).toContain('Choose a numeric outcome column.');
    expect(errs).toContain('Select at least one method.');
  });

  it('rejects outcome equal to the date or group column, and date equal to group', () => {
    expect(validateRunInput({ ...base, dateColumn: 'y' })).toContain(
      'The outcome cannot also be the date or group column.',
    );
    expect(validateRunInput({ ...base, groupColumn: 'y' })).toContain(
      'The outcome cannot also be the date or group column.',
    );
    expect(validateRunInput({ ...base, dateColumn: 'd', groupColumn: 'd' })).toContain(
      'Date and group columns must be different.',
    );
  });

  it('accepts stability folds of 0 (off) or 2..10 and rejects anything else', () => {
    const foldMsg = 'Stability folds must be 0 (off) or a whole number from 2 to 10.';
    expect(MAX_STABILITY_FOLDS).toBe(10);
    for (const ok of [0, 2, 5, 10]) {
      expect(validateRunInput({ ...base, stabilityFolds: ok })).toEqual([]);
    }
    for (const bad of [1, 11, 2.5, -1, Number.NaN]) {
      expect(validateRunInput({ ...base, stabilityFolds: bad })).toContain(foldMsg);
    }
  });

  it('names every unset required parameter from the catalogue', () => {
    const steps: StepInfo[] = [
      step('step_select_for_model', [param('model_type', 'str', true), param('top_n', 'int', false)]),
      step('step_select_iv', [param('treatment_col', 'str', true), param('instrument_cols', 'list', true)]),
    ];
    const input: RunInput = {
      ...base,
      steps,
      methods: [
        { step: 'step_select_for_model', params: { top_n: 5 } },
        { step: 'step_select_iv', params: { treatment_col: 'x1' } },
      ],
    };
    expect(validateRunInput(input)).toEqual([
      'step_select_for_model: set the required parameter model_type.',
      'step_select_iv: set the required parameter instrument_cols.',
    ]);
    const filled = {
      ...input,
      methods: [
        { step: 'step_select_for_model', params: { model_type: 'linear' } },
        { step: 'step_select_iv', params: { treatment_col: 'x1', instrument_cols: ['z1'] } },
      ],
    };
    expect(validateRunInput(filled)).toEqual([]);
    // Without the catalogue the required check is skipped.
    expect(validateRunInput({ ...input, steps: undefined })).toEqual([]);
  });

  it('treats a blank string as unset and ignores steps missing from the catalogue', () => {
    const steps = [step('step_select_for_model', [param('model_type', 'str', true)])];
    expect(
      missingRequiredParams(
        [
          { step: 'step_select_for_model', params: { model_type: '  ' } },
          { step: 'step_not_in_catalogue', params: {} },
        ],
        steps,
      ),
    ).toEqual([{ step: 'step_select_for_model', param: 'model_type' }]);
  });
});

function param(name: string, kind: ParamInfo['kind'], required: boolean): ParamInfo {
  return { name, kind, default: null, required };
}

function step(name: string, params: ParamInfo[]): StepInfo {
  return {
    step: name,
    group: 'g',
    role: 'select',
    needs_outcome: true,
    allowlist: true,
    runnable: true,
    not_runnable_reason: null,
    params,
    heavy: false,
  };
}

describe('buildRunRequest', () => {
  it('maps input to the POST body and copies params', () => {
    const params = { alpha: 0.1 };
    const req = buildRunRequest({
      fileId: 'f1',
      outcome: 'y',
      dateColumn: '',
      groupColumn: 'region',
      methods: [{ step: 'step_select_lasso', params }],
    });
    expect(req).toEqual({
      file_id: 'f1',
      outcome: 'y',
      methods: [{ step: 'step_select_lasso', params: { alpha: 0.1 } }],
      date_column: null,
      group_column: 'region',
    });
    expect(req.methods[0].params).not.toBe(params);
  });

  it('sends n_jobs when set and stability_folds only when folds are on', () => {
    const input: RunInput = {
      fileId: 'f1',
      outcome: 'y',
      dateColumn: 'date',
      groupColumn: null,
      methods: [{ step: 'step_vif', params: {} }],
    };
    expect(buildRunRequest({ ...input, nJobs: -1, stabilityFolds: 3 })).toEqual({
      file_id: 'f1',
      outcome: 'y',
      methods: [{ step: 'step_vif', params: {} }],
      date_column: 'date',
      group_column: null,
      n_jobs: -1,
      stability_folds: 3,
    });
    const off = buildRunRequest({ ...input, nJobs: 2, stabilityFolds: 0 });
    expect(off.n_jobs).toBe(2);
    expect(Object.keys(off)).not.toContain('stability_folds');
    expect(Object.keys(off)).not.toContain('max_rows');
    expect(Object.keys(off)).not.toContain('timeout_seconds');
  });

  it('throws when file or outcome is missing', () => {
    expect(() =>
      buildRunRequest({
        fileId: null,
        outcome: 'y',
        dateColumn: null,
        groupColumn: null,
        methods: [],
      }),
    ).toThrow();
  });
});

describe('escapeCsvCell formula-injection guard', () => {
  it.each(['=HYPERLINK("http://x","a")', '+cmd|calc', '-1+1', '@SUM(A1)'])('prefixes %s', (cell) => {
    expect(escapeCsvCell(cell).replace(/^"/, '').startsWith("'")).toBe(true);
  });

  it('leaves numbers and ordinary text alone', () => {
    expect(escapeCsvCell(-1.5)).toBe('-1.5');
    expect(escapeCsvCell('x1')).toBe('x1');
  });
});

describe('coerceParamValue list parsing', () => {
  const list: ParamInfo = { name: 'lib_sizes', kind: 'list', default: null, required: false };

  it('sends an all-numeric list as numbers, including signs and exponents', () => {
    expect(coerceParamValue(list, '10, 20')).toEqual({ ok: true, value: [10, 20] });
    expect(coerceParamValue(list, '-1, +2.5, 1e-3, .5')).toEqual({ ok: true, value: [-1, 2.5, 0.001, 0.5] });
  });

  it('keeps strings when any token is not a number', () => {
    expect(coerceParamValue(list, 'brent, 2020')).toEqual({ ok: true, value: ['brent', '2020'] });
    expect(coerceParamValue(list, '0x10, 5')).toEqual({ ok: true, value: ['0x10', '5'] });
  });

  it('keeps JSON list syntax as written', () => {
    expect(coerceParamValue(list, '["2020", "2021"]')).toEqual({ ok: true, value: ['2020', '2021'] });
  });
});

describe('selectionMatrix', () => {
  const results: MethodResult[] = [
    mk({ step: 'step_vif', kept: ['x1', 'x3'], dropped: ['x2'], scores: { x1: 1.5, x2: 12, x3: 2 }, score_label: 'vif' }),
    mk({ step: 'step_select_rfe', status: 'error', kept: [], dropped: [], error: 'boom' }),
    mk({
      step: 'step_filter_anova',
      kept: ['x3'],
      dropped: ['x1', 'x2'],
      score_table: [
        { variable: 'x1', score: 0.25, rank: 2, selected: false },
        { variable: 'x3', score: 9, rank: 1, selected: true },
        { variable: 'x2', score: null, rank: 3, selected: false },
      ],
    }),
  ];
  const consensus = buildConsensusRows(results, ['x1', 'x2', 'x3']);

  it('has one row per ok method and orders columns by consensus votes', () => {
    const m = selectionMatrix(results, ['x1', 'x2', 'x3'], consensus);
    expect(m.methods).toEqual(['step_vif', 'step_filter_anova']);
    expect(m.columns).toEqual(['x3', 'x1', 'x2']);
    expect(m.z).toEqual([
      [1, 1, 0],
      [1, 0, 0],
    ]);
  });

  it('puts the score in the hover text, preferring the score table', () => {
    const m = selectionMatrix(results, ['x1', 'x2', 'x3'], consensus);
    expect(m.text[0]).toEqual(['kept, vif 2.000', 'kept, vif 1.500', 'dropped, vif 12.00']);
    expect(m.text[1]).toEqual(['kept, score 9.000', 'dropped, score 0.2500', 'dropped']);
  });

  it('gives a keep-all fallback method its own cell value and a "(no vote)" label', () => {
    const withFallback: MethodResult[] = [
      results[0],
      mk({ step: 'step_select_granger', kept: ['x1', 'x2', 'x3'], dropped: [], kept_all_fallback: true }),
    ];
    const m = selectionMatrix(withFallback, ['x1', 'x2', 'x3'], buildConsensusRows(withFallback, ['x1', 'x2', 'x3']));
    expect(m.methods).toEqual(['step_vif', 'step_select_granger (no vote)']);
    // The fallback column is never 1 (kept): it would read as a real selection.
    expect(m.z[1]).toEqual([NO_VOTE_CELL, NO_VOTE_CELL, NO_VOTE_CELL]);
    expect(m.z[1]).not.toContain(1);
    expect(m.text[1].every((t) => t.startsWith('no vote'))).toBe(true);
    expect(m.hasNoVote).toBe(true);
    expect(selectionMatrix(results, ['x1', 'x2', 'x3'], consensus).hasNoVote).toBe(false);
  });

  it('falls back to candidate order and appends candidates the consensus lacks', () => {
    expect(selectionMatrix(results, ['x2', 'x1', 'x3']).columns).toEqual(['x2', 'x1', 'x3']);
    expect(selectionMatrix(results, ['x1', 'x2', 'x3', 'x4'], consensus).columns).toEqual([
      'x3',
      'x1',
      'x2',
      'x4',
    ]);
  });
});

describe('stabilityMatrix', () => {
  const rows: StabilityRow[] = [
    { step: 'step_vif', column: 'x1', n_folds: 3, n_selected: 3, frequency: 1 },
    { step: 'step_vif', column: 'x2', n_folds: 3, n_selected: 1, frequency: 1 / 3 },
    { step: 'step_select_corr', column: 'x1', n_folds: 0, n_selected: 0, frequency: null },
    { step: 'step_select_corr', column: 'x2', n_folds: 0, n_selected: 0, frequency: null },
  ];

  it('keeps method order, follows the given column order and carries frequencies', () => {
    const m = stabilityMatrix(rows, ['x2', 'x1', 'x9']);
    expect(m.methods).toEqual(['step_vif', 'step_select_corr']);
    expect(m.columns).toEqual(['x2', 'x1']);
    expect(m.z).toEqual([
      [1 / 3, 1],
      [null, null],
    ]);
    expect(m.text).toEqual([
      ['kept in 1 of 3 folds', 'kept in 3 of 3 folds'],
      ['no fold finished', 'no fold finished'],
    ]);
  });

  it('is empty for an empty stability table', () => {
    expect(stabilityMatrix([], ['x1'])).toEqual({ methods: [], columns: [], z: [], text: [] });
  });
});
