/**
 * Backtest tab helpers: the Model options, which stored backtest is reloaded
 * on opening the tab, and the headings that name the backtested workflow.
 */
import { describe, it, expect } from 'vitest';
import {
  backtestModelOptions,
  headingForModel,
  lastFinishedBacktest,
  storedBacktestTime,
} from '../backtestSetup';
import type { BacktestListRow } from '../../../types';

describe('backtestModelOptions', () => {
  it('lists each workflow of the run once, in run order', () => {
    const stats = [
      { wflow_id: 'formula_1_linear_reg' },
      { wflow_id: 'formula_1_linear_reg' },
      { wflow_id: 'formula_1_rand_forest' },
      { wflow_id: 'formula_1_linear_reg' },
    ];
    expect(backtestModelOptions(stats)).toEqual([
      { value: 'formula_1_linear_reg', label: 'formula_1_linear_reg' },
      { value: 'formula_1_rand_forest', label: 'formula_1_rand_forest' },
    ]);
  });

  it('leaves out per-group fits and rows with no workflow id', () => {
    const stats = [{ wflow_id: 'wf__north' }, { wflow_id: null }, { wflow_id: '' }, {}, { wflow_id: 'wf' }];
    expect(backtestModelOptions(stats).map((o) => o.value)).toEqual(['wf']);
  });

  it('is empty for a run with no statistics', () => {
    expect(backtestModelOptions(undefined)).toEqual([]);
    expect(backtestModelOptions(null)).toEqual([]);
  });
});

const row = (over: Partial<BacktestListRow>): BacktestListRow => ({
  backtest_id: 'b',
  status: 'completed',
  type: 'backtest_run',
  created_at: '2026-12-01T10:00:00',
  ...over,
});

describe('lastFinishedBacktest', () => {
  it('takes the most recently created finished backtest, whatever the order of the rows', () => {
    const rows = [
      row({ backtest_id: 'old', created_at: '2026-12-01T10:00:00' }),
      row({ backtest_id: 'new', created_at: '2026-12-03T09:30:00' }),
      row({ backtest_id: 'mid', created_at: '2026-12-02T10:00:00' }),
    ];
    expect(lastFinishedBacktest(rows)?.backtest_id).toBe('new');
  });

  it('passes over running and failed backtests and split previews', () => {
    const rows = [
      row({ backtest_id: 'running', status: 'running', created_at: '2026-12-05T00:00:00' }),
      row({ backtest_id: 'failed', status: 'failed', created_at: '2026-12-04T00:00:00' }),
      row({ backtest_id: 'preview', status: 'completed', type: 'vintage_cv', created_at: '2026-12-04T12:00:00' }),
      row({ backtest_id: 'done', created_at: '2026-12-01T00:00:00' }),
    ];
    expect(lastFinishedBacktest(rows)?.backtest_id).toBe('done');
  });

  it('is null when nothing finished', () => {
    expect(lastFinishedBacktest([])).toBeNull();
    expect(lastFinishedBacktest(undefined)).toBeNull();
    expect(lastFinishedBacktest([row({ status: 'failed' })])).toBeNull();
  });
});

describe('headings and times', () => {
  it('names the workflow in a heading, and leaves the heading alone without one', () => {
    expect(headingForModel('Drift Summary', 'formula_1_rand_forest')).toBe(
      'Drift Summary: formula_1_rand_forest',
    );
    expect(headingForModel('Summary Metrics', null)).toBe('Summary Metrics');
    expect(headingForModel('Summary Metrics', '  ')).toBe('Summary Metrics');
  });

  it('prints a stored timestamp to the minute without shifting it', () => {
    expect(storedBacktestTime('2026-12-03T14:05:59.123456')).toBe('2026-12-03 14:05 UTC');
    expect(storedBacktestTime('not a time')).toBe('not a time');
    expect(storedBacktestTime(null)).toBe('');
  });
});
