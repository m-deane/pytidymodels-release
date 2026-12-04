/**
 * Run history rules: sorting, the two-run selection, the wording of a run's
 * set-up and identity, and the sentences shown after a reopen or a settings
 * load. Pure functions; nothing is replaced.
 */

import { describe, it, expect } from 'vitest';

import { runListQuery, type RunMetricComparison } from '../../../api/experiments';
import {
  ariaSort,
  countText,
  DEFAULT_SORT,
  differenceNote,
  metricVerdict,
  nextSort,
  reopenDatasetMessage,
  settingsNotice,
  setupText,
  toggleCompared,
} from '../experimentsHelpers';
import { formatRunTime, runIdentityParts, runIdentityText } from '../runIdentity';

describe('run list query', () => {
  it('leaves defaults out and sends what was chosen', () => {
    expect(runListQuery()).toBe('limit=25&offset=0');
    expect(runListQuery({ q: '  ', status: '', fitMode: '', sort: 'ran_at', order: 'desc' })).toBe('limit=25&offset=0');
    expect(
      runListQuery({ offset: 25, q: ' margins ', status: 'failed', fitMode: 'nested', sort: 'n_models', order: 'asc' }),
    ).toBe('limit=25&offset=25&q=margins&status=failed&fit_mode=nested&sort=n_models&order=asc');
  });
});

describe('sorting', () => {
  it('starts a column in its natural order and reverses on a second click', () => {
    const byModels = nextSort(DEFAULT_SORT, 'n_models');
    expect(byModels).toEqual({ key: 'n_models', order: 'desc' });
    expect(nextSort(byModels, 'n_models')).toEqual({ key: 'n_models', order: 'asc' });
    expect(nextSort(byModels, 'name')).toEqual({ key: 'name', order: 'asc' });
    expect(nextSort(DEFAULT_SORT, 'ran_at')).toEqual({ key: 'ran_at', order: 'asc' });
    expect(ariaSort(byModels, 'n_models')).toBe('descending');
    expect(ariaSort(byModels, 'name')).toBe('none');
  });
});

describe('choosing two runs', () => {
  const run = (job_id: string) => ({ job_id });
  it('keeps the two most recent choices and unticks on a second click', () => {
    let chosen = toggleCompared([], run('a'));
    chosen = toggleCompared(chosen, run('b'));
    expect(chosen.map((r) => r.job_id)).toEqual(['a', 'b']);
    chosen = toggleCompared(chosen, run('c'));
    expect(chosen.map((r) => r.job_id)).toEqual(['b', 'c']);
    expect(toggleCompared(chosen, run('b')).map((r) => r.job_id)).toEqual(['c']);
  });
});

describe('wording', () => {
  it('describes how a run was fitted', () => {
    expect(setupText({ fit_mode: 'standard', tuning_method: 'none' })).toBe('Standard fit, not tuned');
    expect(setupText({ fit_mode: 'nested', tuning_method: 'grid' })).toBe('One model per group, tuned (grid)');
    expect(setupText({ fit_mode: null, tuning_method: 'fit_resamples' })).toBe('Resampled, not tuned');
    expect(setupText({ fit_mode: null, tuning_method: null })).toBe('Not recorded');
  });

  it('counts unfiltered and matching runs', () => {
    const base = { offset: 0, limit: 25, shown: 25, sort: DEFAULT_SORT };
    expect(countText({ ...base, total: 321, stored: 321, filtered: false })).toBe(
      'Runs 1 to 25 of 321 stored, newest first.',
    );
    expect(countText({ ...base, shown: 3, total: 3, stored: 321, filtered: true })).toBe(
      'Runs 1 to 3 of 3 matching (321 stored), newest first.',
    );
    expect(
      countText({ ...base, offset: 25, shown: 4, total: 29, stored: 321, filtered: true, sort: { key: 'name', order: 'asc' } }),
    ).toBe('Runs 26 to 29 of 29 matching (321 stored).');
    expect(countText({ ...base, shown: 0, total: 0, stored: 321, filtered: true })).toBe('No run matches.');
  });

  it('names a run by its name, data file and time, leaving out what it lacks', () => {
    const ranAt = '2026-12-03T14:43:59+00:00';
    const time = formatRunTime(ranAt);
    expect(time).not.toBeNull();
    expect(time).not.toMatch(/Run/);
    expect(runIdentityParts({ name: ' Baseline ', dataFileName: 'margins.csv', ranAt })).toEqual([
      'Baseline',
      'margins.csv',
      time,
    ]);
    expect(runIdentityText({ name: null, dataFileName: 'margins.csv', ranAt })).toBe(`margins.csv · ${time}`);
    expect(runIdentityText({ ranAt })).toBe(time);
    expect(runIdentityText({ ranAt: 'not a date' })).toBe('Stored run');
    // The label never starts with the word "Run", so 'Run "<label>"' reads once.
    expect(runIdentityText({ dataFileName: 'margins.csv', ranAt }).startsWith('Run')).toBe(false);
  });

  it('says what differs between two runs and when scores are not like for like', () => {
    expect(differenceNote([])).toBeNull();
    expect(differenceNote(['primary_metric'])).toBe('These runs differ in primary metric.');
    expect(differenceNote(['data_file_id', 'fit_mode'])).toBe(
      'These runs differ in data file and fit mode. Scores on different data or outcomes are not like for like.',
    );
  });

  it('gives a verdict only when a metric was ranked', () => {
    const side = { value: 1, split: 'test' as const, model: 'm', scope: 'model' as const };
    const row = (patch: Partial<RunMetricComparison>): RunMetricComparison => ({
      metric: 'rmse',
      minimize: true,
      a: side,
      b: side,
      better: null,
      not_ranked_reason: null,
      ...patch,
    });
    expect(metricVerdict(row({ better: 'a' }), 'Run A', 'Run B')).toBe('Run A is better');
    expect(metricVerdict(row({ better: 'tie' }), 'Run A', 'Run B')).toBe('Equal');
    expect(metricVerdict(row({ not_ranked_reason: 'different_rows' }), 'Run A', 'Run B')).toMatch(
      /^Not ranked: one score is on holdout rows/,
    );
    expect(metricVerdict(row({ not_ranked_reason: 'missing' }), 'Run A', 'Run B')).toBe(
      'Not ranked: one run has no score',
    );
  });

  it('says what a reopen did to the Data tab', () => {
    expect(reopenDatasetMessage('already_selected', 'margins.csv')).toBeNull();
    expect(reopenDatasetMessage('selected', 'margins.csv')).toBe(
      'The Data tab now holds "margins.csv", and the builder was reset for it.',
    );
    expect(reopenDatasetMessage('not_available', 'margins.csv')).toMatch(/no longer has "margins.csv"/);
    expect(reopenDatasetMessage('not_recorded', null)).toMatch(/did not record its data file/);
  });

  it('says what loading settings did', () => {
    expect(settingsNotice({ outcome: 'loaded', dataset: 'selected' }, 'margins.csv').kind).toBe('success');
    const older = settingsNotice({ outcome: 'dataset_only', dataset: 'selected' }, 'margins.csv');
    expect(older.kind).toBe('info');
    expect(older.detail).toMatch(/can restore their dataset only\. "margins.csv" is on the Data tab/);
    const gone = settingsNotice({ outcome: 'no_dataset', dataset: 'not_available' }, 'margins.csv');
    expect(gone.kind).toBe('error');
    expect(gone.detail).toMatch(/The builder is unchanged\.$/);
  });
});
