/**
 * Run history: the pure rules behind the table (sorting, selection for a
 * comparison, how a run's set-up is worded) and the words shown after a
 * reopen or a settings load.
 */

import type { RunMetricComparison, RunSortKey, RunSortOrder, RunSummary } from '../../api/experiments';
import type { DatasetRestore, SettingsRestore } from './runSettings';

export interface RunSort {
  key: RunSortKey;
  order: RunSortOrder;
}

export const DEFAULT_SORT: RunSort = { key: 'ran_at', order: 'desc' };

/** The order a column starts in: newest, most and best-known first; text A to Z. */
const FIRST_ORDER: Record<RunSortKey, RunSortOrder> = {
  ran_at: 'desc',
  n_models: 'desc',
  primary_value: 'asc',
  name: 'asc',
  data_file: 'asc',
  status: 'asc',
};

/** The sort after a click on a column header: a second click reverses it. */
export function nextSort(current: RunSort, key: RunSortKey): RunSort {
  if (current.key !== key) return { key, order: FIRST_ORDER[key] };
  return { key, order: current.order === 'asc' ? 'desc' : 'asc' };
}

export function ariaSort(current: RunSort, key: RunSortKey): 'ascending' | 'descending' | 'none' {
  if (current.key !== key) return 'none';
  return current.order === 'asc' ? 'ascending' : 'descending';
}

export const STATUS_FILTERS: ReadonlyArray<{ value: string; label: string }> = [
  { value: '', label: 'All statuses' },
  { value: 'completed', label: 'Completed' },
  { value: 'completed_with_errors', label: 'Completed with errors' },
  { value: 'failed', label: 'Failed' },
  { value: 'cancelled', label: 'Cancelled' },
];

const FIT_MODE_LABELS: Record<string, string> = {
  standard: 'Standard fit',
  nested: 'One model per group',
  global: 'Global fit',
};

export const FIT_MODE_FILTERS: ReadonlyArray<{ value: string; label: string }> = [
  { value: '', label: 'All fit modes' },
  ...Object.entries(FIT_MODE_LABELS).map(([value, label]) => ({ value, label })),
];

const TUNING_LABELS: Record<string, string> = {
  none: 'Not tuned',
  fit_resamples: 'Resampled, not tuned',
  grid: 'Tuned (grid)',
  tune_grid: 'Tuned (grid)',
  random: 'Tuned (random)',
  tune_random: 'Tuned (random)',
  bayes: 'Tuned (Bayesian)',
  tune_bayes: 'Tuned (Bayesian)',
  race_anova: 'Tuned (ANOVA race)',
  tune_race_anova: 'Tuned (ANOVA race)',
  race_win_loss: 'Tuned (win-loss race)',
  tune_race_win_loss: 'Tuned (win-loss race)',
  sim_anneal: 'Tuned (simulated annealing)',
  tune_sim_anneal: 'Tuned (simulated annealing)',
  genetic: 'Tuned (genetic)',
  tune_genetic: 'Tuned (genetic)',
};

export function fitModeText(fitMode: string | null | undefined): string | null {
  if (!fitMode) return null;
  return FIT_MODE_LABELS[fitMode] ?? fitMode;
}

export function tuningText(method: string | null | undefined): string | null {
  if (!method) return null;
  return TUNING_LABELS[method] ?? `Tuned (${method})`;
}

/** "Standard fit, not tuned": how the run was fitted, or "Not recorded". */
export function setupText(run: Pick<RunSummary, 'fit_mode' | 'tuning_method'>): string {
  const parts = [fitModeText(run.fit_mode), tuningText(run.tuning_method)].filter(
    (part): part is string => Boolean(part),
  );
  if (parts.length === 0) return 'Not recorded';
  return parts.map((part, index) => (index === 0 ? part : part.charAt(0).toLowerCase() + part.slice(1))).join(', ');
}

/** How many runs a comparison takes. */
export const COMPARE_COUNT = 2;

/**
 * The runs ticked for comparison after a click on one. Ticking a third run
 * drops the one ticked first, so two are always the two most recent choices.
 */
export function toggleCompared<T extends { job_id: string }>(selected: T[], run: T): T[] {
  if (selected.some((s) => s.job_id === run.job_id)) {
    return selected.filter((s) => s.job_id !== run.job_id);
  }
  return [...selected, run].slice(-COMPARE_COUNT);
}

/** The run-count line above the table. */
export function countText(page: {
  offset: number;
  limit: number;
  total: number;
  stored?: number;
  shown: number;
  filtered: boolean;
  sort: RunSort;
}): string {
  if (page.total === 0) return 'No run matches.';
  const first = page.offset + 1;
  const last = page.filtered
    ? page.offset + page.shown
    : Math.min(page.offset + page.limit, page.total);
  const order =
    page.sort.key === 'ran_at' ? (page.sort.order === 'desc' ? ', newest first' : ', oldest first') : '';
  if (!page.filtered) return `Runs ${first} to ${last} of ${page.total} stored${order}.`;
  const stored = page.stored !== undefined ? ` (${page.stored} stored)` : '';
  return `Runs ${first} to ${last} of ${page.total} matching${stored}${order}.`;
}

const DIFFERENCE_LABELS: Record<string, string> = {
  data_file_id: 'data file',
  outcome: 'outcome',
  fit_mode: 'fit mode',
  tuning_method: 'tuning',
  primary_metric: 'primary metric',
};

/**
 * What to keep in mind when reading two runs side by side, from the set-up
 * fields that differ. Empty when the runs were set up alike.
 */
export function differenceNote(differences: string[]): string | null {
  const labels = differences.map((field) => DIFFERENCE_LABELS[field]).filter(Boolean);
  if (labels.length === 0) return null;
  const list = labels.length === 1 ? labels[0] : `${labels.slice(0, -1).join(', ')} and ${labels[labels.length - 1]}`;
  const unlike = differences.includes('data_file_id') || differences.includes('outcome');
  return unlike
    ? `These runs differ in ${list}. Scores on different data or outcomes are not like for like.`
    : `These runs differ in ${list}.`;
}

/** Which run a metric favours, in words; says why when it is not ranked. */
export function metricVerdict(row: RunMetricComparison, labelA: string, labelB: string): string {
  if (row.better === 'a') return `${labelA} is better`;
  if (row.better === 'b') return `${labelB} is better`;
  if (row.better === 'tie') return 'Equal';
  if (row.not_ranked_reason === 'different_rows') {
    return 'Not ranked: one score is on holdout rows, the other on cross-validation';
  }
  return 'Not ranked: one run has no score';
}

export function splitText(split: 'test' | 'cv' | null): string {
  if (split === 'cv') return 'cross-validation';
  if (split === 'test') return 'holdout';
  return '';
}

/** What a reopen did to the Data tab, as a sentence; null when nothing changed. */
export function reopenDatasetMessage(outcome: DatasetRestore, fileName: string | null): string | null {
  const file = fileName ? `"${fileName}"` : 'its data file';
  switch (outcome) {
    case 'selected':
      return `The Data tab now holds ${file}, and the builder was reset for it.`;
    case 'not_available':
      return `The server no longer has ${file}, so the Data tab is unchanged. Upload the file again to explore it.`;
    case 'not_recorded':
      return 'This run did not record its data file, so the Data tab is unchanged.';
    default:
      return null;
  }
}

export interface Notice {
  kind: 'success' | 'info' | 'error';
  title: string;
  detail: string;
}

/** What "Load settings into builder" did, in words the user can act on. */
export function settingsNotice(result: SettingsRestore, fileName: string | null): Notice {
  const file = fileName ? `"${fileName}"` : 'its data file';
  if (result.outcome === 'loaded') {
    return {
      kind: 'success',
      title: 'Settings loaded into the builder',
      detail: `The builder now holds this run's dataset, column roles, recipes, models, split and tuning. Change what you need and run it again.`,
    };
  }
  if (result.outcome === 'dataset_only') {
    return {
      kind: 'info',
      title: 'This run stored no settings',
      detail: `Runs made before settings were stored can restore their dataset only. ${fileName ? `"${fileName}"` : 'Its data file'} is on the Data tab; set the roles, recipes and models again.`,
    };
  }
  return {
    kind: 'error',
    title: 'Settings not loaded',
    detail:
      result.dataset === 'not_recorded'
        ? 'This run did not record its data file, and settings are only loaded onto the run\'s own dataset. The builder is unchanged.'
        : `The server no longer has ${file}, and settings are only loaded onto the run's own dataset. Upload the file again, then load the settings. The builder is unchanged.`,
  };
}
