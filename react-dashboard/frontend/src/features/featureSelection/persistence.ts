/**
 * What the Feature Selection page keeps across a reload, in the browser only.
 *
 * localStorage holds the run settings made for each file, keyed by file id:
 * the selected methods and their parameters, stability folds, the per-group
 * settings and the column roles they were made with. The page's dataset is
 * never stored: a first visit still follows the Data tab's dataset, and the
 * saved settings are applied once that file (or any file with saved settings)
 * is profiled. A file that no longer resolves has its entry dropped.
 *
 * sessionStorage holds the last finished run of this tab, so a reload shows it
 * again, labelled as restored.
 *
 * Every function takes the storage to use and treats a missing, full or
 * blocked storage as "nothing saved".
 */

import type { FeatureSelectionRunResult } from '../../api/featureSelection';
import { DEFAULT_MIN_GROUP_ROWS, MAX_METHODS, type DatasetRoles, type SelectedMethod } from './helpers';

export const CONFIG_KEY = 'feature-selection-config';
export const LAST_RUN_KEY = 'feature-selection-last-run';
/** Files whose settings are kept; the least recently saved go first. */
export const MAX_SAVED_FILES = 20;

export interface SavedFileConfig {
  selectedMethods: SelectedMethod[];
  stabilityFolds: number;
  perGroup: boolean;
  minGroupRows: number;
  /** Picked groups; null = every group. */
  selectedGroups: string[] | null;
  /** Roles the settings were made with; they fill only roles the dataset source leaves unset. */
  roles: DatasetRoles;
  savedAt: number;
}

export interface SavedRun {
  fileId: string;
  outcome: string | null;
  dateColumn: string | null;
  groupColumn: string | null;
  /** runSettingsKey of the request that produced the result. */
  settingsKey: string | null;
  /** Epoch ms the run finished. */
  finishedAt: number;
  result: FeatureSelectionRunResult;
}

type StorageLike = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;

/** window.localStorage / sessionStorage, or null where the browser blocks it. */
export function browserStorage(kind: 'localStorage' | 'sessionStorage'): StorageLike | null {
  try {
    const storage = typeof window === 'undefined' ? undefined : window[kind];
    return storage && typeof storage.getItem === 'function' ? storage : null;
  } catch {
    return null;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function stringOrNull(value: unknown): string | null {
  return typeof value === 'string' && value !== '' ? value : null;
}

/** A stored entry as a config, or null when it is not one (an older or damaged entry). */
function parseConfig(raw: unknown): SavedFileConfig | null {
  if (!isRecord(raw) || !Array.isArray(raw.selectedMethods)) return null;
  const methods: SelectedMethod[] = [];
  for (const m of raw.selectedMethods) {
    if (!isRecord(m) || typeof m.step !== 'string' || !isRecord(m.params)) return null;
    if (!methods.some((seen) => seen.step === m.step)) methods.push({ step: m.step, params: m.params });
  }
  const folds = Number(raw.stabilityFolds);
  const minRows = Number(raw.minGroupRows);
  const groups = raw.selectedGroups;
  if (groups !== null && !(Array.isArray(groups) && groups.every((g) => typeof g === 'string'))) return null;
  const roles = isRecord(raw.roles) ? raw.roles : {};
  return {
    selectedMethods: methods.slice(0, MAX_METHODS),
    stabilityFolds: Number.isInteger(folds) && folds >= 0 ? folds : 0,
    perGroup: raw.perGroup === true,
    minGroupRows: Number.isFinite(minRows) && minRows >= 0 ? minRows : DEFAULT_MIN_GROUP_ROWS,
    selectedGroups: groups as string[] | null,
    roles: {
      outcome: stringOrNull(roles.outcome),
      date: stringOrNull(roles.date),
      group: stringOrNull(roles.group),
    },
    savedAt: Number.isFinite(Number(raw.savedAt)) ? Number(raw.savedAt) : 0,
  };
}

function readFiles(storage: StorageLike | null): Record<string, unknown> {
  if (!storage) return {};
  try {
    const parsed: unknown = JSON.parse(storage.getItem(CONFIG_KEY) ?? 'null');
    return isRecord(parsed) && isRecord(parsed.files) ? parsed.files : {};
  } catch {
    return {};
  }
}

function writeFiles(storage: StorageLike | null, files: Record<string, unknown>): void {
  if (!storage) return;
  try {
    if (Object.keys(files).length === 0) storage.removeItem(CONFIG_KEY);
    else storage.setItem(CONFIG_KEY, JSON.stringify({ version: 1, files }));
  } catch {
    // Storage full or blocked: the settings are simply not kept.
  }
}

/** The settings saved for a file, or null. */
export function readFileConfig(storage: StorageLike | null, fileId: string): SavedFileConfig | null {
  return parseConfig(readFiles(storage)[fileId]);
}

/** True when the settings are the page's defaults, so there is nothing worth keeping. */
export function isDefaultConfig(config: Omit<SavedFileConfig, 'savedAt'>): boolean {
  return (
    config.selectedMethods.length === 0 &&
    config.stabilityFolds === 0 &&
    !config.perGroup &&
    config.minGroupRows === DEFAULT_MIN_GROUP_ROWS &&
    config.selectedGroups === null
  );
}

/**
 * Save a file's settings (default settings remove its entry instead). Only
 * the MAX_SAVED_FILES most recently saved files are kept.
 */
export function writeFileConfig(
  storage: StorageLike | null,
  fileId: string,
  config: Omit<SavedFileConfig, 'savedAt'>,
  now: number = Date.now(),
): void {
  const files = { ...readFiles(storage) };
  if (isDefaultConfig(config)) {
    if (!(fileId in files)) return;
    delete files[fileId];
  } else {
    files[fileId] = { ...config, savedAt: now };
  }
  const kept = Object.entries(files)
    .map(([id, raw]) => ({ id, raw, savedAt: parseConfig(raw)?.savedAt ?? -1 }))
    .filter((entry) => entry.savedAt >= 0)
    .sort((a, b) => b.savedAt - a.savedAt)
    .slice(0, MAX_SAVED_FILES);
  writeFiles(storage, Object.fromEntries(kept.map((entry) => [entry.id, entry.raw])));
}

/** Forget a file's settings (the file no longer resolves). */
export function dropFileConfig(storage: StorageLike | null, fileId: string): void {
  const files = { ...readFiles(storage) };
  if (!(fileId in files)) return;
  delete files[fileId];
  writeFiles(storage, files);
}

/** Forget every file's settings. */
export function clearFileConfigs(storage: StorageLike | null): void {
  writeFiles(storage, {});
}

/** Keep the tab's last finished run. A result too large for the storage is not kept. */
export function writeLastRun(storage: StorageLike | null, run: SavedRun): void {
  if (!storage) return;
  try {
    storage.setItem(LAST_RUN_KEY, JSON.stringify(run));
  } catch {
    clearLastRun(storage);
  }
}

/** The tab's last finished run, or null. */
export function readLastRun(storage: StorageLike | null): SavedRun | null {
  if (!storage) return null;
  try {
    const raw: unknown = JSON.parse(storage.getItem(LAST_RUN_KEY) ?? 'null');
    if (!isRecord(raw) || typeof raw.fileId !== 'string' || !isRecord(raw.result)) return null;
    const result = raw.result;
    const shaped = result.per_group === true ? Array.isArray(result.groups) : Array.isArray(result.results);
    const finishedAt = Number(raw.finishedAt);
    if (!shaped || !Number.isFinite(finishedAt)) return null;
    return {
      fileId: raw.fileId,
      outcome: stringOrNull(raw.outcome),
      dateColumn: stringOrNull(raw.dateColumn),
      groupColumn: stringOrNull(raw.groupColumn),
      settingsKey: stringOrNull(raw.settingsKey),
      finishedAt,
      result: result as unknown as FeatureSelectionRunResult,
    };
  } catch {
    return null;
  }
}

export function clearLastRun(storage: StorageLike | null): void {
  try {
    storage?.removeItem(LAST_RUN_KEY);
  } catch {
    // Nothing to clear.
  }
}

/**
 * The saved run, when it was finished before this page load and answers the
 * page as it is now: the same file, the same roles and the same mode (pooled
 * or per group). Otherwise null.
 */
export function matchingSavedRun(
  saved: SavedRun | null,
  page: {
    fileId: string | null;
    outcome: string | null;
    dateColumn: string | null;
    groupColumn: string | null;
    perGroup: boolean;
    /** Epoch ms this page load started; only runs finished before it are restored. */
    loadedAt: number;
  },
): SavedRun | null {
  if (!saved || !page.fileId || saved.fileId !== page.fileId) return null;
  // A run of this page load is not a restored one; its result was cleared on purpose.
  if (saved.finishedAt >= page.loadedAt) return null;
  if ((saved.outcome ?? null) !== (page.outcome ?? null)) return null;
  if ((saved.dateColumn ?? null) !== (page.dateColumn ?? null)) return null;
  if ((saved.groupColumn ?? null) !== (page.groupColumn ?? null)) return null;
  const savedPerGroup = (saved.result as { per_group?: boolean }).per_group === true;
  return savedPerGroup === page.perGroup ? saved : null;
}

/** "14:05" for a run that finished today, "2026-12-02 14:05" for an earlier day (local time). */
export function runTimeText(finishedAt: number, now: number = Date.now()): string {
  const at = new Date(finishedAt);
  const pad = (n: number) => String(n).padStart(2, '0');
  const time = `${pad(at.getHours())}:${pad(at.getMinutes())}`;
  const day = (d: Date) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  return day(at) === day(new Date(now)) ? time : `${day(at)} ${time}`;
}
