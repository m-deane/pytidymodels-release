/**
 * One profile of the selected dataset for every Data Quality report tile.
 *
 * The browser holds only a preview of an uploaded file (100 rows, 500 after a
 * reload), so the profile reads the rows from `/data/explore/{file_id}`, the
 * route the Data Exploration tab uses, with the same as-of parameters. When
 * the browser already holds every row there is no request. When the request
 * fails, or the file is larger than the row limit, the profile describes the
 * rows it has and says so.
 *
 * All six tiles read one store entry, so they change together.
 */
import { useEffect, useSyncExternalStore } from 'react';
import { fetchApi } from '../../api/client';
import { appendAsOfParams, asOfIsActive, type AsOfConfig } from '../../services/asOf';
import { useWorkflowStore } from '../../store/workflowStore';
import type { ParsedCSV } from '../../utils/csvParser';

export type ColumnKind = 'numeric' | 'datetime' | 'text' | 'other';

/** Rows the profile asks the server for at most. */
export const PROFILE_ROW_LIMIT = 100_000;
/** Numeric columns in the correlation matrix at most. */
export const MAX_CORRELATION_COLUMNS = 30;
const HISTOGRAM_BINS = 20;

/**
 * Kind of a column from its dtype. Uploads carry pandas names (`float64`,
 * `int64`, `object`, `datetime64[ns]`); files parsed in the browser carry
 * `number`, `string`, `date`.
 */
export function columnKind(dtype: string | null | undefined): ColumnKind {
  const text = String(dtype ?? '').trim().toLowerCase();
  if (!text) return 'other';
  if (text.startsWith('datetime') || text === 'date' || text === 'timestamp') return 'datetime';
  if (/^(u?int|float)\d*$/.test(text) || text === 'number' || text === 'numeric' || text === 'double') {
    return 'numeric';
  }
  if (text === 'object' || text === 'string' || text === 'str' || text === 'text' || text === 'category') {
    return 'text';
  }
  return 'other';
}

export interface ColumnHistogram {
  /** Bin edges, one more than `counts`. */
  edges: number[];
  counts: number[];
}

export interface ProfileColumn {
  name: string;
  dtype: string;
  kind: ColumnKind;
  /** Rows with no value, counted from the rows. */
  missing: number;
  unique: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  histogram: ColumnHistogram | null;
}

export interface ProfileCorrelation {
  columns: string[];
  /** Pearson r over the rows where both columns have a value. */
  matrix: number[][];
  /** Numeric columns left out: constant, or too few rows in common with another column. */
  omitted: string[];
}

export interface DatasetProfile {
  /** Rows of the dataset (of the snapshot, with an as-of date). */
  rowsTotal: number;
  /** Rows the profile was computed from. */
  rowsUsed: number;
  columns: ProfileColumn[];
  correlation: ProfileCorrelation | null;
  /** "2006-01-01 to 2021-12-01", or null without a date column. */
  dateRange: string | null;
  /** Set when the profile covers fewer rows than the dataset has. */
  sampleNote: string | null;
}

function isMissing(value: unknown): boolean {
  if (value === null || value === undefined) return true;
  if (typeof value === 'number') return Number.isNaN(value);
  if (typeof value === 'string') return value.trim() === '';
  return false;
}

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function histogramOf(values: number[], min: number, max: number): ColumnHistogram {
  const width = (max - min) / HISTOGRAM_BINS;
  if (width === 0) return { edges: [min, max], counts: [values.length] };
  const counts = new Array<number>(HISTOGRAM_BINS).fill(0);
  for (const value of values) {
    counts[Math.min(Math.floor((value - min) / width), HISTOGRAM_BINS - 1)] += 1;
  }
  const edges = Array.from({ length: HISTOGRAM_BINS + 1 }, (_, i) => min + i * width);
  return { edges, counts };
}

/** Pearson r over the rows where both arrays hold a number; null when undefined. */
function pearson(a: Array<number | null>, b: Array<number | null>): number | null {
  let n = 0;
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i];
    const y = b[i];
    if (x === null || y === null) continue;
    n += 1;
    sumA += x;
    sumB += y;
  }
  if (n < 2) return null;
  const meanA = sumA / n;
  const meanB = sumB / n;
  let cov = 0;
  let varA = 0;
  let varB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i];
    const y = b[i];
    if (x === null || y === null) continue;
    cov += (x - meanA) * (y - meanB);
    varA += (x - meanA) ** 2;
    varB += (y - meanB) ** 2;
  }
  const denominator = Math.sqrt(varA * varB);
  if (denominator === 0) return null;
  return Math.max(-1, Math.min(1, cov / denominator));
}

function correlationOf(
  names: string[],
  rows: Record<string, unknown>[],
): ProfileCorrelation | null {
  const candidates = names.slice(0, MAX_CORRELATION_COLUMNS);
  if (candidates.length < 2) return null;
  const series = new Map<string, Array<number | null>>();
  for (const name of candidates) series.set(name, rows.map((row) => finiteNumber(row[name])));

  const pair = new Map<string, number | null>();
  const key = (a: string, b: string) => `${a}\u0000${b}`;
  for (let i = 0; i < candidates.length; i += 1) {
    for (let j = i; j < candidates.length; j += 1) {
      const r = pearson(series.get(candidates[i])!, series.get(candidates[j])!);
      pair.set(key(candidates[i], candidates[j]), r);
      pair.set(key(candidates[j], candidates[i]), r);
    }
  }

  // A column with an undefined correlation (constant, or no rows in common
  // with another column) is left out, not drawn as r = 0.
  let kept = [...candidates];
  const omitted: string[] = [];
  for (;;) {
    let worst: string | null = null;
    let worstCount = 0;
    for (const a of kept) {
      const undefinedPairs = kept.filter((b) => pair.get(key(a, b)) === null).length;
      if (undefinedPairs > worstCount) {
        worst = a;
        worstCount = undefinedPairs;
      }
    }
    if (worst === null) break;
    omitted.push(worst);
    kept = kept.filter((name) => name !== worst);
  }
  if (kept.length < 2) return null;
  return {
    columns: kept,
    matrix: kept.map((a) => kept.map((b) => pair.get(key(a, b)) as number)),
    omitted,
  };
}

const ISO_DAY = /^\d{4}-\d{2}-\d{2}/;

function dayOf(value: unknown): string | null {
  if (value instanceof Date) return Number.isNaN(value.getTime()) ? null : value.toISOString().slice(0, 10);
  if (typeof value !== 'string' || value.trim() === '') return null;
  if (ISO_DAY.test(value)) return value.slice(0, 10);
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? null : parsed.toISOString().slice(0, 10);
}

function dateRangeOf(
  parsedData: ParsedCSV,
  rows: Record<string, unknown>[],
  preferred: string | null | undefined,
): string | null {
  const datetimeColumns = parsedData.columns.filter((c) => columnKind(parsedData.dtypes[c]) === 'datetime');
  const column =
    preferred && parsedData.columns.includes(preferred) ? preferred : datetimeColumns[0] ?? null;
  if (!column) return null;
  let first: string | null = null;
  let last: string | null = null;
  for (const row of rows) {
    const day = dayOf(row[column]);
    if (day === null) continue;
    if (first === null || day < first) first = day;
    if (last === null || day > last) last = day;
  }
  return first !== null && last !== null ? `${first} to ${last}` : null;
}

export interface ProfileOptions {
  /** Rows of the whole dataset; defaults to `parsedData.rowCount`. */
  rowsTotal?: number;
  /** Date column chosen in the Data tab, when there is one. */
  dateColumn?: string | null;
  /** Overrides the default "Sample: first n rows of total." wording. */
  sampleNote?: string | null;
}

/** Profile computed in the browser from `rows`. */
export function profileRows(
  parsedData: ParsedCSV,
  rows: Record<string, unknown>[],
  options: ProfileOptions = {},
): DatasetProfile {
  const rowsUsed = rows.length;
  const rowsTotal = Math.max(options.rowsTotal ?? parsedData.rowCount ?? rowsUsed, rowsUsed);

  const columns: ProfileColumn[] = parsedData.columns.map((name) => {
    const dtype = parsedData.dtypes[name] || 'unknown';
    const kind = columnKind(dtype);
    let missing = 0;
    const distinct = new Set<unknown>();
    const numbers: number[] = [];
    for (const row of rows) {
      const value = row[name];
      if (isMissing(value)) {
        missing += 1;
        continue;
      }
      distinct.add(value);
      if (kind === 'numeric') {
        const number = finiteNumber(value);
        if (number !== null) numbers.push(number);
      }
    }
    const column: ProfileColumn = {
      name,
      dtype,
      kind,
      missing,
      unique: distinct.size,
      mean: null,
      std: null,
      min: null,
      max: null,
      histogram: null,
    };
    if (numbers.length > 0) {
      let sum = 0;
      let min = numbers[0];
      let max = numbers[0];
      for (const value of numbers) {
        sum += value;
        if (value < min) min = value;
        if (value > max) max = value;
      }
      const mean = sum / numbers.length;
      column.mean = mean;
      column.min = min;
      column.max = max;
      if (numbers.length > 1) {
        let squares = 0;
        for (const value of numbers) squares += (value - mean) ** 2;
        column.std = Math.sqrt(squares / (numbers.length - 1));
      }
      column.histogram = histogramOf(numbers, min, max);
    }
    return column;
  });

  const numericNames = columns.filter((c) => c.kind === 'numeric' && c.mean !== null).map((c) => c.name);
  let sampleNote: string | null = null;
  if (options.sampleNote !== undefined) sampleNote = options.sampleNote;
  else if (rowsUsed < rowsTotal) sampleNote = `Sample: first ${rowsUsed} rows of ${rowsTotal}.`;

  return {
    rowsTotal,
    rowsUsed,
    columns,
    correlation: correlationOf(numericNames, rows),
    dateRange: dateRangeOf(parsedData, rows, options.dateColumn),
    sampleNote,
  };
}

/** The outcome when it is numeric, else the first numeric column. */
export function defaultDistributionColumn(
  parsedData: ParsedCSV | null | undefined,
  outcomeColumn: string | null | undefined,
): string | undefined {
  if (!parsedData) return undefined;
  const numeric = parsedData.columns.filter((c) => columnKind(parsedData.dtypes[c]) === 'numeric');
  if (outcomeColumn && numeric.includes(outcomeColumn)) return outcomeColumn;
  return numeric[0];
}

// ---------------------------------------------------------------------------
// Shared store
// ---------------------------------------------------------------------------

export type ProfileStatus = 'none' | 'loading' | 'ready';

export interface ProfileState {
  status: ProfileStatus;
  profile: DatasetProfile | null;
}

interface ProfileSource {
  fileId: string;
  parsedData: ParsedCSV;
  asOf?: AsOfConfig | null;
  dateColumn?: string | null;
  groupColumn?: string | null;
}

const NONE: ProfileState = { status: 'none', profile: null };
const LOADING: ProfileState = { status: 'loading', profile: null };
const MAX_ENTRIES = 4;

interface ProfileEntry {
  state: ProfileState;
  /** The rows and dtypes the entry was built for; a replaced dataset misses. */
  data: unknown;
  dtypes: unknown;
}

const entries = new Map<string, ProfileEntry>();
const listeners = new Set<() => void>();

function notify(): void {
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function lookup(key: string, source: ProfileSource): ProfileState | undefined {
  const entry = entries.get(key);
  if (!entry) return undefined;
  if (entry.data !== source.parsedData.data || entry.dtypes !== source.parsedData.dtypes) return undefined;
  return entry.state;
}

function remember(key: string, source: ProfileSource, state: ProfileState): void {
  entries.delete(key);
  entries.set(key, { state, data: source.parsedData.data, dtypes: source.parsedData.dtypes });
  while (entries.size > MAX_ENTRIES) {
    const oldest = entries.keys().next().value;
    if (oldest === undefined) break;
    entries.delete(oldest);
  }
}

function sourceKey(source: ProfileSource): string {
  const asOf = asOfIsActive(source.asOf)
    ? `${source.asOf!.vintageColumn}|${source.asOf!.asOfDate}|${source.asOf!.selection}|${source.dateColumn ?? ''}|${source.groupColumn ?? ''}`
    : '';
  return [source.fileId, source.parsedData.rowCount, source.parsedData.data.length, asOf].join('::');
}

/** Every row is already in the browser and no snapshot narrows them. */
function holdsEveryRow(source: ProfileSource): boolean {
  return !asOfIsActive(source.asOf) && source.parsedData.data.length >= source.parsedData.rowCount;
}

function localProfile(source: ProfileSource): DatasetProfile {
  return profileRows(source.parsedData, source.parsedData.data, { dateColumn: source.dateColumn });
}

interface ExploreResponse {
  rows: number;
  data: Record<string, unknown>[];
}

async function loadProfile(key: string, source: ProfileSource): Promise<void> {
  const snapshot = asOfIsActive(source.asOf);
  const wanted = Math.max(source.parsedData.rowCount, source.parsedData.data.length, 1);
  const limit = Math.min(wanted, PROFILE_ROW_LIMIT);
  let profile: DatasetProfile;
  try {
    const params = new URLSearchParams({ max_rows: String(limit) });
    appendAsOfParams(params, source.asOf, source.dateColumn, source.groupColumn);
    const response = await fetchApi<ExploreResponse>(
      `/data/explore/${encodeURIComponent(source.fileId)}?${params.toString()}`,
    );
    const rows = Array.isArray(response.data) ? response.data : [];
    if (snapshot) {
      // The snapshot's row count is known only when it came back whole.
      const cut = rows.length >= limit && limit < wanted;
      profile = profileRows(source.parsedData, rows, {
        rowsTotal: rows.length,
        dateColumn: source.dateColumn,
        sampleNote: cut ? `Sample: first ${rows.length} rows of the as-of snapshot.` : null,
      });
    } else {
      profile = profileRows(source.parsedData, rows, {
        rowsTotal: Math.max(source.parsedData.rowCount, rows.length),
        dateColumn: source.dateColumn,
      });
    }
  } catch {
    profile = localProfile(source);
  }
  // A dataset replaced while the request ran keeps its own entry.
  if (lookup(key, source) !== LOADING) return;
  remember(key, source, { status: 'ready', profile });
  notify();
}

/** Current state for a source; fills the entry at once when no request is needed. */
function readProfile(key: string, source: ProfileSource): ProfileState {
  const known = lookup(key, source);
  if (known) return known;
  if (holdsEveryRow(source)) {
    const state: ProfileState = { status: 'ready', profile: localProfile(source) };
    remember(key, source, state);
    return state;
  }
  return LOADING;
}

/** Start loading a source's rows unless that was done already. */
function ensureProfile(key: string, source: ProfileSource): void {
  if (lookup(key, source)) return;
  remember(key, source, LOADING);
  void loadProfile(key, source);
}

/** Forget every profile (tests). */
export function resetDatasetProfiles(): void {
  entries.clear();
  notify();
}

/** Profile of the dataset selected in the Data tab. */
export function useDatasetProfile(): ProfileState {
  const file = useWorkflowStore((s) => s.getSelectedFile());
  const asOf = useWorkflowStore((s) => s.dataConfig.asOf);
  const dateColumn = useWorkflowStore((s) => s.dataConfig.dateColumn);
  const groupColumn = useWorkflowStore((s) => s.dataConfig.groupColumn);

  const parsedData = file?.parsedData;
  const source: ProfileSource | null =
    file && parsedData && parsedData.data.length > 0
      ? { fileId: file.id, parsedData, asOf, dateColumn, groupColumn }
      : null;
  const key = source ? sourceKey(source) : '';

  const state = useSyncExternalStore(
    subscribe,
    () => (source ? readProfile(key, source) : NONE),
    () => NONE,
  );

  useEffect(() => {
    if (source) ensureProfile(key, source);
    // `key` names the file, its row counts and the as-of settings; the rows and
    // dtypes cover a dataset replaced under the same key.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, parsedData?.data, parsedData?.dtypes]);

  return state;
}
