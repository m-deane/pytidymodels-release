import { describe, it, expect, beforeEach } from 'vitest';
import type { EdaResponse, PerGroupRunResponse, RunFeatureSelectionResponse } from '../../../api/featureSelection';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { DEFAULT_MIN_GROUP_ROWS } from '../helpers';
import {
  CONFIG_KEY,
  LAST_RUN_KEY,
  MAX_SAVED_FILES,
  dropFileConfig,
  matchingSavedRun,
  readFileConfig,
  readLastRun,
  runTimeText,
  writeFileConfig,
  writeLastRun,
  type SavedRun,
} from '../persistence';

/**
 * What the Feature Selection page keeps across a reload: the run settings of
 * each file (localStorage, by file id) and the tab's last finished run
 * (sessionStorage). A reload is a fresh store over the same storage; here the
 * in-memory state is put back to its initial values with the storage left as
 * it is, which is what a reload does.
 */
const store = useFeatureSelectionStore;
const INITIAL = store.getInitialState();

/** The store as a reloaded page has it: nothing in memory, storage untouched. */
function reload(): void {
  store.setState(INITIAL, true);
}

const col = (name: string, role: 'numeric' | 'categorical' | 'datetime') => ({
  name, dtype: role === 'numeric' ? 'float64' : 'object', role, n_missing: 0, pct_missing: 0, n_unique: 5,
  mean: null, std: null, min: null, max: null, skew: null, histogram: null,
});

const EDA = {
  rows: 200,
  columns: [col('y', 'numeric'), col('x1', 'numeric'), col('x2', 'numeric'), col('country', 'categorical'), col('date', 'datetime')],
  correlation: null,
  vif: null,
  warnings: [],
} as unknown as EdaResponse;

const RUN = {
  file_id: 'f1',
  outcome: 'y',
  n_rows_used: 200,
  candidate_columns: ['x1', 'x2'],
  results: [{ step: 'step_vif', status: 'ok', error: null, kept: ['x1'], dropped: ['x2'], scores: {}, score_label: null, elapsed_seconds: 1, warnings: [], code: '' }],
  consensus: [{ column: 'x1', n_kept: 1, n_methods: 1, kept_by: ['step_vif'] }],
  warnings: [],
} as unknown as RunFeatureSelectionResponse;

/** A run that finished an hour before this test file loaded. */
const EARLIER = Date.now() - 3_600_000;

function savedRun(over: Partial<SavedRun> = {}): SavedRun {
  return {
    fileId: 'f1', outcome: 'y', dateColumn: null, groupColumn: 'country', settingsKey: '{"k":1}',
    finishedAt: EARLIER, result: RUN, ...over,
  };
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
  reload();
});

describe('run settings kept by file id', () => {
  function configure(): void {
    const s = store.getState();
    s.setDataset({ fileId: 'f1', fileName: 'panel.csv', roles: { outcome: 'y' } });
    s.setEda(EDA);
    s.setGroupColumn('country');
    s.toggleMethod('step_vif');
    s.setMethodParam('step_vif', 'threshold', 5);
    s.toggleMethod('step_select_corr');
    s.setStabilityFolds(4);
    s.setPerGroup(true);
    s.setMinGroupRows(40);
    s.setSelectedGroups(['Denmark', 'Germany']);
  }

  it('a reload brings back the methods, parameters, folds and per-group settings of the file', () => {
    configure();
    reload();
    expect(store.getState().selectedMethods).toEqual([]);

    // The page follows the Data tab's dataset again, which knows only the outcome.
    store.getState().setDataset({ fileId: 'f1', fileName: 'panel.csv', roles: { outcome: 'y' } });
    store.getState().setEda(EDA);
    const s = store.getState();
    expect(s.selectedMethods).toEqual([
      { step: 'step_vif', params: { threshold: 5 } },
      { step: 'step_select_corr', params: {} },
    ]);
    expect(s.stabilityFolds).toBe(4);
    expect(s.groupColumn).toBe('country');
    expect(s.perGroup).toBe(true);
    expect(s.minGroupRows).toBe(40);
    expect(s.selectedGroups).toEqual(['Denmark', 'Germany']);
  });

  it('stores nothing about which dataset the page shows', () => {
    configure();
    reload();
    const s = store.getState();
    expect(s.fileId).toBeNull();
    expect(s.outcome).toBeNull();
    // The Data tab's dataset is still offered as the default on a first visit.
    expect(s.defaultSourceTried).toBe(false);
  });

  it('the settings of one file are not applied to another', () => {
    configure();
    reload();
    store.getState().setDataset({ fileId: 'other', fileName: 'other.csv' });
    store.getState().setEda(EDA);
    const s = store.getState();
    expect(s.selectedMethods).toEqual([]);
    expect(s.stabilityFolds).toBe(0);
    expect(s.perGroup).toBe(false);
  });

  it('roles the source knows win over the saved ones, and per-group follows its group column', () => {
    configure();
    reload();
    // The source now names x1 as the outcome and has no group column the settings were made with.
    store.getState().setDataset({ fileId: 'f1', fileName: 'panel.csv', roles: { outcome: 'x1', group: null } });
    store.getState().setEda({ ...EDA, columns: EDA.columns.filter((c) => c.name !== 'country') });
    const s = store.getState();
    expect(s.outcome).toBe('x1');
    expect(s.groupColumn).toBeNull();
    expect(s.perGroup).toBe(false);
    expect(s.selectedGroups).toBeNull();
    expect(s.selectedMethods.map((m) => m.step)).toEqual(['step_vif', 'step_select_corr']);
  });

  it('a reload cannot overwrite the saved settings before they are read', () => {
    configure();
    reload();
    store.getState().setDataset({ fileId: 'f1', fileName: 'panel.csv' });
    // Still profiling: nothing has been written from the empty page.
    expect(readFileConfig(localStorage, 'f1')?.selectedMethods).toHaveLength(2);
  });

  it('forgetFile drops the settings and the saved run of a file that no longer resolves', () => {
    configure();
    store.getState().finishRun(RUN);
    expect(readFileConfig(localStorage, 'f1')).not.toBeNull();
    expect(readLastRun(sessionStorage)?.fileId).toBe('f1');
    store.getState().forgetFile('f1');
    expect(readFileConfig(localStorage, 'f1')).toBeNull();
    expect(readLastRun(sessionStorage)).toBeNull();
    expect(localStorage.getItem(CONFIG_KEY)).toBeNull();
  });

  it('default settings leave no entry, and only the most recent files are kept', () => {
    const base = { selectedMethods: [], stabilityFolds: 0, perGroup: false, minGroupRows: DEFAULT_MIN_GROUP_ROWS, selectedGroups: null, roles: {} };
    writeFileConfig(localStorage, 'plain', base, 1);
    expect(localStorage.getItem(CONFIG_KEY)).toBeNull();
    for (let i = 0; i < MAX_SAVED_FILES + 3; i += 1) {
      writeFileConfig(localStorage, `file${i}`, { ...base, stabilityFolds: 3 }, 100 + i);
    }
    expect(readFileConfig(localStorage, 'file0')).toBeNull();
    expect(readFileConfig(localStorage, 'file2')).toBeNull();
    expect(readFileConfig(localStorage, 'file3')?.stabilityFolds).toBe(3);
    dropFileConfig(localStorage, 'file3');
    expect(readFileConfig(localStorage, 'file3')).toBeNull();
  });

  it('a damaged entry reads as nothing saved', () => {
    localStorage.setItem(CONFIG_KEY, '{"version":1,"files":{"f1":{"selectedMethods":"oops"}}}');
    expect(readFileConfig(localStorage, 'f1')).toBeNull();
    localStorage.setItem(CONFIG_KEY, 'not json');
    expect(readFileConfig(localStorage, 'f1')).toBeNull();
    expect(readFileConfig(null, 'f1')).toBeNull();
  });
});

describe('the last run of the tab', () => {
  it('a finished run is kept with its file, roles, settings key and time', () => {
    const s = store.getState();
    s.setDataset({ fileId: 'f1', fileName: 'panel.csv', roles: { outcome: 'y' } });
    s.setEda(EDA);
    s.startRun('run-1', '{"k":1}');
    const before = Date.now();
    store.getState().finishRun(RUN);
    const saved = readLastRun(sessionStorage)!;
    expect(saved).toMatchObject({ fileId: 'f1', outcome: 'y', groupColumn: null, settingsKey: '{"k":1}' });
    expect(saved.result).toEqual(RUN);
    expect(saved.finishedAt).toBeGreaterThanOrEqual(before);
    expect(store.getState().runRestored).toBe(false);
  });

  it('a reload shows it again as a restored result with the time it finished', () => {
    writeLastRun(sessionStorage, savedRun({ groupColumn: null }));
    store.getState().setDataset({ fileId: 'f1', fileName: 'panel.csv', roles: { outcome: 'y' } });
    expect(store.getState().runResult).toBeNull();
    store.getState().setEda(EDA);
    const s = store.getState();
    expect(s.runResult).toEqual(RUN);
    expect(s.runRestored).toBe(true);
    expect(s.runFinishedAt).toBe(EARLIER);
    expect(s.runSettings).toBe('{"k":1}');
  });

  it('is not restored for another file, other roles or the other mode', () => {
    const page = { fileId: 'f1', outcome: 'y', dateColumn: null, groupColumn: 'country', perGroup: false, loadedAt: Date.now() };
    expect(matchingSavedRun(savedRun(), page)).not.toBeNull();
    expect(matchingSavedRun(savedRun(), { ...page, fileId: 'f2' })).toBeNull();
    expect(matchingSavedRun(savedRun(), { ...page, outcome: 'x1' })).toBeNull();
    expect(matchingSavedRun(savedRun(), { ...page, groupColumn: null })).toBeNull();
    expect(matchingSavedRun(savedRun(), { ...page, dateColumn: 'date' })).toBeNull();
    expect(matchingSavedRun(savedRun(), { ...page, perGroup: true })).toBeNull();
    const perGroup = { per_group: true, groups: [] } as unknown as PerGroupRunResponse;
    expect(matchingSavedRun(savedRun({ result: perGroup }), { ...page, perGroup: true })).not.toBeNull();
    expect(matchingSavedRun(null, page)).toBeNull();
  });

  it('a run of this page load is not brought back after its result was cleared', () => {
    const s = store.getState();
    s.setDataset({ fileId: 'f1', fileName: 'panel.csv', roles: { outcome: 'y' } });
    s.setEda(EDA);
    s.finishRun(RUN);
    // Changing a role clears the result; setting it back profiles the file again.
    store.getState().setOutcome('x1');
    store.getState().setOutcome('y');
    store.getState().setEda(EDA);
    expect(store.getState().runResult).toBeNull();
  });

  it('starting a run drops the saved copy, and a finished run is no longer marked restored', () => {
    writeLastRun(sessionStorage, savedRun({ groupColumn: null }));
    store.getState().setDataset({ fileId: 'f1', fileName: 'panel.csv', roles: { outcome: 'y' } });
    store.getState().setEda(EDA);
    store.getState().startRun('run-2', '{"k":2}');
    expect(sessionStorage.getItem(LAST_RUN_KEY)).toBeNull();
    expect(store.getState().runRestored).toBe(false);
    store.getState().finishRun(RUN);
    expect(store.getState().runRestored).toBe(false);
    expect(readLastRun(sessionStorage)?.settingsKey).toBe('{"k":2}');
  });

  it('a damaged or oversized entry reads as nothing saved', () => {
    sessionStorage.setItem(LAST_RUN_KEY, '{"fileId":"f1","finishedAt":1,"result":{"nothing":true}}');
    expect(readLastRun(sessionStorage)).toBeNull();
    const full = {
      getItem: () => null,
      setItem: () => {
        throw new Error('QuotaExceededError');
      },
      removeItem: () => undefined,
    };
    expect(() => writeLastRun(full, savedRun())).not.toThrow();
  });

  it('runTimeText gives the time today and the date before today', () => {
    const noon = new Date(2026, 11, 3, 12, 0).getTime();
    expect(runTimeText(new Date(2026, 11, 3, 9, 5).getTime(), noon)).toBe('09:05');
    expect(runTimeText(new Date(2026, 11, 2, 14, 30).getTime(), noon)).toBe('2026-12-02 14:30');
  });
});
