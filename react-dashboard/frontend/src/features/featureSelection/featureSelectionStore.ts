/**
 * Feature Selection page state.
 *
 * Deliberately NOT persisted to workflowStore: the page keeps its own dataset
 * and roles. Its dataset picker reads the Data tab's datasets from the
 * workflow store and never writes to it. The dataset itself is not stored
 * anywhere, so a first visit follows the Data tab's dataset.
 *
 * Two things survive a reload (see persistence.ts): the run settings made for
 * each file (methods, parameters, stability folds, per-group settings), kept
 * in localStorage by file id and applied the first time that file is
 * profiled, and the tab's last finished run, kept in sessionStorage and shown
 * again as a restored result.
 */

import { useMemo } from 'react';
import { create } from 'zustand';
import {
  isPerGroupResult,
  type CrossGroupRow,
  type EdaResponse,
  type FeatureSelectionRunResult,
  type GroupCount,
  type MethodResult,
  type PerGroupRunResponse,
  type RunFeatureSelectionResponse,
  type RunStatus,
  type StepInfo,
} from '../../api/featureSelection';
import {
  DEFAULT_MIN_GROUP_ROWS,
  DEFAULT_N_JOBS,
  MAX_METHODS,
  applicableRoles,
  crossGroupRows,
  defaultCrossGroupK,
  isVotingResult,
  groupViewResult,
  paramErrorStep,
  type DatasetRoles,
  type PageUpload,
  type SelectedMethod,
} from './helpers';
import {
  browserStorage,
  clearFileConfigs,
  clearLastRun,
  dropFileConfig,
  matchingSavedRun,
  readFileConfig,
  readLastRun,
  writeFileConfig,
  writeLastRun,
} from './persistence';

export interface FeatureSelectionState {
  // Dataset
  fileId: string | null;
  fileName: string | null;
  /** Picker entry the dataset came from; null for none. */
  sourceKey: string | null;
  /** Roles the source knows for the dataset, applied once its columns are profiled. */
  pendingRoles: DatasetRoles | null;
  /** Files uploaded from this page this session. */
  pageUploads: PageUpload[];
  /** The Data tab's dataset was offered as the default once; it is not re-applied. */
  defaultSourceTried: boolean;
  /** File id whose saved settings were looked up; settings are saved only after that. */
  configRestoredFor: string | null;
  columns: string[];
  rowCount: number | null;
  edaLoading: boolean;
  eda: EdaResponse | null;
  edaError: string | null;

  // Column roles
  outcome: string | null;
  dateColumn: string | null;
  groupColumn: string | null;

  // Per-group mode (needs a group column)
  /** Run each method on each group's own rows. Off = one pooled run. */
  perGroup: boolean;
  /** Groups with fewer usable rows are skipped. */
  minGroupRows: number;
  /** Picked groups; null = every group. */
  selectedGroups: string[] | null;
  /** Usable rows per group of the group column (GET /groups); null until loaded. */
  groupCounts: GroupCount[] | null;
  groupCountsError: string | null;
  /** The server's per-group task limit from GET /groups; null = none or not loaded. */
  maxTasks: number | null;

  // Run settings
  /** n_jobs sent with the run (-1 = all cores, capped by the server). */
  nJobs: number;
  /** Leave-one-block-out stability folds; 0 = off. */
  stabilityFolds: number;

  // Catalogue and selection
  steps: StepInfo[];
  stepsLoading: boolean;
  stepsError: string | null;
  selectedMethods: SelectedMethod[];
  /** Parameter inputs that do not parse, keyed `step:path` (see paramErrorKey). */
  paramErrors: Record<string, string>;
  /**
   * Bumped for a step whenever its overrides are dropped (deselect, remove,
   * reset, clear), so an open parameter panel re-reads the defaults.
   */
  paramEpochs: Record<string, number>;

  // Run
  running: boolean;
  /** Id the in-flight run was sent with; the cancel route takes it. */
  runId: string | null;
  /** A cancel request was sent and the run has not returned yet. */
  cancelling: boolean;
  runStartedMethods: string[];
  /** The server's latest progress report for the in-flight run; null before the first one. */
  runProgress: RunStatus | null;
  /** n_jobs the in-flight run was sent with. */
  runStartedJobs: number;
  runResult: FeatureSelectionRunResult | null;
  runError: string | null;
  /** Per-group result: the group the per-method table, charts and consensus show. */
  viewGroup: string | null;
  /** Per-group result: k in "kept in at least k of G groups"; null = a majority. */
  crossGroupK: number | null;
  /** Per-group "kept by at least m methods" of the cross-group consensus; null = a majority. */
  groupMinVotes: number | null;
  /**
   * Consensus "kept by at least N methods" of the viewed result; null = a
   * majority of the voting methods (resolveMinVotes). The table and pooled
   * Apply both use it; it returns to null when the viewed group changes.
   */
  minVotes: number | null;
  /** Settings key (runSettingsKey) of the request in flight, then of the result shown. */
  runSettings: string | null;
  /** Epoch ms the result on screen finished; null with no result. */
  runFinishedAt: number | null;
  /** The result on screen was kept from before a reload, not run in this page load. */
  runRestored: boolean;

  // Actions
  setDataset: (args: {
    fileId: string;
    fileName: string | null;
    sourceKey?: string | null;
    roles?: DatasetRoles | null;
  }) => void;
  addPageUpload: (upload: PageUpload) => void;
  /** Mark a session-only upload as saved once POST /datasets/save succeeds. */
  markPageUploadSaved: (id: string) => void;
  markDefaultSourceTried: () => void;
  setEda: (eda: EdaResponse | null) => void;
  setEdaLoading: (loading: boolean) => void;
  setEdaError: (error: string | null) => void;
  setOutcome: (name: string | null) => void;
  setDateColumn: (name: string | null) => void;
  setGroupColumn: (name: string | null) => void;
  setPerGroup: (on: boolean) => void;
  setMinGroupRows: (n: number) => void;
  setSelectedGroups: (groups: string[] | null) => void;
  setGroupCounts: (counts: GroupCount[] | null, error?: string | null, maxTasks?: number | null) => void;
  setViewGroup: (group: string | null) => void;
  setCrossGroupK: (k: number | null) => void;
  setGroupMinVotes: (m: number | null) => void;
  setMinVotes: (n: number | null) => void;
  setNJobs: (n: number) => void;
  setStabilityFolds: (n: number) => void;
  setSteps: (steps: StepInfo[]) => void;
  setStepsLoading: (loading: boolean) => void;
  setStepsError: (error: string | null) => void;
  toggleMethod: (step: string) => void;
  removeMethod: (step: string) => void;
  setMethodParam: (step: string, name: string, value: unknown | undefined) => void;
  resetMethodParams: (step: string) => void;
  /** Record (message) or clear (null) the error of one parameter input. */
  setParamError: (key: string, message: string | null) => void;
  /** Clear the errors of every input under `prefix` (a replaced nested step). */
  clearParamErrorsUnder: (prefix: string) => void;
  clearMethods: () => void;
  startRun: (runId?: string, settingsKey?: string | null) => void;
  setCancelling: (cancelling: boolean) => void;
  /** Store a progress report; ignored unless `runId` is the run in flight. */
  setRunProgress: (runId: string, status: RunStatus) => void;
  finishRun: (result: FeatureSelectionRunResult) => void;
  failRun: (error: string) => void;
  /**
   * End the in-flight run without a result: its response arrived after the
   * dataset roles changed, so it no longer answers the page's settings.
   */
  abandonRun: () => void;
  clearRunResult: () => void;
  /** The file no longer resolves: forget its saved settings and its saved run. */
  forgetFile: (fileId: string) => void;
  /** Back to the initial page, saved settings and saved run included. */
  resetAll: () => void;
}

/** When this page load started: a run saved before it is shown as a restored result. */
const PAGE_LOADED_AT = Date.now();

const INITIAL_DATASET = {
  fileId: null,
  fileName: null,
  sourceKey: null as string | null,
  pendingRoles: null as DatasetRoles | null,
  configRestoredFor: null as string | null,
  columns: [] as string[],
  rowCount: null,
  edaLoading: false,
  eda: null,
  edaError: null,
  outcome: null,
  dateColumn: null,
  groupColumn: null,
  perGroup: false,
  minGroupRows: DEFAULT_MIN_GROUP_ROWS,
  selectedGroups: null as string[] | null,
  groupCounts: null as GroupCount[] | null,
  groupCountsError: null as string | null,
  maxTasks: null as number | null,
} as const;

const INITIAL_RUN = {
  running: false,
  runId: null,
  cancelling: false,
  runStartedMethods: [] as string[],
  runProgress: null as RunStatus | null,
  runStartedJobs: DEFAULT_N_JOBS,
  runResult: null,
  runError: null,
  viewGroup: null as string | null,
  crossGroupK: null as number | null,
  groupMinVotes: null as number | null,
  minVotes: null as number | null,
  runSettings: null as string | null,
  runFinishedAt: null as number | null,
  runRestored: false as boolean,
} as const;

export const useFeatureSelectionStore = create<FeatureSelectionState>()((set, get) => ({
  ...INITIAL_DATASET,
  pageUploads: [],
  defaultSourceTried: false,
  nJobs: DEFAULT_N_JOBS,
  stabilityFolds: 0,
  steps: [],
  stepsLoading: false,
  stepsError: null,
  selectedMethods: [],
  paramErrors: {},
  paramEpochs: {},
  ...INITIAL_RUN,

  setDataset: ({ fileId, fileName, sourceKey, roles }) =>
    set({
      ...INITIAL_DATASET,
      fileId,
      fileName,
      sourceKey: sourceKey ?? null,
      pendingRoles: roles ?? null,
      edaLoading: true,
      ...INITIAL_RUN,
    }),

  addPageUpload: (upload) =>
    set({ pageUploads: [...get().pageUploads.filter((u) => u.id !== upload.id), upload] }),

  markPageUploadSaved: (id) =>
    set({ pageUploads: get().pageUploads.map((u) => (u.id === id ? { ...u, saved: true } : u)) }),

  markDefaultSourceTried: () => set({ defaultSourceTried: true }),

  setEda: (eda) => {
    // Roles the source already knows prefill the page's roles once, on the
    // first profile of the dataset; a role the user has set is kept.
    const state = get();
    const { fileId, pendingRoles } = state;
    // The first profile of a file also applies the settings saved for it.
    const saved =
      eda && fileId && state.configRestoredFor !== fileId
        ? readFileConfig(browserStorage('localStorage'), fileId)
        : null;
    // Saved roles only fill what the source leaves unset.
    const hints: DatasetRoles | null =
      pendingRoles || saved
        ? {
            outcome: pendingRoles?.outcome ?? saved?.roles.outcome,
            date: pendingRoles?.date ?? saved?.roles.date,
            group: pendingRoles?.group ?? saved?.roles.group,
          }
        : null;
    const hinted = eda && hints ? applicableRoles(eda, hints) : null;
    const outcome = state.outcome ?? hinted?.outcome ?? null;
    const dateColumn = state.dateColumn ?? hinted?.dateColumn ?? null;
    const groupColumn = state.groupColumn ?? hinted?.groupColumn ?? null;
    // Per-group settings belong to the group column they were made with.
    const sameGroup = !!saved && !!groupColumn && saved.roles.group === groupColumn;
    const perGroup = saved ? sameGroup && saved.perGroup : state.perGroup;
    const restoredRun =
      eda && !state.running && !state.runResult
        ? matchingSavedRun(readLastRun(browserStorage('sessionStorage')), {
            fileId,
            outcome,
            dateColumn,
            groupColumn,
            perGroup,
            loadedAt: PAGE_LOADED_AT,
          })
        : null;
    set({
      eda,
      rowCount: eda ? eda.rows : null,
      columns: eda ? eda.columns.map((c) => c.name) : [],
      edaLoading: false,
      edaError: null,
      ...(eda && fileId ? { configRestoredFor: fileId } : {}),
      ...(hinted ? { pendingRoles: null, outcome, dateColumn, groupColumn } : {}),
      ...(saved
        ? {
            selectedMethods: saved.selectedMethods,
            paramErrors: {},
            paramEpochs: bumped(state.paramEpochs, [
              ...state.selectedMethods.map((m) => m.step),
              ...saved.selectedMethods.map((m) => m.step),
            ]),
            stabilityFolds: saved.stabilityFolds,
            minGroupRows: saved.minGroupRows,
            perGroup,
            selectedGroups: sameGroup ? saved.selectedGroups : null,
          }
        : {}),
      ...(restoredRun
        ? {
            runResult: restoredRun.result,
            runError: null,
            runSettings: restoredRun.settingsKey,
            runFinishedAt: restoredRun.finishedAt,
            runRestored: true,
            viewGroup: isPerGroupResult(restoredRun.result) ? (restoredRun.result.groups[0]?.group ?? null) : null,
            crossGroupK: null,
            groupMinVotes: null,
            minVotes: null,
          }
        : {}),
    });
  },

  setEdaLoading: (loading) => set({ edaLoading: loading }),
  setEdaError: (error) => set({ edaError: error, edaLoading: false }),

  setOutcome: (name) => set({ outcome: name, runResult: null, runError: null }),
  setDateColumn: (name) => set({ dateColumn: name, runResult: null, runError: null }),
  // A new group column has other groups: the picked groups and counts are dropped.
  setGroupColumn: (name) =>
    set({
      groupColumn: name,
      runResult: null,
      runError: null,
      selectedGroups: null,
      groupCounts: null,
      groupCountsError: null,
      maxTasks: null,
      ...(name ? {} : { perGroup: false }),
    }),

  setPerGroup: (on) => set({ perGroup: on && !!get().groupColumn, runResult: null, runError: null }),
  setMinGroupRows: (n) => set({ minGroupRows: n }),
  setSelectedGroups: (groups) => set({ selectedGroups: groups }),
  setGroupCounts: (counts, error = null, maxTasks = null) =>
    set({ groupCounts: counts, groupCountsError: error, maxTasks }),
  // Another group has its own method count, so the vote filter starts over.
  setViewGroup: (group) => set({ viewGroup: group, minVotes: null }),
  setCrossGroupK: (k) => set({ crossGroupK: k }),
  setGroupMinVotes: (m) => set({ groupMinVotes: m }),
  setMinVotes: (n) => set({ minVotes: n }),

  setNJobs: (n) => set({ nJobs: n }),
  setStabilityFolds: (n) => set({ stabilityFolds: n }),

  setSteps: (steps) => set({ steps, stepsLoading: false, stepsError: null }),
  setStepsLoading: (loading) => set({ stepsLoading: loading }),
  setStepsError: (error) => set({ stepsError: error, stepsLoading: false }),

  toggleMethod: (step) => {
    const { selectedMethods, paramErrors, paramEpochs } = get();
    if (selectedMethods.some((m) => m.step === step)) {
      set({
        selectedMethods: selectedMethods.filter((m) => m.step !== step),
        paramErrors: withoutStepErrors(paramErrors, step),
        paramEpochs: bumped(paramEpochs, [step]),
      });
    } else {
      if (selectedMethods.length >= MAX_METHODS) return;
      set({ selectedMethods: [...selectedMethods, { step, params: {} }] });
    }
  },

  removeMethod: (step) =>
    set({
      selectedMethods: get().selectedMethods.filter((m) => m.step !== step),
      paramErrors: withoutStepErrors(get().paramErrors, step),
      paramEpochs: bumped(get().paramEpochs, [step]),
    }),

  // Editing a parameter of a method that is not selected selects it (unless
  // the selection is full); clearing a parameter never selects.
  setMethodParam: (step, name, value) => {
    const { selectedMethods } = get();
    if (!selectedMethods.some((m) => m.step === step)) {
      if (value === undefined || selectedMethods.length >= MAX_METHODS) return;
      set({ selectedMethods: [...selectedMethods, { step, params: { [name]: value } }] });
      return;
    }
    set({
      selectedMethods: selectedMethods.map((m) => {
        if (m.step !== step) return m;
        const params = { ...m.params };
        if (value === undefined) delete params[name];
        else params[name] = value;
        return { ...m, params };
      }),
    });
  },

  resetMethodParams: (step) =>
    set({
      selectedMethods: get().selectedMethods.map((m) =>
        m.step === step ? { ...m, params: {} } : m,
      ),
      paramErrors: withoutStepErrors(get().paramErrors, step),
      paramEpochs: bumped(get().paramEpochs, [step]),
    }),

  setParamError: (key, message) => {
    const { paramErrors } = get();
    if (message === null) {
      if (!(key in paramErrors)) return;
      const next = { ...paramErrors };
      delete next[key];
      set({ paramErrors: next });
    } else if (paramErrors[key] !== message) {
      set({ paramErrors: { ...paramErrors, [key]: message } });
    }
  },

  clearParamErrorsUnder: (prefix) => {
    const { paramErrors } = get();
    const entries = Object.entries(paramErrors).filter(
      ([key]) => key !== prefix && !key.startsWith(`${prefix}.`),
    );
    if (entries.length !== Object.keys(paramErrors).length) set({ paramErrors: Object.fromEntries(entries) });
  },

  clearMethods: () =>
    set({
      selectedMethods: [],
      paramErrors: {},
      paramEpochs: bumped(
        get().paramEpochs,
        get().selectedMethods.map((m) => m.step),
      ),
    }),

  setCancelling: (cancelling) => set({ cancelling }),

  setRunProgress: (runId, status) => {
    const state = get();
    if (state.running && state.runId === runId) set({ runProgress: status });
  },

  startRun: (runId, settingsKey) => {
    // The result on screen is being replaced, so the saved copy goes too.
    clearLastRun(browserStorage('sessionStorage'));
    set({
      running: true,
      runFinishedAt: null,
      runRestored: false,
      runId: runId ?? null,
      runSettings: settingsKey ?? null,
      cancelling: false,
      runError: null,
      runResult: null,
      runStartedMethods: get().selectedMethods.map((m) => m.step),
      runProgress: null,
      runStartedJobs: get().nJobs,
    });
  },

  finishRun: (result) => {
    const state = get();
    const finishedAt = Date.now();
    if (state.fileId) {
      writeLastRun(browserStorage('sessionStorage'), {
        fileId: state.fileId,
        outcome: state.outcome,
        dateColumn: state.dateColumn,
        groupColumn: state.groupColumn,
        settingsKey: state.runSettings,
        finishedAt,
        result,
      });
    }
    set({
      running: false,
      runFinishedAt: finishedAt,
      runRestored: false,
      runId: null,
      cancelling: false,
      runResult: result,
      runError: null,
      runStartedMethods: [],
      runProgress: null,
      viewGroup: isPerGroupResult(result) ? (result.groups[0]?.group ?? null) : null,
      crossGroupK: null,
      groupMinVotes: isPerGroupResult(result) ? (result.group_min_votes ?? null) : null,
      minVotes: null,
    });
  },

  failRun: (error) =>
    set({
      running: false,
      runId: null,
      cancelling: false,
      runError: error,
      runStartedMethods: [],
      runProgress: null,
    }),

  abandonRun: () =>
    set({
      running: false,
      runId: null,
      cancelling: false,
      runStartedMethods: [],
      runProgress: null,
      runSettings: null,
    }),

  clearRunResult: () => set({ runResult: null, runError: null }),

  forgetFile: (fileId) => {
    dropFileConfig(browserStorage('localStorage'), fileId);
    const session = browserStorage('sessionStorage');
    if (readLastRun(session)?.fileId === fileId) clearLastRun(session);
  },

  resetAll: () => {
    clearFileConfigs(browserStorage('localStorage'));
    clearLastRun(browserStorage('sessionStorage'));
    set({
      ...INITIAL_DATASET,
      ...INITIAL_RUN,
      nJobs: DEFAULT_N_JOBS,
      stabilityFolds: 0,
      selectedMethods: [],
      paramErrors: {},
    });
  },
}));

// Keep the run settings made for the page's file. Nothing is written until the
// file's saved settings have been looked up (configRestoredFor), so a reload
// cannot overwrite them with the empty page it starts from.
useFeatureSelectionStore.subscribe((s, prev) => {
  if (!s.fileId || s.configRestoredFor !== s.fileId) return;
  if (
    prev.configRestoredFor === s.configRestoredFor &&
    prev.selectedMethods === s.selectedMethods &&
    prev.stabilityFolds === s.stabilityFolds &&
    prev.perGroup === s.perGroup &&
    prev.minGroupRows === s.minGroupRows &&
    prev.selectedGroups === s.selectedGroups &&
    prev.outcome === s.outcome &&
    prev.dateColumn === s.dateColumn &&
    prev.groupColumn === s.groupColumn
  ) {
    return;
  }
  writeFileConfig(browserStorage('localStorage'), s.fileId, {
    selectedMethods: s.selectedMethods,
    stabilityFolds: s.stabilityFolds,
    perGroup: s.perGroup,
    minGroupRows: s.minGroupRows,
    selectedGroups: s.selectedGroups,
    roles: { outcome: s.outcome, date: s.dateColumn, group: s.groupColumn },
  });
});

function bumped(epochs: Record<string, number>, steps: string[]): Record<string, number> {
  const next = { ...epochs };
  for (const step of steps) next[step] = (next[step] ?? 0) + 1;
  return next;
}

function withoutStepErrors(errors: Record<string, string>, step: string): Record<string, string> {
  const entries = Object.entries(errors).filter(([key]) => paramErrorStep(key) !== step);
  return entries.length === Object.keys(errors).length ? errors : Object.fromEntries(entries);
}

/**
 * The run result the per-method table, score charts and consensus show: the
 * pooled response as is, or the viewed group of a per-group response in the
 * same shape. Null when there is nothing to show.
 */
export function viewResultOf(
  state: Pick<FeatureSelectionState, 'runResult' | 'viewGroup'>,
): RunFeatureSelectionResponse | null {
  const { runResult, viewGroup } = state;
  if (!runResult) return null;
  if (isPerGroupResult(runResult)) return groupViewResult(runResult, viewGroup);
  return runResult;
}

/** Hook form of viewResultOf. */
export function useViewResult(): RunFeatureSelectionResponse | null {
  const runResult = useFeatureSelectionStore((s) => s.runResult);
  const viewGroup = useFeatureSelectionStore((s) => s.viewGroup);
  return useMemo(() => viewResultOf({ runResult, viewGroup }), [runResult, viewGroup]);
}

/** The cross-group consensus under the page's per-group vote threshold (a majority unless chosen). */
export function useCrossGroupRows(result: PerGroupRunResponse | null): CrossGroupRow[] {
  const groupMinVotes = useFeatureSelectionStore((s) => s.groupMinVotes);
  return useMemo(() => (result ? crossGroupRows(result, groupMinVotes) : []), [result, groupMinVotes]);
}

/** k the page uses for "kept in at least k of G groups": the user's choice, else a majority. */
export function useCrossGroupK(result: PerGroupRunResponse | null): number {
  const chosen = useFeatureSelectionStore((s) => s.crossGroupK);
  const nGroups = result ? result.groups.filter((g) => g.results.some(isVotingResult)).length : 0;
  return Math.min(chosen ?? defaultCrossGroupK(nGroups), Math.max(1, nGroups));
}

/** Narrow selector helper: returns the method result for a step from a run, if any. */
export function resultForStep(
  results: MethodResult[] | undefined,
  step: string,
): MethodResult | undefined {
  return results?.find((r) => r.step === step);
}
