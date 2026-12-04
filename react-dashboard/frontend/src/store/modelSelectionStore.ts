/**
 * The model, group and view chosen on Model Details and Explain.
 *
 * Both tabs read and write one selected-model key per run, so the model looked
 * at on one is the model explained on the other, and each tab remembers its
 * own view between visits. The selection is mirrored in the query string
 * (`?model=...&group=...&view=...`), so a reload or a copied link opens the
 * same model and view.
 *
 * What-If and Optimise are not part of this: each keeps a selection of its own.
 */

import { create } from 'zustand';

/** Tabs that share the selection. */
export type SelectionTab = 'details' | 'explain';

export interface UrlSelection {
  /** `model_id`, or `model_id::group` for a group's entry; null when absent. */
  modelKey: string | null;
  view: string | null;
}

const MODEL_PARAM = 'model';
const GROUP_PARAM = 'group';
const VIEW_PARAM = 'view';

function selectionKey(model: string, group: string | null): string {
  return group ? `${model}::${group}` : model;
}

/** The selection a query string names. */
export function readSelectionParams(search: string): UrlSelection {
  const params = new URLSearchParams(search);
  const model = params.get(MODEL_PARAM);
  const group = params.get(GROUP_PARAM);
  return {
    modelKey: model ? selectionKey(model, group) : null,
    view: params.get(VIEW_PARAM) || null,
  };
}

/**
 * `search` with the selection written into it (or removed, for null). Every
 * other parameter is kept as it is.
 */
export function selectionSearch(
  search: string,
  selection: { modelKey: string; view?: string | null } | null,
): string {
  const params = new URLSearchParams(search);
  params.delete(MODEL_PARAM);
  params.delete(GROUP_PARAM);
  params.delete(VIEW_PARAM);
  if (selection && selection.modelKey) {
    const [model, group] = selection.modelKey.split('::');
    if (model) {
      params.set(MODEL_PARAM, model);
      if (group) params.set(GROUP_PARAM, group);
    }
    if (selection.view) params.set(VIEW_PARAM, selection.view);
  }
  const text = params.toString();
  return text ? `?${text}` : '';
}

/** Whether the address is the Classic path or the Spatial Hub section of `tab`. */
export function addressNamesTab(pathname: string, search: string, tab: string): boolean {
  if (pathname.startsWith('/dashboard')) return pathname.replace(/\/+$/, '') === `/dashboard/${tab}`;
  return new URLSearchParams(search).get('section') === tab;
}

/**
 * Mirror the selection into the address bar without adding a history entry;
 * null removes it. The path, the hash and other parameters are kept.
 */
export function writeSelectionToUrl(
  selection: { modelKey: string; view?: string | null } | null,
  tab?: 'details' | 'explain',
): void {
  try {
    const { pathname, search, hash } = window.location;
    // A selection belongs to its own tab's address. While the app is moving to
    // another tab the address may already name that tab, and the parameters
    // must not follow it there. Removing them (null) is always allowed.
    if (selection && tab && !addressNamesTab(pathname, search, tab)) return;
    const nextSearch = selectionSearch(search, selection);
    if (nextSearch === search) return;
    window.history.replaceState(window.history.state, '', `${pathname}${nextSearch}${hash}`);
  } catch {
    /* no window / history: the URL mirror is best-effort */
  }
}

function initialUrlSelection(): UrlSelection {
  try {
    return readSelectionParams(window.location.search);
  } catch {
    return { modelKey: null, view: null };
  }
}

export interface ModelSelectionState {
  /** Selected-model key of each run the user has chosen a model in. */
  byRun: Record<string, string>;
  /** The view last shown on each tab. */
  views: Partial<Record<SelectionTab, string>>;
  /** The selection the page was opened with (a reload or a shared link). */
  url: UrlSelection;
  setSelectedKey: (runId: string, key: string) => void;
  setView: (tab: SelectionTab, view: string) => void;
}

export const useModelSelectionStore = create<ModelSelectionState>((set) => ({
  byRun: {},
  views: {},
  url: initialUrlSelection(),
  setSelectedKey: (runId, key) =>
    set((state) =>
      state.byRun[runId] === key ? state : { byRun: { ...state.byRun, [runId]: key } },
    ),
  setView: (tab, view) =>
    set((state) => (state.views[tab] === view ? state : { views: { ...state.views, [tab]: view } })),
}));

/**
 * The key selected for a run: the user's choice in this session, else the one
 * the page was opened with, else ''. The caller checks it against the run's
 * models (a link may name a model this run does not have).
 */
export function selectedKeyFor(state: ModelSelectionState, runId: string): string {
  return state.byRun[runId] ?? state.url.modelKey ?? '';
}

/**
 * The view to show on a tab: the one last shown there, else the one the page
 * was opened with when it is one of this tab's views, else `fallback`.
 */
export function viewFor<V extends string>(
  state: ModelSelectionState,
  tab: SelectionTab,
  valid: readonly V[],
  fallback: V,
): V {
  const stored = state.views[tab];
  if (stored !== undefined && (valid as readonly string[]).includes(stored)) return stored as V;
  const fromUrl = state.url.view;
  if (fromUrl !== null && (valid as readonly string[]).includes(fromUrl)) return fromUrl as V;
  return fallback;
}
