/**
 * What the dashboard knows about each stored run beyond its results: the name
 * the user gave it, the data file it read, and the builder settings it was
 * submitted with. Filled from the run history, from a run's own submission
 * and on demand; in memory only (the server is the record).
 */
import { create } from 'zustand';

export interface RunIdentity {
  /** The user's name for the run; null when it has none. */
  name: string | null;
  dataFileId: string | null;
  dataFileName: string | null;
}

export interface RunSettings {
  dataFileId: string | null;
  /** The builder's state at submission; null when the run did not carry one. */
  builderState: Record<string, unknown> | null;
}

interface RunIdentityState {
  identities: Record<string, RunIdentity>;
  settings: Record<string, RunSettings>;
  setIdentity: (jobId: string, identity: RunIdentity) => void;
  setName: (jobId: string, name: string | null) => void;
  setSettings: (jobId: string, settings: RunSettings) => void;
}

export const useRunIdentityStore = create<RunIdentityState>((set) => ({
  identities: {},
  settings: {},
  setIdentity: (jobId, identity) =>
    set((state) => ({ identities: { ...state.identities, [jobId]: identity } })),
  setName: (jobId, name) =>
    set((state) => ({
      identities: {
        ...state.identities,
        [jobId]: { ...(state.identities[jobId] ?? { dataFileId: null, dataFileName: null }), name },
      },
    })),
  setSettings: (jobId, settings) =>
    set((state) => ({ settings: { ...state.settings, [jobId]: settings } })),
}));

const lookedUp = new Set<string>();

/**
 * True the first time a run's identity (or settings) is claimed for lookup, so
 * each run is asked for once however many components show it.
 */
export function claimRunLookup(kind: 'identity' | 'settings', jobId: string): boolean {
  const key = `${kind}\u0000${jobId}`;
  if (lookedUp.has(key)) return false;
  lookedUp.add(key);
  return true;
}

/** Empty the store (tests). */
export function resetRunIdentities(): void {
  lookedUp.clear();
  useRunIdentityStore.setState({ identities: {}, settings: {} });
}
