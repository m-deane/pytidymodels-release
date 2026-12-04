import { create } from 'zustand';
import { persist } from 'zustand/middleware';

import {
  applyModeClass,
  applyPresetToDocument,
  clearPresetAttribute,
  getPreset,
  type ThemeMode,
} from '../theme/presets';

export type Theme = ThemeMode;

interface ThemeState {
  /** Active preset id (`dark`, `light`, `bp`, or a future registered id). */
  presetId: string;
  /** Light/dark mode derived from the preset. Existing callers read this. */
  theme: Theme;
  /**
   * When true, `data-theme-preset` owns surface tokens and the orbital palette
   * must not push the mode back.
   */
  presetLocked: boolean;
  /** False until persisted state has been read. Orbital sync waits on this. */
  hydrated: boolean;
  setPreset: (id: string) => void;
  setTheme: (theme: Theme) => void;
  toggleTheme: () => void;
  releasePreset: (mode?: Theme) => void;
}

interface PersistedTheme {
  presetId?: unknown;
  theme?: unknown;
  presetLocked?: unknown;
}

function coercePersisted(persisted: unknown): Pick<ThemeState, 'presetId' | 'theme' | 'presetLocked'> {
  const state = (persisted ?? {}) as PersistedTheme;
  const legacy = state.theme === 'light' || state.theme === 'dark' ? state.theme : undefined;
  const rawId = typeof state.presetId === 'string' ? state.presetId : legacy;
  const preset = getPreset(rawId);
  const locked =
    state.presetLocked === true || (state.presetId == null && legacy === 'light');
  return {
    presetId: preset.id,
    theme: preset.mode,
    presetLocked: locked,
  };
}

export const useThemeStore = create<ThemeState>()(
  persist(
    (set, get) => ({
      presetId: 'dark',
      theme: 'dark',
      presetLocked: false,
      hydrated: false,

      setPreset: (id: string) => {
        const preset = getPreset(id);
        set({ presetId: preset.id, theme: preset.mode, presetLocked: true });
        applyPresetToDocument(preset);
      },

      setTheme: (theme: Theme) => {
        const preset = getPreset(theme);
        set({ presetId: preset.id, theme: preset.mode, presetLocked: true });
        applyPresetToDocument(preset);
      },

      toggleTheme: () => {
        const next: Theme = get().theme === 'dark' ? 'light' : 'dark';
        get().setTheme(next);
      },

      releasePreset: (mode?: Theme) => {
        const next = mode ?? get().theme;
        set({
          presetLocked: false,
          theme: next,
          presetId: next,
        });
        clearPresetAttribute();
        applyModeClass(next);
      },
    }),
    {
      name: 'theme-storage',
      version: 1,
      partialize: (state) => ({
        presetId: state.presetId,
        theme: state.theme,
        presetLocked: state.presetLocked,
      }),
      migrate: (persisted) => coercePersisted(persisted),
      onRehydrateStorage: () => (state) => {
        if (state?.presetLocked) {
          applyPresetToDocument(getPreset(state.presetId));
        } else if (state) {
          applyModeClass(state.theme);
        }
        useThemeStore.setState({ hydrated: true });
      },
    },
  ),
);

function readBootState(): Pick<ThemeState, 'presetId' | 'theme' | 'presetLocked'> | null {
  if (typeof window === 'undefined') return null;
  const stored = localStorage.getItem('theme-storage');
  if (!stored) return null;
  try {
    const parsed = JSON.parse(stored) as { state?: unknown };
    return coercePersisted(parsed.state);
  } catch {
    return null;
  }
}

// Apply before paint when this module loads in the browser.
const boot = readBootState();
if (boot) {
  if (boot.presetLocked) applyPresetToDocument(getPreset(boot.presetId));
  else applyModeClass(boot.theme);
} else if (typeof window !== 'undefined') {
  applyModeClass('dark');
}
