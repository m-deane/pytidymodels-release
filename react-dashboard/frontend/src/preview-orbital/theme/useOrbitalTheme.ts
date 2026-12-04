/**
 * useOrbitalTheme — persisted selection of the active Orbital palette. The gallery
 * applies it as `data-orbital-theme` on the orbital root; themes.css does the rest.
 * Orchestrator-owned; consumed by ThemeSwitcher + the gallery.
 */
import { create } from 'zustand';
import { persist } from 'zustand/middleware';

import { ORBITAL_THEMES, type OrbitalThemeId } from './types';

interface OrbitalThemeState {
  theme: OrbitalThemeId;
  setTheme: (theme: OrbitalThemeId) => void;
  /** When true, overlay Ayu Owl's gold accent on the dark palettes that support
   *  it (see GOLD_HIGHLIGHT_THEMES) — applied via the `data-gold-highlights`
   *  attribute + themes.css. */
  goldHighlights: boolean;
  setGoldHighlights: (on: boolean) => void;
  toggleGoldHighlights: () => void;
}

const VALID_THEME_IDS: ReadonlySet<string> = new Set(ORBITAL_THEMES.map((t) => t.id));

/** Palettes the "Gold highlights" overlay applies to (dark bases where gold reads
 *  at AA). Ayu Owl is already gold; Light is excluded (gold on bright is poor). */
export const GOLD_HIGHLIGHT_THEMES: ReadonlySet<OrbitalThemeId> = new Set([
  'ayuemerald',
  'mono',
  'nightowl',
]);

/** The current default + the fallback for any removed/unknown persisted id. */
const DEFAULT_THEME: OrbitalThemeId = 'ayuemerald';

/** Coerce any persisted value to one of the live palettes. The retired Night Owl
 *  comparison variants (nightowl-teal/cobalt/azure/steel) fold into the canonical
 *  'nightowl' (now Cobalt). Other old/removed ids (emerald/amber/indigo) and
 *  anything not in the set → 'ayuemerald'. */
function coerceTheme(value: unknown): OrbitalThemeId {
  if (typeof value === 'string') {
    if (VALID_THEME_IDS.has(value)) return value as OrbitalThemeId;
    if (value.startsWith('nightowl-')) return 'nightowl';
  }
  return DEFAULT_THEME;
}

export const useOrbitalTheme = create<OrbitalThemeState>()(
  persist(
    (set) => ({
      theme: DEFAULT_THEME,
      setTheme: (theme) => set({ theme: coerceTheme(theme) }),
      goldHighlights: false,
      setGoldHighlights: (on) => set({ goldHighlights: on }),
      toggleGoldHighlights: () => set((s) => ({ goldHighlights: !s.goldHighlights })),
    }),
    {
      name: 'orbital-theme',
      // Map any persisted/removed id (emerald/amber/indigo or anything not in the
      // live ids) to 'ayuemerald' on rehydrate; coerce goldHighlights to a bool.
      migrate: (persisted) => {
        const state = (persisted ?? {}) as Partial<OrbitalThemeState>;
        return {
          ...state,
          theme: coerceTheme(state.theme),
          goldHighlights: state.goldHighlights === true,
        } as OrbitalThemeState;
      },
      onRehydrateStorage: () => (state) => {
        if (state) {
          state.theme = coerceTheme(state.theme);
          state.goldHighlights = state.goldHighlights === true;
        }
      },
    },
  ),
);
