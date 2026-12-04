/**
 * useAppPalette — applies the shared colour palette to the CLASSIC dashboard.
 *
 * The shared palettes (Ayu Emerald / Ayu Owl / Light / Mono / Night Owl + the
 * Night Owl blue variants) live in the orbital theme system (`useOrbitalTheme` +
 * themes.css; the canonical list is `ORBITAL_THEMES`). This hook brings them to
 * the classic app so both shells share ONE palette preference:
 *
 *   1. It sets `data-orbital-theme="<palette>"` on <html> — themes.css then
 *      overrides the design tokens app-wide (the same mechanism that re-themes the
 *      real feature tabs inside the Spatial Hub).
 *   2. It slaves the light/dark `themeStore` to the palette's lightness, so
 *      `isDark` (which the plotly charts read to pick chart colours) and the
 *      `.dark` class stay consistent with the chosen palette.
 *
 * One-time seed: if the user has no saved palette yet but previously chose LIGHT
 * mode, the palette is seeded to 'light' so existing light-mode users are not
 * force-reset to a dark palette on first load after this feature ships.
 */
import { useEffect } from 'react';

import { useOrbitalTheme } from '../preview-orbital/theme/useOrbitalTheme';
import { ORBITAL_THEMES } from '../preview-orbital/theme/types';
import { useThemeStore } from '../store/themeStore';
import { applyPresetToDocument, getPreset } from '../theme/presets';
import { paletteForPresetMode } from '../theme/selectPalette';

const PALETTE_STORAGE_KEY = 'orbital-theme';

let didSeed = false;

export function useAppPalette(): void {
  const palette = useOrbitalTheme((s) => s.theme);
  const setPalette = useOrbitalTheme((s) => s.setTheme);
  const goldHighlights = useOrbitalTheme((s) => s.goldHighlights);
  const mode = useThemeStore((s) => s.theme);
  const presetLocked = useThemeStore((s) => s.presetLocked);
  const presetId = useThemeStore((s) => s.presetId);
  const themeHydrated = useThemeStore((s) => s.hydrated);
  const syncMode = useThemeStore((s) => s.releasePreset);

  // One-time seed from the legacy light/dark preference (runs before the apply
  // effect settles, so a light-mode user lands on the 'light' palette).
  useEffect(() => {
    if (didSeed) return;
    didSeed = true;
    const hasSavedPalette =
      typeof localStorage !== 'undefined' && localStorage.getItem(PALETTE_STORAGE_KEY) !== null;
    if (!hasSavedPalette && mode === 'light') {
      setPalette('light');
    }
    // Intentionally run once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Apply the palette to <html> and keep light/dark (isDark) in sync.
  useEffect(() => {
    const root = document.documentElement;
    root.setAttribute('data-orbital-theme', palette);
    // Gold-highlights overlay (effective only on the dark non-gold palettes; the
    // CSS scopes itself, so always reflecting the flag here is fine).
    if (goldHighlights) {
      root.setAttribute('data-gold-highlights', '');
    } else {
      root.removeAttribute('data-gold-highlights');
    }
    if (!themeHydrated) return;
    if (presetLocked) {
      // A dashboard preset owns the tokens. Re-apply in case another effect
      // cleared the attribute, and do not push the mode back to the orbital palette.
      applyPresetToDocument(getPreset(presetId));
      // The preset is the source of truth: a saved palette of the other
      // lightness (a light palette under the Dark preset, or the reverse)
      // would leave the status colours unreadable on the preset's page.
      const aligned = paletteForPresetMode(getPreset(presetId).mode, palette);
      if (aligned !== palette) setPalette(aligned);
      return;
    }
    const isLightPalette = ORBITAL_THEMES.find((t) => t.id === palette)?.light ?? false;
    const nextMode = isLightPalette ? 'light' : 'dark';
    if (mode !== nextMode) {
      syncMode(nextMode);
    }
  }, [palette, goldHighlights, mode, presetLocked, presetId, setPalette, syncMode, themeHydrated]);
}
