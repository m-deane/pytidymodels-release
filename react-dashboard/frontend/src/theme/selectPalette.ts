/**
 * Shared entry points for the palette menu and the orbital switcher.
 * A dashboard preset locks the token layer. An orbital palette releases it.
 */
import { useOrbitalTheme } from '../preview-orbital/theme/useOrbitalTheme';
import { ORBITAL_THEMES, type OrbitalThemeId } from '../preview-orbital/theme/types';
import { useThemeStore } from '../store/themeStore';
import { getPreset, type ThemeMode } from './presets';

/** The dark palette a dark preset falls back to when the saved palette is light. */
const DEFAULT_DARK_PALETTE: OrbitalThemeId = 'ayuemerald';
const LIGHT_PALETTE: OrbitalThemeId = 'light';

/**
 * The palette a preset of `mode` needs. A preset sets the page and card
 * colours; the status colours (warning, info, success) still come from the
 * palette, so the palette has to be as light or as dark as the preset. A
 * palette that already matches is kept.
 */
export function paletteForPresetMode(mode: ThemeMode, current: OrbitalThemeId): OrbitalThemeId {
  const currentIsLight = ORBITAL_THEMES.find((theme) => theme.id === current)?.light ?? false;
  if (mode === 'light') return currentIsLight ? current : LIGHT_PALETTE;
  return currentIsLight ? DEFAULT_DARK_PALETTE : current;
}

/** Bring the palette into line with the locked preset. The preset is the source. */
export function alignPaletteWithPreset(presetId: string): void {
  const orbital = useOrbitalTheme.getState();
  const next = paletteForPresetMode(getPreset(presetId).mode, orbital.theme);
  if (next !== orbital.theme) orbital.setTheme(next);
}

export function selectOrbitalPalette(id: OrbitalThemeId): void {
  const def = ORBITAL_THEMES.find((theme) => theme.id === id);
  useThemeStore.getState().releasePreset(def?.light ? 'light' : 'dark');
  useOrbitalTheme.getState().setTheme(id);
}

export function selectDashboardPreset(id: string): void {
  useThemeStore.getState().setPreset(id);
  alignPaletteWithPreset(id);
}
