/**
 * Dashboard theme presets.
 *
 * Each preset is a named token set applied with `data-theme-preset` on <html>.
 * The matching rules live in `presets.css`, which is imported after the orbital
 * palette sheet so these tokens win the cascade. `bp` is a neutral placeholder
 * derived from the light preset; its palette is pending confirmation.
 */

export type ThemeMode = 'light' | 'dark';

export interface ThemeTokens {
  background: string;
  surface: string;
  surface2: string;
  onSurface: string;
  onSurfaceMuted: string;
  muted: string;
  border: string;
  borderStrong: string;
  primary: string;
  onPrimary: string;
  primaryHover: string;
  accentText: string;
  headerBg: string;
  headerText: string;
  chartText: string;
  chartGrid: string;
  chartGridLight: string;
  chartLegendBg: string;
  chartAccent: string;
}

export interface ThemePreset {
  id: string;
  label: string;
  mode: ThemeMode;
  /** True when the palette is a placeholder awaiting a confirmed definition. */
  pendingConfirmation: boolean;
  tokens: ThemeTokens;
}

const DARK_TOKENS: ThemeTokens = {
  background: '#0f172a',
  surface: '#1e293b',
  surface2: '#334155',
  onSurface: '#e2e8f0',
  onSurfaceMuted: '#cbd5e1',
  muted: '#b8c5d6',
  border: '#334155',
  borderStrong: '#475569',
  primary: '#10b981',
  onPrimary: '#0f172a',
  primaryHover: '#34d399',
  accentText: '#34d399',
  headerBg: '#047857',
  headerText: '#ffffff',
  chartText: '#e2e8f0',
  chartGrid: '#334155',
  chartGridLight: '#475569',
  chartLegendBg: 'rgba(15, 23, 42, 0.95)',
  chartAccent: '#10b981',
};

const LIGHT_TOKENS: ThemeTokens = {
  background: '#f8fafc',
  surface: '#ffffff',
  surface2: '#f1f5f9',
  onSurface: '#1e293b',
  onSurfaceMuted: '#475569',
  muted: '#546274',
  border: '#e2e8f0',
  borderStrong: '#cbd5e1',
  primary: '#059669',
  onPrimary: '#0f172a',
  primaryHover: '#10b981',
  accentText: '#047857',
  headerBg: '#047857',
  headerText: '#ffffff',
  chartText: '#1e293b',
  chartGrid: '#e2e8f0',
  chartGridLight: '#cbd5e1',
  chartLegendBg: 'rgba(255, 255, 255, 0.95)',
  chartAccent: '#059669',
};

/**
 * Neutral placeholder derived from the light preset: the same light surface
 * ramp with the emerald accent replaced by slate neutrals, and a background
 * one step off the light paper so a switch is visible. Not a brand palette.
 */
const BP_TOKENS: ThemeTokens = {
  background: '#f4f4f5',
  surface: '#ffffff',
  surface2: '#e4e4e7',
  onSurface: '#18181b',
  onSurfaceMuted: '#3f3f46',
  muted: '#52525b',
  border: '#d4d4d8',
  borderStrong: '#a1a1aa',
  primary: '#3f3f46',
  onPrimary: '#fafafa',
  primaryHover: '#27272a',
  accentText: '#3f3f46',
  headerBg: '#27272a',
  headerText: '#fafafa',
  chartText: '#18181b',
  chartGrid: '#d4d4d8',
  chartGridLight: '#a1a1aa',
  chartLegendBg: 'rgba(255, 255, 255, 0.95)',
  chartAccent: '#3f3f46',
};

export const THEME_PRESETS: readonly ThemePreset[] = [
  {
    id: 'dark',
    label: 'Dark',
    mode: 'dark',
    pendingConfirmation: false,
    tokens: DARK_TOKENS,
  },
  {
    id: 'light',
    label: 'Light',
    mode: 'light',
    pendingConfirmation: false,
    tokens: LIGHT_TOKENS,
  },
  {
    id: 'bp',
    label: 'BP',
    mode: 'light',
    pendingConfirmation: true,
    tokens: BP_TOKENS,
  },
];

export function getPreset(id: string | null | undefined): ThemePreset {
  const found = THEME_PRESETS.find((preset) => preset.id === id);
  return found ?? THEME_PRESETS[0];
}

export function applyModeClass(mode: ThemeMode): void {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  if (mode === 'light') {
    root.setAttribute('data-theme', 'light');
    root.classList.remove('dark');
  } else {
    root.removeAttribute('data-theme');
    root.classList.add('dark');
  }
}

/** Point <html> at a preset. Colour comes from presets.css, not inline hex. */
export function applyPresetToDocument(preset: ThemePreset): void {
  if (typeof document === 'undefined') return;
  document.documentElement.setAttribute('data-theme-preset', preset.id);
  applyModeClass(preset.mode);
}

export function clearPresetAttribute(): void {
  if (typeof document === 'undefined') return;
  document.documentElement.removeAttribute('data-theme-preset');
}
