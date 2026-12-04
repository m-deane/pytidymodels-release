import { useSyncExternalStore } from 'react';

import { applySharedChartChrome } from '../components/charts/plotlyTheme';
import { useReducedMotion } from '../components/charts/useReducedMotion';
import { useThemeStore } from '../store/themeStore';
import { getPreset, type ThemePreset } from '../theme/presets';
import {
  getChartColors,
  getBaseLayout,
  getModelColors,
  GROUP_COLORS,
  MODEL_COLORS,
  MODEL_COLORS_LIGHT,
  MARKER_SYMBOLS,
} from '../utils/chartTheme';
import type { ChartColors } from '../utils/chartTheme';

const COARSE_PORTRAIT = '(pointer: coarse) and (orientation: portrait)';

/**
 * True on a coarse pointer in portrait (iPad 12.9 portrait). Fine pointers
 * and landscape stay false so desktop charts keep their side legend.
 */
export function useCoarsePortrait(): boolean {
  return useSyncExternalStore(
    (onChange) => {
      if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
        return () => undefined;
      }
      const mql = window.matchMedia(COARSE_PORTRAIT);
      if (typeof mql.addEventListener === 'function') {
        mql.addEventListener('change', onChange);
        return () => mql.removeEventListener('change', onChange);
      }
      mql.addListener(onChange);
      return () => mql.removeListener(onChange);
    },
    () => {
      if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
      return window.matchMedia(COARSE_PORTRAIT).matches;
    },
    () => false,
  );
}

/**
 * Chart colours for a dashboard preset. Plotly cannot read CSS variables, so
 * the same token values presets.css writes are copied onto the layout here.
 */
export function chartColorsForPreset(preset: ThemePreset): ChartColors {
  const tokens = preset.tokens;
  const base = getChartColors(preset.mode === 'dark');
  return {
    ...base,
    text: tokens.chartText,
    grid: tokens.chartGrid,
    gridLight: tokens.chartGridLight,
    legendBg: tokens.chartLegendBg,
    accent: tokens.chartAccent,
    actual: tokens.chartText,
    fitted: tokens.chartAccent,
    line: tokens.chartAccent,
  };
}

/**
 * Tests sometimes replace `useThemeStore` with `() => ({ theme })`, which
 * ignores the selector and hands back the whole slice. Unwrap that shape so
 * chart colours still follow the mocked mode.
 */
function unwrap<T>(value: unknown, key: string): T | undefined {
  if (value !== null && typeof value === 'object' && (key in value || 'theme' in value || 'presetId' in value)) {
    return (value as Record<string, T | undefined>)[key];
  }
  return value as T;
}

/**
 * Convenience hook that reads the current theme and returns
 * all chart-theming primitives in one call.
 */
export function useChartTheme() {
  const presetId = unwrap<string>(useThemeStore((s) => s.presetId), 'presetId');
  const theme = unwrap<string>(useThemeStore((s) => s.theme), 'theme') === 'light' ? 'light' : 'dark';
  const presetLocked = unwrap<boolean>(useThemeStore((s) => s.presetLocked), 'presetLocked') === true;
  const preset = presetLocked || presetId === 'bp' ? getPreset(presetId) : getPreset(theme);
  const isDark = preset.mode === 'dark';
  const colors: ChartColors = chartColorsForPreset(preset);
  const portrait = useCoarsePortrait();
  const reducedMotion = useReducedMotion();
  const baseLayout: Partial<Plotly.Layout> = applySharedChartChrome(
    {
      ...getBaseLayout(isDark),
      paper_bgcolor: colors.paper,
      font: { color: colors.text, size: 11 },
      xaxis: { gridcolor: colors.grid, linecolor: colors.grid },
      yaxis: { gridcolor: colors.grid, linecolor: colors.grid },
      legend: {
        font: { color: colors.text },
        bgcolor: colors.legendBg,
      },
    },
    { portrait, reducedMotion },
  );
  const modelColors: readonly string[] = getModelColors(isDark);

  return {
    isDark,
    theme,
    colors,
    baseLayout,
    groupColors: GROUP_COLORS,
    modelColors,
    modelColorsDark: MODEL_COLORS,
    modelColorsLight: MODEL_COLORS_LIGHT,
    markerSymbols: MARKER_SYMBOLS,
  } as const;
}
