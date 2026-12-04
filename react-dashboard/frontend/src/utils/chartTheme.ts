/**
 * Centralized chart theming infrastructure for Plotly charts.
 *
 * Provides semantic color palettes and base layout config so that
 * individual chart components can import a single source of truth
 * instead of duplicating isDark ternaries and color arrays.
 */

// ---------------------------------------------------------------------------
// Semantic theme colors
// ---------------------------------------------------------------------------

export interface ChartColors {
  /** Plot area background */
  background: string;
  /** Paper / surrounding area background */
  paper: string;
  /** Primary text color */
  text: string;
  /** Primary grid line color */
  grid: string;
  /** Lighter grid / secondary line color */
  gridLight: string;
  /** Legend panel background */
  legendBg: string;
  /** Default accent - emerald (bars, single-series) */
  accent: string;
  /** Default line color - blue */
  line: string;
  /** Actual values series */
  actual: string;
  /** Fitted values series */
  fitted: string;
  /** Residual series */
  residual: string;
  /** Positive SHAP / feature direction */
  positive: string;
  /** Negative SHAP / feature direction */
  negative: string;
  /** Warning / mixed direction */
  warning: string;
  /** Split-line / annotation color */
  splitLine: string;
}

export function getChartColors(isDark: boolean): ChartColors {
  return isDark
    ? {
        background: 'transparent',
        paper: 'transparent',
        text: '#e2e8f0',
        grid: '#334155',
        gridLight: '#475569',
        legendBg: 'rgba(15, 23, 42, 0.95)',
        accent: '#10b981',
        line: '#3b82f6',
        actual: '#e2e8f0',
        fitted: '#10b981',
        residual: '#3b82f6',
        positive: '#10b981',
        negative: '#ef4444',
        warning: '#f59e0b',
        splitLine: '#64748b',
      }
    : {
        background: 'transparent',
        paper: 'transparent',
        text: '#1e293b',
        grid: '#e2e8f0',
        gridLight: '#cbd5e1',
        legendBg: 'rgba(255, 255, 255, 0.95)',
        accent: '#10b981',
        line: '#3b82f6',
        actual: '#1e293b',
        fitted: '#10b981',
        residual: '#3b82f6',
        positive: '#10b981',
        negative: '#ef4444',
        warning: '#f59e0b',
        splitLine: '#94a3b8',
      };
}

// ---------------------------------------------------------------------------
// Color palettes
// ---------------------------------------------------------------------------

/** 20-color palette for group / categorical series */
export const GROUP_COLORS: readonly string[] = [
  '#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6',
  '#ec4899', '#06b6d4', '#f97316', '#84cc16', '#6366f1',
  '#14b8a6', '#e11d48', '#a855f7', '#0ea5e9', '#d946ef',
  '#22c55e', '#eab308', '#64748b', '#fb923c', '#2dd4bf',
] as const;

// CD-1: the model-comparison palette is the shared, colour-blind-safe Okabe-Ito
// set defined in `components/charts/plotTheme`. Re-exported here (with the
// historical names) so the legacy `getModelColors` / `useChartTheme` consumers
// remain colour-blind-safe without a per-component change.
import { SERIES_COLORWAY, SERIES_COLORWAY_LIGHT } from '../components/charts/plotTheme';

/** 8-color model comparison palette (dark mode) — Okabe-Ito. */
export const MODEL_COLORS: readonly string[] = SERIES_COLORWAY;

/** 8-color model comparison palette (light mode) — Okabe-Ito (AA-tuned). */
export const MODEL_COLORS_LIGHT: readonly string[] = SERIES_COLORWAY_LIGHT;

/** Marker symbol cycle for multi-model scatter differentiation */
export const MARKER_SYMBOLS: readonly string[] = [
  'circle', 'square', 'diamond', 'triangle-up', 'cross', 'x', 'star',
] as const;

// ---------------------------------------------------------------------------
// Base Plotly layout
// ---------------------------------------------------------------------------

/**
 * Returns a standard Plotly layout pre-configured with theme colors.
 * Components can spread this and override any keys they need.
 */
export function getBaseLayout(isDark: boolean): Partial<Plotly.Layout> {
  const c = getChartColors(isDark);
  return {
    paper_bgcolor: c.paper,
    plot_bgcolor: c.background,
    font: { color: c.text, size: 11 },
    xaxis: { gridcolor: c.grid, linecolor: c.grid },
    yaxis: { gridcolor: c.grid, linecolor: c.grid },
    margin: { l: 60, r: 20, t: 30, b: 40 },
    autosize: true,
    showlegend: false,
    legend: {
      font: { color: c.text },
      bgcolor: c.legendBg,
    },
    hovermode: 'closest',
  };
}

/**
 * Returns the appropriate model color palette for the current theme.
 */
export function getModelColors(isDark: boolean): readonly string[] {
  return isDark ? MODEL_COLORS : MODEL_COLORS_LIGHT;
}
