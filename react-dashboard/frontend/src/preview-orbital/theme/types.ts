/**
 * Orbital theme system — swappable palettes applied to the WHOLE /orbital-app
 * (every variation × every theme, cross-product). A theme is applied by setting
 * `data-orbital-theme="<id>"` on the orbital root; themes.css overrides the design
 * tokens within that scope, so the variations AND the real feature tabs re-theme
 * for free. Scoped to the orbital root → the production app at / is untouched.
 */
export type OrbitalThemeId =
  | 'ayuemerald'
  | 'ayuowl'
  | 'light'
  | 'mono'
  | 'nightowl';

/** A palette's two-tone preview chip (surface + accent + ink for the swatch's
 *  inset ring). This is the SINGLE source of truth for those literal hex values —
 *  ThemeSwitcher and PaletteMenu both render their swatch from `t.swatch` here
 *  instead of keeping their own copies, and main.tsx's Suspense fallback reuses
 *  `swatch.bg` to match the palette that was just applied pre-paint. */
export interface OrbitalThemeSwatch {
  bg: string;
  accent: string;
  ink: string;
}

export interface OrbitalThemeDef {
  id: OrbitalThemeId;
  name: string;
  /** one-line palette descriptor for the switcher tooltip. */
  blurb: string;
  /** true if the palette is light-on-bright (drives any luminance-dependent logic). */
  light: boolean;
  /** literal preview-chip colours for this palette (see OrbitalThemeSwatch). */
  swatch: OrbitalThemeSwatch;
}

export const ORBITAL_THEMES: OrbitalThemeDef[] = [
  {
    id: 'ayuemerald',
    name: 'Ayu Emerald',
    blurb: 'Ayu carbon navy + emerald-green signal',
    light: false,
    swatch: { bg: '#011627', accent: '#34d399', ink: '#d7e2ec' },
  },
  {
    id: 'ayuowl',
    name: 'Ayu Owl',
    blurb: 'Ayu Carbon Owl — carbon navy + gold accent',
    light: false,
    swatch: { bg: '#011627', accent: '#ffcc66', ink: '#d7dce2' },
  },
  {
    id: 'light',
    name: 'Light',
    blurb: 'Daylight institutional — bright surfaces, dark text',
    light: true,
    swatch: { bg: '#ffffff', accent: '#047857', ink: '#16202e' },
  },
  {
    id: 'mono',
    name: 'Mono',
    blurb: 'Graphite mono, single restrained accent',
    light: false,
    swatch: { bg: '#1a1c1f', accent: '#9bb6d6', ink: '#e9eaec' },
  },
  {
    id: 'nightowl',
    name: 'Night Owl',
    blurb: 'Night Owl navy + confident cobalt blue',
    light: false,
    swatch: { bg: '#011627', accent: '#3b8eff', ink: '#d6deeb' },
  },
];
