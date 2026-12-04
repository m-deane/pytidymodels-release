/**
 * sceneState.ts — translate AUTHORITATIVE app state into the backdrop's visual
 * target, with NO three.js imports (trivially testable, no JSX-typings leak).
 *
 * Where v1-orbital was driven by a decorative random telemetry stream, this
 * backdrop is driven by the real shell: the active section's GROUP tints the
 * planet, and `hasResults` decides whether the scene is "alive" (flowing arcs,
 * a confident spin, a bright atmosphere) or "calm/idle" (slow drift, dim rim,
 * no flows). The per-frame loops EASE toward this target so section changes
 * re-frame the scene smoothly rather than snapping.
 *
 * Hues are anchored on the Okabe-Ito series palette (colour-blind-safe, the
 * same set as --series-1..8 in index.css) so the four groups stay
 * distinguishable for every viewer. We carry the hue as an HSL DEGREE here and
 * let the materials build the actual THREE.Color, keeping this file dependency
 * free.
 */
import type { SectionGroup } from '../types';

/** The eased visual target the scene drives toward, per active state. */
export interface SceneState {
  /** Base hue in degrees [0, 360) — drives planet, atmosphere, arcs, grid. */
  hue: number;
  /** Planet rotation speed in rad/s. */
  spin: number;
  /** Atmosphere / rim brightness multiplier (calm → alive). */
  atmosphere: number;
  /** Arc-spawn intensity [0, 1] — 0 when idle, high when results exist. */
  activity: number;
}

/**
 * Per-group base hue (degrees), derived from the Okabe-Ito --series-* palette so
 * the tints are colour-blind-safe and echo the categorical chart colours:
 *   Workflow → series-3 bluish-green (#009e73) ≈ 162°   — the "build" stage
 *   Explore  → series-5 sky blue     (#56b4e9) ≈ 202°   — looking at data
 *   Models   → series-2 orange       (#e69f00) ≈ 41°    — trained artefacts
 *   Analyse  → series-4 reddish-purple(#cc79a7) ≈ 327°  — downstream analysis
 */
const GROUP_HUE: Record<SectionGroup, number> = {
  Workflow: 162,
  Explore: 202,
  Models: 41,
  Analyse: 327,
};

/**
 * The SUBTLE per-section hue offset (degrees) applied ON TOP of the theme base
 * colour, so the four groups stay distinguishable WITHOUT overriding the palette.
 * Anchored on Workflow (162°) so emerald — whose theme base is already emerald
 * green — barely shifts; the other groups nudge a few degrees either side. The
 * theme colour always dominates (Ayu Owl reads gold/navy, never green), this is
 * only a faint categorical tint.
 */
const GROUP_HUE_SPREAD = 14; // max degrees of categorical nudge

/** Signed hue offset (deg) for a group's SUBTLE tint over the theme base. */
export function groupHueOffset(group: SectionGroup): number {
  // Map each group's absolute hue to a small signed offset around Workflow's,
  // then clamp the spread so the theme colour stays dominant.
  const raw = GROUP_HUE[group] - GROUP_HUE.Workflow; // [-121 … +165]
  const norm = Math.max(-1, Math.min(1, raw / 180));
  return norm * GROUP_HUE_SPREAD;
}

/**
 * The active palette's SCENE colours, read straight from the orbital theme's CSS
 * custom properties (the single source of truth — `themes.css`). Every 3D
 * material sources its base colour from one of these slots, so switching the
 * palette re-themes the planet for free:
 *   signal       → primary body / arc line (the "live" colour)
 *   glow         → atmosphere rim halo
 *   contourLine  → graticule / surface points (minor grid)
 *   contourMajor → secondary / major grid + arc heads
 *   graticule    → deep "ocean" / desaturated valleys
 *   accent       → marker rest colour / accent-text
 *   bgFrom/bgTo  → scene background gradient (fog, env, contact shadow)
 *
 * NOTE: `glow`, `contourMajor`, and `bgFrom` are currently unused by any
 * material (only `signal`, `contourLine`, `graticule`, `accent`, and `bgTo`
 * are read, in Globe.tsx/Arcs.tsx/SectionMarkers.tsx/SceneCanvas.tsx). Kept
 * here (not pruned) because `SectionMarkers.test.tsx` builds an explicitly
 * `ScenePalette`-typed fixture that lists all three — removing the fields
 * would need an edit to that test file too.
 */
export interface ScenePalette {
  signal: string;
  glow: string;
  contourLine: string;
  contourMajor: string;
  graticule: string;
  accent: string;
  bgFrom: string;
  bgTo: string;
}

/**
 * The hardcoded emerald defaults — mirror index.css :root so emerald stays
 * EXACTLY the finalised look even if a token resolves empty. Each slot here is
 * the literal that the materials used before the theme system reached the scene.
 */
const EMERALD_SCENE_PALETTE: ScenePalette = {
  signal: '#34d399',
  glow: 'rgba(16, 185, 129, 0.10)',
  contourLine: '#34d399',
  contourMajor: '#2dd4bf',
  graticule: '#1c2a42',
  accent: '#34d399',
  bgFrom: '#0b1120',
  bgTo: '#0f172a',
};

/**
 * Read the active palette's scene tokens off `root` (the element carrying
 * `data-orbital-theme`, or its nearest themed ancestor). Any token that resolves
 * empty/blank falls back to the emerald default for that slot, so the scene is
 * robust to a missing token AND emerald is unchanged. Values are trimmed.
 *
 * Pure DOM read (getComputedStyle) — no three.js, so this stays trivially
 * testable and dependency-light, matching the rest of this module.
 */
export function readScenePalette(root: Element | null): ScenePalette {
  const style = getComputedStyle(root ?? document.documentElement);
  const read = (token: string, fallback: string): string => {
    const value = style.getPropertyValue(token).trim();
    return value === '' ? fallback : value;
  };
  return {
    signal: read('--signal', EMERALD_SCENE_PALETTE.signal),
    glow: read('--scene-glow', EMERALD_SCENE_PALETTE.glow),
    contourLine: read('--contour-line', EMERALD_SCENE_PALETTE.contourLine),
    contourMajor: read('--contour-major', EMERALD_SCENE_PALETTE.contourMajor),
    graticule: read('--graticule', EMERALD_SCENE_PALETTE.graticule),
    accent: read('--accent-text', EMERALD_SCENE_PALETTE.accent),
    bgFrom: read('--scene-bg-from', EMERALD_SCENE_PALETTE.bgFrom),
    bgTo: read('--scene-bg-to', EMERALD_SCENE_PALETTE.bgTo),
  };
}

/**
 * Resolve the eased visual target from authoritative app state.
 *
 * @param group       the active section's group (categorical tint)
 * @param hasResults  true once at least one model run exists (alive vs idle)
 * @param frozen      reduced-motion — spin/activity collapse to a still frame
 */
export function resolveSceneState(
  group: SectionGroup,
  hasResults: boolean,
  frozen: boolean,
): SceneState {
  const hue = GROUP_HUE[group];
  if (frozen) {
    // A still, legible frame: a gentle atmosphere, no spin, a faint static
    // arc set (activity drawn once, never scheduled — see Arcs.tsx).
    return { hue, spin: 0, atmosphere: hasResults ? 1.0 : 0.78, activity: hasResults ? 0.5 : 0 };
  }
  return hasResults
    ? { hue, spin: 0.16, atmosphere: 1.18, activity: 0.85 }
    : { hue, spin: 0.05, atmosphere: 0.7, activity: 0 };
}
