/**
 * MOTION — single source of motion truth.
 *
 * GSAP owns non-gesture reveals: scene (src/three/), page-h1 span stagger,
 * KPI count-ups, scroll-linked parallax. Durations below stay for those.
 * Framer springs own anything a finger can grab: drawers, sheets, modals,
 * tab retargets. Gesture call sites use `spring` (from ./springs). GSAP
 * never drives the drawer, the filter sheet, or the tab panel.
 * The two libraries NEVER target the same DOM nodes.
 *
 * CSS vars --ease-enter and --ease-move are injected once at import time so
 * any pure-CSS transitions can share the same easing family.
 */
import { flickSpring, sheetSpring, snappySpring, uiSpring } from './springs';

export const MOTION = {
  spring: {
    /** Critically damped sheet / tab settle (tap, no bounce). */
    sheet: sheetSpring,
    /** Flick release. Call sites must also pass velocity in px/s. */
    flick: flickSpring,
    ui: uiSpring,
    snappy: snappySpring,
  },
  ease: {
    enter: 'power3.out',          // entrances, reveals
    hero: 'expo.out',             // hero moves, ignition disc
    exit: 'power2.in',            // exits
    move: 'power2.inOut',         // camera nudges, transitions
    framer: [0.2, 0, 0, 1] as const, // the one framer curve (tab/drawer)
  },
  dur: {
    micro: 0.18,    // hovers, toggles
    ui: 0.36,       // calibration sweep only (tab panels use MOTION.spring.sheet)
    base: 0.8,      // reveals, camera nudges
    entrance: 0.9,  // h1 stagger total
    dolly: 0.9,     // station camera travel (scene-only, VERNIER G1)
    hero: 1.2,      // largest single move (band ceiling)
    ignition: 1.8,  // scene-only exception
  },
  stagger: 0.06,    // band 0.05–0.08
} as const;

/**
 * Inject --ease-enter and --ease-move as CSS custom properties on :root.
 * Called once at module init; idempotent (skips if already present).
 */
export function injectEaseCssVars(): void {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  if (root.style.getPropertyValue('--ease-enter')) return;
  // power3.out ≈ cubic-bezier(0.22, 1, 0.36, 1)
  root.style.setProperty('--ease-enter', 'cubic-bezier(0.22, 1, 0.36, 1)');
  // power2.inOut ≈ cubic-bezier(0.45, 0, 0.55, 1)
  root.style.setProperty('--ease-move', 'cubic-bezier(0.45, 0, 0.55, 1)');
}

// Auto-inject on import
injectEaseCssVars();
