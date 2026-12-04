/**
 * Framer physics springs for gesture chrome.
 *
 * Apple's damping ratio and response (seconds) map onto framer's physics
 * spring, the same form the sidebar vernier needle already uses:
 *
 *   ω = 2π / response
 *   stiffness = ω²
 *   damping = 2 × dampingRatio × ω
 *
 * A tap settles with `sheetSpring` (critically damped, no bounce). A flick
 * whose release speed exceeds `FLICK_VELOCITY_PX` uses `flickSpring` (ratio
 * about 0.8) and passes the release velocity in px/s. GSAP durations stay on
 * non-gesture reveals; nothing in this module is a CSS duration.
 */
import type { Transition } from 'framer-motion';

/** Critically damped sheet settle. Ratio 1, response 0.30s → stiffness 439, damping 42. */
export const sheetSpring: Transition = {
  type: 'spring',
  stiffness: 439,
  damping: 42,
};

/**
 * Flick settle. Ratio 0.8, response 0.30s → stiffness 439, damping 34.
 * Used only when release velocity exceeds `FLICK_VELOCITY_PX`.
 */
export const flickSpring: Transition = {
  type: 'spring',
  stiffness: 439,
  damping: 34,
};

/** Reposition / modal-adjacent settle. Ratio 1, response 0.40s → stiffness 247, damping 31. */
export const uiSpring: Transition = {
  type: 'spring',
  stiffness: 247,
  damping: 31,
};

/** Small-control retarget. Same physics as `sheetSpring` (ratio 1, response 0.30s). */
export const snappySpring: Transition = sheetSpring;

/**
 * px/s. Below this, a release is a tap and stays critically damped.
 * H-P2-20: 500, not 100 — 100 px/s is an ordinary slow drag, which made the
 * filter drawer overshoot. Only a real flick carries momentum into the bounce.
 */
export const FLICK_VELOCITY_PX = 500;

/** Pick the sheet spring and attach release velocity when the gesture was a flick. */
export function springForRelease(velocityPxPerSec: number): Transition {
  if (Math.abs(velocityPxPerSec) >= FLICK_VELOCITY_PX) {
    return { ...flickSpring, velocity: velocityPxPerSec };
  }
  return sheetSpring;
}
