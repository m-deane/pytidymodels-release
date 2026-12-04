/**
 * src/motion/index.ts — public surface.
 *
 * NOTHING outside src/motion/ should import gsap or lenis directly.
 * NOTHING in src/motion/ imports from src/three/.
 * GSAP never targets a framer motion.* element.
 */

// ---- the single source of motion truth ----
export { MOTION, injectEaseCssVars } from './constants';
export {
  sheetSpring,
  flickSpring,
  uiSpring,
  snappySpring,
  FLICK_VELOCITY_PX,
  springForRelease,
} from './springs';
export { useEdgeDrawer, rubberband, projectRelease } from './useEdgeDrawer';
export type {
  UseEdgeDrawerOptions,
  UseEdgeDrawerResult,
  DrawerEdge,
} from './useEdgeDrawer';

// ---- context ----
export { ScrollContext, useScrollContext } from './scrollContext';

// ---- components ----
export { SmoothScrollProvider } from './SmoothScrollProvider';
export type { SmoothScrollProviderProps } from './SmoothScrollProvider';
export { Reveal } from './Reveal';
export type { RevealProps } from './Reveal';
export { StaggeredHeading } from './StaggeredHeading';
export type { StaggeredHeadingProps } from './StaggeredHeading';
export { CalibrationSweep } from './CalibrationSweep';
export type { CalibrationSweepProps } from './CalibrationSweep';
export { PlateEyebrow } from './PlateEyebrow';
export type { PlateEyebrowProps } from './PlateEyebrow';

// ---- hooks ----
export { usePageTransition } from './usePageTransition';
export type { PageTransitionVariants } from './usePageTransition';
export { useCountUp } from './useCountUp';
export type { CountUpOptions } from './useCountUp';
export { useRevealOnScroll } from './useRevealOnScroll';
export type { RevealOnScrollOptions } from './useRevealOnScroll';
export { useScrollProgress } from './useScrollProgress';
