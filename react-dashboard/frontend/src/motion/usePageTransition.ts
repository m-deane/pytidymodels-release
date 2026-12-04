/**
 * usePageTransition — spring variants for AnimatePresence tab panels.
 *
 * Enter travels from y +8 on the critically damped `sheetSpring` so a new tab
 * can retarget. The exit is an opacity-only 90ms tween (H-P1-45): with
 * AnimatePresence mode="wait" the exit delays every navigation.
 * `MOTION.dur.ui` stays on the calibration sweep, which is not gesture chrome.
 * Under `MotionConfig reducedMotion="user"` framer keeps opacity and drops y.
 */
import type { Transition } from 'framer-motion';

import { sheetSpring } from './springs';

/** H-P1-45: opacity-only exit, 90ms or less. */
export const PAGE_EXIT_TWEEN: Transition = { duration: 0.09, ease: 'easeOut' };

export interface PageTransitionVariants {
  initial: { opacity: number; y: number };
  animate: { opacity: number; y: number; transition: Transition };
  exit: { opacity: number; y: number; transition: Transition };
  transition: Transition;
}

export function usePageTransition(): PageTransitionVariants {
  return {
    initial: { opacity: 0, y: 8 },
    animate: {
      opacity: 1,
      y: 0,
      transition: sheetSpring,
    },
    // H-P1-45: with mode="wait" the incoming page is held until the exit ends,
    // so a spring exit (response 0.3s) added a dead interval to every
    // navigation. The exit is an opacity-only tween of 90ms.
    exit: {
      opacity: 0,
      y: 0,
      transition: PAGE_EXIT_TWEEN,
    },
    transition: sheetSpring,
  };
}
