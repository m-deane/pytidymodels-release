/**
 * CalibrationSweep — the page-transition scan line (VERNIER concept §5 #1).
 *
 * A 2px hairline carrying the `--sweep` gradient translates left→right across
 * the top of the tab panel in 0.36s (MOTION.dur.ui), keyed to the panel's
 * contentKey so it replays on every tab swap.
 *
 * Ownership law (I-1): this component is framer-owned by construction — it is
 * mounted INSIDE the framer tabpanel `motion.div` and animated exclusively by
 * framer-motion. GSAP never touches it. Reduced motion renders nothing: a
 * skipped transform would otherwise leave the 2px rule at rest. The sweep
 * also starts and ends at opacity 0, and CSS hides `.calibration-sweep`
 * under `prefers-reduced-motion`.
 *
 * Pure decoration: `aria-hidden`, `pointer-events: none`, zero layout impact
 * (absolutely positioned within the panel, which App.tsx makes `relative`).
 */
import { motion, useReducedMotion } from 'framer-motion';

import { MOTION } from './constants';

export interface CalibrationSweepProps {
  /** The tabpanel content key — the sweep re-runs whenever this changes. */
  contentKey: string;
}

export function CalibrationSweep({ contentKey }: CalibrationSweepProps) {
  const reduced = useReducedMotion();
  // Reduced motion paints nothing. A skipped transform would otherwise leave
  // the 2px rule at rest across the panel. CSS also forces opacity 0.
  if (reduced) return null;

  return (
    <div
      aria-hidden="true"
      className="calibration-sweep pointer-events-none absolute inset-x-0 top-0 h-[2px] overflow-hidden"
    >
      <motion.div
        key={contentKey}
        className="calibration-sweep-line h-full w-full"
        style={{ background: 'var(--sweep)' }}
        initial={{ x: '-100%', opacity: 0 }}
        animate={{ x: '100%', opacity: [0, 1, 0] }}
        transition={{
          x: { duration: MOTION.dur.ui, ease: MOTION.ease.framer },
          opacity: { duration: MOTION.dur.ui, times: [0, 0.15, 1], ease: 'linear' },
        }}
      />
    </div>
  );
}
