/**
 * PlateEyebrow — neutral section kicker above the page h1.
 *
 * F-11 (review 2026-06-14): the original component rendered an engraved
 * `PLATE NN — {TITLE}` serial-plate readout (`.engraved .dial-readout`,
 * catch-light shadow) — the single most visible "instrument costume" on the
 * page and the one the taste contract (Section A: travel AWAY from instrument
 * chrome toward institutional neutrality) explicitly wants retired. It is now a
 * plain uppercase `--muted` section kicker (e.g. `WORKFLOW / DATA`) — no
 * engraving, no plate number, no catch-light. The breadcrumb already states the
 * precise location, so this is light, contextual orientation rather than a
 * decorative serial plate.
 *
 * H-P2-23: on a coarse pointer the kicker is hidden (`.plate-eyebrow` in
 * theme/ipad.css) because breadcrumb, kicker and h1 all state one location.
 *
 * Re-keyed on contentKey: opacity eases on `sheetSpring`. Tracking is
 * `--track-eyebrow` (0.06em), not poster tracking. `aria-hidden` — the h1
 * remains the accessible page title. Under `MotionConfig reducedMotion="user"`
 * the fade still completes (opacity is permitted) with no positional movement.
 */
import { motion } from 'framer-motion';

import { PAGE_LABELS, pageKicker, type PageId } from '../navigation/pageLabels';

import { sheetSpring } from './springs';

/** True when `key` names a page (the tabpanel content key is a page id). */
function isPageId(key: string): key is PageId {
  return Object.prototype.hasOwnProperty.call(PAGE_LABELS, key);
}

export interface PlateEyebrowProps {
  /** The tabpanel content key (workflow, exploration, feature selection, or a dashboard tab). */
  contentKey: string;
}

export function PlateEyebrow({ contentKey }: PlateEyebrowProps) {
  // Every page has a section line, built from the one page-name registry.
  if (!isPageId(contentKey)) return null;
  const kicker = pageKicker(contentKey);

  return (
    <motion.span
      key={contentKey}
      aria-hidden="true"
      className="plate-eyebrow block font-[family-name:var(--font-sans)] text-[length:var(--text-xs)] font-semibold uppercase tracking-[var(--track-eyebrow)] text-[var(--on-surface-muted)]"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={sheetSpring}
    >
      {kicker}
    </motion.span>
  );
}
