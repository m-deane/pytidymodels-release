/**
 * Spatial Hub — end-to-end Orbital variation (?v=hub).
 *
 * A "mission overview" home you launch from and return to. One component, two
 * modes:
 *   A · OVERVIEW — the planet as centrepiece (the shared OrbitalScene backdrop)
 *       with a live telemetry board, the shared <WorkflowPipeline> panel (the
 *       bird's-eye of the real end-to-end flow), a grouped grid of the 10 real
 *       stations as launch cards, the shared <ResultsGlance> run-summary panel,
 *       and the shared compact HUD.
 *   B · FOCUS — a launched station's REAL feature tab (via SectionSurface) with
 *       a clear path back to the hub and an in-group jump rail.
 *
 * Everything live is REAL app state: telemetry from useTelemetry, the pipeline +
 * results panels read the workflow / results stores directly, navigation bridged
 * to the real navigationStore via useHubMode → useOrbitalNav. Reuses the shared
 * scene / surface / hud / nav / pipeline / results foundation unchanged.
 * Non-destructive: only touches variations/hub/.
 *
 * HUD PERSISTENCE — the shared <OrbitalHud/> is mounted ONCE here, OUTSIDE the
 * mode AnimatePresence, so it survives overview↔focus. That keeps its load-
 * bearing singleton surfaces alive in BOTH modes: the global ToastContainer
 * (toasts fired by the focused real feature tabs — export/import/save feedback),
 * the window keydown listener from useKeyboardShortcuts, and (in focus) the
 * dashboard filter/export cluster the production tabs rely on. The sibling
 * variations (mission, ambient) mount it persistently too; scoping it to the
 * overview alone would silently drop those surfaces the moment a station launches
 * — exactly when the dashboard tools are most needed. `showDashboardTools` is
 * gated to focus mode: in overview the bridged `activeSectionId` may be a stale
 * dashboard id the user is not looking at, so the dashboard tool cluster stays
 * suppressed there (matching the OrbitalHud contract).
 */
import { useEffect, useRef, useState } from 'react';

import { AnimatePresence, MotionConfig, motion } from 'framer-motion';

import { uiSpring } from '../../../motion/springs';
import { PAGE_LABELS } from '../../../navigation/pageLabels';
import { useDocumentTitle } from '../../../navigation/useDocumentTitle';
import { OrbitalHud } from '../../hud/OrbitalHud';
import { OrbitalScene } from '../../scene/OrbitalScene';
import { SECTIONS } from '../../sections';
import { useTelemetry } from '../../useTelemetry';

import { HubFocus } from './HubFocus';
import { HubOverview } from './HubOverview';
import { useHubMode } from './useHubMode';
import styles from './hub.module.css';

/** Browser-tab name of the hub overview. */
const HUB_TITLE = 'Spatial Hub';

export default function SpatialHubVariation(): React.JSX.Element {
  const telemetry = useTelemetry();
  const { mode, activeSectionId, lastLaunchedId, launch, goHome } = useHubMode();
  // The browser tab names the station in view, or the hub on the overview.
  useDocumentTitle(mode === 'overview' ? HUB_TITLE : PAGE_LABELS[activeSectionId]);

  // At phone width the HUD wraps onto a second row; the focus bar reads its
  // bottom edge (--hud-bottom) so it starts below the HUD instead of under it.
  const hudRef = useRef<HTMLDivElement>(null);
  const [hudBottom, setHudBottom] = useState(0);
  useEffect(() => {
    const dock = hudRef.current;
    if (!dock || typeof ResizeObserver === 'undefined') return undefined;
    const measure = () => {
      const root = dock.offsetParent as HTMLElement | null;
      const bottom = dock.getBoundingClientRect().bottom - (root?.getBoundingClientRect().top ?? 0);
      setHudBottom(Math.round(bottom));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(dock);
    return () => observer.disconnect();
  }, []);

  return (
    <div
      className={styles.root}
      style={hudBottom > 0 ? ({ ['--hud-bottom' as string]: `${hudBottom}px` } as React.CSSProperties) : undefined}
    >
      {/* Ambient planet backdrop — REUSED unchanged; reacts to results state and
          the active section's group. In the hub the planet is DECORATIVE ONLY:
          the foreground scroll / focus-surface layer (z above the canvas) owns
          pointer events across the whole viewport, so the real navigation
          affordances are the launch grid (overview) and the focus jump rail /
          Back-to-hub (focus), not the scene markers. `onSelectSection` is
          intentionally NOT passed here — .sceneLayer's pointer-events:none plus
          OrbitalScene's own aria-hidden root make the markers structurally
          unreachable by mouse or assistive tech in this layout, so wiring a
          handler that can never fire would be dead code. The scene still throttles
          itself in focus mode via `isFocusMode` below. If a future hub layout ever
          yields a reachable planet viewport, thread a real `onSelectSection` back
          in at that point (see OrbitalScene.tsx's contract). */}
      <div className={styles.sceneLayer}>
        <OrbitalScene
          activeSectionId={activeSectionId}
          sections={SECTIONS}
          hasResults={telemetry.hasResults}
          isFocusMode={mode === 'focus'}
        />
      </div>

      {/* Persistent shared HUD — single instance, never unmounted across modes so
          toasts / keyboard shortcuts / (focus) filters+export stay alive. */}
      <div ref={hudRef} className={`${styles.hudDock} ${mode === 'focus' ? styles.hudDockFocus : ''}`}>
        <OrbitalHud compact showDashboardTools={mode === 'focus'} />
      </div>

      <div className={styles.content}>
        {/* reducedMotion="user" cancels framer's JS-driven motion under the OS
            setting (a CSS media query alone can't fully stop it). */}
        <MotionConfig reducedMotion="user">
          {/* H-P1-8: popLayout runs exit and enter together (no 480ms wait), and the
              spring is interruptible; offsets mirror (enter from +, exit to -). */}
          <AnimatePresence mode="popLayout" initial={false}>
            {mode === 'overview' ? (
              <motion.div
                key="overview"
                className={styles.modeLayer}
                initial={{ opacity: 0, scale: 1.02 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 1.02 }}
                transition={uiSpring}
              >
                <HubOverview
                  telemetry={telemetry}
                  activeSectionId={activeSectionId}
                  restoreFocusId={lastLaunchedId}
                  onLaunch={launch}
                />
              </motion.div>
            ) : (
              <motion.div
                key="focus"
                className={styles.modeLayer}
                initial={{ opacity: 0, scale: 0.98 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.98 }}
                transition={uiSpring}
              >
                <HubFocus
                  activeSectionId={activeSectionId}
                  onLaunch={launch}
                  onGoHome={goHome}
                />
              </motion.div>
            )}
          </AnimatePresence>
        </MotionConfig>
      </div>
    </div>
  );
}
