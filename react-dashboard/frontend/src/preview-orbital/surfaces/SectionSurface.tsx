/**
 * SectionSurface — hosts the REAL feature tab for a given SectionId inside an
 * Orbital-styled "glass" panel that floats over the ambient 3D planet backdrop.
 *
 * The real feature components (src/features/**) are reused UNCHANGED: they consume
 * the same global Zustand stores, BrowserRouter and i18n provided at the app root,
 * and the same index.css tokens, so they function and theme correctly when rendered
 * here. This file only provides the surrounding chrome — panel depth, a section
 * header/eyebrow, a graceful section-change transition, an Orbital loading state,
 * and a per-panel error boundary so one failing tab never blanks the shell.
 *
 * Owned by the surface-system agent: touches only src/preview-orbital/surfaces/.
 */
import { Suspense, useMemo } from 'react';

import { AnimatePresence, MotionConfig, motion } from 'framer-motion';

import { RunLabel } from '../../components/common/RunLabel';
import { ErrorBoundary } from '../../components/ErrorBoundary';
import { DASHBOARD_TABS } from '../../store/navigationStore';
import { SECTIONS } from '../sections';
import type { Section, SectionId } from '../types';

import { SurfaceError, SurfaceLoading } from './SurfaceFallbacks';
import styles from './SectionSurface.module.css';

/** Stable lookup so a render never linear-scans SECTIONS more than once. */
const SECTION_BY_ID: ReadonlyMap<SectionId, Section> = new Map(
  SECTIONS.map((section) => [section.id, section]),
);

/**
 * Results sections carry the shared run label, so every one names the run its
 * numbers come from. Experiments lists runs itself and has none.
 */
function showsRunLabel(id: SectionId): boolean {
  return id !== 'experiments' && (DASHBOARD_TABS as readonly string[]).includes(id);
}

/** Short instrument-style stamp shown on the right of the panel header. */
function sectionStamp(section: Section): string {
  const index = SECTIONS.indexOf(section) + 1;
  const total = SECTIONS.length;
  const ordinal = String(index).padStart(2, '0');
  return `SEC ${ordinal} / ${String(total).padStart(2, '0')} · ${section.id.toUpperCase()}`;
}

/**
 * The body that renders the real component. Re-keyed on sectionId so the lazy
 * component fully remounts on section change (matching the production App's
 * per-tab Suspense + ErrorBoundary semantics) and the boundary resets cleanly.
 */
function SectionBody({ section }: { section: Section }): React.JSX.Element {
  const { Component, label } = section;
  return (
    <ErrorBoundary
      level="section"
      resetKeys={[section.id]}
      fallback={
        <SurfaceError
          sectionLabel={label}
          message=""
          onRetry={() => window.location.reload()}
        />
      }
    >
      <Suspense fallback={<SurfaceLoading label={`Loading ${label}…`} />}>
        <Component />
      </Suspense>
    </ErrorBoundary>
  );
}

export function SectionSurface({
  sectionId,
  hideHeader = false,
}: {
  sectionId: SectionId;
  /** H-P2-5: visually hide the header band (kept in the DOM so the h1 still
   *  names the region for assistive tech) when a parent already shows the crumb. */
  hideHeader?: boolean;
}): React.JSX.Element {
  const section = useMemo(() => SECTION_BY_ID.get(sectionId), [sectionId]);

  // Defensive: an unknown id should never blank the shell. Render an in-panel
  // error rather than throwing so the surrounding Orbital nav stays usable.
  if (!section) {
    return (
      <div className={styles.surface}>
        <div className={styles.body}>
          <SurfaceError
            sectionLabel="Section"
            message={`Unknown section "${sectionId}".`}
            onRetry={() => window.location.reload()}
          />
        </div>
      </div>
    );
  }

  return (
    <section
      className={styles.surface}
      aria-label={`${section.label} workspace`}
      data-section={section.id}
    >
      <header className={hideHeader ? `${styles.header} ${styles.headerHidden}` : styles.header}>
        <div className={styles.headerText}>
          <span className={styles.eyebrow}>
            <span className={styles.eyebrowDot} aria-hidden="true" />
            <span className={styles.eyebrowGroup}>{section.group}</span>
          </span>
          <h1 className={styles.title}>{section.label}</h1>
        </div>
        <span className={styles.headerMeta} aria-hidden="true">
          {sectionStamp(section)}
        </span>
      </header>

      {/* data-scroll-root: the one scroller for this surface (H-P0-6). Builder
          scroll helpers resolve it instead of Classic's #main-content. */}
      <div className={styles.body} data-scroll-root>
        {/* reducedMotion="user" makes every motion.* below honour the OS setting
            (framer animates via JS, which a CSS media query can't fully cancel). */}
        <MotionConfig reducedMotion="user">
          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={section.id}
              className={styles.swap}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.22, ease: [0.2, 0, 0, 1] }}
            >
              {showsRunLabel(section.id) && <RunLabel className={styles.runLabel} />}
              <SectionBody section={section} />
            </motion.div>
          </AnimatePresence>
        </MotionConfig>
      </div>
    </section>
  );
}
