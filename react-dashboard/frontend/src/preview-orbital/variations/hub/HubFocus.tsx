/**
 * HubFocus — mode B of the Spatial Hub.
 *
 * Hosts a single station's REAL feature tab via <SectionSurface /> inside a
 * glass surface, with a prominent "Back to hub" control (the way home) and a
 * compact in-group jump rail so a user can move between sibling stations without
 * round-tripping through the overview. The active section is bridged to the real
 * navigationStore, so launching here keeps deep-links and cross-nav coherent.
 *
 * Accessibility:
 *   - On mount (overview→focus) keyboard/SR focus moves to the "Back to hub"
 *     button so the user is not dropped to <body>; an aria-live region announces
 *     the active station.
 *   - Escape returns to the hub, BUT only when no modal/drawer from the hosted
 *     real tab is open (those own Escape) and the user is not typing — see the
 *     guard in the handler.
 */
import { useEffect, useMemo, useRef } from 'react';

import { ArrowLeft, LayoutGrid } from 'lucide-react';

import { SectionSurface } from '../../surfaces/SectionSurface';
import { SECTIONS } from '../../sections';
import type { Section, SectionId } from '../../types';

import { scrollFadeAttr, useScrollFade } from './scrollFade';
import { GROUP_COLOR } from './stationMeta';
import styles from './hub.module.css';

interface HubFocusProps {
  activeSectionId: SectionId;
  onLaunch: (id: SectionId) => void;
  onGoHome: () => void;
}

export function HubFocus({
  activeSectionId,
  onLaunch,
  onGoHome,
}: HubFocusProps): React.JSX.Element {
  const active = useMemo<Section | undefined>(
    () => SECTIONS.find((s) => s.id === activeSectionId),
    [activeSectionId],
  );

  // Sibling stations in the same group power the quick-jump rail.
  const siblings = useMemo<Section[]>(
    () => (active ? SECTIONS.filter((s) => s.group === active.group) : []),
    [active],
  );

  const hue = active ? GROUP_COLOR[active.group] : 'var(--accent-text)';

  // The rail scrolls sideways; each edge fades only while stations are hidden
  // past it, so the fade itself says "more this way".
  const railRef = useRef<HTMLElement>(null);
  const railFade = useScrollFade(railRef, siblings.map((s) => s.id).join('|'));

  // After overview→focus the focused station <button> has unmounted; without this
  // the keyboard/SR user falls to <body>. Move focus to the way home so the
  // return affordance is the first stop and the active region is in context.
  const backRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    backRef.current?.focus();
  }, []);

  // Escape returns to the hub — the near-universal "exit this focused view"
  // gesture. GUARD: bail if the hosted real tab has an open modal/drawer (which
  // owns Escape to close itself first) or the user is typing in a field. We detect
  // an open dialog via any live [role="dialog"]/[role="alertdialog"] in the
  // document — the app's Modal/drawers/popovers all carry one — so Escape only
  // falls through to "back to hub" once the tab's own overlays are dismissed.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key !== 'Escape' || event.defaultPrevented) return;
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (document.querySelector('[role="dialog"], [role="alertdialog"]')) return;
      onGoHome();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onGoHome]);

  return (
    <div className={styles.focus} style={{ ['--groupColor' as string]: hue }}>
      {/* Polite announcement of the active station for screen-reader users on each
          launch / sibling jump. Visually hidden; conveys the same context the
          crumb shows sighted users. */}
      <p className={styles.srStatus} role="status" aria-live="polite">
        {active ? `${active.group} · ${active.label} station` : activeSectionId} — press Escape to
        return to the hub.
      </p>

      <div className={styles.focusBar}>
        <button ref={backRef} type="button" className={`${styles.backCta} shell-hit`} onClick={onGoHome}>
          <ArrowLeft className={styles.backCtaIcon} aria-hidden="true" />
          Back to hub
        </button>

        <span className={styles.focusCrumb}>
          <LayoutGrid
            aria-hidden="true"
            style={{ width: 14, height: 14, color: 'var(--text-faint)' }}
          />
          <span className={styles.focusCrumbGroup}>{active?.group ?? 'Section'}</span>
          <span className={styles.focusCrumbSep} aria-hidden="true">
            /
          </span>
          <span className={styles.focusCrumbStation}>{active?.label ?? activeSectionId}</span>
        </span>

        {siblings.length > 1 && (
          <nav
            ref={railRef}
            className={styles.focusJump}
            data-fade={scrollFadeAttr(railFade)}
            aria-label={`${active?.group ?? ''} stations`}
          >
            {siblings.map((section) => {
              const isActive = section.id === activeSectionId;
              return (
                <button
                  key={section.id}
                  type="button"
                  onClick={() => onLaunch(section.id)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`${styles.focusJumpBtn} shell-hit ${isActive ? styles.focusJumpActive : ''}`}
                >
                  {section.label}
                </button>
              );
            })}
          </nav>
        )}
      </div>

      <div className={styles.focusSurface}>
        <div className={styles.focusSurfaceInner}>
          <SectionSurface sectionId={activeSectionId} hideHeader />
        </div>
      </div>
    </div>
  );
}
