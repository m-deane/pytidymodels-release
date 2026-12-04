/**
 * Surface fallbacks — the Orbital-styled loading + error states shown inside a
 * SectionSurface panel. Kept separate from SectionSurface.tsx so the panel chrome
 * stays focused. Pure presentation; consumes index.css tokens via the CSS module.
 *
 * Owned by the surface-system agent (src/preview-orbital/surfaces/ only).
 */
import { AlertTriangle, RotateCcw } from 'lucide-react';

import styles from './SectionSurface.module.css';

/**
 * Orbital loading state — a calm ticking ring with an orbiting node. The
 * animation freezes under prefers-reduced-motion (handled in the CSS module),
 * so this honours the user's OS setting without extra JS.
 */
export function SurfaceLoading({ label }: { label: string }): React.JSX.Element {
  return (
    <div className={styles.loading} role="status" aria-busy="true" aria-live="polite">
      <div className={styles.loaderRing} aria-hidden="true">
        <span className={styles.loaderNode} />
      </div>
      <span className={styles.loaderLabel}>{label}</span>
    </div>
  );
}

interface SurfaceErrorProps {
  /** Human label of the section that failed, for the headline. */
  sectionLabel: string;
  /** The caught error message, surfaced for diagnosis. */
  message: string;
  /** Reset the boundary and retry rendering the real component. */
  onRetry: () => void;
}

/**
 * In-panel error fallback. Distinct from the app-level ErrorBoundary chrome:
 * compact and scoped to the panel so one failing tab degrades gracefully while
 * the Orbital shell (nav + 3D backdrop) stays fully interactive.
 */
export function SurfaceError({
  sectionLabel,
  message,
  onRetry,
}: SurfaceErrorProps): React.JSX.Element {
  return (
    <div className={styles.error} role="alert" aria-live="assertive">
      <div className={styles.errorIconWrap} aria-hidden="true">
        <AlertTriangle size={20} strokeWidth={1.75} />
      </div>
      <h2 className={styles.errorTitle}>{sectionLabel} failed to load</h2>
      <p className={styles.errorMsg}>
        This panel hit an error. The rest of the workspace is unaffected — retry
        below or switch to another section.
      </p>
      {message ? <p className={styles.errorCode}>{message}</p> : null}
      <button type="button" className={styles.errorButton} onClick={onRetry}>
        <RotateCcw className={styles.errorButtonIcon} strokeWidth={1.75} aria-hidden="true" />
        Retry
      </button>
    </div>
  );
}
