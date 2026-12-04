/**
 * Top bar (UI redesign Phase 1b — roadmap 01 §3.1, §3.4).
 *
 * The full-width emerald chrome bar is replaced by a slim, NEUTRAL sticky top
 * bar (--surface, --z-sticky:30). Section navigation has moved to the left
 * Sidebar, so this bar carries only: the wordmark, the `Section › Tab`
 * breadcrumb (the persistent "you are here", roadmap 01 F9), the global
 * execution-progress indicator, help, the zoom setting and the palette picker.
 * On <768px it also hosts the hamburger that opens the sidebar drawer.
 */

import { Menu, Check, X, Loader2, ChevronRight, Orbit, AlertTriangle } from 'lucide-react';
import { useState, useEffect } from 'react';
import { clsx } from 'clsx';
import { AnimatePresence, motion } from 'framer-motion';

import { useWorkflowStore } from '../../store/workflowStore';
import { useNavigationStore } from '../../store/navigationStore';
import { navToSectionId } from '../../preview-orbital/useOrbitalNav';
import { locationToBreadcrumb } from '../../navigation/routes';
import { HelpButton } from '../ui/GettingStartedWizard';
import { OnboardingProgress } from '../common/OnboardingProgress';
import { PaletteMenu } from './PaletteMenu';
import { ZoomSelect } from './ZoomSelect';
import { StaggeredHeading } from '../../motion';
import { Button } from '../ui/Button';
import { Modal } from '../ui/Modal';
import { failureCountLabel } from '../../features/workflow/builder/runFailures';

export interface HeaderProps {
  /** Opens the mobile sidebar drawer (<768px). */
  onOpenMenu?: () => void;
  /** Whether the mobile drawer is currently open (drives aria-expanded). */
  menuOpen?: boolean;
  /** id of the drawer element the menu button controls (drives aria-controls). */
  menuControlsId?: string;
  /** True once the scrollport has moved, so the header shows its edge fade. */
  scrolled?: boolean;
}

export function Header({ onOpenMenu, menuOpen = false, menuControlsId, scrolled = false }: HeaderProps) {
  const { executionStatus } = useWorkflowStore();
  const asOfDate = useWorkflowStore((state) => {
    const asOf = state.dataConfig.asOf;
    return asOf?.vintageColumn && asOf.asOfDate ? asOf.asOfDate : null;
  });
  const [showCompleted, setShowCompleted] = useState(false);
  const [confirmLeave, setConfirmLeave] = useState(false);
  const setMainSection = useNavigationStore((s) => s.setMainSection);
  const setWorkflowTab = useNavigationStore((s) => s.setWorkflowTab);

  const mainSection = useNavigationStore((s) => s.mainSection);
  const workflowTab = useNavigationStore((s) => s.workflowTab);
  const dashboardTab = useNavigationStore((s) => s.dashboardTab);
  const hubSection = navToSectionId(mainSection, workflowTab, dashboardTab);
  const crumb = locationToBreadcrumb({ mainSection, workflowTab, dashboardTab });

  const isRunning = executionStatus.status === 'running';
  const isFailed = executionStatus.status === 'failed';
  // A run that finished with failed workflows is not a clean "Done".
  const failureCount =
    executionStatus.status === 'completed' ? executionStatus.failures?.length ?? 0 : 0;
  const doneLabel = failureCount > 0 ? `Done with ${failureCountLabel(failureCount)}` : 'Done';
  const showProgress = isRunning || isFailed || showCompleted;

  // Flash "completed" briefly then hide. Both the flash-on and the timed
  // flash-off run inside a single deferred timer so the effect never calls
  // setState synchronously in its body (avoids cascading renders).
  useEffect(() => {
    if (executionStatus.status === 'completed') {
      const showTimer = setTimeout(() => setShowCompleted(true), 0);
      const hideTimer = setTimeout(() => setShowCompleted(false), 3000);
      return () => {
        clearTimeout(showTimer);
        clearTimeout(hideTimer);
      };
    }
    if (executionStatus.status === 'running') {
      const resetTimer = setTimeout(() => setShowCompleted(false), 0);
      return () => clearTimeout(resetTimer);
    }
  }, [executionStatus.status]);

  return (
    <header className="sticky top-0 z-[var(--z-sticky)] glass-header !rounded-none">
      <div className="flex h-[var(--chrome-header)] items-center gap-[var(--space-3)] px-[var(--space-4)]">
        {/* Mobile menu (drawer toggle) — <768px only. */}
        {onOpenMenu && (
          <button
            type="button"
            onClick={onOpenMenu}
            className="shell-hit md:hidden inline-flex items-center justify-center rounded-[var(--radius-md)] p-2 text-[var(--on-surface-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
            aria-label="Open navigation menu"
            aria-haspopup="dialog"
            aria-expanded={menuOpen}
            aria-controls={menuControlsId}
          >
            <Menu className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" />
          </button>
        )}

        {/* Wordmark — emerald-as-text mark on a neutral surface (no green chrome). */}
        <div className="flex items-center gap-[var(--space-3)]">
          <div className="flex h-8 w-8 items-center justify-center rounded-[var(--radius-xl)] bg-[var(--surface-2)] border border-[var(--border)]">
            <svg
              viewBox="0 0 24 24"
              className="h-5 w-5 text-[var(--accent-text)]"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polygon points="12,2 20,7 20,17 12,22 4,17 4,7" />
              <polyline points="12,2 12,12 20,7" />
              <line x1="4" y1="17" x2="12" y2="12" />
            </svg>
          </div>
          <StaggeredHeading
            as="span"
            text="Tidymodels Studio"
            mode="word"
            className="aurora-text hidden font-[family-name:var(--font-display)] text-[length:var(--text-base)] font-bold tracking-tight sm:inline"
          />
        </div>

        {/* Breadcrumb — Section › Tab (roadmap 01 F9). */}
        {/* Shown only where at least a shortened section name fits; the page
            header repeats the same trail below the bar. */}
        <nav aria-label="Breadcrumb" className="@container min-w-0 flex-1">
          <ol className="hidden min-w-0 items-center gap-1.5 text-[length:var(--text-sm)] @[8rem]:flex">
            <li className="min-w-0 truncate text-[var(--on-surface-muted)]">{crumb.section}</li>
            {crumb.tab && (
              <>
                <li aria-hidden="true" className="text-[var(--text-faint)]">
                  <ChevronRight className="h-4 w-4" strokeWidth={1.75} />
                </li>
                <li aria-current="page" className="min-w-0 truncate font-semibold text-[var(--on-surface)]">
                  {crumb.tab}
                </li>
              </>
            )}
          </ol>
        </nav>

        {/* Right cluster — as-of badge, progress, onboarding, help, theme. */}
        <div className="flex items-center gap-[var(--space-3)]">
          {asOfDate && (
            <span
              data-testid="as-of-badge"
              className="hidden sm:inline-flex items-center rounded-full border border-[var(--border)] bg-[var(--surface-2)] px-2.5 py-1 text-[length:var(--text-xs)] font-medium text-[var(--on-surface)]"
            >
              As of {asOfDate}
            </span>
          )}
          <AnimatePresence>
            {showProgress && (
              <motion.div
                id="header-progress-pill"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.2 }}
                className="ipad-labeled-flex hidden min-w-0 items-center gap-[var(--space-2)] lg:flex"
              >
                {isRunning && (
                  <>
                    <Loader2
                      className="h-3.5 w-3.5 animate-spin text-[var(--accent-text)] flex-shrink-0"
                      aria-hidden="true"
                    />
                    {/* F-03: the execution bar carries an explicit progressbar
                        role + aria values so screen readers can read the live
                        run percentage (mirrors the setup meter below). */}
                    <div
                      className="ipad-portrait-hide h-1.5 w-24 overflow-hidden rounded-full bg-[var(--surface-2)] flex-shrink-0"
                      role="progressbar"
                      aria-valuenow={Math.round(executionStatus.progress)}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-label={`Workflow execution: ${Math.round(executionStatus.progress)}% complete`}
                    >
                      <motion.div
                        className="h-full rounded-full bg-[var(--primary)]"
                        initial={{ width: 0 }}
                        animate={{ width: `${executionStatus.progress}%` }}
                        transition={{ duration: 0.4, ease: 'easeOut' }}
                      />
                    </div>
                    <span className="text-[length:var(--text-xs)] font-medium tabular-nums text-[var(--on-surface-muted)] flex-shrink-0">
                      {Math.round(executionStatus.progress)}%
                    </span>
                  </>
                )}
                {showCompleted && !isRunning && (
                  <span
                    data-testid="header-run-done"
                    className={clsx(
                      'flex items-center gap-1.5 text-[length:var(--text-xs)] font-medium',
                      failureCount > 0 ? 'text-[var(--warning-text)]' : 'text-[var(--accent-text)]',
                    )}
                  >
                    {failureCount > 0 ? (
                      <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                    ) : (
                      <Check className="h-3.5 w-3.5" aria-hidden="true" />
                    )}{' '}
                    {doneLabel}
                  </span>
                )}
                {isFailed && (
                  <span className="flex items-center gap-1.5 text-[length:var(--text-xs)] font-medium text-[var(--destructive-text)]">
                    <X className="h-3.5 w-3.5" aria-hidden="true" /> Failed
                  </span>
                )}
              </motion.div>
            )}
          </AnimatePresence>

          {/* H-P1-43: portrait keeps a compact status chip (spinner and percent);
              tapping it opens the Build route where the run detail lives. The
              96px bar and the setup meter hide in portrait, and the meter moves
              into the Help menu. */}
          {showProgress && (
            <button
              type="button"
              data-testid="header-progress-chip"
              onClick={() => {
                setMainSection('workflow');
                setWorkflowTab('build');
              }}
              aria-label={
                isRunning
                  ? `Workflow running, ${Math.round(executionStatus.progress)}% complete. Open run detail`
                  : isFailed
                  ? 'Workflow failed. Open run detail'
                  : `Workflow ${doneLabel.toLowerCase()}. Open run detail`
              }
              className="ipad-portrait-show shell-hit items-center gap-1.5 rounded-[var(--radius-md)] px-2 text-[length:var(--text-xs)] font-medium tabular-nums text-[var(--on-surface-muted)] hover:bg-[var(--surface-2)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
            >
              {isRunning && (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--accent-text)]" aria-hidden="true" />
                  {Math.round(executionStatus.progress)}%
                </>
              )}
              {!isRunning && isFailed && (
                <>
                  <X className="h-3.5 w-3.5 text-[var(--destructive)]" aria-hidden="true" /> Failed
                </>
              )}
              {!isRunning && !isFailed && failureCount > 0 && (
                <>
                  <AlertTriangle className="h-3.5 w-3.5 text-[var(--warning)]" aria-hidden="true" /> {doneLabel}
                </>
              )}
              {!isRunning && !isFailed && failureCount === 0 && (
                <>
                  <Check className="h-3.5 w-3.5 text-[var(--accent-text)]" aria-hidden="true" /> Done
                </>
              )}
            </button>
          )}

          <div className="ipad-labeled-block ipad-portrait-hide hidden w-32 flex-shrink-0 lg:block">
            <OnboardingProgress compact />
          </div>

          {/* Forward link into the promoted Spatial Hub (the 3D dashboard). A
              plain anchor (full-page nav) because the shell is chosen by the
              one-time pathname guard in main.tsx, not react-router. */}
          <a
            href={`/?section=${hubSection}`}
            title="Open the Spatial Hub (3D dashboard)"
            aria-label="Open Spatial Hub"
            onClick={(event) => {
              // H-P1-46: leaving drops live execution status and progress (the
              // Hub is a separate document), so a running job asks first.
              if (isRunning) {
                event.preventDefault();
                setConfirmLeave(true);
              }
            }}
            className="shell-hit [-webkit-touch-callout:none] hidden items-center gap-1.5 rounded-[var(--radius-md)] px-2.5 py-1.5 text-[length:var(--text-xs)] font-medium text-[var(--on-surface-muted)] transition-colors hover:bg-[var(--surface-2)] hover:text-[var(--accent-text)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] sm:inline-flex"
          >
            <Orbit className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
            <span className="ipad-labeled-inline ipad-portrait-hide hidden lg:inline">Spatial Hub</span>
            <span className="ipad-portrait-show" aria-hidden="true">Hub</span>
          </a>

          <HelpButton />

          {/* Zoom for text and controls on every page of this shell. */}
          <ZoomSelect />

          {/* Colour palette picker (replaces the binary light/dark toggle — the
              'Light' palette is light mode, the rest are dark variants). */}
          <PaletteMenu />
        </div>
      </div>
      <div className={clsx('scroll-edge', scrolled && 'is-scrolled')} aria-hidden="true" />
      <Modal
        isOpen={confirmLeave}
        onClose={() => setConfirmLeave(false)}
        title="Leave while a run is in progress?"
        size="sm"
        footer={
          <>
            <Button variant="outline" size="sm" onClick={() => setConfirmLeave(false)}>
              Stay here
            </Button>
            <Button
              variant="primary"
              size="sm"
              onClick={() => {
                setConfirmLeave(false);
                window.location.assign(`/?section=${hubSection}`);
              }}
            >
              Open Spatial Hub
            </Button>
          </>
        }
      >
        <p className="text-[length:var(--text-sm)] text-[var(--on-surface-muted)]">
          Switching shells reloads the page. The live progress of the run in flight is not carried
          across, so you would have to open the results from history once it finishes.
        </p>
      </Modal>
    </header>
  );
}
