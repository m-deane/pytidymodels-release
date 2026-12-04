/**
 * OrbitalHud — the shared global command surface for every end-to-end Orbital
 * variation. It wires the REAL production app tools into one Orbital-styled
 * command bar so the variations get full functionality without re-implementing
 * anything:
 *
 *   - Notifications    → src/components/ui/Toast (ToastContainer + toast API)
 *   - Theme attribute  → src/store/themeStore (mirrors App.tsx's data-theme effect)
 *   - Global filters   → src/components/dashboard/GlobalFilterBar  (dashboard only)
 *   - Export           → src/components/dashboard/ExportButton     (dashboard only)
 *   - Import results   → resultsStore.importResultFromJSON + sanitizeResultJson
 *   - Settings         → src/components/ui/ConfigurationPanel
 *   - Keyboard help    → src/components/ui/KeyboardShortcutsPanel + useKeyboardShortcuts
 *   - Onboarding       → src/components/ui/GettingStartedWizard + onboardingStore
 *   - Run history      → workflowStore.workflowHistory (+ clear-all, guarded)
 *
 * Live status (run count / models / best RMSE / run pip) is read from the REAL
 * telemetry hook — never mock data.
 *
 * The component MOUNTS the panels/drawers/modals/toasts it controls. To stay safe
 * if a layout renders more than one <OrbitalHud/>, the singleton surfaces
 * (ToastContainer + the first-visit wizard auto-open) are guarded by a module
 * mount-order ref so they appear exactly once.
 *
 * Tokens only (src/index.css :root). Keyboard-accessible, ARIA-labelled,
 * reduced-motion-safe.
 */
import { useEffect, useRef, useState } from 'react';
import {
  Filter,
  HelpCircle,
  History,
  Keyboard,
  Settings2,
  Trash2,
  Upload,
} from 'lucide-react';

import { ToastContainer } from '../../components/ui/Toast';
import { toast } from '../../components/ui/toastStore';
import { ConfigurationPanel } from '../../components/ui/ConfigurationPanel';
import { KeyboardShortcutsPanel } from '../../components/ui/KeyboardShortcutsPanel';
import { GettingStartedWizard } from '../../components/ui/GettingStartedWizard';
import { Button } from '../../components/ui/Button';
import { Modal } from '../../components/ui/Modal';
import { GlobalFilterDrawer } from '../../components/dashboard/GlobalFilterBar';
import { ExportButton } from '../../components/dashboard/ExportButton';
import { useThemeStore } from '../../store/themeStore';
import { useOnboardingStore } from '../../store/onboardingStore';
import { DASHBOARD_TABS, useNavigationStore, type DashboardTab } from '../../store/navigationStore';
import { useResultsStore } from '../../store/resultsStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { useDashboardFilterStore } from '../../store/dashboardFilterStore';
import { useKeyboardShortcuts } from '../../hooks/useKeyboardShortcuts';
import { sanitizeResultJson } from '../../utils/importSanitize';
import { openResultImportPicker } from '../../utils/resultBundleImport';

import { useOrbitalNav } from '../useOrbitalNav';
import { useTelemetry } from '../useTelemetry';

import styles from './orbital-hud.module.css';

export interface OrbitalHudProps {
  /** Compact rendering for tight placements (e.g. the hub overview). */
  compact?: boolean;
  /**
   * Whether the dashboard-only tool cluster (filters · import · export) may be
   * shown. Defaults to `true` so mission/ambient (where `activeSectionId` always
   * equals the visible tab) keep their current behaviour. The Spatial Hub renders
   * this bar in OVERVIEW mode, where `activeSectionId` is bridged to the real
   * navigationStore and can still be a dashboard id carried over from earlier
   * navigation — so the hub overview passes `false` to suppress tools that target
   * a context the user is not currently looking at. Even when `true`, the cluster
   * still only appears on actual dashboard sections (it is gated by both flags).
   */
  showDashboardTools?: boolean;
}

/**
 * Module-level singleton guard. Multiple <OrbitalHud/> instances may mount (one
 * per variation in a comparison view); only the first one to mount owns the
 * truly-global surfaces (one ToastContainer; one first-visit wizard auto-open).
 * Instances register on mount and the lowest live id wins, so the role survives
 * the first instance unmounting. All mutation happens inside effects (never
 * during render) to keep render pure.
 */
const hudInstances = new Set<number>();
const nextHudInstanceId = (() => {
  let serial = 0;
  return (): number => {
    serial += 1;
    return serial;
  };
})();

/**
 * One-shot session guard for the first-visit wizard auto-open. The persisted
 * `hasSeenWizard` flag (onboardingStore) only flips true once the user dismisses
 * the wizard, so until then it stays false. In the Orbital gallery, flipping
 * `?v=` unmounts the old variation (and its OrbitalHud) and mounts a new one,
 * recreating the module `hudInstances` Set and `isOwner` state — which would
 * re-run the auto-open effect and re-pop the wizard on EVERY variation switch.
 * The instance guard above only dedupes CONCURRENT instances; it does not survive
 * a remount. This module-level latch fires the auto-open at most once per page
 * session regardless of remounts, so the wizard never re-pops in the compare
 * gallery. The manual Getting Started button is unaffected.
 */
let wizardAutoOpenAttempted = false;

/** Dashboard section ids — gate filters/export/import to these. */
const DASHBOARD_SECTION_IDS: ReadonlySet<string> = new Set<string>(DASHBOARD_TABS);

/** Format best-RMSE for the status readout (compact, tabular). */
function formatRmse(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—';
  if (value >= 1000) return value.toExponential(2);
  if (value >= 1) return value.toFixed(2);
  return value.toPrecision(3);
}

export function OrbitalHud({
  compact = false,
  showDashboardTools = true,
}: OrbitalHudProps = {}): React.JSX.Element {
  // Claim a stable instance id (assigned in the mount effect, never during
  // render) and decide whether THIS instance owns the singleton surfaces
  // (lowest live id wins).
  const instanceIdRef = useRef<number>(0);
  const [isOwner, setIsOwner] = useState(false);
  useEffect(() => {
    if (instanceIdRef.current === 0) {
      instanceIdRef.current = nextHudInstanceId();
    }
    const id = instanceIdRef.current;
    hudInstances.add(id);
    setIsOwner(Math.min(...hudInstances) === id);
    return () => {
      hudInstances.delete(id);
    };
  }, []);

  // --- Real app state --------------------------------------------------------
  const theme = useThemeStore((s) => s.theme);

  const hasSeenWizard = useOnboardingStore((s) => s.hasSeenWizard);
  const openWizard = useOnboardingStore((s) => s.openWizard);

  const setMainSection = useNavigationStore((s) => s.setMainSection);
  const setWorkflowTab = useNavigationStore((s) => s.setWorkflowTab);
  const setDashboardTab = useNavigationStore((s) => s.setDashboardTab);

  const results = useResultsStore((s) => s.results);
  const clearResults = useResultsStore((s) => s.clearResults);
  const importResultFromJSON = useResultsStore((s) => s.importResultFromJSON);

  const workflowHistory = useWorkflowStore((s) => s.workflowHistory);
  const clearWorkflowHistory = useWorkflowStore((s) => s.clearWorkflowHistory);

  const hasActiveFilters = useDashboardFilterStore((s) => s.hasActiveFilters);
  const activeFilterCount = useDashboardFilterStore((s) => s.activeFilterCount);

  const { activeSectionId } = useOrbitalNav();
  const telemetry = useTelemetry();

  // --- Local panel/drawer/modal state ---------------------------------------
  const [configOpen, setConfigOpen] = useState(false);
  const [filterDrawerOpen, setFilterDrawerOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [clearConfirmOpen, setClearConfirmOpen] = useState(false);
  const historyWrapRef = useRef<HTMLDivElement>(null);

  // Whether the active (bridged) section is a dashboard section — used to wire
  // keyboard-shortcut navigation, which must always track REAL navigation state.
  const isDashboardSection = DASHBOARD_SECTION_IDS.has(activeSectionId);
  // Gate the dashboard-only TOOL cluster on BOTH the active section AND the host's
  // context signal. On the hub OVERVIEW the host passes showDashboardTools=false
  // because `activeSectionId` (bridged to navigationStore) may still be a stale
  // dashboard id from earlier navigation, so the tools would target a context the
  // user is not looking at. Default true keeps mission/ambient unchanged.
  const isDashboard = showDashboardTools && isDashboardSection;
  const hasRunsToClear = results.length > 0 || workflowHistory.length > 0;
  const filtersActive = hasActiveFilters();
  const filterCount = activeFilterCount();

  // --- Theme: mirror App.tsx's data-theme effect so a theme change actually re-themes
  // even when this HUD is mounted outside the production App tree (the Orbital
  // preview is its own route). the theme store also applies it, but this
  // keeps the attribute correct on mount / external theme changes.
  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'light') {
      root.setAttribute('data-theme', 'light');
      root.classList.remove('dark');
    } else {
      root.removeAttribute('data-theme');
      root.classList.add('dark');
    }
  }, [theme]);

  // --- Onboarding: open the wizard on first visit (owner instance only) ------
  // Gated on a module-level one-shot latch (see `wizardAutoOpenAttempted`) so the
  // auto-open fires at most once per page session and does NOT re-pop on every
  // `?v=` variation switch in the compare gallery.
  useEffect(() => {
    if (!isOwner || hasSeenWizard || wizardAutoOpenAttempted) return undefined;
    wizardAutoOpenAttempted = true;
    const timer = setTimeout(() => openWizard(), 500);
    return () => clearTimeout(timer);
  }, [isOwner, hasSeenWizard, openWizard]);

  // --- Keyboard shortcuts: wire navigation like App.tsx does -----------------
  // useKeyboardShortcuts always registers one window keydown listener; it must be
  // called unconditionally (rules of hooks), so we always wire full navigation.
  // The shortcuts array is also fed to the KeyboardShortcutsPanel for display.
  const mainSection: 'workflow' | 'exploration' | 'dashboard' | 'featureSelection' | 'recipes' = isDashboardSection
    ? 'dashboard'
    : activeSectionId === 'exploration'
      ? 'exploration'
      : activeSectionId === 'featureSelection'
        ? 'featureSelection'
        : activeSectionId === 'recipes'
          ? 'recipes'
        : 'workflow';

  const { shortcuts } = useKeyboardShortcuts({
    onNavigate: setMainSection,
    onTabChange:
      mainSection === 'workflow'
        ? (tabId: string) => setWorkflowTab(tabId as 'data' | 'build')
        : mainSection === 'dashboard'
          ? (tabId: string) => setDashboardTab(tabId as DashboardTab)
          : () => {},
    mainSection,
  });

  // --- Close the history popover on outside click / Escape -------------------
  useEffect(() => {
    if (!historyOpen) return undefined;
    const onPointer = (event: PointerEvent) => {
      if (historyWrapRef.current && !historyWrapRef.current.contains(event.target as Node)) {
        setHistoryOpen(false);
      }
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setHistoryOpen(false);
    };
    // H-P1-7: pointerdown, not mousedown (iOS does not synthesise mouse events for
    // taps on non-clickable elements).
    document.addEventListener('pointerdown', onPointer);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onPointer);
      document.removeEventListener('keydown', onKey);
    };
  }, [historyOpen]);

  // --- Import results (JSON export or save_result_bundle CSVs) ---------------
  const handleImportResults = (): void => {
    openResultImportPicker({
      importResultFromJSON,
      sanitizeJson: sanitizeResultJson,
      onSuccess: (result) => {
        toast.success(
          'Results imported',
          `Loaded ${result.modelStats.length} model(s) from "${result.name}"`,
        );
        setMainSection('dashboard');
        setDashboardTab('comparison');
      },
      onError: (title, detail) => {
        toast.error(title, detail);
      },
    });
  };

  // --- Clear all runs (guarded) ----------------------------------------------
  const handleClearAllRuns = (): void => {
    const resultCount = results.length;
    const historyCount = workflowHistory.length;
    clearResults();
    clearWorkflowHistory();
    setClearConfirmOpen(false);
    setHistoryOpen(false);
    toast.success(`Cleared ${resultCount} results and ${historyCount} history entries`);
  };

  const barClass = compact ? `${styles.bar} ${styles.barCompact}` : styles.bar;
  const buttonBase = compact ? `${styles.button} ${styles.buttonCompact}` : styles.button;
  const labelClass = compact ? styles.labelCompact : styles.label;

  return (
    <>
      <div className={barClass} role="toolbar" aria-label="Orbital command bar">
        {/* Live status readout — full bar only */}
        {!compact && (
          <div className={styles.status} aria-label="Run status">
            <span className={styles.statusItem}>
              <span
                className={
                  telemetry.runState === 'running' ? styles.runPipActive : styles.runPip
                }
                aria-hidden="true"
              />
              <span className={styles.statusLabel}>Runs</span>
              <span className={styles.statusValue}>{telemetry.runCount}</span>
            </span>
            <span className={styles.statusItem}>
              <span className={styles.statusLabel}>Models</span>
              <span className={styles.statusValue}>{telemetry.modelCount}</span>
            </span>
            <span className={styles.statusItem}>
              <span className={styles.statusLabel}>Best RMSE</span>
              <span className={styles.statusValueAccent}>{formatRmse(telemetry.bestRmse)}</span>
            </span>
          </div>
        )}

        {/* Dashboard-only tools: filters · import · export */}
        {isDashboard && (
          <div className={styles.group}>
            <button
              type="button"
              className={filtersActive ? styles.buttonActive : buttonBase}
              onClick={() => setFilterDrawerOpen(true)}
              aria-haspopup="dialog"
              aria-expanded={filterDrawerOpen}
              aria-label={
                filtersActive && filterCount > 0
                  ? `Global filters, ${filterCount} active`
                  : 'Global filters'
              }
              title="Global filters"
            >
              <Filter className={styles.icon} aria-hidden="true" />
              <span className={labelClass}>Filters</span>
              {filtersActive && filterCount > 0 && (
                <span className={styles.badge} aria-hidden="true">
                  {filterCount}
                </span>
              )}
            </button>

            <button
              type="button"
              className={buttonBase}
              onClick={handleImportResults}
              title="Import results from JSON"
            >
              <Upload className={styles.icon} aria-hidden="true" />
              <span className={labelClass}>Import</span>
            </button>

            {/* ExportButton self-gates: it returns null when there is no active,
                server-backed result, and shows its own dropdown otherwise. */}
            <ExportButton />

            <span className={styles.divider} aria-hidden="true" />
          </div>
        )}

        {/* Run/workflow history popover */}
        <div className={styles.popoverWrap} ref={historyWrapRef}>
          <button
            type="button"
            className={historyOpen ? styles.buttonActive : buttonBase}
            onClick={() => setHistoryOpen((open) => !open)}
            aria-haspopup="dialog"
            aria-expanded={historyOpen}
            aria-label={
              workflowHistory.length > 0
                ? `Run history, ${workflowHistory.length} saved`
                : 'Run history'
            }
            title="Run history"
          >
            <History className={styles.icon} aria-hidden="true" />
            <span className={`${labelClass} ${styles.labelLandscape}`}>History</span>
            {workflowHistory.length > 0 && (
              <span className={styles.badge} aria-hidden="true">
                {workflowHistory.length}
              </span>
            )}
          </button>

          {historyOpen && (
            <div
              className={styles.popover}
              role="dialog"
              aria-label="Run history"
            >
              <div className={styles.popoverHead}>
                <span className={styles.popoverTitle}>Run history</span>
                <span className={styles.popoverMeta}>
                  {workflowHistory.length} saved
                </span>
                {/* H-P1-7: an iPad without a keyboard has no Escape. */}
                <button
                  type="button"
                  className={`${styles.popoverClose} shell-hit`}
                  onClick={() => setHistoryOpen(false)}
                >
                  Close
                </button>
              </div>
              <div className={styles.popoverScroll}>
                {workflowHistory.length === 0 ? (
                  <p className={styles.popoverEmpty}>
                    No saved runs yet. Configure and execute a workflow to populate history.
                  </p>
                ) : (
                  workflowHistory.map((entry) => (
                    <button
                      key={entry.id}
                      type="button"
                      className={styles.historyEntry}
                      onClick={() => {
                        setHistoryOpen(false);
                        setMainSection('dashboard');
                        setDashboardTab('comparison');
                      }}
                    >
                      <span className={styles.historyName}>
                        {entry.name || 'Untitled workflow'}
                      </span>
                      <span className={styles.historySub}>
                        <span>
                          {entry.numModels} model{entry.numModels !== 1 ? 's' : ''}
                        </span>
                        <span aria-hidden="true">·</span>
                        <span>
                          {entry.recipes.length} recipe{entry.recipes.length !== 1 ? 's' : ''}
                        </span>
                        {entry.bestMetric && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>
                              {entry.bestMetric.name} {entry.bestMetric.value.toPrecision(3)}
                            </span>
                          </>
                        )}
                      </span>
                    </button>
                  ))
                )}
              </div>
            </div>
          )}
        </div>

        {/* Clear-all (guarded) — only when there is something to clear */}
        {hasRunsToClear && (
          <button
            type="button"
            className={`${buttonBase} ${styles.buttonDanger}`}
            onClick={() => setClearConfirmOpen(true)}
            title="Clear all results and history"
          >
            <Trash2 className={styles.icon} aria-hidden="true" />
            <span className={labelClass}>Clear all</span>
          </button>
        )}

        <span className={styles.divider} aria-hidden="true" />

        {/* Global utility cluster: shortcuts · help · settings. The theme has one
            control, the Colour palette menu in the top bar. */}
        <div className={styles.group}>
          <button
            type="button"
            className={buttonBase}
            onClick={() => {
              // The KeyboardShortcutsPanel owns a global "?" toggle; dispatch it
              // so the icon button opens the same panel without re-implementing it.
              window.dispatchEvent(
                new KeyboardEvent('keydown', { key: '?', shiftKey: true, bubbles: true }),
              );
            }}
            title="Keyboard shortcuts ( ? )"
          >
            <Keyboard className={styles.icon} aria-hidden="true" />
            <span className={styles.labelCompact}>Keyboard shortcuts</span>
          </button>

          <button
            type="button"
            className={buttonBase}
            onClick={() => openWizard()}
            title="Getting started"
          >
            <HelpCircle className={styles.icon} aria-hidden="true" />
            <span className={styles.labelCompact}>Getting started</span>
          </button>

          <button
            type="button"
            className={configOpen ? styles.buttonActive : buttonBase}
            onClick={() => setConfigOpen(true)}
            aria-haspopup="dialog"
            aria-expanded={configOpen}
            title="Configuration manager"
          >
            <Settings2 className={styles.icon} aria-hidden="true" />
            <span className={`${styles.labelCompact} ${styles.labelLandscape}`}>Settings</span>
          </button>
        </div>
      </div>

      {/* --- Mounted surfaces this bar controls ------------------------------ */}

      {/* Toasts are truly global; only the owner instance renders the container
          so a comparison view does not stack duplicates. The `toast` API still
          works from any instance (it writes to the shared store). */}
      {isOwner && (
        <>
          <ToastContainer position="top-right" />
          <GettingStartedWizard />
        </>
      )}

      {/* Keyboard shortcuts panel (self-toggled via "?"; shortcuts wired above). */}
      <KeyboardShortcutsPanel shortcuts={shortcuts} />

      {/* Configuration import/export/templates manager. */}
      <ConfigurationPanel isOpen={configOpen} onClose={() => setConfigOpen(false)} />

      {/* Global filter drawer (self-no-ops when there is no active result). */}
      <GlobalFilterDrawer
        isOpen={filterDrawerOpen}
        onClose={() => setFilterDrawerOpen(false)}
      />

      {/* Clear-all confirmation. */}
      <Modal
        isOpen={clearConfirmOpen}
        onClose={() => setClearConfirmOpen(false)}
        title="Clear all runs"
        size="sm"
        footer={
          <>
            <Button variant="outline" size="sm" onClick={() => setClearConfirmOpen(false)}>
              Cancel
            </Button>
            <Button variant="danger" size="sm" onClick={handleClearAllRuns}>
              Clear all
            </Button>
          </>
        }
      >
        <p className="text-[length:var(--text-sm)] text-[var(--on-surface-muted)]">
          Clear all results? This cannot be undone.
        </p>
        <p className="mt-2 text-[length:var(--text-xs)] text-[var(--muted)]">
          {results.length} result{results.length !== 1 ? 's' : ''} and{' '}
          {workflowHistory.length} history entr
          {workflowHistory.length !== 1 ? 'ies' : 'y'} will be removed.
        </p>
      </Modal>
    </>
  );
}
