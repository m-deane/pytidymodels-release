import { useEffect, lazy, Suspense, useState, useRef, type UIEvent } from 'react';

import { clsx } from 'clsx';
import { AnimatePresence, MotionConfig, motion } from 'framer-motion';
import {
  Trash2,
  Upload,
  X,
} from 'lucide-react';

import { Header } from './components/layout/Header';
import { Sidebar } from './components/layout/Sidebar';
import { ToastContainer } from './components/ui/Toast';
import { toast } from './components/ui/toastStore';
import { GettingStartedWizard } from './components/ui/GettingStartedWizard';
import { KeyboardShortcutsPanel } from './components/ui/KeyboardShortcutsPanel';
import { CommandPalette } from './components/ui/CommandPalette';
import { ConfigurationPanel, ConfigurationButton } from './components/ui/ConfigurationPanel';
import { Button } from './components/ui/Button';
import { Modal } from './components/ui/Modal';
import { ErrorBoundary, SectionErrorBoundary } from './components/ErrorBoundary';
import { GlobalFilterToggle, GlobalFilterDrawer } from './components/dashboard/GlobalFilterBar';
import { ExportButton } from './components/dashboard/ExportButton';
import { useThemeStore } from './store/themeStore';
import { useOrbitalTheme } from './preview-orbital/theme/useOrbitalTheme';
import { useOnboardingStore } from './store/onboardingStore';
import { RunLabel } from './components/common/RunLabel';
import { useNavigationStore, type DashboardTab } from './store/navigationStore';
import { useKeyboardShortcuts } from './hooks/useKeyboardShortcuts';
import { useResultsStore } from './store/resultsStore';
import { useWorkflowStore } from './store/workflowStore';
import { sanitizeResultJson } from './utils/importSanitize';
import { openResultImportPicker } from './utils/resultBundleImport';
import { useRouteSync } from './navigation/useRouteSync';
import { locationToBreadcrumb } from './navigation/routes';
import { useUnknownAddressNotice } from './navigation/useUnknownAddressNotice';
import { useDocumentTitle } from './navigation/useDocumentTitle';
import { useDialogA11y } from './hooks/useDialogA11y';
import { useAppPalette } from './hooks/useAppPalette';
import { usePageTransition, SmoothScrollProvider, CalibrationSweep, PlateEyebrow, useEdgeDrawer } from './motion';
import { ContourBackdrop } from './components/ContourBackdrop';
import { SectionSkeleton } from './components/common/SectionSkeleton';
import { sectionSkeletonLabel, sectionSkeletonVariant } from './sectionSkeleton';


// Workflow Builder components - lazy loaded
const DataUploadSection = lazy(() => import('./features/workflow/DataUploadSection').then(m => ({ default: m.DataUploadSection })));
const UnifiedWorkflowBuilder = lazy(() => import('./features/workflow/UnifiedWorkflowBuilder').then(m => ({ default: m.UnifiedWorkflowBuilder })));

// Dashboard components - lazy loaded for code splitting
const ModelDetailsTab = lazy(() => import('./features/dashboard/ModelDetailsTab').then(m => ({ default: m.ModelDetailsTab })));
const ModelComparisonTab = lazy(() => import('./features/dashboard/ModelComparisonTabNew').then(m => ({ default: m.ModelComparisonTab })));
const DataExplorationTab = lazy(() => import('./features/dashboard/DataExplorationTab').then(m => ({ default: m.DataExplorationTab })));
const BacktestTab = lazy(() => import('./features/backtest/BacktestTab').then(m => ({ default: m.BacktestTab })));
const ExplainTab = lazy(() => import('./features/explain/ExplainTab').then(m => ({ default: m.ExplainTab })));
const SignalsTab = lazy(() => import('./features/dashboard/SignalsTab').then(m => ({ default: m.SignalsTab })));
const FeatureSelectionPage = lazy(() => import('./features/featureSelection/FeatureSelectionPage'));
const RecipesPage = lazy(() => import('./features/recipes/RecipesPage'));
const WhatIfTab = lazy(() => import('./features/dashboard/WhatIfTab').then(m => ({ default: m.WhatIfTab })));
const OptimiseTab = lazy(() => import('./features/dashboard/OptimiseTab').then(m => ({ default: m.OptimiseTab })));
const ExperimentsTab = lazy(() => import('./features/experiments/ExperimentsTab').then(m => ({ default: m.ExperimentsTab })));
const ReportsTab = lazy(() => import('./features/dashboard/ReportsTab').then(m => ({ default: m.ReportsTab })));
const ReconcileTab = lazy(() => import('./features/dashboard/ReconcileTab').then(m => ({ default: m.ReconcileTab })));

const TuningExplorer = lazy(() => import('./features/tuning/components/TuningExplorer').then(m => ({ default: m.TuningExplorer })));
const ForecastTab = lazy(() => import('./features/dashboard/ForecastTab').then(m => ({ default: m.ForecastTab })));

const SIDEBAR_COLLAPSED_KEY = 'classic-sidebar-collapsed';

function App() {
  const { theme } = useThemeStore();
  const palette = useOrbitalTheme((s) => s.theme);
  const presetId = useThemeStore((s) => s.presetId);
  const presetLocked = useThemeStore((s) => s.presetLocked);
  const { hasSeenWizard, openWizard } = useOnboardingStore();
  const {
    mainSection,
    workflowTab,
    dashboardTab,
    setMainSection,
    setWorkflowTab,
    setDashboardTab,
  } = useNavigationStore();

  // Keep the navigation store and the browser URL in sync (deep links / breadcrumb).
  useRouteSync();

  // Apply the shared colour palette (the 7 themes) to the classic app, keeping
  // light/dark (isDark → plotly) in sync with the palette's lightness.
  useAppPalette();

  // Results and workflow stores
  const { results, clearResults, hydrateFromHistory, hydrated, restoredJobCount, importResultFromJSON } = useResultsStore();
  const { workflowHistory, clearWorkflowHistory } = useWorkflowStore();

  // Hydration banner state
  const [showHydrationBanner, setShowHydrationBanner] = useState(false);

  // Sidebar UI state
  // H-P1-46: the collapsed rail survives a Classic <-> Hub page switch.
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === '1';
    } catch {
      return false;
    }
  });
  const toggleSidebarCollapsed = () => {
    setSidebarCollapsed((v) => {
      const next = !v;
      try {
        localStorage.setItem(SIDEBAR_COLLAPSED_KEY, next ? '1' : '0');
      } catch {
        /* storage unavailable: the choice just does not persist */
      }
      return next;
    });
  };
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [headerScrolled, setHeaderScrolled] = useState(false);

  // Local state for config panel
  const [configPanelOpen, setConfigPanelOpen] = useState(false);

  // Local state for filter drawer
  const [filterDrawerOpen, setFilterDrawerOpen] = useState(false);

  // Local state for clear confirmation dialog
  const [showClearConfirm, setShowClearConfirm] = useState(false);
  const [resultsMenuOpen, setResultsMenuOpen] = useState(false);
  const resultsMenuRef = useRef<HTMLDivElement>(null);

  const crumb = locationToBreadcrumb({ mainSection, workflowTab, dashboardTab });
  const pageTitle = crumb.tab ?? crumb.section;
  // The browser tab, history list and bookmarks name the page being shown.
  useDocumentTitle(pageTitle);

  // A mistyped or stale link still opens a page; a notice says so.
  useUnknownAddressNotice();
  const pageTransition = usePageTransition();
  const mainRef = useRef<HTMLElement>(null);

  // Clear all runs handler
  const handleClearAllRuns = () => {
    const resultCount = results.length;
    const historyCount = workflowHistory.length;

    clearResults();
    clearWorkflowHistory();
    setShowClearConfirm(false);

    toast.success(`Cleared ${resultCount} results and ${historyCount} history entries`);
  };

  const hasRunsToClear = results.length > 0 || workflowHistory.length > 0;

  // Import results handler — JSON export or save_result_bundle CSVs (R-L05)
  const handleImportResults = () => {
    setResultsMenuOpen(false);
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

  useEffect(() => {
    if (!resultsMenuOpen) return;
    const onPointer = (event: PointerEvent) => {
      if (!resultsMenuRef.current?.contains(event.target as Node)) {
        setResultsMenuOpen(false);
      }
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setResultsMenuOpen(false);
    };
    document.addEventListener('pointerdown', onPointer);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onPointer);
      document.removeEventListener('keydown', onKey);
    };
  }, [resultsMenuOpen]);

  // Apply theme on mount and changes.
  // Dark = data-theme ABSENT (per concept §2 / index.css :root = dark);
  // Light = data-theme="light". Never set data-theme="dark" — the CSS has no
  // [data-theme='dark'] block, and setting it conflicts with themeStore.applyTheme
  // which explicitly removes the attribute for dark mode.
  useEffect(() => {
    if (theme === 'light') {
      document.documentElement.setAttribute('data-theme', 'light');
      document.documentElement.classList.remove('dark');
    } else {
      document.documentElement.removeAttribute('data-theme');
      document.documentElement.classList.add('dark');
    }
    // H-P2-17: the browser chrome follows the active palette's page background
    // (seven palettes), not just light/dark. useAppPalette applies the palette
    // to <html> in an earlier effect of this component, so --background is
    // already resolved here. The old two-colour value is the fallback.
    const fallback = theme === 'light' ? '#f8fafc' : '#0f172a';
    const resolved = getComputedStyle(document.documentElement).getPropertyValue('--background').trim();
    const chrome = resolved !== '' ? resolved : fallback;
    document.querySelectorAll('meta[name="theme-color"]').forEach((el) => {
      el.setAttribute('content', chrome);
    });
  }, [theme, palette, presetId, presetLocked]);

  // Hydrate results from workflow history on mount (Task 1: ENH-B6)
  useEffect(() => {
    if (!hydrated && results.length === 0) {
      hydrateFromHistory();
    }
  }, [hydrated, results.length, hydrateFromHistory]);

  // Show hydration banner when results are restored. The show + auto-hide both
  // run in deferred timers so the effect never sets state synchronously in its
  // body (avoids cascading renders).
  useEffect(() => {
    if (hydrated && restoredJobCount > 0) {
      const showTimer = setTimeout(() => setShowHydrationBanner(true), 0);
      const hideTimer = setTimeout(() => setShowHydrationBanner(false), 5000);
      return () => {
        clearTimeout(showTimer);
        clearTimeout(hideTimer);
      };
    }
  }, [hydrated, restoredJobCount]);

  // Show getting started wizard on first visit
  useEffect(() => {
    if (!hasSeenWizard) {
      // Small delay to let the app render first
      const timer = setTimeout(() => {
        openWizard();
      }, 500);
      return () => clearTimeout(timer);
    }
  }, [hasSeenWizard, openWizard]);

  // Mobile drawer: Escape-to-close + focus trap + focus restore (roadmap
  // Phase 4 #20). The dialog ref is attached to the drawer panel below.
  const { dialogRef: drawerDialogRef } = useDialogA11y<HTMLDivElement>({
    isOpen: drawerOpen,
    onClose: () => setDrawerOpen(false),
  });
  const navDrawer = useEdgeDrawer({
    open: drawerOpen,
    onOpenChange: setDrawerOpen,
    edge: 'left',
  });
  const onMainScroll = (event: UIEvent<HTMLElement>) => {
    const next = event.currentTarget.scrollTop > 8;
    setHeaderScrolled((prev) => (prev === next ? prev : next));
  };

  // Keyboard shortcuts
  const { shortcuts } = useKeyboardShortcuts({
    onNavigate: setMainSection,
    onTabChange: mainSection === 'workflow'
      ? (tabId: string) => setWorkflowTab(tabId as 'data' | 'build')
      : mainSection === 'dashboard'
      ? (tabId: string) => setDashboardTab(tabId as DashboardTab)
      : () => {},  // exploration has no sub-tabs
    mainSection,
  });

  const renderWorkflowContent = () => {
    switch (workflowTab) {
      case 'data':
        return (
          <SectionErrorBoundary>
            <DataUploadSection />
          </SectionErrorBoundary>
        );
      case 'build':
        return (
          <SectionErrorBoundary>
            <UnifiedWorkflowBuilder />
          </SectionErrorBoundary>
        );
      default:
        return null;
    }
  };

  const renderExplorationContent = () => {
    return (
      <SectionErrorBoundary>
        <DataExplorationTab />
      </SectionErrorBoundary>
    );
  };

  const renderFeatureSelectionContent = () => {
    return (
      <SectionErrorBoundary>
        <FeatureSelectionPage />
      </SectionErrorBoundary>
    );
  };

  const renderRecipesContent = () => {
    return (
      <SectionErrorBoundary>
        <RecipesPage />
      </SectionErrorBoundary>
    );
  };

  const renderDashboardContent = () => {
    switch (dashboardTab) {
      case 'details':
        return (
          <SectionErrorBoundary>
            <ModelDetailsTab />
          </SectionErrorBoundary>
        );
      case 'comparison':
        return (
          <SectionErrorBoundary>
            <ModelComparisonTab />
          </SectionErrorBoundary>
        );
      case 'backtest':
        return (
          <SectionErrorBoundary>
            <BacktestTab />
          </SectionErrorBoundary>
        );
      case 'explain':
        return (
          <SectionErrorBoundary>
            <ExplainTab />
          </SectionErrorBoundary>
        );
      case 'tuning':
        return (
          <SectionErrorBoundary>
            <TuningExplorer />
          </SectionErrorBoundary>
        );
      case 'forecast':
        return (
          <SectionErrorBoundary>
            <ForecastTab />
          </SectionErrorBoundary>
        );
      case 'whatif':
        return (
          <SectionErrorBoundary>
            <WhatIfTab />
          </SectionErrorBoundary>
        );
      case 'optimise':
        return (
          <SectionErrorBoundary>
            <OptimiseTab />
          </SectionErrorBoundary>
        );
      case 'reconcile':
        return (
          <SectionErrorBoundary>
            <ReconcileTab />
          </SectionErrorBoundary>
        );
      case 'reports':
        return (
          <SectionErrorBoundary>
            <ReportsTab />
          </SectionErrorBoundary>
        );
      case 'signals':
        return (
          <SectionErrorBoundary>
            <SignalsTab />
          </SectionErrorBoundary>
        );
      case 'experiments':
        return (
          <SectionErrorBoundary>
            <ExperimentsTab />
          </SectionErrorBoundary>
        );
      default:
        return null;
    }
  };

  const contentKey = mainSection === 'workflow'
    ? workflowTab
    : mainSection === 'exploration'
    ? 'exploration'
    : mainSection === 'featureSelection'
    ? 'featureSelection'
    : mainSection === 'recipes'
    ? 'recipes'
    : dashboardTab;

  return (
    <ErrorBoundary level="app">
      {/* App-level reduced-motion: framer-motion animates via JS (WAAPI/rAF),
          which the CSS prefers-reduced-motion rule cannot reliably cancel.
          MotionConfig reducedMotion="user" makes every motion.* component in the
          tree honour the user's OS preference (roadmap Phase 4 #2, doc 04 §3.1). */}
      {/* Backdrop — fixed z-0 behind the shell. Contour-line topographic field
          (static SVG, zero WebGL), chosen 2026-06-14 to replace the R3F 3D scene.
          Shell div below is transparent + z-10 so the backdrop shows through
          page gaps while data surfaces keep their own opaque/glass tokens. */}
      <ContourBackdrop />
      <MotionConfig reducedMotion="user">
      <div className="classic-shell relative z-10 flex h-full min-h-0 flex-1 flex-col text-[var(--on-surface)]">
        {/* Skip to main content link for keyboard users */}
        <a href="#main-content" className="skip-link">
          Skip to main content
        </a>

        {/* Live region for screen reader announcements */}
        <div
          role="status"
          aria-live="polite"
          aria-atomic="true"
          className="live-region"
          id="live-announcements"
        />

        {/* Shell body: full-height rail beside the content scrollport.
            The header is sticky inside that scrollport so page content
            travels under the glass. */}
        <div className="flex min-h-0 flex-1">
          {/* Persistent sidebar (icon-rail @>=768, full @>=1024) */}
          <div className="hidden md:flex flex-shrink-0">
            <Sidebar
              collapsed={sidebarCollapsed}
              onToggleCollapsed={toggleSidebarCollapsed}
            />
          </div>

          {/* Mobile drawer (<768px). Drag the sheet; a scrim tap still dismisses. */}
          {navDrawer.present && (
            <>
              <motion.div
                className="fixed inset-0 z-[var(--z-drawer)] bg-[var(--scrim-drawer)] md:hidden"
                style={{ opacity: navDrawer.scrimOpacity }}
                onClick={() => setDrawerOpen(false)}
                aria-hidden="true"
              />
              <motion.div
                ref={(node) => {
                  drawerDialogRef.current = node;
                  navDrawer.bindSheet(node);
                }}
                id="mobile-nav-drawer"
                className="fixed inset-y-0 left-0 z-[var(--z-drawer)] w-[var(--chrome-drawer)] touch-pan-y focus:outline-none md:hidden pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)]"
                style={navDrawer.reducedMotion ? undefined : { x: navDrawer.x }}
                {...navDrawer.pointerHandlers}
                role="dialog"
                aria-modal="true"
                aria-label="Navigation"
                tabIndex={-1}
              >
                <div className="relative h-full">
                  <button
                    type="button"
                    onClick={() => setDrawerOpen(false)}
                    className="shell-hit absolute right-2 top-2 z-10 inline-flex items-center justify-center rounded-[var(--radius-md)] p-2 text-[var(--on-surface-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                    aria-label="Close navigation menu"
                  >
                    <X className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" />
                  </button>
                  <Sidebar
                    collapsed={false}
                    onToggleCollapsed={() => {}}
                    drawer
                    onNavigated={() => setDrawerOpen(false)}
                  />
                </div>
              </motion.div>
            </>
          )}

          {/* Main content — the scrollport. Header sticks to its top edge. */}
          <main
            ref={mainRef}
            id="main-content"
            data-scroll-root
            className="scroll-region min-w-0 flex-1 overflow-y-auto"
            tabIndex={-1}
            role="main"
            aria-label="Main content"
            onScroll={onMainScroll}
          >
            <Header
              onOpenMenu={() => setDrawerOpen(true)}
              menuOpen={drawerOpen}
              menuControlsId="mobile-nav-drawer"
              scrolled={headerScrolled}
            />
            <SmoothScrollProvider target={mainRef}>
            {/* F-12: top padding varies by route. The Build & Execute route's
                sticky stepper sits immediately under the title, so its top band
                is pulled tighter (--space-4) than other routes (--space-5) to
                close the near-empty contour gap. */}
            <div
              className={clsx(
                'mx-auto w-full max-w-screen-2xl px-[var(--space-4)] pb-[var(--space-5)]',
                mainSection === 'workflow' && workflowTab === 'build'
                  ? 'pt-[var(--space-4)]'
                  : 'pt-[var(--space-5)]',
              )}
            >
              {/* Page header: title + global actions.
                  F-12 (review 2026-06-14): the bottom margin is tightened
                  (--space-3) and the h1 max reduced from 2.75rem to ~2rem so the
                  title band no longer opens a near-empty contour gap above the
                  first sticky stepper on Build & Execute. */}
              <div className="mb-[var(--space-3)] flex flex-wrap items-center justify-between gap-[var(--space-3)]">
                <div className="min-w-0">
                  {/* Neutral section kicker (F-11) — aria-hidden orientation;
                      the h1 below keeps its id/aria wiring untouched. */}
                  <PlateEyebrow contentKey={contentKey} />
                  <h1
                    id="page-title"
                    className="text-balance font-semibold text-[var(--on-surface)]"
                  >
                    {pageTitle}
                  </h1>
                </div>
                <div className="shell-toolbar flex items-center gap-[var(--space-2)]">
                  {mainSection === 'dashboard' && (
                    <GlobalFilterToggle onClick={() => setFilterDrawerOpen(true)} />
                  )}
                  {mainSection === 'dashboard' && (
                    <div className="results-actions relative" ref={resultsMenuRef}>
                      <button
                        type="button"
                        className="results-menu-trigger shell-hit items-center gap-2 rounded-[var(--radius-control)] border border-[var(--border)] bg-[var(--surface-2)] px-3 text-sm font-medium text-[var(--on-surface)]"
                        aria-expanded={resultsMenuOpen}
                        aria-controls="results-menu"
                        onClick={() => setResultsMenuOpen((open) => !open)}
                      >
                        Results
                      </button>
                      <div
                        id="results-menu"
                        role="group"
                        aria-label="Results"
                        data-open={resultsMenuOpen ? 'true' : 'false'}
                        className="results-cluster"
                        onClick={(event) => {
                          // H-P2-22: choosing an item inside the Export dropdown
                          // closes the portrait Results menu behind it.
                          const panel = (event.target as HTMLElement)
                            .closest('button')
                            ?.closest('div.absolute');
                          if (panel && panel !== event.currentTarget && event.currentTarget.contains(panel)) {
                            setResultsMenuOpen(false);
                          }
                        }}
                      >
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={handleImportResults}
                          title="Import results from JSON file"
                        >
                          <Upload className="mr-1 h-4 w-4" />
                          Import
                        </Button>
                        <ExportButton />
                        {hasRunsToClear && (
                          <Button
                            variant="danger"
                            size="sm"
                            onClick={() => {
                              setResultsMenuOpen(false);
                              setShowClearConfirm(true);
                            }}
                            title="Clear all workflow results and history"
                          >
                            <Trash2 className="mr-2 h-4 w-4" />
                            Clear All Runs ({results.length})
                          </Button>
                        )}
                      </div>
                    </div>
                  )}
                  {mainSection === 'workflow' && (
                    <ConfigurationButton onClick={() => setConfigPanelOpen(true)} />
                  )}
                </div>
              </div>

              {/* Hydration Banner */}
              {showHydrationBanner && (mainSection === 'dashboard' || mainSection === 'exploration') && (
                <div
                  className="mb-[var(--space-4)] flex items-center justify-between rounded-[var(--radius-card)] border border-[var(--border)] bg-[var(--surface)] px-[var(--space-4)] py-2.5"
                >
                  <span className="text-[length:var(--text-sm)] text-[var(--warning-text)]">
                    Restored results from {restoredJobCount} previous session{restoredJobCount !== 1 ? 's' : ''}.
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowHydrationBanner(false)}
                    className="shell-hit ml-4 text-[length:var(--text-sm)] font-medium text-[var(--on-surface)] hover:opacity-80"
                  >
                    Dismiss
                  </button>
                </div>
              )}

              {/* Which run the results below come from: the same label on every results tab. */}
              {mainSection === 'dashboard' && dashboardTab !== 'experiments' && (
                <RunLabel className="mb-[var(--space-4)]" />
              )}

              {/* Content Area */}
              <Suspense fallback={
                <SectionSkeleton
                  variant={sectionSkeletonVariant(mainSection, workflowTab, dashboardTab)}
                  label={sectionSkeletonLabel(mainSection, workflowTab, dashboardTab)}
                />
              }>
                {/* H-P1-44: one <main> scrollport serves every route, so a route
                    change would otherwise open the new tab mid-page. The reset
                    runs when the outgoing page has left; the same route keeps
                    its position because no exit happens. */}
                <AnimatePresence
                  mode="wait"
                  onExitComplete={() => {
                    if (mainRef.current) mainRef.current.scrollTop = 0;
                  }}
                >
                  <motion.div
                    key={contentKey}
                    role="tabpanel"
                    id="main-tabpanel"
                    aria-labelledby="page-title"
                    tabIndex={0}
                    className="relative"
                    initial={pageTransition.initial}
                    animate={pageTransition.animate}
                    exit={pageTransition.exit}
                    transition={pageTransition.transition}
                  >
                    {/* Calibration sweep (VERNIER §5 #1) — framer-owned scan line
                        inside the framer tabpanel; pure aria-hidden decoration. */}
                    <CalibrationSweep contentKey={contentKey} />
                    {mainSection === 'workflow'
                      ? renderWorkflowContent()
                      : mainSection === 'exploration'
                      ? renderExplorationContent()
                      : mainSection === 'featureSelection'
                      ? renderFeatureSelectionContent()
                      : mainSection === 'recipes'
                      ? renderRecipesContent()
                      : renderDashboardContent()}
                  </motion.div>
                </AnimatePresence>
              </Suspense>
            </div>
            </SmoothScrollProvider>
          </main>
        </div>

        {/* Global Filter Drawer */}
        <GlobalFilterDrawer
          isOpen={filterDrawerOpen}
          onClose={() => setFilterDrawerOpen(false)}
        />

        {/* Toast Notifications */}
        <ToastContainer position="top-right" />

        {/* Getting Started Wizard */}
        <GettingStartedWizard />

        {/* Keyboard Shortcuts Panel */}
        <KeyboardShortcutsPanel shortcuts={shortcuts} />

        {/* Ctrl/Cmd+K command palette: opens on every classic page and lists every page. */}
        <CommandPalette />

        {/* Configuration Import/Export Panel */}
        <ConfigurationPanel
          isOpen={configPanelOpen}
          onClose={() => setConfigPanelOpen(false)}
        />

        {/* Clear All Runs Confirmation Modal */}
        <Modal
          isOpen={showClearConfirm}
          onClose={() => setShowClearConfirm(false)}
          title="Clear All Runs"
          size="sm"
          footer={
            <>
              <Button variant="outline" size="sm" onClick={() => setShowClearConfirm(false)}>
                Cancel
              </Button>
              <Button
                variant="danger"
                size="sm"
                onClick={handleClearAllRuns}
              >
                Clear All
              </Button>
            </>
          }
        >
          <p className="text-[length:var(--text-sm)] text-[var(--on-surface-muted)]">
            Clear all results? This cannot be undone.
          </p>
          <p className="mt-2 text-[length:var(--text-xs)] text-[var(--muted)]">
            {results.length} result{results.length !== 1 ? 's' : ''} and{' '}
            {workflowHistory.length} history entr{workflowHistory.length !== 1 ? 'ies' : 'y'} will be removed.
          </p>
        </Modal>
      </div>
      </MotionConfig>
    </ErrorBoundary>
  );
}

export default App;
