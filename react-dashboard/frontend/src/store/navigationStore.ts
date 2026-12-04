/**
 * Navigation Store
 * Global state for app navigation to enable cross-component navigation
 */

import { create } from 'zustand';

export type MainSection = 'workflow' | 'exploration' | 'dashboard' | 'featureSelection' | 'recipes';
export type WorkflowTab = 'data' | 'build';
/**
 * Builder section ids (the ids `features/workflow/builder/sections.tsx`
 * WORKFLOW_SECTIONS uses for `#section-<id>`).
 */
export type BuilderSectionId = 'data' | 'recipe' | 'model' | 'split' | 'tuning' | 'execute';

export type DashboardTab =
  | 'details'
  | 'comparison'
  | 'backtest'
  | 'explain'
  | 'tuning'
  | 'forecast'
  | 'whatif'
  | 'optimise'
  | 'reconcile'
  | 'reports'
  | 'signals'
  | 'experiments';

/** Canonical tab id sets per section (single source of truth for URL <-> store sync). */
export const WORKFLOW_TABS: readonly WorkflowTab[] = ['data', 'build'] as const;
export const DASHBOARD_TABS: readonly DashboardTab[] = [
  'details',
  'comparison',
  'backtest',
  'explain',
  'tuning',
  'forecast',
  'whatif',
  'optimise',
  'reconcile',
  'reports',
  'signals',
  'experiments',
] as const;

interface NavigationState {
  mainSection: MainSection;
  workflowTab: WorkflowTab;
  dashboardTab: DashboardTab;
  /** Model ID to focus on when navigating to details tab */
  focusModelId: string | null;
  /**
   * Screening → Formula Grid handoff. Set when the user sends a saved
   * variable shortlist from the Recipe Variable shortlist panel; consumed by
   * UnifiedWorkflowBuilder (opens the wizard at mode B) and
   * FormulaGridBuilder (hydrates slots from the shortlist).
   */
  pendingShortlistId: string | null;
  openFormulaGrid: boolean;
  /**
   * H-P0-1: Spatial Hub overview-vs-focus. `true` shows the overview. Lives
   * here (not in useHubMode local state) so ANY in-hub navigation, including
   * pipeline nodes, ResultsGlance rows and the command palette, leaves the
   * overview through `useOrbitalNav.setActiveSection`.
   */
  hubHome: boolean;
  /**
   * H-P1-16: hub pipeline to Builder handoff. The pipeline sets this before
   * navigating to Build; the builder consumes it on mount and scrolls to the
   * section. Producer side only lives in Slice A.
   */
  pendingBuilderSection: BuilderSectionId | null;
  /** H-P1-16: the section the builder currently shows, for the hub pipeline. */
  activeBuilderSection: BuilderSectionId | null;

  // Actions
  setMainSection: (section: MainSection) => void;
  setWorkflowTab: (tab: WorkflowTab) => void;
  setDashboardTab: (tab: DashboardTab) => void;
  clearFocusModelId: () => void;
  clearPendingShortlist: () => void;
  consumeOpenFormulaGrid: () => void;
  setHubHome: (home: boolean) => void;
  setPendingBuilderSection: (section: BuilderSectionId | null) => void;
  setActiveBuilderSection: (section: BuilderSectionId | null) => void;

  // Convenience navigation methods
  navigateToDashboard: (tab?: DashboardTab) => void;
  navigateToWorkflow: (tab?: WorkflowTab) => void;
  navigateToModelDetails: (modelId?: string) => void;
  navigateToModelComparison: () => void;
  navigateToDataExploration: () => void;
  navigateToWhatIf: () => void;
  navigateToReports: () => void;
  navigateToFormulaGridWithShortlist: (shortlistId: string) => void;
}

export const useNavigationStore = create<NavigationState>((set) => ({
  mainSection: 'workflow',
  workflowTab: 'data',
  dashboardTab: 'details',
  focusModelId: null,
  pendingShortlistId: null,
  openFormulaGrid: false,
  hubHome: true,
  pendingBuilderSection: null,
  activeBuilderSection: null,

  setMainSection: (section) => set({ mainSection: section }),
  setWorkflowTab: (tab) => set({ workflowTab: tab }),
  setDashboardTab: (tab) => set({ dashboardTab: tab }),
  clearFocusModelId: () => set({ focusModelId: null }),
  clearPendingShortlist: () => set({ pendingShortlistId: null }),
  consumeOpenFormulaGrid: () => set({ openFormulaGrid: false }),
  setHubHome: (home) => set({ hubHome: home }),
  setPendingBuilderSection: (section) => set({ pendingBuilderSection: section }),
  setActiveBuilderSection: (section) => set({ activeBuilderSection: section }),

  navigateToDashboard: (tab = 'details') => set({
    mainSection: 'dashboard',
    dashboardTab: tab
  }),

  navigateToWorkflow: (tab = 'data') => set({
    mainSection: 'workflow',
    workflowTab: tab
  }),

  navigateToModelDetails: (modelId) => set({
    mainSection: 'dashboard',
    dashboardTab: 'details',
    focusModelId: modelId ?? null,
  }),

  navigateToModelComparison: () => set({
    mainSection: 'dashboard',
    dashboardTab: 'comparison'
  }),

  navigateToDataExploration: () => set({
    mainSection: 'exploration',
  }),

  navigateToWhatIf: () => set({
    mainSection: 'dashboard',
    dashboardTab: 'whatif'
  }),

  navigateToReports: () => set({
    mainSection: 'dashboard',
    dashboardTab: 'reports'
  }),

  navigateToFormulaGridWithShortlist: (shortlistId) => set({
    mainSection: 'workflow',
    workflowTab: 'build',
    pendingShortlistId: shortlistId,
    openFormulaGrid: true,
  }),
}));
