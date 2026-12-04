/**
 * URL <-> navigation-store mapping (UI redesign Phase 1b).
 *
 * The `navigationStore` remains the single source of truth for navigation state
 * (so every existing `navigateTo*`/`setMainSection` consumer keeps working). This
 * module is the pure, testable bridge between that state and the browser URL, so
 * a Section -> Tab location can be deep-linked, bookmarked, and shown in a
 * breadcrumb (roadmap 01 F9 / Phase 1b).
 *
 * URL scheme:
 *   /workflow/data            /workflow/build
 *   /exploration
 *   /feature-selection
 *   /recipes
 *   /dashboard/details        /dashboard/comparison ... /dashboard/reports
 *   /dashboard/backtest       /dashboard/explain       /dashboard/optimise
 *   /dashboard/experiments
 */

import {
  WORKFLOW_TABS,
  DASHBOARD_TABS,
  type MainSection,
  type WorkflowTab,
  type DashboardTab,
} from '../store/navigationStore';
import { PAGE_LABELS, SECTION_GROUP_LABELS } from './pageLabels';

export interface NavLocation {
  mainSection: MainSection;
  workflowTab: WorkflowTab;
  dashboardTab: DashboardTab;
}

const DEFAULT_WORKFLOW_TAB: WorkflowTab = 'data';
const DEFAULT_DASHBOARD_TAB: DashboardTab = 'details';

function isWorkflowTab(value: string): value is WorkflowTab {
  return (WORKFLOW_TABS as readonly string[]).includes(value);
}

function isDashboardTab(value: string): value is DashboardTab {
  return (DASHBOARD_TABS as readonly string[]).includes(value);
}

/**
 * Dashboard tabs that were merged into another tab. An old link keeps working
 * and lands on the tab that now carries the content (the Leaderboard is part
 * of Model Comparison).
 */
const LEGACY_DASHBOARD_TABS: Readonly<Record<string, DashboardTab>> = {
  leaderboard: 'comparison',
  // American spelling of the Optimise tab (the API route is /api/optimize).
  optimize: 'optimise',
};

/**
 * Panels that used to sit inside another tab and now have a tab of their own.
 * Keyed by `<old tab>/<panel>`: a link that named the panel under its old home
 * lands on the new tab (Backtest was a sub-tab of Model Comparison; SHAP,
 * Relationships and the Story were views of Model Details; Optimise was a
 * panel of What-If).
 */
const PROMOTED_PANELS: Readonly<Record<string, DashboardTab>> = {
  'comparison/backtest': 'backtest',
  'details/shap': 'explain',
  'details/relationships': 'explain',
  'details/story': 'explain',
  'whatif/optimise': 'optimise',
  'whatif/optimize': 'optimise',
};

/**
 * Build the canonical URL path for a navigation state. The relevant per-section
 * tab is always reflected so a back/forward navigation restores the deep tab.
 */
export function locationToPath(loc: NavLocation): string {
  switch (loc.mainSection) {
    case 'workflow':
      return `/workflow/${loc.workflowTab}`;
    case 'exploration':
      return '/exploration';
    case 'featureSelection':
      return '/feature-selection';
    case 'recipes':
      return '/recipes';
    case 'dashboard':
      return `/dashboard/${loc.dashboardTab}`;
    default:
      return '/workflow/data';
  }
}

/**
 * Parse a URL pathname into a partial navigation state. Unknown / malformed
 * paths fall back to the workflow Data landing (never throws). Only the fields
 * the path actually encodes are returned so callers can preserve the rest of
 * the store state (e.g. the last dashboard tab while on the workflow section).
 */
export function pathToLocation(pathname: string): Partial<NavLocation> {
  const segments = pathname.split('/').filter(Boolean);
  const [section, tab, panel] = segments;

  if (section === 'dashboard') {
    const promoted = tab && panel ? `${tab}/${panel.toLowerCase()}` : '';
    if (promoted && Object.prototype.hasOwnProperty.call(PROMOTED_PANELS, promoted)) {
      return { mainSection: 'dashboard', dashboardTab: PROMOTED_PANELS[promoted] };
    }
    if (tab && isDashboardTab(tab)) {
      return { mainSection: 'dashboard', dashboardTab: tab };
    }
    if (tab && Object.prototype.hasOwnProperty.call(LEGACY_DASHBOARD_TABS, tab)) {
      return { mainSection: 'dashboard', dashboardTab: LEGACY_DASHBOARD_TABS[tab] };
    }
    return { mainSection: 'dashboard', dashboardTab: DEFAULT_DASHBOARD_TAB };
  }

  if (section === 'exploration') {
    return { mainSection: 'exploration' };
  }
  if (section === 'feature-selection') {
    return { mainSection: 'featureSelection' };
  }
  if (section === 'recipes') {
    return { mainSection: 'recipes' };
  }

  if (section === 'workflow') {
    if (tab && isWorkflowTab(tab)) {
      return { mainSection: 'workflow', workflowTab: tab };
    }
    return { mainSection: 'workflow', workflowTab: DEFAULT_WORKFLOW_TAB };
  }

  // Unknown root (incl. "/") -> default landing.
  return { mainSection: 'workflow', workflowTab: DEFAULT_WORKFLOW_TAB };
}

/** Roots that name a shell and no page of their own. */
const SHELL_ROOTS: readonly string[] = ['classic', 'orbital-app'];

/**
 * Whether a pathname names a page. `pathToLocation` never throws and falls
 * back to a default page; this says when it had to, so the app can tell the
 * user the address did not match (a mistyped or stale link).
 */
export function isKnownPath(pathname: string): boolean {
  const [section, tab, panel, ...rest] = pathname.split('/').filter(Boolean);
  if (section === undefined) return true;
  if (rest.length > 0) return false;
  if (section === 'dashboard') {
    if (tab === undefined) return panel === undefined;
    if (panel !== undefined) {
      return Object.prototype.hasOwnProperty.call(PROMOTED_PANELS, `${tab}/${panel.toLowerCase()}`);
    }
    return isDashboardTab(tab) || Object.prototype.hasOwnProperty.call(LEGACY_DASHBOARD_TABS, tab);
  }
  if (section === 'workflow') {
    return panel === undefined && (tab === undefined || isWorkflowTab(tab));
  }
  if (['exploration', 'feature-selection', 'recipes', ...SHELL_ROOTS].includes(section)) {
    return tab === undefined;
  }
  return false;
}

/** Longest stretch of a mistyped address quoted back in the notice. */
const MAX_QUOTED_ADDRESS = 80;

/**
 * The one-line notice for an address that names no page. `shown` is the name
 * of the page shown instead. The address is the reader's own input, so only
 * its first characters are quoted.
 */
export function unknownAddressNotice(
  address: string,
  shown: string,
): { title: string; message: string } {
  const quoted =
    address.length > MAX_QUOTED_ADDRESS ? `${address.slice(0, MAX_QUOTED_ADDRESS)}...` : address;
  return {
    title: 'That page does not exist',
    message: `The address ${quoted} does not match a page. Showing ${shown} instead.`,
  };
}

export interface BreadcrumbCrumb {
  section: string;
  tab: string | null;
}

const SECTION_LABELS: Record<MainSection, string> = SECTION_GROUP_LABELS;

const WORKFLOW_TAB_LABELS: Record<WorkflowTab, string> = PAGE_LABELS;

const DASHBOARD_TAB_LABELS: Record<DashboardTab, string> = PAGE_LABELS;

/** Human-readable `Section › Tab` breadcrumb for the top bar (roadmap 01 §3.3). */
export function locationToBreadcrumb(loc: NavLocation): BreadcrumbCrumb {
  const section = SECTION_LABELS[loc.mainSection];
  if (loc.mainSection === 'workflow') {
    return { section, tab: WORKFLOW_TAB_LABELS[loc.workflowTab] };
  }
  if (loc.mainSection === 'dashboard') {
    return { section, tab: DASHBOARD_TAB_LABELS[loc.dashboardTab] };
  }
  return { section, tab: null };
}
