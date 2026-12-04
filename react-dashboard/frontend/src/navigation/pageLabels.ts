/**
 * The one name of every page.
 *
 * Both shells read their navigation, breadcrumb, section line, browser title,
 * loading text and command palette from here, so a page is called the same
 * thing wherever it is named. Change a name here and nowhere else.
 */
import type { DashboardTab, MainSection, WorkflowTab } from '../store/navigationStore';

/** A page: a workflow tab, a standalone section, or a dashboard tab. */
export type PageId = WorkflowTab | 'exploration' | 'featureSelection' | 'recipes' | DashboardTab;

export const PAGE_LABELS: Readonly<Record<PageId, string>> = {
  data: 'Data',
  build: 'Build & Execute',
  exploration: 'Data Exploration',
  featureSelection: 'Feature Selection',
  recipes: 'Recipes',
  details: 'Model Details',
  comparison: 'Model Comparison',
  backtest: 'Backtest',
  explain: 'Explain',
  tuning: 'Tuning',
  forecast: 'Forecast',
  whatif: 'What-If',
  optimise: 'Optimise',
  reconcile: 'Reconcile',
  reports: 'Reports',
  signals: 'Signals',
  experiments: 'Experiments',
};

/**
 * Cut-down forms of the same names for the 72px icon rail, where the full name
 * does not fit under the icon. Never a different word.
 */
export const PAGE_RAIL_LABELS: Readonly<Record<PageId, string>> = {
  ...PAGE_LABELS,
  build: 'Build',
  exploration: 'Explore',
  featureSelection: 'Features',
  details: 'Details',
  comparison: 'Compare',
};

/** Name of the group a page belongs to in the classic shell. */
export const SECTION_GROUP_LABELS: Readonly<Record<MainSection, string>> = {
  workflow: 'Workflow',
  exploration: PAGE_LABELS.exploration,
  featureSelection: PAGE_LABELS.featureSelection,
  recipes: PAGE_LABELS.recipes,
  dashboard: 'Dashboard',
};

/** The page a navigation state shows. */
export function pageIdOf(loc: {
  mainSection: MainSection;
  workflowTab: WorkflowTab;
  dashboardTab: DashboardTab;
}): PageId {
  if (loc.mainSection === 'workflow') return loc.workflowTab;
  if (loc.mainSection === 'dashboard') return loc.dashboardTab;
  return loc.mainSection;
}

/** Product name shown in the browser tab after the page name. */
export const APP_NAME = 'py-tidymodels';

/** Browser title of a page: "Model Comparison - py-tidymodels". */
export function documentTitle(pageLabel: string | null | undefined): string {
  const label = (pageLabel ?? '').trim();
  return label === '' ? APP_NAME : `${label} - ${APP_NAME}`;
}

/** Section line above the page heading: "DASHBOARD / MODEL DETAILS". */
export function pageKicker(page: PageId): string {
  const label = PAGE_LABELS[page];
  if (page === 'data' || page === 'build') return `${SECTION_GROUP_LABELS.workflow} / ${label}`.toUpperCase();
  if (page === 'exploration' || page === 'featureSelection' || page === 'recipes') return label.toUpperCase();
  return `${SECTION_GROUP_LABELS.dashboard} / ${label}`.toUpperCase();
}
