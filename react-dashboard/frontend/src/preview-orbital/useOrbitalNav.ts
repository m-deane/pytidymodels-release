/**
 * useOrbitalNav — preview navigation bridged to the REAL navigationStore so that
 * in-component cross-navigation (e.g. a button that jumps to Model Details) also
 * moves the Orbital preview shell, and deep-link/route-sync keeps working.
 *
 * The preview's flat SectionId maps onto the store's (mainSection, workflowTab,
 * dashboardTab) triple. Orchestrator-owned; the preview agents consume it.
 */
import { DASHBOARD_TABS, useNavigationStore } from '../store/navigationStore';
import type { DashboardTab } from '../store/navigationStore';

import type { SectionId } from './types';

/** Every dashboard tab is a hub section of the same id. */
const DASHBOARD_IDS: ReadonlySet<string> = new Set<string>(DASHBOARD_TABS);

/** Pure store-state -> SectionId mapping (shared with the shell links). */
export function navToSectionId(
  mainSection: string,
  workflowTab: string,
  dashboardTab: string,
): SectionId {
  if (mainSection === 'workflow') return workflowTab === 'build' ? 'build' : 'data';
  if (mainSection === 'exploration') return 'exploration';
  if (mainSection === 'featureSelection') return 'featureSelection';
  if (mainSection === 'recipes') return 'recipes';
  // Unknown dashboard tabs fall back to 'details'.
  return DASHBOARD_IDS.has(dashboardTab) ? (dashboardTab as SectionId) : 'details';
}

export interface OrbitalNav {
  activeSectionId: SectionId;
  setActiveSection: (id: SectionId) => void;
}

export function useOrbitalNav(): OrbitalNav {
  const mainSection = useNavigationStore((s) => s.mainSection);
  const workflowTab = useNavigationStore((s) => s.workflowTab);
  const dashboardTab = useNavigationStore((s) => s.dashboardTab);
  const setMainSection = useNavigationStore((s) => s.setMainSection);
  const setWorkflowTab = useNavigationStore((s) => s.setWorkflowTab);
  const setDashboardTab = useNavigationStore((s) => s.setDashboardTab);
  const setHubHome = useNavigationStore((s) => s.setHubHome);

  const activeSectionId = navToSectionId(mainSection, workflowTab, dashboardTab);

  const setActiveSection = (id: SectionId): void => {
    // H-P0-1: choosing a section from anywhere in the hub (pipeline node, results
    // row, palette Jump to) leaves the overview. Classic never reads `hubHome`.
    setHubHome(false);
    if (id === 'data') {
      setMainSection('workflow');
      setWorkflowTab('data');
    } else if (id === 'build') {
      setMainSection('workflow');
      setWorkflowTab('build');
    } else if (id === 'exploration') {
      setMainSection('exploration');
    } else if (id === 'featureSelection') {
      setMainSection('featureSelection');
    } else if (id === 'recipes') {
      setMainSection('recipes');
    } else if (DASHBOARD_IDS.has(id)) {
      setMainSection('dashboard');
      setDashboardTab(id as DashboardTab);
    }
  };

  return { activeSectionId, setActiveSection };
}
