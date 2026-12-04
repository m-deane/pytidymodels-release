import type { SectionSkeletonVariant } from './components/common/SectionSkeleton';
import { PAGE_LABELS, type PageId } from './navigation/pageLabels';
import type { DashboardTab } from './store/navigationStore';

/** Every dashboard tab, plus the Leaderboard id an old Suspense caller may still pass. */
type SkeletonDashboardTab = DashboardTab | 'leaderboard';

// E8skeletons: the section-specific MESSAGE (ME-9) now also selects a
// layout-shaped SectionSkeleton VARIANT (see components/common/SectionSkeleton)
// so the Suspense fallback is a coarse placeholder of the real pane instead of
// a bare centred spinner that blanks out the whole content area.
export function sectionSkeletonVariant(
  mainSection: 'workflow' | 'exploration' | 'dashboard' | 'featureSelection' | 'recipes',
  workflowTab: 'data' | 'build',
  dashboardTab: SkeletonDashboardTab,
): SectionSkeletonVariant {
  if (mainSection === 'workflow') return workflowTab === 'data' ? 'data' : 'build';
  if (mainSection === 'exploration') return 'exploration';
  if (mainSection === 'featureSelection' || mainSection === 'recipes') return 'generic';
  return dashboardTab;
}

/** "Loading <page name>...", the page name coming from the one registry. */
function loadingLabel(page: PageId): string {
  return `Loading ${PAGE_LABELS[page]}...`;
}

/** Suspense label for every routed section. No route falls through to "Loading...". */
export function sectionSkeletonLabel(
  mainSection: 'workflow' | 'exploration' | 'dashboard' | 'featureSelection' | 'recipes',
  workflowTab: 'data' | 'build',
  dashboardTab: SkeletonDashboardTab,
): string {
  if (mainSection === 'workflow') return loadingLabel(workflowTab);
  if (mainSection !== 'dashboard') return loadingLabel(mainSection);
  // The Leaderboard is part of Model Comparison.
  return loadingLabel(dashboardTab === 'leaderboard' ? 'comparison' : dashboardTab);
}
