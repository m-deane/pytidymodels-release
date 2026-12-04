/**
 * Left sidebar (UI redesign Phase 1b — roadmap 01 §3).
 *
 * Replaces the two-row 7-pill secondary navigation with one persistent vertical
 * navigation. Two visual groups — WORKFLOW (Data, Build & Execute) and DASHBOARD
 * (the 7 result tabs), plus a single EXPLORATION item.
 *
 * Responsive (supported-viewport floor decided in roadmap §6.10 — primary
 * >=1024, graceful >=768):
 *   - Coarse pointer from 768px: labeled rail in both orientations
 *     (theme/ipad.css). A mouse still waits for lg.
 *   - User-collapsed rail: icon-only w-16, 44px rows on a coarse pointer.
 *   - <768px: off-canvas drawer. The drawer always shows labels.
 *
 * ONE consistent active signal (fixes 01 F4/F8): 3px left accent bar (--primary)
 * + --surface-2 fill + --accent-text label + aria-current="page". Never the old
 * white-on-emerald fill.
 */

import { clsx } from 'clsx';
import { motion } from 'framer-motion';
import {
  Database,
  Wrench,
  FileSearch,
  BarChart3,
  GitCompare,
  History,
  Lightbulb,
  Target,
  FlaskConical,
  SlidersHorizontal,
  TrendingUp,
  Sliders,
  GitMerge,
  Layout,
  Radio,
  ListChecks,
  ChefHat,
  PanelLeftClose,
  PanelLeftOpen,
  type LucideIcon,
} from 'lucide-react';

import {
  useNavigationStore,
  type MainSection,
  type WorkflowTab,
  type DashboardTab,
} from '../../store/navigationStore';
import { PAGE_LABELS, PAGE_RAIL_LABELS } from '../../navigation/pageLabels';
import { groupEyebrowNumbers } from './groupEyebrowNumbers';

interface NavItem {
  /** Stable id used for aria + data attributes. */
  id: string;
  label: string;
  /** H-P2-25: short label shown under the icon on the compact touch rail. */
  short: string;
  icon: LucideIcon;
  section: MainSection;
  /** Tab within the section (exploration has no sub-tab). */
  tab?: WorkflowTab | DashboardTab;
}

interface NavGroup {
  id: string;
  label: string;
  items: NavItem[];
}

const NAV_GROUPS: NavGroup[] = [
  {
    id: 'workflow',
    label: 'Workflow',
    items: [
      { id: 'data', short: PAGE_RAIL_LABELS.data, label: PAGE_LABELS.data, icon: Database, section: 'workflow', tab: 'data' },
      { id: 'build', short: PAGE_RAIL_LABELS.build, label: PAGE_LABELS.build, icon: Wrench, section: 'workflow', tab: 'build' },
    ],
  },
  {
    id: 'exploration',
    label: PAGE_LABELS.exploration,
    items: [{ id: 'explore', short: PAGE_RAIL_LABELS.exploration, label: PAGE_LABELS.exploration, icon: FileSearch, section: 'exploration' }],
  },
  {
    id: 'dashboard',
    label: 'Dashboard',
    items: [
      { id: 'details', short: PAGE_RAIL_LABELS.details, label: PAGE_LABELS.details, icon: BarChart3, section: 'dashboard', tab: 'details' },
      { id: 'comparison', short: PAGE_RAIL_LABELS.comparison, label: PAGE_LABELS.comparison, icon: GitCompare, section: 'dashboard', tab: 'comparison' },
      { id: 'backtest', short: PAGE_RAIL_LABELS.backtest, label: PAGE_LABELS.backtest, icon: History, section: 'dashboard', tab: 'backtest' },
      { id: 'explain', short: PAGE_RAIL_LABELS.explain, label: PAGE_LABELS.explain, icon: Lightbulb, section: 'dashboard', tab: 'explain' },
      { id: 'tuning', short: PAGE_RAIL_LABELS.tuning, label: PAGE_LABELS.tuning, icon: SlidersHorizontal, section: 'dashboard', tab: 'tuning' },
      { id: 'forecast', short: PAGE_RAIL_LABELS.forecast, label: PAGE_LABELS.forecast, icon: TrendingUp, section: 'dashboard', tab: 'forecast' },
      { id: 'whatif', short: PAGE_RAIL_LABELS.whatif, label: PAGE_LABELS.whatif, icon: Sliders, section: 'dashboard', tab: 'whatif' },
      { id: 'optimise', short: PAGE_RAIL_LABELS.optimise, label: PAGE_LABELS.optimise, icon: Target, section: 'dashboard', tab: 'optimise' },
      { id: 'reconcile', short: PAGE_RAIL_LABELS.reconcile, label: PAGE_LABELS.reconcile, icon: GitMerge, section: 'dashboard', tab: 'reconcile' },
      { id: 'reports', short: PAGE_RAIL_LABELS.reports, label: PAGE_LABELS.reports, icon: Layout, section: 'dashboard', tab: 'reports' },
      { id: 'signals', short: PAGE_RAIL_LABELS.signals, label: PAGE_LABELS.signals, icon: Radio, section: 'dashboard', tab: 'signals' },
      { id: 'experiments', short: PAGE_RAIL_LABELS.experiments, label: PAGE_LABELS.experiments, icon: FlaskConical, section: 'dashboard', tab: 'experiments' },
    ],
  },
  {
    id: 'featureSelection',
    label: PAGE_LABELS.featureSelection,
    items: [{ id: 'feature-selection', short: PAGE_RAIL_LABELS.featureSelection, label: PAGE_LABELS.featureSelection, icon: ListChecks, section: 'featureSelection' }],
  },
  {
    id: 'recipes',
    label: PAGE_LABELS.recipes,
    items: [{ id: 'recipes', short: PAGE_RAIL_LABELS.recipes, label: PAGE_LABELS.recipes, icon: ChefHat, section: 'recipes' }],
  },
];

/** Serial numbers of the visible group headings (see groupEyebrowNumbers). */
const GROUP_EYEBROW_NUM = groupEyebrowNumbers(NAV_GROUPS);

/**
 * Sidebar vernier needle spring (concept §5.3) — framer shared-element
 * travel between `aria-current="page"` items. Sidebar is verified framer- and
 * GSAP-free, so the framer import here is sanctioned (I-1); GSAP never
 * touches this file. Collapses via the app-level
 * `MotionConfig reducedMotion="user"`.
 */
const NEEDLE_SPRING = { type: 'spring', stiffness: 480, damping: 40 } as const;

export interface SidebarProps {
  /** When true the rail is collapsed to an icon-only rail (lg only). */
  collapsed: boolean;
  onToggleCollapsed: () => void;
  /** Drawer mode (<768px): the sidebar floats over content. */
  drawer?: boolean;
  /** Called after a navigation in drawer mode (to close the drawer). */
  onNavigated?: () => void;
}

export function Sidebar({
  collapsed,
  onToggleCollapsed,
  drawer = false,
  onNavigated,
}: SidebarProps) {
  const mainSection = useNavigationStore((s) => s.mainSection);
  const workflowTab = useNavigationStore((s) => s.workflowTab);
  const dashboardTab = useNavigationStore((s) => s.dashboardTab);
  const setMainSection = useNavigationStore((s) => s.setMainSection);
  const setWorkflowTab = useNavigationStore((s) => s.setWorkflowTab);
  const setDashboardTab = useNavigationStore((s) => s.setDashboardTab);

  const activeTab = mainSection === 'workflow' ? workflowTab : dashboardTab;

  const isActive = (item: NavItem): boolean => {
    if (item.section !== mainSection) return false;
    if (item.section === 'exploration' || item.section === 'featureSelection' || item.section === 'recipes') return true;
    return item.tab === activeTab;
  };

  const handleSelect = (item: NavItem) => {
    if (item.section === 'workflow') {
      setMainSection('workflow');
      if (item.tab) setWorkflowTab(item.tab as WorkflowTab);
    } else if (item.section === 'dashboard') {
      setMainSection('dashboard');
      if (item.tab) setDashboardTab(item.tab as DashboardTab);
    } else if (item.section === 'featureSelection') {
      setMainSection('featureSelection');
    } else if (item.section === 'recipes') {
      setMainSection('recipes');
    } else {
      setMainSection('exploration');
    }
    onNavigated?.();
  };

  // In drawer mode labels are always shown; the lg rail honours `collapsed`.
  const showLabels = drawer || !collapsed;

  return (
    <nav
      aria-label="Primary"
      className={clsx(
        'flex h-full flex-col glass-rail vernier-rail !rounded-none !border-y-0 !border-l-0',
        drawer ? 'w-full' : showLabels ? 'nav-rail-expand w-16 lg:w-[220px]' : 'nav-rail-compact w-16',
      )}
    >
      <div className="scroll-region flex-1 overflow-y-auto py-[var(--space-3)]">
        {NAV_GROUPS.map((group) => (
          <div key={group.id} data-nav-group={group.id} className="mb-[var(--space-4)]">
            {showLabels && group.items.length > 1 ? (
              <div
                className={clsx(
                  'px-[var(--space-4)] pb-[var(--space-1)] hidden lg:block nav-eyebrow-expand',
                  drawer && 'nav-eyebrow-force',
                )}
                aria-hidden="true"
              >
                <span className="engraved">
                  {GROUP_EYEBROW_NUM[group.id]} — {group.label}
                </span>
              </div>
            ) : !showLabels ? (
              <div className="mx-[var(--space-3)] mb-[var(--space-1)] border-t border-[var(--border)]" />
            ) : null}
            <ul className="space-y-0.5 px-[var(--space-2)]" role="list">
              {group.items.map((item) => {
                const active = isActive(item);
                const Icon = item.icon;
                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      data-nav-id={item.id}
                      onClick={() => handleSelect(item)}
                      aria-current={active ? 'page' : undefined}
                      title={!showLabels ? item.label : undefined}
                      className={clsx(
                        'shell-hit group relative flex w-full cursor-pointer items-center gap-[var(--space-3)] rounded-[var(--radius-md)] py-[var(--space-2)] text-[length:var(--text-sm)] font-medium transition-colors duration-[var(--motion-fast)]',
                        showLabels ? 'nav-row-labeled lg:px-[var(--space-3)] px-0 lg:justify-start justify-center' : 'nav-row-compact px-0 justify-center',
                        'focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] focus-visible:ring-inset',
                        active
                          ? 'bg-[var(--surface-2)] text-[var(--accent-text)]'
                          : 'text-[var(--on-surface-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)]',
                      )}
                    >
                      {/* Left accent bar — the single canonical active marker. */}
                      <span
                        aria-hidden="true"
                        className={clsx(
                          'absolute left-0 top-1/2 h-5 w-[3px] -translate-y-1/2 rounded-r-[var(--radius-sm)] bg-[var(--primary)] transition-opacity duration-[var(--motion-fast)]',
                          active ? 'opacity-100' : 'opacity-0',
                        )}
                      />
                      {/* Vernier needle — decorative shared-element pointer that
                          travels along the rail between active items. The accent
                          bar + aria-current above remain the accessible signal. */}
                      {active && (
                        <motion.span
                          layoutId={drawer ? 'nav-needle-drawer' : 'nav-needle'}
                          transition={NEEDLE_SPRING}
                          aria-hidden="true"
                          className="pointer-events-none absolute right-0 top-[calc(50%-3px)] flex h-[6px] items-center"
                        >
                          <span className="block h-[2px] w-[14px] bg-[var(--signal)]" />
                          <span className="block h-[6px] w-[2px] bg-[var(--signal)]" />
                        </motion.span>
                      )}
                      <Icon
                        className="h-5 w-5 flex-shrink-0"
                        strokeWidth={1.75}
                        aria-hidden="true"
                      />
                      <span
                        className={clsx(
                          showLabels ? 'nav-label-expand lg:inline hidden' : 'hidden',
                          drawer && 'nav-label-force',
                        )}
                      >
                        {item.label}
                      </span>
                      {!showLabels && (
                        <span aria-hidden="true" className="nav-compact-label">
                          {item.short}
                        </span>
                      )}
                      {/* Name when the visible label is display:none (icon rail). */}
                      <span
                        className={clsx(
                          'sr-only',
                          showLabels && 'lg:hidden ipad-name-duplicate',
                          drawer && 'nav-sr-force-hide',
                        )}
                      >
                        {item.label}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>

      {/* Collapse toggle — lg only (the md icon-rail is already minimal; the
          <768 drawer is dismissed from the top bar / backdrop). H-P2-25: it also
          shows in portrait, where the 200px rail takes 20% of 1024px. */}
      {!drawer && (
        <div className="nav-collapse hidden border-t border-[var(--border)] p-[var(--space-2)] lg:block">
          <button
            type="button"
            onClick={onToggleCollapsed}
            aria-expanded={!collapsed}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className={clsx(
              'shell-hit flex w-full cursor-pointer items-center gap-[var(--space-2)] rounded-[var(--radius-md)] px-[var(--space-3)] py-[var(--space-2)] text-[length:var(--text-sm)] font-medium text-[var(--on-surface-muted)] transition-colors duration-[var(--motion-fast)] hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)]',
              'focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] focus-visible:ring-inset',
              collapsed ? 'justify-center' : 'justify-start',
            )}
          >
            {collapsed ? (
              <PanelLeftOpen className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" />
            ) : (
              <PanelLeftClose className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" />
            )}
            {!collapsed && <span>Collapse</span>}
          </button>
        </div>
      )}
    </nav>
  );
}
