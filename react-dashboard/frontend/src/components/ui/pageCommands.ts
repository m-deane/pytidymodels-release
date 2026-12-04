/**
 * The command palette's "open this page" commands: one per page, named by the
 * page registry, so the palette lists every page on every page.
 */
import {
  BarChart3,
  ChefHat,
  Database,
  FileSearch,
  FlaskConical,
  GitCompare,
  GitMerge,
  History,
  Layout,
  Lightbulb,
  ListChecks,
  Radio,
  Sliders,
  SlidersHorizontal,
  Target,
  TrendingUp,
  Wrench,
  type LucideIcon,
} from 'lucide-react';

import { PAGE_LABELS, type PageId } from '../../navigation/pageLabels';
import { useNavigationStore } from '../../store/navigationStore';

export interface Command {
  id: string;
  /** Primary label shown in the row. */
  title: string;
  /** Secondary hint (which panel / what it does). */
  hint: string;
  /** Keywords folded into the fuzzy filter (verbs the user might type). */
  keywords: string;
  /** 'page' = open a page · 'jump' = scroll to a builder section · 'action' = call one setter. */
  group: 'page' | 'jump' | 'action';
  icon: LucideIcon;
  /** Runs the command. Each calls exactly ONE existing store setter / scroll. */
  run: () => void;
}

/** Icon and search words of each page. The names come from the page registry. */
const PAGE_COMMAND_META: Record<PageId, { icon: LucideIcon; hint: string; keywords: string }> = {
  data: { icon: Database, hint: 'Workflow', keywords: 'data upload csv dataset columns roles' },
  build: { icon: Wrench, hint: 'Workflow', keywords: 'build execute workflow builder recipe model run' },
  exploration: { icon: FileSearch, hint: 'Explore the dataset', keywords: 'explore exploration eda charts correlation scatter' },
  featureSelection: { icon: ListChecks, hint: 'Compare feature-selection methods', keywords: 'feature selection features columns importance' },
  recipes: { icon: ChefHat, hint: 'Recipes, grids and templates', keywords: 'recipes recipe steps templates grid' },
  details: { icon: BarChart3, hint: 'Dashboard', keywords: 'model details metrics coefficients residuals diagnostics' },
  comparison: { icon: GitCompare, hint: 'Dashboard', keywords: 'model comparison compare leaderboard ranking stacking' },
  backtest: { icon: History, hint: 'Dashboard', keywords: 'backtest vintage drift' },
  explain: { icon: Lightbulb, hint: 'Dashboard', keywords: 'explain shap pdp ice ale story relationships' },
  tuning: { icon: SlidersHorizontal, hint: 'Dashboard', keywords: 'tuning hyperparameters search results' },
  forecast: { icon: TrendingUp, hint: 'Dashboard', keywords: 'forecast horizon future prediction' },
  whatif: { icon: Sliders, hint: 'Dashboard', keywords: 'what-if whatif scenario' },
  optimise: { icon: Target, hint: 'Dashboard', keywords: 'optimise optimize bounds best inputs' },
  reconcile: { icon: GitMerge, hint: 'Dashboard', keywords: 'reconcile hierarchy hierarchical' },
  reports: { icon: Layout, hint: 'Dashboard', keywords: 'reports report tiles export html' },
  signals: { icon: Radio, hint: 'Dashboard', keywords: 'signals fair value forward curve' },
  experiments: { icon: FlaskConical, hint: 'Dashboard · past runs', keywords: 'experiments past runs history reopen' },
};

/** The order pages are listed in: the sidebar's order. */
export const PAGE_COMMAND_ORDER: readonly PageId[] = [
  'data',
  'build',
  'exploration',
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
  'featureSelection',
  'recipes',
];

/** Open a page through the navigation store (the one write path every nav control uses). */
function openPage(page: PageId): void {
  const nav = useNavigationStore.getState();
  if (page === 'data' || page === 'build') nav.navigateToWorkflow(page);
  else if (page === 'exploration' || page === 'featureSelection' || page === 'recipes') nav.setMainSection(page);
  else nav.navigateToDashboard(page);
}

/** One "open this page" command per page, available on every page. */
export function buildPageCommands(): Command[] {
  return PAGE_COMMAND_ORDER.map((page) => ({
    id: `page-${page}`,
    title: PAGE_LABELS[page],
    hint: PAGE_COMMAND_META[page].hint,
    keywords: `go to open page ${PAGE_COMMAND_META[page].keywords}`,
    group: 'page' as const,
    icon: PAGE_COMMAND_META[page].icon,
    run: () => openPage(page),
  }));
}
