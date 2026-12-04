/**
 * Section skeletons for the top-level lazy-loaded routes (E8skeletons).
 *
 * Every main section/tab is `React.lazy()`-loaded (App.tsx) behind a SINGLE
 * shared `<Suspense>` boundary. Previously its fallback was a bare centred
 * spinner + "Loading …" label that replaced the WHOLE pane, causing a jarring
 * layout blank-out on every route change. These are lightweight,
 * layout-shaped placeholders (built from the existing `LoadingSkeleton.tsx`
 * primitives — no new shimmer/animation system) that roughly match each
 * section's real shape, so the page doesn't visually collapse while the
 * chunk loads. They intentionally do NOT try to pixel-match every section —
 * just its coarse structure (rail + list, stepper + cards, metric row +
 * table, chart block, …) so the swap-in feels continuous rather than a
 * layout jump.
 */
import { Skeleton, SkeletonText, SkeletonTable, SkeletonMetricCard } from './LoadingSkeleton';

export type SectionSkeletonVariant =
  | 'data'
  | 'build'
  | 'exploration'
  | 'details'
  | 'comparison'
  | 'leaderboard'
  | 'backtest'
  | 'explain'
  | 'tuning'
  | 'forecast'
  | 'whatif'
  | 'optimise'
  | 'reconcile'
  | 'reports'
  | 'signals'
  | 'experiments'
  | 'generic';

/** Two-column "library rail + preview table" shape (Data upload section). */
function DataSectionSkeleton() {
  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
      <div className="lg:col-span-1 space-y-4">
        <Skeleton className="h-32 w-full rounded-lg" />
        <div className="space-y-2">
          <Skeleton className="h-4 w-1/3" />
          <Skeleton className="h-10 w-full rounded-lg" />
          <Skeleton className="h-10 w-full rounded-lg" />
        </div>
      </div>
      <div className="lg:col-span-2 space-y-4">
        <Skeleton className="h-5 w-1/4" />
        <SkeletonTable rows={5} />
      </div>
    </div>
  );
}

/** Stepper strip + stacked config cards (Build & Execute). */
function BuildSectionSkeleton() {
  return (
    <div className="space-y-4">
      <div className="flex gap-2">
        {Array.from({ length: 6 }).map((_, i) => (
          <Skeleton key={i} className="h-9 flex-1 rounded-lg" />
        ))}
      </div>
      {Array.from({ length: 3 }).map((_, i) => (
        <div
          key={i}
          className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4 space-y-3"
        >
          <Skeleton className="h-4 w-1/4" />
          <SkeletonText className="w-2/3" />
        </div>
      ))}
    </div>
  );
}

/** Metric-card row + a results table (Details / Comparison / Leaderboard). */
function MetricsAndTableSkeleton() {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        {Array.from({ length: 4 }).map((_, i) => (
          <SkeletonMetricCard key={i} />
        ))}
      </div>
      <SkeletonTable rows={6} />
    </div>
  );
}

/** A single large chart block (Forecast / What-If / Tuning landscape). */
function ChartSectionSkeleton() {
  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <Skeleton className="h-8 w-40 rounded-lg" />
        <Skeleton className="h-8 w-28 rounded-lg" />
      </div>
      <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4">
        <Skeleton className="h-5 w-48 mb-4" />
        <Skeleton className="h-[300px] w-full rounded-lg" />
      </div>
    </div>
  );
}

/** Generic text-block fallback for lower-traffic sections (Reports, etc.). */
function GenericSectionSkeleton() {
  return (
    <div className="space-y-4">
      <Skeleton className="h-5 w-1/3" />
      <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4 space-y-3">
        <SkeletonText className="w-full" />
        <SkeletonText className="w-5/6" />
        <SkeletonText className="w-2/3" />
      </div>
    </div>
  );
}

const VARIANT_COMPONENT: Record<SectionSkeletonVariant, () => React.JSX.Element> = {
  data: DataSectionSkeleton,
  build: BuildSectionSkeleton,
  exploration: ChartSectionSkeleton,
  details: MetricsAndTableSkeleton,
  comparison: MetricsAndTableSkeleton,
  leaderboard: MetricsAndTableSkeleton,
  backtest: ChartSectionSkeleton,
  explain: ChartSectionSkeleton,
  tuning: ChartSectionSkeleton,
  forecast: ChartSectionSkeleton,
  whatif: ChartSectionSkeleton,
  optimise: GenericSectionSkeleton,
  reconcile: MetricsAndTableSkeleton,
  reports: GenericSectionSkeleton,
  signals: ChartSectionSkeleton,
  experiments: MetricsAndTableSkeleton,
  generic: GenericSectionSkeleton,
};

export interface SectionSkeletonProps {
  variant: SectionSkeletonVariant;
  /** Accessible label announced to screen readers while loading. */
  label?: string;
}

/**
 * Layout-shaped Suspense fallback for a main section/tab. Picks a coarse
 * shape by `variant` — never a pixel-perfect match, just enough structure
 * that the pane doesn't blank out while the lazy chunk loads.
 */
export function SectionSkeleton({ variant, label = 'Loading section' }: SectionSkeletonProps) {
  const Body = VARIANT_COMPONENT[variant] ?? GenericSectionSkeleton;
  return (
    <div role="status" aria-busy="true" aria-label={label} className="min-h-[400px] bg-transparent">
      <Body />
    </div>
  );
}
