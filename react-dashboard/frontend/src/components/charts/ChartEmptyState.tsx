/**
 * ChartEmptyState — one canonical empty/no-data placeholder for every chart
 * (roadmap Phase 3, CD-2). Replaces the inconsistent ad-hoc "No data available"
 * divs and the unguarded empty-axes boxes (e.g. `Math.min([])` → Infinity).
 *
 * Reserves the chart's final height so swapping an empty state for a real chart
 * never causes a layout jump.
 */
import { BarChart3 } from 'lucide-react';
import type { LucideIcon } from 'lucide-react';

export interface ChartEmptyStateProps {
  /** Short headline (e.g. "No data available"). */
  message?: string;
  /** Optional explanation of *why* there's nothing to plot. */
  reason?: string;
  /** Height to reserve so the layout doesn't shift (matches the real chart). */
  height?: number | string;
  /** Icon override. */
  icon?: LucideIcon;
}

export function ChartEmptyState({
  message = 'No data available',
  reason,
  height = 300,
  icon: Icon = BarChart3,
}: ChartEmptyStateProps) {
  return (
    <div
      role="status"
      className="flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-[var(--border)] bg-[var(--surface-2)]/30 px-6 text-center"
      style={{ height: typeof height === 'number' ? `${height}px` : height }}
    >
      <Icon className="h-8 w-8 text-[var(--text-faint)]" strokeWidth={1.75} aria-hidden />
      <p className="text-sm font-medium text-[var(--muted)]">{message}</p>
      {reason && (
        <p className="max-w-md text-xs text-[var(--text-muted)]">{reason}</p>
      )}
    </div>
  );
}

export default ChartEmptyState;
