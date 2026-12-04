/**
 * ChartSkeleton — a shimmer placeholder sized to the final chart height
 * (roadmap Phase 3, CD-3). Server-fetched charts (prediction intervals,
 * leaderboard trajectories, what-if waterfall) render this while loading so the
 * layout reserves the chart's space and does not jump when data arrives.
 */
import { clsx } from 'clsx';

export interface ChartSkeletonProps {
  /** Height to reserve — match the chart's final `height`. */
  height?: number | string;
  /** Accessible loading label. */
  label?: string;
  className?: string;
}

export function ChartSkeleton({
  height = 300,
  label = 'Loading chart…',
  className,
}: ChartSkeletonProps) {
  return (
    <div
      role="status"
      aria-busy="true"
      aria-label={label}
      className={clsx(
        'relative overflow-hidden rounded-lg border border-[var(--border)] bg-[var(--surface-2)]/40',
        className
      )}
      style={{ height: typeof height === 'number' ? `${height}px` : height }}
    >
      {/* Shimmer sweep — respects prefers-reduced-motion via .animate-shimmer */}
      <div
        className="absolute inset-0 animate-shimmer bg-gradient-to-r from-transparent via-[var(--surface)] to-transparent bg-[length:200%_100%] opacity-60"
        aria-hidden
      />
      {/* Faux axes + bars so the placeholder reads as a chart, not a blank box. */}
      <div className="absolute inset-0 flex items-end gap-2 p-6" aria-hidden>
        {[40, 65, 50, 80, 60, 90, 55, 70].map((h, i) => (
          <div
            key={i}
            className="flex-1 rounded-t bg-[var(--surface)]"
            style={{ height: `${h}%` }}
          />
        ))}
      </div>
      <span className="sr-only">{label}</span>
    </div>
  );
}

export default ChartSkeleton;
