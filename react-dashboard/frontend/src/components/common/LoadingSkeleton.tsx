/**
 * Loading Skeleton Components
 * Provide visual placeholder content during async operations.
 * Uses the shimmer animation defined in index.css.
 */

import type { CSSProperties } from 'react';
import { clsx } from 'clsx';

interface SkeletonProps {
  className?: string;
  style?: CSSProperties;
}

/** Base skeleton block with shimmer animation */
export function Skeleton({ className, style }: SkeletonProps) {
  return (
    <div
      className={clsx(
        'skeleton-motion rounded bg-[var(--surface-2)]',
        'bg-gradient-to-r from-[var(--surface-2)] via-[var(--surface)] to-[var(--surface-2)]',
        'bg-[length:200%_100%] animate-shimmer',
        className
      )}
      aria-hidden="true"
      style={style}
    />
  );
}

/** Skeleton shaped like a line of text */
export function SkeletonText({ className }: SkeletonProps) {
  return <Skeleton className={clsx('h-4 w-3/4', className)} />;
}

/** Skeleton shaped like a chart/plot area */
export function SkeletonChart({ className }: SkeletonProps) {
  return (
    <div className={clsx('space-y-3', className)} role="status" aria-busy="true" aria-label="Loading chart">
      <Skeleton className="h-5 w-48" />
      <Skeleton className="h-[300px] w-full rounded-lg" />
    </div>
  );
}

/** Skeleton for a metric card */
export function SkeletonMetricCard({ className }: SkeletonProps) {
  return (
    <div
      className={clsx(
        'space-y-3 rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4',
        className
      )}
      role="status"
      aria-busy="true"
      aria-label="Loading metric"
    >
      <Skeleton className="h-4 w-24" />
      <Skeleton className="h-8 w-16" />
      <Skeleton className="h-3 w-32" />
    </div>
  );
}

/** Skeleton for a table with configurable rows */
export function SkeletonTable({ rows = 5, className }: SkeletonProps & { rows?: number }) {
  return (
    <div className={clsx('space-y-2', className)} role="status" aria-busy="true" aria-label="Loading table">
      {/* Header */}
      <div className="flex gap-4 pb-2 border-b border-[var(--border-primary)]">
        <Skeleton className="h-4 w-32" />
        <Skeleton className="h-4 w-24" />
        <Skeleton className="h-4 w-20" />
        <Skeleton className="h-4 w-28" />
      </div>
      {/* Rows */}
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="flex gap-4 py-2">
          <Skeleton className="h-4 w-32" />
          <Skeleton className="h-4 w-24" />
          <Skeleton className="h-4 w-20" />
          <Skeleton className="h-4 w-28" />
        </div>
      ))}
    </div>
  );
}

/** Full-section loading skeleton with message */
export function SectionLoadingSkeleton({
  message = 'Loading...',
  description,
  className,
}: SkeletonProps & { message?: string; description?: string }) {
  return (
    <div
      className={clsx(
        'flex flex-col items-center justify-center py-16 px-8',
        className
      )}
      role="status"
      aria-busy="true"
      aria-label={message}
    >
      <div className="spinner mb-4 h-12 w-12 animate-spin rounded-full border-3 border-[var(--accent-text)] border-t-transparent" />
      <p className="text-sm font-medium text-[var(--text-primary)] mb-1">{message}</p>
      {description && (
        <p className="text-xs text-[var(--text-muted)] max-w-sm text-center">{description}</p>
      )}
    </div>
  );
}

/** SHAP analysis loading skeleton */
export function ShapLoadingSkeleton({ className }: SkeletonProps) {
  return (
    <div className={clsx('space-y-4', className)} role="status" aria-label="Loading SHAP analysis">
      <div className="flex items-center gap-2 mb-2">
        <div className="spinner h-5 w-5 animate-spin rounded-full border-2 border-[var(--accent-text)] border-t-transparent" />
        <span className="text-sm text-[var(--text-muted)]">Computing SHAP values...</span>
      </div>
      <Skeleton className="h-5 w-56" />
      {/* Bar chart skeleton */}
      <div className="space-y-2 pl-20">
        {Array.from({ length: 8 }).map((_, i) => (
          <div key={i} className="flex items-center gap-3">
            <Skeleton className="h-4 w-20" />
            <Skeleton className={clsx('h-6 rounded', `w-[${Math.max(20, 100 - i * 12)}%]`)} style={{ width: `${Math.max(20, 100 - i * 12)}%` }} />
          </div>
        ))}
      </div>
    </div>
  );
}

/** PDP/ALE/ICE plot loading skeleton */
export function RelationshipLoadingSkeleton({ className }: SkeletonProps) {
  return (
    <div className={clsx('space-y-4', className)} role="status" aria-label="Loading relationship plot">
      <div className="flex items-center gap-2 mb-2">
        <div className="spinner h-5 w-5 animate-spin rounded-full border-2 border-[var(--accent-text)] border-t-transparent" />
        <span className="text-sm text-[var(--text-muted)]">Computing plot data...</span>
      </div>
      <Skeleton className="h-[350px] w-full rounded-lg" />
    </div>
  );
}
