/**
 * Breadcrumb - General-purpose breadcrumb navigation component.
 * Shows a navigable path with clickable segments and a home icon for root level.
 * Extends the DrillDownBreadcrumb pattern for general use.
 */

import { ChevronRight, Home } from 'lucide-react';

export interface BreadcrumbSegment {
  /** Display label for this segment */
  label: string;
  /** Unique key (used for click callback) */
  key: string;
}

export interface BreadcrumbProps {
  /** Ordered list of path segments (root is implicit) */
  segments: BreadcrumbSegment[];
  /** Called when a segment is clicked; index -1 means root */
  onNavigate: (index: number) => void;
  /** Label for the root level */
  rootLabel?: string;
  /** Optional CSS class */
  className?: string;
}

export function Breadcrumb({
  segments,
  onNavigate,
  rootLabel = 'All',
  className = '',
}: BreadcrumbProps) {
  return (
    <nav
      className={`flex items-center gap-1 text-xs ${className}`}
      aria-label="Breadcrumb navigation"
    >
      {/* Root / home button -- always visible */}
      <button
        onClick={() => onNavigate(-1)}
        className={`flex items-center gap-1 px-1.5 py-0.5 rounded transition-colors ${
          segments.length === 0
            ? 'text-[var(--accent-text)] font-medium bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)]'
            : 'text-[var(--text-muted)] hover:text-[var(--accent-text)] hover:bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)]'
        }`}
        title={`Back to ${rootLabel}`}
      >
        <Home className="w-3 h-3" />
        <span>{rootLabel}</span>
      </button>

      {segments.map((segment, idx) => {
        const isLast = idx === segments.length - 1;
        return (
          <span key={segment.key} className="flex items-center gap-1">
            <ChevronRight className="w-3 h-3 text-[var(--text-muted)]" />
            {isLast ? (
              <span className="px-1.5 py-0.5 rounded bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)] font-medium">
                {segment.label}
              </span>
            ) : (
              <button
                onClick={() => onNavigate(idx)}
                className="px-1.5 py-0.5 rounded text-[var(--text-muted)] hover:text-[var(--accent-text)] hover:bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] transition-colors"
              >
                {segment.label}
              </button>
            )}
          </span>
        );
      })}
    </nav>
  );
}
