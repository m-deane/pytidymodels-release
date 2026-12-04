/**
 * DrillDownBreadcrumb - Displays the current drill-down path with clickable breadcrumbs.
 * Allows navigating back to any level in the drill-down stack.
 */

import { ChevronRight, Home } from 'lucide-react';
import type { DrillDownLevel } from '../../hooks/useDrillDown';

export interface DrillDownBreadcrumbProps {
  /** The current drill-down stack */
  stack: DrillDownLevel[];
  /** Navigate to a specific level index (-1 for root) */
  onNavigate: (index: number) => void;
  /** Optional label for the root level */
  rootLabel?: string;
  /** Optional additional CSS class */
  className?: string;
}

export function DrillDownBreadcrumb({
  stack,
  onNavigate,
  rootLabel = 'Overview',
  className = '',
}: DrillDownBreadcrumbProps) {
  if (stack.length === 0) return null;

  return (
    <nav
      className={`flex items-center gap-1 text-xs ${className}`}
      aria-label="Drill-down breadcrumb"
    >
      <button
        onClick={() => onNavigate(-1)}
        className="flex items-center gap-1 px-1.5 py-0.5 rounded text-[var(--text-muted)] hover:text-[var(--accent-text)] hover:bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] transition-colors"
        title={`Back to ${rootLabel}`}
      >
        <Home className="w-3 h-3" />
        <span>{rootLabel}</span>
      </button>

      {stack.map((level, idx) => {
        const isLast = idx === stack.length - 1;
        return (
          <span key={idx} className="flex items-center gap-1">
            <ChevronRight className="w-3 h-3 text-[var(--text-muted)]" />
            {isLast ? (
              <span className="px-1.5 py-0.5 rounded bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)] font-medium">
                {level.label}
              </span>
            ) : (
              <button
                onClick={() => onNavigate(idx)}
                className="px-1.5 py-0.5 rounded text-[var(--text-muted)] hover:text-[var(--accent-text)] hover:bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] transition-colors"
              >
                {level.label}
              </button>
            )}
          </span>
        );
      })}
    </nav>
  );
}
