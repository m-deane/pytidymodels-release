/**
 * Empty State
 * Flush-left empty state for dashboard tabs when no results exist.
 * Navigates to the workflow section when the action button is clicked.
 */

import { clsx } from 'clsx';
import { InboxIcon, type LucideIcon } from 'lucide-react';
import { Button } from '../ui/Button';

export interface EmptyStateProps {
  /** Main title */
  title: string;
  /** Descriptive text explaining why it is empty */
  description: string;
  /** Label for the action button */
  actionLabel?: string;
  /** Click handler for the action button */
  onAction?: () => void;
  /** Label for a second, quieter action shown beside the first */
  secondaryActionLabel?: string;
  /** Click handler for the second action */
  onSecondaryAction?: () => void;
  /** Custom icon (defaults to InboxIcon) */
  icon?: LucideIcon;
  /** Additional className */
  className?: string;
}

export function EmptyState({
  title,
  description,
  actionLabel,
  onAction,
  secondaryActionLabel,
  onSecondaryAction,
  icon: Icon = InboxIcon,
  className,
}: EmptyStateProps) {
  return (
    <div
      role="status"
      className={clsx(
        'flex flex-col items-start rounded-[var(--radius-card)] border border-[var(--border)] bg-[var(--surface)] px-[var(--space-4)] py-[var(--space-6)] text-left',
        className,
      )}
    >
      <Icon className="mb-3 h-5 w-5 text-[var(--on-surface-muted)]" aria-hidden="true" />

      <h3 className="mb-1 text-base font-semibold text-[var(--on-surface)]">
        {title}
      </h3>

      <p className="mb-4 max-w-prose text-sm leading-relaxed text-[var(--on-surface-muted)]">
        {description}
      </p>

      {((actionLabel && onAction) || (secondaryActionLabel && onSecondaryAction)) && (
        <div className="form-footer flex flex-wrap items-center gap-2">
          {actionLabel && onAction && (
            <Button variant="primary" size="sm" onClick={onAction}>
              {actionLabel}
            </Button>
          )}
          {secondaryActionLabel && onSecondaryAction && (
            <Button variant="outline" size="sm" onClick={onSecondaryAction}>
              {secondaryActionLabel}
            </Button>
          )}
        </div>
      )}
    </div>
  );
}
