/**
 * GuidedEmptyState
 *
 * Flush-left, single-line empty-state prompt with a row of action chips.
 * MUST NOT render a centred icon-circle / heading / paragraph layout.
 * Tokens only — no raw Tailwind hues.
 */

import type { ReactNode } from 'react';
import { Button } from './Button';
import type { ButtonProps } from './Button';

export interface GuidedEmptyStateAction {
  label: string;
  onClick: () => void;
  /** @default "outline" */
  variant?: 'primary' | 'outline' | 'ghost';
}

export interface GuidedEmptyStateProps {
  /** Short descriptive message shown flush-left in a single line. */
  message: string;
  /** Action chips rendered inline after the message. */
  actions: GuidedEmptyStateAction[];
  /** Optional leading icon rendered before the message text. */
  icon?: ReactNode;
}

/**
 * Renders a single flush-left row:  [icon?]  message  [chip] [chip] …
 *
 * Layout contract:
 *  - No centred icon-in-circle, no <h*>, no multi-paragraph body.
 *  - The outer element is a plain <div> with role="status" so screen readers
 *    announce the message without being labelled a dialog.
 *  - Respects prefers-reduced-motion (no animations here; Button handles its own).
 */
export function GuidedEmptyState({ message, actions, icon }: GuidedEmptyStateProps) {
  return (
    <div
      role="status"
      className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-[var(--radius-card)] border border-[var(--border)] bg-[var(--surface)] px-[var(--space-4)] py-[var(--space-3)]"
    >
      {/* Leading icon — purely decorative if present */}
      {icon && (
        <span
          aria-hidden="true"
          className="flex-shrink-0 text-[var(--on-surface-muted)]"
        >
          {icon}
        </span>
      )}

      {/* Message — flush-left, muted colour, no truncation so it wraps gracefully */}
      <span className="text-sm leading-snug text-[var(--on-surface-muted)]">
        {message}
      </span>

      {/* Action chips */}
      {actions.length > 0 && (
        <span className="flex flex-wrap items-center gap-2">
          {actions.map((action, idx) => (
            <Button
              key={idx}
              variant={(action.variant ?? 'outline') as ButtonProps['variant']}
              size="sm"
              onClick={action.onClick}
            >
              {action.label}
            </Button>
          ))}
        </span>
      )}
    </div>
  );
}

GuidedEmptyState.displayName = 'GuidedEmptyState';
