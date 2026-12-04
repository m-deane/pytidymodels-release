/**
 * CollapsiblePanel - Reusable collapsible section with icon and badge.
 *
 * The toggle is a real `<button>` that reports its state (`aria-expanded`) and
 * names the region it opens (`aria-controls`), so it is reached with Tab and
 * worked with Enter or Space. The badge sits beside that button, not inside it:
 * callers put selects and buttons there, and a control inside a button is
 * invalid HTML, hidden from screen readers and would toggle the panel on click.
 */

import { useId, useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';

interface CollapsiblePanelProps {
  title: string;
  icon: React.ReactNode;
  defaultOpen?: boolean;
  /** Shown at the end of the header, outside the toggle; may hold controls. */
  badge?: React.ReactNode;
  children: React.ReactNode;
}

export function CollapsiblePanel({ title, icon, defaultOpen = true, badge, children }: CollapsiblePanelProps) {
  const [isOpen, setIsOpen] = useState(defaultOpen);
  const contentId = useId();

  return (
    <div className="border border-[var(--border-primary)] rounded-lg">
      <div
        className={`flex flex-wrap items-center gap-x-3 gap-y-2 px-4 py-3 bg-[var(--bg-secondary)] hover:bg-[var(--bg-tertiary)] transition-colors rounded-t-lg ${!isOpen ? 'rounded-b-lg' : ''}`}
      >
        <button
          type="button"
          aria-expanded={isOpen}
          aria-controls={isOpen ? contentId : undefined}
          onClick={() => setIsOpen((open) => !open)}
          className="flex grow items-center gap-3 text-left cursor-pointer rounded focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
        >
          {isOpen ? (
            <ChevronDown className="w-4 h-4 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronRight className="w-4 h-4 shrink-0" aria-hidden="true" />
          )}
          <span className="text-[var(--text-muted)]" aria-hidden="true">
            {icon}
          </span>
          <span className="font-medium text-[var(--text-primary)]">{title}</span>
        </button>
        {badge && <div className="ml-auto min-w-0 max-w-full">{badge}</div>}
      </div>
      {isOpen && (
        <div id={contentId} className="p-4 bg-[var(--bg-primary)] rounded-b-lg">
          {children}
        </div>
      )}
    </div>
  );
}
