/**
 * Expand Button
 * Small maximize icon button that wraps any chart to enable focus mode.
 * Place as a sibling or overlay on chart containers.
 */

import { useState, type ReactNode } from 'react';
import { Maximize2 } from 'lucide-react';
import { clsx } from 'clsx';
import { ChartFocusModal } from './ChartFocusModal';

interface ExpandButtonProps {
  /** Title shown in the focus modal title bar */
  title: string;
  /** The chart element to render both inline and in the modal */
  children: ReactNode;
  /** Optional className for the wrapper */
  className?: string;
}

/**
 * Wraps a chart with an expand button in the top-right corner.
 * Clicking the button opens the chart in a full-viewport modal.
 *
 * Usage:
 * ```tsx
 * <ExpandButton title="My Chart">
 *   <Plot data={data} layout={layout} style={{ width: '100%', height: '100%' }} />
 * </ExpandButton>
 * ```
 */
export function ExpandButton({ title, children, className }: ExpandButtonProps) {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <>
      <div className={clsx('relative group', className)}>
        {children}

        {/* Expand button - visible on hover */}
        <button
          type="button"
          onClick={() => setIsOpen(true)}
          className={clsx(
            'absolute top-2 right-2 z-10',
            'p-1.5 rounded-md transition-colors duration-150',
            'bg-[var(--bg-tertiary)]/80 hover:bg-[var(--bg-tertiary)]',
            'text-[var(--text-muted)] hover:text-[var(--text-primary)]',
            'border border-[var(--border-primary)]',
            'opacity-0 group-hover:opacity-100',
            'focus:opacity-100 focus:outline-none focus:ring-2 focus:ring-emerald-500'
          )}
          aria-label={`Expand ${title} to full screen`}
          title="Expand chart"
        >
          <Maximize2 className="w-4 h-4" />
        </button>
      </div>

      {/* Full-screen modal */}
      <ChartFocusModal isOpen={isOpen} onClose={() => setIsOpen(false)} title={title}>
        <div style={{ width: '100%', height: '100%' }}>
          {children}
        </div>
      </ChartFocusModal>
    </>
  );
}
