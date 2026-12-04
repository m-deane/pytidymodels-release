/**
 * Chart Focus Modal
 * Full-viewport modal for expanding Plotly charts to maximum size.
 * Supports Escape key dismiss, dark overlay, and responsive re-rendering.
 */

import { useEffect, useCallback, useRef, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { X } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

export interface ChartFocusModalProps {
  isOpen: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
}

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function ChartFocusModal({ isOpen, onClose, title, children }: ChartFocusModalProps) {
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const modalContainerRef = useRef<HTMLDivElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  // Capture trigger element and handle Escape key
  useEffect(() => {
    if (isOpen) {
      previousFocusRef.current = document.activeElement as HTMLElement | null;
      // Focus close button after animation
      const timer = setTimeout(() => closeButtonRef.current?.focus(), 100);
      return () => clearTimeout(timer);
    } else if (previousFocusRef.current) {
      previousFocusRef.current.focus();
      previousFocusRef.current = null;
    }
  }, [isOpen]);

  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
        return;
      }

      // Focus trapping: cycle Tab/Shift+Tab within modal
      if (e.key === 'Tab' && modalContainerRef.current) {
        const focusable = modalContainerRef.current.querySelectorAll(FOCUSABLE_SELECTOR);
        if (focusable.length === 0) return;

        const first = focusable[0] as HTMLElement;
        const last = focusable[focusable.length - 1] as HTMLElement;

        if (e.shiftKey) {
          if (document.activeElement === first) {
            e.preventDefault();
            last.focus();
          }
        } else {
          if (document.activeElement === last) {
            e.preventDefault();
            first.focus();
          }
        }
      }
    },
    [onClose]
  );

  useEffect(() => {
    if (isOpen) {
      document.addEventListener('keydown', handleKeyDown);
      // Prevent body scroll
      document.body.style.overflow = 'hidden';
      return () => {
        document.removeEventListener('keydown', handleKeyDown);
        document.body.style.overflow = '';
      };
    }
  }, [isOpen, handleKeyDown]);

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          {/* Dark overlay */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.15 }}
            onClick={onClose}
            className="fixed inset-0 z-[var(--z-modal)] bg-black/80 backdrop-blur-sm"
            aria-hidden="true"
          />

          {/* Modal container */}
          <div
            ref={modalContainerRef}
            className="fixed inset-0 z-[var(--z-modal)] flex items-center justify-center p-4"
            role="dialog"
            aria-modal="true"
            aria-label={title}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              transition={{ duration: 0.15 }}
              className={clsx(
                'relative flex flex-col rounded-lg overflow-hidden',
                'bg-[var(--bg-secondary)] border border-[var(--border-primary)]',
                'shadow-2xl'
              )}
              style={{ width: '99vw', height: '95dvh' }}
            >
              {/* Title bar */}
              <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-primary)] bg-[var(--bg-tertiary)] flex-shrink-0">
                <h3 className="text-sm font-semibold text-[var(--text-primary)] truncate">
                  {title}
                </h3>
                <button
                  ref={closeButtonRef}
                  onClick={onClose}
                  className={clsx(
                    'p-1.5 rounded-md transition-colors',
                    'text-[var(--text-muted)] hover:text-[var(--text-primary)]',
                    'hover:bg-[var(--bg-primary)]',
                    'focus:outline-none focus:ring-2 focus:ring-emerald-500'
                  )}
                  aria-label="Close focus mode"
                >
                  <X className="h-5 w-5" />
                </button>
              </div>

              {/* Chart area - fills remaining space */}
              <div className="flex-1 overflow-hidden p-2">
                {children}
              </div>
            </motion.div>
          </div>
        </>
      )}
    </AnimatePresence>
  );
}
