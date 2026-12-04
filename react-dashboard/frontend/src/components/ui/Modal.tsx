import { Fragment, useEffect, useRef, useCallback, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { clsx } from 'clsx';
import { X } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { sheetSpring } from '../../motion/springs';

export interface ModalProps {
  isOpen: boolean;
  onClose: () => void;
  title?: string;
  size?: 'sm' | 'md' | 'lg' | 'xl' | 'fullscreen';
  children: ReactNode;
  footer?: ReactNode;
  closeOnOverlayClick?: boolean;
}

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function Modal({
  isOpen,
  onClose,
  title,
  size = 'md',
  children,
  footer,
  closeOnOverlayClick = true,
}: ModalProps) {
  const modalRef = useRef<HTMLDivElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  const sizes = {
    sm: 'max-w-md',
    md: 'max-w-lg',
    lg: 'max-w-2xl',
    xl: 'max-w-4xl',
    // H-P2-13: dvh, not vh — Safari's vh is the large viewport and clips under the toolbar.
    fullscreen: 'max-w-[95vw] max-h-[95dvh]',
  };

  // Focus trapping and auto-focus
  useEffect(() => {
    if (isOpen) {
      // Save the element that had focus before the modal opened
      previousFocusRef.current = document.activeElement as HTMLElement | null;

      // Auto-focus the first focusable element after animation
      const timer = setTimeout(() => {
        const focusable = modalRef.current?.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR);
        if (focusable && focusable.length > 0) {
          focusable[0].focus();
        }
      }, 50);

      return () => clearTimeout(timer);
    } else if (previousFocusRef.current) {
      // Restore focus to trigger element on close
      previousFocusRef.current.focus();
      previousFocusRef.current = null;
    }
  }, [isOpen]);

  // Handle keydown for Escape and focus trap
  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      if (!isOpen || !modalRef.current) return;

      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
        return;
      }

      if (e.key === 'Tab') {
        const focusable = modalRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR);
        if (focusable.length === 0) return;

        const first = focusable[0];
        const last = focusable[focusable.length - 1];

        if (e.shiftKey) {
          // Shift+Tab: wrap from first to last
          if (document.activeElement === first) {
            e.preventDefault();
            last.focus();
          }
        } else {
          // Tab: wrap from last to first
          if (document.activeElement === last) {
            e.preventDefault();
            first.focus();
          }
        }
      }
    },
    [isOpen, onClose]
  );

  useEffect(() => {
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [handleKeyDown]);

  // H-P0-11 / H-P1-70: portal to document.body so a backdrop-filter ancestor
  // (the Spatial Hub surfaces) cannot become the containing block for `fixed`.
  if (typeof document === 'undefined') return null;

  return createPortal(
    <AnimatePresence>
      {isOpen && (
        <Fragment>
          {/* Backdrop */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={closeOnOverlayClick ? onClose : undefined}
            transition={sheetSpring}
            className="fixed inset-0 z-[var(--z-modal)] bg-[var(--scrim)] backdrop-blur-sm"
            aria-hidden="true"
          />

          {/* Modal */}
          <div className="fixed inset-0 z-[var(--z-modal)] overflow-y-auto">
            <div className="overlay-safe-pad flex min-h-full items-center justify-center">
              <motion.div
                ref={modalRef}
                role="dialog"
                aria-modal="true"
                aria-label={title ? undefined : 'Dialog'}
                aria-labelledby={title ? 'modal-title' : undefined}
                initial={{ opacity: 0, scale: 0.96 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.96 }}
                transition={sheetSpring}
                className={clsx(
                  'glass-modal relative w-full rounded-[var(--radius-sheet,20px)]',
                  sizes[size]
                )}
              >
                {/* Header */}
                {title && (
                  <div className="flex items-center justify-between px-6 py-4 border-b border-[var(--border-primary)]">
                    <h2 id="modal-title" className="text-lg font-semibold text-[var(--text-primary)]">
                      {title}
                    </h2>
                    <button
                      type="button"
                      onClick={onClose}
                      aria-label="Close dialog"
                      className="shell-hit inline-flex items-center justify-center p-1 rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)] transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                    >
                      <X className="h-5 w-5" aria-hidden="true" />
                    </button>
                  </div>
                )}

                {/* Body */}
                <div
                  className={clsx(
                    'p-6',
                    size === 'fullscreen' && 'max-h-[calc(95dvh-10rem)] overflow-y-auto'
                  )}
                >
                  {children}
                </div>

                {/* Footer */}
                {footer && (
                  <div className="shell-toolbar flex items-center justify-end gap-3 px-6 py-4 border-t border-[var(--border-primary)]">
                    {footer}
                  </div>
                )}
              </motion.div>
            </div>
          </div>
        </Fragment>
      )}
    </AnimatePresence>,
    document.body,
  );
}
