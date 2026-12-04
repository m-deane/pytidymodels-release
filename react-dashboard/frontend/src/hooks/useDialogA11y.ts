/**
 * useDialogA11y — shared accessible-dialog behaviour for the hand-rolled
 * overlays (wizard / config / shortcuts / filter drawer) that do not route
 * through `<Modal>` (roadmap Phase 4 #6, doc 04 §1.3/§1.7).
 *
 * Returns a ref to attach to the dialog panel and wires:
 *   - focus trap (Tab / Shift+Tab cycle within the panel),
 *   - focus restore (returns focus to the trigger element on close),
 *   - Escape-to-close (capture phase so it beats the app keyboard-shortcut
 *     listener, mirroring the existing GlobalFilterDrawer behaviour),
 *   - auto-focus of the first focusable element on open.
 *
 * The consumer still renders `role="dialog" aria-modal="true"` + an
 * aria-label/aria-labelledby on the same element the ref is attached to.
 */
import { useCallback, useEffect, useRef } from 'react';

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

export interface UseDialogA11yOptions {
  /** Whether the dialog is currently open. */
  isOpen: boolean;
  /** Close handler invoked on Escape. */
  onClose: () => void;
  /** Disable the Escape handler (e.g. when a nested layer owns it). */
  closeOnEscape?: boolean;
}

export function useDialogA11y<T extends HTMLElement = HTMLDivElement>({
  isOpen,
  onClose,
  closeOnEscape = true,
}: UseDialogA11yOptions) {
  const dialogRef = useRef<T>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  // Save the trigger element + auto-focus the panel on open; restore focus on
  // close OR unmount (so conditionally-unmounted overlays still return focus).
  useEffect(() => {
    if (!isOpen) {
      // Closed without unmounting (isOpen flipped while still mounted).
      if (previousFocusRef.current) {
        previousFocusRef.current.focus();
        previousFocusRef.current = null;
      }
      return undefined;
    }

    previousFocusRef.current = document.activeElement as HTMLElement | null;
    const timer = setTimeout(() => {
      const node = dialogRef.current;
      if (!node) return;
      const focusable = node.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR);
      if (focusable.length > 0) {
        focusable[0].focus();
      } else {
        // No focusable child — focus the panel itself so SR users land inside.
        node.focus();
      }
    }, 50);

    return () => {
      clearTimeout(timer);
      // Restore focus to the trigger when the dialog unmounts while open.
      if (previousFocusRef.current) {
        previousFocusRef.current.focus();
        previousFocusRef.current = null;
      }
    };
  }, [isOpen]);

  // Escape + Tab trap. Capture phase so Escape is consumed before the app-level
  // keyboard-shortcut listener fires an unrelated navigation action.
  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      const node = dialogRef.current;
      if (!isOpen || !node) return;

      if (e.key === 'Escape' && closeOnEscape) {
        e.stopPropagation();
        e.preventDefault();
        onClose();
        return;
      }

      if (e.key === 'Tab') {
        // Filter to genuinely-tabbable elements. `offsetParent` is unreliable
        // for position:fixed panels (and is always null in jsdom), so detect
        // hidden elements via aria-hidden / hidden / negative tabindex instead.
        const focusable = Array.from(
          node.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)
        ).filter(
          (el) =>
            !el.hasAttribute('hidden') &&
            el.getAttribute('aria-hidden') !== 'true' &&
            el.tabIndex !== -1
        );
        if (focusable.length === 0) {
          // Keep focus inside the empty dialog.
          e.preventDefault();
          node.focus();
          return;
        }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey) {
          if (document.activeElement === first || !node.contains(document.activeElement)) {
            e.preventDefault();
            last.focus();
          }
        } else if (document.activeElement === last || !node.contains(document.activeElement)) {
          e.preventDefault();
          first.focus();
        }
      }
    },
    [isOpen, onClose, closeOnEscape]
  );

  useEffect(() => {
    if (!isOpen) return undefined;
    document.addEventListener('keydown', handleKeyDown, true);
    return () => document.removeEventListener('keydown', handleKeyDown, true);
  }, [isOpen, handleKeyDown]);

  return { dialogRef };
}

export default useDialogA11y;
