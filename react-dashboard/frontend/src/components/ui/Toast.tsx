import { useEffect, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { motion, AnimatePresence } from 'framer-motion';
import { sheetSpring } from '../../motion/springs';
import { X, CheckCircle, AlertCircle, AlertTriangle, Info } from 'lucide-react';
import { defaultDuration, useToastStore, type Toast } from './toastStore';

// Tint backgrounds + borders + icon colours derived from the theme-aware status
// roles (--success / --destructive / --warning / --info) via color-mix, so the
// toast palette tracks the active theme instead of hard-coded Tailwind literals.
const toastConfig = {
  success: {
    icon: CheckCircle,
    className:
      'border-l-[3px] border-l-[var(--success)] bg-[color-mix(in_srgb,var(--success)_18%,var(--surface))] border-[color-mix(in_srgb,var(--success)_35%,var(--border))]',
    iconClassName: 'text-[var(--success-text)]',
  },
  error: {
    icon: AlertCircle,
    className:
      'border-l-[3px] border-l-[var(--destructive)] bg-[color-mix(in_srgb,var(--destructive)_18%,var(--surface))] border-[color-mix(in_srgb,var(--destructive)_35%,var(--border))]',
    iconClassName: 'text-[var(--destructive-text)]',
  },
  warning: {
    icon: AlertTriangle,
    className:
      'border-l-[3px] border-l-[var(--warning)] bg-[color-mix(in_srgb,var(--warning)_18%,var(--surface))] border-[color-mix(in_srgb,var(--warning)_35%,var(--border))]',
    iconClassName: 'text-[var(--warning-text)]',
  },
  info: {
    icon: Info,
    className:
      'border-l-[3px] border-l-[var(--info)] bg-[color-mix(in_srgb,var(--info)_18%,var(--surface))] border-[color-mix(in_srgb,var(--info)_35%,var(--border))]',
    iconClassName: 'text-[var(--info-text)]',
  },
};

interface ToastItemProps {
  toast: Toast;
  /** The store's own remover: a stable reference, so a render of the parent
   *  never restarts the dismiss timer. */
  onDismiss: (id: string) => void;
}

function ToastItem({ toast, onDismiss }: ToastItemProps) {
  const config = toastConfig[toast.type];
  const Icon = config.icon;
  const { id } = toast;
  const count = toast.count ?? 1;

  // Per-toast auto-dismiss timer that pauses while the toast is hovered or
  // focused (WCAG 2.2.1 — users can extend the time to read it). Error toasts
  // default to sticky (duration 0). The remaining time is preserved across
  // pause/resume so hovering does not reset the full countdown. Raising the
  // same message again (count goes up) starts the full time over.
  const duration = toast.duration ?? defaultDuration(toast.type);
  const remainingRef = useRef(duration);
  const startRef = useRef<number>(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const timedRef = useRef({ count, duration });
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    if (timedRef.current.count !== count || timedRef.current.duration !== duration) {
      timedRef.current = { count, duration };
      remainingRef.current = duration;
    }
    if (duration <= 0 || paused) return undefined; // sticky, or held by the reader
    startRef.current = Date.now();
    timerRef.current = setTimeout(() => onDismiss(id), remainingRef.current);
    return () => {
      if (timerRef.current) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
        remainingRef.current = Math.max(0, remainingRef.current - (Date.now() - startRef.current));
      }
    };
  }, [paused, duration, count, id, onDismiss]);

  const pause = () => setPaused(true);
  const resume = () => setPaused(false);

  return (
    <motion.div
      // Errors are announced assertively (interrupt), others politely.
      role={toast.type === 'error' ? 'alert' : 'status'}
      aria-live={toast.type === 'error' ? 'assertive' : 'polite'}
      initial={{ opacity: 0, y: -8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -8 }}
      transition={sheetSpring}
      onMouseEnter={pause}
      onMouseLeave={resume}
      onFocus={pause}
      onBlur={resume}
      className={clsx(
        // e4 popover elevation (--shadow-xl) so toasts read above modals
        'px-3 py-2 rounded-[var(--radius-lg)] border shadow-[var(--shadow-xl)]',
        config.className
      )}
    >
      <div className="flex items-center gap-2">
        <Icon className={clsx('w-4 h-4 flex-shrink-0', config.iconClassName)} aria-hidden="true" />
        <p className="min-w-0 flex-1 text-sm font-medium leading-5 text-[var(--on-surface)]">
          {toast.title}
        </p>
        {count > 1 && (
          <span
            data-testid="toast-count"
            aria-label={`Raised ${count} times`}
            className="flex-shrink-0 rounded-full border border-[var(--border)] px-1.5 text-xs leading-4 tabular-nums text-[var(--on-surface-muted)]"
          >
            x{count}
          </span>
        )}
        <button
          type="button"
          onClick={() => onDismiss(id)}
          className="shell-hit inline-flex flex-shrink-0 items-center justify-center p-0.5 rounded-[var(--radius-sm)] hover:[box-shadow:inset_0_0_0_999px_var(--state-overlay)] transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
          aria-label="Dismiss notification"
        >
          <X className="w-4 h-4" />
        </button>
      </div>
      {(toast.message || toast.action) && (
        <div className="pl-6">
          {toast.message && (
            <p className="text-xs leading-4 text-[var(--on-surface-muted)] break-words">
              {toast.message}
            </p>
          )}
          {toast.action && (
            <button
              type="button"
              onClick={() => {
                toast.action?.onClick();
                onDismiss(id);
              }}
              className="mt-1 text-xs font-medium text-[var(--accent-text)] underline-offset-2 hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
            >
              {toast.action.label}
            </button>
          )}
        </div>
      )}
    </motion.div>
  );
}

/** Cards shown at once. Older ones wait behind the "more" row; none is dropped. */
const MAX_VISIBLE_TOASTS = 3;

export interface ToastContainerProps {
  position?: 'top-right' | 'top-left' | 'bottom-right' | 'bottom-left' | 'top-center' | 'bottom-center';
  className?: string;
}

const positionClasses = {
  'top-right': 'toast-safe-top toast-safe-right',
  'top-left': 'toast-safe-top toast-safe-left',
  'bottom-right': 'toast-safe-bottom toast-safe-right',
  'bottom-left': 'toast-safe-bottom toast-safe-left',
  'top-center': 'toast-safe-top left-1/2 -translate-x-1/2',
  'bottom-center': 'toast-safe-bottom left-1/2 -translate-x-1/2',
};

export function ToastContainer({
  position = 'top-right',
  className,
}: ToastContainerProps) {
  const toasts = useToastStore((state) => state.toasts);
  const removeToast = useToastStore((state) => state.removeToast);
  const clearToasts = useToastStore((state) => state.clearToasts);
  const shown = toasts.slice(-MAX_VISIBLE_TOASTS);
  const waiting = toasts.length - shown.length;

  return (
    <div
      // Notifications landmark; new toasts are announced via each item's
      // aria-live. The region itself is polite so SR users can navigate to it.
      role="region"
      aria-label="Notifications"
      aria-live="polite"
      className={clsx(
        // --z-toast (60) sits ABOVE an open modal (--z-modal 50)
        'fixed z-[var(--z-toast)] flex flex-col gap-2 toast-safe-width pointer-events-none',
        positionClasses[position],
        className
      )}
    >
      <AnimatePresence mode="popLayout">
        {shown.map((t) => (
          <div key={t.id} className="pointer-events-auto">
            <ToastItem toast={t} onDismiss={removeToast} />
          </div>
        ))}
      </AnimatePresence>
      {waiting > 0 && (
        <div
          data-testid="toast-overflow"
          className="pointer-events-auto flex items-center justify-between gap-2 rounded-[var(--radius-lg)] border border-[var(--border)] bg-[var(--surface)] px-3 py-1 text-xs text-[var(--on-surface-muted)] shadow-[var(--shadow-xl)]"
        >
          <span>{waiting} more</span>
          <button
            type="button"
            onClick={clearToasts}
            className="shell-hit inline-flex items-center justify-center rounded-[var(--radius-sm)] px-1 font-medium text-[var(--accent-text)] underline-offset-2 hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
          >
            Dismiss all
          </button>
        </div>
      )}
    </div>
  );
}
