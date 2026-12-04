/**
 * Contextual Tooltip
 * Reusable tooltip that wraps any element with contextual help.
 * Appears on hover or on first visit (controlled by onboardingStore).
 * Supports dark/light themes and Framer Motion animations.
 */

import { useState, useRef, useEffect, useId } from 'react';
import { createPortal } from 'react-dom';
import { clsx } from 'clsx';
import { motion, AnimatePresence } from 'framer-motion';
import { useOnboardingStore } from '../../store/onboardingStore';

export type TooltipPlacement = 'top' | 'bottom' | 'left' | 'right';

export interface ContextualTooltipProps {
  /** Tooltip content text */
  content: string;
  /** Placement relative to the wrapped element */
  placement?: TooltipPlacement;
  /** Show automatically on first visit (uses onboarding store) */
  showOnFirstVisit?: boolean;
  /** Unique key for tracking first-visit dismissal */
  tooltipKey?: string;
  /** Max width of the tooltip in pixels */
  maxWidth?: number;
  /** Delay before showing on hover (ms) */
  delay?: number;
  /** The element to wrap */
  children: React.ReactNode;
  /** Additional className for the wrapper */
  className?: string;
}

export function ContextualTooltip({
  content,
  placement = 'top',
  showOnFirstVisit = false,
  tooltipKey,
  maxWidth = 280,
  delay = 300,
  children,
  className,
}: ContextualTooltipProps) {
  const tooltipId = useId();
  const [isHovered, setIsHovered] = useState(false);
  const [showFirstVisit, setShowFirstVisit] = useState(false);
  const [coords, setCoords] = useState({ x: 0, y: 0 });
  const triggerRef = useRef<HTMLDivElement>(null);
  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const { dismissedTooltips, dismissTooltip, hasSeenWizard } = useOnboardingStore();

  const key = tooltipKey || content;
  const isDismissed = dismissedTooltips.includes(key);

  // Show on first visit if enabled and not already dismissed
  useEffect(() => {
    if (showOnFirstVisit && hasSeenWizard && !isDismissed) {
      const timer = setTimeout(() => {
        setShowFirstVisit(true);
      }, 1000);

      // Auto-dismiss after 5 seconds
      const autoDismiss = setTimeout(() => {
        setShowFirstVisit(false);
        dismissTooltip(key);
      }, 6000);

      return () => {
        clearTimeout(timer);
        clearTimeout(autoDismiss);
      };
    }
  }, [showOnFirstVisit, hasSeenWizard, isDismissed, key, dismissTooltip]);

  // E8pointer: for 'left'/'right' placement, anchoring to the trigger's exact
  // vertical MIDPOINT is fine for a small icon/badge trigger, but several call
  // sites wrap an entire section (e.g. the whole Recipe Configuration
  // TieredSection, which can run 1000+ px tall once its catalog is populated).
  // A fixed-position bubble anchored to that midpoint would float deep into
  // the section's own interactive content below — and since `coords` is
  // computed once (not on scroll), it stays pinned there for the tooltip's
  // full 5s auto-visible window, overlapping and intercepting real clicks on
  // whatever catalog control ends up under that frozen viewport point. Cap the
  // offset so side-placed tooltips stay near the trigger's leading edge
  // (matching the "?" affordance callers place at the top of a section)
  // instead of drifting into the section body.
  const MAX_SIDE_ANCHOR_OFFSET = 24;

  const updatePosition = () => {
    if (triggerRef.current) {
      const rect = triggerRef.current.getBoundingClientRect();
      let x = rect.left + rect.width / 2;
      let y = rect.top;

      switch (placement) {
        case 'bottom':
          y = rect.bottom + 8;
          break;
        case 'left':
          x = rect.left - 8;
          y = rect.top + Math.min(rect.height / 2, MAX_SIDE_ANCHOR_OFFSET);
          break;
        case 'right':
          x = rect.right + 8;
          y = rect.top + Math.min(rect.height / 2, MAX_SIDE_ANCHOR_OFFSET);
          break;
        default: // top
          y = rect.top - 8;
      }

      setCoords({ x, y });
    }
  };

  const showTooltip = () => {
    timeoutRef.current = setTimeout(() => {
      updatePosition();
      setIsHovered(true);
    }, delay);
  };

  const hideTooltip = () => {
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
    }
    setIsHovered(false);
  };

  const handleDismissFirstVisit = () => {
    setShowFirstVisit(false);
    dismissTooltip(key);
  };

  // F-30: touch/click toggle. Touch devices fire no hover, so the help is
  // otherwise unreachable. Toggle the tooltip on tap and clear any pending
  // hover-show timeout so the two paths don't fight.
  const handleToggle = () => {
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
    }
    setIsHovered((prev) => {
      if (!prev) updatePosition();
      return !prev;
    });
  };

  // F-30: Escape-to-hide while the tooltip is open (mirrors dialog dismissal so
  // keyboard users aren't trapped with a stuck role="tooltip" popover).
  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape' && (isHovered || showFirstVisit)) {
      e.stopPropagation();
      hideTooltip();
      if (showFirstVisit) handleDismissFirstVisit();
    }
  };

  useEffect(() => {
    if (!showFirstVisit) return undefined;
    const frame = requestAnimationFrame(() => updatePosition());
    return () => cancelAnimationFrame(frame);
  }, [showFirstVisit]);

  useEffect(() => {
    return () => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
      }
    };
  }, []);

  const isVisible = isHovered || showFirstVisit;

  const positionStyles: React.CSSProperties = {
    maxWidth,
    ...(placement === 'top' && {
      left: coords.x,
      top: coords.y,
      transform: 'translate(-50%, -100%)',
    }),
    ...(placement === 'bottom' && {
      left: coords.x,
      top: coords.y,
      transform: 'translate(-50%, 0)',
    }),
    ...(placement === 'left' && {
      left: coords.x,
      top: coords.y,
      transform: 'translate(-100%, -50%)',
    }),
    ...(placement === 'right' && {
      left: coords.x,
      top: coords.y,
      transform: 'translate(0, -50%)',
    }),
  };

  return (
    <>
      <div
        ref={triggerRef}
        onMouseEnter={showTooltip}
        onMouseLeave={hideTooltip}
        onFocus={showTooltip}
        onBlur={hideTooltip}
        onClick={handleToggle}
        onKeyDown={handleKeyDown}
        // F-30: the wrapper itself is focusable so keyboard users (and the
        // Escape handler) work even when the wrapped node isn't a focusable
        // control. Marked as a button to expose the tap toggle to AT.
        tabIndex={0}
        role="button"
        aria-expanded={isVisible}
        aria-label={`Show help: ${content}`}
        className={clsx('w-full cursor-help', className)}
        aria-describedby={isVisible ? tooltipId : undefined}
      >
        {children}
      </div>
      <AnimatePresence>
        {isVisible &&
          createPortal(
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              transition={{ duration: 0.15 }}
              className={clsx(
                'fixed z-[var(--z-tooltip)] px-3 py-2 text-sm rounded-lg shadow-lg',
                'bg-[var(--bg-secondary)] text-[var(--text-primary)]',
                'border border-[var(--border-primary)]',
                showFirstVisit && 'border-[color-mix(in_srgb,var(--accent-text)_50%,transparent)]'
              )}
              style={positionStyles}
              id={tooltipId}
              role="tooltip"
              onClick={showFirstVisit ? handleDismissFirstVisit : undefined}
            >
              <p className="text-xs leading-relaxed">{content}</p>
              {showFirstVisit && (
                <p className="text-xs text-[var(--text-muted)] mt-1 italic">
                  Click to dismiss
                </p>
              )}
            </motion.div>,
            document.body
          )}
      </AnimatePresence>
    </>
  );
}
