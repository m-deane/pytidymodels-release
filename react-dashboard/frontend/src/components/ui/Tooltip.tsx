import { useState, useRef, useEffect, useLayoutEffect } from 'react';
import { createPortal } from 'react-dom';
import { clsx } from 'clsx';
import { HelpCircle, Info, AlertCircle } from 'lucide-react';

export interface TooltipProps {
  content: React.ReactNode;
  children: React.ReactNode;
  position?: 'top' | 'bottom' | 'left' | 'right';
  delay?: number;
  maxWidth?: number;
  className?: string;
}

type TooltipSide = NonNullable<TooltipProps['position']>;

/** Gap between the trigger and the tooltip, and between the tooltip and the viewport edge. */
const GAP = 8;

const OPPOSITE: Record<TooltipSide, TooltipSide> = {
  top: 'bottom',
  bottom: 'top',
  left: 'right',
  right: 'left',
};

interface Size {
  width: number;
  height: number;
}

/**
 * Where a tooltip of `size` goes for a trigger at `anchor`.
 *
 * It opens on the preferred side. When it does not fit there and fits on the
 * opposite side, it opens on the opposite side. It is then moved along the
 * other axis (and, when neither side has room, along its own) until it lies
 * inside the viewport.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function placeTooltip(
  anchor: Pick<DOMRect, 'top' | 'bottom' | 'left' | 'right' | 'width' | 'height'>,
  size: Size,
  preferred: TooltipSide,
  viewport: Size,
): { left: number; top: number; side: TooltipSide } {
  const room: Record<TooltipSide, number> = {
    top: anchor.top - GAP,
    bottom: viewport.height - anchor.bottom - GAP,
    left: anchor.left - GAP,
    right: viewport.width - anchor.right - GAP,
  };
  const needs = (side: TooltipSide) =>
    (side === 'top' || side === 'bottom' ? size.height : size.width) + GAP;
  const side =
    room[preferred] < needs(preferred) && room[OPPOSITE[preferred]] >= needs(OPPOSITE[preferred])
      ? OPPOSITE[preferred]
      : preferred;

  let left: number;
  let top: number;
  if (side === 'top' || side === 'bottom') {
    left = anchor.left + anchor.width / 2 - size.width / 2;
    top = side === 'top' ? anchor.top - GAP - size.height : anchor.bottom + GAP;
  } else {
    top = anchor.top + anchor.height / 2 - size.height / 2;
    left = side === 'left' ? anchor.left - GAP - size.width : anchor.right + GAP;
  }
  const clamp = (value: number, max: number) => Math.max(GAP, Math.min(value, max));
  return {
    left: clamp(left, viewport.width - GAP - size.width),
    top: clamp(top, viewport.height - GAP - size.height),
    side,
  };
}

export function Tooltip({
  content,
  children,
  position = 'top',
  delay = 200,
  maxWidth = 300,
  className,
}: TooltipProps) {
  const [anchor, setAnchor] = useState<DOMRect | null>(null);
  const [placement, setPlacement] = useState<{ left: number; top: number; side: TooltipSide } | null>(null);
  const triggerRef = useRef<HTMLDivElement>(null);
  const tooltipRef = useRef<HTMLDivElement>(null);
  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const showTooltip = () => {
    timeoutRef.current = setTimeout(() => {
      if (triggerRef.current) setAnchor(triggerRef.current.getBoundingClientRect());
    }, delay);
  };

  const hideTooltip = () => {
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
    }
    setAnchor(null);
    setPlacement(null);
  };

  useEffect(() => {
    return () => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
      }
    };
  }, []);

  // The tooltip is first rendered out of sight so its real size is known, then
  // placed. `offsetWidth` / `offsetHeight` ignore the entry animation's scale.
  useLayoutEffect(() => {
    const el = tooltipRef.current;
    if (!anchor || !el) return;
    setPlacement(
      placeTooltip(
        anchor,
        { width: el.offsetWidth, height: el.offsetHeight },
        position,
        { width: window.innerWidth, height: window.innerHeight },
      ),
    );
  }, [anchor, position]);

  const tooltipStyles = clsx(
    'fixed z-[var(--z-tooltip)] px-3 py-2 text-sm rounded-lg shadow-lg',
    'bg-[var(--bg-secondary)] text-[var(--text-primary)] border border-[var(--border-primary)] shadow-[var(--shadow-lg)]',
    placement && 'animate-in fade-in-0 zoom-in-95 duration-150',
    className
  );

  const positionStyles: React.CSSProperties = {
    // Never wider than the viewport, whatever `maxWidth` asks for.
    maxWidth: `min(${maxWidth}px, calc(100vw - ${2 * GAP}px))`,
    left: placement?.left ?? 0,
    top: placement?.top ?? 0,
    visibility: placement ? 'visible' : 'hidden',
  };

  return (
    <>
      <div
        ref={triggerRef}
        onMouseEnter={showTooltip}
        onMouseLeave={hideTooltip}
        onFocus={showTooltip}
        onBlur={hideTooltip}
        className="inline-flex"
      >
        {children}
      </div>
      {anchor &&
        createPortal(
          <div
            ref={tooltipRef}
            className={tooltipStyles}
            style={positionStyles}
            role="tooltip"
            data-side={placement?.side}
          >
            {content}
          </div>,
          document.body
        )}
    </>
  );
}

// ============================================
// Help Icon with Tooltip
// ============================================
export interface HelpTooltipProps {
  content: React.ReactNode;
  position?: 'top' | 'bottom' | 'left' | 'right';
  variant?: 'help' | 'info' | 'warning';
  size?: 'sm' | 'md' | 'lg';
}

export function HelpTooltip({
  content,
  position = 'top',
  variant = 'help',
  size = 'sm',
}: HelpTooltipProps) {
  const Icon = variant === 'info' ? Info : variant === 'warning' ? AlertCircle : HelpCircle;
  const sizeClass = size === 'sm' ? 'w-4 h-4' : size === 'md' ? 'w-5 h-5' : 'w-6 h-6';
  const colorClass =
    variant === 'warning'
      ? 'text-[var(--warning-text)] hover:text-[var(--warning-text)]'
      : variant === 'info'
      ? 'text-[var(--info-text)] hover:text-[var(--info-text)]'
      : 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]';

  return (
    <Tooltip content={content} position={position}>
      <button
        type="button"
        className={clsx('inline-flex items-center justify-center transition-colors', colorClass)}
        aria-label="Help"
      >
        <Icon className={sizeClass} />
      </button>
    </Tooltip>
  );
}

// ============================================
// Labeled Input with Help
// ============================================
export interface LabelWithHelpProps {
  label: string;
  help?: string;
  required?: boolean;
  children: React.ReactNode;
  className?: string;
}

export function LabelWithHelp({
  label,
  help,
  required,
  children,
  className,
}: LabelWithHelpProps) {
  return (
    <div className={clsx('space-y-1', className)}>
      <div className="flex items-center gap-1.5">
        <label className="text-sm font-medium text-[var(--text-secondary)]">
          {label}
          {required && <span className="text-[var(--destructive-text)] ml-0.5">*</span>}
        </label>
        {help && <HelpTooltip content={help} />}
      </div>
      {children}
    </div>
  );
}
