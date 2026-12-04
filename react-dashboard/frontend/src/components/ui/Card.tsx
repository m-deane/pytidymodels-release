import { useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

// F-18: single source of truth for the card-header treatment. Both the
// `title`-prop fast path (Card) and the composable <CardHeader> child render
// the same bezelled, aurora-edged, bottom-bordered surface so the two header
// systems can never drift apart. Layout-specific classes (gap, justify) are
// supplied by each call site on top of this shared base.
const CARD_HEADER_SURFACE =
  'bg-transparent text-[var(--on-surface)] ' +
  'border-b border-[var(--border)] card-header-aurora bezel';
const CARD_HEADER_PADDING = 'px-4 py-3';
const CARD_HEADER_BASE = `${CARD_HEADER_PADDING} ${CARD_HEADER_SURFACE}`;

export interface CardProps {
  title?: string;
  subtitle?: string;
  collapsible?: boolean;
  defaultCollapsed?: boolean;
  headerActions?: ReactNode;
  className?: string;
  headerClassName?: string;
  bodyClassName?: string;
  children: ReactNode;
}

export function Card({
  title,
  subtitle,
  collapsible = false,
  defaultCollapsed = false,
  headerActions,
  className,
  headerClassName,
  bodyClassName,
  children,
}: CardProps) {
  const [isCollapsed, setIsCollapsed] = useState(defaultCollapsed);

  const toggleCollapse = () => {
    if (collapsible) {
      setIsCollapsed(!isCollapsed);
    }
  };

  return (
    <div
      className={clsx(
        'rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)]',
        'shadow-[var(--shadow-md)]',
        className
      )}
    >
      {title && (
        <div
          className={clsx(
            CARD_HEADER_BASE,
            'flex items-center justify-between font-semibold text-sm',
            collapsible && 'cursor-pointer focus:outline-none focus:ring-2 focus:ring-inset focus:ring-[var(--ring)]',
            headerClassName
          )}
          onClick={toggleCollapse}
          onKeyDown={(e) => {
            if (collapsible && (e.key === 'Enter' || e.key === ' ')) {
              e.preventDefault();
              toggleCollapse();
            }
          }}
          role={collapsible ? 'button' : undefined}
          tabIndex={collapsible ? 0 : undefined}
          aria-expanded={collapsible ? !isCollapsed : undefined}
        >
          <div className="flex items-center gap-2">
            <span>{title}</span>
            {subtitle && (
              <span className="text-xs font-normal opacity-80">{subtitle}</span>
            )}
          </div>
          <div className="flex items-center gap-2">
            {headerActions}
            {collapsible && (
              <span aria-hidden="true">
                {isCollapsed ? (
                  <ChevronDown className="h-4 w-4" />
                ) : (
                  <ChevronUp className="h-4 w-4" />
                )}
              </span>
            )}
          </div>
        </div>
      )}
      <AnimatePresence initial={false}>
        {(!collapsible || !isCollapsed) && (
          <motion.div
            initial={collapsible ? { height: 0, opacity: 0 } : false}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
          >
            <div className={clsx('p-4', bodyClassName)}>{children}</div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

// Composable Card components for more flexibility
export interface CardHeaderProps {
  children: ReactNode;
  className?: string;
  onClick?: () => void;
  /**
   * For a header that opens and closes its card: whether the card is open.
   * With `onClick`, the header row is then a real `<button>` that reports the
   * state (`aria-expanded`), so it is reached with Tab and worked with Enter
   * or Space. `children` go inside that button and must not hold controls of
   * their own; pass those as `actions`.
   */
  expanded?: boolean;
  /** Controls shown at the end of an expandable header, outside its button. */
  actions?: ReactNode;
}

export function CardHeader({ children, className, onClick, expanded, actions }: CardHeaderProps) {
  if (onClick && expanded !== undefined) {
    return (
      <div
        className={clsx(CARD_HEADER_SURFACE, 'flex items-center font-semibold text-sm', className)}
      >
        <button
          type="button"
          onClick={onClick}
          aria-expanded={expanded}
          className={clsx(
            CARD_HEADER_PADDING,
            'flex min-w-0 flex-1 items-center gap-2 text-left font-semibold cursor-pointer',
            'focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[var(--ring)]',
          )}
        >
          {children}
        </button>
        {actions && <div className="flex shrink-0 items-center gap-2 pr-4">{actions}</div>}
      </div>
    );
  }
  return (
    <div
      className={clsx(
        CARD_HEADER_BASE,
        // Composable headers default to a semibold-text label row that matches
        // the title-prop path's weight, so visually the two systems are one.
        'flex items-center gap-2 font-semibold text-sm',
        onClick &&
          'cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[var(--ring)]',
        className
      )}
      onClick={onClick}
      // A clickable header without `expanded` may hold controls of its own, so
      // it stays a div: it takes focus and answers Enter and Space itself, and
      // leaves the keys of the controls inside it alone.
      role={onClick ? 'button' : undefined}
      tabIndex={onClick ? 0 : undefined}
      onKeyDown={
        onClick
          ? (e) => {
              if (e.target !== e.currentTarget) return;
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onClick();
              }
            }
          : undefined
      }
    >
      {children}
    </div>
  );
}

export interface CardContentProps {
  children: ReactNode;
  className?: string;
}

export function CardContent({ children, className }: CardContentProps) {
  return <div className={clsx('p-4', className)}>{children}</div>;
}

export interface SimpleCardProps {
  className?: string;
  children: ReactNode;
}

export function SimpleCard({ className, children }: SimpleCardProps) {
  return (
    <div
      className={clsx(
        'rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)]',
        'shadow-[var(--shadow-md)] p-4',
        className
      )}
    >
      {children}
    </div>
  );
}
