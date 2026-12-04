import { clsx } from 'clsx';
import type { ReactNode, CSSProperties } from 'react';

export interface BadgeProps {
  children: ReactNode;
  variant?: 'default' | 'success' | 'warning' | 'error' | 'info' | 'outline' | 'secondary';
  size?: 'sm' | 'md' | 'lg';
  removable?: boolean;
  onRemove?: () => void;
  className?: string;
  style?: CSSProperties;
}

const variantClasses = {
  default: 'bg-[var(--bg-tertiary)] text-[var(--text-primary)]',
  success:
    'bg-[color-mix(in_srgb,var(--success)_12%,transparent)] text-[var(--success-text)] border border-[color-mix(in_srgb,var(--success)_30%,transparent)]',
  warning:
    'bg-[color-mix(in_srgb,var(--warning)_12%,transparent)] text-[var(--warning-text)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]',
  error:
    'bg-[color-mix(in_srgb,var(--destructive)_12%,transparent)] text-[var(--destructive-text)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]',
  info:
    'bg-[color-mix(in_srgb,var(--info)_12%,transparent)] text-[var(--info-text)] border border-[color-mix(in_srgb,var(--info)_30%,transparent)]',
  outline: 'border border-[var(--border-secondary)] text-[var(--text-secondary)]',
  secondary:
    'bg-[color-mix(in_srgb,var(--series-4)_12%,transparent)] text-[color-mix(in_srgb,var(--series-4)_40%,var(--on-surface))] border border-[color-mix(in_srgb,var(--series-4)_30%,transparent)]',
};

const sizeClasses = {
  sm: 'px-1.5 py-0.5 text-xs',
  md: 'px-2 py-1 text-xs',
  lg: 'px-3 py-1.5 text-sm',
};

export function Badge({
  children,
  variant = 'default',
  size = 'md',
  removable = false,
  onRemove,
  className,
  style,
}: BadgeProps) {
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1 rounded-full font-medium',
        variantClasses[variant],
        sizeClasses[size],
        className
      )}
      style={style}
    >
      {children}
      {removable && (
        <button
          type="button"
          onClick={onRemove}
          className="ml-0.5 hover:bg-white/10 rounded-full p-0.5 transition-colors"
          aria-label="Remove"
        >
          <svg className="w-3 h-3" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M3 3l6 6M9 3l-6 6" />
          </svg>
        </button>
      )}
    </span>
  );
}

export interface StatusBadgeProps {
  status: 'pending' | 'running' | 'completed' | 'failed' | 'idle';
  size?: 'sm' | 'md' | 'lg';
  showDot?: boolean;
  className?: string;
}

const statusConfig = {
  pending: { label: 'Pending', variant: 'warning' as const, dotColor: 'bg-[var(--warning)]' },
  running: { label: 'Running', variant: 'info' as const, dotColor: 'bg-[var(--info)] animate-pulse' },
  completed: { label: 'Completed', variant: 'success' as const, dotColor: 'bg-[var(--success)]' },
  failed: { label: 'Failed', variant: 'error' as const, dotColor: 'bg-[var(--destructive)]' },
  idle: { label: 'Idle', variant: 'outline' as const, dotColor: 'bg-[var(--text-muted)]' },
};

export function StatusBadge({
  status,
  size = 'md',
  showDot = true,
  className,
}: StatusBadgeProps) {
  const config = statusConfig[status];

  return (
    <Badge variant={config.variant} size={size} className={className}>
      {showDot && (
        <span className={clsx('w-1.5 h-1.5 rounded-full', config.dotColor)} />
      )}
      {config.label}
    </Badge>
  );
}
