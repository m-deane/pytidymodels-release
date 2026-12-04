import { clsx } from 'clsx';

export interface SpinnerProps {
  size?: 'sm' | 'md' | 'lg' | 'xl';
  className?: string;
}

const sizeClasses = {
  sm: 'w-4 h-4 border-2',
  md: 'w-6 h-6 border-2',
  lg: 'w-8 h-8 border-3',
  xl: 'w-12 h-12 border-4',
};

/**
 * Spinner uses `border-[var(--primary)]` for the ring and `border-t-transparent`
 * for the gap — matching the semantic token (emerald-500 dark / emerald-600 light).
 *
 * Reduced-motion: the global `*` block in index.css sets
 * `animation-duration: 0.01ms !important; animation-iteration-count: 1 !important;`
 * which stops the spin. We additionally pass `aria-label="Loading"` so screen
 * readers always announce the indicator regardless of motion preference.
 */
export function Spinner({ size = 'md', className }: SpinnerProps) {
  return (
    <div
      className={clsx(
        'spinner animate-spin rounded-full border-[var(--primary)] border-t-transparent',
        sizeClasses[size],
        className
      )}
      role="status"
      aria-label="Loading"
    />
  );
}

export interface LoadingOverlayProps {
  message?: string;
  fullScreen?: boolean;
  className?: string;
}

export function LoadingOverlay({
  message = 'Loading...',
  fullScreen = false,
  className,
}: LoadingOverlayProps) {
  return (
    <div
      className={clsx(
        'flex flex-col items-center justify-center gap-3 bg-[var(--bg-primary)]/80 backdrop-blur-sm',
        fullScreen ? 'fixed inset-0 z-[var(--z-modal)]' : 'absolute inset-0',
        className
      )}
    >
      <Spinner size="lg" />
      {message && (
        <p className="text-sm text-[var(--text-secondary)]">{message}</p>
      )}
    </div>
  );
}
