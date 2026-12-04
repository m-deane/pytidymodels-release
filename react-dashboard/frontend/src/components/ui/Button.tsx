import { forwardRef, type ButtonHTMLAttributes } from 'react';
import { clsx } from 'clsx';
import { Loader2 } from 'lucide-react';

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'outline' | 'ghost' | 'danger';
  size?: 'sm' | 'md' | 'lg';
  loading?: boolean;
  leftIcon?: React.ReactNode;
  rightIcon?: React.ReactNode;
}

const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  (
    {
      className,
      variant = 'primary',
      size = 'md',
      loading = false,
      disabled,
      leftIcon,
      rightIcon,
      children,
      ...props
    },
    ref
  ) => {
    const baseStyles =
      'inline-flex items-center justify-center gap-2 rounded-[var(--radius-md)] font-medium focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-[var(--background)] focus:ring-[var(--ring)] disabled:opacity-50 disabled:cursor-not-allowed';

    const variants = {
      // emerald FILL + slate-900 on-primary (7.04:1) — never white-on-emerald
      primary:
        'bg-[var(--primary)] text-[var(--on-primary)] hover:bg-[var(--primary-hover)]',
      secondary:
        'bg-[var(--surface-2)] text-[var(--on-surface)] hover:bg-[var(--surface-2)] hover:[box-shadow:inset_0_0_0_999px_var(--state-overlay)]',
      // emerald as TEXT (--accent-text); on hover it becomes a fill with on-primary
      outline:
        'border border-[var(--primary)] text-[var(--accent-text)] bg-transparent hover:bg-[var(--primary)] hover:text-[var(--on-primary)]',
      ghost:
        'bg-transparent text-[var(--muted)] hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)]',
      danger:
        'bg-[var(--destructive)] text-[var(--on-destructive)] hover:[box-shadow:inset_0_0_0_999px_var(--state-overlay-strong)]',
    };

    const sizes = {
      sm: 'shell-btn-sm px-3 py-1.5 text-xs',
      md: 'shell-btn-md px-4 py-2 text-sm',
      lg: 'shell-btn-md px-6 py-3 text-base',
    };

    return (
      <button
        ref={ref}
        className={clsx(baseStyles, variants[variant], sizes[size], className)}
        disabled={disabled || loading}
        aria-disabled={disabled || loading}
        {...props}
      >
        {loading ? (
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
        ) : (
          leftIcon && <span className="flex-shrink-0" aria-hidden="true">{leftIcon}</span>
        )}
        {children}
        {!loading && rightIcon && (
          <span className="flex-shrink-0" aria-hidden="true">{rightIcon}</span>
        )}
      </button>
    );
  }
);

Button.displayName = 'Button';

export { Button };
