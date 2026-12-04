import { clsx } from 'clsx';

export interface SwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label?: string;
  disabled?: boolean;
  size?: 'sm' | 'md' | 'lg';
  className?: string;
  'aria-label'?: string;
}

export function Switch({
  checked,
  onChange,
  label,
  disabled = false,
  size = 'md',
  className,
  'aria-label': ariaLabel,
}: SwitchProps) {
  const sizes = {
    sm: { track: 'w-8 h-4', thumb: 'h-3 w-3', translate: 'translate-x-4' },
    md: { track: 'w-11 h-6', thumb: 'h-5 w-5', translate: 'translate-x-5' },
    lg: { track: 'w-14 h-7', thumb: 'h-6 w-6', translate: 'translate-x-7' },
  };

  const s = sizes[size];

  return (
    <label
      className={clsx(
        'inline-flex items-center gap-2',
        disabled && 'opacity-50 cursor-not-allowed',
        !disabled && 'cursor-pointer',
        className
      )}
      onClick={(e) => e.stopPropagation()}
    >
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={ariaLabel}
        disabled={disabled}
        onClick={(e) => { e.stopPropagation(); if (!disabled) onChange(!checked); }}
        className={clsx(
          'form-switch-hit relative inline-flex shrink-0 items-center justify-center',
          'focus:outline-none focus:ring-2 focus:ring-[var(--ring)] focus:ring-offset-2 focus:ring-offset-[var(--bg-primary)]',
        )}
      >
        <span
          className={clsx(
            'pointer-events-none inline-flex rounded-full border-2 border-transparent',
            'transition-colors duration-200 ease-in-out',
            s.track,
            checked ? 'bg-[var(--primary)]' : 'bg-[var(--bg-tertiary)]',
          )}
        >
          <span
            className={clsx(
              'pointer-events-none inline-block rounded-full bg-white shadow-lg ring-0',
              'transition duration-200 ease-in-out',
              s.thumb,
              checked ? s.translate : 'translate-x-0',
            )}
          />
        </span>
      </button>
      {label && (
        <span className="text-sm text-[var(--text-primary)]">{label}</span>
      )}
    </label>
  );
}
