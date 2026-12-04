import { forwardRef, type SelectHTMLAttributes } from 'react';
import { clsx } from 'clsx';
import { ChevronDown } from 'lucide-react';

export interface SelectOption {
  label: string;
  value: string | number;
  disabled?: boolean;
}

export interface SelectProps
  extends Omit<SelectHTMLAttributes<HTMLSelectElement>, 'onChange'> {
  label?: string;
  error?: string;
  options: SelectOption[];
  placeholder?: string;
  onChange?: (value: string) => void;
}

const Select = forwardRef<HTMLSelectElement, SelectProps>(
  (
    {
      className,
      label,
      error,
      options,
      placeholder,
      onChange,
      value,
      id,
      'aria-label': ariaLabel,
      ...props
    },
    ref
  ) => {
    const selectId = id || label?.toLowerCase().replace(/\s+/g, '-');
    const errorId = error ? `${selectId}-error` : undefined;
    // Accessible name (WCAG 4.1.2 / select-name): a visible <label> names the
    // control when `label` is set. Otherwise use the caller's aria-label, falling
    // back to the placeholder or the first option's text (which describes what the
    // control selects) so a label-less <Select> is never left without a name.
    const computedAriaLabel = label
      ? undefined
      : (ariaLabel ?? placeholder ?? options[0]?.label);

    return (
      <div className="w-full">
        {label && (
          <label
            htmlFor={selectId}
            className="form-label mb-1 block text-sm font-medium text-[var(--on-surface-muted)]"
          >
            {label}
          </label>
        )}
        <div className="relative">
          <select
            ref={ref}
            id={selectId}
            value={value}
            onChange={(e) => onChange?.(e.target.value)}
            aria-label={computedAriaLabel}
            aria-invalid={error ? 'true' : undefined}
            aria-describedby={errorId}
            className={clsx(
              'form-control form-hit w-full appearance-none cursor-pointer rounded-md border px-3 py-2 text-sm',
              'bg-[var(--bg-tertiary)] text-[var(--text-primary)]',
              'focus:outline-none focus:ring-2 focus:border-transparent',
              'disabled:opacity-50 disabled:cursor-not-allowed',
              'transition-colors pr-10',
              error
                ? 'border-[var(--destructive)] focus:ring-[var(--destructive)]'
                : 'border-[var(--border-primary)] focus:ring-[var(--ring)]',
              className
            )}
            {...props}
          >
            {placeholder && (
              <option value="" disabled>
                {placeholder}
              </option>
            )}
            {options.map((option) => (
              <option
                key={option.value}
                value={option.value}
                disabled={option.disabled}
              >
                {option.label}
              </option>
            ))}
          </select>
          <ChevronDown className="absolute right-3 top-1/2 -translate-y-1/2 h-4 w-4 text-[var(--text-muted)] pointer-events-none" aria-hidden="true" />
        </div>
        {error && (
          <p id={errorId} role="alert" className="mt-1 text-xs text-[var(--destructive-text)]">
            {error}
          </p>
        )}
      </div>
    );
  }
);

Select.displayName = 'Select';

export { Select };
