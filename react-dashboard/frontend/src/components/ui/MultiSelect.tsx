/**
 * Multi-Select Component
 * Dropdown with checkbox selection for multiple values
 */

import { useState, useRef, useEffect, useMemo } from 'react';
import { clsx } from 'clsx';
import { ChevronDown, Check, X, Search } from 'lucide-react';

export interface MultiSelectOption {
  label: string;
  value: string;
  disabled?: boolean;
}

export interface MultiSelectProps {
  label?: string;
  options: MultiSelectOption[];
  value: string[];
  onChange: (value: string[]) => void;
  placeholder?: string;
  maxDisplayed?: number;
  className?: string;
  disabled?: boolean;
  showSelectAll?: boolean;
  compact?: boolean;
  id?: string;
  'aria-label'?: string;
  'aria-describedby'?: string;
}

export function MultiSelect({
  label,
  options,
  value,
  onChange,
  placeholder = 'Select...',
  maxDisplayed = 3,
  className,
  disabled = false,
  showSelectAll = true,
  compact = false,
  id,
  'aria-label': ariaLabel,
  'aria-describedby': ariaDescribedBy,
}: MultiSelectProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [dropUp, setDropUp] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const selectId = id || label?.toLowerCase().replace(/\s+/g, '-');
  const listboxId = selectId ? `${selectId}-listbox` : undefined;

  // Filter options by search query
  const filteredOptions = useMemo(() => {
    if (!searchQuery) return options;
    const q = searchQuery.toLowerCase();
    return options.filter((o) => o.label.toLowerCase().includes(q) || o.value.toLowerCase().includes(q));
  }, [options, searchQuery]);

  // Focus search input when dropdown opens; detect viewport position
  useEffect(() => {
    if (isOpen) {
      if (searchInputRef.current) {
        searchInputRef.current.focus();
      }
      // Check if dropdown would overflow viewport bottom
      if (containerRef.current) {
        const rect = containerRef.current.getBoundingClientRect();
        const spaceBelow = window.innerHeight - rect.bottom;
        setDropUp(spaceBelow < 320); // 320px = max-h-80
      }
    } else {
      setSearchQuery('');
      setDropUp(false);
    }
  }, [isOpen]);

  // Close on outside click
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setIsOpen(false);
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const toggleOption = (optionValue: string) => {
    if (value.includes(optionValue)) {
      onChange(value.filter((v) => v !== optionValue));
    } else {
      onChange([...value, optionValue]);
    }
  };

  const selectAll = () => {
    const allValues = options.filter((o) => !o.disabled).map((o) => o.value);
    onChange(allValues);
  };

  const clearAll = () => {
    onChange([]);
  };

  const getDisplayText = () => {
    if (value.length === 0) return placeholder;
    if (value.length === options.length) return 'All selected';
    if (value.length <= maxDisplayed) {
      return value
        .map((v) => options.find((o) => o.value === v)?.label || v)
        .join(', ');
    }
    return `${value.length} selected`;
  };

  return (
    <div ref={containerRef} className={clsx('relative w-full', className)} role="group" aria-labelledby={selectId ? `${selectId}-label` : undefined}>
      {label && (
        <label
          id={selectId ? `${selectId}-label` : undefined}
          htmlFor={selectId}
          className="form-label mb-1 block text-sm font-medium text-[var(--on-surface-muted)]"
        >
          {label}
        </label>
      )}

      {/* Trigger Button */}
      <button
        type="button"
        id={selectId}
        onClick={() => !disabled && setIsOpen(!isOpen)}
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={isOpen}
        aria-controls={listboxId}
        aria-label={ariaLabel || (label ? `${label}, ${getDisplayText()}` : undefined)}
        aria-describedby={ariaDescribedBy}
        className={clsx(
          'form-control form-hit flex w-full items-center justify-between rounded-md border px-3 text-sm',
          compact ? 'py-1.5' : 'py-2',
          'bg-[var(--bg-tertiary)] text-[var(--text-primary)]',
          'focus:outline-none focus:ring-2 focus:ring-[var(--ring)] focus:border-transparent',
          'disabled:opacity-50 disabled:cursor-not-allowed',
          'transition-colors',
          'border-[var(--border-primary)]',
          isOpen && 'ring-2 ring-[var(--ring)]'
        )}
      >
        <span className={clsx(value.length === 0 && 'text-[var(--text-muted)]')}>
          {getDisplayText()}
        </span>
        <div className="flex items-center gap-1">
          {value.length > 0 && (
            <span
              role="button"
              tabIndex={0}
              onClick={(e) => {
                e.stopPropagation();
                clearAll();
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  e.stopPropagation();
                  clearAll();
                }
              }}
              aria-label="Clear all selections"
              // On touch and at phone width the clear target is 44px square;
              // the negative margins keep the trigger's own height unchanged.
              className="inline-flex items-center justify-center p-0.5 rounded hover:bg-[var(--bg-secondary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer max-sm:min-h-11 max-sm:min-w-11 max-sm:-my-3 max-sm:-mr-2 pointer-coarse:min-h-11 pointer-coarse:min-w-11 pointer-coarse:-my-3 pointer-coarse:-mr-2"
            >
              <X className="h-3 w-3" />
            </span>
          )}
          <ChevronDown
            className={clsx(
              'h-4 w-4 text-[var(--text-muted)] transition-transform',
              isOpen && 'rotate-180'
            )}
          />
        </div>
      </button>

      {/* Dropdown */}
      {isOpen && (
        <div
          id={listboxId}
          role="listbox"
          aria-multiselectable="true"
          aria-label={label || ariaLabel || 'Options'}
          className={clsx(
            'absolute z-[var(--z-dropdown)] w-full rounded-md border shadow-lg',
            'bg-[var(--bg-secondary)] border-[var(--border-primary)]',
            'max-h-80 overflow-auto',
            dropUp ? 'bottom-full mb-1' : 'top-full mt-1'
          )}
        >
          {/* Search input */}
          {options.length > 5 && (
            <div className="px-2 py-2 border-b border-[var(--border-primary)]">
              <div className="relative">
                <Search className="absolute left-2 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-[var(--text-muted)]" />
                <input
                  ref={searchInputRef}
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search..."
                  className="form-control w-full rounded border border-[var(--border-secondary)] bg-[var(--bg-tertiary)] py-1.5 pl-7 pr-2 text-xs text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-[var(--ring)]"
                  onClick={(e) => e.stopPropagation()}
                />
              </div>
            </div>
          )}

          {/* Select All / Clear */}
          {showSelectAll && filteredOptions.length > 1 && (
            <div className="flex items-center justify-between px-3 py-2 border-b border-[var(--border-primary)]">
              <button
                type="button"
                onClick={selectAll}
                className="form-hit text-xs text-[var(--accent-text)] hover:text-[var(--accent-text)]"
              >
                Select All
              </button>
              <button
                type="button"
                onClick={clearAll}
                className="form-hit text-xs text-[var(--text-muted)] hover:text-[var(--text-secondary)]"
              >
                Clear
              </button>
            </div>
          )}

          {/* Options */}
          {filteredOptions.length === 0 ? (
            <div className="px-3 py-2 text-sm text-[var(--text-muted)]">
              {searchQuery ? 'No matching options' : 'No options'}
            </div>
          ) : (
            filteredOptions.map((option) => {
              const isSelected = value.includes(option.value);
              return (
                <button
                  key={option.value}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  onClick={() => toggleOption(option.value)}
                  disabled={option.disabled}
                  className={clsx(
                    'form-hit flex w-full items-center gap-2 px-3 py-2 text-left text-sm',
                    'transition-colors',
                    isSelected
                      ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)]'
                      : 'text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)]',
                    option.disabled && 'opacity-50 cursor-not-allowed'
                  )}
                >
                  <div
                    className={clsx(
                      'w-4 h-4 rounded border flex items-center justify-center',
                      isSelected
                        ? 'bg-[var(--primary)] border-[var(--primary)]'
                        : 'border-[var(--border-secondary)]'
                    )}
                  >
                    {isSelected && <Check className="h-3 w-3 text-[var(--on-primary)]" />}
                  </div>
                  <span className="flex-1 truncate">{option.label}</span>
                </button>
              );
            })
          )}
        </div>
      )}
    </div>
  );
}

// ============================================
// Badge List for Selected Values
// ============================================

export interface SelectedBadgesProps {
  values: string[];
  options: MultiSelectOption[];
  onRemove: (value: string) => void;
  maxDisplayed?: number;
}

export function SelectedBadges({
  values,
  options,
  onRemove,
  maxDisplayed = 5,
}: SelectedBadgesProps) {
  if (values.length === 0) return null;

  const displayed = values.slice(0, maxDisplayed);
  const remaining = values.length - maxDisplayed;

  return (
    <div className="flex flex-wrap gap-1">
      {displayed.map((value) => {
        const label = options.find((o) => o.value === value)?.label || value;
        return (
          <span
            key={value}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]"
          >
            {label}
            <button
              type="button"
              onClick={() => onRemove(value)}
              aria-label={`Remove ${label}`}
              className="hover:text-[var(--accent-text)]"
            >
              <X className="h-3 w-3" />
            </button>
          </span>
        );
      })}
      {remaining > 0 && (
        <span className="px-2 py-0.5 rounded-full text-xs bg-[var(--bg-tertiary)] text-[var(--text-muted)]">
          +{remaining} more
        </span>
      )}
    </div>
  );
}
