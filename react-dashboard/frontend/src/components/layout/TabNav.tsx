import { clsx } from 'clsx';
import type { ReactNode } from 'react';

export interface Tab {
  id: string;
  label: string;
  icon?: ReactNode;
  disabled?: boolean;
}

export interface TabNavProps {
  tabs: Tab[];
  activeTab: string;
  onChange: (tabId: string) => void;
  variant?: 'default' | 'pills';
}

export function TabNav({
  tabs,
  activeTab,
  onChange,
  variant = 'default',
}: TabNavProps) {
  // Handle keyboard navigation for tabs
  const handleKeyDown = (e: React.KeyboardEvent, index: number) => {
    let newIndex: number | null = null;

    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
      e.preventDefault();
      newIndex = (index + 1) % tabs.length;
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
      e.preventDefault();
      newIndex = (index - 1 + tabs.length) % tabs.length;
    } else if (e.key === 'Home') {
      e.preventDefault();
      newIndex = 0;
    } else if (e.key === 'End') {
      e.preventDefault();
      newIndex = tabs.length - 1;
    }

    if (newIndex !== null && !tabs[newIndex].disabled) {
      onChange(tabs[newIndex].id);
      // Focus the new tab
      const tabButton = document.querySelector(`[data-tab-id="${tabs[newIndex].id}"]`) as HTMLButtonElement;
      tabButton?.focus();
    }
  };

  if (variant === 'pills') {
    return (
      <div
        className="flex gap-1 p-1 glass-chrome rounded-[var(--radius-lg)] overflow-x-auto"
        role="tablist"
        aria-label="Navigation tabs"
      >
        {tabs.map((tab, index) => (
          <button
            key={tab.id}
            data-tab-id={tab.id}
            onClick={() => !tab.disabled && onChange(tab.id)}
            onKeyDown={(e) => handleKeyDown(e, index)}
            disabled={tab.disabled}
            role="tab"
            aria-selected={activeTab === tab.id}
            tabIndex={activeTab === tab.id ? 0 : -1}
            className={clsx(
              'shell-tab flex items-center gap-2 px-3 sm:px-4 py-2 rounded-[var(--radius-md)] text-sm font-medium transition-colors whitespace-nowrap flex-shrink-0',
              'focus:outline-none focus:ring-2 focus:ring-[var(--ring)] focus:ring-inset',
              // ONE active language: --surface fill + --accent-text label (passes AA;
              // never white-on-emerald). Replaces the failing bg-emerald-500/text-white.
              activeTab === tab.id
                ? 'bg-[var(--surface)] text-[var(--accent-text)] shadow-[var(--shadow-sm)]'
                : 'text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] hover:[box-shadow:inset_0_0_0_999px_var(--state-overlay)]',
              tab.disabled && 'opacity-50 cursor-not-allowed'
            )}
          >
            {tab.icon && <span aria-hidden="true">{tab.icon}</span>}
            <span className="hidden sm:inline">{tab.label}</span>
            <span className="sr-only sm:hidden">{tab.label}</span>
          </button>
        ))}
      </div>
    );
  }

  return (
    <div className="border-b border-[var(--border)] overflow-x-auto">
      <nav
        className="flex gap-1 -mb-px min-w-max"
        role="tablist"
        aria-label="Navigation tabs"
      >
        {tabs.map((tab, index) => (
          <button
            key={tab.id}
            data-tab-id={tab.id}
            onClick={() => !tab.disabled && onChange(tab.id)}
            onKeyDown={(e) => handleKeyDown(e, index)}
            disabled={tab.disabled}
            role="tab"
            aria-selected={activeTab === tab.id}
            tabIndex={activeTab === tab.id ? 0 : -1}
            className={clsx(
              'shell-tab flex items-center gap-2 px-4 sm:px-6 py-3 text-sm font-medium transition-colors border-b-2 whitespace-nowrap',
              'focus:outline-none focus:ring-2 focus:ring-[var(--ring)] focus:ring-inset',
              // active underline: aurora gradient via tab-aurora-active class +
              // --accent-text label for AA contrast on both themes.
              activeTab === tab.id
                ? 'border-transparent tab-aurora-active text-[var(--accent-text)]'
                : 'border-transparent text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] hover:border-[var(--border-strong)]',
              tab.disabled && 'opacity-50 cursor-not-allowed'
            )}
          >
            {tab.icon && <span aria-hidden="true">{tab.icon}</span>}
            <span className="hidden sm:inline">{tab.label}</span>
            <span className="sr-only sm:hidden">{tab.label}</span>
          </button>
        ))}
      </nav>
    </div>
  );
}
