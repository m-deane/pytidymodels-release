/**
 * Language Switcher Component
 *
 * Dropdown component for switching between available languages
 * Persists selection to localStorage via i18next
 */

import { useCallback, useEffect, useState } from 'react';
import { clsx } from 'clsx';
import { Languages, Check, ChevronDown } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { useTranslation } from '../hooks/useTranslation';
import { LANGUAGES, type LanguageCode } from '../i18n';

export interface LanguageSwitcherProps {
  variant?: 'dropdown' | 'compact' | 'inline';
  className?: string;
  showLabel?: boolean;
}

/**
 * Language Switcher Component
 * Provides a dropdown to switch between available languages
 */
export function LanguageSwitcher({
  variant = 'dropdown',
  className,
  showLabel = true,
}: LanguageSwitcherProps) {
  const { currentLanguage, changeLanguage } = useTranslation();
  const [isOpen, setIsOpen] = useState(false);
  const language = ((currentLanguage as LanguageCode) || 'en');
  const [selectedLang, setSelectedLang] = useState<LanguageCode>(language);
  const [prevLanguage, setPrevLanguage] = useState(language);
  if (language !== prevLanguage) {
    setPrevLanguage(language);
    setSelectedLang(language);
  }

  const handleLanguageChange = useCallback(
    async (langCode: LanguageCode) => {
      setSelectedLang(langCode);
      await changeLanguage(langCode);
      setIsOpen(false);

      // Announce language change to screen readers
      const announcement = `Language changed to ${LANGUAGES[langCode].name}`;
      const liveRegion = document.getElementById('live-announcements');
      if (liveRegion) {
        liveRegion.textContent = announcement;
      }
    },
    [changeLanguage]
  );

  // Close dropdown when clicking outside
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      const target = event.target as HTMLElement;
      if (!target.closest('.language-switcher')) {
        setIsOpen(false);
      }
    };

    if (isOpen) {
      document.addEventListener('mousedown', handleClickOutside);
      return () => document.removeEventListener('mousedown', handleClickOutside);
    }
  }, [isOpen]);

  // Compact variant (icon only)
  if (variant === 'compact') {
    return (
      <div className={clsx('language-switcher relative', className)}>
        <button
          onClick={() => setIsOpen(!isOpen)}
          className={clsx(
            'flex items-center gap-2 px-3 py-2 rounded-lg transition-colors',
            'bg-white/10 hover:bg-white/20 text-white',
            'focus:outline-none focus:ring-2 focus:ring-[var(--ring)]'
          )}
          aria-label="Select language"
          aria-expanded={isOpen}
          aria-haspopup="true"
        >
          <span className="text-lg" aria-hidden="true">
            {LANGUAGES[selectedLang].flag}
          </span>
          <ChevronDown
            className={clsx(
              'w-4 h-4 transition-transform',
              isOpen && 'rotate-180'
            )}
            aria-hidden="true"
          />
        </button>

        <AnimatePresence>
          {isOpen && (
            <motion.div
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.15 }}
              className={clsx(
                'absolute right-0 top-full mt-2 z-[var(--z-dropdown)]',
                'min-w-[180px] rounded-lg shadow-lg',
                'bg-[var(--bg-secondary)] border border-[var(--border-primary)]',
                'py-1'
              )}
              role="menu"
            >
              {Object.entries(LANGUAGES).map(([code, lang]) => (
                <button
                  key={code}
                  onClick={() => handleLanguageChange(code as LanguageCode)}
                  className={clsx(
                    'w-full flex items-center justify-between gap-3 px-4 py-2.5',
                    'text-left text-sm transition-colors',
                    'hover:bg-[var(--bg-tertiary)]',
                    selectedLang === code
                      ? 'text-[var(--accent-text)] bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)]'
                      : 'text-[var(--text-primary)]'
                  )}
                  role="menuitem"
                >
                  <span className="flex items-center gap-2">
                    <span className="text-lg" aria-hidden="true">
                      {lang.flag}
                    </span>
                    <span>{lang.name}</span>
                  </span>
                  {selectedLang === code && (
                    <Check className="w-4 h-4 text-[var(--accent-text)]" aria-hidden="true" />
                  )}
                </button>
              ))}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    );
  }

  // Inline variant (simple select)
  if (variant === 'inline') {
    return (
      <div className={clsx('language-switcher', className)}>
        <select
          value={selectedLang}
          onChange={(e) => handleLanguageChange(e.target.value as LanguageCode)}
          className={clsx(
            'px-3 py-2 rounded-md border text-sm',
            'bg-[var(--bg-tertiary)] text-[var(--text-primary)]',
            'border-[var(--border-primary)]',
            'focus:outline-none focus:ring-2 focus:ring-[var(--ring)]',
            'cursor-pointer'
          )}
          aria-label="Select language"
        >
          {Object.entries(LANGUAGES).map(([code, lang]) => (
            <option key={code} value={code}>
              {lang.flag} {lang.name}
            </option>
          ))}
        </select>
      </div>
    );
  }

  // Default dropdown variant
  return (
    <div className={clsx('language-switcher relative', className)}>
      {showLabel && (
        <label className="block text-sm font-medium text-[var(--text-secondary)] mb-1">
          Language
        </label>
      )}
      <button
        onClick={() => setIsOpen(!isOpen)}
        className={clsx(
          'w-full flex items-center justify-between gap-2',
          'px-3 py-2 rounded-md border text-sm',
          'bg-[var(--bg-tertiary)] text-[var(--text-primary)]',
          'border-[var(--border-primary)]',
          'hover:bg-[var(--bg-secondary)]',
          'focus:outline-none focus:ring-2 focus:ring-[var(--ring)]',
          'transition-colors'
        )}
        aria-label="Select language"
        aria-expanded={isOpen}
        aria-haspopup="true"
      >
        <span className="flex items-center gap-2">
          <Languages className="w-4 h-4 text-[var(--text-muted)]" aria-hidden="true" />
          <span className="text-lg" aria-hidden="true">
            {LANGUAGES[selectedLang].flag}
          </span>
          <span>{LANGUAGES[selectedLang].name}</span>
        </span>
        <ChevronDown
          className={clsx(
            'w-4 h-4 text-[var(--text-muted)] transition-transform',
            isOpen && 'rotate-180'
          )}
          aria-hidden="true"
        />
      </button>

      <AnimatePresence>
        {isOpen && (
          <motion.div
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            transition={{ duration: 0.15 }}
            className={clsx(
              'absolute left-0 right-0 top-full mt-1 z-[var(--z-dropdown)]',
              'rounded-lg shadow-lg',
              'bg-[var(--bg-secondary)] border border-[var(--border-primary)]',
              'py-1'
            )}
            role="menu"
          >
            {Object.entries(LANGUAGES).map(([code, lang]) => (
              <button
                key={code}
                onClick={() => handleLanguageChange(code as LanguageCode)}
                className={clsx(
                  'w-full flex items-center justify-between gap-3 px-4 py-2.5',
                  'text-left text-sm transition-colors',
                  'hover:bg-[var(--bg-tertiary)]',
                  selectedLang === code
                    ? 'text-[var(--accent-text)] bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)]'
                    : 'text-[var(--text-primary)]'
                )}
                role="menuitem"
              >
                <span className="flex items-center gap-2">
                  <span className="text-lg" aria-hidden="true">
                    {lang.flag}
                  </span>
                  <span>{lang.name}</span>
                </span>
                {selectedLang === code && (
                  <Check className="w-4 h-4 text-[var(--accent-text)]" aria-hidden="true" />
                )}
              </button>
            ))}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

/**
 * Compact Language Switcher for Header
 * Pre-configured compact variant optimized for header usage
 */
export function HeaderLanguageSwitcher() {
  return <LanguageSwitcher variant="compact" />;
}

export default LanguageSwitcher;
