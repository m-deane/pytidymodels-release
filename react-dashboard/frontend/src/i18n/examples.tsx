/**
 * i18n Integration Examples
 *
 * This file demonstrates various ways to use the i18n infrastructure
 * in React components. Use these examples as a reference when implementing
 * internationalization in your components.
 */

import { useTranslation, TranslationKeys } from '../hooks/useTranslation';
import { LanguageSwitcher, HeaderLanguageSwitcher } from '../components/LanguageSwitcher';
import { Button } from '../components/ui/Button';
import { toast } from '../components/ui/toastStore';

/**
 * Example 1: Basic Translation
 * Simple usage of the t() function to translate UI strings
 */
export function BasicTranslationExample() {
  const { t } = useTranslation();

  return (
    <div>
      <h1>{t('header.title')}</h1>
      <p>{t('header.subtitle')}</p>
      <Button>{t('common.save')}</Button>
      <Button>{t('common.cancel')}</Button>
    </div>
  );
}

/**
 * Example 2: Translation with Interpolation
 * Using variables in translations
 */
export function InterpolationExample({ fileName }: { fileName: string }) {
  const { t } = useTranslation();

  return (
    <div>
      <h3>{t('dataUpload.errors.invalidFileType')}</h3>
      <p>{t('dataUpload.errors.invalidFileTypeDetail', { fileName })}</p>
    </div>
  );
}

/**
 * Example 3: Pluralization
 * Handle singular/plural forms based on count
 */
export function PluralizationExample({ count }: { count: number }) {
  const { plural } = useTranslation();

  return (
    <div>
      <p>{plural('results.items', count)}</p>
      {/* For count-based messages in toast */}
      <Button
        onClick={() => {
          toast.success(
            plural('toast.itemsDeleted', count, { count })
          );
        }}
      >
        Delete {count} items
      </Button>
    </div>
  );
}

/**
 * Example 4: Type-Safe Translation Keys
 * Using the TranslationKeys object for autocomplete
 */
export function TypeSafeExample() {
  const { t } = useTranslation();

  return (
    <div>
      <h1>{t(TranslationKeys.header.title)}</h1>
      <p>{t(TranslationKeys.navigation.workflow.data)}</p>
      <Button>{t(TranslationKeys.common.save)}</Button>
    </div>
  );
}

/**
 * Example 5: Language Switcher in Header
 * Integrating language selection into the application header
 */
export function HeaderWithLanguageSwitcher() {
  const { t } = useTranslation();

  return (
    <header className="bg-[var(--header-bg)] p-4 flex items-center justify-between">
      <div>
        <h1 className="text-xl font-bold">{t('header.title')}</h1>
        <p className="text-sm text-[var(--text-muted)]">{t('header.subtitle')}</p>
      </div>
      <div className="flex items-center gap-4">
        <HeaderLanguageSwitcher />
      </div>
    </header>
  );
}

/**
 * Example 6: Language Switcher in Settings Panel
 * Using the dropdown variant in a settings or configuration panel
 */
export function SettingsPanelExample() {
  const { t } = useTranslation();

  return (
    <div className="space-y-4">
      <h2>{t('common.settings')}</h2>
      <div className="space-y-2">
        <LanguageSwitcher showLabel={true} />
      </div>
    </div>
  );
}

/**
 * Example 7: Programmatic Language Change
 * Changing language in response to user actions
 */
export function ProgrammaticLanguageChangeExample() {
  const { t, currentLanguage, changeLanguage } = useTranslation();

  const handleLanguageToggle = async () => {
    const newLang = currentLanguage === 'en' ? 'es' : 'en';
    await changeLanguage(newLang);
    toast.success(t('toast.languageChanged', { language: newLang }));
  };

  return (
    <div>
      <p>Current language: {currentLanguage}</p>
      <Button onClick={handleLanguageToggle}>
        {currentLanguage === 'en' ? 'Cambiar a Español' : 'Switch to English'}
      </Button>
    </div>
  );
}

/**
 * Example 8: Conditional Translation
 * Check if a translation exists before using it
 */
export function ConditionalTranslationExample({ key }: { key: string }) {
  const { t, exists } = useTranslation();

  if (!exists(key)) {
    return <span className="text-red-400">Translation not found: {key}</span>;
  }

  return <span>{t(key)}</span>;
}

/**
 * Example 9: Form Labels and Validation Messages
 * Translating form-related text
 */
export function FormExample() {
  const { t } = useTranslation();

  return (
    <form className="space-y-4">
      <div>
        <label className="block text-sm font-medium mb-1">
          {t('workflow.formula')}
        </label>
        <input
          type="text"
          placeholder={t('workflow.formulaPlaceholder')}
          className="w-full px-3 py-2 rounded-md border"
          aria-describedby="formula-help"
        />
        <p id="formula-help" className="text-xs text-[var(--text-muted)] mt-1">
          {t('workflow.formulaHelp')}
        </p>
      </div>
      <div className="flex gap-2">
        <Button type="submit">{t('common.save')}</Button>
        <Button type="button" variant="outline">
          {t('common.cancel')}
        </Button>
      </div>
    </form>
  );
}

/**
 * Example 10: Error Messages
 * Displaying translated error messages
 */
export function ErrorMessageExample({ error }: { error?: string }) {
  const { t } = useTranslation();

  if (!error) return null;

  return (
    <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-4">
      <h3 className="text-red-400 font-medium mb-1">
        {t('errors.generic')}
      </h3>
      <p className="text-sm text-[var(--text-muted)]">{error}</p>
      <div className="flex gap-2 mt-3">
        <Button size="sm" variant="outline">
          {t('errors.tryAgain')}
        </Button>
        <Button size="sm" variant="ghost">
          {t('errors.contactSupport')}
        </Button>
      </div>
    </div>
  );
}

/**
 * Example 11: Tooltips
 * Translating tooltip text for better UX
 */
export function TooltipExample() {
  const { t } = useTranslation();

  return (
    <div className="flex gap-2">
      <Button title={t('tooltips.addStep')} aria-label={t('tooltips.addStep')}>
        {t('common.add')}
      </Button>
      <Button
        title={t('tooltips.removeStep')}
        aria-label={t('tooltips.removeStep')}
        variant="outline"
      >
        {t('common.remove')}
      </Button>
    </div>
  );
}

/**
 * Example 12: Navigation Items
 * Translating navigation menus and tabs
 */
export function NavigationExample() {
  const { t } = useTranslation();

  const tabs = [
    { id: 'data', label: t('navigation.workflow.data') },
    { id: 'build', label: t('navigation.workflow.build') },
  ];

  return (
    <nav className="flex gap-2">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          className="px-4 py-2 rounded-lg bg-[var(--bg-secondary)]"
        >
          {tab.label}
        </button>
      ))}
    </nav>
  );
}

/**
 * Example 13: All Language Switcher Variants
 * Demonstrating all three variants of the LanguageSwitcher component
 */
export function AllLanguageSwitcherVariantsExample() {
  useTranslation();

  return (
    <div className="space-y-6 p-4">
      <div>
        <h3 className="text-sm font-medium mb-2">Dropdown Variant (Default)</h3>
        <div className="max-w-xs">
          <LanguageSwitcher />
        </div>
      </div>

      <div>
        <h3 className="text-sm font-medium mb-2">Compact Variant (for Headers)</h3>
        <HeaderLanguageSwitcher />
      </div>

      <div>
        <h3 className="text-sm font-medium mb-2">Inline Variant (Simple Select)</h3>
        <LanguageSwitcher variant="inline" />
      </div>
    </div>
  );
}

/**
 * Integration Notes:
 *
 * 1. Always use the useTranslation hook to access translations
 * 2. Use TranslationKeys for type safety when possible
 * 3. Keep translation keys descriptive and hierarchical
 * 4. Use interpolation for dynamic values
 * 5. Test all UI strings in both languages
 * 6. Add aria-label for accessibility when needed
 * 7. Use the appropriate LanguageSwitcher variant for your use case
 */
