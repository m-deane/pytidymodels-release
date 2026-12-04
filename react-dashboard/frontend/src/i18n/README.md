# Internationalization (i18n) Infrastructure

This directory contains the internationalization setup for the React dashboard using `i18next` and `react-i18next`.

## Directory Structure

```
i18n/
├── index.ts           # i18n configuration
├── locales/           # Translation files
│   ├── en.json       # English translations
│   └── es.json       # Spanish translations
└── README.md         # This file
```

## Available Languages

- **English (en)** - Default language 🇺🇸
- **Spanish (es)** - Spanish translations 🇪🇸

## Usage

### 1. Basic Translation

Use the `useTranslation` hook to access translations in your components:

```tsx
import { useTranslation } from '../hooks/useTranslation';

function MyComponent() {
  const { t } = useTranslation();

  return (
    <div>
      <h1>{t('common.loading')}</h1>
      <button>{t('common.save')}</button>
    </div>
  );
}
```

### 2. Translation with Interpolation

Pass variables to translations using interpolation:

```tsx
function ErrorMessage({ fileName }: { fileName: string }) {
  const { t } = useTranslation();

  return (
    <p>{t('dataUpload.errors.invalidFileTypeDetail', { fileName })}</p>
  );
  // Output: "example.txt is not a CSV or Parquet file"
}
```

### 3. Pluralization

Use the `plural` helper for count-based translations:

```tsx
function ResultsCounter({ count }: { count: number }) {
  const { plural } = useTranslation();

  return <p>{plural('results.items', count)}</p>;
}
```

### 4. Type-Safe Translation Keys

Use the `TranslationKeys` object for autocomplete and type safety:

```tsx
import { useTranslation, TranslationKeys } from '../hooks/useTranslation';

function TypeSafeComponent() {
  const { t } = useTranslation();

  return <h1>{t(TranslationKeys.header.title)}</h1>;
}
```

### 5. Language Switching

Use the `LanguageSwitcher` component to allow users to change languages:

```tsx
import { LanguageSwitcher } from '../components/LanguageSwitcher';

// Dropdown variant (default)
<LanguageSwitcher />

// Compact variant (for header/toolbar)
<LanguageSwitcher variant="compact" />

// Inline variant (simple select)
<LanguageSwitcher variant="inline" />
```

Or programmatically change the language:

```tsx
function LanguageChanger() {
  const { changeLanguage } = useTranslation();

  return (
    <button onClick={() => changeLanguage('es')}>
      Cambiar a Español
    </button>
  );
}
```

### 6. Check Current Language

```tsx
function LanguageIndicator() {
  const { currentLanguage } = useTranslation();

  return <span>Current: {currentLanguage}</span>;
}
```

### 7. Check if Translation Exists

```tsx
function ConditionalTranslation({ key }: { key: string }) {
  const { t, exists } = useTranslation();

  if (!exists(key)) {
    return <span>Translation not found</span>;
  }

  return <span>{t(key)}</span>;
}
```

## Translation File Structure

Translations are organized into logical namespaces in JSON files:

```json
{
  "common": {
    "loading": "Loading...",
    "save": "Save"
  },
  "header": {
    "title": "Tidymodels Studio"
  },
  "dataUpload": {
    "errors": {
      "invalidFileType": "Invalid file type"
    }
  }
}
```

### Namespaces

- **common**: General UI elements (buttons, labels, etc.)
- **header**: Header-specific translations
- **navigation**: Navigation items and tabs
- **dataUpload**: Data upload section
- **recipe**: Recipe builder
- **model**: Model builder
- **workflow**: Workflow execution
- **results**: Results and metrics
- **comparison**: Model comparison
- **exploration**: Data exploration
- **wizard**: Getting started wizard
- **keyboard**: Keyboard shortcuts
- **config**: Configuration panel
- **toast**: Toast notifications
- **errors**: Error messages
- **tooltips**: Tooltip text
- **validation**: Form validation messages

## Adding New Languages

1. Create a new JSON file in `locales/` (e.g., `fr.json` for French)
2. Copy the structure from `en.json`
3. Translate all values
4. Add the language to `LANGUAGES` in `i18n/index.ts`:

```typescript
export const LANGUAGES = {
  en: { code: 'en', name: 'English', flag: '🇺🇸' },
  es: { code: 'es', name: 'Español', flag: '🇪🇸' },
  fr: { code: 'fr', name: 'Français', flag: '🇫🇷' }, // New language
} as const;
```

5. Import and add to resources in `i18n/index.ts`:

```typescript
import fr from './locales/fr.json';

const resources = {
  en: { translation: en },
  es: { translation: es },
  fr: { translation: fr }, // New language
};
```

## Adding New Translation Keys

1. Add the key-value pair to all language files
2. Optionally add the key to `TranslationKeys` in `hooks/useTranslation.ts` for type safety

Example:

**en.json:**
```json
{
  "myFeature": {
    "title": "My New Feature",
    "description": "This is a new feature"
  }
}
```

**es.json:**
```json
{
  "myFeature": {
    "title": "Mi Nueva Característica",
    "description": "Esta es una nueva característica"
  }
}
```

**hooks/useTranslation.ts:**
```typescript
export const TranslationKeys = {
  // ... existing keys
  myFeature: {
    title: 'myFeature.title' as const,
    description: 'myFeature.description' as const,
  },
};
```

## Language Detection

The i18n setup automatically detects the user's language preference in this order:

1. **localStorage**: Previously selected language (`i18nextLng` key)
2. **Browser**: Browser's language setting (`navigator.language`)
3. **HTML tag**: `lang` attribute on `<html>` element
4. **Fallback**: English (`en`) if none of the above work

## Persistence

The selected language is automatically saved to `localStorage` and will persist across browser sessions.

## Best Practices

1. **Always use translation keys**: Never hardcode text strings in components
2. **Organize by feature**: Group related translations under the same namespace
3. **Keep keys descriptive**: Use clear, hierarchical keys (e.g., `dataUpload.errors.invalidFileType`)
4. **Provide context**: Use interpolation for dynamic values
5. **Test all languages**: Ensure all translations are present and correct
6. **Use type-safe keys**: Add frequently used keys to `TranslationKeys` for autocomplete
7. **Avoid nesting too deeply**: Keep translation key paths reasonable (max 3-4 levels)
8. **Document complex translations**: Add comments for translations requiring context

## Debugging

Enable debug mode in development to see translation keys and missing translations:

```typescript
// In i18n/index.ts
i18n.init({
  // ...
  debug: true, // Shows detailed logs
});
```

## Integration with Components

### Example: Header with Language Switcher

```tsx
import { useTranslation } from '../hooks/useTranslation';
import { HeaderLanguageSwitcher } from '../components/LanguageSwitcher';

export function Header() {
  const { t } = useTranslation();

  return (
    <header>
      <h1>{t('header.title')}</h1>
      <p>{t('header.subtitle')}</p>
      <HeaderLanguageSwitcher />
    </header>
  );
}
```

### Example: Error Message with Interpolation

```tsx
function FileUploadError({ fileName }: { fileName: string }) {
  const { t } = useTranslation();

  return (
    <div className="error">
      <h3>{t('dataUpload.errors.invalidFileType')}</h3>
      <p>{t('dataUpload.errors.invalidFileTypeDetail', { fileName })}</p>
    </div>
  );
}
```

### Example: Dynamic Language Change

```tsx
function LanguageSettings() {
  const { currentLanguage, changeLanguage, languages } = useTranslation();

  return (
    <div>
      <p>Current: {currentLanguage}</p>
      <p>Available: {languages.join(', ')}</p>
      <button onClick={() => changeLanguage('es')}>Español</button>
      <button onClick={() => changeLanguage('en')}>English</button>
    </div>
  );
}
```

## Resources

- [i18next Documentation](https://www.i18next.com/)
- [react-i18next Documentation](https://react.i18next.com/)
- [i18next Browser Language Detector](https://github.com/i18next/i18next-browser-languageDetector)
