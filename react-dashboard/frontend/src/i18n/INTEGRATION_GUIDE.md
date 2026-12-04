# i18n Integration Guide

This guide shows how to integrate the i18n infrastructure into existing components.

## Quick Start

The i18n infrastructure is already initialized in `main.tsx`. To start using translations in your components:

1. Import the `useTranslation` hook
2. Replace hardcoded strings with translation keys
3. Optionally add the `LanguageSwitcher` component

## Step-by-Step Integration

### 1. Add LanguageSwitcher to Header

To add language selection to the existing Header component, modify `/src/components/layout/Header.tsx`:

```tsx
// Add import at the top
import { HeaderLanguageSwitcher } from '../LanguageSwitcher';

// In the Header component, add the switcher to the right section:
<div className="flex items-center gap-2 sm:gap-4">
  {/* Brand Badge - Hidden on mobile */}
  <div className="hidden lg:flex items-center px-3 py-1.5 rounded-md bg-white/10 border border-white/20">
    <span className="text-sm font-medium text-white">
      py-tidymodels
    </span>
  </div>

  {/* ADD THIS: Language Switcher */}
  <HeaderLanguageSwitcher />

  {/* Help Button */}
  <HelpButton />

  {/* Theme Toggle - existing code */}
  {/* ... */}
</div>
```

### 2. Translate Header Component

Replace hardcoded strings in the Header with translations:

```tsx
import { useTranslation } from '../../hooks/useTranslation';

export function Header({
  title = 'Tidymodels Studio',
  subtitle = 'Powered by py-tidymodels',
  onNavigate,
  activeSection = 'workflow',
}: HeaderProps) {
  const { toggleTheme, isDark } = useTheme();
  const { t } = useTranslation(); // Add this
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  return (
    <header className="bg-[var(--header-bg)] border-b border-[var(--border-primary)] px-4 sm:px-6 py-3 sm:py-4">
      <div className="flex items-center justify-between max-w-screen-2xl mx-auto">
        {/* Left - Logo and Title */}
        <div className="flex items-center gap-2 sm:gap-4">
          <div className="flex items-center justify-center w-8 sm:w-10 h-8 sm:h-10 rounded-lg bg-white/10">
            <LineChart className="h-5 w-5 sm:h-6 sm:w-6 text-white" />
          </div>
          <div>
            <h1 className="text-base sm:text-xl font-semibold text-white">
              <span className="hidden sm:inline">{t('header.title')}</span>
              <span className="sm:hidden">py-tidymodels</span>
            </h1>
            <p className="text-[10px] sm:text-xs text-white/70 hidden sm:block">
              {t('header.subtitle')}
            </p>
          </div>
        </div>

        {/* Center - Main Navigation */}
        {onNavigate && (
          <nav className="hidden md:flex items-center gap-2 bg-white/10 rounded-lg p-1">
            <button
              onClick={() => onNavigate('workflow')}
              className={clsx(
                'flex items-center gap-2 px-4 py-2 rounded-md text-sm font-medium transition-all',
                activeSection === 'workflow'
                  ? 'bg-white text-emerald-700 shadow-sm'
                  : 'text-white/80 hover:text-white hover:bg-white/10'
              )}
            >
              <Wrench className="w-4 h-4" />
              {t('header.navigation.workflowBuilder')}
            </button>
            <button
              onClick={() => onNavigate('dashboard')}
              className={clsx(
                'flex items-center gap-2 px-4 py-2 rounded-md text-sm font-medium transition-all',
                activeSection === 'dashboard'
                  ? 'bg-white text-emerald-700 shadow-sm'
                  : 'text-white/80 hover:text-white hover:bg-white/10'
              )}
            >
              <BarChart3 className="w-4 h-4" />
              {t('header.navigation.dashboard')}
            </button>
          </nav>
        )}

        {/* Right section - rest remains the same */}
        {/* ... */}
      </div>
    </header>
  );
}
```

### 3. Translate App Component

In `/src/App.tsx`, replace hardcoded strings:

```tsx
import { useTranslation } from './hooks/useTranslation';

function App() {
  const { theme } = useThemeStore();
  const { t } = useTranslation(); // Add this
  // ... rest of the state

  // Update tab definitions
  const workflowTabs: Tab[] = [
    { id: 'data', label: t('navigation.workflow.data'), icon: <Database className="w-4 h-4" /> },
    { id: 'build', label: t('navigation.workflow.build'), icon: <Wrench className="w-4 h-4" /> },
  ];

  const dashboardTabs: Tab[] = [
    { id: 'details', label: t('navigation.dashboard.details'), icon: <BarChart3 className="w-4 h-4" /> },
    { id: 'comparison', label: t('navigation.dashboard.comparison'), icon: <GitCompare className="w-4 h-4" /> },
    { id: 'exploration', label: t('navigation.dashboard.exploration'), icon: <FileSearch className="w-4 h-4" /> },
  ];

  // Update Header title
  <Header
    title={t('header.title')}
    subtitle={t('header.subtitle')}
    onNavigate={setMainSection}
    activeSection={mainSection}
  />

  // Update Clear All button
  <Button
    variant="outline"
    size="sm"
    onClick={handleClearAllRuns}
    className="text-red-400 border-red-400/30 hover:bg-red-500/10"
    title={t('tooltips.clearAll')}
  >
    <Trash2 className="w-4 h-4 mr-2" />
    {t('workflow.clearAll')} ({results.length})
  </Button>
}
```

### 4. Translate Button Labels

For any component with buttons, replace text:

```tsx
// Before
<Button>Save</Button>
<Button>Cancel</Button>

// After
const { t } = useTranslation();
<Button>{t('common.save')}</Button>
<Button>{t('common.cancel')}</Button>
```

### 5. Translate Error Messages

```tsx
// Before
toast.error('Upload failed', 'File upload failed. Please try again.');

// After
const { t } = useTranslation();
toast.error(
  t('errors.uploadFailed'),
  t('errors.uploadFailedDetail')
);
```

### 6. Translate Form Labels

```tsx
// Before
<label htmlFor="model">Model Type</label>

// After
const { t } = useTranslation();
<label htmlFor="model">{t('model.modelType')}</label>
```

## Component-Specific Integration Examples

### DataUploadSection

```tsx
import { useTranslation } from '../../hooks/useTranslation';

export function DataUploadSection() {
  const { t } = useTranslation();

  return (
    <Card>
      <CardHeader>
        <h2>{t('dataUpload.title')}</h2>
        <p>{t('dataUpload.subtitle')}</p>
      </CardHeader>
      <CardContent>
        <div className="text-center">
          <p>{t('dataUpload.dragDropText')}</p>
          <Button>{t('dataUpload.browseFiles')}</Button>
        </div>
      </CardContent>
    </Card>
  );
}
```

### RecipeBuilderSection

```tsx
import { useTranslation } from '../../hooks/useTranslation';

export function RecipeBuilderSection() {
  const { t } = useTranslation();

  return (
    <div>
      <h2>{t('recipe.title')}</h2>
      <p>{t('recipe.subtitle')}</p>
      <Button onClick={addStep}>
        {t('recipe.addStep')}
      </Button>
    </div>
  );
}
```

### ModelBuilderSection

```tsx
import { useTranslation } from '../../hooks/useTranslation';

export function ModelBuilderSection() {
  const { t } = useTranslation();

  return (
    <div>
      <h2>{t('model.title')}</h2>
      <Select
        label={t('model.selectModel')}
        placeholder={t('model.selectModelPrompt')}
        // ...
      />
    </div>
  );
}
```

### WorkflowExecutionSection

```tsx
import { useTranslation } from '../../hooks/useTranslation';

export function WorkflowExecutionSection() {
  const { t } = useTranslation();

  return (
    <div>
      <h2>{t('workflow.title')}</h2>
      <Button
        onClick={executeWorkflow}
        loading={isExecuting}
      >
        {isExecuting ? t('workflow.executing') : t('workflow.execute')}
      </Button>
    </div>
  );
}
```

## Testing Translations

After integrating translations:

1. **Test English**: Verify all text displays correctly
2. **Test Spanish**: Switch to Spanish and verify translations
3. **Test Dynamic Content**: Ensure interpolated values work
4. **Test Error Messages**: Trigger errors and check messages
5. **Test Tooltips**: Hover over elements with tooltips
6. **Test Forms**: Submit forms and check validation messages

## Common Patterns

### Loading States

```tsx
{isLoading ? t('common.loading') : content}
```

### Conditional Messages

```tsx
{error ? t('errors.generic') : t('common.success')}
```

### Dynamic Interpolation

```tsx
t('dataUpload.errors.invalidFileTypeDetail', { fileName: file.name })
```

### Pluralization

```tsx
{count === 1
  ? t('results.item')
  : t('results.items', { count })}
```

### Arrays of Options

```tsx
const options = [
  { value: 'en', label: t('languages.english') },
  { value: 'es', label: t('languages.spanish') },
];
```

## Accessibility Notes

Always include both visible text and aria-labels:

```tsx
<button
  aria-label={t('tooltips.addStep')}
  title={t('tooltips.addStep')}
>
  <Plus className="w-4 h-4" />
  <span>{t('common.add')}</span>
</button>
```

## Performance Tips

1. **Use the hook once per component**: Call `useTranslation()` at the top of your component
2. **Don't call it in loops**: Extract `t` function and use it in the loop
3. **Memoize translations**: For expensive renders, use `useMemo` with translation results
4. **Lazy load languages**: Only load the current language (already configured)

## Migration Checklist

- [ ] Add `import { useTranslation } from '../hooks/useTranslation';`
- [ ] Call `const { t } = useTranslation();` in component
- [ ] Replace all hardcoded strings with `t('key')`
- [ ] Add LanguageSwitcher to Header or Settings
- [ ] Test in English
- [ ] Test in Spanish
- [ ] Update any dynamic strings with interpolation
- [ ] Add translations for new features to both language files
- [ ] Verify accessibility (aria-labels, screen readers)
- [ ] Test error messages
- [ ] Test form validation messages

## Troubleshooting

### Translation not found
- Check that the key exists in both `en.json` and `es.json`
- Verify the key path is correct (e.g., `common.save` not `common/save`)
- Enable debug mode in `i18n/index.ts` to see missing keys

### Language not changing
- Check that i18n is imported in `main.tsx`
- Verify localStorage has `i18nextLng` key
- Clear browser cache and localStorage

### TypeScript errors
- Ensure `resolveJsonModule` is enabled in `tsconfig.json`
- Check that JSON files are in the correct location
- Verify imports use correct paths

## Next Steps

After integrating i18n:

1. Add more languages (French, German, etc.)
2. Implement language-specific date/time formatting
3. Add RTL support for Arabic/Hebrew
4. Create translation management workflow
5. Add unit tests for translated components
