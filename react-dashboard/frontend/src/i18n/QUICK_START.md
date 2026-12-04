# i18n Quick Start Guide

## 🚀 5-Minute Integration

### Step 1: Import the Hook
```tsx
import { useTranslation } from '../hooks/useTranslation';
```

### Step 2: Use in Component
```tsx
function MyComponent() {
  const { t } = useTranslation();

  return (
    <div>
      <h1>{t('header.title')}</h1>
      <Button>{t('common.save')}</Button>
    </div>
  );
}
```

### Step 3: Add Language Switcher (Optional)
```tsx
import { HeaderLanguageSwitcher } from '../components/LanguageSwitcher';

// In your Header component
<HeaderLanguageSwitcher />
```

That's it! Your component now supports English and Spanish.

## 🎯 Common Use Cases

### Buttons
```tsx
<Button>{t('common.save')}</Button>
<Button>{t('common.cancel')}</Button>
<Button>{t('common.delete')}</Button>
```

### Form Labels
```tsx
<label>{t('workflow.formula')}</label>
<input placeholder={t('workflow.formulaPlaceholder')} />
```

### Error Messages
```tsx
toast.error(
  t('errors.uploadFailed'),
  t('errors.uploadFailedDetail')
);
```

### Dynamic Text
```tsx
const message = t('dataUpload.errors.invalidFileTypeDetail', {
  fileName: 'example.txt'
});
// Result: "example.txt is not a CSV or Parquet file"
```

### Tooltips
```tsx
<Button
  title={t('tooltips.addStep')}
  aria-label={t('tooltips.addStep')}
>
  Add Step
</Button>
```

## 📚 Available Translation Keys

### Common
```
common.loading, common.save, common.cancel, common.close
common.delete, common.edit, common.add, common.remove
common.search, common.filter, common.export, common.import
```

### Navigation
```
navigation.workflow.data
navigation.workflow.build
navigation.dashboard.details
navigation.dashboard.comparison
navigation.dashboard.exploration
```

### Data Upload
```
dataUpload.title
dataUpload.dragDropText
dataUpload.browseFiles
dataUpload.errors.invalidFileType
dataUpload.errors.noFileSelected
```

### Recipe
```
recipe.title
recipe.addStep
recipe.removeStep
recipe.steps.step_impute_median
recipe.steps.step_normalize
```

### Model
```
model.title
model.selectModel
model.modelType
model.engine
model.types.linear_reg
model.types.random_forest
```

### Workflow
```
workflow.title
workflow.execute
workflow.executing
workflow.formula
workflow.metrics
```

### Results
```
results.title
results.metrics
results.predictions
results.rmse, results.mae, results.r2
```

### Errors
```
errors.generic
errors.networkError
errors.serverError
errors.tryAgain
```

### Tooltips
```
tooltips.addStep
tooltips.removeStep
tooltips.runWorkflow
tooltips.exportCode
```

See `/src/i18n/locales/en.json` for complete list.

## 🔄 Language Switching

### Using Component
```tsx
import { LanguageSwitcher } from '../components/LanguageSwitcher';

// Full dropdown
<LanguageSwitcher />

// Compact (header)
<LanguageSwitcher variant="compact" />

// Simple select
<LanguageSwitcher variant="inline" />
```

### Programmatically
```tsx
const { changeLanguage, currentLanguage } = useTranslation();

// Change language
await changeLanguage('es'); // Spanish
await changeLanguage('en'); // English

// Check current
console.log(currentLanguage); // "en" or "es"
```

## 🎨 LanguageSwitcher Variants

### 1. Dropdown (Default)
Full-featured with label, icon, and animated menu
```tsx
<LanguageSwitcher />
```
**Use for**: Settings panels, configuration pages

### 2. Compact
Icon-only with flag emoji, perfect for headers
```tsx
<LanguageSwitcher variant="compact" />
// or
<HeaderLanguageSwitcher />
```
**Use for**: Headers, toolbars, navigation bars

### 3. Inline
Simple native select element
```tsx
<LanguageSwitcher variant="inline" />
```
**Use for**: Forms, compact spaces, mobile

## 📝 Integration Examples

### Header Component
```tsx
import { useTranslation } from '../../hooks/useTranslation';
import { HeaderLanguageSwitcher } from '../LanguageSwitcher';

export function Header() {
  const { t } = useTranslation();

  return (
    <header>
      <h1>{t('header.title')}</h1>
      <HeaderLanguageSwitcher />
    </header>
  );
}
```

### Form Component
```tsx
function DataUploadForm() {
  const { t } = useTranslation();

  return (
    <form>
      <label>{t('dataUpload.fileName')}</label>
      <input placeholder={t('dataUpload.dragDropText')} />

      <Button type="submit">{t('common.upload')}</Button>
      <Button type="button">{t('common.cancel')}</Button>
    </form>
  );
}
```

### Error Handling
```tsx
function FileUploader() {
  const { t } = useTranslation();

  const handleUpload = async (file: File) => {
    try {
      await uploadFile(file);
      toast.success(t('toast.success'));
    } catch (error) {
      toast.error(
        t('errors.uploadFailed'),
        t('errors.uploadFailedDetail')
      );
    }
  };
}
```

## 🔍 Type-Safe Keys (Optional)

For autocomplete and type safety:

```tsx
import { useTranslation, TranslationKeys } from '../hooks/useTranslation';

function MyComponent() {
  const { t } = useTranslation();

  return (
    <div>
      <h1>{t(TranslationKeys.header.title)}</h1>
      <Button>{t(TranslationKeys.common.save)}</Button>
    </div>
  );
}
```

## 🌐 Current Languages

- 🇺🇸 **English (en)** - Default
- 🇪🇸 **Spanish (es)** - Complete

### Language Auto-Detection
The system automatically:
1. Checks localStorage for previous selection
2. Falls back to browser language
3. Defaults to English if not found

### Language Persistence
User's language choice is saved to localStorage and persists across sessions.

## 🐛 Quick Troubleshooting

**Translation shows key instead of text**
- Key doesn't exist in JSON file
- Check spelling and path (e.g., `common.save` not `common/save`)

**Language won't change**
- Clear localStorage: `localStorage.removeItem('i18nextLng')`
- Refresh page

**TypeScript errors**
- Make sure i18n is imported in `main.tsx`
- Check that JSON files exist in `src/i18n/locales/`

## 📖 More Information

- **Full Documentation**: See `README.md`
- **Integration Guide**: See `INTEGRATION_GUIDE.md`
- **Examples**: See `examples.tsx`
- **Summary**: See `SUMMARY.md`

## 🎓 Learning Path

1. ✅ **Read this Quick Start** (you are here)
2. ⏭️ **Try the examples** in `examples.tsx`
3. ⏭️ **Integrate into one component** using `INTEGRATION_GUIDE.md`
4. ⏭️ **Expand to other components**
5. ⏭️ **Test both languages** thoroughly
6. ⏭️ **Read full documentation** in `README.md`

## ⚡ Pro Tips

1. **Call `useTranslation()` once per component** - Don't call it in loops
2. **Extract `t` early** - Use destructuring at component top
3. **Use type-safe keys** - Add to `TranslationKeys` for autocomplete
4. **Test both languages** - Switch language and verify all text
5. **Keep keys organized** - Follow the namespace hierarchy
6. **Update all language files** - When adding new keys

## 🚦 Status

✅ Infrastructure complete
✅ English translations ready
✅ Spanish translations ready
✅ Components ready to use
✅ Documentation complete
⏳ Pending component integration

Start integrating today! 🎉
