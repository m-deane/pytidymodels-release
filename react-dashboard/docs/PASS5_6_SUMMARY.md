# Pass 5-6 Implementation Summary

## Overview
Successfully implemented Quick Presets, Custom Views, and Decimals Control in the React dashboard Model Comparison tab to match the Plotly Dash dashboard functionality.

## Pass 5: Quick Presets

### Features Added
1. **Quick Presets Dropdown** with 5 preset options:
   - "Top 5 by Test SMAPE" - selects 5 models with lowest test_smape
   - "Top 5 by Test R²" - selects 5 models with highest test_rsq
   - "Top 10 by Test SMAPE" - selects 10 models with lowest test_smape
   - "Best Durbin-Watson" - selects models with DW closest to 2
   - "Low P-Value Models" - selects models with max_p_value < 0.05

2. **Apply Button** with icon (Play icon)
   - Disabled state when no preset selected
   - Applies selected preset to update model selection

### Key Code Snippets

#### Preset State
```typescript
// Pass 5: Quick Presets state
const [selectedPreset, setSelectedPreset] = useState('');
```

#### Apply Preset Function
```typescript
const applyPreset = () => {
  if (!selectedPreset) return;

  let selectedIds: string[] = [];

  switch (selectedPreset) {
    case 'top5_test_smape':
      selectedIds = rankedModels
        .filter(m => m.test_smape != null)
        .sort((a, b) => (a.test_smape ?? Infinity) - (b.test_smape ?? Infinity))
        .slice(0, 5)
        .map(m => m.model_id);
      break;

    case 'top5_test_rsq':
      selectedIds = rankedModels
        .filter(m => m.test_rsq != null)
        .sort((a, b) => (b.test_rsq ?? -Infinity) - (a.test_rsq ?? -Infinity))
        .slice(0, 5)
        .map(m => m.model_id);
      break;

    case 'top10_test_smape':
      selectedIds = rankedModels
        .filter(m => m.test_smape != null)
        .sort((a, b) => (a.test_smape ?? Infinity) - (b.test_smape ?? Infinity))
        .slice(0, 10)
        .map(m => m.model_id);
      break;

    case 'best_dw':
      selectedIds = rankedModels
        .filter(m => m.durbin_watson != null)
        .sort((a, b) => Math.abs((a.durbin_watson ?? 0) - 2) - Math.abs((b.durbin_watson ?? 0) - 2))
        .slice(0, 5)
        .map(m => m.model_id);
      break;

    case 'low_pvalue':
      selectedIds = rankedModels
        .filter(m => m.max_p_value != null && m.max_p_value < 0.05)
        .map(m => m.model_id);
      break;
  }

  setSelectedModelIds(selectedIds);
};
```

#### UI Component
```typescript
<div>
  <label className="text-xs text-[var(--text-muted)] mb-1 block">Quick Presets</label>
  <div className="flex gap-2">
    <select
      value={selectedPreset}
      onChange={(e) => setSelectedPreset(e.target.value)}
      className="flex-1 px-2 py-1.5 text-xs rounded border border-[var(--border-primary)] bg-[var(--bg-secondary)] text-[var(--text-primary)]"
    >
      <option value="">-- Select Preset --</option>
      <option value="top5_test_smape">Top 5 by Test SMAPE</option>
      <option value="top5_test_rsq">Top 5 by Test R²</option>
      <option value="top10_test_smape">Top 10 by Test SMAPE</option>
      <option value="best_dw">Best Durbin-Watson</option>
      <option value="low_pvalue">Low P-Value Models</option>
    </select>
    <button
      onClick={applyPreset}
      disabled={!selectedPreset}
      className="px-3 py-1.5 rounded bg-emerald-500 text-white hover:bg-emerald-600 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
      title="Apply selected preset"
    >
      <Play className="w-4 h-4" />
    </button>
  </div>
</div>
```

## Pass 6: Custom Views & Decimals Control

### Features Added

#### 1. Custom Views with localStorage Persistence
- **Save View** button that opens a modal to name and save current filter state
- **Load View** dropdown to select from saved views
- **Delete View** button to remove saved views
- Saved views persist all filter selections (workflows, groups, modelTypes, modelIds, splits, years, months)

#### 2. Decimals Control
- Dropdown with options 0, 1, 2, 3, 4 (default: 2)
- Updates all table metric formatting in real-time
- Applies to: rank_score, test_rmse, test_smape, test_rsq, durbin_watson, max_p_value, train_rmse, train_rsq

### Key Code Snippets

#### State & Types
```typescript
// Saved view filters interface (Pass 6)
interface SavedViewFilters {
  workflows: string[];
  groups: string[];
  modelTypes: string[];
  modelIds: string[];
  splits: string[];
  years: number[];
  months: number[];
}

interface SavedView {
  name: string;
  filters: SavedViewFilters;
}

// Pass 6: Custom Views & Decimals state
const [savedViews, setSavedViews] = useState<SavedView[]>([]);
const [isSaveViewModalOpen, setIsSaveViewModalOpen] = useState(false);
const [viewName, setViewName] = useState('');
const [decimalPlaces, setDecimalPlaces] = useState(2);
```

#### Load Saved Views from localStorage
```typescript
// Load saved views from localStorage on mount
useEffect(() => {
  const stored = localStorage.getItem('model_comparison_saved_views');
  if (stored) {
    try {
      setSavedViews(JSON.parse(stored));
    } catch (e) {
      console.error('Failed to load saved views:', e);
    }
  }
}, []);
```

#### Save View Function
```typescript
const handleSaveView = () => {
  if (!viewName.trim()) return;

  const newView = {
    name: viewName.trim(),
    filters: {
      workflows: selectedWorkflows,
      groups: selectedGroups,
      modelTypes: selectedModelTypes,
      modelIds: selectedModelIds,
      splits: selectedSplits,
      years: selectedYears,
      months: selectedMonths,
    },
  };

  const updated = [...savedViews.filter(v => v.name !== newView.name), newView];
  setSavedViews(updated);
  localStorage.setItem('model_comparison_saved_views', JSON.stringify(updated));
  setViewName('');
  setIsSaveViewModalOpen(false);
};
```

#### Load View Function
```typescript
const handleLoadView = (viewName: string) => {
  const view = savedViews.find(v => v.name === viewName);
  if (!view) return;

  setSelectedWorkflows(view.filters.workflows || []);
  setSelectedGroups(view.filters.groups || []);
  setSelectedModelTypes(view.filters.modelTypes || []);
  setSelectedModelIds(view.filters.modelIds || []);
  setSelectedSplits(view.filters.splits || []);
  setSelectedYears(view.filters.years || []);
  setSelectedMonths(view.filters.months || []);
};
```

#### Delete View Function
```typescript
const handleDeleteView = (viewName: string) => {
  const updated = savedViews.filter(v => v.name !== viewName);
  setSavedViews(updated);
  localStorage.setItem('model_comparison_saved_views', JSON.stringify(updated));
};
```

#### UI Components - Custom Views
```typescript
<div className="md:col-span-2">
  <label className="text-xs text-[var(--text-muted)] mb-1 block">Custom Views</label>
  <div className="flex gap-2">
    <select
      className="flex-1 px-2 py-1.5 text-xs rounded border border-[var(--border-primary)] bg-[var(--bg-secondary)] text-[var(--text-primary)]"
      onChange={(e) => e.target.value && handleLoadView(e.target.value)}
      value=""
    >
      <option value="">-- Select Saved View --</option>
      {savedViews.map(view => (
        <option key={view.name} value={view.name}>{view.name}</option>
      ))}
    </select>
    <button
      onClick={() => setIsSaveViewModalOpen(true)}
      className="px-3 py-1.5 rounded bg-emerald-500/20 text-emerald-500 border border-emerald-500/30 hover:bg-emerald-500/30 transition-colors"
      title="Save current view"
    >
      <Save className="w-4 h-4" />
    </button>
    <button
      onClick={() => {
        const viewToDelete = prompt('Enter view name to delete:');
        if (viewToDelete) handleDeleteView(viewToDelete);
      }}
      disabled={savedViews.length === 0}
      className="px-3 py-1.5 rounded bg-red-500/20 text-red-500 border border-red-500/30 hover:bg-red-500/30 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
      title="Delete saved view"
    >
      <Trash2 className="w-4 h-4" />
    </button>
  </div>
</div>
```

#### UI Component - Decimals Control
```typescript
<div>
  <label className="text-xs text-[var(--text-muted)] mb-1 block">Decimals</label>
  <select
    value={decimalPlaces}
    onChange={(e) => setDecimalPlaces(parseInt(e.target.value))}
    className="w-full px-2 py-1.5 text-xs rounded border border-[var(--border-primary)] bg-[var(--bg-secondary)] text-[var(--text-primary)]"
  >
    <option value="0">0</option>
    <option value="1">1</option>
    <option value="2">2</option>
    <option value="3">3</option>
    <option value="4">4</option>
  </select>
</div>
```

#### Save View Modal
```typescript
<Modal
  isOpen={isSaveViewModalOpen}
  onClose={() => {
    setIsSaveViewModalOpen(false);
    setViewName('');
  }}
  title="Save Current View"
  size="md"
  footer={
    <>
      <button
        onClick={() => {
          setIsSaveViewModalOpen(false);
          setViewName('');
        }}
        className="px-4 py-2 text-sm rounded bg-[var(--bg-tertiary)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] transition-colors"
      >
        Cancel
      </button>
      <button
        onClick={handleSaveView}
        disabled={!viewName.trim()}
        className="px-4 py-2 text-sm rounded bg-emerald-500 text-white hover:bg-emerald-600 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
      >
        Save
      </button>
    </>
  }
>
  <div className="space-y-4">
    <div>
      <label className="block text-sm font-medium text-[var(--text-primary)] mb-2">
        View Name
      </label>
      <input
        type="text"
        value={viewName}
        onChange={(e) => setViewName(e.target.value)}
        placeholder="Enter a name for this view..."
        className="w-full px-3 py-2 text-sm rounded border border-[var(--border-primary)] bg-[var(--bg-secondary)] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
        autoFocus
      />
    </div>
    <p className="text-xs text-[var(--text-muted)]">
      This will save your current filter selections and selected models.
    </p>
  </div>
</Modal>
```

#### Updated Column Renders with decimalPlaces
```typescript
// Example: test_rmse column
{
  key: 'test_rmse',
  header: 'RMSE',
  align: 'right',
  render: (value, row) => {
    const isBest = row.rank === 1;
    return (
      <span className={isBest ? 'text-emerald-400 font-bold' : ''}>
        {formatMetric(value as number, decimalPlaces)}
      </span>
    );
  },
}

// Example: test_rsq column
{
  key: 'test_rsq',
  header: 'R²',
  align: 'right',
  render: (value) => {
    const rsq = value as number;
    return (
      <span style={{ color: getMetricColor('rsq', rsq) }}>
        {formatMetric(rsq, decimalPlaces)}
      </span>
    );
  },
}
```

## UI Layout
The new controls are organized in a grid layout at the top of the Model Comparison tab:

```
[Quick Presets ▼] [Apply ▶]  |  [Saved Views ▼] [Save] [Delete]  |  Decimals: [2 ▼]  |  Filtered: 15/30
```

### Grid Structure
- **Column 1**: Quick Presets (dropdown + Apply button)
- **Column 2-3**: Custom Views (dropdown + Save/Delete buttons) - spans 2 columns
- **Column 4**: Decimals dropdown
- **Column 5**: Filtered Models count display

## New Imports
```typescript
import { useState, useMemo, useEffect } from 'react';
import { Play, Save, Trash2 } from 'lucide-react';
import { Modal } from '../../components/ui/Modal';
```

## Files Modified
- `/home/user/py-tidymodels2/react-dashboard/frontend/src/features/dashboard/ModelComparisonTab.tsx`

## Key Achievements
1. **Pass 5 Complete**: Quick Presets dropdown with 5 preset options and Apply button
2. **Pass 6 Complete**: Custom Views with localStorage persistence and Decimals control
3. **TypeScript Safety**: Proper interfaces for SavedView and SavedViewFilters
4. **Responsive Design**: Grid layout adapts to screen size (1 col mobile, 3 col tablet, 5 col desktop)
5. **Feature Parity**: Matches Plotly Dash dashboard functionality
6. **Real-time Updates**: Decimals control immediately updates all table metrics
7. **Data Persistence**: Saved views stored in localStorage survive page refreshes

## Testing Recommendations
1. Test Quick Presets:
   - Select each preset and verify correct models are selected
   - Verify Apply button is disabled when no preset selected
   - Check that preset logic correctly filters/sorts models

2. Test Custom Views:
   - Save a view with various filters
   - Load the saved view and verify filters are restored
   - Delete a view and confirm it's removed from dropdown
   - Test localStorage persistence across page refreshes

3. Test Decimals Control:
   - Change decimal places from 0 to 4
   - Verify all table columns update (RMSE, SMAPE, R², DW, Max P, Score)
   - Check both test and train metrics update when displayed

4. Test UI Responsiveness:
   - Verify grid layout on mobile (1 column)
   - Verify grid layout on tablet (3 columns)
   - Verify grid layout on desktop (5 columns)

## Reference
- Plotly Dash implementation: `py_visualize/dash/layouts/model_comparison.py` (lines 137-300)
- React Modal component: `react-dashboard/frontend/src/components/ui/Modal.tsx`
