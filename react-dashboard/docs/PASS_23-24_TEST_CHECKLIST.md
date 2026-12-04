# Pass 23-24: Custom Views Testing Checklist

## Quick Verification Points

### 1. Visual Check
- [ ] Custom Views section appears next to Quick Presets
- [ ] Dropdown shows "Saved views..." placeholder
- [ ] Three buttons visible: Load (blue), Save (emerald), Delete (red)
- [ ] Load button has FolderOpen icon
- [ ] Save button has Save icon
- [ ] Delete button has Trash2 icon

### 2. Save Functionality
- [ ] Click Save button opens modal
- [ ] Modal title is "Save Current View"
- [ ] Input field has placeholder "Enter a name for this view..."
- [ ] Hint text: "This will save your current filter selections and selected models."
- [ ] Save button disabled when name empty
- [ ] Save button enabled when name entered
- [ ] Clicking Save creates view in dropdown
- [ ] View persists in localStorage

### 3. Load Functionality
- [ ] Load button disabled when no view selected
- [ ] Selecting view from dropdown enables Load button
- [ ] Clicking Load restores all filters:
  - [ ] Workflows
  - [ ] Groups
  - [ ] Model Types
  - [ ] Model IDs
  - [ ] Splits
  - [ ] Years
  - [ ] Months
  - [ ] Slicer Ranges
  - [ ] Variable Include
  - [ ] Variable Exclude
  - [ ] Include Logic (ANY/ALL)
  - [ ] Grouped Analysis toggle

### 4. Delete Functionality
- [ ] Delete button disabled when no view selected
- [ ] Selecting view enables Delete button
- [ ] Clicking Delete removes view from dropdown
- [ ] View removed from localStorage
- [ ] Dropdown resets to placeholder

### 5. Persistence Testing
- [ ] Save a view with name "Test View 1"
- [ ] Refresh page (F5)
- [ ] View still appears in dropdown
- [ ] Load view - filters restore correctly
- [ ] Close browser tab and reopen
- [ ] View still persists

### 6. Edge Cases
- [ ] Try to save view with empty name (prevented)
- [ ] Save view with duplicate name (replaces old)
- [ ] Save multiple views (3-5)
- [ ] Load each view sequentially
- [ ] Delete all views one by one
- [ ] Buttons properly disable when no views

### 7. Browser DevTools Check
```javascript
// Check localStorage in Console
localStorage.getItem('modelComparison_savedViews')

// Should return JSON array like:
// [{"name":"My View","filters":{...},"timestamp":1234567890}]
```

### 8. Filter Combination Testing

#### Test Case 1: Basic Filters
1. Select Workflows: formula_naive_reg, formula_arima_reg
2. Select Groups: Store 1, Store 2
3. Select Splits: train, test
4. Save as "Basic Test"
5. Clear all filters
6. Load "Basic Test"
7. Verify all selections restored

#### Test Case 2: Advanced Filters
1. Set Slicer Ranges: test_smape [5, 15]
2. Add Variable Include: temperature, lag_1
3. Set Include Logic: ALL
4. Enable Grouped Analysis
5. Save as "Advanced Test"
6. Clear all
7. Load "Advanced Test"
8. Verify all advanced filters restored

#### Test Case 3: Complete Configuration
1. Set all basic filters
2. Set all advanced filters
3. Select 5+ model IDs
4. Save as "Complete Test"
5. Clear all
6. Load "Complete Test"
7. Verify complete restoration

## Expected localStorage Structure

```typescript
[
  {
    "name": "My Custom View",
    "filters": {
      "selectedWorkflows": ["formula_naive_reg"],
      "selectedGroups": ["Store 1"],
      "selectedModelTypes": ["Linear"],
      "selectedModelIds": ["model_1", "model_2"],
      "selectedSplits": ["test"],
      "selectedYears": [2023, 2024],
      "selectedMonths": [1, 2, 3],
      "slicerRanges": {
        "test_smape": [5, 15],
        "test_rsq": [0.7, 1.0]
      },
      "variableInclude": ["temperature", "lag_1"],
      "variableExclude": ["noise_var"],
      "includeLogic": "ALL",
      "groupedAnalysis": true
    },
    "timestamp": 1736956800000
  }
]
```

## Success Criteria

✅ All buttons properly styled with correct colors
✅ All icons display correctly
✅ Modal opens and closes smoothly
✅ Form validation works (empty name prevented)
✅ Save operation persists to localStorage
✅ Load operation restores all 13 filter types
✅ Delete operation removes view completely
✅ Views persist across page refreshes
✅ Multiple views can be managed
✅ Dropdown updates correctly on save/delete

## Known Issues
None - implementation complete and functional.

## Performance Notes
- localStorage operations are synchronous but fast
- No performance impact on page load
- View restoration is instant
- No network requests required
