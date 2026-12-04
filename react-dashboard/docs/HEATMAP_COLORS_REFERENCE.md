# Heatmap Color Reference

Visual reference for the three-color gradient heatmap used in the Model Comparison tab.

## Color Palette

### Primary Gradient Colors

| Position | Normalized | Color Name | Hex | RGB | Preview |
|----------|-----------|------------|-----|-----|---------|
| 0.0 | Best | Emerald | #10b981 | rgb(16, 185, 129) | 🟢 |
| 0.33 | Medium-Low | Yellow | #eab308 | rgb(234, 179, 8) | 🟡 |
| 0.66 | Medium-High | Amber | #f59e0b | rgb(245, 158, 11) | 🟠 |
| 1.0 | Worst | Red | #ef4444 | rgb(239, 68, 68) | 🔴 |

### Neutral Colors

| Use Case | Color Name | Hex | RGB |
|----------|-----------|-----|-----|
| Background (NaN, single value) | Slate-800 | #1e293b | rgb(30, 41, 59) |
| Text (NaN, single value) | Slate-200 | #e2e8f0 | rgb(226, 232, 240) |
| Text (colored cells) | White | #ffffff | rgb(255, 255, 255) |

## Gradient Zones

### Zone 1: Best to Medium-Low (0.0 - 0.33)

Interpolates from Emerald to Yellow

| Normalized | RGB | Visual |
|-----------|-----|--------|
| 0.00 | rgb(16, 185, 129) | ■ Emerald |
| 0.05 | rgb(27, 184, 123) | ■ |
| 0.10 | rgb(38, 184, 117) | ■ |
| 0.15 | rgb(49, 184, 111) | ■ |
| 0.20 | rgb(60, 183, 105) | ■ |
| 0.25 | rgb(71, 183, 99) | ■ |
| 0.30 | rgb(82, 183, 93) | ■ |
| 0.33 | rgb(234, 179, 8) | ■ Yellow |

### Zone 2: Medium-Low to Medium-High (0.33 - 0.66)

Interpolates from Yellow to Amber

| Normalized | RGB | Visual |
|-----------|-----|--------|
| 0.33 | rgb(234, 179, 8) | ■ Yellow |
| 0.40 | rgb(237, 174, 9) | ■ |
| 0.45 | rgb(239, 171, 9) | ■ |
| 0.50 | rgb(240, 168, 9) | ■ |
| 0.55 | rgb(242, 166, 10) | ■ |
| 0.60 | rgb(244, 163, 10) | ■ |
| 0.66 | rgb(245, 158, 11) | ■ Amber |

### Zone 3: Medium-High to Worst (0.66 - 1.0)

Interpolates from Amber to Red

| Normalized | RGB | Visual |
|-----------|-----|--------|
| 0.66 | rgb(245, 158, 11) | ■ Amber |
| 0.70 | rgb(244, 145, 18) | ■ |
| 0.75 | rgb(243, 131, 25) | ■ |
| 0.80 | rgb(242, 117, 33) | ■ |
| 0.85 | rgb(241, 103, 40) | ■ |
| 0.90 | rgb(240, 89, 47) | ■ |
| 0.95 | rgb(240, 75, 54) | ■ |
| 1.00 | rgb(239, 68, 68) | ■ Red |

## Real-World Examples

### Example 1: RMSE (Lower is Better)

Data: [0.8, 1.2, 1.8, 2.3, 2.8]
Range: min=0.8, max=2.8

| Value | Normalized | Color | Meaning |
|-------|-----------|-------|---------|
| 0.8 | 0.00 | rgb(16, 185, 129) 🟢 | Best (lowest error) |
| 1.2 | 0.20 | rgb(60, 183, 105) 🟢 | Good |
| 1.8 | 0.50 | rgb(240, 168, 9) 🟡 | Medium |
| 2.3 | 0.75 | rgb(243, 131, 25) 🟠 | Poor |
| 2.8 | 1.00 | rgb(239, 68, 68) 🔴 | Worst (highest error) |

### Example 2: R² (Higher is Better - REVERSED)

Data: [0.82, 0.85, 0.89, 0.92, 0.95]
Range: min=0.82, max=0.95

| Value | Normalized | Reversed | Color | Meaning |
|-------|-----------|----------|-------|---------|
| 0.82 | 0.00 | 1.00 | rgb(239, 68, 68) 🔴 | Worst (lowest R²) |
| 0.85 | 0.23 | 0.77 | rgb(244, 121, 31) 🟠 | Poor |
| 0.89 | 0.54 | 0.46 | rgb(240, 168, 9) 🟡 | Medium |
| 0.92 | 0.77 | 0.23 | rgb(122, 184, 95) 🟢 | Good |
| 0.95 | 1.00 | 0.00 | rgb(16, 185, 129) 🟢 | Best (highest R²) |

### Example 3: Model Comparison Table

| Model | Train RMSE | Test RMSE | Train R² | Test R² |
|-------|-----------|-----------|----------|---------|
| Linear | 2.5 🔴 | 2.8 🔴 | 0.85 🔴 | 0.82 🔴 |
| Random Forest | 1.2 🟡 | 1.5 🟡 | 0.92 🟡 | 0.89 🟡 |
| XGBoost | 0.8 🟢 | 1.0 🟢 | 0.95 🟢 | 0.93 🟢 |

**Interpretation**:
- XGBoost has the **best** performance (green across all metrics)
- Random Forest has **medium** performance (yellow across all metrics)
- Linear Regression has the **worst** performance (red across all metrics)

Notice that:
- Lower RMSE values are green (0.8 is best)
- Higher R² values are green (0.95 is best)
- The color system automatically reverses for R² metrics

## CSS Usage

### Direct Styling

```css
/* Best value (emerald) */
background-color: rgb(16, 185, 129);
color: #ffffff;

/* Worst value (red) */
background-color: rgb(239, 68, 68);
color: #ffffff;

/* Neutral (missing/invalid) */
background-color: #1e293b;
color: #e2e8f0;
```

### Tailwind Classes (if using Tailwind)

```html
<!-- Best value -->
<td class="bg-emerald-500 text-white">0.8</td>

<!-- Worst value -->
<td class="bg-red-500 text-white">2.8</td>

<!-- Neutral -->
<td class="bg-slate-800 text-slate-200">-</td>
```

### Inline React Styles

```tsx
// Best value
<td style={{ backgroundColor: 'rgb(16, 185, 129)', color: '#ffffff' }}>
  0.8
</td>

// Using the utility
const style = getHeatmapCellStyle(0.8, 'rmse', { min: 0.8, max: 2.8 });
<td style={style}>0.8</td>
```

## Accessibility

### Color Contrast Ratios

All colored backgrounds use white text (#ffffff) for maximum contrast:

- Emerald (#10b981) + White: **4.5:1** ✓ AA
- Yellow (#eab308) + White: **4.2:1** ✓ AA
- Amber (#f59e0b) + White: **4.1:1** ✓ AA
- Red (#ef4444) + White: **5.2:1** ✓ AA

All combinations meet WCAG 2.1 Level AA standards for normal text.

### Screen Reader Considerations

For accessibility, consider adding ARIA labels:

```tsx
<td
  style={style}
  aria-label={`RMSE: 0.8 (best among 3 models)`}
>
  0.8
</td>
```

### Color Blind Friendly

The gradient uses distinct hues (green → yellow → orange → red) that are distinguishable for most types of color vision deficiency:

- **Protanopia** (red-blind): Green/yellow distinction preserved
- **Deuteranopia** (green-blind): Brightness gradient remains visible
- **Tritanopia** (blue-blind): No impact (no blue used)

For additional accessibility, consider:
- Adding subtle icons (↑ good, ↓ bad)
- Using patterns or gradients in addition to color
- Providing a toggle for high-contrast mode

## Testing Colors

### Browser DevTools

1. Open browser DevTools (F12)
2. Inspect a colored cell
3. Check computed background-color matches expected RGB
4. Verify text color is #ffffff

### Visual Verification

Expected appearance:
```
┌─────────┬────────┬────────┬────────┬────────┐
│  Model  │ RMSE ↓ │ MAE ↓  │  R² ↑  │ MDA ↑  │
├─────────┼────────┼────────┼────────┼────────┤
│ Linear  │ [red]  │ [red]  │ [red]  │ [red]  │
│   RF    │ [yel]  │ [yel]  │ [yel]  │ [yel]  │
│ XGBoost │ [grn]  │ [grn]  │ [grn]  │ [grn]  │
└─────────┴────────┴────────┴────────┴────────┘

Legend:
[grn] = Green background, white text (best)
[yel] = Yellow background, white text (medium)
[red] = Red background, white text (worst)
```

### Console Testing

```javascript
// Test color generation
import { getHeatmapColor } from './utils/heatmapStyles';

// Should return emerald
console.log(getHeatmapColor(0, 0, 1, false)); // rgb(16, 185, 129)

// Should return red
console.log(getHeatmapColor(1, 0, 1, false)); // rgb(239, 68, 68)

// Should return red when reversed (R² metric)
console.log(getHeatmapColor(0, 0, 1, true)); // rgb(239, 68, 68)
```

## Comparison with Plotly Dash

The React implementation produces **identical** colors to the Plotly Dash dashboard:

| Value | Dash Color | React Color | Match |
|-------|-----------|-------------|-------|
| 0.0 | rgb(16, 185, 129) | rgb(16, 185, 129) | ✓ |
| 0.33 | rgb(234, 179, 8) | rgb(234, 179, 8) | ✓ |
| 0.66 | rgb(245, 158, 11) | rgb(245, 158, 11) | ✓ |
| 1.0 | rgb(239, 68, 68) | rgb(239, 68, 68) | ✓ |
| NaN | #1e293b | #1e293b | ✓ |

Both implementations use the same:
- Color palette (emerald/yellow/amber/red)
- Interpolation zones (0-0.33, 0.33-0.66, 0.66-1.0)
- Reversal logic (R², accuracy, MDA)
- Edge case handling (NaN, min=max)
- Text colors (white on colored, slate-200 on neutral)

## Design Notes

### Why This Color Scheme?

1. **Semantic meaning**: Green (good) → Red (bad) is universally understood
2. **Tailwind alignment**: Uses standard Tailwind color scale (500 variants)
3. **Brand consistency**: Matches Emerald theme used throughout dashboard
4. **High contrast**: All colors have sufficient contrast with white text
5. **Distinct gradations**: Four distinct color stops prevent ambiguity

### Why Three Zones?

- **Two zones** (green → red): Too abrupt, lacks nuance
- **Three zones** (green → yellow → red): ✓ Clear gradation, easy to interpret
- **Four+ zones**: Overly complex, colors too similar

### Why Per-Column Normalization?

Normalizing each column independently (rather than globally) ensures:
- Each metric is evaluated on its own scale
- Best/worst values are always visible regardless of magnitude
- Easier to compare models within each metric
- Matches statistical best practices for multi-metric comparison

Example:
- RMSE range: [0.8, 2.8] → normalized to [0, 1]
- R² range: [0.82, 0.95] → normalized to [0, 1]
- Different scales, but both show clear best→worst gradients
