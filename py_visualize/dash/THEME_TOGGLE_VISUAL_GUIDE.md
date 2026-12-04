# Theme Toggle Visual Guide

## Component Appearance

### Dark Mode (Default)
```
┌─────────────────────────────────────────────────────────────┐
│  Model Health Check Dashboard            py-tidymodels  🌙●─☀│
└─────────────────────────────────────────────────────────────┘
                                                          ▲
                                                          │
                                                   Theme Toggle
```

**Active State:**
- Moon icon: Bright with golden glow
- Sun icon: Muted and grayscale
- Switch: Right position, emerald green
- Container: Subtle emerald background

### Light Mode
```
┌─────────────────────────────────────────────────────────────┐
│  Model Health Check Dashboard            py-tidymodels  🌙─●☀│
└─────────────────────────────────────────────────────────────┘
                                                          ▲
                                                          │
                                                   Theme Toggle
```

**Active State:**
- Moon icon: Muted and grayscale
- Sun icon: Bright with golden glow
- Switch: Left position, light gray
- Container: Minimal background

## Component States

### 1. Default (Emerald Dark Mode)
```css
Container: rgba(16, 185, 129, 0.1) background
Border: 1px solid rgba(16, 185, 129, 0.3)
Moon: opacity: 1, golden glow
Sun: opacity: 0.4, grayscale
Switch: emerald (#10b981), right position
```

### 2. Hover State
```css
Container: rgba(16, 185, 129, 0.15) background
Border: 1px solid rgba(16, 185, 129, 0.5)
Shadow: 0 2px 8px rgba(16, 185, 129, 0.2)
Cursor: pointer
All transitions: 200ms ease-in-out
```

### 3. Focus State (Keyboard)
```css
Switch outline: 2px solid #10b981
Outline offset: 2px
High contrast for accessibility
```

### 4. Switching Animation
```
Step 1: User clicks (0ms)
  └─ Switch begins sliding

Step 2: Icons fade (100ms)
  ├─ Active icon opacity: 1 → 0.4
  └─ Inactive icon opacity: 0.4 → 1

Step 3: Complete (200ms)
  ├─ Switch reaches destination
  ├─ Icons fully transitioned
  ├─ Theme applied to dashboard
  └─ Plotly graphs update (300ms)
```

## Responsive Layout

### Desktop (>768px)
```
┌──────────────┬───────────────┬────────┐
│   Title      │  Brand Text   │ Toggle │
│  (7 cols)    │   (3 cols)    │(2 cols)│
└──────────────┴───────────────┴────────┘

Toggle size: 40px × 22px
Icon size: 18px
Gap: 8px
```

### Mobile (≤768px)
```
┌──────────┬────────┬─────┐
│  Title   │ Brand  │Togl │
│ (6 cols) │(4 cols)│(2)  │
└──────────┴────────┴─────┘

Toggle size: 36px × 20px
Icon size: 16px
Gap: 6px
```

## Color Specifications

### Emerald Accent (Primary)
```
Hex: #10b981
RGB: rgb(16, 185, 129)
RGBA (10%): rgba(16, 185, 129, 0.1)
RGBA (30%): rgba(16, 185, 129, 0.3)
RGBA (50%): rgba(16, 185, 129, 0.5)
```

### Golden Glow (Icon Active)
```
Hex: #fbbf24
RGB: rgb(251, 191, 36)
Drop shadow: 0 0 4px rgba(251, 191, 36, 0.6)
```

### Dark Theme Colors
```
Background: #222
Card background: #303030
Text: #ffffff
Grid: #444
```

### Light Theme Colors
```
Background: #ffffff
Card background: #f8f9fa
Text: #000000
Grid: #e5e5e5
```

## Icon Specifications

### Moon Icon (🌙)
```
Unicode: U+1F319
Size: 18px (desktop), 16px (mobile)
Active: Golden glow filter
Inactive: Grayscale filter, 40% opacity
```

### Sun Icon (☀️)
```
Unicode: U+2600
Size: 18px (desktop), 16px (mobile)
Active: Golden glow filter
Inactive: Grayscale filter, 40% opacity
```

## Toggle Switch Dimensions

### Desktop
```
Track width: 40px
Track height: 22px
Thumb diameter: 16px
Thumb position (off): 2px from left
Thumb position (on): 20px from left (18px translation)
Border radius: 11px (pill shape)
```

### Mobile
```
Track width: 36px
Track height: 20px
Thumb diameter: 14px
Thumb position (off): 2px from left
Thumb position (on): 18px from left (16px translation)
Border radius: 10px (pill shape)
```

## Container Layout
```
┌─────────────────────────────────────┐
│  ┌───┐              ┌──────────┐   │  Padding: 4px 8px
│  │ 🌙│  ┌────────┐  │    ☀️   │   │  Gap: 8px
│  └───┘  │   ●────│  └──────────┘   │  Border radius: 20px
│         └────────┘                  │  Border: 1px solid
└─────────────────────────────────────┘  Background: rgba
```

## Interaction Patterns

### Mouse Interaction
```
1. Hover over container
   └─ Background brightens
   └─ Border brightens
   └─ Glow appears

2. Click switch
   └─ Thumb slides (200ms)
   └─ Icons fade/brighten (200ms)
   └─ Theme changes instantly

3. Hover leave
   └─ Returns to default state
```

### Keyboard Interaction
```
1. Tab to switch
   └─ Focus outline appears

2. Press Space/Enter
   └─ Toggle activates
   └─ Same visual feedback as click

3. Tab away
   └─ Focus outline disappears
```

### Touch Interaction (Mobile)
```
1. Tap container
   └─ No hover state (mobile)
   └─ Immediate toggle

2. Visual feedback
   └─ Brief highlight
   └─ Theme switches
```

## Animation Timeline

```
0ms     ─┬─ User interaction
         │
50ms    ─┼─ Body opacity: 1 → 0.95
         │
100ms   ─┼─ Switch slides to position
         ├─ Icons begin transition
         │
150ms   ─┼─ Stylesheet href updated
         ├─ Body data-theme updated
         │
200ms   ─┼─ Switch reaches destination
         ├─ Icons fully transitioned
         ├─ Body opacity: 0.95 → 1
         │
300ms   ─┼─ Plotly graphs begin update
         │
400ms   ─┴─ All transitions complete
```

## Accessibility Indicators

### Visual
```
Focus ring: 2px solid emerald
Contrast ratio: 4.5:1 minimum (WCAG AA)
Color independent: Icons + position indicate state
```

### Semantic
```
<div role="switch" aria-checked="true|false">
<label> implicit via dbc.Switch
Keyboard navigable (tabindex handled by component)
```

## Common Visual Patterns

### Pattern 1: Clean Alignment
```
Header elements vertically centered
Toggle right-aligned
Maintains visual balance
```

### Pattern 2: Emerald Throughout
```
Toggle accent: emerald
Active graphs: emerald highlights
Buttons: emerald primary
Consistent brand color
```

### Pattern 3: Smooth Transitions
```
All state changes: 200ms
No abrupt color shifts
Professional feel
```

## CSS Class Naming

```
.theme-toggle-container    → Outer wrapper
.theme-switch              → Switch component
.theme-icon                → Icon base styles
.theme-icon-dark          → Moon icon
.theme-icon-light         → Sun icon
```

## Z-Index Layering

```
Layer 3: Focus outline (z-index: 3)
Layer 2: Icons (z-index: 2)
Layer 1: Switch (z-index: 1)
Layer 0: Container (z-index: 0)
```

## Summary

**Visual Identity:**
- Professional emerald accent
- Clear dark/light states
- Smooth, modern transitions

**User Experience:**
- Instant feedback
- Intuitive icons
- Accessible design

**Technical Excellence:**
- Clean code structure
- Performance optimized
- Browser compatible

The theme toggle is both beautiful and functional, enhancing the dashboard's professional appearance while providing essential UX.
