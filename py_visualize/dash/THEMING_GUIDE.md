# Dashboard Theming Guide

Quick reference for using themes in py-tidymodels dashboards.

## Available Themes

- `'emerald_dark'` - Modern dark theme (default)
- `'light'` - Clean light theme

## Quick Start

### Using Table Components

```python
from py_visualize.dash.components.tables import create_metrics_table

# Use default theme (emerald_dark)
table = create_metrics_table(stats_df, model='model1')

# Use light theme
table = create_metrics_table(stats_df, model='model1', theme='light')
```

### All Table Functions Support Theme Parameter

```python
from py_visualize.dash.components.tables import (
    create_metrics_table,
    create_model_info_table,
    create_dynamic_table,
    create_static_metrics_table,
    create_dynamic_metrics_table,
    create_train_test_info_table,
)

# All accept theme='emerald_dark' or theme='light'
metrics_table = create_metrics_table(stats, theme='emerald_dark')
info_table = create_model_info_table(stats, coefs, theme='light')
dynamic_table = create_dynamic_table(outputs, 'model1', theme='emerald_dark')
```

### Model Comparison Functions

```python
from py_visualize.dash.callbacks.model_comparison_cb import (
    create_summary_stats_table,
    create_metrics_by_aggregation_table,
)

summary = create_summary_stats_table(
    outputs, ['model1'], stats, coefs, theme='light'
)

aggregation = create_metrics_by_aggregation_table(
    outputs, ['model1'], 'rmse', ['month'], theme='emerald_dark'
)
```

## Direct Theme Access

### Get Theme Colors

```python
from py_visualize.dash.themes import get_colors

colors = get_colors('emerald_dark')
# colors['bg_primary']     -> '#0f172a'  (slate-900)
# colors['text_primary']   -> '#e2e8f0'  (slate-200)
# colors['accent']         -> '#10b981'  (emerald-500)
# colors['border']         -> 'rgba(51, 65, 85, 0.5)'
```

### Get DataTable Styles

```python
from py_visualize.dash.themes import get_datatable_styles
from dash import dash_table

styles = get_datatable_styles('emerald_dark')

table = dash_table.DataTable(
    data=df.to_dict('records'),
    columns=[{'name': c, 'id': c} for c in df.columns],
    **styles  # Applies style_cell, style_header, style_table
)
```

### Get Bootstrap Table ClassName

```python
from py_visualize.dash.themes import get_table_className
import dash_bootstrap_components as dbc

class_name = get_table_className('light')
# Returns: 'table table-striped table-hover'

table = dbc.Table([...], className=class_name)
```

### Get Card Styling

```python
from py_visualize.dash.themes import get_card_style
import dash_bootstrap_components as dbc

card_style = get_card_style('emerald_dark')

card = dbc.Card(
    [dbc.CardHeader("Title"), dbc.CardBody("Content")],
    style=card_style
)
```

## Customizing Styles

### Merge Theme with Custom Styles

```python
from py_visualize.dash.themes import get_datatable_styles

styles = get_datatable_styles('emerald_dark')

# Override specific properties
custom_cell = {**styles['style_cell'], 'fontSize': '14px', 'padding': '10px'}
custom_header = {**styles['style_header'], 'fontWeight': '800'}

table = dash_table.DataTable(
    data=df.to_dict('records'),
    columns=columns,
    style_cell=custom_cell,
    style_header=custom_header,
    style_table=styles['style_table'],
)
```

### Use Theme Colors in Custom Components

```python
from py_visualize.dash.themes import get_colors
from dash import html

colors = get_colors('emerald_dark')

custom_div = html.Div(
    "Custom Content",
    style={
        'backgroundColor': colors['card_bg'],
        'color': colors['text_primary'],
        'border': f"1px solid {colors['border']}",
        'padding': '20px',
        'borderRadius': '8px',
    }
)
```

## Theme Properties

### Emerald Dark Theme

```python
{
    'bg_primary': '#0f172a',        # Main background (slate-900)
    'bg_secondary': '#1e293b',      # Chart background (slate-800)
    'bg_tertiary': 'rgba(30, 41, 59, 0.5)',  # Card background
    'text_primary': '#e2e8f0',      # Main text (slate-200)
    'text_secondary': '#94a3b8',    # Secondary text (slate-400)
    'text_dim': '#64748b',          # Dim text (slate-500)
    'accent': '#10b981',            # Emerald-500
    'accent_light': '#34d399',      # Emerald-400
    'accent_dark': '#059669',       # Emerald-600
    'warning': '#f59e0b',           # Amber-500
    'error': '#ef4444',             # Red-500
    'info': '#3b82f6',              # Blue-500
    'success': '#10b981',           # Emerald-500
    'border': 'rgba(51, 65, 85, 0.5)',  # Slate-700/50
    'grid': '#334155',              # Slate-700
    'card_bg': 'rgba(30, 41, 59, 0.5)',
    'hover': 'rgba(51, 65, 85, 0.2)',
    'header_gradient_start': '#059669',  # Emerald-600
    'header_gradient_end': '#047857',    # Emerald-700
}
```

### Light Theme

```python
{
    'bg_primary': '#ffffff',        # White background
    'bg_secondary': '#f8f9fa',      # Light gray background
    'bg_tertiary': '#ffffff',       # White cards
    'text_primary': '#212529',      # Dark gray text
    'text_secondary': '#6c757d',    # Gray text
    'text_dim': '#adb5bd',          # Light gray text
    'accent': '#2e7d32',            # Green-700
    'accent_light': '#4caf50',      # Green-500
    'accent_dark': '#1b5e20',       # Green-900
    'warning': '#ffc107',           # Amber
    'error': '#dc3545',             # Red
    'info': '#0d6efd',              # Blue
    'success': '#28a745',           # Green
    'border': '#dee2e6',            # Light border
    'grid': '#e9ecef',              # Light grid
    'card_bg': '#ffffff',           # White cards
    'hover': 'rgba(0, 0, 0, 0.05)',
    'header_gradient_start': '#2e7d32',  # Green-700
    'header_gradient_end': '#1b5e20',    # Green-900
}
```

## Advanced Helpers

```python
from py_visualize.dash.themes import (
    list_available_themes,
    get_plotly_theme,
    get_bootstrap_theme,
    get_theme_info,
)

# List all themes
themes = list_available_themes()  # ['emerald_dark', 'light']

# Get Plotly template
plotly_template = get_plotly_theme('emerald_dark')  # 'plotly_dark'

# Get Bootstrap theme URL
bootstrap_url = get_bootstrap_theme('light')  # dbc.themes.BOOTSTRAP

# Get theme metadata
info = get_theme_info('emerald_dark')
# {'name': 'Emerald Dark', 'description': '...'}
```

## Best Practices

1. **Use default theme parameter:** Most components default to `'emerald_dark'`
2. **Merge, don't replace:** Use `{**theme_styles, 'custom': 'value'}` pattern
3. **Consistent usage:** Use same theme throughout dashboard or page
4. **Color references:** Use `get_colors()` for custom components
5. **Test both themes:** Ensure components work with both themes

## Migration from Hardcoded Styles

### Before:
```python
table = dash_table.DataTable(
    data=df.to_dict('records'),
    style_cell={
        'backgroundColor': '#ffffff',
        'color': '#212529',
        'border': '1px solid #dee2e6',
    },
    style_header={
        'backgroundColor': '#2e7d32',
        'color': 'white',
    }
)
```

### After:
```python
from py_visualize.dash.themes import get_datatable_styles

styles = get_datatable_styles('emerald_dark')

table = dash_table.DataTable(
    data=df.to_dict('records'),
    **styles
)
```

## Error Handling

All theme functions validate input and provide helpful errors:

```python
from py_visualize.dash.themes import get_colors

# Invalid theme name
try:
    colors = get_colors('invalid_theme')
except ValueError as e:
    print(e)
    # "Unknown theme 'invalid_theme'. Available themes: ['emerald_dark', 'light']"
```

## Complete Example

```python
from dash import Dash, html, dash_table
import dash_bootstrap_components as dbc
from py_visualize.dash.themes import (
    get_colors,
    get_datatable_styles,
    get_bootstrap_theme,
)

# Create app with theme
app = Dash(__name__, external_stylesheets=[get_bootstrap_theme('emerald_dark')])

# Get theme resources
colors = get_colors('emerald_dark')
table_styles = get_datatable_styles('emerald_dark')

# Build layout
app.layout = html.Div([
    dbc.Card([
        dbc.CardHeader(
            "Dashboard Title",
            style={
                'background': f"linear-gradient(to right, {colors['header_gradient_start']}, {colors['header_gradient_end']})",
                'color': 'white',
            }
        ),
        dbc.CardBody([
            dash_table.DataTable(
                data=df.to_dict('records'),
                columns=[{'name': c, 'id': c} for c in df.columns],
                **table_styles
            )
        ])
    ], style={'backgroundColor': colors['card_bg'], 'border': f"1px solid {colors['border']}"})
], style={'backgroundColor': colors['bg_primary'], 'padding': '20px'})
```

## React dashboard presets (opt-in)

The Dash app can use the same `dark` / `light` / `bp` presets as the React
dashboard (`react-dashboard/frontend/src/theme/presets.ts`). `bp` is a neutral
placeholder pending confirmation, not a brand palette.

```python
from py_visualize.dash import create_dashboard

app = create_dashboard(outputs, coefficients, stats, theme_system="presets")
```

Or set `PY_TIDYMODELS_DASH_THEME_SYSTEM=presets`. An explicit argument wins over
the environment variable.

**Rollback.** The default is `theme_system="legacy"`: the original
`emerald_dark` / `light` toggle, unchanged. To go back, pass
`theme_system="legacy"` or unset the environment variable. Nothing in the
legacy path was removed.

How it works:

- `py_visualize/dash/theme_presets.py` holds the token values copied from
  `presets.ts`. `tests/test_visualize/test_dash/test_theme_presets_parity.py`
  fails if they drift.
- `assets/theme_presets.css` is generated from those tokens
  (`python -m py_visualize.dash.theme_presets`) and is inert unless
  `<html data-theme-preset>` is set.
- `assets/theme_presets.js` sets the attribute and re-colours live Plotly
  graphs from the preset's chart tokens. It carries no hex values.
- `theme-store` keeps the legacy value (`emerald_dark` for dark-mode presets,
  `light` for light-mode presets) so existing server callbacks still re-render.
  `preset-store` records the chosen preset.

Limits: server-built figures and DataTable cell styles still use the legacy
two-mode colours, so `bp` charts are re-coloured in the browser after render and
DataTable header colours come from CSS. Callbacks that branch on
`theme == 'emerald_dark'` were not rewritten.
