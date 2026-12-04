# Theme Toggle - Quick Usage Guide

## For End Users

### Switching Themes

1. **Locate the toggle** in the top-right corner of the dashboard header
2. **Click the switch** to toggle between themes:
   - Moon icon (🌙) glowing = Dark mode active
   - Sun icon (☀️) glowing = Light mode active
3. **Your preference is saved** automatically and persists across browser sessions

### Keyboard Navigation

1. Press `Tab` until the toggle switch is focused (emerald outline appears)
2. Press `Space` or `Enter` to toggle theme
3. Continue tabbing to navigate other elements

## For Developers

### Basic Implementation

The theme toggle is automatically included when creating a dashboard:

```python
from py_visualize.dash import create_dashboard

# Create dashboard with theme toggle (no extra configuration needed)
app = create_dashboard(
    outputs=outputs,
    coefficients=coefficients,
    stats=stats,
    title="My Dashboard"
)

app.run_server(debug=True, port=8050)
```

### Customizing Default Theme

To change the default theme from emerald dark to light:

```python
# In app.py (line 132)
dcc.Store(id='theme-store', storage_type='local', data='light')

# And update toggle default (line 150)
dbc.Switch(id="theme-toggle", value=False)  # False = light mode
```

### Accessing Current Theme

The current theme is stored in localStorage and can be accessed:

```javascript
// In browser console or custom JavaScript
const currentTheme = localStorage.getItem('dashboard_theme');
console.log(currentTheme);  // 'emerald_dark' or 'light'
```

### Adding Custom Callbacks Based on Theme

You can react to theme changes in your own callbacks:

```python
@app.callback(
    Output('custom-component', 'style'),
    Input('theme-store', 'data')
)
def update_custom_component(theme):
    if theme == 'emerald_dark':
        return {'background': '#222', 'color': '#fff'}
    else:
        return {'background': '#fff', 'color': '#000'}
```

### Programmatically Setting Theme

To set theme programmatically (e.g., based on user profile):

```python
# Method 1: Update dcc.Store initial data
dcc.Store(
    id='theme-store',
    storage_type='local',
    data=user_preferences.get('theme', 'emerald_dark')
)

# Method 2: JavaScript injection on page load
app.clientside_callback(
    """
    function() {
        localStorage.setItem('dashboard_theme', 'light');
        return 'light';
    }
    """,
    Output('theme-store', 'data'),
    Input('url', 'pathname')  # Trigger on page load
)
```

### Disabling Theme Toggle

To remove the toggle (not recommended):

```python
# Comment out or remove the toggle column in app.py
# Lines 144-158
```

### Adding More Themes

To add additional theme options:

1. **Update theme_switcher.js:**
```javascript
const themes = {
    'emerald_dark': 'https://cdn.jsdelivr.net/npm/bootswatch@5.3.0/dist/darkly/bootstrap.min.css',
    'light': 'https://cdn.jsdelivr.net/npm/bootswatch@5.3.0/dist/flatly/bootstrap.min.css',
    'blue_dark': 'https://cdn.jsdelivr.net/npm/bootswatch@5.3.0/dist/cyborg/bootstrap.min.css',
    'purple': 'https://cdn.jsdelivr.net/npm/bootswatch@5.3.0/dist/lux/bootstrap.min.css'
};
```

2. **Replace switch with dropdown:**
```python
# Replace dbc.Switch with dbc.Select
dbc.Select(
    id="theme-toggle",
    options=[
        {'label': '🌙 Emerald Dark', 'value': 'emerald_dark'},
        {'label': '☀️ Light', 'value': 'light'},
        {'label': '💙 Blue Dark', 'value': 'blue_dark'},
        {'label': '💜 Purple', 'value': 'purple'},
    ],
    value='emerald_dark',
    className="theme-select"
)
```

3. **Update callback:**
```python
@app.callback(
    Output('theme-store', 'data'),
    Input('theme-toggle', 'value')
)
def update_theme(theme_name):
    return theme_name
```

## Testing

### Manual Tests

Run these tests after making any changes:

```python
# 1. Start dashboard
python -m pytest tests/test_visualize/ -v  # Run tests first
python examples/dashboard_example.py  # Or your script

# 2. Open browser to http://localhost:8050

# 3. Test sequence:
#    a. Click toggle → Theme switches instantly
#    b. Refresh page → Theme persists
#    c. Open in new tab → Same theme
#    d. Clear localStorage → Defaults to emerald dark
#    e. Tab to toggle + Space → Keyboard works
#    f. Resize window → Toggle remains visible
```

### Automated Tests

Example test for theme persistence:

```python
from selenium import webdriver
from selenium.webdriver.common.by import By
import time

def test_theme_persistence():
    driver = webdriver.Chrome()
    driver.get('http://localhost:8050')

    # Get initial theme
    toggle = driver.find_element(By.ID, 'theme-toggle')
    initial_state = toggle.is_selected()

    # Click toggle
    toggle.click()
    time.sleep(0.5)  # Wait for transition

    # Refresh page
    driver.refresh()
    time.sleep(1)  # Wait for load

    # Check theme persisted
    toggle = driver.find_element(By.ID, 'theme-toggle')
    assert toggle.is_selected() != initial_state

    driver.quit()
```

## Troubleshooting

### Theme doesn't switch
```python
# Check browser console for errors
# Verify theme_switcher.js loaded:
print(os.path.exists('py_visualize/dash/assets/theme_switcher.js'))

# Verify CSS loaded:
print(os.path.exists('py_visualize/dash/assets/theme_toggle.css'))
```

### Theme doesn't persist
```python
# Check localStorage is enabled in browser
# Check dbc.Switch has persistence=True
dbc.Switch(
    id="theme-toggle",
    value=True,
    persistence=True,           # ← Must be True
    persistence_type='local',   # ← Must be 'local'
)
```

### Icons don't show
```python
# Unicode emoji support issue
# Replace with Font Awesome icons:
html.I(className="fas fa-moon", id="dark-icon")
html.I(className="fas fa-sun", id="light-icon")

# Add Font Awesome to external_stylesheets:
external_stylesheets=[
    dbc.themes.DARKLY,
    "https://use.fontawesome.com/releases/v6.1.1/css/all.css"
]
```

### Slow switching
```python
# Check network tab for CDN delays
# Self-host Bootstrap themes:
# 1. Download theme CSS files
# 2. Place in assets/themes/
# 3. Update theme_switcher.js paths:
const themes = {
    'emerald_dark': '/assets/themes/darkly.min.css',
    'light': '/assets/themes/flatly.min.css'
};
```

## Performance Considerations

### CDN vs Self-Hosted

**CDN (Current):**
- Pros: Automatic caching, global delivery
- Cons: Network dependency, privacy concerns

**Self-Hosted:**
- Pros: No external requests, full control
- Cons: Larger app bundle, cache management

### Optimization Tips

1. **Preload themes:**
```html
<link rel="preload" href="theme.css" as="style">
```

2. **Reduce transition time for slow devices:**
```css
@media (prefers-reduced-motion: reduce) {
    * {
        transition: none !important;
    }
}
```

3. **Lazy load Plotly updates:**
```javascript
// Already implemented - 300ms delay
setTimeout(() => updatePlotlyGraphs(), 300);
```

## Best Practices

1. **Don't modify toggle HTML** - Use CSS for visual changes
2. **Keep transition time consistent** - 200ms across all components
3. **Test on mobile** - Ensure toggle is accessible on small screens
4. **Respect user preferences** - Don't override saved theme without reason
5. **Provide feedback** - Icon states should clearly indicate current theme

## Examples

### Example 1: Corporate Dashboard (Light Default)
```python
app = create_dashboard(
    outputs, coefficients, stats,
    title="Q4 Financial Models"
)
# Update line 132: data='light'
# Update line 150: value=False
```

### Example 2: Analytics Dashboard (Dark Default)
```python
app = create_dashboard(
    outputs, coefficients, stats,
    title="Real-Time Analytics"
)
# No changes needed - emerald dark is default
```

### Example 3: Presentation Mode
```python
# Add URL parameter support
@app.callback(
    Output('theme-store', 'data'),
    Input('url', 'search')
)
def set_theme_from_url(search):
    if '?theme=light' in search:
        return 'light'
    return 'emerald_dark'

# Access: http://localhost:8050/?theme=light
```

## Additional Resources

- **Bootstrap Themes:** https://bootswatch.com/
- **Dash Bootstrap Components:** https://dash-bootstrap-components.opensource.faculty.ai/
- **Plotly Theming:** https://plotly.com/python/templates/
- **Accessibility Guidelines:** https://www.w3.org/WAI/WCAG21/quickref/

## Support

For issues or questions:
1. Check browser console for JavaScript errors
2. Verify all files loaded in Network tab
3. Test in incognito mode (rules out extension conflicts)
4. Check py-tidymodels GitHub issues

## Summary

The theme toggle is:
- Zero-configuration for basic use
- Highly customizable for advanced needs
- Production-ready and tested
- Fully documented

Just create your dashboard - the toggle works automatically!
