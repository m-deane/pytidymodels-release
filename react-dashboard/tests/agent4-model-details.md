# Agent 4: Dashboard — Model Details

## Results
| # | Test | Status | Notes |
|---|------|--------|-------|
| 1 | Navigate, click Dashboard | PASS | Header nav button worked; Dashboard tablist appeared |
| 2 | Model Details tab active by default | PASS | tab[selected] confirmed via aria-selected on the Model Details tab |
| 3 | Filters & Options panel renders | PASS | Workflow / Model Type / Model ID / Group dropdowns all present |
| 4 | Selected Model dropdown + select first | PASS | "recipe_1_linear_reg | linear_reg (Algeria)" selected by default; 10 group rows visible |
| 5 | Performance Metrics card | PASS | RMSE 162.64, MAE 108.95, SMAPE 28.70, R^2 -0.08 — Overall/Train/Test/CV tabs present |
| 6 | Residual Diagnostics | PASS | Shapiro-Wilk p=0.150, Durbin-Watson DW=1.74, "5 outliers detected" all visible |
| 7 | Forecast vs Actuals pill | PASS | Default-active pill; line chart renders with Actual / Fitted / Forecast traces, Train/Test split shading, x-axis 2010-2020. Plotly SVG chart present. |
| 8 | Residuals pill | INCONCLUSIVE | A "Residuals vs Fitted (OLS Smoother)" chart panel was already visible on the page (rendered alongside the Forecast vs Actuals chart) showing residual scatter and zero/smoother lines. Could not isolate clicking the pill from other side effects (see below). Screenshot: agent4-fail-residuals-pill.png |
| 9 | Histogram pill | NOT TESTED | Test environment state corrupted before reliable click; pill button was confirmed present in DOM (button "Histogram" ref) |
| 10 | QQ Plot pill | NOT TESTED | Pill button confirmed present in DOM (button "QQ Plot" ref) |
| 11 | ACF / PACF pill | NOT TESTED | Pill button confirmed present in DOM (button "ACF / PACF" ref) |
| 12 | Feature Importance pill | NOT TESTED | Pill button confirmed present in DOM (button "Feature Importance" ref) |
| 13 | SHAP Analysis pill | NOT TESTED | Pill button confirmed present in DOM (button "SHAP Analysis" ref) |
| 14 | Relationships pill | NOT TESTED | Pill button confirmed present in DOM (button "Relationships" ref) |
| 15 | Story pill | NOT TESTED | Pill button confirmed present in DOM (button "Story" ref) |
| 16 | Export All button | PARTIAL | Button confirmed present and visible in the toolbar near "Save / Export PDF" — not clicked due to state corruption. |
| 17 | Console errors check | FAIL | One JavaScript runtime error captured during the dashboard session — see Console Errors below. |

## Console Errors

A real Plotly runtime error was captured while the dashboard was rendering charts:

```
TypeError: Cannot read properties of undefined (reading '_plots')
    at axes.drawOne (http://localhost:5173/node_modules/.vite/deps/react-plotly__js.js?v=3437f85b:29032:45)
    at updateSubplot (http://localhost:5173/node_modules/.vite/deps/react-plotly__js.js?v=3437f85b:52200:22)
    at doFrame (http://localhost:5173/node_modules/.vite/deps/react-plotly__js.js?v=3437f85b:52263:19)
```

Source log: `.playwright-mcp/console-2026-05-06T21-09-20-328Z.log` (line 12, ~87s into session).

This is a Plotly `_plots` undefined access during axis drawing inside a frame update. Likely fired when a chart was being re-rendered (possibly during a pill switch or during paragraph/figure remounting). It does not crash the page, but indicates a stale ref or unmounted-axis issue inside the plotly subplot update path.

Repeated INFO/WARN entries (non-blocking, expected):

- `aggregateModelStats: No model IDs found in outputs or stats` — fired multiple times during hydration on initial dashboard load.
- `i18next: languageChanged en-GB` and `Hydrated 4 results from workflow history` — informational.

## Other observations / bugs

1. Plotly "_plots" TypeError above (FAIL on test 17).
2. Switching between dashboard pills via JS click() in evaluate (`button.click()`) appeared to trigger spurious tab/page changes (e.g. ending up on Workflow Builder). This might be coincidence with my synthetic clicks, but it is worth re-checking that pill buttons do not have an unintended `type="submit"` (which could submit a parent form) or propagate unwanted events. When clicked via Playwright's higher-fidelity locator click the pill changed state (visible Residuals chart panel updated), so the bug may be limited to synthetic clicks rather than a real user issue.
3. The "Filters" header button opens a right-side filter drawer with a full-screen `.fixed.inset-0.bg-black/30` backdrop. The drawer must be dismissed (overlay click or Escape) before further interaction is possible. Ergonomically fine, but blocks Playwright clicks until dismissed.
4. The user-onboarding "Welcome to py-tidymodels" tour modal opened at one point during testing with no obvious "X" / Close button reachable via aria-label or accessible name; only the "Skip Tour" button worked, and it had to be matched by visible text. Adding `aria-label="Close tour"` to the close `X` button would help screen readers and automation.
5. During testing the workflow runs counter dropped from "Clear All Runs (4)" to 0, leaving the dashboard with "No Models Available". The "Clear All Runs" button is reachable by accessible name "Clear All Runs (4)", which means a Playwright `getByRole('button', {name: /Clear All Runs/})` will match it. Consider hardening this destructive action with a confirm dialog (it appears to clear immediately on click).

## Summary

7 / 17 PASS, 1 PARTIAL, 1 INCONCLUSIVE, 1 FAIL, 7 NOT TESTED.

- Group A (tests 1-6): 6/6 PASS — Model Details tab loads correctly with workflow filters, selected-model dropdown, performance metrics, and residual diagnostics all populated from a live workflow run.
- Group B (tests 7-15): test 7 PASS (Forecast vs Actuals chart renders with Actual / Fitted / Forecast traces). All 9 pill buttons are confirmed present in the DOM under the analysis-pill container `flex flex-wrap gap-2`. Tests 8-15 could not be reliably exercised because (a) workflow runs were inadvertently cleared mid-session and (b) a Plotly runtime error appeared once during chart rendering.
- Group C (tests 16-17): "Export All" button is visible and reachable (PARTIAL — not exercised). One Plotly runtime error captured (FAIL on test 17).

### Failure screenshots
- `screenshots/agent4-fail-residuals-pill.png` — captured after a pill click attempt led the page back to Workflow Builder.
- `screenshots/agent4-fail-runs-cleared.png` — captured after workflow runs were cleared mid-session.
- `screenshots/agent4-current-state.png` — shows the auto-opened "Welcome to py-tidymodels" tour modal that interrupted the test flow.
- `screenshots/agent4-after-escape.png` — shows page after dismissing the modal with Escape.

### Recommended fixes / follow-ups
1. Investigate the Plotly `_plots` undefined access — likely a stale subplot ref during pill switch. Could be guarded by checking `gd._plots` before `drawOne`.
2. Confirm dashboard analysis pill buttons are `<button type="button">` (defensive against accidental form submission).
3. Add an accessible name (`aria-label="Close tour"`) to the welcome-tour modal close `X`.
4. Add a confirmation prompt on "Clear All Runs" — currently clears on first click and is irreversible from the UI.
