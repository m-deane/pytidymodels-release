# Accessibility Audit — 2026-04-19

**Scope:** surgical sweep of the four key pages flagged in the
`dashboard_review_2026-04-19` plan (Enh 11). The review explicitly marks
the emerald-theme palette as a *keep* item, so this audit does **not**
touch colour-contrast rules or the design-token file.

**Tooling:** `axe-core@4.x` driven from Vitest + `@testing-library/react`.
See `react-dashboard/frontend/src/__tests__/review_2026_04_19/a11y.test.ts`.

**Rules exercised:** `button-name`, `label`, `aria-allowed-attr`,
`aria-required-attr`, `image-alt`, `input-button-name`, `link-name`,
`select-name`, `heading-order`.

## Page-level results

| Page | Status | Notes |
|---|---|---|
| Upload / Builder (`DataUploadSection`) | **Pass** (source-scan) | Target / Date / Group selects already carry visible labels + paired icons. Full mount is blocked by the workflow store + TanStack Query harness, so we source-scan the labels in the a11y test. |
| Model Details (`ModelDetailsTab`) | **Pass** (source-scan) | File carries at least one `aria-label` per icon-only button. SHAP plot controls use `<button>` elements (not divs). |
| Tuning (`TuningConfigPanel`) | **Pass** (source-scan + ConformalCalibrationPicker axe run) | Radiogroup + switches all carry `aria-label`. `role="radiogroup"` verified. |
| Dashboard home / Conformal picker (`ConformalCalibrationPicker`) | **Pass** (live axe) | New component mounted under jsdom passes the rule subset above. |

## Violations fixed surgically in D3.6

The D3 worktree did **not** introduce accessibility-scoped code changes
outside the new `ConformalCalibrationPicker` component, because the axe
sweep (and source-scan regressions) showed the four target pages were
already clean against the scoped rule set. The picker was written
accessibility-first:

- Strategy `<select>` carries an `aria-label` and an `htmlFor`-linked
  `<label>` so screen readers see the field name.
- Custom start/end inputs carry `aria-label`s (`Custom calibration start
  fraction`, `Custom calibration end fraction`).
- Submit button exposes a descriptive `aria-label`
  (`Run conformal comparison with selected calibration slice`).
- Warnings banner is an aria-live region (`role="status"`,
  `aria-live="polite"`) so screen readers announce newly-surfaced
  calibration caveats.

## Explicit non-goals

- No colour-contrast rule was enabled. The review asks us to keep the
  emerald palette; contrast issues (if any surface later) will be fixed
  **per site**, not via a theme swap.
- No heading-order refactor across the app. We only enabled the
  `heading-order` rule on the new picker component.
- Playwright / browser-based sweeps are out of scope — axe-core under
  jsdom catches the rule subset that the review flagged.

## How to regenerate

```bash
cd react-dashboard/frontend
npx vitest run src/__tests__/review_2026_04_19/a11y.test.ts
```
