/**
 * Recipe-config UX quick-wins (recipe_config_review_2026-06-19): QW1.
 *
 * These pin the source-level contract for the un-gated leak-safety controls
 * without booting the whole store-connected studio (mirrors the
 * recipeStepCardA11y.test.ts approach).
 *
 *   QW1 — leak-sensitive steps render the Columns selector + leak HelpTooltip
 *         inline on the card (not behind the Settings gear), and lag/rolling
 *         show the "switch to All Numeric" hint.
 *
 * After the classic RecipeManager was removed, the inline-card leak-safety
 * wiring lives in the studio's PipelineCanvas (the StepColumnSelector +
 * leak-sensitive gate); the reusable selector + predicate live in the shared
 * stepHelpers leaf, and the deduped PredictorPicker lives in FormulaSurfaces.
 * (The QW4 palette auto-scroll behaviour was classic-only — the studio has no
 * palette swap — so its assertions are intentionally gone.)
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'fs';
import { join } from 'path';

const ROOT = join(__dirname, '..', '..');
// The studio canvas owns the inline-card leak-safety wiring (the
// `step-inline-columns` block gated on a leak-sensitive, non-selected step).
const CANVAS = join(ROOT, 'features', 'workflow', 'recipe', 'PipelineCanvas.tsx');
// The leak-safety predicate + the reusable StepColumnSelector live in the
// shared stepHelpers leaf (one source of truth for canvas AND inspector).
const HELPERS = join(ROOT, 'features', 'workflow', 'recipe', 'stepHelpers.tsx');
// The PredictorPicker (and the FormulaValidationIndicator) live in the shared
// FormulaSurfaces leaf, consumed by the studio's RecipeConfigPanel.
const FORMULA_SURFACES = join(ROOT, 'features', 'workflow', 'recipe', 'FormulaSurfaces.tsx');
// The Configure tab panel that renders the PredictorPicker from FormulaSurfaces.
const CONFIG_PANEL = join(ROOT, 'features', 'workflow', 'recipe', 'RecipeConfigPanel.tsx');

const canvas = readFileSync(CANVAS, 'utf8');
const helpers = readFileSync(HELPERS, 'utf8');
const formulaSurfaces = readFileSync(FORMULA_SURFACES, 'utf8');
const configPanel = readFileSync(CONFIG_PANEL, 'utf8');

describe('QW1: un-gated leak-safety on leak-sensitive step cards', () => {
  it('defines a leak-sensitive predicate covering lag/rolling/normalize/scale', () => {
    // The predicate + its step set now live in the shared stepHelpers module.
    expect(helpers).toContain('function isLeakSensitiveStep');
    for (const t of ['step_lag', 'step_rolling', 'step_normalize', 'step_scale']) {
      expect(helpers).toContain(`'${t}'`);
    }
    // Also treats any all_numeric_predictors-defaulting step as leak-sensitive.
    expect(helpers).toMatch(/columnSelector === 'all_numeric_predictors'/);
  });

  it('renders the Columns selector + leak tooltip inline on leak-sensitive cards', () => {
    // Inline block is gated on a leak-sensitive, non-selected step and tagged for
    // tests — this wiring lives in the studio canvas; only the selector component
    // is shared via stepHelpers.
    expect(canvas).toContain('data-testid="step-inline-columns"');
    expect(canvas).toMatch(/isLeakSensitiveStep\(stepDef\) && !isSelected/);
    // The reusable selector carries the leak HelpTooltip copy (one source of truth).
    expect(helpers).toContain('cannot leak the target');
  });

  it('shows the "switch to All Numeric" hint for lag/rolling', () => {
    expect(helpers).toContain('data-testid="step-lag-target-hint"');
    expect(helpers).toContain('Lagging the target? Switch Columns to All Numeric.');
    expect(helpers).toContain('LAG_HINT_STEP_TYPES');
  });

  it('reuses one StepColumnSelector component (no duplicated selector markup)', () => {
    // The component is defined once, in the shared module.
    expect(helpers).toContain('function StepColumnSelector');
    // The leak HelpTooltip `content=` is defined exactly once (inside the
    // reusable selector).
    const tooltipContentOccurrences =
      helpers.split('content="Numeric predictors excludes the outcome').length - 1;
    expect(tooltipContentOccurrences).toBe(1);
    // The canvas imports it and renders it for leak-sensitive cards (one shared
    // component, no duplicated markup).
    expect(canvas).toContain("from './stepHelpers'");
    expect(canvas).toContain('<StepColumnSelector');
  });
});

describe('QW4: PredictorPicker dedupe (single Select All)', () => {
  it('PredictorPicker no longer renders the duplicate "Reset All" button', () => {
    // The two byte-identical buttons collapsed to a single "Select All". The
    // PredictorPicker lives in the shared FormulaSurfaces leaf.
    expect(formulaSurfaces).not.toContain('>Reset All<');
    expect(formulaSurfaces).not.toContain('Reset predictors to all (dot notation)');
    expect(formulaSurfaces).toContain('Select all predictors for formula');
    // And the studio's Configure panel renders the shared PredictorPicker
    // (single source of truth).
    expect(configPanel).toContain("from './FormulaSurfaces'");
    expect(configPanel).toContain('<PredictorPicker');
  });
});
