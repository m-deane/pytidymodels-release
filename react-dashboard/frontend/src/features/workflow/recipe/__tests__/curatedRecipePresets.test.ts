/**
 * Regression: the curated "Full TS Pipeline" preset's step_rolling entry sent
 * `min_periods: 1` as a param -- but step_rolling's real params are `window`,
 * `stats`, `closed`, `group_by` (min_periods belongs to step_expanding, not
 * step_rolling). The executor's step_rolling branch never reads min_periods
 * at all, so it silently no-op'd -- a dead param a user could "configure"
 * with zero effect.
 */
import { describe, it, expect } from 'vitest';
import { CURATED_RECIPE_PRESETS } from '../curatedRecipePresets';

const STEP_ROLLING_PARAMS = new Set(['window', 'stats', 'closed', 'group_by']);

describe('CURATED_RECIPE_PRESETS — step_rolling never carries dead params', () => {
  it('no curated preset step_rolling entry sends a param outside its real signature', () => {
    for (const preset of CURATED_RECIPE_PRESETS) {
      for (const step of preset.steps) {
        if (step.type !== 'step_rolling') continue;
        const unknownParams = Object.keys(step.params ?? {}).filter(
          (name) => !STEP_ROLLING_PARAMS.has(name),
        );
        expect(unknownParams, `preset "${preset.label}" step_rolling has unknown params`).toEqual(
          [],
        );
      }
    }
  });

  it('the Full TS Pipeline preset no longer sends min_periods to step_rolling', () => {
    const preset = CURATED_RECIPE_PRESETS.find((p) => p.value === 'full_ts');
    const rollingStep = preset?.steps.find((s) => s.type === 'step_rolling');
    expect(rollingStep?.params).not.toHaveProperty('min_periods');
  });
});
