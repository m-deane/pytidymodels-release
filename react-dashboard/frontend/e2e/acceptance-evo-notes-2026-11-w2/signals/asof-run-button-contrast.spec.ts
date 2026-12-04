import { test, expect } from '@playwright/test';
import { choosePreset, openSignals, textOnFillContrast } from './signalsSetup';

/**
 * S1: the "Run as-of workflow" button is readable in every theme preset.
 *
 * The Signals tab has two primary buttons. "Run signals" takes its colours from
 * the theme (4.7:1 or better in the dark, light and BP presets). "Run as-of
 * workflow" was white text on a fixed green in every preset: 3.65:1, under the
 * 4.5:1 that 14px text needs.
 */
const AA_NORMAL_TEXT = 4.5;

test.describe('ACCEPT-SIGNALS-S1 as-of run button', () => {
  test('has at least 4.5:1 text contrast in each preset', async ({ page }) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await openSignals(page);
    const low: string[] = [];
    for (const preset of ['dark', 'light', 'bp'] as const) {
      await choosePreset(page, preset);
      const button = page.getByTestId('asof-run');
      await expect(button).toBeEnabled({ timeout: 30_000 });
      // Colours change through a transition; read them once they have settled.
      await page.waitForTimeout(800);
      const ratio = await textOnFillContrast(button);
      console.log(`[s1] ${preset}: Run as-of workflow ${ratio.toFixed(2)}:1`);
      if (ratio < AA_NORMAL_TEXT) low.push(`${preset}: ${ratio.toFixed(2)}:1`);
    }
    expect(low, `presets where the button is under ${AA_NORMAL_TEXT}:1`).toEqual([]);
  });
});
