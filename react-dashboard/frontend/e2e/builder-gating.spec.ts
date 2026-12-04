import { expect, test } from '@playwright/test';

import { FIXTURES, goToBuild, uploadCsv } from './helpers';

/**
 * Spec builder-gating-fixes, AC1, AC2a and AC2b (report 08, findings 1, 2, 3).
 * AC2c (Fix link routing) is a unit test: in landscape the scroll-spy reading
 * of the selected pill is ambiguous, so it does not discriminate there.
 * mini_ts.csv has 40 daily rows, so the default CV (12-month initial window)
 * cannot make a fold and Start is disabled. Chromium touch emulation only.
 */

const ORIENTATIONS = [
  { name: 'portrait 1024x1366', viewport: { width: 1024, height: 1366 } },
  { name: 'landscape 1366x1024', viewport: { width: 1366, height: 1024 } },
] as const;

for (const o of ORIENTATIONS) {
  test.describe(`builder run gating, ${o.name}`, () => {
    test.use({ viewport: o.viewport, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });

    test.beforeEach(async ({ page }) => {
      await uploadCsv(page, FIXTURES.miniTs);
      await goToBuild(page);
      await expect(page.getByTestId('start-workflow')).toBeAttached({ timeout: 30_000 });
    });

    test('AC1: the run bar is sticky and Start is on screen after jumping to Recipe', async ({ page }) => {
      const position = await page.locator('.run-bar').first().evaluate((el) => getComputedStyle(el).position);
      expect(position).toBe('sticky');
      await page.getByRole('tab', { name: /^Recipe section/ }).click();
      await page.waitForTimeout(800);
      const box = await page.getByTestId('start-workflow').boundingBox();
      expect(box).not.toBeNull();
      expect(box!.y).toBeGreaterThanOrEqual(0);
      expect(box!.y + box!.height).toBeLessThanOrEqual(o.viewport.height);
    });

    test('AC2a: no section reads as ready while the CV preflight disables Start', async ({ page }) => {
      await expect(page.getByTestId('start-workflow')).toBeDisabled();
      const execute = await page.getByRole('tab', { name: /^Execute section/ }).getAttribute('aria-label');
      expect(execute).not.toMatch(/Ready/);
      const split = await page.getByRole('tab', { name: /^Split section/ }).getAttribute('aria-label');
      expect(split).not.toMatch(/— complete —/);
    });

    test('AC2b: the Guided Split section shows why the run is blocked', async ({ page }) => {
      // Exposed text only: the collapsed Customise panel (PanelTier) keeps the
      // message in the DOM under an inert, aria-hidden, zero-height track.
      const shown = await page.locator('#section-split').evaluate((section) =>
        Array.from(section.querySelectorAll('*')).some(
          (el) =>
            el.children.length === 0 &&
            /cannot create any folds|needs at least \d+ rows/i.test(el.textContent ?? '') &&
            !el.closest('[inert],[aria-hidden="true"]'),
        ),
      );
      expect(shown).toBe(true);
    });
  });
}
