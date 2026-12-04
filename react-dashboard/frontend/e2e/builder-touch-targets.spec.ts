import { expect, test, type Locator } from '@playwright/test';

import { FIXTURES, goToBuild, openPredictionAdjustments, openSectionPanel, uploadCsv } from './helpers';

/**
 * Report 08 row 17: the headline "Train set percentage" range, the Model
 * panel's Expected signs and Post-processing fields, and the Execute controls
 * (the always-shown Budget & safeguards block included) reach 44px on a coarse
 * pointer.
 */
const MIN = 44;

const ORIENTATIONS = [
  { name: 'portrait 1024x1366', viewport: { width: 1024, height: 1366 } },
  { name: 'landscape 1366x1024', viewport: { width: 1366, height: 1024 } },
] as const;

async function under44(loc: Locator): Promise<string[]> {
  const out: string[] = [];
  const n = await loc.count();
  for (let i = 0; i < n; i++) {
    const el = loc.nth(i);
    if (!(await el.isVisible())) continue;
    const box = await el.boundingBox();
    if (box && box.height < MIN - 0.5) {
      const label = (await el.getAttribute('aria-label')) ?? (await el.evaluate((e) => e.outerHTML.slice(0, 80)));
      out.push(`${label}: ${Math.round(box.height)}px`);
    }
  }
  return out;
}

for (const o of ORIENTATIONS) {
  test.describe(`touch targets, ${o.name}`, () => {
    test.use({ viewport: o.viewport, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });

    test('headline train-percentage range is at least 44px tall', async ({ page }) => {
      await uploadCsv(page, FIXTURES.miniTs);
      await goToBuild(page);
      const range = page.getByRole('slider', { name: 'Train set percentage' });
      await range.scrollIntoViewIfNeeded();
      await expect(range).toBeVisible({ timeout: 30_000 });
      const box = await range.boundingBox();
      expect(box!.height).toBeGreaterThanOrEqual(MIN - 0.5);
    });

    test('Model panel prediction-adjustment controls are at least 44px tall', async ({ page }) => {
      await uploadCsv(page, FIXTURES.tabular);
      await goToBuild(page);
      await openSectionPanel(page, 'model');
      const toggle = page.locator('#section-model').getByRole('button', { name: /prediction adjustments/i });
      await toggle.scrollIntoViewIfNeeded();
      const toggleBox = await toggle.boundingBox();
      expect(toggleBox!.height).toBeGreaterThanOrEqual(MIN - 0.5);
      await openPredictionAdjustments(page);
      const editor = page.getByTestId('expected-signs-editor');
      await editor.scrollIntoViewIfNeeded();
      await expect(editor).toBeVisible({ timeout: 30_000 });
      const fields = 'select, input:not([type="checkbox"]):not([type="range"])';
      const small = await under44(editor.locator(fields));
      small.push(...(await under44(page.getByTestId('postprocessor-editor').locator(fields))));
      expect(small, small.join('; ')).toEqual([]);
    });

    test('Execute controls are at least 44px tall', async ({ page }) => {
      await uploadCsv(page, FIXTURES.tabular);
      await goToBuild(page);
      const section = page.locator('#section-execute');
      await section.scrollIntoViewIfNeeded();
      // Budget & safeguards is shown before anything is opened.
      const budget = section.getByTestId('budget-safeguards');
      await expect(budget).toBeVisible({ timeout: 30_000 });
      const budgetSmall = await under44(budget.locator('input:not([type="checkbox"]):not([type="range"])'));
      expect(budgetSmall, budgetSmall.join('; ')).toEqual([]);
      await openSectionPanel(page, 'execute');
      const options = section.getByRole('button', { name: /metrics, fitting & execution options/i });
      await options.click();
      const fields = section.locator('input:not([type="checkbox"]):not([type="range"]), select');
      await expect(fields.first()).toBeVisible({ timeout: 30_000 });
      const small = await under44(fields);
      const rows = section.locator('label:has(> input[type="checkbox"])');
      expect(await rows.count()).toBeGreaterThan(0);
      small.push(...(await under44(rows)));
      expect(small, small.join('; ')).toEqual([]);
    });
  });
}
