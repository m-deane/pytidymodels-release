import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test } from '@playwright/test';

import { FIXTURES, goToBuild, openPredictionAdjustments, openSectionPanel, uploadCsv } from './helpers';

/**
 * Spec target-autopick, AC2 and AC3 (report 08, finding 6).
 * Chromium touch emulation, landscape iPad 12.9.
 */
const PANEL = path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures', 'panel_roles.csv');

test.use({ viewport: { width: 1366, height: 1024 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });

test.describe('target auto-pick', () => {
  for (const [label, fixture] of [
    ['mini_ts.csv (date, x1, y)', FIXTURES.miniTs],
    ['tabular_nodate.csv (x1, x2, y)', FIXTURES.tabular],
    ['price_family.csv (date, price, price_lag1, y)', FIXTURES.priceFamily],
  ] as const) {
    test(`AC2: ${label} loads with y as the target`, async ({ page }) => {
      await uploadCsv(page, fixture);
      await expect(page.getByLabel('Target variable (required)')).toHaveValue('y', { timeout: 30_000 });
    });
  }
});

test.describe('expected signs list predictors only', () => {
  test('AC3: date and grouping columns are not offered a sign', async ({ page }) => {
    await uploadCsv(page, PANEL);
    await expect(page.getByLabel('Target variable (required)')).toHaveValue('sales', { timeout: 30_000 });
    await goToBuild(page);
    await openSectionPanel(page, 'model');
    await openPredictionAdjustments(page);
    const editor = page.getByTestId('expected-signs-editor');
    await expect(editor).toBeVisible({ timeout: 30_000 });
    await expect(editor.getByLabel('price', { exact: true })).toBeVisible();
    await expect(editor.getByLabel('promo', { exact: true })).toBeVisible();
    await expect(editor.getByLabel('date', { exact: true })).toHaveCount(0);
    await expect(editor.getByLabel('region', { exact: true })).toHaveCount(0);
    await expect(editor.getByLabel('sales', { exact: true })).toHaveCount(0);
  });
});
