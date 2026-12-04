import { test, expect, type Page } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * G5: popup messages in the top right are too large and sit over other
 * elements.
 *
 * The messages are raised through the real Data tab: choosing files that are
 * not CSV or Parquet makes the uploader raise one "Invalid file type" message
 * per file, and those stay until dismissed. The files are real repo files.
 *
 * Before:
 *  - four messages stacked to about half the height of a 1366x768 window;
 *  - on a 390px wide window the message box started left of the screen edge;
 *  - the message covered the page's own action button (Config) at the top right.
 */
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_DASHBOARD = path.resolve(__dirname, '../../../..');
const NOT_DATA_FILES = [
  path.join(REPO_DASHBOARD, 'README.md'),
  path.join(REPO_DASHBOARD, 'DEPLOYMENT.md'),
  path.join(REPO_DASHBOARD, 'frontend', 'package.json'),
  path.join(REPO_DASHBOARD, 'frontend', 'tsconfig.json'),
];

async function openDataTab(page: Page) {
  await page.addInitScript(() => {
    try {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
    } catch {
      /* storage unavailable */
    }
  });
  await page.goto('/workflow/data');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
  await expect(page.getByTestId('data-upload-input')).toBeAttached({ timeout: 90_000 });
}

function notifications(page: Page) {
  return page.getByRole('region', { name: 'Notifications' });
}

test.describe('ACCEPT-GLOBAL-G5', () => {
  test('four messages take no more than a third of the window height', async ({ page }) => {
    await page.setViewportSize({ width: 1366, height: 768 });
    await openDataTab(page);
    await page.getByTestId('data-upload-input').setInputFiles(NOT_DATA_FILES);
    const region = notifications(page);
    await expect(region.getByText(/is not a CSV or Parquet file/).first()).toBeVisible({
      timeout: 15_000,
    });
    // Let every message arrive and the enter animation settle.
    await page.waitForTimeout(1_500);
    const box = await region.boundingBox();
    expect(box).not.toBeNull();
    expect(box!.height).toBeLessThanOrEqual(768 / 3);
    // Nothing is lost: the newest message is on screen.
    await expect(region.getByText(/tsconfig\.json is not a CSV or Parquet file/)).toBeVisible();
  });

  test('on a 390px wide window a message is fully on screen', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await openDataTab(page);
    await page.getByTestId('data-upload-input').setInputFiles(NOT_DATA_FILES[0]);
    const card = notifications(page).getByRole('alert').first();
    await expect(card).toBeVisible({ timeout: 15_000 });
    await page.waitForTimeout(800);
    const box = await card.boundingBox();
    expect(box).not.toBeNull();
    expect(box!.x).toBeGreaterThanOrEqual(0);
    expect(box!.x + box!.width).toBeLessThanOrEqual(390);
  });

  test('a message does not cover the page action button at the top right', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await openDataTab(page);
    const config = page.getByRole('button', { name: /config/i }).first();
    await expect(config).toBeVisible();
    await page.getByTestId('data-upload-input').setInputFiles(NOT_DATA_FILES[0]);
    await expect(notifications(page).getByRole('alert').first()).toBeVisible({ timeout: 15_000 });
    await page.waitForTimeout(800);
    // The control under the middle of the Config button is still that button.
    const reachable = await config.evaluate((button) => {
      const r = button.getBoundingClientRect();
      const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
      return !!top && (top === button || button.contains(top));
    });
    expect(reachable).toBe(true);
  });
});
