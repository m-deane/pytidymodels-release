import { test, expect, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * F1: choosing a saved dataset on the Feature Selection page.
 *
 * Real backend, real repo data (react-dashboard/backend/sample_data/preem.csv).
 * The dataset is uploaded through /api/data/upload, which is how the Data tab
 * stores it, so it appears in GET /api/data/datasets.
 *
 * Before: the "Or a saved dataset" select was pinned to value="" and snapped
 * back to "Choose a saved dataset..." after every choice, so the picker never
 * showed which saved dataset was selected.
 */
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PREEM = path.resolve(__dirname, '../../../../backend/sample_data/preem.csv');

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  for (let i = 0; i < 4; i += 1) {
    if (await skip.isVisible({ timeout: 750 }).catch(() => false)) await skip.click();
  }
}

async function openPage(page: Page) {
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
  await page.goto('/feature-selection');
  await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({
    timeout: 90_000,
  });
  await dismissTour(page);
}

test.describe('ACCEPT-FEATSEL-F1', () => {
  test('a chosen saved dataset stays selected in the picker', async ({ page }) => {
    test.setTimeout(180_000);
    const upload = await page.request.post('/api/data/upload', {
      multipart: {
        file: { name: 'preem.csv', mimeType: 'text/csv', buffer: readFileSync(PREEM) },
      },
    });
    expect(upload.ok()).toBeTruthy();
    const fileId: string = (await upload.json()).file_id;

    try {
      await openPage(page);
      const saved = page.locator('#fs-saved');
      await expect(saved.locator(`option[value="${fileId}"]`)).toHaveCount(1, { timeout: 30_000 });
      await saved.selectOption(fileId);

      // The dataset is loaded and profiled...
      await expect(
        page.getByTestId('fs-outcome-select').locator('option', { hasText: /^target$/ }),
      ).toHaveCount(1, { timeout: 60_000 });
      // ...and the picker shows the saved dataset that was chosen.
      await expect(saved).toHaveValue(fileId);
    } finally {
      await page.request.delete(`/api/data/datasets/${fileId}?delete_data=true`);
    }
  });
});
