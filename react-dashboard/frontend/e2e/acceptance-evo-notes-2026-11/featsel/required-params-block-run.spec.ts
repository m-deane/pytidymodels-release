import { test, expect, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * F2 review: a method whose required parameter is unset must not start a run.
 *
 * Real backend, real catalogue, real repo data
 * (react-dashboard/backend/sample_data/preem.csv). step_select_for_model has a
 * required `model_type` (str) parameter. The editor marks it with "*", but the
 * Run button stayed enabled and the run came back as status=error
 * ("missing 1 required positional argument: 'model_type'").
 */
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PREEM = path.resolve(__dirname, '../../../../backend/sample_data/preem.csv');
const STEP = 'step_select_for_model';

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

test.describe('ACCEPT-FEATSEL-F2-REQUIRED', () => {
  test('an unset required parameter blocks the run and names the parameter', async ({ page }) => {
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
      const outcome = page.getByTestId('fs-outcome-select');
      await expect(outcome.locator('option', { hasText: /^target$/ })).toHaveCount(1, { timeout: 60_000 });
      await outcome.selectOption('target');

      await dismissTour(page);
      await page.getByLabel('Search methods').fill(STEP);
      await page.getByLabel(`Select ${STEP}`, { exact: true }).check();

      const run = page.getByTestId('fs-run');
      await expect(run).toHaveText(/^Run 1 method$/);
      await expect(run).toBeDisabled();
      await expect(page.getByText(/model_type/).filter({ visible: true }).first()).toBeVisible();
    } finally {
      await page.request.delete(`/api/data/datasets/${fileId}?delete_data=true`);
    }
  });
});
