import { test, expect, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * F5: plots for Feature Selection results.
 *
 * Real backend, real repo data (react-dashboard/backend/sample_data/preem.csv),
 * two real catalogue steps. Before, the only results chart was the consensus
 * vote bar; the per-method kept/dropped outcome and the per-method scores were
 * text tables only.
 *
 * After:
 * - fs-selection-heatmap: a method x column chart of kept / dropped for every
 *   finished method;
 * - fs-score-chart: a bar chart of the method's scores in its expanded detail.
 */
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PREEM = path.resolve(__dirname, '../../../../backend/sample_data/preem.csv');
const VIF = 'step_vif';
const CORR = 'step_select_corr';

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

test.describe('ACCEPT-FEATSEL-F5', () => {
  test('a run shows a selection heatmap and a per-method score chart', async ({ page }) => {
    test.setTimeout(300_000);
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
      const search = page.getByLabel('Search methods');
      await search.fill(VIF);
      await page.getByLabel(`Select ${VIF}`, { exact: true }).check();
      await search.fill(CORR);
      await page.getByLabel(`Select ${CORR}`, { exact: true }).check();
      await page.getByTestId('fs-run').click();

      const results = page.getByTestId('fs-results-table');
      const vifRow = results.getByRole('row').filter({ hasText: VIF });
      await expect(vifRow).toContainText(/ok/i, { timeout: 240_000 });
      await expect(results.getByRole('row').filter({ hasText: CORR })).toContainText(/ok/i);

      const heatmap = page.getByTestId('fs-selection-heatmap');
      await expect(heatmap).toBeVisible();
      await expect(heatmap.locator('.js-plotly-plot')).toHaveCount(1);

      await vifRow.getByRole('button', { name: 'Show' }).click();
      const scoreChart = page.getByTestId('fs-score-chart');
      await expect(scoreChart).toBeVisible();
      await expect(scoreChart.locator('.js-plotly-plot')).toHaveCount(1);
    } finally {
      await page.request.delete(`/api/data/datasets/${fileId}?delete_data=true`);
    }
  });
});
