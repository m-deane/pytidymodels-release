import { expect, test } from '@playwright/test';
import { COUNTRIES, openComparison, panelTitled, runNestedRefinery } from './compareRun';

/**
 * Grouped results on a real nested run (refinery_margins.csv, Algeria +
 * Denmark, linear_reg + rand_forest = 4 model/country rows).
 *
 * K4  "Metrics by Aggregation" keeps its table when Grouped Analysis is on.
 * K2  Summary Statistics names each row's group in the table AND the heatmap,
 *     so the per-country rows of one model can be told apart.
 */
test.describe('compare grouped results', () => {
  let jobId = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    jobId = await runNestedRefinery(request);
  });

  test('K4 metrics by aggregation lists the workflows in grouped analysis mode', async ({ page }) => {
    await openComparison(page, jobId);
    await page.getByText('Metrics by Aggregation', { exact: true }).click();
    const panel = panelTitled(page, 'Metrics by Aggregation');
    // Ungrouped baseline: the section has rows.
    await expect(panel.locator('tbody tr').first()).toBeVisible({ timeout: 15_000 });

    await page.getByText('Grouped Analysis', { exact: true }).locator('xpath=..').getByRole('switch').click();

    await expect(panel.getByText('No aggregation data available')).toHaveCount(0);
    // One row per workflow once groups are averaged away.
    await expect(panel.locator('tbody tr')).toHaveCount(2);
  });

  test('K2 summary heatmap rows name their group', async ({ page }) => {
    await openComparison(page, jobId);
    const panel = panelTitled(page, 'Summary Statistics');
    await panel.getByRole('button', { name: 'Heatmap', exact: true }).click();
    await expect(panel.locator('tbody tr').first()).toBeVisible({ timeout: 15_000 });
    for (const country of COUNTRIES) {
      await expect(
        panel.locator('tbody tr', { hasText: country }),
        `heatmap rows for ${country}`,
      ).toHaveCount(2);
    }
  });

  test('K2 summary table rows name their group', async ({ page }) => {
    await openComparison(page, jobId);
    const panel = panelTitled(page, 'Summary Statistics');
    await expect(panel.locator('tbody tr').first()).toBeVisible({ timeout: 15_000 });
    for (const country of COUNTRIES) {
      await expect(
        panel.locator('tbody tr', { hasText: country }),
        `table rows for ${country}`,
      ).toHaveCount(2);
    }
  });
});
