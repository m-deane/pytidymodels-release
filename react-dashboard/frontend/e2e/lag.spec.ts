import { test, expect } from '@playwright/test';
import { FIXTURES, goToBuild, uploadCsv } from './helpers';

/**
 * E2E-LAG: time-series upload keeps builder shell and Start reachable
 * (lag recipe path smoke — full tune/leaderboard covered by harness elsewhere).
 */
test.describe('E2E-LAG', () => {
  test('mini time-series upload keeps Start and builder shell', async ({ page }) => {
    await uploadCsv(page, FIXTURES.miniTs);
    await goToBuild(page);
    const start = page.getByTestId('start-workflow');
    await expect(start).toBeVisible({ timeout: 30_000 });
    await expect(page.locator('body')).toContainText(/recipe|workflow|model|split/i);
    // Date-bearing upload must keep the run CTA mounted (may still need
    // walk-forward / role tweaks before Start is enabled).
    await expect(page.getByTestId('start-workflow')).toHaveCount(1);
  });
});
