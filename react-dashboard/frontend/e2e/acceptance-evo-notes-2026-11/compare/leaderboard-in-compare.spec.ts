import { expect, test } from '@playwright/test';
import { openComparison, openDashboard, runNestedRefinery } from './compareRun';

/**
 * L2: the Leaderboard is part of the Compare tab, not a tab of its own.
 * Real nested run (refinery_margins.csv, Algeria + Denmark).
 */
test.describe('leaderboard merged into compare', () => {
  let jobId = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    jobId = await runNestedRefinery(request);
  });

  test('L2 the compare tab carries the leaderboard and its scoring controls', async ({ page }) => {
    await openComparison(page, jobId);
    await expect(page.getByText('Model Leaderboard', { exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole('button', { name: /Pareto front/ })).toBeVisible();
    await expect(page.getByRole('button', { name: /Desirability/ })).toBeVisible();
    // No separate Leaderboard entry in the primary navigation.
    await expect(
      page.getByRole('navigation', { name: 'Primary' }).getByText('Leaderboard', { exact: true }),
    ).toHaveCount(0);
  });

  test('L2 an old leaderboard link lands on the compare tab', async ({ page }) => {
    await openDashboard(page, jobId, '/dashboard/leaderboard');
    await expect(page).toHaveURL(/\/dashboard\/comparison$/, { timeout: 30_000 });
    await expect(page.getByText('Model Leaderboard', { exact: true })).toBeVisible({ timeout: 60_000 });
  });
});
