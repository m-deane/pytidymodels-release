import { test, expect } from '@playwright/test';
import { openBuilderWithPreem } from './builderSetup';

/**
 * W9 (Execute and Execution History review): what a finished run leaves on
 * the Build page.
 *
 * One real run of the default workflow on preem.csv (linear regression,
 * walk-forward validation). Today, after it completes:
 *   - the history entry records a duration of 0 and shows "0ms", while the run
 *     bar beside it shows the real elapsed time;
 *   - the counts read "1 runs", "1 workflows", "1 models";
 *   - the Execution log keeps only its last line, so the progress steps of the
 *     run are gone;
 *   - "Clear history" deletes every entry at once with no way back, unlike
 *     removing a recipe or a step, which both offer Undo.
 */
test.describe('builder W9 execution history', () => {
  test('a finished run records its duration, counts and log, and clearing history can be undone', async ({ page }) => {
    test.setTimeout(300_000);
    await openBuilderWithPreem(page);

    const start = page.getByTestId('start-workflow');
    await expect(start).toBeEnabled({ timeout: 30_000 });
    await start.click();
    await expect(page.getByRole('button', { name: 'View detailed results' })).toBeVisible({ timeout: 240_000 });

    const entry = await page.evaluate(() => {
      const state = JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state;
      return state?.workflowHistory?.[0] ?? null;
    });
    expect(entry, 'the run is recorded in the history').not.toBeNull();
    expect(entry.status).toBe('completed');

    const historyTitle = page.getByText(/^Execution History/).first();
    await expect(historyTitle).toBeVisible();
    await historyTitle.scrollIntoViewIfNeeded();
    await expect(page.getByText(entry.name, { exact: true }).first()).toBeVisible();

    // Duration: a real fit never takes zero milliseconds.
    expect.soft(entry.duration, 'history entry duration').toBeGreaterThan(0);
    await expect.soft(page.getByText('0ms', { exact: true })).toHaveCount(0);

    // Counts agree in number.
    await expect.soft(page.getByText('1 run', { exact: true })).toBeVisible();
    await expect.soft(page.getByText('1 workflow', { exact: true })).toBeVisible();
    await expect.soft(page.getByText('1 model', { exact: true })).toBeVisible();

    // The log keeps the steps of the run, not only the closing line.
    const logLines = page.getByRole('log', { name: 'Execution logs' }).locator('p');
    expect.soft(await logLines.count(), 'execution log lines').toBeGreaterThan(1);

    // Clearing the history offers Undo, and Undo brings the entry back.
    await page.getByRole('button', { name: /clear history/i }).click();
    await expect(page.getByText(entry.name, { exact: true })).toHaveCount(0);
    const undo = page.getByRole('button', { name: 'Undo', exact: true });
    await expect.soft(undo).toBeVisible({ timeout: 5_000 });
    if (await undo.isVisible().catch(() => false)) {
      await undo.click();
      await expect.soft(page.getByText(entry.name, { exact: true }).first()).toBeVisible();
    }
  });
});
