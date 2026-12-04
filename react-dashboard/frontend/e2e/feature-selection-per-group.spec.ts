import { test, expect, type Page } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * Feature Selection per-group mode on the real backend, nothing stubbed.
 *
 * Fixture e2e/fixtures/closure_panel.csv: columns date, region, y, x1; region
 * North has 48 rows and South 20. With the default minimum of 30 rows per
 * group, North runs on its own rows and South is reported as skipped with its
 * row count. The page must not scroll sideways at 390 px or 1440 px.
 */
const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE = path.join(HERE, 'fixtures', 'closure_panel.csv');
const METHOD = 'step_select_variance_threshold';

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) await skip.click();
}

async function sidewaysScroll(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
}

for (const viewport of [
  { width: 390, height: 844 },
  { width: 1440, height: 900 },
]) {
  test(`per-group run at ${viewport.width}px: North runs, South is skipped`, async ({ page }) => {
    test.setTimeout(300_000);
    await page.setViewportSize(viewport);
    await page.goto('/feature-selection');
    await dismissTour(page);
    await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({
      timeout: 90_000,
    });

    await page.locator('#fs-upload').setInputFiles(FIXTURE);
    const outcome = page.getByTestId('fs-outcome-select');
    await expect(outcome.locator('option', { hasText: /^y$/ })).toHaveCount(1, { timeout: 60_000 });
    await outcome.selectOption('y');
    await page.locator('#fs-date').selectOption('date');
    await dismissTour(page);

    // Off by default, and needs a group column.
    const toggle = page.getByTestId('fs-per-group-toggle');
    await expect(toggle).not.toBeChecked();
    await expect(toggle).toBeDisabled();
    await page.locator('#fs-group').selectOption('region');
    await expect(toggle).toBeEnabled();
    await toggle.check();
    await expect(page.getByTestId('fs-min-group-rows')).toHaveValue('30');

    const picker = page.getByTestId('fs-group-picker');
    await expect(picker).toContainText('North', { timeout: 60_000 });
    await expect(picker).toContainText('48 rows');
    await expect(picker).toContainText('20 rows, will be skipped');

    const search = page.getByLabel('Search methods');
    await search.fill(METHOD);
    await page.getByLabel(`Select ${METHOD}`).check();

    // 1 method x 1 eligible group x (1 + 0 folds).
    await expect(page.getByTestId('fs-task-count')).toContainText('1 task (1 method × 1 group × (1 + 0 folds))');
    const run = page.getByTestId('fs-run');
    await expect(run).toBeEnabled();
    await run.click();

    const skipped = page.getByTestId('fs-groups-skipped');
    await expect(skipped).toBeVisible({ timeout: 240_000 });
    await expect(skipped).toContainText('South: 20 usable rows, fewer than the minimum of 30 per group');
    await expect(page.getByTestId('fs-view-group')).toHaveValue('North');
    const results = page.getByTestId('fs-results-table');
    await expect(results.getByRole('row').filter({ hasText: METHOD })).toContainText(/ok/i);
    await expect(page.getByText('48', { exact: true }).first()).toBeVisible();

    const matrix = page.getByTestId('fs-group-matrix');
    await expect(matrix).toBeVisible();
    await expect(matrix.getByRole('columnheader', { name: /North/ })).toBeVisible();
    await expect(matrix.getByRole('columnheader', { name: /South/ })).toHaveCount(0);
    const cross = page.getByTestId('fs-cross-group-table');
    await expect(cross.getByRole('row').filter({ hasText: 'x1' })).toContainText('1 / 1');
    await expect(page.getByTestId('fs-cross-k')).toHaveValue('1');

    for (const id of ['fs-export-long-csv', 'fs-export-matrix-csv', 'fs-export-cross-csv']) {
      const [download] = await Promise.all([page.waitForEvent('download'), page.getByTestId(id).click()]);
      expect(download.suggestedFilename()).toMatch(/\.csv$/i);
    }
    const [longDownload] = await Promise.all([
      page.waitForEvent('download'),
      page.getByTestId('fs-export-long-csv').click(),
    ]);
    const longPath = await longDownload.path();
    const { readFileSync } = await import('node:fs');
    const longCsv = readFileSync(longPath, 'utf-8');
    expect(longCsv.split('\n')[0]).toBe('group,method,feature,selection,score');
    expect(longCsv).toContain(`North,${METHOD},x1,kept,`);
    expect(longCsv).not.toContain('South');

    expect(await sidewaysScroll(page)).toBeLessThanOrEqual(0);
  });
}
