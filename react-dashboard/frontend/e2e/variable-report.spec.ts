import { mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FIXTURES, uploadCsv } from './helpers';

/**
 * R32: the Data Explorer download already calls GET /api/data/variable-report
 * with apply_as_of. This flow proves that button returns the one-page pack.
 */
test.describe('E2E-VARIABLE-REPORT', () => {
  test('data explorer downloads the one-page variable report', async ({ page }) => {
    test.setTimeout(120_000);
    await uploadCsv(page, FIXTURES.miniTs);
    await page.goto('/exploration');
    const skip = page.getByRole('button', { name: /skip tour/i });
    if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
      await skip.click();
    }

    const report = page.getByRole('button', { name: 'Variable report' });
    await expect(report).toBeEnabled({ timeout: 30_000 });

    const responsePromise = page.waitForResponse(
      (response) =>
        response.url().includes('/api/data/variable-report/') && response.request().method() === 'GET',
    );
    const downloadPromise = page.waitForEvent('download');
    await report.click();
    const [response, download] = await Promise.all([responsePromise, downloadPromise]);
    expect(response.ok(), await response.text().catch(() => '')).toBeTruthy();

    const saved = await download.path();
    expect(saved).toBeTruthy();
    const html = readFileSync(saved as string, 'utf8');
    for (const section of ['distribution', 'stationarity', 'acf', 'target-relationship', 'selection-votes']) {
      expect(html).toContain(`id="${section}"`);
    }
    expect(download.suggestedFilename()).toMatch(/variable-report\.html$/);

    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({
      path: path.join(artifactDir, 'variable-report.png'),
      fullPage: true,
    });
  });
});
