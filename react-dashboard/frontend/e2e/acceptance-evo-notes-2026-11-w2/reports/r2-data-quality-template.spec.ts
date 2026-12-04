import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { test, expect } from '@playwright/test';
import { applyTemplate, tile } from './reportsRun';

/**
 * R2 (Reports tab, templates): the Data Quality Report template has to work on
 * a dataset uploaded in the Data tab.
 *
 * `_md/__data/refinery_margins.csv` (1920 rows, 20 columns: date, country and
 * 18 numeric columns) is uploaded through the Data tab, then the template is
 * applied in Reports. Today the tiles look for column types named
 * "number"/"float"/"int", while an upload carries "float64"/"int64"/"object"/
 * "datetime64[ns]", so:
 *  - Dataset Overview reports 0 numeric columns, 0 text columns and no date range;
 *  - Correlation Heatmap and Top Correlations say "No data";
 *  - Column Statistics leaves mean/std/min/max empty for every numeric column
 *    (and the tiles only hold the 100 preview rows of the upload, so a mean
 *    computed from them would not be the mean of the 1920 rows the overview
 *    counts);
 *  - the Distribution tile has no column, and its editor offers none to choose.
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REFINERY = path.resolve(HERE, '../../../../../_md/__data/refinery_margins.csv');

/** Mean of a numeric column over every row of the file. */
function columnMean(column: string): number {
  const lines = readFileSync(REFINERY, 'utf8').trim().split(/\r?\n/);
  const idx = lines[0].split(',').indexOf(column);
  const values = lines.slice(1).map((line) => Number(line.split(',')[idx])).filter(Number.isFinite);
  return values.reduce((a, b) => a + b, 0) / values.length;
}

test.describe('reports R2 data quality template', () => {
  test('describes an uploaded dataset', async ({ page }) => {
    test.setTimeout(240_000);
    await page.addInitScript(() => {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
    });
    await page.goto('/workflow/data');
    const input = page.getByTestId('data-upload-input');
    await expect(input).toBeAttached({ timeout: 30_000 });
    await input.setInputFiles(REFINERY);
    await page.waitForFunction(
      () => {
        try {
          const parsed = JSON.parse(localStorage.getItem('workflow-storage') ?? '{}');
          return Boolean(parsed?.state?.dataConfig?.selectedFileId);
        } catch {
          return false;
        }
      },
      undefined,
      { timeout: 60_000 },
    );
    await expect(page.getByText('refinery_kbd').first()).toBeVisible({ timeout: 30_000 });

    await page.getByRole('navigation', { name: 'Primary' }).getByRole('button', { name: 'Reports', exact: true }).click();
    await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 30_000 });
    await applyTemplate(page, 'Data Quality Report');

    // Dataset Overview counts the 18 numeric columns and gives the date range.
    const overview = tile(page, 'Dataset Overview');
    await expect(overview.locator('tbody tr').first()).toBeVisible({ timeout: 30_000 });
    const overviewRows = await overview.locator('tbody tr').evaluateAll((rows) =>
      Object.fromEntries(
        rows.map((row) => [...row.querySelectorAll('td')].map((cell) => (cell.textContent ?? '').trim())),
      ),
    );
    expect.soft(Number(overviewRows['Numeric Columns']), 'numeric columns in the overview').toBe(18);
    expect.soft(overviewRows['Date Range'], 'date range in the overview').toMatch(/2006/);

    // Column Statistics has numbers for a numeric column.
    const stats = tile(page, 'Column Statistics');
    const kbdCells = await stats
      .locator('tbody tr')
      .filter({ hasText: 'refinery_kbd' })
      .first()
      .locator('td')
      .allInnerTexts();
    expect.soft(kbdCells.length, 'cells in the refinery_kbd row').toBeGreaterThan(4);
    expect
      .soft(kbdCells.filter((cell) => /^-?\d+(\.\d+)?$/.test(cell.trim().replace(/,/g, ''))).length, `numeric cells in the refinery_kbd row (${kbdCells.join(' | ')})`)
      .toBeGreaterThanOrEqual(6);

    // The mean is the mean of the whole file, unless the tile says it is a sample.
    const statsText = await stats.innerText();
    const shownMean = Number((kbdCells[4] ?? '').replace(/,/g, ''));
    const fullMean = columnMean('refinery_kbd');
    expect
      .soft(
        Math.abs(shownMean - fullMean) <= Math.abs(fullMean) * 0.005 || /first \d+ rows|sample|preview/i.test(statsText),
        `refinery_kbd mean shown as "${kbdCells[4]}"; over all rows it is ${fullMean.toFixed(2)}`,
      )
      .toBeTruthy();

    // The three numeric charts draw something.
    for (const title of ['Correlation Heatmap', 'Top Correlations', 'Distribution']) {
      const chart = tile(page, title);
      await expect(chart).toBeVisible();
      expect.soft(await chart.innerText(), `"${title}" tile`).not.toMatch(/No data/i);
      expect
        .soft(await chart.locator('.js-plotly-plot, svg[viewBox]:not(.lucide)').count(), `"${title}" chart`)
        .toBeGreaterThan(0);
    }
  });
});
