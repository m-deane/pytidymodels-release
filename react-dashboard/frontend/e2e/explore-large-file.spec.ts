import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { test, expect, type ConsoleMessage } from '@playwright/test';
import {
  chartCard,
  control,
  markerTraces,
  readPlot,
  removeStored,
  scatterCard,
  uploadOnDataTab,
} from './acceptance-evo-notes-2026-11-w2/explore/exploreSetup';

/**
 * Explore loads every row of a file, so a large file must still draw.
 *
 * Real repo data: _md/__data/all_commodities_futures_collection.csv, the
 * largest CSV in the repository (135,295 rows, 9 columns, 14 MB).
 *
 * Budgets, on the 4-core development machine while it runs other work:
 *  - first chart on screen within 60 s of opening Explore;
 *  - the scatter explorer drawn within 90 s;
 *  - Kendall correlation (10 column pairs of 135,295 rows) within 30 s;
 *  - a LOWESS trend line over all rows within 30 s.
 * No RangeError (argument-spread limits) and no page error at any point.
 */
const HERE = path.dirname(fileURLToPath(import.meta.url));
const LARGE_FILE = path.resolve(HERE, '../../../_md/__data/all_commodities_futures_collection.csv');
const ROWS = 135_295;

const FIRST_CHART_BUDGET_MS = 60_000;
const SCATTER_BUDGET_MS = 90_000;
const KENDALL_BUDGET_MS = 30_000;
const LOWESS_BUDGET_MS = 30_000;

/** Resolves once the main thread has painted after the last interaction. */
async function settled(page: import('@playwright/test').Page) {
  await page.evaluate(
    () => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))),
  );
}

test.describe('Explore on a 135,295-row file', () => {
  test('draws its charts within budget and without console errors', async ({ page }, testInfo) => {
    test.setTimeout(600_000);
    await page.setViewportSize({ width: 1366, height: 768 });
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(`pageerror: ${error.message}`));
    page.on('console', (message: ConsoleMessage) => {
      if (message.type() !== 'error') return;
      // A font file the dev server will not serve is not a page failure.
      if (/\.woff2?(\?|$)/.test(message.location().url)) return;
      errors.push(`console: ${message.text()}`);
    });

    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, LARGE_FILE);

      const opened = Date.now();
      await page.locator('button[data-nav-id="explore"]').first().click({ timeout: 30_000 });
      await expect(page).toHaveURL(/\/exploration/);
      const banner = page.getByText(/^Exploring:/).first().locator('xpath=..');
      // The page first draws the 100-row preview; wait for the whole file.
      await expect(banner).toContainText(`${ROWS.toLocaleString('en-US')} rows`, { timeout: FIRST_CHART_BUDGET_MS });
      await expect(page.locator('#main-content .js-plotly-plot').first()).toBeVisible({
        timeout: FIRST_CHART_BUDGET_MS,
      });
      await settled(page);
      const firstChartMs = Date.now() - opened;

      const scatter = await scatterCard(page);
      await expect(scatter.locator('.js-plotly-plot').first()).toBeVisible({ timeout: SCATTER_BUDGET_MS });
      await settled(page);
      const scatterMs = Date.now() - opened;
      const plot = await readPlot(scatter);
      const markers = markerTraces(plot);
      const points = markers.reduce((sum, trace) => sum + trace.x.length, 0);

      // Kendall over every row: the method that used to cost n squared per pair.
      const correlation = await chartCard(page, 'correlation', /^Correlation Matrix$/);
      const kendallStarted = Date.now();
      await correlation.getByLabel('Correlation method').selectOption({ label: 'Kendall' });
      await settled(page);
      const kendallMs = Date.now() - kendallStarted;
      await expect(correlation.locator('.js-plotly-plot').first()).toBeVisible();

      const lowessStarted = Date.now();
      await control(scatter, /^Trendline$/).selectOption({ label: 'LOWESS' });
      await settled(page);
      const lowessMs = Date.now() - lowessStarted;
      const withTrend = await readPlot(scatter);
      const trend = withTrend.traces.find((trace) => trace.mode === 'lines');

      console.log(
        `[explore-large] first chart ${firstChartMs} ms, scatter ${scatterMs} ms, ` +
          `Kendall ${kendallMs} ms, LOWESS ${lowessMs} ms; scatter points ${points} (${markers[0]?.type})`,
      );
      await page.screenshot({ path: testInfo.outputPath('explore-135k.png'), fullPage: false });

      expect(firstChartMs, 'time to the first chart').toBeLessThan(FIRST_CHART_BUDGET_MS);
      expect(scatterMs, 'time to the scatter explorer').toBeLessThan(SCATTER_BUDGET_MS);
      expect(kendallMs, 'Kendall correlation over every row').toBeLessThan(KENDALL_BUDGET_MS);
      expect(lowessMs, 'LOWESS over every row').toBeLessThan(LOWESS_BUDGET_MS);
      // Every row with both values is drawn, with WebGL markers at this size.
      expect(points).toBeGreaterThan(100_000);
      expect(points).toBeLessThanOrEqual(ROWS);
      expect(markers[0].type).toBe('scattergl');
      expect(trend, 'a LOWESS line').toBeTruthy();
      expect(trend?.x.length).toBe(500);
      expect(errors, errors.join('\n')).toEqual([]);
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
