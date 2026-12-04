import { test, expect } from '@playwright/test';
import {
  REFINERY,
  control,
  openExplore,
  openModelDetails,
  readPlot,
  removeStored,
  runAlgeriaLinear,
  scatterCard,
  uploadOnDataTab,
} from './exploreSetup';

/**
 * M3: Model Details "Actual vs Fitted" uses the scatter plot explorer from
 * Explore and has the same functions.
 *
 * Real backend, real repo data: a linear model of refinery_kbd on four crude
 * benchmarks, Algeria's 192 rows of refinery_margins.csv, 80/20 time split.
 *
 * Before: Actual vs Fitted was its own chart with one control, "Color by:"
 * (year, month, month name, quarter). It had no plot type, trend line or
 * facet choice. Its year colouring reused 8 colours and named each colour
 * after the first year that got it, so the 16 years 2006 to 2021 showed as 8
 * legend entries, 2006 to 2013.
 */
const SHARED_CONTROLS = [/^Plot Type$/, /^Color By$/, /^Trendline$/, /^Facet By$/];

test.describe('ACCEPT-EXPLORE-M3', () => {
  test('Actual vs Fitted offers the scatter explorer controls and draws a trend line', async ({ page }) => {
    test.setTimeout(420_000);
    let exploreFileId: string | null = null;
    let runFileId: string | null = null;
    try {
      // The plot types and trend lines the Explore scatter explorer offers.
      exploreFileId = await uploadOnDataTab(page, REFINERY);
      await openExplore(page);
      const explorer = await scatterCard(page);
      const plotTypes = await control(explorer, /^Plot Type$/).locator('option').allInnerTexts();
      const trendlines = await control(explorer, /^Trendline$/).locator('option').allInnerTexts();
      expect(plotTypes.length).toBeGreaterThan(1);

      const run = await runAlgeriaLinear(page.request);
      runFileId = run.fileId;
      await openModelDetails(page, run.jobId);
      await page.getByRole('button', { name: 'Actual vs Fitted', exact: true }).click();
      const view = page.locator('#main-content');
      await expect(view.locator('.js-plotly-plot').first()).toBeVisible({ timeout: 60_000 });

      const labels = await view.locator('label').allInnerTexts();
      const shown = await readPlot(view);
      console.log(`[m3] Actual vs Fitted controls: ${labels.map((l) => l.trim()).filter(Boolean).join(', ')}`);
      console.log(
        `[m3] chart: ${shown.traces.filter((t) => t.mode.includes('markers')).flatMap((t) => t.x).length} points, ` +
          `traces ${shown.traces.map((t) => t.name).join(', ')}`,
      );
      for (const label of SHARED_CONTROLS) {
        await expect(control(view, label), `${label} control in Actual vs Fitted`).toBeVisible({ timeout: 10_000 });
      }
      expect(await control(view, /^Plot Type$/).locator('option').allInnerTexts()).toEqual(plotTypes);
      expect(await control(view, /^Trendline$/).locator('option').allInnerTexts()).toEqual(trendlines);

      // Default view: fitted on x, actuals on y, every scored row, with the perfect-fit line.
      const chart = control(view, /^Plot Type$/).locator(
        'xpath=ancestor::div[.//div[contains(@class,"js-plotly-plot")]][1]',
      );
      let plot = await readPlot(chart);
      const points = plot.traces.filter((t) => t.mode.includes('markers')).flatMap((t) => t.x);
      expect(points.length).toBe(192);
      expect(plot.traces.some((t) => /perfect fit/i.test(t.name))).toBeTruthy();

      await control(view, /^Trendline$/).selectOption({ label: 'OLS' });
      await page.waitForTimeout(1_000);
      plot = await readPlot(chart);
      expect(plot.traces.some((t) => /OLS/.test(t.name)), 'an OLS trend line trace').toBeTruthy();

      // Colour by year: one legend entry per year of the run (2006 to 2021).
      await control(view, /^Trendline$/).selectOption({ label: 'None' });
      await control(view, /^Color By$/).selectOption({ label: 'Year' });
      await page.waitForTimeout(1_000);
      plot = await readPlot(chart);
      const years = plot.traces.filter((t) => t.mode.includes('markers')).map((t) => t.name);
      expect([...new Set(years)].sort()).toEqual(Array.from({ length: 16 }, (_, i) => String(2006 + i)));
    } finally {
      await removeStored(page.request, exploreFileId);
      await removeStored(page.request, runFileId);
    }
  });
});
