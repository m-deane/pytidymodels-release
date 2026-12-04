import { test, expect } from '@playwright/test';
import { REFINERY, chartCard, openExplore, readCsv, readPlot, removeStored, uploadOnDataTab } from './exploreSetup';

/**
 * E4 (review of the other Explore plots): the time series shows each
 * observation on its own date in every time zone.
 *
 * Real repo data: backend/sample_data/refinery_margins.csv, monthly
 * observations dated the first of each month, 2006-01-01 to 2021-12-01.
 *
 * Before, in a browser east of UTC (here Europe/Stockholm), every point sat
 * one day early: the series ran 2005-12-31 to 2021-11-30.
 */
test.use({ timezoneId: 'Europe/Stockholm' });

test.describe('ACCEPT-EXPLORE-E4-TIMEZONE', () => {
  test('first-of-month observations stay on the first of the month', async ({ page }) => {
    test.setTimeout(180_000);
    const { header, rows } = readCsv(REFINERY);
    const dates = rows.map((row) => row[header.indexOf('date')]).sort();

    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, REFINERY);
      await openExplore(page);

      const series = await chartCard(page, 'time-series', /^Time Series(?! Decomposition)/);
      const plotted = (await readPlot(series)).traces.flatMap((t) => t.x).map((v) => String(v).slice(0, 10)).sort();
      console.log(`[e4-timezone] plotted ${plotted[0]} to ${plotted[plotted.length - 1]}; file ${dates[0]} to ${dates[dates.length - 1]}`);
      expect(plotted[0]).toBe(dates[0]);
      expect(plotted[plotted.length - 1]).toBe(dates[dates.length - 1]);
      expect(plotted.every((day) => day.endsWith('-01'))).toBeTruthy();
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
