import { test, expect } from '@playwright/test';
import { JODI, chartCard, openExplore, readCsv, readPlot, removeStored, uploadOnDataTab } from './exploreSetup';

/**
 * E4 (review of the other Explore plots): the charts describe the whole file,
 * not its first 5,000 rows.
 *
 * Real repo data: backend/sample_data/jodi_crude_production.csv, one of the
 * dashboard's own sample datasets: 13,121 rows, monthly from 2002-01 to
 * 2024-06, ordered by date.
 *
 * Before: the page header and the Total Rows tile read 5,000 rows, and the
 * time series stopped at 2010-07 while the Date Range tile next to it read
 * 2002-01 to 2024-06. Nothing on the page said rows had been left out.
 */
test.describe('ACCEPT-EXPLORE-E4-ROWS', () => {
  test('the row count and the time series reach the end of a 13,121 row file', async ({ page }) => {
    test.setTimeout(240_000);
    const { header, rows } = readCsv(JODI);
    const dates = rows.map((row) => row[header.indexOf('date')]).sort();
    const lastMonth = dates[dates.length - 1].slice(0, 7);
    expect(rows.length).toBeGreaterThan(5_000);

    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, JODI);
      await openExplore(page);

      const banner = page.getByText(/^Exploring:/).first().locator('xpath=..');
      const bannerText = (await banner.innerText()).replace(/\s+/g, ' ');
      console.log(`[e4-rows] header: ${bannerText}`);
      expect(bannerText).toContain(`${rows.length.toLocaleString('en-US')} rows`);

      const series = await chartCard(page, 'time-series', /^Time Series(?! Decomposition)/);
      const plotted = (await readPlot(series)).traces.flatMap((t) => t.x).map((v) => String(v).slice(0, 7)).sort();
      console.log(`[e4-rows] time series runs ${plotted[0]} to ${plotted[plotted.length - 1]} (file ends ${lastMonth})`);
      expect(plotted[plotted.length - 1]).toBe(lastMonth);
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
