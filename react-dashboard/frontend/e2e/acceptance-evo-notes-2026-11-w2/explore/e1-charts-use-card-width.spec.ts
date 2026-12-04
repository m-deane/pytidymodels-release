import { test, expect, type Page } from '@playwright/test';
import { REFINERY, chartCard, openExplore, removeStored, uploadOnDataTab } from './exploreSetup';

/**
 * E1: the Explore charts are squashed horizontally and leave most of their
 * card empty.
 *
 * Real backend, real repo data: backend/sample_data/refinery_margins.csv
 * (1,920 rows, 10 countries), uploaded on the Data tab.
 *
 * Before, on any landscape window 1024px or wider, each chart card put its
 * header and its chart together in one 240px column:
 *  - 1366x768: card 1114px wide, chart 208px wide (19%);
 *  - 1920x1080: card 1504px wide, chart 208px wide (14%).
 */
const CARDS: Array<{ key: string; heading: RegExp }> = [
  { key: 'distribution', heading: /^Distribution$/ },
  { key: 'time-series', heading: /^Time Series(?! Decomposition)/ },
  { key: 'correlation', heading: /^Correlation Matrix$/ },
  { key: 'scatter', heading: /^Scatter Plot Explorer$/ },
];

async function measure(page: Page, key: string, heading: RegExp) {
  const card = await chartCard(page, key, heading);
  const plot = card.locator('.js-plotly-plot').first();
  await expect(plot).toBeVisible({ timeout: 30_000 });
  const cardBox = await card.boundingBox();
  const plotBox = await plot.boundingBox();
  return { card: Math.round(cardBox?.width ?? 0), plot: Math.round(plotBox?.width ?? 0) };
}

test.describe('ACCEPT-EXPLORE-E1', () => {
  test('each Explore chart fills its card on a desktop window', async ({ page }) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1366, height: 768 });
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, REFINERY);
      await openExplore(page);

      const widths: Record<string, number[]> = {};
      for (const viewport of [
        { width: 1366, height: 768 },
        { width: 1920, height: 1080 },
      ]) {
        await page.setViewportSize(viewport);
        await page.waitForTimeout(1_200);
        for (const { key, heading } of CARDS) {
          const { card, plot } = await measure(page, key, heading);
          console.log(`[e1] ${viewport.width}px ${key}: card ${card}px, chart ${plot}px`);
          (widths[key] ??= []).push(plot);
          expect(card, `${key} card at ${viewport.width}px`).toBeGreaterThan(800);
          expect(plot / card, `${key} chart share of its card at ${viewport.width}px`).toBeGreaterThanOrEqual(0.7);
        }
      }
      // A wider window gives a wider chart.
      for (const { key } of CARDS) {
        expect(widths[key][1], `${key} chart at 1920px vs 1366px`).toBeGreaterThan(widths[key][0]);
      }
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
