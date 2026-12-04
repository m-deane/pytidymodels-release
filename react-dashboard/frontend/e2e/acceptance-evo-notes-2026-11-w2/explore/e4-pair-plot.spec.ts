import { test, expect } from '@playwright/test';
import { REFINERY, chartCard, openExplore, readPlot, removeStored, uploadOnDataTab } from './exploreSetup';

/**
 * E4 (review of the other Explore plots): Explore has a pair plot (scatter
 * matrix), so several variables can be compared at once.
 *
 * Real repo data: backend/sample_data/refinery_margins.csv (18 numeric
 * columns).
 *
 * Before: components/charts/PairPlotChart.tsx existed but no page rendered
 * it; the only pairwise view was one X/Y pair at a time.
 */
test.describe('ACCEPT-EXPLORE-E4-PAIRPLOT', () => {
  test('a pair plot card draws a scatter matrix of the numeric columns', async ({ page }) => {
    test.setTimeout(180_000);
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, REFINERY);
      await openExplore(page);

      const headings = await page.locator('#main-content .card-header-aurora').allInnerTexts();
      console.log(`[e4-pairplot] cards: ${headings.map((h) => h.split('\n')[0]).join(' | ')}`);
      const card = await chartCard(page, 'pair-plot', /^(Pair Plot|Scatter Matrix)/i);
      const matrix = (await readPlot(card)).traces.find((t) => t.type === 'splom');
      expect(matrix, 'a scatter-matrix trace').toBeTruthy();
      expect(matrix?.dimensions ?? 0).toBeGreaterThanOrEqual(3);
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
