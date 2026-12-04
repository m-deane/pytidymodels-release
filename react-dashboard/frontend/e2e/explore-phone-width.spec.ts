import { test, expect, type Locator, type Page } from '@playwright/test';
import {
  REFINERY,
  REFINERY_COUNTRIES,
  chartCard,
  removeStored,
  uploadOnDataTab,
} from './acceptance-evo-notes-2026-11-w2/explore/exploreSetup';

/**
 * Explore on a phone (390x844): the Distribution, Time Series and Correlation
 * Matrix cards fit the screen.
 *
 * Real backend, real repo data: backend/sample_data/refinery_margins.csv
 * (1,920 rows, 10 countries), uploaded on the Data tab.
 *
 *  - the page does not scroll sideways, and every header control is inside
 *    its card;
 *  - each chart's drawing area takes at least 60% of its card's width (the
 *    legend is listed under the plot, not beside it);
 *  - the correlation cells carry no text when they are too small to hold it.
 */
const CARDS: Array<{ key: string; heading: RegExp }> = [
  { key: 'distribution', heading: /^Distribution$/ },
  { key: 'time-series', heading: /^Time Series(?! Decomposition)/ },
  { key: 'correlation', heading: /^Correlation Matrix$/ },
];

const MIN_DRAWING_SHARE = 0.6;

async function mainOverflow(page: Page) {
  return page.locator('#main-content').evaluate((el) => {
    const edge = el.getBoundingClientRect().right + 0.5;
    // The outermost elements that reach past the right edge, named by their nearest card heading.
    // A table or panel that scrolls or clips inside itself does not widen the page.
    const contained = (node: HTMLElement) => {
      for (let up = node.parentElement; up && up !== el; up = up.parentElement) {
        if (getComputedStyle(up).overflowX !== 'visible') return true;
      }
      return false;
    };
    const past = Array.from(el.querySelectorAll<HTMLElement>('*'))
      .filter((node) => {
        const rect = node.getBoundingClientRect();
        if (rect.width === 0 || rect.right <= edge) return false;
        const parent = node.parentElement;
        if (parent && parent !== el && parent.getBoundingClientRect().right > edge) return false;
        return !contained(node);
      })
      .map((node) => {
        const card = node.closest('[class*="shadow-[var(--shadow-md)]"]');
        const heading = (card?.firstElementChild?.textContent ?? '').replace(/\s+/g, ' ').trim().slice(0, 40);
        const text = (node.textContent ?? '').replace(/\s+/g, ' ').trim().slice(0, 40);
        return `${node.tagName.toLowerCase()} "${text}" in "${heading}" reaches ${Math.round(node.getBoundingClientRect().right)}px`;
      });
    return { scroll: el.scrollWidth, client: el.clientWidth, past };
  });
}

/** Widths of the card and of its chart's drawing area, and the header controls that leave the card. */
async function measure(card: Locator) {
  const plot = card.locator('.js-plotly-plot').first();
  await expect(plot).toBeVisible({ timeout: 30_000 });
  await expect(plot.locator('.nsewdrag').first()).toBeAttached({ timeout: 30_000 });
  return card.evaluate((el) => {
    const box = el.getBoundingClientRect();
    const drag = el.querySelector('.js-plotly-plot .nsewdrag')?.getBoundingClientRect();
    const header = el.firstElementChild as HTMLElement;
    const outside = Array.from(header.querySelectorAll('button, select'))
      .map((node) => ({ node, rect: node.getBoundingClientRect() }))
      .filter(({ rect }) => rect.width > 0 && (rect.right > box.right + 0.5 || rect.left < box.left - 0.5))
      .map(({ node, rect }) => `${node.tagName}:${node.getAttribute('aria-label') ?? node.textContent} ${Math.round(rect.left)}..${Math.round(rect.right)}`);
    return { card: box.width, drawing: drag?.width ?? 0, outside };
  });
}

test.describe('Explore at 390x844', () => {
  test('the distribution, time series and correlation cards fit a phone screen', async ({ page }, testInfo) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1366, height: 768 });
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, REFINERY);
      await page.setViewportSize({ width: 390, height: 844 });
      await page.goto('/exploration');
      await expect(page.getByText('Correlation Matrix').first()).toBeVisible({ timeout: 60_000 });
      await page.waitForLoadState('networkidle').catch(() => undefined);
      await page.waitForTimeout(1_500);

      for (const { key, heading } of CARDS) {
        const card = await chartCard(page, key, heading);
        await card.scrollIntoViewIfNeeded();
        await page.waitForTimeout(400);
        const { card: cardWidth, drawing, outside } = await measure(card);
        console.log(
          `[phone] ${key}: card ${Math.round(cardWidth)}px, drawing area ${Math.round(drawing)}px ` +
            `(${(drawing / cardWidth).toFixed(2)}), controls outside the card: ${outside.length}`,
        );
        await card.screenshot({ path: testInfo.outputPath(`${key}-390.png`) });
        expect(outside, `${key} header controls outside the card`).toEqual([]);
        expect(drawing / cardWidth, `${key} drawing area share of its card`).toBeGreaterThanOrEqual(MIN_DRAWING_SHARE);
      }

      const overflow = await mainOverflow(page);
      console.log(`[phone] #main-content scrollWidth ${overflow.scroll}, clientWidth ${overflow.client}`);
      expect(overflow.past, 'nothing reaches past the right edge of the page').toEqual([]);
      expect(overflow.scroll, 'the page does not scroll sideways').toBeLessThanOrEqual(overflow.client);

      // The ten countries are listed under each plot instead of beside it.
      for (const testId of ['distribution-legend', 'time-series-legend']) {
        const items = page.getByTestId(testId).locator('li');
        await expect(items).toHaveText(REFINERY_COUNTRIES);
      }

      // More variables than the cells can label: values stay in the hover.
      const correlation = page.locator('[data-accept-card="correlation"] .js-plotly-plot').first();
      const cells = await correlation.evaluate((el) => {
        const gd = el as unknown as { data: Array<{ x: unknown[]; texttemplate?: string }> };
        return {
          variables: gd.data[0].x.length,
          cellTexts: el.querySelectorAll('.heatmaplayer text').length,
          longestTick: Math.max(
            ...Array.from(el.querySelectorAll('.ytick text')).map((t) => (t.textContent ?? '').length),
          ),
        };
      });
      console.log(`[phone] correlation: ${cells.variables} variables, ${cells.cellTexts} cell labels, longest tick ${cells.longestTick} characters`);
      expect(cells.variables).toBeGreaterThan(6);
      expect(cells.cellTexts).toBe(0);
      expect(cells.longestTick).toBeLessThanOrEqual(9);
    } finally {
      await removeStored(page.request, fileId);
    }
  });

  test('a desktop window keeps the legend in the chart and the values in the cells', async ({ page }) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1366, height: 768 });
    let fileId: string | null = null;
    try {
      fileId = await uploadOnDataTab(page, REFINERY);
      await page.goto('/exploration');
      await expect(page.getByText('Correlation Matrix').first()).toBeVisible({ timeout: 60_000 });
      await page.waitForLoadState('networkidle').catch(() => undefined);
      await page.waitForTimeout(1_500);

      await expect(page.getByTestId('distribution-legend')).toHaveCount(0);
      await expect(page.getByTestId('time-series-legend')).toHaveCount(0);
      const distribution = await chartCard(page, 'distribution', /^Distribution$/);
      await expect(distribution.locator('.js-plotly-plot .legend .traces')).toHaveCount(REFINERY_COUNTRIES.length);

      const correlation = await chartCard(page, 'correlation', /^Correlation Matrix$/);
      const plot = correlation.locator('.js-plotly-plot').first();
      await expect(plot).toBeVisible({ timeout: 30_000 });
      const cells = await plot.evaluate((el) => {
        const gd = el as unknown as { data: Array<{ x: unknown[] }> };
        return { variables: gd.data[0].x.length, cellTexts: el.querySelectorAll('.heatmaplayer text').length };
      });
      expect(cells.cellTexts).toBe(cells.variables * cells.variables);
    } finally {
      await removeStored(page.request, fileId);
    }
  });
});
