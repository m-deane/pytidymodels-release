import { test, expect, type Locator, type Page } from '@playwright/test';
import {
  choosePreset,
  intersects,
  openSignals,
  partBox,
  removeUploads,
  runAsofWithDefaults,
  runThreeTableSignals,
  trackUploads,
  writeThreeTables,
} from './acceptance-evo-notes-2026-11-w2/signals/signalsSetup';

/**
 * Signals tab on a real backend with the GDIST generator's data: the charts of
 * a three-table run and the tables of an as-of run are readable at the width
 * the page gives them. Nothing is stubbed.
 */

const VIEWPORTS = [
  { width: 1440, height: 900 },
  { width: 390, height: 844 },
];

/** How far x tick labels reach below the chart's SVG, and how far the x-axis title starts above their lower edge. */
function xAxisFit(figure: Locator): Promise<{ ticks: number; pastSvg: number; titleOverTicks: number }> {
  return figure.evaluate((el) => {
    const svg = el.querySelector('svg.main-svg');
    const title = el.querySelector('.g-xtitle text, .g-xtitle');
    const ticks = Array.from(el.querySelectorAll('.xaxislayer-above .xtick text, .xaxislayer-below .xtick text'));
    if (!svg || !title || ticks.length === 0) throw new Error('chart has no x axis title or tick labels');
    const tickBottom = Math.max(...ticks.map((t) => t.getBoundingClientRect().bottom));
    return {
      ticks: ticks.length,
      pastSvg: Math.round(tickBottom - svg.getBoundingClientRect().bottom),
      titleOverTicks: Math.round(tickBottom - title.getBoundingClientRect().top),
    };
  });
}

/** WCAG contrast of each drawn series colour (line stroke, bar fill) against the plot background. */
function seriesContrast(figure: Locator): Promise<number[]> {
  return figure.evaluate((el) => {
    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('no 2d canvas');
    const luminance = (colour: string): number => {
      ctx.clearRect(0, 0, 1, 1);
      ctx.fillStyle = colour;
      ctx.fillRect(0, 0, 1, 1);
      const [r, g, b] = Array.from(ctx.getImageData(0, 0, 1, 1).data)
        .slice(0, 3)
        .map((v) => {
          const c = v / 255;
          return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
        });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const plotBackground = el.querySelector('.bglayer .bg') ?? el.querySelector('svg.main-svg');
    if (!plotBackground) throw new Error('chart has no plot background');
    const style = getComputedStyle(plotBackground);
    const back = luminance(style.fill && style.fill !== 'none' ? style.fill : style.backgroundColor);
    const marks = [
      ...Array.from(el.querySelectorAll('.scatterlayer .js-line')).map((line) => getComputedStyle(line).stroke),
      ...Array.from(el.querySelectorAll('.barlayer .point path')).slice(0, 1).map((bar) => getComputedStyle(bar).fill),
    ];
    return marks.map((colour) => {
      const front = luminance(colour);
      return Math.round(((Math.max(front, back) + 0.05) / (Math.min(front, back) + 0.05)) * 100) / 100;
    });
  });
}

async function settle(page: Page): Promise<void> {
  await page.waitForTimeout(1_500); // Plotly redraws on the resize handler
}

test.describe('E2E-SIGNALS charts and tables fit', () => {
  test('three-table charts: legend off the plot, x labels inside the chart, series visible on dark, result kept across tabs', async ({ page }, testInfo) => {
    test.setTimeout(600_000);
    const tables = writeThreeTables(testInfo.outputPath('gdist-three-tables'));
    await page.setViewportSize(VIEWPORTS[0]);
    const uploaded = trackUploads(page);
    try {
      await openSignals(page);
      await choosePreset(page, 'dark');
      await runThreeTableSignals(page, tables);

      const timeseries = page.getByTestId('signal-chart-divergence_timeseries');
      const problems: string[] = [];
      for (const viewport of VIEWPORTS) {
        await page.setViewportSize(viewport);
        await settle(page);
        const at = `${viewport.width}px`;

        await timeseries.scrollIntoViewIfNeeded();
        const legend = await partBox(timeseries, '.legend');
        const plotArea = await partBox(timeseries, '.nsewdrag');
        const xTitle = await partBox(timeseries, '.g-xtitle');
        expect(legend, `timeseries legend at ${at}`).not.toBeNull();
        expect(plotArea, `timeseries plot area at ${at}`).not.toBeNull();
        expect(xTitle, `timeseries x title at ${at}`).not.toBeNull();
        if (intersects(legend!, plotArea!)) problems.push(`timeseries at ${at}: legend covers the plot area`);
        if (intersects(legend!, xTitle!)) problems.push(`timeseries at ${at}: legend covers the x-axis title`);
        expect(plotArea!.bottom - plotArea!.top, `timeseries plot height at ${at}`).toBeGreaterThan(100);

        for (const kind of ['divergence_heatmap', 'coverage_heatmap']) {
          const heatmap = page.getByTestId(`signal-chart-${kind}`);
          await heatmap.scrollIntoViewIfNeeded();
          const fit = await xAxisFit(heatmap);
          console.log(`[signals-fit] ${at} ${kind}: ${JSON.stringify(fit)}`);
          if (fit.pastSvg > 1) problems.push(`${kind} at ${at}: x tick labels run ${fit.pastSvg}px below the chart`);
          if (fit.titleOverTicks > 1) problems.push(`${kind} at ${at}: x-axis title starts ${fit.titleOverTicks}px inside the tick labels`);
          const area = await partBox(heatmap, '.nsewdrag');
          expect(area!.bottom - area!.top, `${kind} plot height at ${at}`).toBeGreaterThan(100);
        }
      }
      expect(problems, 'chart parts that overlap or are clipped').toEqual([]);

      // The figure's own title cannot wrap inside a 390px card; it is printed in the caption instead.
      const heatmapCard = page.getByTestId('signal-chart-divergence_heatmap');
      await expect(heatmapCard.getByTestId('signal-chart-title')).toHaveText('Divergence Heatmap (divergence by relative_horizon)');
      await expect(heatmapCard.locator('.gtitle')).toHaveCount(0);
      const caption = await partBox(heatmapCard, '[data-testid="signal-chart-title"]');
      const card = await partBox(heatmapCard, 'figcaption');
      expect(caption!.right, 'caption title stays inside the card').toBeLessThanOrEqual(card!.right + 1);

      // Dark preset: every line and the histogram bars stand out from the plot background.
      await page.setViewportSize(VIEWPORTS[0]);
      await settle(page);
      for (const kind of ['divergence_timeseries', 'divergence_distribution']) {
        const ratios = await seriesContrast(page.getByTestId(`signal-chart-${kind}`));
        console.log(`[signals-fit] dark ${kind}: contrast ${ratios.join(', ')}`);
        expect(ratios.length, `${kind} series`).toBeGreaterThan(0);
        expect(Math.min(...ratios), `${kind}: lowest series contrast on the dark plot`).toBeGreaterThanOrEqual(3);
      }

      // Leaving the tab and coming back shows the finished run again.
      const summaryText = await page.getByTestId('signals-summary').innerText();
      await page.getByRole('link', { name: /^Reports$/ }).or(page.getByRole('button', { name: /^Reports$/ })).first().click();
      await expect(page.getByTestId('signals-tab')).toHaveCount(0);
      await page.getByRole('link', { name: /^Signals$/ }).or(page.getByRole('button', { name: /^Signals$/ })).first().click();
      await expect(page.getByTestId('signals-summary')).toBeVisible({ timeout: 30_000 });
      expect(await page.getByTestId('signals-summary').innerText()).toBe(summaryText);
      await expect
        .poll(() => page.locator('[data-testid^="signal-chart-divergence"] .js-plotly-plot, [data-testid="signal-chart-coverage_heatmap"] .js-plotly-plot').count(), { timeout: 60_000 })
        .toBe(4);
      await expect(page.getByTestId('signals-backtest')).toBeEnabled();
    } finally {
      await removeUploads(page.request, uploaded);
    }
  });

  test('as-of direction hit-rate table fits its column at 1440px', async ({ page }) => {
    test.setTimeout(1_800_000);
    await page.setViewportSize(VIEWPORTS[0]);
    await openSignals(page);
    await runAsofWithDefaults(page);

    const scrolling: string[] = [];
    for (const variant of ['planted', 'null']) {
      const table = page.getByTestId(`asof-direction-table-${variant}`);
      await table.scrollIntoViewIfNeeded();
      const { width, room } = await table.evaluate((el) => ({
        width: Math.round(el.getBoundingClientRect().width),
        room: Math.round((el.parentElement as HTMLElement).clientWidth),
      }));
      console.log(`[signals-fit] 1440px asof-direction-table-${variant}: table ${width}px in ${room}px`);
      if (width > room + 1) scrolling.push(`${variant}: table ${width}px in a ${room}px column`);
      await expect(table.locator('thead th')).toHaveCount(7);
    }
    expect(scrolling, 'direction tables that scroll sideways').toEqual([]);
  });
});
