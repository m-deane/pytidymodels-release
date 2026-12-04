import { test, expect, type Page } from '@playwright/test';
import { applyTemplate, chartBox, groupSelector, openReports, plotTraces, runReportsJob, tile } from './reportsRun';

/**
 * R3 (Reports tab): every chart in a report is an interactive chart the
 * reader can see, hover and zoom.
 *
 * One nested run on refinery_margins.csv, read for one country (Denmark) so
 * each tile holds a single series. Today:
 *  - Forecast vs Actuals and the Coefficient Forest Plot are Plotly charts
 *    whose plot is 0px tall inside the tile, so nothing is visible;
 *  - Residual Q-Q Plot, Metric Heatmap, Actual vs Fitted, Winner Podium and
 *    Grouped Metric Comparison are hand-drawn SVG pictures with no hover,
 *    zoom or axis values;
 *  - the Plotly bar charts and the residual histogram are 120px tall;
 *  - Grouped Metric Comparison scales a negative R-squared into a negative bar
 *    height, which the browser rejects ("<rect> attribute height: A negative
 *    value is not valid");
 *  - the Q-Q picture places its points with sqrt(-2 ln p), which leaves a gap
 *    between -1.18 and 1.18 where the middle of the distribution belongs.
 */

let jobId = '';

test.beforeAll(async ({ playwright }, testInfo) => {
  test.setTimeout(600_000);
  const request = await playwright.request.newContext({ baseURL: testInfo.project.use.baseURL });
  jobId = await runReportsJob(request, 'nested');
  await request.dispose();
});

/** Chart tiles of the report on the page: title and how each is drawn. */
async function chartTiles(page: Page) {
  const titles = await page.locator('.ipad-tile-grid > div').evaluateAll((tiles) =>
    tiles
      .filter(
        (el) =>
          el.querySelector('.js-plotly-plot') ||
          [...el.querySelectorAll('svg[viewBox]')].some(
            (svg) => !svg.closest('.js-plotly-plot') && !svg.classList.contains('lucide'),
          ),
      )
      .map((el) => el.querySelector('span.font-semibold')?.textContent ?? ''),
  );
  const out: Array<{ title: string; plotly: number; plotHeight: number; staticSvg: number }> = [];
  for (const title of titles) out.push({ title, ...(await chartBox(tile(page, title))) });
  return out;
}

const TEMPLATES: Array<{ label: string; charts: number }> = [
  { label: 'Executive Summary', charts: 1 },
  { label: 'Model Comparison', charts: 2 },
  { label: 'Technical Report', charts: 3 },
  { label: 'Full Analysis', charts: 6 },
];

test.describe('reports R3 interactive charts', () => {
  for (const template of TEMPLATES) {
    test(`${template.label}: every chart is a visible interactive chart`, async ({ page }) => {
      test.setTimeout(180_000);
      const drawingErrors: string[] = [];
      page.on('console', (message) => {
        if (message.type() === 'error' && /<\w+> attribute \w+:/.test(message.text())) {
          drawingErrors.push(message.text().slice(0, 120));
        }
      });
      await openReports(page, jobId);
      await groupSelector(page).selectOption('Denmark');
      await applyTemplate(page, template.label);
      // Charts draw after the tiles mount.
      await expect
        .poll(async () => (await chartTiles(page)).length, { timeout: 30_000 })
        .toBe(template.charts);
      await page.waitForTimeout(1_500);

      for (const chart of await chartTiles(page)) {
        expect.soft(chart.staticSvg, `"${chart.title}" is drawn as a static SVG picture`).toBe(0);
        expect.soft(chart.plotly, `"${chart.title}" interactive charts`).toBeGreaterThan(0);
        expect.soft(chart.plotHeight, `"${chart.title}" plot height in px`).toBeGreaterThanOrEqual(200);
      }
      expect.soft(drawingErrors, 'invalid SVG attributes reported by the browser').toEqual([]);
    });
  }

  test('the Q-Q plot places residuals against normal quantiles', async ({ page }) => {
    test.setTimeout(180_000);
    await openReports(page, jobId);
    await groupSelector(page).selectOption('Denmark');
    await applyTemplate(page, 'Technical Report');
    const qq = tile(page, 'Residual Q-Q Plot');
    await expect(qq).toBeVisible({ timeout: 30_000 });
    await page.waitForTimeout(1_500);

    // Horizontal positions of the residual points, whichever way they are drawn.
    const plotted = (await plotTraces(qq)).find((t) => t.x.length > 20);
    const xs = plotted
      ? plotted.x.map(Number)
      : await qq.locator('svg[viewBox] circle').evaluateAll((dots) => dots.map((d) => Number(d.getAttribute('cx'))));
    const finite = xs.filter(Number.isFinite);
    expect(finite.length, 'residual points in the Q-Q chart').toBeGreaterThan(20);

    // Normal quantiles are densest in the middle of their range: with a few
    // hundred points about a third lie within a twelfth of the range of its centre.
    const lo = Math.min(...finite);
    const hi = Math.max(...finite);
    const central = finite.filter((x) => Math.abs((x - lo) / (hi - lo) - 0.5) < 1 / 12).length;
    expect(central / finite.length, 'share of points in the central sixth of the quantile axis').toBeGreaterThan(0.2);
  });
});
