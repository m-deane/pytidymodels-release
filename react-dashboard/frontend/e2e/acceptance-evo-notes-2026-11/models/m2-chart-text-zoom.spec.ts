import { test, expect } from '@playwright/test';
import { openModelDetails, runRefineryJob } from './modelsRun';

/**
 * M2: "Text + zoom size" on Model Details.
 *
 * Measured on the Residuals view (four 250px-high charts in a 2x2 grid):
 *  - axis tick labels render at 10-11px;
 *  - the charts are built with displayModeBar:false, so there is no zoom or
 *    reset control;
 *  - their colours are CSS `var(--surface)` strings, which Plotly cannot
 *    parse, so in the default dark theme each chart is a white panel.
 * Done when every chart in the view has >=12px tick text, a zoom control, and
 * a background on the same side of light/dark as the page.
 */
function luminance(rgb: string): number {
  const m = rgb.match(/\d+(\.\d+)?/g);
  if (!m) return Number.NaN;
  const [r, g, b] = m.slice(0, 3).map((v) => Number(v) / 255);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

test.describe('models M2 chart text and zoom', () => {
  test('residual charts are legible and zoomable', async ({ page }) => {
    test.setTimeout(180_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    const jobId = await runRefineryJob(page.request, { countries: ['Algeria'], fitMode: 'standard' });
    await openModelDetails(page, jobId);

    await page.getByRole('button', { name: 'Residuals', exact: true }).click();
    const plots = page.locator('.js-plotly-plot');
    await expect(plots).toHaveCount(4, { timeout: 30_000 });
    await expect(plots.first().locator('.xtick text').first()).toBeAttached();

    const measured = await page.evaluate(() => {
      const opaque = (c: string) => c !== 'transparent' && !/rgba\(.*,\s*0\)$/.test(c);
      const pageBg =
        [document.body, document.documentElement, document.querySelector('main')]
          .filter((el): el is HTMLElement => el instanceof HTMLElement)
          .map((el) => getComputedStyle(el).backgroundColor)
          .find(opaque) ?? 'rgb(255, 255, 255)';
      return {
        pageBg,
        charts: [...document.querySelectorAll('.js-plotly-plot')].map((p) => {
          const title = p.querySelector('.gtitle')?.textContent ?? '';
          const ticks = [...p.querySelectorAll('.xtick text, .ytick text')].map((t) =>
            parseFloat(getComputedStyle(t).fontSize),
          );
          const svg = p.querySelector('svg.main-svg') as SVGElement | null;
          const zoom = p.querySelectorAll(
            '.modebar-btn[data-val="zoom"], .modebar-btn[data-title*="Zoom"]',
          ).length;
          return {
            title,
            minTick: Math.min(...ticks),
            paperBg: svg ? getComputedStyle(svg).backgroundColor : '',
            zoom,
          };
        }),
      };
    });

    const pageLum = luminance(measured.pageBg);
    for (const chart of measured.charts) {
      expect(chart.minTick, `${chart.title}: tick labels ${chart.minTick}px`).toBeGreaterThanOrEqual(12);
      expect(chart.zoom, `${chart.title}: no zoom control`).toBeGreaterThan(0);
      expect(
        Math.abs(luminance(chart.paperBg) - pageLum),
        `${chart.title}: chart background ${chart.paperBg} vs page ${measured.pageBg}`,
      ).toBeLessThan(0.5);
    }
  });
});
