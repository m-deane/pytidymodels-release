import { expect, test, type Page } from '@playwright/test';
import {
  COUNTRIES,
  FOREST,
  GDIST_AS_OF,
  GDIST_FEATURES,
  GDIST_TARGET,
  LINEAR,
  gdistAsOfCsv,
  openBacktestTab,
  openComparison,
  runJob,
  runNestedRefinery,
  uploadCsv,
} from './acceptance-evo-notes-2026-11/compare/compareRun';

/**
 * The Compare tab's pairwise significance panel and the Backtest tab's drift summary,
 * on real runs through the real backend, at a desktop and a phone width.
 *
 * - Significance: `_md/__data/refinery_margins.csv`, Algeria and Denmark, one
 *   linear_reg and one rand_forest per country. The numbers on screen must be
 *   the ones `GET /api/results/{job}/diebold-mariano` returns.
 * - Drift: the GDIST synthetic as-of table (GOE_NW), backtested in three-month
 *   folds so the recent-window check has enough vintages.
 */

const WIDTHS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'phone', width: 390, height: 844 },
] as const;

/** Pixels the page scrolls sideways (0 when it fits the viewport). */
async function pageOverflow(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
}

test.describe('compare pairwise significance', () => {
  let jobId = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    jobId = await runNestedRefinery(request);
  });

  for (const viewport of WIDTHS) {
    test(`runs the test for a chosen group and shows the backend numbers (${viewport.name})`, async ({
      page,
      request,
    }) => {
      test.setTimeout(180_000);
      await page.setViewportSize({ width: viewport.width, height: viewport.height });
      await openComparison(page, jobId);

      const panel = page.getByTestId('significance-panel');
      await panel.scrollIntoViewIfNeeded();
      const modelA = panel.getByLabel('Model A');
      const modelB = panel.getByLabel('Model B');
      await expect(modelA).toBeVisible({ timeout: 30_000 });

      // The pickers hold the run's two models and its two groups.
      const models = await modelA.locator('option').allTextContents();
      expect(models).toHaveLength(2);
      expect(models.some((m) => m.includes('linear_reg'))).toBeTruthy();
      expect(models.some((m) => m.includes('rand_forest'))).toBeTruthy();
      expect(await panel.getByLabel('Group').locator('option').allTextContents()).toEqual(COUNTRIES);
      await expect(panel.getByLabel('Horizon (h)')).toHaveValue('1');

      await panel.getByLabel('Group').selectOption('Denmark');
      const [a, b] = [await modelA.inputValue(), await modelB.inputValue()];
      expect(a).not.toBe(b);

      // Keyboard: the button is reachable and runs the test with Enter.
      const run = panel.getByRole('button', { name: 'Run test' });
      await run.focus();
      await expect(run).toBeFocused();
      await page.keyboard.press('Enter');

      const result = panel.getByTestId('significance-result');
      await expect(result).toBeVisible({ timeout: 30_000 });
      const statistic = Number(await panel.getByTestId('significance-statistic').innerText());
      const pValue = Number(await panel.getByTestId('significance-p-value').innerText());
      expect(Number.isFinite(statistic), `statistic "${statistic}"`).toBeTruthy();
      expect(Number.isFinite(pValue) && pValue >= 0 && pValue <= 1, `p-value "${pValue}"`).toBeTruthy();

      // The same request, asked of the backend directly.
      const params = new URLSearchParams({ model_a: a, model_b: b, group: 'Denmark', h: '1', loss: 'squared' });
      const api = await request.get(`/api/results/${jobId}/diebold-mariano?${params.toString()}`);
      expect(api.ok(), await api.text()).toBeTruthy();
      const expected = await api.json();
      expect(statistic).toBeCloseTo(expected.statistic, 4);
      expect(pValue).toBeCloseTo(expected.p_value, 4);
      await expect(panel.getByTestId('significance-n')).toHaveText(String(expected.n));
      await expect(panel.getByTestId('significance-lower-loss')).toHaveText(expected.lower_loss_model);
      await expect(panel.getByTestId('significance-reading')).toHaveText(expected.reading);
      if (expected.p_value >= 0.05) {
        await expect(panel.getByTestId('significance-reading')).toContainText('No significant difference at 5%');
      }

      // A horizon the test rows cannot support is refused, in words, with no number.
      await panel.getByLabel('Horizon (h)').fill('30');
      await expect(result).toHaveCount(0);
      await run.click();
      const refusal = panel.getByTestId('significance-refusal');
      await expect(refusal).toContainText('Not enough test rows for this h', { timeout: 30_000 });
      await expect(panel.getByTestId('significance-statistic')).toHaveCount(0);

      // The panel fits its column and the page does not scroll sideways.
      const box = await panel.boundingBox();
      expect(box).not.toBeNull();
      expect(box!.x).toBeGreaterThanOrEqual(0);
      expect(box!.x + box!.width).toBeLessThanOrEqual(viewport.width + 1);
      expect(await pageOverflow(page)).toBeLessThanOrEqual(1);
    });
  }
});

test.describe('compare backtest drift summary', () => {
  let jobId = '';
  let fileId = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    fileId = await uploadCsv(request, 'gdist_asof_goe_nw_drift.csv', gdistAsOfCsv('GOE_NW'));
    jobId = await runJob(request, {
      fileId,
      roles: { target: GDIST_TARGET, date: 'date', predictors: GDIST_FEATURES },
      formula: `${GDIST_TARGET} ~ ${GDIST_FEATURES.join(' + ')}`,
      fitMode: 'standard',
      models: [LINEAR, FOREST],
      asOf: {
        vintage_column: GDIST_AS_OF.vintageColumn,
        as_of_date: GDIST_AS_OF.asOfDate,
        selection: GDIST_AS_OF.selection,
      },
    });
  });

  function configInput(page: Page, label: string) {
    return page.locator('div').filter({ has: page.locator(`> label:text-is("${label}")`) }).locator('input');
  }

  for (const viewport of WIDTHS) {
    test(`appears with a finished backtest and draws its chart (${viewport.name})`, async ({ page }) => {
      test.setTimeout(360_000);
      await page.setViewportSize({ width: viewport.width, height: viewport.height });
      await openBacktestTab(page, jobId, {
        dataConfig: { selectedFileId: fileId, dateColumn: 'date', groupColumn: null, asOf: GDIST_AS_OF },
      });

      if (viewport === WIDTHS[0]) {
        // No backtest yet: no drift panel, and the tab says how to get one.
        await expect(page.getByTestId('drift-panel')).toHaveCount(0);
        await expect(page.getByText(/click "Run Backtest"/)).toBeVisible();
      } else {
        // The run's last finished backtest (the first viewport's) is reloaded on open.
        await expect(page.getByTestId('drift-panel')).toBeVisible({ timeout: 30_000 });
      }

      await configInput(page, 'N Vintages (1-20)').fill('8');
      await configInput(page, 'Horizon (1-52)').fill('3');
      await page.getByRole('button', { name: /Run Backtest/ }).click();
      await expect(page.getByRole('button', { name: /Run Backtest/ })).toBeEnabled({ timeout: 240_000 });

      const panel = page.getByTestId('drift-panel');
      await expect(panel).toBeVisible({ timeout: 30_000 });
      const verdict = panel.getByTestId('drift-verdict');
      await expect(verdict).toContainText(/RMSE over the last 3 vintages is (\d+\.\d% (worse|better) than|the same as) over the earlier ones/);
      await expect(verdict).toContainText('more than 10% worse');

      // One Plotly chart: finite RMSE per vintage plus the two averages.
      const plot = panel.locator('[data-testid="drift-plot"] .js-plotly-plot');
      await expect(plot).toHaveCount(1, { timeout: 30_000 });
      const traces = await plot.evaluate((el) => {
        const data = (el as unknown as { data?: Array<Record<string, unknown>> }).data ?? [];
        return data.map((t) => ({
          name: String(t.name ?? ''),
          points: (Array.isArray(t.y) ? t.y : []).filter((v) => typeof v === 'number' && Number.isFinite(v)).length,
        }));
      });
      expect(traces.map((t) => t.name)).toEqual(['Fold RMSE', 'Earlier average', 'Last 3 average']);
      expect(traces[0].points).toBeGreaterThanOrEqual(4);

      // The chart is sized by its container and its titles stay inside it.
      const fit = await panel.evaluate((el) => {
        const holder = (el.querySelector('[data-testid="drift-plot"]') as HTMLElement).getBoundingClientRect();
        const svg = (el.querySelector('.main-svg') as SVGElement).getBoundingClientRect();
        const outside = Array.from(el.querySelectorAll('.xtitle, .ytitle'))
          .map((n) => ({ text: n.textContent ?? '', box: n.getBoundingClientRect() }))
          .filter(({ box }) => box.width > 0 && (box.left < svg.left - 1 || box.right > svg.right + 1))
          .map(({ text }) => text);
        const legend = el.querySelector('.legend .bg')?.getBoundingClientRect() ?? null;
        const xtitle = el.querySelector('.xtitle')?.getBoundingClientRect() ?? null;
        const legendOnTitle =
          !!legend && !!xtitle && legend.width > 0 && xtitle.width > 0 &&
          legend.right > xtitle.left && legend.left < xtitle.right && legend.bottom > xtitle.top && legend.top < xtitle.bottom;
        const legendCut = !!legend && (legend.bottom > svg.bottom + 1 || legend.right > svg.right + 1);
        return { holder: holder.width, svg: svg.width, outside, legendOnTitle, legendCut };
      });
      expect(Math.abs(fit.svg - fit.holder)).toBeLessThanOrEqual(2);
      expect(fit.outside).toEqual([]);
      expect(fit.legendOnTitle, 'legend over the axis title').toBe(false);
      expect(fit.legendCut, 'legend cut off by the chart edge').toBe(false);
      const box = await panel.boundingBox();
      expect(box!.x + box!.width).toBeLessThanOrEqual(viewport.width + 1);
      expect(await pageOverflow(page)).toBeLessThanOrEqual(1);
    });
  }
});
