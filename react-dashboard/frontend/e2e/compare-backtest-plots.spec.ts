import { expect, test, type Page } from '@playwright/test';
import {
  GDIST_AS_OF,
  GDIST_FEATURES,
  GDIST_TARGET,
  FOREST,
  LINEAR,
  gdistAsOfCsv,
  openBacktestTab,
  runJob,
  uploadCsv,
} from './acceptance-evo-notes-2026-11/compare/compareRun';

/**
 * Every Backtest plot draws real traces on the GDIST as-of backtest
 * (`_md/__data/generate_gdist_fvm_synthetic.py`, GOE_NW, two revisions per
 * month), and the strict future-predictors option reports why it cannot run.
 */

const PLOTS = [
  { label: 'Accuracy Over Time', type: 'accuracy_over_time' },
  { label: 'Horizon Comparison', type: 'horizon_comparison' },
  { label: 'Vintage Drift', type: 'vintage_drift' },
  { label: 'Revision Impact', type: 'revision_impact' },
] as const;

interface TraceSummary {
  name: string;
  points: number;
}

async function plottedTraces(page: Page, plotType: string): Promise<TraceSummary[]> {
  const plot = page.locator(`[data-testid="backtest-plot"][data-plot-type="${plotType}"] .js-plotly-plot`);
  await expect(plot).toHaveCount(1, { timeout: 30_000 });
  return plot.evaluate((el) => {
    const data = (el as unknown as { data?: Array<Record<string, unknown>> }).data ?? [];
    return data.map((trace) => {
      const xs = Array.isArray(trace.x) ? trace.x : [];
      const ys = Array.isArray(trace.y) ? trace.y : [];
      const numeric = (trace.orientation === 'h' ? xs : ys).filter(
        (v) => typeof v === 'number' && Number.isFinite(v),
      );
      return { name: String(trace.name ?? ''), points: numeric.length };
    });
  });
}

test.describe('compare backtest plots on GDIST as-of data', () => {
  let jobId = '';
  let fileId = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    fileId = await uploadCsv(request, 'gdist_asof_goe_nw.csv', gdistAsOfCsv('GOE_NW'));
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

  async function openBacktest(page: Page) {
    await openBacktestTab(page, jobId, {
      dataConfig: { selectedFileId: fileId, dateColumn: 'date', groupColumn: null, asOf: GDIST_AS_OF },
    });
  }

  test('every plot draws non-empty traces of the payload metrics', async ({ page }) => {
    test.setTimeout(360_000);
    await openBacktest(page);
    await page.getByRole('button', { name: /Run Backtest/ }).click();
    await expect(page.getByRole('button', { name: /Run Backtest/ })).toBeEnabled({ timeout: 240_000 });
    await expect(page.getByText(/^Summary Metrics/)).toBeVisible();

    for (const plot of PLOTS) {
      await page.getByRole('button', { name: plot.label, exact: true }).click();
      const traces = await plottedTraces(page, plot.type);
      expect(traces.length, `${plot.label} traces`).toBeGreaterThan(0);
      for (const t of traces) {
        expect(t.points, `${plot.label} trace "${t.name}" points`).toBeGreaterThan(0);
        // Payload columns that are axes or labels must not be drawn as series.
        expect(['date', 'metric', 'value', 'wflow_id', 'feature', 'horizon']).not.toContain(t.name);
      }
    }
  });

  test('on a 390px phone every plot keeps its axis titles inside the chart', async ({ page }) => {
    test.setTimeout(360_000);
    await page.setViewportSize({ width: 390, height: 844 });
    await openBacktest(page);
    await page.getByRole('button', { name: /Run Backtest/ }).click();
    await expect(page.getByRole('button', { name: /Run Backtest/ })).toBeEnabled({ timeout: 240_000 });
    await expect(page.getByText(/^Summary Metrics/)).toBeVisible();

    for (const plot of PLOTS) {
      await page.getByRole('button', { name: plot.label, exact: true }).click();
      const figure = page.locator(`[data-testid="backtest-plot"][data-plot-type="${plot.type}"]`);
      await expect(figure.locator('.js-plotly-plot .xtitle')).toHaveCount(1, { timeout: 30_000 });
      const layout = await figure.evaluate((el) => {
        const svg = (el.querySelector('.main-svg') as SVGElement).getBoundingClientRect();
        const outside = Array.from(el.querySelectorAll('.xtitle, .ytitle, .y2title, .gtitle'))
          .map((n) => ({ text: n.textContent ?? '', box: n.getBoundingClientRect() }))
          .filter(({ box }) => box.width > 0 && (box.left < svg.left - 1 || box.right > svg.right + 1))
          .map(({ text }) => text);
        const modebar = el.querySelector('.modebar')?.getBoundingClientRect() ?? null;
        const titles = Array.from(el.querySelectorAll('.gtitle')).map((n) => n.getBoundingClientRect());
        const underModebar = modebar
          ? titles.filter((t) => t.width > 0 && t.right > modebar.left && t.left < modebar.right && t.bottom > modebar.top && t.top < modebar.bottom).length
          : 0;
        const legend = el.querySelector('.legend .bg')?.getBoundingClientRect() ?? null;
        const xtitle = el.querySelector('.xtitle')?.getBoundingClientRect() ?? null;
        const legendOnTitle =
          !!legend && !!xtitle && legend.width > 0 && xtitle.width > 0 &&
          legend.right > xtitle.left && legend.left < xtitle.right && legend.bottom > xtitle.top && legend.top < xtitle.bottom;
        return { outside, underModebar, legendOnTitle };
      });
      expect(layout.outside, `${plot.label} titles outside the chart`).toEqual([]);
      expect(layout.underModebar, `${plot.label} title under the modebar`).toBe(0);
      expect(layout.legendOnTitle, `${plot.label} legend over the axis title`).toBe(false);
      // The line above the figure names the plot and the backtested model.
      await expect(figure.getByText(`${plot.label}: formula_1_linear_reg`, { exact: true })).toBeVisible();
    }
  });

  test('strict future predictors explain why every fold failed', async ({ page }) => {
    test.setTimeout(240_000);
    await openBacktest(page);
    await page.getByRole('combobox', { name: 'Future predictors' }).selectOption('unavailable');
    await page.getByRole('button', { name: /Run Backtest/ }).click();
    await expect(page.getByRole('button', { name: /Run Backtest/ })).toBeEnabled({ timeout: 180_000 });
    await expect(page.getByText(/Every backtest fold failed/)).toBeVisible();
    await expect(page.getByText(/left blank \(strict\)/)).toBeVisible();
    await expect(page.getByText(/^Summary Metrics/)).toHaveCount(0);
  });
});
