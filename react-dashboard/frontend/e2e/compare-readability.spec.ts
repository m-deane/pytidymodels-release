import { expect, test, type Locator, type Page } from '@playwright/test';
import {
  FORMULA,
  LINEAR,
  PREDICTORS,
  openComparison,
  panelTitled,
  refineryCsv,
  runJob,
  runNestedRefinery,
  uploadCsv,
} from './acceptance-evo-notes-2026-11/compare/compareRun';

/**
 * Compare on real refinery runs (refinery_margins.csv): text on coloured
 * cells and chips is readable in both themes, the summary and aggregation
 * tables fit their cards, no chart puts its modebar on a title or a tick
 * label at phone width, and a run with a time-series model can be stacked.
 *
 * - Nested run: Algeria + Denmark, linear_reg + rand_forest.
 * - Time-series run: Algeria, linear_reg + arima_reg (statsmodels).
 */

const ARIMA = {
  name: 'ARIMA',
  model_type: 'arima_reg',
  engine: 'statsmodels',
  params: { non_seasonal_ar: 1, non_seasonal_differences: 0, non_seasonal_ma: 0 },
};

const THEMES = ['light', 'dark'] as const;
type Theme = (typeof THEMES)[number];
const MIN_CONTRAST = 4.5;

/** Pick the theme before the app boots (the same key the theme picker writes). */
async function useTheme(page: Page, theme: Theme) {
  await page.addInitScript((mode) => {
    localStorage.setItem(
      'theme-storage',
      JSON.stringify({ state: { theme: mode, presetId: mode, presetLocked: true }, version: 1 }),
    );
  }, theme);
}

interface Contrast {
  ratio: number;
  text: string;
  fg: string;
  bg: string;
}

/**
 * WCAG contrast of each element's text against what is painted behind it:
 * translucent backgrounds are composited down to the first opaque ancestor.
 */
async function contrastOf(locator: Locator): Promise<Contrast[]> {
  return locator.evaluateAll((els) => {
    type Rgba = { r: number; g: number; b: number; a: number };
    const parse = (value: string): Rgba | null => {
      let m = value.match(/^rgba?\(([^)]+)\)$/);
      if (m) {
        const p = m[1].split(/[,/\s]+/).filter(Boolean).map(Number);
        return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 };
      }
      m = value.match(/^color\(srgb\s+([^)]+)\)$/);
      if (m) {
        const p = m[1].split(/[/\s]+/).filter(Boolean).map(Number);
        return { r: p[0] * 255, g: p[1] * 255, b: p[2] * 255, a: p.length > 3 ? p[3] : 1 };
      }
      return null;
    };
    const over = (top: Rgba, under: Rgba): Rgba => ({
      r: top.r * top.a + under.r * (1 - top.a),
      g: top.g * top.a + under.g * (1 - top.a),
      b: top.b * top.a + under.b * (1 - top.a),
      a: 1,
    });
    const backgroundOf = (el: Element): Rgba => {
      const layers: Rgba[] = [];
      for (let node: Element | null = el; node; node = node.parentElement) {
        const c = parse(getComputedStyle(node).backgroundColor);
        if (c && c.a > 0) {
          layers.push(c);
          if (c.a >= 1) break;
        }
      }
      let base: Rgba = { r: 255, g: 255, b: 255, a: 1 };
      for (let i = layers.length - 1; i >= 0; i -= 1) base = over(layers[i], base);
      return base;
    };
    const luminance = (c: Rgba) => {
      const f = (v: number) => {
        const x = v / 255;
        return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
      };
      return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
    };
    const hex = (c: Rgba) =>
      `#${[c.r, c.g, c.b].map((v) => Math.round(v).toString(16).padStart(2, '0')).join('')}`;
    // Opacity set between the text and the element that paints its background
    // fades the text toward that background.
    const fadeOf = (el: Element): number => {
      let fade = 1;
      for (let node: Element | null = el; node; node = node.parentElement) {
        const paints = (parse(getComputedStyle(node).backgroundColor)?.a ?? 0) > 0;
        if (paints && node !== el) break;
        fade *= Number(getComputedStyle(node).opacity);
        if (paints) break;
      }
      return fade;
    };
    return els.map((el) => {
      const bg = backgroundOf(el);
      const raw = parse(getComputedStyle(el).color) ?? { r: 0, g: 0, b: 0, a: 1 };
      const alpha = raw.a * fadeOf(el);
      const fg = alpha < 1 ? over({ ...raw, a: alpha }, bg) : raw;
      const [la, lb] = [luminance(fg), luminance(bg)];
      return {
        ratio: (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05),
        text: (el.textContent ?? '').trim(),
        fg: hex(fg),
        bg: hex(bg),
      };
    });
  });
}

function expectReadable(found: Contrast[], what: string) {
  expect(found.length, `${what}: nothing measured`).toBeGreaterThan(0);
  for (const c of found) {
    expect(c.ratio, `${what}: "${c.text}" ${c.fg} on ${c.bg}`).toBeGreaterThanOrEqual(MIN_CONTRAST);
  }
}

/** scrollWidth and clientWidth of an element that may scroll sideways. */
async function widths(locator: Locator) {
  return locator.evaluate((el) => ({ scroll: el.scrollWidth, client: el.clientWidth }));
}

function rectsOverlap(a: DOMRect | undefined, b: DOMRect | undefined): boolean {
  return !!a && !!b && a.width > 0 && b.width > 0 && a.right > b.left && a.left < b.right && a.bottom > b.top && a.top < b.bottom;
}

test.describe('compare is readable and fits its cards', () => {
  let nestedJob = '';
  let timeSeriesJob = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(600_000);
    nestedJob = await runNestedRefinery(request);
    const fileId = await uploadCsv(request, 'refinery_algeria.csv', refineryCsv(['Algeria'], true));
    timeSeriesJob = await runJob(request, {
      fileId,
      roles: { target: 'refinery_kbd', date: 'date', predictors: PREDICTORS },
      formula: FORMULA,
      fitMode: 'standard',
      models: [LINEAR, ARIMA],
    });
  });

  for (const theme of THEMES) {
    test(`1440 ${theme}: tinted cells, chips and the Pareto count are readable and the tables fit`, async ({ page }) => {
      test.setTimeout(240_000);
      await page.setViewportSize({ width: 1440, height: 900 });
      await useTheme(page, theme);
      await openComparison(page, nestedJob);

      // Summary Statistics (table view, as it opens): every number, badge and
      // delta in a tinted cell.
      const summary = page.getByRole('region', { name: 'Summary statistics table' });
      await expect(summary.locator('tbody tr').first()).toBeVisible({ timeout: 15_000 });
      // Cells fade their colours in; measure once they have settled.
      await page.waitForTimeout(500);
      const tinted = summary.locator('tbody td[data-numeric][style*="background"]');
      expect(await tinted.count()).toBeGreaterThan(8);
      expectReadable(await contrastOf(tinted.locator('*:not(:has(*))')), 'summary cell');
      const summaryBox = await widths(summary);
      expect(summaryBox.scroll, 'summary table wider than its card').toBeLessThanOrEqual(summaryBox.client + 1);

      // The metric numbers stay readable on a hovered row, whose background differs.
      const firstRow = summary.locator('tbody tr').first();
      await firstRow.hover();
      await page.waitForTimeout(400);
      expectReadable(
        await contrastOf(firstRow.locator('td[data-numeric][style*="background"] > div > span:first-child')),
        'hovered summary number',
      );

      // The Heatmap view of the same panel: values on the percentile fills.
      const summaryPanel = panelTitled(page, 'Summary Statistics');
      await summaryPanel.getByRole('button', { name: 'Heatmap', exact: true }).click();
      const heatCells = summaryPanel.locator('tbody [style*="background"]');
      await expect(heatCells.first()).toBeVisible({ timeout: 15_000 });
      expectReadable(await contrastOf(heatCells), 'heatmap cell');
      await summaryPanel.getByRole('button', { name: 'Table', exact: true }).click();

      // Metrics by Aggregation: per-group rows, then one row per workflow.
      await page.getByText('Metrics by Aggregation', { exact: true }).click();
      const aggregation = panelTitled(page, 'Metrics by Aggregation');
      const table = aggregation.getByTestId('aggregation-table-scroll');
      for (const [mode, rows] of [['per group', 4], ['grouped', 2]] as const) {
        if (mode === 'grouped') {
          await page.getByText('Grouped Analysis', { exact: true }).locator('xpath=..').getByRole('switch').click();
        }
        await expect(table.locator('tbody tr')).toHaveCount(rows);
        expectReadable(await contrastOf(table.locator('tbody td span[style*="background"]')), `${mode} chip`);
        const box = await widths(table);
        expect(box.scroll, `${mode} aggregation table wider than its card`).toBeLessThanOrEqual(box.client + 1);
        if (mode === 'per group') {
          for (const country of ['Algeria', 'Denmark']) {
            await expect(table.locator('tbody tr', { hasText: country })).toHaveCount(2);
          }
        }
      }
      await page.getByText('Grouped Analysis', { exact: true }).locator('xpath=..').getByRole('switch').click();

      // Pareto front: the count on the button is readable and follows the group filter.
      await page.getByRole('button', { name: /Pareto front/ }).click();
      const count = page.getByTestId('pareto-front-count');
      await expect(count).toHaveText('2');
      expectReadable(await contrastOf(count), 'Pareto count');
      await page.getByLabel('Filter by group').selectOption('Algeria');
      await expect(count).toHaveText('1');
      await expect(page.getByText('1 models', { exact: true })).toBeVisible();
    });
  }

  test('390: aggregation rows are cards that do not scroll sideways, and chart titles clear the modebar', async ({ page }) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 390, height: 844 });
    await useTheme(page, 'light');
    await openComparison(page, nestedJob);

    await page.getByText('Metrics by Aggregation', { exact: true }).click();
    const aggregation = panelTitled(page, 'Metrics by Aggregation');
    const cards = aggregation.getByTestId('aggregation-cards');
    await expect(cards.locator('li')).toHaveCount(4);
    await expect(aggregation.getByTestId('aggregation-table-scroll')).toBeHidden();
    for (const country of ['Algeria', 'Denmark']) {
      await expect(cards.locator('li', { hasText: country })).toHaveCount(2);
    }
    expectReadable(
      await contrastOf(cards.locator('span[style*="background"], span[style*="background"] *')),
      'card chip',
    );
    const box = await widths(cards);
    expect(box.scroll, 'aggregation cards wider than the screen').toBeLessThanOrEqual(box.client + 1);
    const cut = await cards.evaluate((ul) => {
      const edge = ul.getBoundingClientRect().right;
      return Array.from(ul.querySelectorAll('li span')).filter((el) => el.getBoundingClientRect().right > edge + 1).length;
    });
    expect(cut, 'card content past the card edge').toBe(0);
    const page_ = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, client: document.documentElement.clientWidth }));
    expect(page_.scroll, 'the page scrolls sideways').toBeLessThanOrEqual(page_.client + 1);

    // The Summary Statistics heatmap is a card list at this width; its chips
    // (label and value) are readable too.
    const summaryPanel = panelTitled(page, 'Summary Statistics');
    await summaryPanel.getByRole('button', { name: 'Heatmap', exact: true }).click();
    const heatCards = page.getByTestId('metric-heatmap-cards');
    await expect(heatCards.locator('li')).toHaveCount(4);
    expectReadable(
      await contrastOf(heatCards.locator('span[style*="background"], span[style*="background"] *')),
      'heatmap card chip',
    );

    // Per-Group Error Analysis starts collapsed; its chart title has its own row.
    await page.getByText('Per-Group Error Analysis', { exact: true }).click();
    const perGroup = panelTitled(page, 'Per-Group Error Analysis');
    const plot = perGroup.locator('.js-plotly-plot');
    await expect(plot.locator('.gtitle')).toHaveText('Per-group RMSE (test split)', { timeout: 30_000 });
    await expect(plot.locator('.modebar')).toBeAttached();
    const boxes = await plot.evaluate((el) => ({
      title: el.querySelector('.gtitle')?.getBoundingClientRect().toJSON(),
      modebar: el.querySelector('.modebar')?.getBoundingClientRect().toJSON(),
    }));
    expect(boxes.title?.width).toBeGreaterThan(0);
    expect(boxes.modebar?.width).toBeGreaterThan(0);
    expect(rectsOverlap(boxes.title as DOMRect, boxes.modebar as DOMRect), 'modebar on the chart title').toBe(false);
  });

  test('390: a run with an arima_reg member stacks in time order, and the weights chart keeps its ticks clear', async ({ page }) => {
    test.setTimeout(300_000);
    await page.setViewportSize({ width: 390, height: 844 });
    await useTheme(page, 'dark');
    await openComparison(page, timeSeriesJob);

    const response = page.waitForResponse(
      (r) => r.url().endsWith('/stacks/ensemble') && r.request().method() === 'POST',
      { timeout: 240_000 },
    );
    await page.getByRole('button', { name: 'Stacking', exact: true }).click();
    const stacking = page.getByTestId('stacking-panel');
    await stacking.getByRole('button', { name: /Create Stack/ }).click();
    const ensemble = await response;
    expect(ensemble.status(), await ensemble.text()).toBe(200);
    expect(JSON.parse(ensemble.request().postData() ?? '{}').kind).toBe('stack');
    const body = await ensemble.json();
    expect(body.out_of_fold.scheme).toBe('expanding_window');

    await expect(stacking.getByText('Member Weights', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(stacking.getByRole('alert')).toHaveCount(0);
    await expect(stacking.getByTestId('member-weight-row')).toHaveCount(2);
    for (const member of ['formula_1_linear_reg', 'formula_1_arima_reg']) {
      await expect(stacking.getByTitle(member, { exact: true })).toBeVisible();
    }
    await expect(stacking.getByTestId('stack-oof-note')).toContainText('No refit saw rows later than the ones it predicted');

    // The modebar stays inside the top margin: no y tick label sits under it.
    const plot = stacking.locator('.js-plotly-plot');
    await expect(plot.locator('.ytick text').first()).toBeAttached({ timeout: 30_000 });
    await plot.scrollIntoViewIfNeeded();
    const covered = await plot.evaluate((el) => {
      const bar = el.querySelector('.modebar')?.getBoundingClientRect();
      if (!bar || bar.width === 0) return ['no modebar'];
      return Array.from(el.querySelectorAll('.ytick text, .gtitle'))
        .filter((node) => {
          const r = node.getBoundingClientRect();
          return r.width > 0 && r.right > bar.left && r.left < bar.right && r.bottom > bar.top && r.top < bar.bottom;
        })
        .map((node) => node.textContent ?? '');
    });
    expect(covered, 'labels under the modebar').toEqual([]);
  });
});
