import { expect, test, type APIRequestContext, type Locator, type Page } from '@playwright/test';

import {
  LINEAR_AND_BOOST,
  TWO_TREE_MODELS,
  chartReadability,
  mainChartCard,
  openTuning,
  runTuningJob,
} from './acceptance-evo-notes-2026-11/tuning/tuningRun';

/**
 * Tuning chart facets on real runs (refinery_margins, tune_grid through the
 * backend):
 *
 * - A workflow that does not tune the plotted parameter gets no panel and no
 *   points at 0; a note names it instead.
 * - Each workflow panel stars that workflow's own best configuration (lowest
 *   resample rmse), never another workflow's parameter values.
 * - Every panel draws a legend entry in one colour: the palette token behind
 *   it, never Plotly's per-trace fallback.
 * - At phone width the scatter and parallel-coordinates titles sit outside
 *   the chart, clear of the modebar; the scatter legend sits under the x-axis
 *   (one row when its entries fit the plot width, otherwise one entry per
 *   row); parallel-coordinates axis labels clear the modebar and each other;
 *   and the importance value labels are not cut off.
 * - The scatter's y-axis title sits outside its tick labels at phone and
 *   desktop width, on the dark and the light palette.
 */

const LR = 'formula_1_linear_reg';
const BT = 'formula_1_boost_tree';
const RF = 'formula_1_rand_forest';

interface Combo {
  params: Record<string, number>;
  mean: number;
  wflow_id?: string;
  source?: string;
}

interface PanelTrace {
  name: string;
  x: number[];
  y: number[];
  /** marker.color as the component passed it to Plotly. */
  requested: string;
  /** marker.color Plotly applied. */
  applied: string;
  /** Fill painted on the trace's first point. */
  fill: string;
}

interface Panel {
  caption: string;
  traces: PanelTrace[];
}

async function tuningRows(request: APIRequestContext, jobId: string): Promise<Combo[]> {
  const resp = await request.get(`/api/results/${jobId}/tune_landscape`);
  expect(resp.ok()).toBeTruthy();
  const body = (await resp.json()) as { combinations: Combo[] };
  return body.combinations.filter((c) => c.source === 'tuning');
}

function lowest(rows: Combo[]): Combo {
  return rows.reduce((best, row) => (row.mean < best.mean ? row : best));
}

function highest(rows: Combo[]): Combo {
  return rows.reduce((worst, row) => (row.mean > worst.mean ? row : worst));
}

/** Caption and plotted traces of every facet panel, read off Plotly's own data. */
async function readPanels(card: Locator): Promise<Panel[]> {
  return card.evaluate((root) =>
    Array.from(root.querySelectorAll('figure')).map((figure) => {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const gd = figure.querySelector('.js-plotly-plot') as any;
      const points = Array.from(gd?.querySelectorAll('.scatterlayer .trace') ?? []) as Element[];
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const traces = (gd?._fullData ?? []).map((t: any, i: number) => {
        const point = points[i]?.querySelector('.point');
        return {
          name: String(t.name ?? ''),
          x: Array.from((t.x ?? []) as number[]),
          y: Array.from((t.y ?? []) as number[]),
          requested: String(gd.data?.[i]?.marker?.color ?? ''),
          applied: String(t.marker?.color ?? ''),
          fill: point ? getComputedStyle(point).fill : '',
        };
      });
      return { caption: figure.querySelector('figcaption')?.textContent ?? '', traces };
    }),
  );
}

async function settledPanels(card: Locator, expected: number): Promise<Panel[]> {
  await expect
    .poll(async () => {
      const panels = await readPanels(card);
      return panels.length === expected && panels.every((p) => p.traces.length > 0);
    }, { timeout: 20_000 })
    .toBe(true);
  return readPanels(card);
}

async function facet(page: Page, param: string, by: string) {
  await page.getByRole('combobox', { name: 'Parameter to plot' }).selectOption(param);
  await page.getByRole('combobox', { name: 'Facet by' }).selectOption(by);
}

function bestOf(panel: Panel): PanelTrace | undefined {
  return panel.traces.find((t) => t.name.startsWith('Best'));
}

/** A palette token's value as the document resolves it. */
async function token(page: Page, name: string): Promise<string> {
  return page.evaluate((n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim(), name);
}

/** The one colour a legend entry has across panels; fails when panels disagree. */
function oneColour(panels: Panel[], name: RegExp, key: 'requested' | 'applied' | 'fill'): string {
  const values = new Set(panels.flatMap((p) => p.traces.filter((t) => name.test(t.name)).map((t) => t[key])));
  expect([...values], `${name} ${key} colour differs between panels`).toHaveLength(1);
  return [...values][0];
}

type Palette = 'ayuemerald' | 'light';

/** Persist a palette (with its light or dark mode) and reload the Tuning tab on it. */
async function switchPalette(page: Page, palette: Palette): Promise<void> {
  await page.evaluate((p) => {
    const mode = p === 'light' ? 'light' : 'dark';
    localStorage.setItem('orbital-theme', JSON.stringify({ state: { theme: p, goldHighlights: false }, version: 0 }));
    localStorage.setItem(
      'theme-storage',
      JSON.stringify({ state: { theme: mode, presetId: mode, presetLocked: false }, version: 1 }),
    );
  }, palette);
  await page.reload();
  await expect(page.getByText('Hyperparameter Tuning Results')).toBeVisible({ timeout: 60_000 });
  await expect(page.locator('.js-plotly-plot').first()).toBeVisible({ timeout: 60_000 });
  await expect
    .poll(() => page.evaluate(() => document.documentElement.getAttribute('data-orbital-theme')))
    .toBe(palette);
}

interface TextBox {
  text: string;
  left: number;
  right: number;
  top: number;
  bottom: number;
}

interface ScatterGeometry {
  svg: TextBox;
  yTitle: TextBox | null;
  yTicks: TextBox[];
  xTitle: TextBox | null;
  legend: TextBox[];
}

/** Boxes of the scatter's axis titles, y tick labels and legend entries. */
async function scatterGeometry(scatter: Locator): Promise<ScatterGeometry> {
  return scatter.evaluate((gd) => {
    const box = (el: Element | null) => {
      if (!el) return null;
      const r = el.getBoundingClientRect();
      return { text: (el.textContent ?? '').trim(), left: r.left, right: r.right, top: r.top, bottom: r.bottom };
    };
    const boxes = (selector: string) =>
      Array.from(gd.querySelectorAll(selector))
        .map(box)
        .filter((b): b is NonNullable<ReturnType<typeof box>> => b !== null && b.text !== '');
    return {
      svg: box(gd.querySelector('svg.main-svg'))!,
      yTitle: box(gd.querySelector('.ytitle')),
      yTicks: boxes('.ytick text'),
      xTitle: box(gd.querySelector('.xtitle')),
      legend: boxes('.legend .legendtext'),
    };
  });
}

function boxesOverlap(a: TextBox, b: TextBox): boolean {
  return a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
}

test.describe('Tuning facet panels on real runs', () => {
  test.setTimeout(420_000);

  test('Table view: the first row sits below the header, and the metric select offers only metrics with rows', async ({ page, request }) => {
    const jobId = await runTuningJob(request, { countries: ['Norway'], fitMode: 'standard', models: LINEAR_AND_BOOST });
    await openTuning(page, jobId, 'light');

    // The run is tuned on one metric, so there is nothing to choose between.
    await expect(page.getByRole('combobox', { name: 'Metric to display' })).toHaveCount(0);

    await page.getByRole('group', { name: 'Results view' }).getByRole('button', { name: 'Table' }).click();
    const scroll = page.getByTestId('tuning-table-scroll');
    await expect(scroll).toBeVisible();
    const rects = async () =>
      scroll.evaluate((el) => {
        const head = el.querySelector('thead')!.getBoundingClientRect();
        const first = el.querySelector('tbody tr')!.getBoundingClientRect();
        return { headBottom: head.bottom, firstTop: first.top };
      });

    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 900 });
      await scroll.scrollIntoViewIfNeeded();
      const box = await rects();
      expect(box.firstTop, `${width}px: the header covers the first row`).toBeGreaterThanOrEqual(box.headBottom - 0.5);
    }
  });

  test('linear_reg + boost_tree: no panel or zero points for a parameter a workflow lacks', async ({ page, request }) => {
    const jobId = await runTuningJob(request, { countries: ['Norway'], fitMode: 'standard', models: LINEAR_AND_BOOST });
    const rows = await tuningRows(request, jobId);
    const boost = rows.filter((r) => r.wflow_id === BT);
    const linear = rows.filter((r) => r.wflow_id === LR);
    expect(boost).toHaveLength(3);
    expect(linear).toHaveLength(9);
    // The API carries no parameter a row's workflow does not tune.
    for (const row of boost) expect(Object.keys(row.params)).toEqual(['trees']);
    for (const row of linear) expect(Object.keys(row.params).sort()).toEqual(['mixture', 'penalty']);

    await openTuning(page, jobId, 'light');
    const card = mainChartCard(page);

    await facet(page, 'trees', 'workflow');
    let panels = await settledPanels(card, 1);
    expect(panels[0].caption).toBe(`Workflow: ${BT} · tuning resamples · 3 configurations`);
    expect(panels[0].traces.flatMap((t) => t.x).sort((a, b) => a - b)).toEqual([50, 125, 200]);
    const boostBest = lowest(boost);
    expect(bestOf(panels[0])).toMatchObject({ x: [boostBest.params.trees], y: [boostBest.mean] });
    await expect(card.getByText(`No trees values, so not shown: Workflow: ${LR} · tuning resamples (9 configurations).`)).toBeVisible();

    await facet(page, 'mixture', 'workflow');
    panels = await settledPanels(card, 1);
    expect(panels[0].caption).toBe(`Workflow: ${LR} · tuning resamples · 9 configurations`);
    expect(panels[0].traces.flatMap((t) => t.y).every((y) => y < Math.min(...boost.map((b) => b.mean)))).toBe(true);
    const linearBest = lowest(linear);
    expect(bestOf(panels[0])).toMatchObject({ x: [linearBest.params.mixture], y: [linearBest.mean] });
    await expect(card.getByText(`No mixture values, so not shown: Workflow: ${BT} · tuning resamples (3 configurations).`)).toBeVisible();
  });

  test('rand_forest + boost_tree: each workflow panel stars its own best', async ({ page, request }) => {
    const jobId = await runTuningJob(request, { countries: ['Norway', 'Germany'], fitMode: 'nested', models: TWO_TREE_MODELS });
    const rows = await tuningRows(request, jobId);

    await openTuning(page, jobId, 'light');
    const card = mainChartCard(page);
    await facet(page, 'trees', 'workflow');
    // Two panels per workflow: its tuning resamples and its per-group final fits.
    const panels = await settledPanels(card, 4);

    for (const wflow of [RF, BT]) {
      const own = rows.filter((r) => r.wflow_id === wflow);
      expect(own).toHaveLength(3);
      const panel = panels.find((p) => p.caption.startsWith(`Workflow: ${wflow} · tuning resamples`));
      expect(panel, `no tuning panel for ${wflow}`).toBeDefined();
      const best = lowest(own);
      expect(bestOf(panel as Panel)).toMatchObject({ name: 'Best', x: [best.params.trees], y: [best.mean] });
      const worst = highest(own);
      expect(bestOf(panel as Panel)?.y).not.toContain(worst.mean);

      // A nested run refits every group's model with the tuned value, so the
      // final-fit panel plots the selected trees for both groups and nothing
      // else (it used to plot the library default the groups were fitted with).
      const finalFit = panels.find((p) => p.caption.startsWith(`Workflow: ${wflow} · final fit`));
      expect(finalFit, `no final-fit panel for ${wflow}`).toBeDefined();
      expect(bestOf(finalFit as Panel)).toBeUndefined();
      expect((finalFit as Panel).traces.flatMap((t) => t.x)).toEqual([best.params.trees, best.params.trees]);
    }

    // One colour per legend entry in every panel: the palette token, whatever
    // the trace's position (Best is trace 1 without a 1-SE trace, else trace 2).
    const success = await token(page, '--success');
    const muted = await token(page, '--on-surface-muted');
    expect(success).not.toBe('');
    const tuningPanels = panels.filter((p) => p.caption.includes('tuning resamples'));
    // Which position Best takes depends on whether a workflow has a separate
    // 1-SE configuration, which the fold scores decide.
    for (const p of tuningPanels) expect(p.traces.some((t) => t.name.startsWith('Best'))).toBe(true);
    expect(oneColour(tuningPanels, /^Best/, 'requested')).toBe(success);
    expect(oneColour(tuningPanels, /^Best/, 'applied')).toBe(success);
    oneColour(tuningPanels, /^Best/, 'fill');
    expect(oneColour(panels, /^Configurations/, 'applied')).toBe(muted);
    oneColour(panels, /^Configurations/, 'fill');
    for (const t of panels.flatMap((p) => p.traces)) expect(t.requested).not.toContain('var(');

    // The unfaceted chart uses the same colours.
    await page.getByRole('combobox', { name: 'Facet by' }).selectOption('none');
    const unfaceted = card.locator('.js-plotly-plot').first();
    await expect(unfaceted).toBeVisible();
    const best = await unfaceted.evaluate((gd) => {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const full = ((gd as any)._fullData ?? []) as any[];
      return full.filter((t) => String(t.name).startsWith('Best')).map((t) => String(t.marker?.color));
    });
    expect(best).toEqual([success]);
  });

  test('phone width: parallel coordinates and importance labels stay legible', async ({ page, request }) => {
    const jobId = await runTuningJob(request, { countries: ['Norway'], fitMode: 'standard', models: LINEAR_AND_BOOST });
    await page.setViewportSize({ width: 390, height: 844 });
    await openTuning(page, jobId, 'dark');

    // Unfaceted scatter: the title sits above the chart, so the modebar cannot
    // cover it, and the legend sits under the x-axis title, leaving the plot
    // its width.
    const card = mainChartCard(page);
    for (const param of ['mixture', 'trees']) {
      await page.getByRole('combobox', { name: 'Parameter to plot' }).selectOption(param);
      await expect(card.getByText(`${param} vs RMSE`, { exact: true })).toBeVisible();
      const scatter = card.locator('.js-plotly-plot').first();
      await expect(scatter.locator('.legend')).toBeAttached();
      const box = await scatter.evaluate((gd) => {
        const rect = (el: Element | null) => {
          const r = el?.getBoundingClientRect();
          return r ? { left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width } : null;
        };
        return {
          svgTitle: gd.querySelector('.gtitle')?.textContent ?? '',
          svg: rect(gd.querySelector('svg.main-svg')),
          plot: rect(gd.querySelector('.draglayer .nsewdrag')),
          xTitle: rect(gd.querySelector('.xtitle')),
          legend: rect(gd.querySelector('.legend')),
        };
      });
      expect(box.svgTitle, `${param}: the title is still inside the chart`).toBe('');
      expect(box.legend && box.xTitle, `${param}: legend or x-axis title missing`).toBeTruthy();
      expect(box.legend!.top, `${param}: legend overlaps the x-axis title`).toBeGreaterThanOrEqual(box.xTitle!.bottom);
      expect(box.legend!.bottom, `${param}: legend runs past the chart`).toBeLessThanOrEqual(box.svg!.bottom + 0.5);
      expect(box.plot!.width / box.svg!.width, `${param}: plot area is squeezed`).toBeGreaterThan(0.7);
    }

    // Parameter importance: every value label is whole and inside the chart.
    const importance = page.locator('.js-plotly-plot').filter({ has: page.locator('.bartext') }).first();
    await expect(importance).toBeVisible();
    const labels = await importance.evaluate((gd) => {
      const svg = gd.querySelector('svg.main-svg') as SVGSVGElement;
      const box = svg.getBoundingClientRect();
      return Array.from(gd.querySelectorAll('.bartext')).map((t) => {
        const r = t.getBoundingClientRect();
        return { text: t.textContent ?? '', inside: r.left >= box.left - 0.5 && r.right <= box.right + 0.5 };
      });
    });
    expect(labels.length).toBeGreaterThan(0);
    // trees: one boost_tree row per value, so its share is not estimable.
    expect(labels).toHaveLength(2);
    await expect(page.getByText(/^Not estimable: trees\./)).toBeVisible();
    for (const label of labels) {
      expect(label.text).toMatch(/^\d{1,3}\.\d%$/);
      expect(Number.parseFloat(label.text)).toBeLessThanOrEqual(100);
      expect(label.inside, `importance label ${label.text} runs past the chart`).toBe(true);
    }

    await page.getByRole('button', { name: /parallel/i }).click();
    const parcoords = page.locator('.js-plotly-plot').filter({ has: page.locator('.parcoords') }).first();
    await expect(parcoords.locator('.axis-title').first()).toBeAttached({ timeout: 30_000 });
    await expect(page.getByText('Parallel Coordinates: All Parameters + Metric')).toBeVisible();

    const layout = await parcoords.evaluate((gd) => {
      const rect = (el: Element) => {
        const r = el.getBoundingClientRect();
        return { left: r.left, right: r.right, top: r.top, bottom: r.bottom };
      };
      return {
        svgTitle: gd.querySelector('.gtitle')?.textContent ?? '',
        modebar: Array.from(gd.querySelectorAll('.modebar-btn')).map(rect),
        titles: Array.from(gd.querySelectorAll('.axis-title')).map((t) => ({ text: t.textContent ?? '', ...rect(t) })),
        ticks: Array.from(
          gd.querySelectorAll('.parcoords .tick text, .axis-extent-top-text, .axis-extent-bottom-text'),
        ).map((t) => t.textContent ?? ''),
      };
    });
    type Box = { left: number; right: number; top: number; bottom: number };
    const overlaps = (a: Box, b: Box) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;

    expect(layout.svgTitle).toBe('');
    expect(layout.titles.map((t) => t.text).sort()).toEqual(['RMSE', 'mixture', 'penalty', 'trees']);
    for (const [i, a] of layout.titles.entries()) {
      for (const button of layout.modebar) {
        expect(overlaps(a, button), `axis label ${a.text} sits under the modebar`).toBe(false);
      }
      for (const b of layout.titles.slice(i + 1)) {
        expect(overlaps(a, b), `axis labels ${a.text} and ${b.text} overlap`).toBe(false);
      }
    }
    expect(layout.ticks.length).toBeGreaterThan(0);
    for (const tick of layout.ticks) expect(tick.length, `long tick label "${tick}"`).toBeLessThanOrEqual(8);
  });

  test('scatter y-axis title sits outside its tick labels, phone and desktop, dark and light', async ({ page, request }) => {
    const jobId = await runTuningJob(request, { countries: ['Norway'], fitMode: 'standard', models: LINEAR_AND_BOOST });
    await openTuning(page, jobId, 'dark');
    const card = mainChartCard(page);
    const scatter = card.locator('.js-plotly-plot').first();

    const viewports = [
      { width: 390, height: 844 },
      { width: 1440, height: 900 },
    ];
    const palettes: Palette[] = ['ayuemerald', 'light'];

    for (const viewport of viewports) {
      await page.setViewportSize(viewport);
      const phone = viewport.width < 640;
      for (const palette of palettes) {
        await switchPalette(page, palette);
        // The palette really is the one on screen: a dark or a light chart.
        const luminance = (await chartReadability(page))[0].backgroundLuminance;
        if (palette === 'light') expect(luminance, 'light palette painted a dark chart').toBeGreaterThan(0.8);
        else expect(luminance, 'dark palette painted a light chart').toBeLessThan(0.2);

        for (const param of ['mixture', 'penalty', 'trees']) {
          const where = `${param}, ${palette}, ${viewport.width}x${viewport.height}`;
          await page.getByRole('combobox', { name: 'Parameter to plot' }).selectOption(param);
          await expect(scatter.locator('.xtitle')).toHaveText(param);
          await page.waitForTimeout(500);
          const box = await scatterGeometry(scatter);

          expect(box.yTitle?.text, `${where}: no y-axis title`).toBe('RMSE');
          expect(box.yTicks.length, `${where}: no y tick labels`).toBeGreaterThan(1);
          const title = box.yTitle as TextBox;
          for (const tick of box.yTicks) {
            expect(boxesOverlap(title, tick), `${where}: y-axis title overlaps tick label ${tick.text}`).toBe(false);
          }
          // Wholly outside the tick-label column, and not cut off by the chart edge.
          const widestTick = Math.min(...box.yTicks.map((t) => t.left));
          expect(title.right, `${where}: y-axis title reaches into the tick labels`).toBeLessThanOrEqual(widestTick - 1);
          expect(title.left, `${where}: y-axis title is cut off at the chart edge`).toBeGreaterThanOrEqual(box.svg.left);

          if (!phone) continue;
          // Phone width: the legend sits under the x-axis title, inside the
          // chart. Two entries fit the plot width and share a row; three do
          // not and take one row each. A 1-SE entry appears when the fold
          // scores put the 1-SE configuration apart from the best one.
          const rows = new Set(box.legend.map((entry) => Math.round(entry.top))).size;
          const entries = box.legend.map((entry) => entry.text);
          const withOneSe = entries.includes('1-SE Rule');
          expect(entries, `${where}: legend entries`).toEqual(
            withOneSe ? ['Configurations', '1-SE Rule', 'Best'] : ['Configurations', 'Best'],
          );
          expect(rows, `${where}: legend rows`).toBe(withOneSe ? 3 : 1);
          for (const [i, entry] of box.legend.entries()) {
            expect(entry.top, `${where}: legend entry ${entry.text} overlaps the x-axis title`).toBeGreaterThanOrEqual(
              (box.xTitle as TextBox).bottom,
            );
            expect(entry.bottom, `${where}: legend entry ${entry.text} runs past the chart`).toBeLessThanOrEqual(
              box.svg.bottom + 0.5,
            );
            expect(entry.right, `${where}: legend entry ${entry.text} runs past the chart`).toBeLessThanOrEqual(
              box.svg.right + 0.5,
            );
            for (const other of box.legend.slice(i + 1)) {
              expect(boxesOverlap(entry, other), `${where}: legend entries ${entry.text} and ${other.text} overlap`).toBe(false);
            }
          }
        }
      }
    }
  });
});
