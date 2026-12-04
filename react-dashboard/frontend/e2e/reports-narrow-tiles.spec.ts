import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { test, expect, type Locator } from '@playwright/test';
import {
  applyTemplate,
  openReports,
  runReportsJob,
  tile,
} from './acceptance-evo-notes-2026-11-w2/reports/reportsRun';

/**
 * Report tiles at phone width (390x844), on real refinery data:
 *  - the correlation heatmap keeps a readable grid and names every column;
 *  - every Top Correlations bar carries its pair name, inside the tile;
 *  - the Durbin-Watson card of Residual Diagnostics is about the same fit as
 *    the residual charts beside it.
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REFINERY = path.resolve(HERE, '../../../_md/__data/refinery_margins.csv');

test.use({ viewport: { width: 390, height: 844 } });

interface Box {
  left: number;
  right: number;
  top: number;
  bottom: number;
  text: string;
}

/** Bounding boxes of the SVG text nodes matching `selector` inside a tile's plot. */
async function textBoxes(tileLocator: Locator, selector: string): Promise<Box[]> {
  return tileLocator.evaluate(
    (el, sel) =>
      [...el.querySelectorAll(`.js-plotly-plot ${sel}`)].map((node) => {
        const r = node.getBoundingClientRect();
        return { left: r.left, right: r.right, top: r.top, bottom: r.bottom, text: (node.textContent ?? '').trim() };
      }),
    selector,
  );
}

const overlap = (a: Box, b: Box) =>
  Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 &&
  Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1;

test.describe('report tiles at phone width', () => {
  test('the data quality charts stay readable', async ({ page }) => {
    test.setTimeout(240_000);
    await page.addInitScript(() => {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
    });
    await page.goto('/workflow/data');
    const input = page.getByTestId('data-upload-input');
    await expect(input).toBeAttached({ timeout: 30_000 });
    await input.setInputFiles(REFINERY);
    await page.waitForFunction(
      () => {
        try {
          const parsed = JSON.parse(localStorage.getItem('workflow-storage') ?? '{}');
          return Boolean(parsed?.state?.dataConfig?.selectedFileId);
        } catch {
          return false;
        }
      },
      undefined,
      { timeout: 60_000 },
    );
    await page.goto('/dashboard/reports');
    await expect(page.getByText('Choose a Template', { exact: true })).toBeVisible({ timeout: 60_000 });
    await applyTemplate(page, 'Data Quality Report');

    // Correlation heatmap: the grid takes most of the tile and names all 8 columns.
    const heatmap = tile(page, 'Correlation Heatmap');
    await heatmap.scrollIntoViewIfNeeded();
    await expect(heatmap.locator('.js-plotly-plot .heatmaplayer')).toBeVisible({ timeout: 60_000 });
    const grid = await heatmap.locator('.js-plotly-plot .cartesianlayer .bglayer .bg, .js-plotly-plot .bglayer .bg').first().boundingBox();
    expect(grid, 'heatmap plot area').not.toBeNull();
    expect(grid!.width, 'heatmap plot area width in px').toBeGreaterThanOrEqual(200);
    expect(grid!.height, 'heatmap plot area height in px').toBeGreaterThanOrEqual(150);

    for (const axis of ['xtick', 'ytick']) {
      const labels = await textBoxes(heatmap, `.${axis} text`);
      expect(labels.length, `${axis} labels drawn`).toBe(8);
      expect(labels.every((l) => l.text.length > 0), `${axis} labels have text`).toBeTruthy();
      const clashes = labels.flatMap((a, i) => labels.slice(i + 1).filter((b) => overlap(a, b)).map((b) => `${a.text} x ${b.text}`));
      expect(clashes, `${axis} labels drawn on top of each other`).toEqual([]);
    }
    const heatmapBox = (await heatmap.boundingBox())!;
    for (const label of await textBoxes(heatmap, '.xtick text, .ytick text')) {
      expect(label.left, `"${label.text}" starts inside the tile`).toBeGreaterThanOrEqual(heatmapBox.x - 1);
      expect(label.right, `"${label.text}" ends inside the tile`).toBeLessThanOrEqual(heatmapBox.x + heatmapBox.width + 1);
    }

    // Top Correlations: one name per bar, wholly inside the tile, none on top of another.
    const top = tile(page, 'Top Correlations');
    await top.scrollIntoViewIfNeeded();
    await expect(top.locator('.js-plotly-plot .barlayer .point').first()).toBeVisible({ timeout: 60_000 });
    const bars = await top.locator('.js-plotly-plot .barlayer .point').count();
    expect(bars, 'bars drawn').toBeGreaterThan(0);
    const names = (await textBoxes(top, '.annotation text, .barlayer .bartext')).filter((n) => / \/ /.test(n.text));
    expect(names.length, `bars with a pair name (${names.map((n) => n.text).join(' | ')})`).toBe(bars);
    const topBox = (await top.boundingBox())!;
    for (const name of names) {
      expect(name.right - name.left, `"${name.text}" has a width`).toBeGreaterThan(20);
      expect(name.left, `"${name.text}" starts inside the tile`).toBeGreaterThanOrEqual(topBox.x);
      expect(name.right, `"${name.text}" ends inside the tile`).toBeLessThanOrEqual(topBox.x + topBox.width);
    }
    const nameClashes = names.flatMap((a, i) => names.slice(i + 1).filter((b) => overlap(a, b)).map((b) => `${a.text} x ${b.text}`));
    expect(nameClashes, 'pair names drawn on top of each other').toEqual([]);

    // The page itself still does not scroll sideways.
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(1);
  });

  test('the Durbin-Watson card describes the fit the residual charts draw', async ({ page, request }) => {
    test.setTimeout(480_000);
    const jobId = await runReportsJob(request, 'nested');
    await openReports(page, jobId);
    await applyTemplate(page, 'Residual Diagnostics');

    const card = tile(page, 'Durbin-Watson');
    const cardNote = card.getByTestId('tile-note');
    await expect(cardNote).toBeVisible({ timeout: 60_000 });
    const noteText = (await cardNote.innerText()).trim();
    expect(noteText, 'Durbin-Watson is not ranked').not.toMatch(/lowest|highest/i);

    // The first chart of the template names its fit the same way.
    const chartNotes = await page
      .locator('.ipad-tile-grid > div')
      .filter({ has: page.locator('.js-plotly-plot') })
      .getByTestId('tile-note')
      .allInnerTexts();
    expect(chartNotes.length, 'chart tiles with a fit note').toBeGreaterThan(0);
    const model = noteText.split(' · ')[0];
    expect(model).toBe('linear_reg');
    for (const chartNote of chartNotes) {
      expect(chartNote.split(' · ')[0], `fit of a chart tile ("${chartNote}") against the card ("${noteText}")`).toBe(model);
    }

    // The value is that fit's Durbin-Watson, as the backend stored it.
    const stats = (await (await request.get(`/api/results/${jobId}/stats`)).json()) as Array<Record<string, unknown>>;
    const group = noteText.split(' · ').find((part) => ['Algeria', 'Denmark', 'Italy'].includes(part));
    const stored = stats.find(
      (row) =>
        row.metric === 'durbin_watson' &&
        String(row.group) === group &&
        String(row.model ?? row.model_id ?? '').includes('linear_reg') &&
        typeof row.value === 'number',
    );
    expect(stored, `stored Durbin-Watson of linear_reg in ${group}`).toBeTruthy();
    await expect(card).toContainText((stored!.value as number).toFixed(4));
  });
});
