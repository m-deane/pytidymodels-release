import { test, expect, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * Feature Selection layout in both shells (classic /feature-selection and the
 * default Spatial Hub at /?section=featureSelection), light and dark, on a
 * phone (390 x 844) and a desktop (1440 x 900).
 *
 * Real backend, real repo data (react-dashboard/backend/sample_data/preem.csv,
 * whose candidate names run to 45 characters), two catalogue steps and three
 * stability folds. Checked for every chart (selection and stability heatmaps,
 * the expanded method's score chart, the consensus vote chart and the EDA
 * missingness, histogram and correlation charts):
 * - every tick label, colour-bar title and axis title lies inside the SVG;
 * - no label is drawn on another: an axis title clears every tick label, and
 *   the tick labels of one axis clear each other (slanted and vertical labels
 *   are compared as the boxes of their own text);
 * - the chart's box is as tall as its SVG, also after a window resize (Plotly's
 *   resize drops layout.height, so a chart without an element height collapses
 *   to 0 and the next chart is drawn over it), and the chart is what is drawn
 *   at points inside it.
 * Neither the document, the shell's scroll region nor the page body scrolls
 * sideways, and the results table never overflows its card.
 */
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PREEM = path.resolve(__dirname, '../../backend/sample_data/preem.csv');
const VIF = 'step_vif';
const CORR = 'step_select_corr';
const RESULT_CHARTS = ['fs-selection-heatmap', 'fs-stability-heatmap', 'fs-score-chart', 'fs-consensus-chart'];
const EDA_CHARTS = ['fs-histogram-chart', 'fs-correlation-chart'];
const CHARTS = [...RESULT_CHARTS, ...EDA_CHARTS];

type Shell = 'classic' | 'hub';
type Theme = 'light' | 'dark';

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  for (let i = 0; i < 4; i += 1) {
    if (await skip.isVisible({ timeout: 750 }).catch(() => false)) await skip.click();
  }
}

/** Labels of one chart whose box falls outside the chart's SVG. */
async function labelsOutsideSvg(page: Page, testId: string) {
  return page.getByTestId(testId).evaluate((root) => {
    const svg = root.querySelector('svg.main-svg');
    if (!svg) return { labels: 0, outside: ['no svg'], svgRight: Number.NaN, plotWidth: 0 };
    const box = svg.getBoundingClientRect();
    const outside: string[] = [];
    let labels = 0;
    root
      .querySelectorAll('.ytick text, .xtick text, .cbtitle text, .g-xtitle text, .g-ytitle text')
      .forEach((node) => {
        const r = node.getBoundingClientRect();
        if (r.width === 0 && r.height === 0) return;
        labels += 1;
        if (r.left < box.left - 0.5 || r.right > box.right + 0.5 || r.top < box.top - 0.5 || r.bottom > box.bottom + 0.5) {
          outside.push(node.textContent ?? '');
        }
      });
    const plot = root.querySelector('.nsewdrag');
    return {
      labels,
      outside,
      svgRight: box.right,
      plotWidth: plot ? plot.getBoundingClientRect().width : 0,
    };
  });
}

/**
 * Pairs of labels in one chart that are drawn on top of each other.
 *
 * Each tick label, axis title and colour-bar label is taken as the box of its
 * own text, turned with it (tick labels may be slanted or vertical). Two boxes
 * collide when they overlap by more than a tolerance in every direction:
 * - an axis title against a tick label or the other title, and two tick labels
 *   of one axis: 0.5 px, which is rounding only;
 * - labels of different axes, and colour-bar labels: 6 px. These meet only at
 *   a corner of the plot or of the colour bar, where two text boxes may share
 *   the blank band above their digits and below their baseline (3 px each at
 *   the 12 px tick font).
 */
async function labelCollisions(page: Page, testId: string) {
  return page.getByTestId(testId).evaluate((root) => {
    type Point = [number, number];
    interface Label {
      kind: string;
      text: string;
      corners: Point[];
    }
    const seen = new Set<Element>();
    const labels: Label[] = [];
    const collect = (selector: string, kind: string) => {
      root.querySelectorAll<SVGTextElement>(selector).forEach((node) => {
        if (seen.has(node)) return;
        seen.add(node);
        const box = node.getBBox();
        const m = node.getScreenCTM();
        if (!m || (box.width === 0 && box.height === 0)) return;
        const at = (x: number, y: number): Point => [m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f];
        labels.push({
          kind,
          text: node.textContent ?? '',
          corners: [
            at(box.x, box.y),
            at(box.x + box.width, box.y),
            at(box.x + box.width, box.y + box.height),
            at(box.x, box.y + box.height),
          ],
        });
      });
    };
    collect('.g-xtitle text', 'x title');
    collect('.g-ytitle text', 'y title');
    collect('.cbtitle text', 'colour-bar title');
    collect('.cbaxis text', 'colour-bar tick');
    collect('.xtick text', 'x tick');
    collect('.ytick text', 'y tick');

    /** How far two turned boxes reach into each other, px; 0 or less when they are apart. */
    const depth = (p: Point[], q: Point[]) => {
      let least = Infinity;
      for (const box of [p, q]) {
        for (let i = 0; i < 2; i += 1) {
          const [x1, y1] = box[i];
          const [x2, y2] = box[i + 1];
          const length = Math.hypot(x2 - x1, y2 - y1) || 1;
          const nx = (y1 - y2) / length;
          const ny = (x2 - x1) / length;
          const span = (points: Point[]) => {
            const along = points.map(([x, y]) => x * nx + y * ny);
            return [Math.min(...along), Math.max(...along)];
          };
          const [p0, p1] = span(p);
          const [q0, q1] = span(q);
          least = Math.min(least, Math.min(p1, q1) - Math.max(p0, q0));
        }
      }
      return least;
    };
    const isAxisTitle = (kind: string) => kind === 'x title' || kind === 'y title';
    const isAxisTick = (kind: string) => kind === 'x tick' || kind === 'y tick';
    const tolerance = (a: string, b: string) => {
      if (a === b && a.endsWith('tick')) return 0.5;
      if ((isAxisTitle(a) || isAxisTitle(b)) && [a, b].every((k) => isAxisTitle(k) || isAxisTick(k))) return 0.5;
      return 6;
    };

    const collisions: string[] = [];
    for (let i = 0; i < labels.length; i += 1) {
      for (let j = i + 1; j < labels.length; j += 1) {
        const a = labels[i];
        const b = labels[j];
        const reach = depth(a.corners, b.corners);
        if (reach > tolerance(a.kind, b.kind)) {
          collisions.push(`${a.kind} "${a.text}" on ${b.kind} "${b.text}" by ${reach.toFixed(1)} px`);
        }
      }
    }
    return collisions;
  });
}

/** Box height vs SVG height, and which chart is drawn at three points inside it. */
async function chartFootprint(page: Page, testId: string) {
  return page.getByTestId(testId).evaluate((root) => {
    root.scrollIntoView({ block: 'center' });
    const svg = root.querySelector('svg.main-svg');
    const box = root.getBoundingClientRect();
    if (!svg) return { boxHeight: box.height, svgHeight: -1, hits: ['no svg'] };
    const s = svg.getBoundingClientRect();
    const mid = s.top + s.height / 2;
    const reach = Math.min(s.height, window.innerHeight / 2) / 4;
    const hits = [mid - reach, mid, mid + reach].map((y) => {
      const hit = document.elementFromPoint(s.left + s.width * 0.6, y);
      return hit?.closest('[data-testid]')?.getAttribute('data-testid') ?? String(hit?.tagName);
    });
    return { boxHeight: box.height, svgHeight: s.height, hits };
  });
}

/** clientWidth vs scrollWidth of the document, the shell's scroll region and the page body. */
async function sidewaysScroll(page: Page) {
  return page.evaluate(() => {
    const measure = (el: Element | null) => (el ? el.scrollWidth - el.clientWidth : 0);
    return {
      document: measure(document.documentElement),
      scrollRegion: measure(document.querySelector('main.scroll-region')),
      page: measure(document.querySelector('[data-testid="feature-selection-page"]')),
    };
  });
}

async function expectChartsSound(page: Page, width: number, label: string) {
  for (const id of CHARTS) {
    const chart = page.getByTestId(id);
    await expect(chart.locator('svg.main-svg').first()).toBeAttached({ timeout: 30_000 });
    await expect
      .poll(async () => (await labelsOutsideSvg(page, id)).outside, { message: `${label} ${id} labels outside the SVG` })
      .toEqual([]);
    const geometry = await labelsOutsideSvg(page, id);
    expect(geometry.labels, `${label} ${id} has tick labels`).toBeGreaterThan(0);
    expect(geometry.svgRight, `${label} ${id} ends inside the viewport`).toBeLessThanOrEqual(width);
    if (RESULT_CHARTS.includes(id)) {
      expect(geometry.plotWidth, `${label} ${id} keeps a usable plot area`).toBeGreaterThanOrEqual(120);
    }
    await expect
      .poll(() => labelCollisions(page, id), { message: `${label} ${id} labels drawn on each other` })
      .toEqual([]);
    await expect
      .poll(async () => {
        const f = await chartFootprint(page, id);
        return Math.abs(f.boxHeight - f.svgHeight) <= 1 && f.svgHeight > 0;
      }, { message: `${label} ${id} box is as tall as its SVG` })
      .toBe(true);
    const footprint = await chartFootprint(page, id);
    expect(footprint.hits, `${label} ${id} is what is drawn inside it`).toEqual([id, id, id]);
  }
}

async function openPage(page: Page, shell: Shell, theme: Theme) {
  await page.addInitScript((t) => {
    try {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({
          state: { hasSeenWizard: true, showWizard: false, completedMilestones: [], dismissedTooltips: [] },
          version: 0,
        }),
      );
      localStorage.setItem(
        'theme-storage',
        JSON.stringify({ state: { theme: t, presetId: t, presetLocked: false }, version: 1 }),
      );
      localStorage.setItem(
        'orbital-theme',
        JSON.stringify({ state: { theme: t === 'light' ? 'light' : 'ayuemerald', goldHighlights: false }, version: 0 }),
      );
    } catch {
      /* storage unavailable */
    }
  }, theme);
  await page.goto(shell === 'hub' ? '/?section=featureSelection' : '/feature-selection');
  if (shell === 'hub') {
    await expect(page.getByRole('region', { name: 'Feature Selection workspace' })).toBeVisible({ timeout: 90_000 });
  }
  await expect(page.getByRole('heading', { name: 'Feature selection', level: 2, exact: true })).toBeVisible({
    timeout: 90_000,
  });
  await dismissTour(page);
  if (shell === 'classic') {
    // Light sets data-theme="light"; dark is the attribute's absence.
    await expect
      .poll(() => page.evaluate(() => document.documentElement.getAttribute('data-theme')))
      .toBe(theme === 'light' ? 'light' : null);
  } else {
    await expect
      .poll(() => page.evaluate(() => document.documentElement.getAttribute('data-orbital-theme')))
      .toBe(theme === 'light' ? 'light' : 'ayuemerald');
  }
}

/** On a phone the column profile (EDA tables and charts) starts collapsed; open it. */
async function openColumnProfile(page: Page) {
  const toggle = page.getByTestId('fs-eda-toggle');
  await expect(toggle).toBeVisible({ timeout: 60_000 });
  if ((await toggle.getAttribute('aria-expanded')) === 'false') await toggle.click();
  await expect(toggle).toHaveAttribute('aria-expanded', 'true');
}

async function runTwoMethods(page: Page, fileId: string) {
  const saved = page.locator('#fs-saved');
  await expect(saved.locator(`option[value="${fileId}"]`)).toHaveCount(1, { timeout: 30_000 });
  await saved.selectOption(fileId);
  // The picker shows the chosen dataset at once, not only after it has loaded.
  expect(await saved.inputValue()).toBe(fileId);
  const outcome = page.getByTestId('fs-outcome-select');
  await expect(outcome.locator('option', { hasText: /^target$/ })).toHaveCount(1, { timeout: 60_000 });
  await outcome.selectOption('target');
  await openColumnProfile(page);

  await dismissTour(page);
  const search = page.getByLabel('Search methods');
  await search.fill(VIF);
  await page.getByLabel(`Select ${VIF}`, { exact: true }).check();
  await search.fill(CORR);
  await page.getByLabel(`Select ${CORR}`, { exact: true }).check();
  await page.locator('#fs-stability-folds').selectOption('3');
  await page.getByTestId('fs-run').click();

  const results = page.getByTestId('fs-results-table');
  const vifRow = results.getByRole('row').filter({ hasText: VIF });
  await expect(vifRow).toContainText(/ok/i, { timeout: 240_000 });
  await vifRow.getByRole('button', { name: 'Show' }).click();
  return results;
}

const CASES: { shell: Shell; theme: Theme; width: number; height: number; resizeTo: number }[] = [
  { shell: 'classic', theme: 'light', width: 390, height: 844, resizeTo: 430 },
  { shell: 'classic', theme: 'dark', width: 390, height: 844, resizeTo: 430 },
  { shell: 'hub', theme: 'light', width: 390, height: 844, resizeTo: 430 },
  { shell: 'hub', theme: 'dark', width: 390, height: 844, resizeTo: 430 },
  { shell: 'classic', theme: 'light', width: 1440, height: 900, resizeTo: 1300 },
  { shell: 'hub', theme: 'dark', width: 1440, height: 900, resizeTo: 1300 },
];

for (const c of CASES) {
  test.describe(`Feature Selection layout, ${c.shell} shell at ${c.width} px (${c.theme})`, () => {
    test.use({ viewport: { width: c.width, height: c.height } });

    test('charts keep their labels and height, also after a resize, and nothing scrolls sideways', async ({ page }) => {
      test.setTimeout(300_000);
      const upload = await page.request.post('/api/data/upload', {
        multipart: {
          file: { name: 'preem.csv', mimeType: 'text/csv', buffer: readFileSync(PREEM) },
        },
      });
      expect(upload.ok()).toBeTruthy();
      const fileId: string = (await upload.json()).file_id;

      try {
        await openPage(page, c.shell, c.theme);
        const results = await runTwoMethods(page, fileId);

        const scoreChart = page.getByTestId('fs-score-chart');
        await expect(scoreChart).toBeVisible();
        // Drawn below the table, never inside its horizontal scroller.
        expect(
          await results.evaluate((table, chart) => table.contains(chart), await scoreChart.elementHandle()),
        ).toBe(false);
        // No method has a deadline, so the summary has no timeout count.
        await expect(page.getByText(/\d+ timeout/)).toHaveCount(0);
        // The results table (with step_vif's scores open) fits its card.
        expect(await results.evaluate((t) => t.scrollWidth - t.clientWidth)).toBeLessThanOrEqual(0);
        expect(
          await results.evaluate((t) => (t.parentElement ? t.parentElement.scrollWidth - t.parentElement.clientWidth : 0)),
        ).toBeLessThanOrEqual(0);

        await expectChartsSound(page, c.width, 'before resize');
        expect(await sidewaysScroll(page)).toEqual({ document: 0, scrollRegion: 0, page: 0 });

        // A window resize and back: every chart keeps its height and its place.
        await page.setViewportSize({ width: c.resizeTo, height: c.height });
        await page.waitForTimeout(600);
        await expectChartsSound(page, c.resizeTo, `at ${c.resizeTo} px`);
        await page.setViewportSize({ width: c.width, height: c.height });
        await page.waitForTimeout(600);
        await expectChartsSound(page, c.width, 'after resize');
        expect(await sidewaysScroll(page)).toEqual({ document: 0, scrollRegion: 0, page: 0 });
      } finally {
        await page.request.delete(`/api/data/datasets/${fileId}?delete_data=true`);
      }
    });
  });
}
