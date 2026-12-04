import { test, expect, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * Feature Selection run controls, consensus and correlation heatmap on a phone
 * (390 x 844) and a desktop (1440 x 900), in both shells (classic
 * /feature-selection and the default Spatial Hub at /?section=featureSelection)
 * and both themes.
 *
 * Real backend, real repo data (react-dashboard/backend/sample_data/preem.csv,
 * whose candidate names run to 45 characters) and four catalogue steps, so a
 * column can be kept by four methods:
 * - the "Parallel workers" select is as wide as its longest option needs,
 *   whichever option is chosen;
 * - the correlation heatmap's rows stay at least 20 px tall, also under the
 *   slanted bottom labels of the desktop chart;
 * - the consensus vote chart's axis title clears every tick label;
 * - the consensus table lists the methods that kept a column without breaking
 *   a method name across lines. On a phone the list runs under the column
 *   name across the whole table; on a desktop it keeps its own column. The
 *   rows are table rows at both widths.
 */
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PREEM = path.resolve(__dirname, '../../backend/sample_data/preem.csv');
// Deterministic steps. The variance threshold keeps every varying column, so
// whatever the other three all keep is kept by four methods.
const METHODS = ['step_vif', 'step_select_corr', 'step_filter_anova', 'step_select_variance_threshold'];

type Shell = 'classic' | 'hub';
type Theme = 'light' | 'dark';

/**
 * A measurement that fails the test without stopping it, so one run reports
 * every measure that is off and not only the first.
 */
const measured = expect.configure({ soft: true });

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  for (let i = 0; i < 4; i += 1) {
    if (await skip.isVisible({ timeout: 750 }).catch(() => false)) await skip.click();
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

/**
 * The workers select with one option chosen: its width, and the width the
 * browser gives a copy of it that has no width set (what its longest option needs).
 */
async function workersSelectFit(page: Page, value: string) {
  const select = page.locator('#fs-n-jobs');
  await select.selectOption(value);
  return select.evaluate((el: HTMLSelectElement) => {
    const copy = el.cloneNode(true) as HTMLSelectElement;
    copy.removeAttribute('id');
    Object.assign(copy.style, {
      width: 'auto',
      minWidth: '0',
      maxWidth: 'none',
      position: 'absolute',
      visibility: 'hidden',
    });
    el.parentElement?.appendChild(copy);
    const needed = copy.getBoundingClientRect().width;
    copy.remove();
    return { shown: el.options[el.selectedIndex].textContent ?? '', width: el.getBoundingClientRect().width, needed };
  });
}

/** Plot-area height per row of the correlation heatmap, and how many bottom labels it draws. */
async function correlationRows(page: Page) {
  return page.getByTestId('fs-correlation-chart').evaluate((root) => {
    const plot = root.querySelector('.nsewdrag');
    const rows = root.querySelectorAll('.ytick text').length;
    return {
      rows,
      bottomLabels: root.querySelectorAll('.xtick text').length,
      rowHeight: plot && rows > 0 ? plot.getBoundingClientRect().height / rows : 0,
    };
  });
}

/** Tick labels of the consensus vote chart whose box meets the axis title's box. */
async function ticksUnderConsensusTitle(page: Page) {
  return page.getByTestId('fs-consensus-chart').evaluate((root) => {
    const title = root.querySelector('.g-xtitle text');
    if (!title) return ['no axis title'];
    const t = title.getBoundingClientRect();
    const hits: string[] = [];
    root.querySelectorAll('.xtick text, .ytick text').forEach((tick) => {
      const r = tick.getBoundingClientRect();
      const width = Math.min(t.right, r.right) - Math.max(t.left, r.left);
      const height = Math.min(t.bottom, r.bottom) - Math.max(t.top, r.top);
      if (width > 0.5 && height > 0.5) {
        hits.push(`tick "${tick.textContent}" under title "${title.textContent}" by ${width.toFixed(1)} x ${height.toFixed(1)} px`);
      }
    });
    return hits;
  });
}

/** Geometry of the consensus table and of its row that lists the most methods. */
async function consensusTableFit(page: Page) {
  return page.getByTestId('fs-consensus-table').evaluate((table) => {
    /** Lines the text of an element is drawn on (0 when it is not drawn). */
    const lineCount = (range: Range) => {
      const tops = new Set<number>();
      for (const rect of range.getClientRects()) if (rect.width > 0) tops.add(Math.round(rect.top));
      return tops.size;
    };
    const linesOf = (el: Element) => {
      const range = document.createRange();
      range.selectNodeContents(el);
      return lineCount(range);
    };
    const header = [...table.querySelectorAll('thead th')].find((th) => /kept by/i.test(th.textContent ?? ''));
    const brokenNames = new Set<string>();
    let most = { methods: 0, keptWidth: 0, keptLines: 0, rowHeight: 0 };
    for (const row of table.querySelectorAll('tbody tr')) {
      const cells = row.querySelectorAll('td');
      if (cells.length < 3) continue;
      const kept = cells[2];
      const names = new Set<string>();
      const walker = document.createTreeWalker(kept, NodeFilter.SHOW_TEXT);
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        for (const match of (node.textContent ?? '').matchAll(/step_\w+/g)) {
          names.add(match[0]);
          const range = document.createRange();
          range.setStart(node, match.index);
          range.setEnd(node, match.index + match[0].length);
          if (lineCount(range) > 1) brokenNames.add(match[0]);
        }
      }
      if (names.size > most.methods) {
        most = {
          methods: names.size,
          keptWidth: kept.getBoundingClientRect().width,
          keptLines: linesOf(kept),
          rowHeight: row.getBoundingClientRect().height,
        };
      }
    }
    const scroller = table.parentElement;
    return {
      tableWidth: table.getBoundingClientRect().width,
      sidewaysScroll: scroller ? scroller.scrollWidth - scroller.clientWidth : 0,
      headerLines: header ? linesOf(header) : 0,
      brokenNames: [...brokenNames],
      most,
    };
  });
}

const CASES: { shell: Shell; theme: Theme; width: number; height: number }[] = [
  { shell: 'hub', theme: 'light', width: 390, height: 844 },
  { shell: 'classic', theme: 'dark', width: 390, height: 844 },
  { shell: 'hub', theme: 'dark', width: 1440, height: 900 },
  { shell: 'classic', theme: 'light', width: 1440, height: 900 },
];

for (const c of CASES) {
  test.describe(`Feature Selection controls and consensus, ${c.shell} shell at ${c.width} px (${c.theme})`, () => {
    test.use({ viewport: { width: c.width, height: c.height } });

    test('the workers select, the correlation rows, the vote chart title and the consensus table all fit', async ({
      page,
    }) => {
      test.setTimeout(300_000);
      const phone = c.width < 640;
      const upload = await page.request.post('/api/data/upload', {
        multipart: {
          file: { name: 'preem.csv', mimeType: 'text/csv', buffer: readFileSync(PREEM) },
        },
      });
      expect(upload.ok()).toBeTruthy();
      const fileId: string = (await upload.json()).file_id;

      try {
        await openPage(page, c.shell, c.theme);
        const saved = page.locator('#fs-saved');
        await expect(saved.locator(`option[value="${fileId}"]`)).toHaveCount(1, { timeout: 30_000 });
        await saved.selectOption(fileId);
        const outcome = page.getByTestId('fs-outcome-select');
        await expect(outcome.locator('option', { hasText: /^target$/ })).toHaveCount(1, { timeout: 60_000 });
        await outcome.selectOption('target');
        await dismissTour(page);
        await openColumnProfile(page);

        // Parallel workers: no option is cut off, whichever one is shown.
        const values = await page.locator('#fs-n-jobs option').evaluateAll((options) =>
          options.map((o) => (o as HTMLOptionElement).value),
        );
        expect(values).toContain('1');
        for (const value of values) {
          const fit = await workersSelectFit(page, value);
          measured(fit.width, `width of the workers select showing "${fit.shown}", px`).toBeGreaterThanOrEqual(
            fit.needed - 0.5,
          );
        }
        await page.locator('#fs-n-jobs').selectOption('2');

        // Correlation heatmap: nine numeric columns, each row at least 20 px tall.
        const correlation = page.getByTestId('fs-correlation-chart');
        await expect(correlation.locator('svg.main-svg').first()).toBeAttached({ timeout: 60_000 });
        await measured
          .poll(async () => (await correlationRows(page)).rowHeight, { message: 'correlation heatmap row height, px' })
          .toBeGreaterThanOrEqual(20);
        const grid = await correlationRows(page);
        measured(grid.rows, 'correlation heatmap rows').toBe(9);
        // The desktop chart names the columns along the bottom too; the phone chart leaves that to the rows.
        measured(grid.bottomLabels, 'correlation heatmap bottom labels').toBe(phone ? 0 : 9);

        const search = page.getByLabel('Search methods');
        for (const method of METHODS) {
          await search.fill(method);
          await page.getByLabel(`Select ${method}`, { exact: true }).check();
        }
        await page.getByTestId('fs-run').click();
        const results = page.getByTestId('fs-results-table');
        for (const method of METHODS) {
          await expect(results.getByRole('row').filter({ hasText: method }).first()).toContainText(/ok/i, {
            timeout: 240_000,
          });
        }

        // Vote chart: the axis title sits below the tick labels, not on the middle one.
        await expect(page.getByTestId('fs-consensus-chart').locator('svg.main-svg').first()).toBeAttached({
          timeout: 30_000,
        });
        await measured
          .poll(() => ticksUnderConsensusTitle(page), { message: 'consensus chart tick labels under the axis title' })
          .toEqual([]);

        // Consensus table.
        const consensus = page.getByTestId('fs-consensus-table');
        await expect(consensus).toBeVisible();
        const fit = await consensusTableFit(page);
        expect(fit.most.methods, 'a column kept by all four methods').toBe(4);
        measured(fit.brokenNames, 'method names broken across lines').toEqual([]);
        measured(fit.sidewaysScroll, 'sideways scroll of the consensus table, px').toBeLessThanOrEqual(0);
        if (phone) {
          // The method list runs under the column name, across the whole table.
          measured(fit.most.keptWidth, 'width of the method list, px').toBeGreaterThanOrEqual(fit.tableWidth * 0.9);
          measured(fit.most.keptLines, 'lines taken by four method names').toBeLessThanOrEqual(3);
          measured(fit.headerLines, 'lines of the header row, which a phone does not draw').toBe(0);
          await measured(consensus.getByText('Kept by:').first()).toBeVisible({ timeout: 2_000 });
        } else {
          // The method list has its own column: one line, or two in the narrower classic card.
          measured(fit.most.keptLines, 'lines taken by four method names').toBeLessThanOrEqual(2);
          measured(fit.headerLines, 'lines of the "Kept by" header').toBe(1);
          await measured(consensus.getByText('Kept by:').first()).toBeHidden({ timeout: 2_000 });
        }
        // Still a table to assistive technology: one row per candidate column.
        const totaltar = consensus.getByRole('row').filter({ has: page.getByRole('cell', { name: 'totaltar', exact: true }) });
        await measured(totaltar).toHaveCount(1);
        await measured(totaltar).toContainText('step_vif', { timeout: 2_000 });

        const sideways = await page.evaluate(() => {
          const measure = (el: Element | null) => (el ? el.scrollWidth - el.clientWidth : 0);
          return {
            document: measure(document.documentElement),
            scrollRegion: measure(document.querySelector('main.scroll-region')),
            page: measure(document.querySelector('[data-testid="feature-selection-page"]')),
          };
        });
        measured(sideways, 'sideways scroll of the page, px').toEqual({ document: 0, scrollRegion: 0, page: 0 });
      } finally {
        await page.request.delete(`/api/data/datasets/${fileId}?delete_data=true`);
      }
    });
  });
}

test.describe('Feature Selection text follows the zoom setting', () => {
  /** Smallest and largest font size of the text shown in the page body, and how many elements carry text. */
  async function textSizes(page: Page) {
    return page.locator('main').evaluate((root) => {
      const sizes: number[] = [];
      root.querySelectorAll('*').forEach((el) => {
        const ownText = Array.from(el.childNodes).some(
          (n) => n.nodeType === Node.TEXT_NODE && (n.textContent ?? '').trim() !== '',
        );
        if (!ownText || (el as HTMLElement).getClientRects().length === 0) return;
        sizes.push(parseFloat(getComputedStyle(el).fontSize));
      });
      return { count: sizes.length, smallest: Math.min(...sizes), largest: Math.max(...sizes) };
    });
  }

  async function openAtZoom(page: Page, zoom: number) {
    await page.addInitScript((level) => {
      try {
        localStorage.setItem('ui-zoom', JSON.stringify({ state: { zoom: level }, version: 0 }));
      } catch {
        /* storage unavailable */
      }
    }, zoom);
    await openPage(page, 'classic', 'dark');
    await expect(page.locator('header select[aria-label="Zoom"]')).toHaveValue(String(zoom));
    // The method catalogue carries the smallest labels of the page.
    // Families are collapsible and the first one starts open, so wait for any step it lists.
    await expect(page.getByText(/^step_\w+$/).first()).toBeVisible({ timeout: 90_000 });
  }

  test('the smallest labels grow and shrink with the zoom level', async ({ browser, baseURL }) => {
    const measuredAt: Record<number, { count: number; smallest: number; largest: number }> = {};
    for (const zoom of [100, 125, 80]) {
      const context = await browser.newContext({ baseURL, viewport: { width: 1440, height: 900 } });
      const page = await context.newPage();
      await openAtZoom(page, zoom);
      measuredAt[zoom] = await textSizes(page);
      await context.close();
    }
    console.log(`[featureSelection-layout-fit] text sizes by zoom: ${JSON.stringify(measuredAt)}`);
    expect(measuredAt[100].count).toBeGreaterThan(50);
    expect(measuredAt[125].smallest).toBeCloseTo(measuredAt[100].smallest * 1.25, 1);
    expect(measuredAt[80].smallest).toBeCloseTo(measuredAt[100].smallest * 0.8, 1);
  });
});
