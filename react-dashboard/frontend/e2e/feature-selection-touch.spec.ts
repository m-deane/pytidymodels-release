import { test, expect, type Page } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * Feature Selection on a touch phone (390 x 844, coarse pointer), both shells,
 * real backend and the real step_select_variance_threshold step:
 * - every control on the page (selects, fields, buttons, disclosures and
 *   checkbox rows) is at least 44 px tall, and every button at least 44 px wide;
 * - the score chart's "kept"/"dropped" word ends inside the chart (the shared
 *   portrait chrome caps the right margin at 16 px, which used to cut it to "ke");
 * - a long method name wraps inside its results card, which never scrolls sideways;
 * - the column profile starts collapsed, so Run is reachable without the EDA charts.
 *
 * Fixture e2e/fixtures/closure_panel.csv: date, region, y, x1 (North 48 rows, South 20).
 */
const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE = path.join(HERE, 'fixtures', 'closure_panel.csv');
const METHOD = 'step_select_variance_threshold';
const HIT = 43.5;

type Shell = 'classic' | 'hub';

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  for (let i = 0; i < 3; i += 1) {
    if (await skip.isVisible({ timeout: 750 }).catch(() => false)) await skip.click();
  }
}

async function openTouchPage(page: Page, shell: Shell) {
  await page.addInitScript(() => {
    try {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({
          state: {
            hasSeenWizard: true,
            showWizard: false,
            completedMilestones: [],
            dismissedTooltips: [],
          },
          version: 0,
        }),
      );
    } catch {
      /* storage unavailable */
    }
  });
  await page.goto(shell === 'hub' ? '/?section=featureSelection' : '/feature-selection');
  await expect(page.getByTestId('feature-selection-page')).toBeVisible({
    timeout: 90_000,
  });
  await dismissTour(page);
}

/** Visible controls of the page that are smaller than a 44 px hit. */
async function smallControls(page: Page) {
  return page.getByTestId('feature-selection-page').evaluate((root, hit) => {
    const out: string[] = [];
    const visible = (el: Element) => {
      const r = el.getBoundingClientRect();
      const style = getComputedStyle(el);
      return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
    };
    const name = (el: Element) =>
      `${el.tagName.toLowerCase()}${el.id ? `#${el.id}` : ''} "${(el.getAttribute('aria-label') || el.textContent || '').trim().slice(0, 40)}"`;
    const controls = root.querySelectorAll(
      'select, input:not([type="checkbox"]):not([type="radio"]):not([type="range"]), button, summary',
    );
    for (const el of controls) {
      if (!visible(el) || el.closest('.js-plotly-plot') || el.classList.contains('sr-only')) continue;
      const r = el.getBoundingClientRect();
      if (r.height < hit) out.push(`${name(el)} is ${Math.round(r.height)} px tall`);
      if (el.tagName === 'BUTTON' && r.width < hit) out.push(`${name(el)} is ${Math.round(r.width)} px wide`);
    }
    for (const box of root.querySelectorAll('input[type="checkbox"]')) {
      if (!visible(box)) continue;
      const row = box.closest('label') ?? box;
      const r = row.getBoundingClientRect();
      const own = box.getBoundingClientRect();
      if (Math.max(r.height, own.height) < hit) out.push(`${name(box)} row is ${Math.round(r.height)} px tall`);
    }
    return out;
  }, HIT);
}

for (const shell of ['classic', 'hub'] as Shell[]) {
  test.describe(`touch phone, ${shell} shell`, () => {
    test.use({
      viewport: { width: 390, height: 844 },
      hasTouch: true,
      isMobile: true,
    });

    test('44 px controls, the score chart word fits, nothing scrolls sideways', async ({ page }) => {
      test.setTimeout(300_000);
      await openTouchPage(page, shell);
      {
        await page.locator('#fs-upload').setInputFiles(FIXTURE);
        const outcome = page.getByTestId('fs-outcome-select');
        await expect(outcome.locator('option', { hasText: /^y$/ })).toHaveCount(1, { timeout: 60_000 });
        await outcome.selectOption('y');
        await page.locator('#fs-date').selectOption('date');
        await page.locator('#fs-group').selectOption('region');
        await dismissTour(page);

        // The column profile starts collapsed on a phone and opens on request.
        const profile = page.getByTestId('fs-eda-toggle');
        await expect(profile).toHaveAttribute('aria-expanded', 'false');
        await expect(page.getByTestId('fs-eda-columns')).toHaveCount(0);

        // Per-group controls on show, so their rows are measured too.
        await page.getByTestId('fs-per-group-toggle').check();
        await expect(page.getByTestId('fs-group-picker')).toContainText('North', { timeout: 60_000 });
        await page.getByTestId('fs-per-group-toggle').uncheck();

        const search = page.getByLabel('Search methods');
        await search.fill(METHOD);
        await page.getByLabel(`Select ${METHOD}`).check();
        await page.getByRole('button', { name: `Parameters of ${METHOD}`, exact: true }).click();
        await page.getByTestId('fs-run').click();
        const row = page.getByTestId('fs-results-table').getByRole('row').filter({ hasText: METHOD });
        await expect(row).toContainText(/ok/i, { timeout: 240_000 });
        await row.getByRole('button', { name: 'Show' }).click();
        const chart = page.getByTestId('fs-score-chart');
        await expect(chart.locator('svg.main-svg').first()).toBeAttached({
          timeout: 30_000,
        });
        // Plotly settles its automargins after the first draw.
        await page.waitForTimeout(800);

        // Every verdict word ends inside the chart's svg.
        const words = await chart.evaluate((root) => {
          const svg = root.querySelector('svg.main-svg')!.getBoundingClientRect();
          return Array.from(root.querySelectorAll('.annotation-text')).map((t) => {
            const r = t.getBoundingClientRect();
            return {
              text: t.textContent,
              left: r.left - svg.left,
              right: svg.right - r.right,
            };
          });
        });
        expect(words.length).toBeGreaterThan(0);
        for (const w of words) {
          expect(['kept', 'dropped']).toContain(w.text);
          expect(w.right, `"${w.text}" ends inside the chart`).toBeGreaterThanOrEqual(0);
        }

        // The method name wraps in its card: the code ends inside its cell, nothing scrolls sideways.
        const fit = await page.getByTestId('fs-results-table').evaluate((table, step) => {
          const code = Array.from(table.querySelectorAll('code')).find((c) => c.textContent === step)!;
          const cell = code.closest('td')!.getBoundingClientRect();
          const wrapper = table.parentElement!;
          return {
            overflow: code.getBoundingClientRect().right - cell.right,
            scroll: wrapper.scrollWidth - wrapper.clientWidth,
          };
        }, METHOD);
        expect(fit.overflow).toBeLessThanOrEqual(0.5);
        expect(fit.scroll).toBeLessThanOrEqual(0);
        expect(
          await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth),
        ).toBeLessThanOrEqual(0);

        // Results controls (Show/Hide, exports, Apply, vote filter) with the profile open.
        await profile.click();
        await expect(page.getByTestId('fs-eda-columns')).toBeVisible();
        await test.step('measure controls with the pooled results', async () => {
          expect(await smallControls(page)).toEqual([]);
        });
        // Per-group controls (minimum rows, All / None, group rows); this clears the pooled result.
        await page.getByTestId('fs-per-group-toggle').check();
        await expect(page.getByTestId('fs-group-picker')).toContainText('North', { timeout: 60_000 });
        await test.step('measure the per-group controls', async () => {
          expect(await smallControls(page)).toEqual([]);
        });
      }
    });
  });
}
