import { expect, test, type Page } from '@playwright/test';
import {
  COUNTRIES,
  FOREST,
  FORMULA,
  LINEAR,
  PREDICTORS,
  openComparison,
  refineryCsv,
  runJob,
  uploadCsv,
} from './acceptance-evo-notes-2026-11/compare/compareRun';

/**
 * Compare on real refinery runs (refinery_margins.csv, Algeria + Denmark,
 * linear_reg + rand_forest): nothing clips or scrolls sideways at 1440 or
 * 390, the leaderboard scores each series against itself, and stacking
 * follows the run's fit mode (nested vs global), not its group count.
 */

const ROLES = { target: 'refinery_kbd', date: 'date', predictors: PREDICTORS, group: 'country' };

async function leaderboardTable(page: Page) {
  return page.evaluate(() => {
    const heading = Array.from(document.querySelectorAll('h3')).find(
      (h) => h.textContent?.trim() === 'Model Leaderboard',
    );
    let card: HTMLElement | null = heading?.parentElement ?? null;
    while (card && !card.querySelector('.rank-table')) card = card.parentElement;
    const table = card?.querySelector<HTMLElement>('.rank-table .data-table') ?? null;
    if (!table) return null;
    const headers = Array.from(table.querySelectorAll('thead th')).map((h) => h.textContent?.trim() ?? '');
    const rows = Array.from(table.querySelectorAll('tbody tr')).map((tr) =>
      Array.from(tr.querySelectorAll('td')).map((td) => td.textContent?.trim() ?? ''),
    );
    const wrapped = Array.from(table.querySelectorAll('tbody td.whitespace-nowrap span')).filter(
      (s) => s.getClientRects().length > 1,
    ).length;
    return { sw: table.scrollWidth, cw: table.clientWidth, headers, rows, wrapped };
  });
}

test.describe('compare fits its cards on nested and global runs', () => {
  let nestedJob = '';
  let globalJob = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(600_000);
    const fileId = await uploadCsv(request, 'refinery_algeria_denmark.csv', refineryCsv(COUNTRIES, false));
    nestedJob = await runJob(request, { fileId, roles: ROLES, formula: FORMULA, fitMode: 'nested', models: [LINEAR, FOREST] });
    globalJob = await runJob(request, { fileId, roles: ROLES, formula: FORMULA, fitMode: 'global', models: [LINEAR, FOREST] });
  });

  test('1440: desirability scores each group on its own bounds and the leaderboard fits', async ({ page }) => {
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await openComparison(page, nestedJob);

    const request = page.waitForRequest((r) => r.url().includes('/desirability') && r.method() === 'POST');
    const response = page.waitForResponse((r) => r.url().includes('/desirability') && r.request().method() === 'POST');
    await page.getByRole('button', { name: /Desirability/ }).click();
    const body = JSON.parse((await request).postData() ?? '{}');
    expect(Object.keys(body.group_targets ?? {}).sort()).toEqual(['Algeria', 'Denmark']);
    // Each series' bounds come from its own rows (Algeria ~150, Denmark ~14).
    expect(body.group_targets.Algeria.rmse.low).toBeGreaterThan(100);
    expect(body.group_targets.Denmark.rmse.high).toBeLessThan(50);
    const scored = (await (await response).json()).rows as Array<{ group: string; rank: number; bounds: string }>;
    expect(new Set(scored.map((r) => r.bounds))).toEqual(new Set(['group']));

    await expect(page.getByRole('columnheader', { name: /Desirability/ })).toBeVisible();
    const table = await leaderboardTable(page);
    expect(table).not.toBeNull();
    expect(table!.sw, 'leaderboard wider than its card').toBeLessThanOrEqual(table!.cw + 1);
    expect(table!.wrapped, 'numeric cells wrapping').toBe(0);
    // Ranks restart in each group.
    const groupCol = table!.headers.indexOf('Group');
    const byGroup: Record<string, string[]> = {};
    for (const row of table!.rows) (byGroup[row[groupCol]] ??= []).push(row[0]);
    expect(byGroup).toEqual({ Algeria: ['1', '2'], Denmark: ['1', '2'] });
    // R² in plain decimals.
    const r2 = table!.headers.indexOf('R²');
    for (const row of table!.rows) expect(row[r2]).toMatch(/^-?\d+\.\d+$/);

    // Summary Statistics heatmap: no sideways scroll inside its card.
    await page.getByRole('button', { name: 'Heatmap', exact: true }).click();
    const heat = await page.evaluate(() => {
      const table = Array.from(document.querySelectorAll('table')).find((t) => t.textContent?.includes('Test RMSE'));
      const box = table?.parentElement;
      return box ? { sw: box.scrollWidth, cw: box.clientWidth } : null;
    });
    expect(heat).not.toBeNull();
    expect(heat!.sw).toBeLessThanOrEqual(heat!.cw + 1);
  });

  test('390: no chart title under a modebar, heatmap as cards, member labels whole', async ({ page }) => {
    test.setTimeout(300_000);
    await page.setViewportSize({ width: 390, height: 844 });
    await openComparison(page, nestedJob);

    const title = page.getByTestId('forecast-chart-title');
    await expect(title).toBeVisible();
    const overlaps = await page.evaluate(() =>
      Array.from(document.querySelectorAll('.js-plotly-plot')).filter((p) => {
        const t = p.querySelector('.gtitle')?.getBoundingClientRect();
        const m = p.querySelector('.modebar')?.getBoundingClientRect();
        return !!t && !!m && t.width > 0 && m.width > 0 && t.right > m.left && t.left < m.right && t.bottom > m.top && t.top < m.bottom;
      }).length,
    );
    expect(overlaps).toBe(0);

    await page.getByRole('button', { name: 'Heatmap', exact: true }).click();
    const cards = page.getByTestId('metric-heatmap-cards');
    await expect(cards.locator('li')).toHaveCount(4);
    const cardOverflow = await cards.evaluate((ul) =>
      Array.from(ul.querySelectorAll('li')).filter((li) => li.scrollWidth > li.clientWidth + 1).length,
    );
    expect(cardOverflow).toBe(0);

    await page.getByRole('button', { name: 'Stacking', exact: true }).click();
    const stacking = page.getByTestId('stacking-panel');
    await stacking.getByRole('button', { name: /Create Stack/ }).click();
    await expect(stacking.getByText('Member Weights', { exact: true })).toBeVisible({ timeout: 180_000 });
    const labels = await stacking.getByTestId('member-weight-label').evaluateAll((els) =>
      els.map((el) => ({ text: (el as HTMLElement).innerText, cut: el.scrollWidth > el.clientWidth + 1 })),
    );
    expect(labels).toHaveLength(4);
    for (const label of labels) {
      expect(label.cut, label.text).toBe(false);
      expect(label.text).toMatch(/^(Algeria|Denmark)\nformula_1_(linear_reg|rand_forest)$/);
    }
    await expect(stacking.getByText('Per-Group Accuracy (later test rows)')).toBeVisible();
    await expect(stacking.getByTestId('nested-selection-note')).toContainText('played no part in choosing them');
  });

  test('a global run blends its pooled fits with no per-group warning', async ({ page }) => {
    test.setTimeout(240_000);
    await openComparison(page, globalJob);
    const kinds: string[] = [];
    page.on('request', (r) => {
      if (r.url().endsWith('/stacks/ensemble') && r.method() === 'POST') kinds.push(JSON.parse(r.postData() ?? '{}').kind);
    });
    await page.getByRole('button', { name: 'Stacking', exact: true }).click();
    const stacking = page.getByTestId('stacking-panel');
    await expect(stacking.getByTestId('stacking-mode-text')).toHaveText(/pooled \(global\) fits/);
    await stacking.getByRole('button', { name: /Create Stack/ }).click();
    await expect(stacking.getByText('Member Weights', { exact: true })).toBeVisible({ timeout: 180_000 });
    expect(kinds).toEqual(['stack']);
    await expect(stacking.getByText(/Per-group stacking is not available|one group|run a nested workflow/)).toHaveCount(0);
    await expect(stacking.getByText(/apply only if per-group stacking is unavailable/)).toHaveCount(0);
  });
});
