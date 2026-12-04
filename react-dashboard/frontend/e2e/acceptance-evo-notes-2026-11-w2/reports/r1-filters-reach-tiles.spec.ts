import { test, expect, type Locator } from '@playwright/test';
import {
  NESTED_COUNTRIES,
  applyTemplate,
  groupSelector,
  openReports,
  plotTraces,
  runReportsJob,
  testRmseByGroup,
  tile,
} from './reportsRun';

/**
 * R1 (Reports tab, filtering): a filter has to change the report that is on
 * the page.
 *
 * One nested run on refinery_margins.csv (linear_reg + decision_tree, one
 * model per country: Algeria, Denmark, Italy). Today:
 *  - ticking a model in the Interactive Report's Model filter leaves the
 *    metrics table, the bar chart and the metric cards unchanged;
 *  - choosing a country in the report's group selector changes the coefficient
 *    tiles only; every other tile keeps showing all three countries;
 *  - the filter then stays behind when its tile is gone: switching to the
 *    Model Comparison template shows the decision-tree rows only, with no
 *    control on the page that explains or clears it;
 *  - the Model filter offers every model twice (its id and its name).
 */

let jobId = '';
/** Holdout RMSE per country, one entry per model, cut to one decimal. */
let rmse: Record<string, string[]> = {};

test.beforeAll(async ({ playwright }, testInfo) => {
  test.setTimeout(600_000);
  const request = await playwright.request.newContext({ baseURL: testInfo.project.use.baseURL });
  jobId = await runReportsJob(request, 'nested');
  rmse = await testRmseByGroup(request, jobId);
  await request.dispose();
});

/** Text of every body row of the table in a tile. */
async function rowTexts(tileLocator: Locator): Promise<string[]> {
  return tileLocator.locator('tbody tr').evaluateAll((rows) =>
    rows.map((row) => (row.textContent ?? '').replace(/\s+/g, ' ').trim()),
  );
}

test.describe('reports R1 filters reach the tiles on the page', () => {
  test('a model filter narrows the tables and charts already shown', async ({ page }) => {
    test.setTimeout(180_000);
    await openReports(page, jobId);
    await applyTemplate(page, 'Interactive Report');

    const table = tile(page, 'Metrics Summary');
    await expect(table.locator('tbody tr').first()).toBeVisible({ timeout: 30_000 });
    const before = await rowTexts(table);
    expect(before.some((r) => r.includes('linear_reg'))).toBeTruthy();
    expect(before.some((r) => r.includes('decision_tree'))).toBeTruthy();

    const modelFilter = tile(page, 'Model Filter');
    await modelFilter.getByRole('checkbox', { name: /decision_tree/ }).first().check();

    // The table keeps decision-tree rows only.
    await expect
      .poll(async () => (await rowTexts(table)).filter((r) => r.includes('linear_reg')).length, {
        timeout: 10_000,
        message: 'linear_reg rows left in the metrics table after filtering to decision_tree',
      })
      .toBe(0);
    expect((await rowTexts(table)).length).toBeGreaterThan(0);

    // The bar chart keeps decision-tree bars only.
    const barLabels = (await plotTraces(tile(page, 'Model Comparison'))).flatMap((t) => [t.name, ...t.x]);
    expect(barLabels.some((label) => label.includes('linear_reg'))).toBeFalsy();
  });

  test('the group selector narrows every tile already shown', async ({ page }) => {
    test.setTimeout(180_000);
    await openReports(page, jobId);
    await applyTemplate(page, 'Model Comparison');

    const table = tile(page, 'Model Comparison');
    await expect(table.locator('tbody tr').first()).toBeVisible({ timeout: 30_000 });
    const others = NESTED_COUNTRIES.filter((c) => c !== 'Denmark').flatMap((c) => rmse[c]);
    expect(rmse.Denmark).toHaveLength(2);
    expect(others).toHaveLength(4);
    // All groups: the table carries the scores of every country.
    const all = await table.innerText();
    for (const value of [...rmse.Denmark, ...others]) expect(all).toContain(value);

    await groupSelector(page).selectOption('Denmark');

    await expect
      .poll(
        async () => {
          const text = await table.innerText();
          return others.filter((value) => text.includes(value));
        },
        { timeout: 10_000, message: 'scores of other countries left in the table after choosing Denmark' },
      )
      .toEqual([]);
    const denmark = await table.innerText();
    for (const value of rmse.Denmark) expect(denmark).toContain(value);

    const bars = await plotTraces(tile(page, 'RMSE by Model'));
    expect(bars.reduce((n, t) => n + t.x.length, 0), 'bars in "RMSE by Model" for Denmark').toBe(2);
  });

  test('a filter does not outlive the tile that set it', async ({ page }) => {
    test.setTimeout(180_000);
    await openReports(page, jobId);
    await applyTemplate(page, 'Interactive Report');
    await tile(page, 'Model Filter').getByRole('checkbox', { name: /decision_tree/ }).first().check();

    // The Model Comparison template has no filter tile.
    await applyTemplate(page, 'Model Comparison');
    const table = tile(page, 'Model Comparison');
    await expect(table.locator('tbody tr').first()).toBeVisible({ timeout: 30_000 });

    const rows = await rowTexts(table);
    expect(
      rows.some((r) => r.includes('linear_reg')),
      `with no filter on the page the table lists every model; rows: ${rows.join(' | ')}`,
    ).toBeTruthy();
  });

  test('the model filter lists each model once', async ({ page }) => {
    test.setTimeout(180_000);
    await openReports(page, jobId);
    await applyTemplate(page, 'Interactive Report');
    const modelFilter = tile(page, 'Model Filter');
    await expect(modelFilter.getByRole('checkbox').first()).toBeVisible({ timeout: 30_000 });
    await expect(modelFilter.getByRole('checkbox')).toHaveCount(2);
  });
});
