import { test, expect } from '@playwright/test';
import {
  NESTED_COUNTRIES,
  applyTemplate,
  coefficientRowCount,
  groupSelector,
  openReports,
  plotTraces,
  runReportsJob,
  tile,
} from './reportsRun';

/**
 * R1 (Reports tab, grouped models): a report on a grouped run has to say
 * which group each number belongs to.
 *
 * Two runs on refinery_margins.csv (linear_reg + decision_tree):
 *  - nested: one model per country (Algeria, Denmark, Italy);
 *  - single: Algeria only, no group column.
 *
 * Today, with "All Groups" on the nested run:
 *  - metrics tables list "linear_reg" three times and "decision_tree" three
 *    times with no column saying which country a row is;
 *  - "RMSE by Model" stacks the three countries' bars on one label per model;
 *  - Forecast vs Actuals joins all three countries into one line (576 points
 *    on 192 dates);
 *  - the Best Model / Test RMSE cards and the model summary show one
 *    country's numbers without naming it;
 *  - the Coefficients table repeats Intercept, brent, ... with no model or
 *    country and stops at 20 of the 27 rows without saying so;
 *  - the Metric Heatmap keys its rows by model name, so React reports
 *    duplicate keys.
 * And the single run, which has no groups, still shows a group selector
 * offering "global".
 */

const jobs = { nested: '', single: '' };
let coefficientRows = 0;

test.beforeAll(async ({ playwright }, testInfo) => {
  test.setTimeout(600_000);
  const request = await playwright.request.newContext({ baseURL: testInfo.project.use.baseURL });
  jobs.nested = await runReportsJob(request, 'nested');
  jobs.single = await runReportsJob(request, 'single');
  coefficientRows = await coefficientRowCount(request, jobs.nested);
  await request.dispose();
});

const namesEveryCountry = (text: string) => NESTED_COUNTRIES.filter((c) => !text.includes(c));

test.describe('reports R1 grouped run', () => {
  test('model tables and bar charts tell the groups apart', async ({ page }) => {
    test.setTimeout(180_000);
    await openReports(page, jobs.nested);
    await expect(groupSelector(page)).toHaveValue('');
    await applyTemplate(page, 'Model Comparison');

    const table = tile(page, 'Model Comparison');
    await expect(table.locator('tbody tr').first()).toBeVisible({ timeout: 30_000 });
    expect
      .soft(namesEveryCountry(await table.innerText()), 'countries the metrics table does not name')
      .toEqual([]);

    // No two bars of one series share a label.
    const chart = tile(page, 'RMSE by Model');
    await expect(chart.locator('.js-plotly-plot')).toBeAttached({ timeout: 30_000 });
    const traces = await plotTraces(chart);
    expect(traces.length).toBeGreaterThan(0);
    for (const trace of traces) {
      expect
        .soft(new Set(trace.x).size, `distinct bar labels in series "${trace.name}" (${trace.x.join(', ')})`)
        .toBe(trace.x.length);
    }
  });

  test('forecast vs actuals draws one point per date in each series', async ({ page }) => {
    test.setTimeout(180_000);
    await openReports(page, jobs.nested);
    await applyTemplate(page, 'Forecast Report');

    const chart = tile(page, 'Forecast vs Actuals');
    await expect(chart.locator('.js-plotly-plot')).toBeAttached({ timeout: 30_000 });
    const traces = await plotTraces(chart);
    expect(traces.length).toBeGreaterThan(0);
    for (const trace of traces) {
      expect
        .soft(new Set(trace.x).size, `distinct dates in series "${trace.name}" of ${trace.x.length} points`)
        .toBe(trace.x.length);
    }
  });

  test('cards and the model summary say which group their numbers describe', async ({ page }) => {
    test.setTimeout(180_000);
    await openReports(page, jobs.nested);
    await applyTemplate(page, 'Executive Summary');

    const scope = /Algeria|Denmark|Italy|groups?/i;
    for (const title of ['Best Model', 'Test RMSE', 'Top Model Summary']) {
      const card = tile(page, title);
      await expect(card).toBeVisible({ timeout: 30_000 });
      // The tile header is the title; the scope has to be in the body.
      const body = (await card.innerText()).replace(title, '');
      expect.soft(body, `"${title}" tile`).toMatch(scope);
    }
  });

  test('the coefficients table names model and group and accounts for every row', async ({ page }) => {
    test.setTimeout(180_000);
    const duplicateKeys: string[] = [];
    page.on('console', (message) => {
      if (message.type() === 'error' && /two children with the same key/i.test(message.text())) {
        duplicateKeys.push(message.text().slice(0, 160));
      }
    });
    await openReports(page, jobs.nested);
    await applyTemplate(page, 'Technical Report');

    const table = tile(page, 'Coefficients');
    await expect(table.locator('tbody tr').first()).toBeVisible({ timeout: 30_000 });
    const text = await table.innerText();
    expect.soft(namesEveryCountry(text), 'countries the coefficients table does not name').toEqual([]);
    expect.soft(text, 'coefficients table names the model of a row').toMatch(/linear_reg/);

    // Either every stored row is shown, or the tile says how many there are.
    const shown = await table.locator('tbody tr').count();
    expect(coefficientRows).toBeGreaterThan(20);
    expect
      .soft(
        shown === coefficientRows || new RegExp(`\\b${coefficientRows}\\b`).test(text),
        `${shown} of ${coefficientRows} coefficient rows shown, and the tile does not mention ${coefficientRows}`,
      )
      .toBeTruthy();

    await expect(tile(page, 'Metric Heatmap')).toBeVisible();
    expect.soft(duplicateKeys, 'React duplicate-key errors while the report rendered').toEqual([]);
  });

  test('a run without groups shows no group selector', async ({ page }) => {
    test.setTimeout(180_000);
    await openReports(page, jobs.single);
    await applyTemplate(page, 'Quick Summary');
    await expect(tile(page, 'Test RMSE')).toBeVisible({ timeout: 30_000 });
    await expect(groupSelector(page)).toHaveCount(0);
  });
});
