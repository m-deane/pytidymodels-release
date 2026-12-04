import { test, expect, type Page } from '@playwright/test';
import { cardTitled, modelSelect, openModelDetails, runRefineryJob } from './modelsRun';

/**
 * MQ: review of the Model Coefficients panel (grouped / pooled display,
 * readability). One global fit of linear_reg + rand_forest over two countries.
 *
 *  F1  A global (pooled) fit stores one coefficient set under group "global".
 *      Selecting a country shows "No coefficients available".
 *  F2  rand_forest rows are feature importances, shown under a "Coef" header
 *      with empty Std Err / P-Val / VIF columns.
 *  F3  P-values print as "0.0000" (p == 0) or "4.7895e-5" instead of the
 *      "<0.001" floor the shared formatter applies to p-values.
 *  F6  The PDF report prints `std_error || 0` and `p_value || 0`, so a model
 *      with no inference (rand_forest) is reported with p = 0.0000.
 */
let jobId = '';

test.beforeAll(async ({ playwright }, testInfo) => {
  test.setTimeout(300_000);
  const request = await playwright.request.newContext({ baseURL: testInfo.project.use.baseURL });
  jobId = await runRefineryJob(request, {
    countries: ['Algeria', 'Denmark'],
    fitMode: 'global',
    models: [
      { name: 'Linear Regression', model_type: 'linear_reg', engine: 'sklearn', params: {} },
      { name: 'Random Forest', model_type: 'rand_forest', engine: 'sklearn', params: { trees: 50 } },
    ],
  });
  await request.dispose();
});

async function selectModel(page: Page, value: string) {
  await modelSelect(page).selectOption(value);
}

test.describe('models MQ coefficients panel', () => {
  test('F1: a country of a global fit shows the pooled coefficients', async ({ page }) => {
    await openModelDetails(page, jobId);
    await selectModel(page, 'formula_1_linear_reg::Algeria');
    const card = cardTitled(page, 'Model Coefficients');
    await expect(card.getByText('No coefficients available')).toHaveCount(0);
    await expect(card.getByRole('cell', { name: 'brent', exact: true })).toBeVisible();
    await expect(card.getByRole('cell', { name: 'country[T.Denmark]', exact: true })).toBeVisible();
  });

  test('F2: tree importances are not labelled as coefficients', async ({ page }) => {
    await openModelDetails(page, jobId);
    await selectModel(page, 'formula_1_rand_forest');
    const card = cardTitled(page, 'Model Coefficients');
    await expect(card.getByRole('cell', { name: 'wti', exact: true })).toBeVisible();
    await expect(card.getByRole('columnheader', { name: /importance/i })).toHaveCount(1);
    await expect(card.getByRole('columnheader', { name: /^coef/i })).toHaveCount(0);
  });

  test('F3: p-values use the <0.001 floor', async ({ page }) => {
    await openModelDetails(page, jobId);
    await selectModel(page, 'formula_1_linear_reg');
    const card = cardTitled(page, 'Model Coefficients');
    await expect(card.getByRole('cell', { name: 'Intercept', exact: true })).toBeVisible();
    const pValues = await card.locator('table').first().evaluate((table) => {
      const headers = [...table.querySelectorAll('thead th')].map((th) => th.textContent ?? '');
      const col = headers.findIndex((h) => /p-?val/i.test(h));
      return [...table.querySelectorAll('tbody tr')].map((tr) => {
        const cells = [...tr.querySelectorAll('td')].map((td) => (td.textContent ?? '').trim());
        return { variable: cells.find((c) => c.length > 0) ?? '', p: col >= 0 ? cells[col] : '<no P-Val column>' };
      });
    });
    const byVar = Object.fromEntries(pValues.map((r) => [r.variable, r.p]));
    // Pooled fit on Algeria + Denmark: Intercept p == 0.0 in float64,
    // brent_cracking_nw_europe p = 4.8e-5.
    expect(byVar['Intercept'], JSON.stringify(pValues)).toBe('<0.001');
    expect(byVar['brent_cracking_nw_europe'], JSON.stringify(pValues)).toBe('<0.001');
    for (const row of pValues) {
      expect(row.p, `${row.variable}: ${row.p}`).not.toMatch(/e-\d+/);
    }
  });
});

test.describe('models MQ coefficients export', () => {
  test('F6: the PDF report does not print missing p-values as 0.0000', async ({ page }) => {
    await openModelDetails(page, jobId);
    await selectModel(page, 'formula_1_rand_forest');
    await expect(cardTitled(page, 'Model Coefficients').getByRole('cell', { name: 'wti', exact: true })).toBeVisible();

    const popupPromise = page.waitForEvent('popup');
    await page.getByRole('button', { name: 'Export to PDF' }).click();
    const report = await popupPromise;
    await report.waitForLoadState('domcontentloaded');
    const rows = await report.evaluate(() => {
      const heading = [...document.querySelectorAll('h2')].find((h) => h.textContent === 'Model Coefficients');
      const table = heading?.nextElementSibling as HTMLTableElement | null;
      if (!table) return null;
      return [...table.querySelectorAll('tr')].slice(1).map((tr) =>
        [...tr.querySelectorAll('td')].map((td) => (td.textContent ?? '').trim()),
      );
    });
    expect(rows, 'no Model Coefficients table in the report').not.toBeNull();
    // rand_forest rows carry std_error = p_value = null (importances, no inference).
    for (const [variable, , stdErr, pValue] of rows!) {
      expect(stdErr, `${variable}: std error printed for a model without one`).not.toBe('0.0000');
      expect(pValue, `${variable}: p-value printed for a model without one`).not.toBe('0.0000');
    }
  });
});
