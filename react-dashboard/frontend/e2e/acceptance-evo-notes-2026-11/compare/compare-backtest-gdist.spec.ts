import { expect, test } from '@playwright/test';
import {
  GDIST_AS_OF,
  GDIST_FEATURES,
  GDIST_TARGET,
  FOREST,
  LINEAR,
  gdistAsOfCsv,
  openBacktestTab,
  runJob,
  uploadCsv,
} from './compareRun';

/**
 * K9: the Backtest tab on the GDIST synthetic as-of dataset.
 *
 * Data: `_md/__data/generate_gdist_fvm_synthetic.py` (GOE_NW, monthly means)
 * turned into a two-revision vintage table with an `as_of_date` column. The
 * run is fitted on the Data tab's as-of snapshot; the Backtest tab then
 * runs VintageCV over the uploaded vintage table with the user's settings.
 */
test.describe('compare backtest on GDIST as-of data', () => {
  let jobId = '';
  let fileId = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    fileId = await uploadCsv(request, 'gdist_asof_goe_nw.csv', gdistAsOfCsv('GOE_NW'));
    jobId = await runJob(request, {
      fileId,
      roles: { target: GDIST_TARGET, date: 'date', predictors: GDIST_FEATURES },
      formula: `${GDIST_TARGET} ~ ${GDIST_FEATURES.join(' + ')}`,
      fitMode: 'standard',
      models: [LINEAR, FOREST],
      asOf: {
        vintage_column: GDIST_AS_OF.vintageColumn,
        as_of_date: GDIST_AS_OF.asOfDate,
        selection: GDIST_AS_OF.selection,
      },
    });
  });

  test('K9 run backtest reports finite fold metrics on the as-of dataset', async ({ page }) => {
    test.setTimeout(360_000);
    await openBacktestTab(page, jobId, {
      dataConfig: {
        selectedFileId: fileId,
        dateColumn: 'date',
        groupColumn: null,
        asOf: GDIST_AS_OF,
      },
    });

    // The field (a select of the dataset's columns, or a text box when they
    // are not loaded) starts on the Data tab's as-of column.
    await expect(page.getByLabel('Vintage column (as-of)', { exact: true })).toHaveValue(GDIST_AS_OF.vintageColumn);
    const run = page.getByRole('button', { name: /Run Backtest|Running/ });
    await run.click();
    // The button reads "Running..." (disabled) until the request and polling end.
    await expect(page.getByRole('button', { name: /Run Backtest/ })).toBeEnabled({ timeout: 240_000 });

    const failure = page.getByText(/Failed to run backtest|Backtest failed|timed out|Invalid period/);
    if (await failure.count()) {
      throw new Error(`backtest error shown: ${await failure.first().innerText()}`);
    }
    await expect(page.getByText('Backtest Not Available for This Run')).toHaveCount(0);
    await expect(page.getByText(/^Summary Metrics/)).toBeVisible();
    const rmseRow = page.locator('tr', { has: page.getByText('RMSE', { exact: true }) }).first();
    const average = (await rmseRow.locator('td').nth(1).innerText()).trim();
    expect(Number.isFinite(Number(average)), `RMSE average is "${average}"`).toBeTruthy();
  });
});
