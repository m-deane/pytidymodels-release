/**
 * Live closure pass: sample load, a tuned fit with primary metric rsq,
 * then the dashboard surfaces that were typechecked but not exercised
 * against a running API. Viewports are emulated Chromium, not a device.
 */
import { test, expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { gotoStudioData, openSectionPanel } from './helpers';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURES = path.join(HERE, 'fixtures');
const OUT = path.join(HERE, '..', 'test-results', 'closure-live');
// Monthly y and x1 for two regions, rows in date order; South has 20 rows, under
// the 30-row minimum.
const PANEL = path.join(FIXTURES, 'closure_panel.csv');
const PARQUET = path.join(FIXTURES, 'mini_ts.parquet');
// 12 future months of North's predictors for the forecast upload.
const FUTURE = path.join(FIXTURES, 'closure_future.csv');

const VIEWPORTS = [
  { id: 'desktop-1440x900', width: 1440, height: 900, touch: false },
  { id: 'ipad-pro-12.9-portrait', width: 1024, height: 1366, touch: true },
  { id: 'ipad-pro-12.9-landscape', width: 1366, height: 1024, touch: true },
] as const;

type Row = { ok: boolean; evidence: string };

async function shot(page: Page, name: string) {
  fs.mkdirSync(OUT, { recursive: true });
  await page.screenshot({ path: `${OUT}/${name}.png`, animations: 'disabled' });
}

async function nav(page: Page, id: string) {
  await dismissToasts(page);
  await page.locator(`[data-nav-id="${id}"]`).click();
}

async function dismissToasts(page: Page) {
  await page.evaluate(() => {
    document.querySelectorAll('[aria-label="Notifications"], [aria-label="Notifications"] *').forEach((node) => {
      (node as HTMLElement).style.pointerEvents = 'none';
    });
  });
}

test.describe.configure({ mode: 'serial' });

for (const vp of VIEWPORTS) {
  test.describe(vp.id, () => {
    test.use({
      viewport: { width: vp.width, height: vp.height },
      hasTouch: vp.touch,
      isMobile: vp.touch,
    });

    test('fitted workflow exercises the closure ledger', async ({ page }) => {
      test.setTimeout(420_000);
      const rows: Record<string, Row> = {};
      const note = (id: string, ok: boolean, evidence: string) => {
        rows[id] = { ok, evidence };
      };
      const pageErrors: string[] = [];
      page.on('pageerror', (err) => pageErrors.push(String(err)));
      page.setDefaultTimeout(20_000);

      let runBody: { metrics?: { primary?: string; all?: string[] }; tuning?: { method?: string } } | null = null;
      let forecastBody: { new_data?: Array<Record<string, unknown>> } | null = null;
      page.on('request', (req) => {
        if (req.method() !== 'POST') return;
        try {
          if (req.url().includes('/api/workflow/run')) runBody = req.postDataJSON();
          if (req.url().includes('/forecast/generate')) forecastBody = req.postDataJSON();
        } catch {
          /* ignore malformed bodies */
        }
      });

      await gotoStudioData(page);
      await page.getByRole('button', { name: 'Help', exact: true }).click();
      await page.getByRole('menuitem', { name: /Getting started guide/i }).click({ force: true });
      const wizard = page.getByRole('dialog');
      await expect(wizard).toBeVisible({ timeout: 10_000 });
      const wizardText = await wizard.innerText();
      const onboardOk = /py_recipes catalog/i.test(wizardText) && !/50\+|140\+/.test(wizardText);
      note('M-onboarding', onboardOk, onboardOk ? 'guide names the installed catalog' : wizardText.slice(0, 240));
      await shot(page, `${vp.id}-onboarding`);
      await page.keyboard.press('Escape');

      const accept = await page.getByTestId('data-upload-input').getAttribute('accept');
      note('M-parquet-accept', !!accept && accept.includes('parquet'), `accept=${accept}`);

      await page.getByTestId('data-upload-input').setInputFiles(PARQUET);
      const parquetToast = page.getByText(/Parquet is used by the server as uploaded/i);
      const parquetFail = page.getByText(/was not stored/i);
      await expect(parquetToast.or(parquetFail)).toBeVisible({ timeout: 30_000 });
      const parquetOk = await parquetToast.isVisible();
      note('M-parquet', parquetOk, parquetOk ? 'parquet stored without a client preview' : 'upload rejected');
      await shot(page, `${vp.id}-parquet`);

      await page.locator('summary').filter({ hasText: 'Dataset library' }).click();
      const sampleBtn = page.getByRole('button', { name: /airpassengers\.csv/ });
      await sampleBtn.scrollIntoViewIfNeeded();
      await sampleBtn.click();
      await expect(page.getByText('Sample loaded')).toBeVisible({ timeout: 30_000 });
      note('sample-air-passengers', true, 'sample button loaded air_passengers through the API');
      await shot(page, `${vp.id}-sample`);

      await page.getByTestId('data-upload-input').setInputFiles(PANEL);
      await expect(page.getByLabel('Target variable (required)')).not.toHaveValue('', { timeout: 30_000 });
      await shot(page, `${vp.id}-panel-data`);

      await dismissToasts(page);
      await page.getByRole('button', { name: /Continue to Build/i }).click({ force: true });
      await openSectionPanel(page, 'execute');
      const groupWarning = page.getByText(/fewer than 30 rows/i);
      const groupOk = await groupWarning.isVisible({ timeout: 10_000 }).catch(() => false);
      note(
        'M-group-preview',
        groupOk,
        groupOk ? 'preview warns that a group is under the minimum' : 'warning text was not shown',
      );
      await shot(page, `${vp.id}-group-preview`);

      await openSectionPanel(page, 'model');
      const expandModel = page.getByRole('button', { name: /Expand Linear Regression parameters/i });
      if (await expandModel.isVisible().catch(() => false)) await expandModel.click();
      await page
        .locator('#section-model')
        .getByText('Penalty', { exact: true })
        .locator('xpath=..')
        .getByRole('switch')
        .click();

      await openSectionPanel(page, 'tuning');
      await page.getByRole('switch', { name: 'Enable hyperparameter tuning' }).click();
      await page.getByRole('button', { name: /All \d+ methods/ }).click();
      await page.getByRole('radio', { name: /Grid Search/ }).click();
      await page.getByLabel('Primary metric for model selection').selectOption('rsq');
      await page.getByLabel('Grid levels per parameter').fill('2');

      await openSectionPanel(page, 'split');
      const windowSettings = page.getByRole('button', { name: /window settings/i });
      if ((await windowSettings.getAttribute('aria-expanded')) !== 'true') {
        await windowSettings.click();
      }
      await page.getByLabel('Initial training window value').fill('20');
      await page.getByLabel('Initial training window unit').selectOption('rows');
      await page.getByLabel('Assessment window value').fill('5');
      await page.getByLabel('Assessment window unit').selectOption('rows');
      await page.getByLabel('Gap between folds value').fill('0');
      await page.getByLabel('Skip unit').selectOption('rows');
      await page.getByLabel('Number of cross-validation slices').fill('2');
      await shot(page, `${vp.id}-tune-config`);

      const start = page.getByTestId('start-workflow');
      if (await start.isDisabled()) {
        const reason = await page.getByTestId('run-fix-reason').innerText().catch(() => 'start disabled');
        note('fit', false, reason);
        fs.writeFileSync(`${OUT}/${vp.id}-evidence.json`, JSON.stringify({ rows, pageErrors }, null, 2));
        await shot(page, `${vp.id}-start-blocked`);
        expect(reason, 'start should be enabled').toBe('');
        return;
      }
      await dismissToasts(page);
      await start.click();
      if (await page.getByText(/fewer than 30 rows/i).isVisible({ timeout: 8_000 }).catch(() => false)) {
        note('M-group-preview', true, 'start warned that a group is under the minimum');
      }
      const runRegion = page.getByRole('region', { name: 'Run workflow' });
      await expect(runRegion.getByText(/^Completed$|^Failed$/).first()).toBeVisible({ timeout: 240_000 });
      const failed = await runRegion.getByText('Failed', { exact: true }).isVisible().catch(() => false);
      note('fit', !failed, failed ? 'run region said Failed' : 'run region said Completed');
      const jobId = await page.evaluate(() => {
        try {
          const raw = localStorage.getItem('workflow-storage');
          const history = JSON.parse(raw || '{}')?.state?.workflowHistory ?? [];
          return String(history[0]?.id || '');
        } catch {
          return '';
        }
      });
      const resultPath = path.join(HERE, '..', '..', 'backend', 'results', `${jobId}.json`);
      let seed: unknown = null;
      if (jobId && fs.existsSync(resultPath)) {
        seed = JSON.parse(fs.readFileSync(resultPath, 'utf8'))?.metadata?.random_seed;
      }
      note('M-seed-metadata', seed === 42, `job=${jobId} random_seed=${String(seed)}`);
      if (!rows['M-group-preview']?.ok && (await page.getByText(/fewer than 30 rows/i).isVisible().catch(() => false))) {
        note('M-group-preview', true, 'start toast warned that a group is under the minimum');
      }
      await shot(page, `${vp.id}-fit-done`);
      expect(failed, 'workflow run failed').toBe(false);

      const primary = runBody?.metrics?.primary;
      const all = runBody?.metrics?.all ?? [];
      note(
        'E1',
        primary === 'rsq' && all.includes('rsq'),
        `primary=${primary} all=${all.join(',')}`,
      );

      await nav(page, 'details');
      await expect(page.getByText(/R²|r_squared|rsq|RMSE/i).locator('visible=true').first()).toBeVisible({ timeout: 20_000 });
      note('E6-details', true, 'model details rendered holdout metrics');
      await shot(page, `${vp.id}-details`);

      await nav(page, 'comparison');
      const excluded = page.getByText(/excluded from rankings until you rerun/i);
      const rankedNow = !(await excluded.isVisible().catch(() => false));
      note('E2-fresh-rank', rankedNow, rankedNow ? 'fresh run is eligible to rank' : 'fresh run was excluded');
      await shot(page, `${vp.id}-leaderboard-fresh`);

      await nav(page, 'backtest');
      await dismissToasts(page);
      const runBacktest = page.getByRole('button', { name: 'Run Backtest' });
      await runBacktest.scrollIntoViewIfNeeded().catch(() => undefined);
      if (await runBacktest.isVisible({ timeout: 15_000 }).catch(() => false)) {
        // With no as-of column the run is blocked and the tab says why.
        if (await runBacktest.isEnabled()) await runBacktest.click();
        const backtestStatus = page.getByText(/still running|not enabled|not available|timed out|vintage column|no as-of column|Backtest/i).first();
        await backtestStatus.waitFor({ timeout: 20_000 }).catch(() => undefined);
        const backtestText = await backtestStatus.innerText().catch(() => '');
        const keptPolling = /still running/i.test(backtestText);
        note(
          'M-backtest-poll',
          backtestText.length > 0 && !keptPolling,
          backtestText.slice(0, 240) || 'no backtest status',
        );
      } else {
        const panelText = await page.getByText(/Vintage Backtesting|No Workflow Results/i).innerText().catch(() => '');
        note('M-backtest-poll', false, panelText || 'Run Backtest was not visible');
      }
      await shot(page, `${vp.id}-comparison`);

      const dm = await page.request.post('/api/backtest/diebold-mariano', {
        data: { backtest_id: 'missing-for-probe', model_a: 'a', model_b: 'b', metric: 'rmse' },
      });
      note(
        'M-dm-route',
        dm.status() === 404,
        `POST /api/backtest/diebold-mariano -> ${dm.status()} ${dm.statusText()}`,
      );

      await nav(page, 'forecast');
      await page.getByRole('button', { name: /Generate Forecast/i }).waitFor({ timeout: 15_000 }).catch(() => undefined);
      const modelScope = await page.getByRole('combobox', { name: /Model/ }).first().isVisible().catch(() => false);
      const groupScope = await page.getByRole('combobox', { name: /Group/ }).first().isVisible().catch(() => false);
      const forecastRoute = page.locator('.ipad-forecast-route');
      const futureInput = forecastRoute.locator('#forecast-new-data');
      if (await futureInput.count()) {
        await futureInput.setInputFiles(FUTURE);
        await expect(forecastRoute.getByText(/closure_future\.csv · 12 rows/)).toBeVisible({ timeout: 10_000 });
      }
      const generate = forecastRoute.getByRole('button', { name: /Generate Forecast/i });
      if (await generate.isEnabled({ timeout: 15_000 }).catch(() => false)) {
        await generate.click();
        const forecastError = page.getByText(/Required base columns|Forecast failed/i);
        const forecastChart = page.locator('.js-plotly-plot').first();
        await expect(forecastError.or(forecastChart)).toBeVisible({ timeout: 30_000 });
        const failedForecast = await forecastError.isVisible().catch(() => false);
        const sentColumns = forecastBody?.new_data?.[0] ? Object.keys(forecastBody.new_data[0]).join(',') : 'no new_data';
        note(
          'M-forecast-scope',
          !failedForecast || modelScope || groupScope,
          `model=${modelScope} group=${groupScope}; ${failedForecast ? await forecastError.innerText() : 'forecast chart rendered'}; sent ${sentColumns}`,
        );
      } else {
        note('M-forecast-scope', false, 'Generate Forecast was not enabled');
      }
      const modebarCount = await page.locator('.modebar').count();
      const coarse = await page.evaluate(() => window.matchMedia('(pointer: coarse)').matches);
      note(
        'M-modebar-coarse',
        !coarse || modebarCount > 0,
        `coarse=${coarse} forecast modebar nodes=${modebarCount}`,
      );
      await shot(page, `${vp.id}-forecast`);

      // Optimise is a dashboard tab of its own (it was a collapsible panel of What-If).
      await nav(page, 'optimise');
      const optimise = page.getByTestId('optimise-panel');
      await expect(optimise).toBeVisible({ timeout: 15_000 });
      const integer = optimise.getByRole('checkbox', { name: /integer/i }).first();
      if (await integer.isVisible().catch(() => false)) {
        await integer.check();
        note('M-optimize-controls', true, 'integer bound and optimise panel are on the fitted model');
      } else {
        const empty = await optimise.innerText();
        note('M-optimize-controls', /No predictors/i.test(empty) === false, empty.slice(0, 200));
      }
      const target = optimise.getByLabel('Optimise target');
      if (await target.isVisible().catch(() => false)) await target.fill('0');
      const runOpt = page.getByTestId('optimise-run');
      if (await runOpt.isEnabled().catch(() => false)) {
        await runOpt.click();
        await expect(optimise.getByText(/best|infeasible|failed|Optimisation|Predicted/i).first()).toBeVisible({ timeout: 30_000 });
      }
      if (vp.id === 'desktop-1440x900') {
        const constraint = optimise.getByLabel('Constraint variable');
        const constraintName = await constraint.locator('option').nth(1).getAttribute('value').catch(() => '');
        if (constraintName) {
          await constraint.selectOption(constraintName);
          await optimise.getByLabel('Constraint upper bound').fill('-1000000');
          const low = optimise.getByLabel(`${constraintName} low`);
          const high = optimise.getByLabel(`${constraintName} high`);
          if (await low.isVisible().catch(() => false)) await low.fill('0');
          if (await high.isVisible().catch(() => false)) await high.fill('1');
          if (await runOpt.isEnabled().catch(() => false)) {
            await runOpt.click();
            const infeasible = optimise.getByText(/No feasible decision|Least-violating|Optimisation failed/i).first();
            await infeasible.waitFor({ timeout: 30_000 }).catch(() => undefined);
            const infeasibleText = await infeasible.innerText().catch(() => '');
            note('M-optimise-infeasible', /No feasible|Least-violating/i.test(infeasibleText), infeasibleText || 'solver did not report infeasible');
          }
        }
      }
      await shot(page, `${vp.id}-optimise`);

      await nav(page, 'reports');
      const groupSelect = page.locator('#reports-group-select');
      const hasGroupSelect = await groupSelect
        .waitFor({ state: 'visible', timeout: 8_000 })
        .then(() => true)
        .catch(() => false);
      let chosenGroup = '';
      if (hasGroupSelect) {
        chosenGroup = (await groupSelect.locator('option').nth(1).getAttribute('value')) || '';
        if (chosenGroup) await groupSelect.selectOption(chosenGroup);
      }
      await dismissToasts(page);
      // The HTML export is built in the browser from the report's own tiles:
      // it downloads a file and asks the server for nothing.
      if ((await page.locator('[data-report-tile]').count()) === 0) {
        await page.getByRole('button', { name: /Executive Summary/ }).first().click();
        await expect(page.locator('[data-report-tile]').first()).toBeVisible({ timeout: 15_000 });
      }
      const tileCount = await page.locator('[data-report-tile]').count();
      const download = page.waitForEvent('download', { timeout: 60_000 });
      await page.getByRole('button', { name: 'Export report' }).click();
      await page.getByRole('button', { name: /One file holding this report/ }).click();
      const exported = await download;
      const exportedPath = await exported.path();
      const exportedHtml = exportedPath ? fs.readFileSync(exportedPath, 'utf8') : '';
      const exportedTiles = (exportedHtml.match(/<section /g) ?? []).length;
      const scoped = chosenGroup ? exportedHtml.includes(`Group: ${chosenGroup}`) : true;
      note(
        'M-reports-group',
        tileCount > 0 && exportedTiles === tileCount && hasGroupSelect && scoped,
        `export ${exported.suggestedFilename()}; tiles ${exportedTiles}/${tileCount}; group=${chosenGroup || 'none'}`,
      );
      await shot(page, `${vp.id}-reports`);

      await nav(page, 'signals');
      await expect(page.getByTestId('signals-tab')).toBeVisible({ timeout: 15_000 });
      const options = await page.request.get('/api/signals/asof/options');
      await page.getByTestId('signals-file-fundamentals').setInputFiles(PANEL);
      await page.getByTestId('signals-file-forwards').setInputFiles(PANEL);
      await page.getByTestId('signals-file-settlements').setInputFiles(PANEL);
      await page.getByTestId('signals-target').fill('y');
      await page.getByTestId('signals-drivers').fill('x1');
      await page.getByTestId('signals-n-dates').fill('6');
      await page.getByTestId('signals-run').click();
      const signalsOut = page.getByTestId('signals-summary').or(page.getByTestId('signals-error'));
      await expect(signalsOut).toBeVisible({ timeout: 90_000 });
      const signalsErr = await page.getByTestId('signals-error').innerText().catch(() => '');
      const versionCopy = /Python 3\.10/.test(signalsErr);
      note(
        'M-signals-runtime',
        options.status() === 200 && !versionCopy,
        `asof/options=${options.status()} error=${signalsErr || 'none'}`,
      );
      await shot(page, `${vp.id}-signals`);

      // Feature Selection hands its kept columns to the workflow fitted above.
      // The page lists the Data tab's dataset as its own "Data tab" entry and
      // starts on it (#570); Apply works only on that dataset with the
      // workflow's outcome (#593), so a copy uploaded on the page would be
      // refused. The first checkbox on the page is "Also save to my datasets"
      // (#599), so methods are ticked through the starting set.
      await nav(page, 'feature-selection');
      const source = page.getByTestId('fs-source-select');
      await expect(source.locator('option[value="workflow"]')).toHaveCount(1, { timeout: 30_000 });
      if ((await source.inputValue()) !== 'workflow') await source.selectOption('workflow');
      await expect(source).toHaveValue('workflow');
      await expect(page.getByTestId('fs-outcome-select')).toBeVisible({ timeout: 30_000 });
      await page.getByTestId('fs-outcome-select').selectOption('y');
      const starter = page.getByTestId('fs-starter-set');
      if (await starter.isEnabled({ timeout: 10_000 }).catch(() => false)) await starter.click();
      const fsRun = page.getByTestId('fs-run');
      await expect(fsRun).toBeEnabled({ timeout: 30_000 });
      await fsRun.click();
      await expect(page.getByTestId('fs-results-table')).toBeVisible({ timeout: 120_000 });
      const apply = page.getByTestId('fs-apply');
      if (await apply.isEnabled({ timeout: 10_000 }).catch(() => false)) {
        await apply.click();
        // Apply first shows the formula now and after; the write waits for this.
        const confirm = page.getByTestId('fs-apply-confirm-button');
        if (await confirm.isEnabled({ timeout: 2_000 }).catch(() => false)) await confirm.click();
        const feedback = page.getByText(/Refused\.|Applied \d+|No consensus|No column is kept|Add a recipe/);
        await expect(feedback.first()).toBeVisible({ timeout: 10_000 });
        const feedbackText = await feedback.first().innerText();
        note('M-feature-selection-handoff', /^Applied \d+/.test(feedbackText), feedbackText);
      } else {
        const reason = await page.getByTestId('fs-apply-blocked').innerText().catch(() => 'no reason shown');
        note('M-feature-selection-handoff', false, `apply stayed disabled: ${reason}`);
      }
      await shot(page, `${vp.id}-feature-selection`);

      await page.reload();
      await nav(page, 'comparison');
      // A reloaded run keeps its ranking when its stored stats carry holdout
      // (split='test') scores, as this time-split run's do; only results saved
      // without them show the rerun banner (resultsStore restore rule).
      await expect(page.getByText(/linear_reg/).locator('visible=true').first()).toBeVisible({ timeout: 30_000 });
      const rerunBanner = await page
        .getByText(/excluded from rankings until you rerun/i)
        .isVisible()
        .catch(() => false);
      note(
        'reload-keeps-ranking',
        !rerunBanner,
        rerunBanner ? 'reloaded run was excluded from rankings' : 'reloaded run is readable and still ranked',
      );
      fs.writeFileSync(`${OUT}/${vp.id}-evidence.json`, JSON.stringify({ rows, pageErrors, runBody }, null, 2));
      await shot(page, `${vp.id}-leaderboard-reloaded`);

      note('pageerrors', pageErrors.length === 0, pageErrors.join(' | ') || 'none');
      fs.writeFileSync(`${OUT}/${vp.id}-evidence.json`, JSON.stringify({ rows, pageErrors, runBody }, null, 2));
      const failedRows = Object.entries(rows).filter(([, row]) => !row.ok);
      expect(failedRows, JSON.stringify(failedRows)).toEqual([]);
    });
  });
}
