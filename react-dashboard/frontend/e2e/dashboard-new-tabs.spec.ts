import { expect, test, type Page } from '@playwright/test';
import {
  FOREST,
  FORMULA,
  LINEAR,
  PREDICTORS,
  openDashboard,
  refineryCsv,
  runJob,
  uploadCsv,
} from './acceptance-evo-notes-2026-11/compare/compareRun';

/**
 * The four dashboard tabs added beside Model Details and Model Comparison:
 * Backtest, Explain, Optimise and Experiments.
 *
 * One real run through the real backend: `_md/__data/refinery_margins.csv`,
 * Algeria, a linear_reg and a rand_forest. Each tab is then opened by its own
 * URL in the Classic shell (`/dashboard/<id>`) and in the Spatial Hub
 * (`/?section=<id>`), at a desktop and a phone width, and must show its real
 * content and not scroll the page sideways. Nothing is stubbed.
 */

const WIDTHS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'phone', width: 390, height: 844 },
] as const;

const SHELLS = [
  { name: 'Classic', url: (id: string) => `/dashboard/${id}` },
  { name: 'Spatial Hub', url: (id: string) => `/?section=${id}` },
] as const;

const TABS = ['backtest', 'explain', 'optimise', 'experiments'] as const;

/** `model_id` of the run's linear model (one recipe named "base", formula 1). */
const LINEAR_ID = 'formula_1_linear_reg';

/** Pixels the page scrolls sideways (0 when it fits the viewport). */
async function pageOverflow(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
}

async function expectNoSidewaysScroll(page: Page, where: string) {
  expect(await pageOverflow(page), `${where}: sideways page scroll`).toBeLessThanOrEqual(1);
}

test.describe('Backtest, Explain, Optimise and Experiments tabs', () => {
  let jobId = '';
  let fileId = '';
  let shapInstalled = true;

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    fileId = await uploadCsv(request, 'refinery_algeria_tabs.csv', refineryCsv(['Algeria'], true));
    jobId = await runJob(request, {
      fileId,
      roles: { target: 'refinery_kbd', date: 'date', predictors: PREDICTORS },
      formula: FORMULA,
      fitMode: 'standard',
      models: [LINEAR, FOREST],
      generateShap: true,
    });
    // SHAP was requested. Whether the charts can be drawn depends on the server
    // having the shap package; the tab must say so when it does not.
    const probe = await request.post('/api/interpret/shap/observations', {
      data: { workflow_id: jobId, model_id: LINEAR_ID },
    });
    if (!probe.ok()) {
      const detail = String((await probe.json()).detail ?? '');
      expect(detail, `SHAP probe: ${probe.status()} ${detail}`).toMatch(/shap package is not installed/i);
      shapInstalled = false;
    }
  });

  const dataConfig = () => ({ selectedFileId: fileId, dateColumn: 'date', groupColumn: null });

  async function checkBacktest(page: Page, where: string) {
    await expect(page.getByText('Vintage Backtesting', { exact: true })).toBeVisible({ timeout: 60_000 });
    const run = page.getByRole('button', { name: /Run Backtest/ });
    // This dataset has no as-of column, so the run is blocked and says why.
    await expect(run).toBeDisabled();
    await expect(page.locator('#backtest-blocker')).toContainText('This dataset has no as-of column');
    await expect(page.getByText('N Vintages (1-20)', { exact: true })).toBeVisible();
    await expectNoSidewaysScroll(page, `${where} backtest`);
  }

  async function checkExplain(page: Page, where: string) {
    const tab = page.getByTestId('explain-tab');
    await expect(tab).toBeVisible({ timeout: 60_000 });
    const picker = tab.getByLabel('Selected Model');
    const options = await picker.locator('option').allTextContents();
    expect(options).toHaveLength(2);
    expect(options.some((o) => o.includes('linear_reg'))).toBeTruthy();
    expect(options.some((o) => o.includes('rand_forest'))).toBeTruthy();

    const views = tab.getByRole('group', { name: 'Explanation views' });
    await expect(views.getByRole('button')).toHaveText(['SHAP', 'Relationships', 'Story']);
    await expect(views.getByRole('button', { name: 'SHAP', exact: true })).toHaveAttribute('aria-current', 'true');
    if (shapInstalled) {
      // A real SHAP chart for the selected model.
      await expect(tab.getByText('SHAP Feature Importance', { exact: true })).toBeVisible({ timeout: 60_000 });
      await expect(tab.locator('.js-plotly-plot').first()).toBeVisible({ timeout: 120_000 });
    } else {
      // No shap package on this server: one message for the whole view, with
      // the way to the other views, and no chart or SHAP control.
      const empty = tab.getByTestId('shap-empty-state');
      await expect(empty).toContainText('SHAP is not available on this server', { timeout: 60_000 });
      await expect(empty.getByRole('button', { name: 'Open Relationships' })).toBeVisible();
      await expect(tab.getByText('SHAP Feature Importance', { exact: true })).toHaveCount(0);
      await expect(tab.getByText('Observation (by date)', { exact: true })).toHaveCount(0);
      await expect(tab.locator('.js-plotly-plot')).toHaveCount(0);
    }
    await expectNoSidewaysScroll(page, `${where} explain SHAP`);

    // Relationships: a partial-dependence curve computed by the backend for the linear model.
    const linear = options.find((o) => o.includes('linear_reg'))!;
    await picker.selectOption({ label: linear });
    await views.getByRole('button', { name: 'Relationships', exact: true }).click();
    await expect(tab.getByText('Select a feature and plot type, then click Generate.')).toBeVisible();
    const generate = tab.getByRole('button', { name: 'Generate', exact: true });
    await generate.focus();
    await expect(generate).toBeFocused();
    await page.keyboard.press('Enter');
    const chart = tab.locator('.js-plotly-plot').last();
    await expect(chart).toBeVisible({ timeout: 90_000 });
    const points = await chart.evaluate(
      (gd) => ((gd as HTMLElement & { data?: Array<{ y?: unknown[] }> }).data?.[0]?.y ?? []).length,
    );
    expect(points, `${where}: points on the PDP curve`).toBeGreaterThan(1);
    await expectNoSidewaysScroll(page, `${where} explain Relationships`);

    // Story: the panel that used to be a Model Details view.
    await views.getByRole('button', { name: 'Story', exact: true }).click();
    await expect(tab.getByText('No story generated yet')).toBeVisible({ timeout: 30_000 });
    // The story is written for one model, so the picker stays on this view.
    await expect(tab.getByLabel('Selected Model')).toBeVisible();
    await expectNoSidewaysScroll(page, `${where} explain Story`);
  }

  async function checkOptimise(page: Page, where: string) {
    const tab = page.getByTestId('optimise-tab');
    await expect(tab).toBeVisible({ timeout: 60_000 });
    const picker = tab.getByLabel('Select model to optimise');
    await expect(picker.locator('option')).toHaveCount(2);
    const linear = (await picker.locator('option').allTextContents()).find((o) => o.includes('linear_reg'))!;
    await picker.selectOption({ label: linear });

    const panel = tab.getByTestId('optimise-panel');
    await expect(panel).toBeVisible();
    await expect(panel.getByLabel('Select optimisation objective')).toBeVisible();
    for (const predictor of PREDICTORS) {
      // Nothing is ticked to start with: the analyst says which inputs can change.
      const include = panel.getByLabel(`Include ${predictor}`, { exact: true });
      await expect(include).not.toBeChecked({ timeout: 30_000 });
      await include.check();
      await expect(panel.getByLabel(`${predictor} low`, { exact: true })).not.toHaveValue('');
      await expect(panel.getByLabel(`${predictor} high`, { exact: true })).not.toHaveValue('');
    }
    await expectNoSidewaysScroll(page, `${where} optimise`);

    // A real search on the fitted linear model: the best row is returned and the
    // prediction is no worse than the baseline it started from.
    const run = panel.getByTestId('optimise-run');
    await run.focus();
    await expect(run).toBeFocused();
    await page.keyboard.press('Enter');
    const result = panel.getByTestId('optimise-result');
    await expect(result).toBeVisible({ timeout: 120_000 });
    for (const predictor of PREDICTORS) {
      await expect(panel.getByTestId(`optimise-best-${predictor}`)).toHaveText(/^-?[\d,]+\.\d{3}$/);
    }
    const text = await result.innerText();
    const improvement = Number((text.match(/improvement\s+(-?[\d,.]+)/)?.[1] ?? 'NaN').replace(/,/g, ''));
    expect(Number.isFinite(improvement), text).toBeTruthy();
    expect(improvement).toBeGreaterThanOrEqual(0);
    await expectNoSidewaysScroll(page, `${where} optimise result`);
  }

  /** The run's row in the Experiments table, checked against the list route. */
  async function checkExperiments(page: Page, where: string) {
    const tab = page.getByTestId('experiments-tab');
    await expect(tab).toBeVisible({ timeout: 180_000 });
    const row = tab.locator(`[data-testid="experiments-row"][data-job-id="${jobId}"]`);
    await expect(row).toBeVisible();

    const api = await page.request.get('/api/experiments/runs?limit=25&offset=0');
    expect(api.ok(), await api.text()).toBeTruthy();
    const listed = (await api.json()) as {
      total: number;
      runs: Array<{ job_id: string; primary_value: number; primary_metric: string; models: string[]; status: string }>;
    };
    const mine = listed.runs.find((r) => r.job_id === jobId)!;
    expect(mine, 'the run is on the first page of the list route').toBeTruthy();
    expect(mine.models).toEqual(['linear_reg', 'rand_forest']);
    expect(mine.primary_metric).toBe('rmse');
    expect(mine.status).toBe('completed');

    await expect(row).toContainText('refinery_algeria_tabs.csv');
    await expect(row).toContainText('linear_reg, rand_forest');
    await expect(row).toContainText('Completed');
    const shown = Number((await row.getByTestId('experiments-metric-value').innerText()).replace(/,/g, ''));
    expect(Math.abs(shown - mine.primary_value)).toBeLessThanOrEqual(Math.max(0.01, Math.abs(mine.primary_value) * 1e-3));
    await expect(tab.getByTestId('experiments-count')).toContainText(`of ${listed.total} stored, newest first`);
    await expectNoSidewaysScroll(page, `${where} experiments`);
    return row;
  }

  for (const shell of SHELLS) {
    for (const viewport of WIDTHS) {
      test(`${shell.name}: each tab shows real content (${viewport.name})`, async ({ page }) => {
        test.setTimeout(600_000);
        const where = `${shell.name} ${viewport.width}px`;
        await page.setViewportSize({ width: viewport.width, height: viewport.height });

        await openDashboard(page, jobId, shell.url('backtest'), { dataConfig: dataConfig() });
        await checkBacktest(page, where);

        await page.goto(shell.url('explain'));
        await checkExplain(page, where);

        await page.goto(shell.url('optimise'));
        await checkOptimise(page, where);

        await page.goto(shell.url('experiments'));
        const row = await checkExperiments(page, where);

        // Reopen with the keyboard: the run becomes the open one and Model Comparison shows it.
        const reopen = row.getByRole('button', { name: /^Reopen run of/ });
        await reopen.focus();
        await expect(reopen).toBeFocused();
        await page.keyboard.press('Enter');
        await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
        if (shell.name === 'Classic') await expect(page).toHaveURL(/\/dashboard\/comparison$/);
        else await expect(page).toHaveURL(/[?&]section=comparison/);
      });
    }
  }

  test('Classic: a run reopened from Experiments fills a dashboard that had none', async ({ page }) => {
    test.setTimeout(400_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    // No history entry: the dashboard starts with no run loaded.
    await page.addInitScript(() => {
      if (sessionStorage.getItem('__tabs_seeded')) return;
      sessionStorage.setItem('__tabs_seeded', '1');
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
      localStorage.setItem('workflow-storage', JSON.stringify({ state: { workflowHistory: [] }, version: 0 }));
      localStorage.removeItem('results-storage');
    });

    // With no run, each tab that needs one says what to do.
    await page.goto('/dashboard/backtest');
    await expect(page.getByRole('heading', { name: 'No run loaded' })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByRole('button', { name: 'Open a past run in Experiments' })).toBeVisible();
    await page.goto('/dashboard/explain');
    await expect(page.getByRole('heading', { name: 'No run loaded' })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByRole('button', { name: 'Go to Build & Execute' })).toBeVisible();
    await page.goto('/dashboard/optimise');
    await expect(page.getByRole('heading', { name: 'No run loaded' })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByText(/This tab offers optimisation on a fitted model/)).toBeVisible();

    // Experiments works without one: it lists the stored runs.
    await page.goto('/dashboard/experiments');
    const row = page.locator(`[data-testid="experiments-row"][data-job-id="${jobId}"]`);
    await expect(row).toBeVisible({ timeout: 180_000 });
    await expect(row).not.toHaveAttribute('aria-current', 'true');
    const fetched: string[] = [];
    page.on('request', (request) => {
      const url = new URL(request.url());
      if (url.pathname.startsWith(`/api/results/${jobId}/`)) fetched.push(url.pathname.split('/').pop()!);
    });
    await row.getByRole('button', { name: /^Reopen run of/ }).click();
    await expect(page).toHaveURL(/\/dashboard\/comparison$/, { timeout: 90_000 });
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 90_000 });
    // The same result requests a just-finished run makes.
    for (const part of ['outputs', 'coefficients', 'stats']) expect(fetched).toContain(part);

    // The reopened run now drives the other tabs.
    await page.locator('[data-nav-id="optimise"]').click();
    await expect(page.getByTestId('optimise-panel')).toBeVisible({ timeout: 60_000 });
    await page.locator('[data-nav-id="experiments"]').click();
    await expect(row).toHaveAttribute('aria-current', 'true', { timeout: 60_000 });
  });

  test('Classic: sidebar entries, URLs that survive reload and back/forward, and old links', async ({ page }) => {
    test.setTimeout(300_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await openDashboard(page, jobId, '/dashboard/comparison', { dataConfig: dataConfig() });
    await expect(page.getByText('Summary Statistics', { exact: true })).toBeVisible({ timeout: 60_000 });

    // The promoted panels are gone from their old homes.
    await expect(page.getByRole('main').getByRole('button', { name: 'Backtest', exact: true })).toHaveCount(0);
    await expect(page.getByRole('main').getByRole('button', { name: 'Stacking', exact: true })).toBeVisible();

    const nav = page.getByRole('navigation', { name: 'Primary' });
    const labels = { backtest: 'Backtest', explain: 'Explain', optimise: 'Optimise', experiments: 'Experiments' };
    for (const id of TABS) {
      const item = nav.locator(`[data-nav-id="${id}"]`);
      await expect(item).toHaveAccessibleName(labels[id]);
      await item.focus();
      await expect(item).toBeFocused();
      await page.keyboard.press('Enter');
      // Explain adds its selected model and view to its own address, no other tab does.
      await expect(page).toHaveURL(new RegExp(`/dashboard/${id}${id === 'explain' ? '(\\?model=.*)?' : ''}$`));
      await expect(item).toHaveAttribute('aria-current', 'page');
      await expect(page.locator('#page-title')).toHaveText(labels[id]);
    }

    // Back and forward walk the tabs; a reload stays on the tab.
    await page.goBack();
    await expect(page).toHaveURL(/\/dashboard\/optimise$/);
    await expect(page.getByTestId('optimise-tab')).toBeVisible({ timeout: 60_000 });
    await page.goBack();
    await expect(page).toHaveURL(/\/dashboard\/explain(\?model=.*)?$/);
    await expect(page.getByTestId('explain-tab')).toBeVisible({ timeout: 60_000 });
    await page.goForward();
    await expect(page).toHaveURL(/\/dashboard\/optimise$/);
    await page.reload();
    await expect(page).toHaveURL(/\/dashboard\/optimise$/);
    await expect(page.getByTestId('optimise-tab')).toBeVisible({ timeout: 60_000 });

    // Model Details and What-If no longer carry the moved views.
    await nav.locator('[data-nav-id="details"]').click();
    await expect(page.getByRole('group', { name: 'Attribution views' })).toBeVisible({ timeout: 60_000 });
    for (const name of ['SHAP', 'Relationships', 'Story']) {
      await expect(page.getByRole('main').getByRole('button', { name, exact: true })).toHaveCount(0);
    }
    await nav.locator('[data-nav-id="whatif"]').click();
    await expect(page.getByText('What-If Analysis', { exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByTestId('optimise-panel')).toHaveCount(0);
    await expect(page.getByRole('main').getByRole('button', { name: 'Optimise', exact: true })).toHaveCount(0);

    // Links that named a panel under its old home land on the new tab.
    // Without the shap package the SHAP view is one message, not a chart card.
    const shapText = shapInstalled ? 'SHAP Feature Importance' : 'SHAP is not available on this server';
    const oldLinks: Array<[string, string, string]> = [
      ['/dashboard/comparison/backtest', 'backtest', 'Vintage Backtesting'],
      ['/dashboard/details/shap', 'explain', shapText],
      ['/dashboard/details/story', 'explain', shapText],
      ['/dashboard/whatif/optimise', 'optimise', 'Run optimisation'],
    ];
    for (const [link, id, text] of oldLinks) {
      await page.goto(link);
      await expect(page).toHaveURL(new RegExp(`/dashboard/${id}$`), { timeout: 30_000 });
      await expect(page.getByText(text, { exact: true }).first()).toBeVisible({ timeout: 60_000 });
    }
  });

  test('Classic phone drawer and Spatial Hub overview list the four tabs', async ({ page }) => {
    test.setTimeout(300_000);
    await page.setViewportSize({ width: 390, height: 844 });
    await openDashboard(page, jobId, '/dashboard/comparison', { dataConfig: dataConfig() });
    await page.getByRole('button', { name: 'Open navigation menu' }).click();
    const drawer = page.getByRole('dialog', { name: 'Navigation' });
    for (const id of TABS) await expect(drawer.locator(`[data-nav-id="${id}"]`)).toBeVisible();
    await drawer.locator('[data-nav-id="experiments"]').click();
    await expect(page).toHaveURL(/\/dashboard\/experiments$/);
    await expect(page.getByTestId('experiments-tab')).toBeVisible({ timeout: 180_000 });

    // Spatial Hub: each tab is a station card on the overview, and opens from it.
    await page.setViewportSize({ width: 1440, height: 900 });
    for (const [id, label] of [
      ['backtest', 'Backtest'],
      ['explain', 'Explain'],
      ['optimise', 'Optimise'],
      ['experiments', 'Experiments'],
    ] as const) {
      await page.goto('/');
      const card = page.getByRole('button', { name: new RegExp(`${label}.*Open`, 's') }).first();
      await expect(card).toBeVisible({ timeout: 60_000 });
      await card.focus();
      await expect(card).toBeFocused();
      await page.keyboard.press('Enter');
      await expect(page).toHaveURL(new RegExp(`[?&]section=${id}`));
      // Back returns to the overview, forward to the station.
      await page.goBack();
      await expect(page).not.toHaveURL(/section=/);
      await page.goForward();
      await expect(page).toHaveURL(new RegExp(`[?&]section=${id}`));
    }
    // An old hub link opens the station that now carries the view.
    await page.goto('/?section=shap');
    await expect(page).toHaveURL(/[?&]section=explain/, { timeout: 30_000 });
    await expect(page.getByTestId('explain-tab')).toBeVisible({ timeout: 60_000 });
    await page.reload();
    await expect(page.getByTestId('explain-tab')).toBeVisible({ timeout: 60_000 });
  });
});
