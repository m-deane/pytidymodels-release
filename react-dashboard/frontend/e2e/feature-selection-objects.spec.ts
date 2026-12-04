import { test, expect, type Page } from '@playwright/test';

/**
 * Feature Selection page on the real backend, nothing stubbed: a bundled
 * example chosen from the dataset picker, a parameter set on one method, a
 * step that takes an estimator and a step that wraps other steps, then the
 * results and a per-method score chart. The page must not scroll sideways at
 * 1440px or at 390px.
 */
const VIF = 'step_vif';
const PERMUTATION = 'step_select_permutation';
const TWO_STAGE = 'step_select_two_stage';

/** Mark the first-visit wizard as seen before the app loads (as gotoStudioData does). */
async function openPage(page: Page) {
  await page.addInitScript(() => {
    try {
      const key = 'onboarding-storage';
      const existing = localStorage.getItem(key);
      const parsed = existing ? JSON.parse(existing) : { state: {}, version: 0 };
      parsed.state = { ...(parsed.state || {}), hasSeenWizard: true, showWizard: false };
      localStorage.setItem(key, JSON.stringify(parsed));
    } catch {
      /* ignore */
    }
  });
  await page.goto('/feature-selection');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) await skip.click();
  await expect(page.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeVisible({
    timeout: 90_000,
  });
}

async function dismissTour(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_000 }).catch(() => false)) await skip.click();
}

/** Pixels the page can scroll sideways; 0 when nothing overflows the viewport. */
async function horizontalOverflow(page: Page): Promise<number> {
  return page.evaluate(() => {
    const root = document.documentElement;
    return Math.max(root.scrollWidth, document.body.scrollWidth) - root.clientWidth;
  });
}

async function pickMethod(page: Page, step: string) {
  await page.getByLabel('Search methods').fill(step);
  const checkbox = page.getByLabel(`Select ${step}`, { exact: true });
  await expect(checkbox).toBeEnabled({ timeout: 30_000 });
  return checkbox;
}

test.describe('E2E-FEATURE-SELECTION-OBJECTS', () => {
  test('example dataset, a parameter, an estimator step and a nested step, results and a score chart', async ({
    page,
  }) => {
    test.setTimeout(480_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await openPage(page);

    // Dataset: a bundled example from the picker; its declared roles prefill the page.
    const picker = page.getByTestId('fs-source-select');
    await expect(picker.locator('optgroup[label="Example datasets"] option[value="example:preem.csv"]')).toHaveCount(
      1,
      { timeout: 60_000 },
    );
    await picker.selectOption('example:preem.csv');
    const outcome = page.getByTestId('fs-outcome-select');
    await expect(outcome).toHaveValue('target', { timeout: 60_000 });
    await expect(page.locator('#fs-date')).toHaveValue('date');
    await expect(page.getByText('Active:')).toContainText('preem.csv');
    await dismissTour(page);

    // A parameter set on an unselected method selects it and is marked.
    const vif = await pickMethod(page, VIF);
    await expect(vif).not.toBeChecked();
    await page.getByRole('button', { name: `Parameters of ${VIF}`, exact: true }).click();
    const threshold = page.getByLabel(`${VIF} threshold`);
    await expect(threshold).toHaveValue('10');
    await threshold.fill('5');
    await expect(vif).toBeChecked();
    await expect(page.getByTestId('fs-param-threshold').getByTestId('fs-param-overridden')).toBeVisible();
    // An enumerated string is a select.
    await expect(page.getByLabel(`${VIF} method`)).toHaveJSProperty('tagName', 'SELECT');

    // A step that takes an estimator: selected from its name, estimator chosen from the allowlist.
    const permutation = await pickMethod(page, PERMUTATION);
    await page.getByTestId(`fs-method-label-${PERMUTATION}`).locator('code').click();
    await expect(permutation).toBeChecked();
    await page.getByRole('button', { name: `Parameters of ${PERMUTATION}`, exact: true }).click();
    const model = page.getByLabel(`${PERMUTATION} model`, { exact: true });
    await expect(model).toHaveValue('random_forest');
    await model.selectOption('ridge');
    await page.getByLabel(`${PERMUTATION} n_repeats`).fill('3');

    // A step that wraps other steps, with its default nested steps.
    const twoStage = await pickMethod(page, TWO_STAGE);
    await twoStage.check();
    await page.getByRole('button', { name: `Parameters of ${TWO_STAGE}`, exact: true }).click();
    await expect(page.getByLabel(`${TWO_STAGE} first`, { exact: true })).toHaveValue('step_vif');
    await expect(page.getByLabel(`${TWO_STAGE} second`, { exact: true })).toHaveValue('step_select_lasso');

    // Run, and read the request that was sent.
    const run = page.getByTestId('fs-run');
    await expect(run).toHaveText(/^Run 3 methods$/);
    await expect(run).toBeEnabled();
    const [request] = await Promise.all([
      page.waitForRequest((r) => r.url().endsWith('/feature-selection/run') && r.method() === 'POST'),
      run.click(),
    ]);
    const body = request.postDataJSON() as { outcome: string; methods: Array<{ step: string; params: Record<string, unknown> }> };
    expect(body.outcome).toBe('target');
    expect(body.methods).toEqual([
      { step: VIF, params: { threshold: 5 } },
      { step: PERMUTATION, params: { model: { estimator: 'ridge', params: {} }, n_repeats: 3 } },
      { step: TWO_STAGE, params: {} },
    ]);

    // Results: all three ran.
    const results = page.getByTestId('fs-results-table');
    for (const step of [VIF, PERMUTATION, TWO_STAGE]) {
      const row = results.getByRole('row').filter({ hasText: step });
      await expect(row).toBeVisible({ timeout: 300_000 });
      await expect(row).toContainText(/ok/i);
    }

    // A score chart for the estimator step, with real bars.
    const permutationRow = results.getByRole('row').filter({ hasText: PERMUTATION });
    await permutationRow.getByRole('button', { name: 'Show' }).click();
    const chart = page.getByTestId('fs-score-chart');
    await expect(chart).toBeVisible({ timeout: 60_000 });
    await expect(chart.locator('.js-plotly-plot .barlayer .point').first()).toBeVisible({ timeout: 60_000 });
    const bars = await chart.locator('.js-plotly-plot .barlayer .point').count();
    expect(bars).toBeGreaterThanOrEqual(2);
    await expect(page.getByTestId('fs-score-chart-key')).toContainText('hatched bars are dropped');
    // The word beside each bar: kept for the kept columns, dropped for the rest.
    const words = await chart.locator('.js-plotly-plot .annotation-text').allTextContents();
    expect(words.length).toBe(bars);
    expect(new Set(words)).toEqual(new Set(['kept', 'dropped']));
    await expect(page.getByText(/^Score: score/)).toBeVisible();

    // The nested step publishes no score of its own and says so.
    const twoStageRow = results.getByRole('row').filter({ hasText: TWO_STAGE });
    await twoStageRow.getByRole('button', { name: 'Show' }).click();
    await expect(page.getByTestId('fs-no-scores')).toContainText('publishes no per-column score');
    await expect(page.getByTestId('fs-score-chart')).toHaveCount(0);
    await permutationRow.getByRole('button', { name: 'Show' }).click();
    await expect(chart).toBeVisible();

    // No horizontal page scroll at 1440 or at 390, and the chart fits its container.
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(0);
    await page.setViewportSize({ width: 390, height: 844 });
    await expect(chart).toBeVisible();
    await expect
      .poll(async () => (await chart.boundingBox())?.width ?? 9999, { timeout: 30_000 })
      .toBeLessThanOrEqual(390);
    await expect(chart.locator('.js-plotly-plot .barlayer .point').first()).toBeVisible();
    expect(await horizontalOverflow(page)).toBeLessThanOrEqual(0);
    const plotBox = await chart.locator('.js-plotly-plot').boundingBox();
    expect(plotBox).not.toBeNull();
    expect(plotBox!.x).toBeGreaterThanOrEqual(0);
    expect(plotBox!.x + plotBox!.width).toBeLessThanOrEqual(390 + 1);
    expect(plotBox!.height).toBeGreaterThanOrEqual(160);
  });
});
