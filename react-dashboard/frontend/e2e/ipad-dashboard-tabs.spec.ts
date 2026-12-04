import { expect, test, type Page } from '@playwright/test';

/**
 * Slice D: dashboard tabs and charts on iPad Pro 12.9 (Safari sizes).
 * Chromium touch emulation is not WebKit, so a pass here does not replace a
 * device pass; it pins the DOM and CSS contracts the Slice D items change.
 */

const ORIENTATIONS = [
  { name: 'portrait 1024x1366', viewport: { width: 1024, height: 1366 }, portrait: true },
  { name: 'landscape 1366x1024', viewport: { width: 1366, height: 1024 }, portrait: false },
] as const;

async function dismissTour(page: Page) {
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
}

async function skipTourIfShown(page: Page) {
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
    await skip.click();
  }
}

/** Two models, 24 daily rows each (16 train, 8 test), so the time-series chart has data. */
function comparisonResult() {
  const models = [
    { model_id: 'a | linear', model: 'Tab Linear', wflow_id: 'linear', rmse: 1, mae: 0.8, rsq: 0.9 },
    { model_id: 'b | forest', model: 'Tab Forest', wflow_id: 'forest', rmse: 2, mae: 1.6, rsq: 0.4 },
  ];
  const outputs = models.flatMap((m, mi) =>
    Array.from({ length: 24 }, (_, i) => {
      const actuals = 10 + i + (i % 3);
      const fitted = actuals + (mi === 0 ? 0.5 : -1.5);
      return {
        date: new Date(Date.UTC(2026, 0, 1 + i)).toISOString(),
        actuals,
        fitted,
        forecast: fitted,
        residuals: actuals - fitted,
        model_id: m.model_id,
        model: m.model,
        wflow_id: m.wflow_id,
        split: i < 16 ? 'train' : 'test',
      };
    }),
  );
  return {
    id: 'e2e-tabs',
    name: 'e2e tabs run',
    timestamp: new Date(),
    jobId: 'job-e2e-tabs',
    isImported: false,
    outputs,
    coefficients: [],
    stats: [],
    modelStats: models.map((m) => ({
      model_id: m.model_id,
      model: m.model,
      wflow_id: m.wflow_id,
      test_rmse: m.rmse,
      test_mae: m.mae,
      test_rsq: m.rsq,
    })),
    config: { cvFolds: 0, tuningMethod: 'none', metrics: ['rmse'] },
    filterOptions: {
      workflows: [],
      groups: [],
      models: ['linear', 'forest'],
      modelTypes: [],
      modelGroups: [],
      splits: ['train', 'test'],
      years: [],
      months: [],
    },
  };
}

/** Open `url`, wait for the empty comparison state, and seed the result. */
async function openComparisonWithResult(page: Page, url: string) {
  await dismissTour(page);
  await page.goto(url);
  await skipTourIfShown(page);
  await expect(page.getByRole('heading', { name: 'No run loaded' })).toBeVisible({ timeout: 30_000 });
  await page.evaluate((result) => {
    const seed = (window as unknown as { __seedComparisonResult?: (r: unknown) => void })
      .__seedComparisonResult;
    if (!seed) throw new Error('comparison seed hook is missing');
    seed(result);
  }, comparisonResult());
}

for (const orientation of ORIENTATIONS) {
  test.describe(`dashboard tabs, ${orientation.name}`, () => {
    test.use({
      viewport: orientation.viewport,
      hasTouch: true,
      isMobile: true,
      deviceScaleFactor: 2,
    });

    test('a one-finger vertical swipe that starts on a chart scrolls the page (H-P0-12)', async ({ page }) => {
      await openComparisonWithResult(page, '/dashboard/comparison');
      await page.getByRole('button', { name: 'Select All' }).first().click();

      const plot = page.locator('.js-plotly-plot').first();
      await expect(plot).toBeVisible({ timeout: 30_000 });
      await plot.scrollIntoViewIfNeeded();

      // The page-friendly drag mode is applied on coarse pointers.
      const dragmode = await plot.evaluate(
        (el) => (el as unknown as { _fullLayout?: { dragmode?: unknown } })._fullLayout?.dragmode,
      );
      expect(dragmode).toBe(false);

      // Make sure there is something to scroll, then find the scroll owner.
      const scrollState = await plot.evaluate((el) => {
        const spacer = document.createElement('div');
        spacer.setAttribute('data-e2e-spacer', '1');
        spacer.style.height = '3000px';
        (document.querySelector('main') ?? document.body).appendChild(spacer);
        let node: HTMLElement | null = el as HTMLElement;
        while (node) {
          const overflowY = getComputedStyle(node).overflowY;
          if ((overflowY === 'auto' || overflowY === 'scroll') && node.scrollHeight > node.clientHeight) {
            node.setAttribute('data-e2e-scroller', '1');
            return { kind: 'element', top: node.scrollTop };
          }
          node = node.parentElement;
        }
        return { kind: 'window', top: window.scrollY };
      });

      const box = await plot.boundingBox();
      if (!box) throw new Error('chart has no bounding box');
      const x = box.x + box.width / 2;
      const y = Math.min(box.y + box.height - 20, orientation.viewport.height - 100);

      // One finger down on the chart, drag up 400px in small steps, lift.
      const client = await page.context().newCDPSession(page);
      await client.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x, y }] });
      for (let step = 1; step <= 10; step += 1) {
        await client.send('Input.dispatchTouchEvent', {
          type: 'touchMove',
          touchPoints: [{ x, y: y - step * 40 }],
        });
        await page.waitForTimeout(16);
      }
      await client.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });

      await expect
        .poll(async () =>
          page.evaluate(() => {
            const el = document.querySelector('[data-e2e-scroller="1"]') as HTMLElement | null;
            return el ? el.scrollTop : window.scrollY;
          }),
        )
        .toBeGreaterThan(scrollState.top);
    });

    test('the comparison Focus overlay is portaled to body and closes on Escape (H-P0-11)', async ({ page }) => {
      await openComparisonWithResult(page, '/dashboard/comparison');
      await page.getByRole('button', { name: 'Select All' }).first().click();

      await page.getByRole('button', { name: 'Focus mode' }).first().click();
      const dialog = page.getByTestId('comparison-focus-dialog');
      await expect(dialog).toBeVisible();
      await expect(dialog).toHaveAttribute('role', 'dialog');
      const mountedUnderBody = await dialog.evaluate(
        (el) => el.parentElement?.parentElement === document.body,
      );
      expect(mountedUnderBody).toBe(true);

      await page.keyboard.press('Escape');
      await expect(dialog).toHaveCount(0);
    });

    test('inside the hub, Escape closes Focus first and keeps the station open (H-P0-11)', async ({ page }) => {
      await openComparisonWithResult(page, '/?section=comparison');
      await page.getByRole('button', { name: 'Select All' }).first().click();

      await page.getByRole('button', { name: 'Focus mode' }).first().click();
      const dialog = page.getByTestId('comparison-focus-dialog');
      await expect(dialog).toBeVisible();
      const mountedUnderBody = await dialog.evaluate(
        (el) => el.parentElement?.parentElement === document.body,
      );
      expect(mountedUnderBody).toBe(true);

      await page.keyboard.press('Escape');
      await expect(dialog).toHaveCount(0);
      // The hub focus view survived: its Back to hub control is still present.
      await expect(page.getByRole('button', { name: 'Back to hub' })).toBeVisible();
    });

    test('rank cards toggle model selection in portrait (H-P0-13)', async ({ page }) => {
      test.skip(!orientation.portrait, 'rank cards replace the table in portrait only');
      await openComparisonWithResult(page, '/dashboard/comparison');

      const cards = page.getByRole('list', { name: 'Model ranks' });
      await expect(cards).toBeVisible({ timeout: 15_000 });
      const card = cards.getByRole('button', { name: /Tab Linear/ }).first();
      await expect(card).toHaveAttribute('aria-pressed', 'false');
      await card.tap();
      await expect(card).toHaveAttribute('aria-pressed', 'true');
      await card.tap();
      await expect(card).toHaveAttribute('aria-pressed', 'false');

      // The metrics the table shows are still reachable inside two taps.
      await cards.getByText('All metrics').first().tap();
      await expect(cards.getByText('Test SMAPE').first()).toBeVisible();
    });

    test('the What-If slider thumb hit box is at least 44px (H-P0-15)', async ({ page }) => {
      const jobId = 'job-tabs-whatif';
      await page.addInitScript((id) => {
        localStorage.setItem(
          'onboarding-storage',
          JSON.stringify({ state: { hasSeenWizard: true, completedMilestones: [], dismissedTooltips: [] }, version: 0 }),
        );
        localStorage.setItem(
          'workflow-storage',
          JSON.stringify({
            state: {
              workflowHistory: [
                {
                  id,
                  name: 'Tabs fixture',
                  timestamp: '2026-10-17T12:00:00.000Z',
                  status: 'completed',
                  duration: 1,
                  numWorkflows: 1,
                  numModels: 1,
                  recipes: [],
                  models: ['linear_reg'],
                  tuningMethod: 'none',
                },
              ],
            },
            version: 0,
          }),
        );
      }, jobId);

      const json = (body: unknown) => ({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(body),
      });
      await page.route(`**/api/results/${jobId}/outputs**`, (route) =>
        route.fulfill(
          json({
            data: [
              { wflow_id: 'wf_linear', model: 'linear_reg', model_id: 'wf_linear', split: 'train', actual: 2, '.pred': 2 },
            ],
          }),
        ),
      );
      await page.route(`**/api/results/${jobId}/coefficients**`, (route) => route.fulfill(json([])));
      await page.route(`**/api/results/${jobId}/stats**`, (route) =>
        route.fulfill(
          json([
            { wflow_id: 'wf_linear', model: 'linear_reg', model_id: 'wf_linear', split: 'test', metric: 'rmse', value: 1.0, group: 'all' },
          ]),
        ),
      );
      await page.route(`**/api/results/${jobId}/selected-features**`, (route) =>
        route.fulfill(json({ selected_features: {} })),
      );
      await page.route(`**/api/whatif/features/${jobId}**`, (route) =>
        route.fulfill(
          json({
            features: [
              { name: 'x', type: 'numeric', available: true, min: 0, max: 5, mean: 1, percentiles: { p25: 1, p50: 1, p75: 3 } },
            ],
            outcome: 'y',
            date_column: null,
            model_id: 'wf_linear',
          }),
        ),
      );
      await page.route('**/api/whatif/predict', (route) =>
        route.fulfill(
          json({
            prediction: 2,
            prediction_lower: null,
            prediction_upper: null,
            baseline_prediction: 2,
            delta: 0,
            baseline_error: null,
            features_used: { x: 1 },
            model_id: 'wf_linear',
          }),
        ),
      );

      await page.goto('/dashboard/whatif');
      await skipTourIfShown(page);
      const slider = page.getByRole('slider', { name: 'x' });
      await expect(slider).toBeVisible({ timeout: 30_000 });
      const box = await slider.boundingBox();
      expect(box?.height ?? 0).toBeGreaterThanOrEqual(44);

      // The visible track is painted on the runnable-track (a 6px bar), not on the 44px input.
      const inputBackground = await slider.evaluate((el) => getComputedStyle(el).backgroundImage);
      expect(inputBackground).toBe('none');
    });

    test('removing a report tile shows Undo and Undo restores it (H-P0-16)', async ({ page }) => {
      await dismissTour(page);
      await page.goto('/dashboard/reports');
      await skipTourIfShown(page);

      await page.getByRole('button', { name: 'Add Tile' }).click();
      await page.getByRole('button', { name: 'Text Note' }).click();

      const removeButtons = page.getByRole('button', { name: 'Remove tile' });
      await expect(removeButtons.first()).toBeVisible({ timeout: 15_000 });
      const before = await removeButtons.count();

      // The remove target is a 44px hit area and sits apart from the Edit/Resize targets.
      // (Polled: the tile scales in from 0.95, so the box settles after the entry animation.)
      await expect
        .poll(async () => (await removeButtons.first().boundingBox())?.height ?? 0)
        .toBeGreaterThanOrEqual(44);
      await expect
        .poll(async () => (await removeButtons.first().boundingBox())?.width ?? 0)
        .toBeGreaterThanOrEqual(44);

      await removeButtons.first().tap();
      const undo = page.getByRole('button', { name: 'Undo' });
      await expect(undo).toBeVisible();
      await expect(removeButtons).toHaveCount(before - 1);

      await undo.tap();
      await expect(removeButtons).toHaveCount(before);
    });
  });
}
