import { test, expect } from '@playwright/test';

/**
 * The Compare profiler plots the arrays returned by POST /api/whatif/profiler.
 * This seeds a two-model result and stubs that endpoint so the page can be
 * checked without a multi-minute workflow run.
 */
test.describe('compare profiler', () => {
  test('shows one curve per selected model from the profiler response', async ({ page }) => {
    const curves = [
      { model_id: 'linear', values: [0, 0.5, 1], predictions: [1, 2, 3], error: null },
      { model_id: 'forest', values: [0, 0.5, 1], predictions: [4, 4, 4], error: null },
    ];

    await page.route('**/api/whatif/features/**', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          features: [{ name: 'x1', type: 'numeric', min: 0, max: 1, mean: 0.5, available: true }],
          outcome: 'y',
          date_column: null,
          model_id: 'linear',
          available_groups: [],
        }),
      });
    });
    await page.route('**/api/whatif/profiler', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ feature: 'x1', curves }),
      });
    });

    await page.addInitScript(() => {
      localStorage.setItem(
        'onboarding-storage',
        JSON.stringify({ state: { hasSeenWizard: true, showWizard: false }, version: 0 }),
      );
    });
    await page.goto('/dashboard/comparison');
    await expect(page.getByRole('heading', { name: 'No run loaded' })).toBeVisible({ timeout: 30_000 });

    await page.evaluate(() => {
      const seed = (window as unknown as { __seedComparisonResult?: (result: unknown) => void })
        .__seedComparisonResult;
      if (!seed) throw new Error('comparison seed hook is missing');
      seed({
        id: 'e2e-compare',
        name: 'e2e',
        timestamp: new Date(),
        jobId: 'job-e2e',
        isImported: false,
        outputs: [],
        coefficients: [],
        stats: [],
        modelStats: [
          {
            model_id: 'a | linear',
            model: 'Profiler Linear',
            wflow_id: 'linear',
            test_rmse: 1,
            test_rsq: 0.9,
          },
          {
            model_id: 'b | forest',
            model: 'Profiler Forest',
            wflow_id: 'forest',
            test_rmse: 2,
            test_rsq: 0.4,
          },
        ],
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
      });
    });

    await page.getByRole('button', { name: 'Select All' }).first().click();

    await expect(page.getByTestId('prediction-profiler')).toBeVisible({ timeout: 15_000 });
    const readings = page.getByTestId('profiler-reading');
    await expect(readings).toHaveCount(2);
    await expect(readings.nth(0)).toHaveAttribute('data-prediction', '2');
    await expect(readings.nth(1)).toHaveAttribute('data-prediction', '4');
    await expect(page.getByTestId('profiler-x')).toHaveText('0.5');
  });
});