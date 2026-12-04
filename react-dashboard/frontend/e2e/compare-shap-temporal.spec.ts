import { test, expect } from '@playwright/test';

/**
 * SHAP over time plots mean |SHAP| from POST /api/results/shap-temporal.
 * A raw-path engine shows the explanatory message and the resample link.
 */
test.describe('compare shap over time', () => {
  test('shows mean absolute SHAP and the raw-path fallback', async ({ page }) => {
    const points = [
      { model_id: 'linear', feature: 'price', period: '2020-01', mean_abs_shap: 1.25, n: 4 },
      { model_id: 'linear', feature: 'promo', period: '2020-01', mean_abs_shap: 0.4, n: 4 },
    ];

    await page.route('**/api/whatif/features/**', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          features: [{ name: 'price', type: 'numeric', min: 1, max: 2, mean: 1.5, available: true }],
          outcome: 'sales',
          date_column: 'date',
          model_id: 'linear',
          available_groups: [],
        }),
      });
    });
    await page.route('**/api/whatif/profiler', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ feature: 'price', curves: [] }),
      });
    });
    await page.route('**/api/results/shap-temporal', async (route) => {
      const body = route.request().postDataJSON() as { model_ids: string[] };
      if (body.model_ids.includes('arima')) {
        await route.fulfill({
          status: 422,
          contentType: 'application/json',
          body: JSON.stringify({
            detail:
              'SHAP is not available for raw-path time-series engines such as arima_reg. Use resample importance instead.',
          }),
        });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          split: 'train',
          period: 'month',
          n_rows: 4,
          n_available: 4,
          sampled: false,
          features: ['price', 'promo'],
          points,
        }),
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
      const row = {
        date: '2020-01-01',
        actuals: 1,
        fitted: 1,
        residuals: 0,
        model_id: 'a | linear',
        model: 'Linear price',
        wflow_id: 'linear',
        split: 'train',
      };
      seed({
        id: 'e2e-shap',
        name: 'e2e',
        timestamp: new Date(),
        jobId: 'job-e2e',
        isImported: false,
        outputs: [row],
        coefficients: [],
        stats: [],
        modelStats: [
          {
            model_id: 'a | linear',
            model: 'Linear price',
            wflow_id: 'linear',
            test_rmse: 1,
            test_rsq: 0.9,
          },
        ],
        config: { cvFolds: 0, tuningMethod: 'none', metrics: ['rmse'] },
        filterOptions: {
          workflows: [],
          groups: [],
          models: ['linear'],
          modelTypes: [],
          modelGroups: [],
          splits: ['train', 'test'],
          years: [],
          months: [],
        },
      });
    });

    await page.getByRole('button', { name: 'Select All' }).first().click();
    await page.getByRole('button', { name: 'SHAP over time' }).click();

    const panel = page.getByTestId('shap-temporal-panel');
    await expect(panel).toBeVisible({ timeout: 15_000 });
    await expect(panel).toHaveAttribute('data-split', 'train');
    await expect(panel).toHaveAttribute('data-n-rows', '4');
    await expect(panel).toHaveAttribute('data-points', JSON.stringify(points));

    await page.evaluate(() => {
      const seed = (window as unknown as { __seedComparisonResult?: (result: unknown) => void })
        .__seedComparisonResult;
      seed?.({
        id: 'e2e-shap-arima',
        name: 'e2e',
        timestamp: new Date(),
        jobId: 'job-arima',
        isImported: false,
        outputs: [
          {
            date: '2020-01-01',
            actuals: 1,
            fitted: 1,
            residuals: 0,
            model_id: 'a | arima',
            model: 'ARIMA',
            wflow_id: 'arima',
            split: 'train',
          },
        ],
        coefficients: [],
        stats: [],
        modelStats: [
          {
            model_id: 'a | arima',
            model: 'ARIMA',
            wflow_id: 'arima',
            test_rmse: 1,
            test_rsq: 0.4,
          },
        ],
        config: { cvFolds: 0, tuningMethod: 'none', metrics: ['rmse'] },
        filterOptions: {
          workflows: [],
          groups: [],
          models: ['arima'],
          modelTypes: [],
          modelGroups: [],
          splits: ['train', 'test'],
          years: [],
          months: [],
        },
      });
    });

    await page.getByRole('button', { name: 'Select All' }).first().click();
    await page.getByRole('button', { name: 'SHAP over time' }).click();
    await expect(page.getByTestId('shap-temporal-unavailable')).toContainText(
      'SHAP is not available for raw-path time-series engines such as arima_reg.',
    );
    await expect(page.getByTestId('shap-resample-link')).toBeVisible();
  });
});
