import { test, expect } from '@playwright/test';

/**
 * Optimise tab (the panel moved there from What-If). Results are not persisted, so the spec seeds a
 * completed history entry and stubs the hydration and scoring endpoints.
 */
test('optimise panel recommends the best decision inputs', async ({ page }) => {
  const jobId = 'job-opt';

  await page.addInitScript((id) => {
    localStorage.setItem(
      'onboarding-storage',
      JSON.stringify({
        state: { hasSeenWizard: true, completedMilestones: [], dismissedTooltips: [] },
        version: 0,
      }),
    );
    localStorage.setItem(
      'workflow-storage',
      JSON.stringify({
        state: {
          workflowHistory: [
            {
              id,
              name: 'Optimise fixture',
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

  await page.route(`**/api/results/${jobId}/outputs**`, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        data: [
          {
            wflow_id: 'wf_linear',
            model: 'linear_reg',
            model_id: 'wf_linear',
            split: 'train',
            actual: 2,
            '.pred': 2,
          },
        ],
      }),
    });
  });
  await page.route(`**/api/results/${jobId}/coefficients**`, async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: '[]' });
  });
  await page.route(`**/api/results/${jobId}/stats**`, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify([
        {
          wflow_id: 'wf_linear',
          model: 'linear_reg',
          model_id: 'wf_linear',
          split: 'test',
          metric: 'rmse',
          value: 1.0,
          group: 'all',
        },
      ]),
    });
  });
  await page.route(`**/api/results/${jobId}/selected-features**`, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ selected_features: {} }),
    });
  });
  await page.route(`**/api/whatif/features/${jobId}**`, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        features: [
          {
            name: 'x',
            type: 'numeric',
            available: true,
            min: 0,
            max: 5,
            mean: 1,
            percentiles: { p25: 1, p50: 1, p75: 3 },
          },
        ],
        outcome: 'y',
        date_column: null,
        model_id: 'wf_linear',
      }),
    });
  });
  await page.route('**/api/whatif/predict', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        prediction: 2,
        prediction_lower: null,
        prediction_upper: null,
        baseline_prediction: 2,
        delta: 0,
        baseline_error: null,
        features_used: { x: 1 },
        model_id: 'wf_linear',
      }),
    });
  });
  await page.route('**/api/optimize', async (route) => {
    const body = route.request().postDataJSON() as { decision_vars?: { x?: { high?: number } } };
    expect(body.decision_vars?.x?.high).toBe(5);
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        best_inputs: { x: 5 },
        predicted: 10,
        baseline_predicted: 2,
        improvement: 8,
        history: [
          { eval: 0, predicted: 2, feasible: true },
          { eval: 1, predicted: 10, feasible: true },
        ],
        n_evals: 2,
        converged: true,
        method: 'linprog',
        warnings: [],
        sign_check: [],
        by_group: null,
        model_id: 'wf_linear',
      }),
    });
  });

  await page.goto('/dashboard/optimise');
  const skipTour = page.getByRole('button', { name: /skip tour/i });
  if (await skipTour.isVisible({ timeout: 3_000 }).catch(() => false)) {
    await skipTour.click();
  }
  await expect(page.getByTestId('optimise-panel')).toBeVisible({ timeout: 30_000 });
  // No input is ticked to start with: the user says which ones can change.
  await page.getByLabel('Include x').check();
  await page.getByTestId('optimise-run').click();
  await expect(page.getByTestId('optimise-best-x')).toHaveText('5.000', { timeout: 15_000 });
  await expect(page.getByTestId('optimise-result')).toContainText('10.000');
});
