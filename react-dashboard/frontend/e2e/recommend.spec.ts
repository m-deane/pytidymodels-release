import { test, expect } from '@playwright/test';
import { FIXTURES, goToBuild, uploadCsv } from './helpers';

/**
 * E2E-RECOMMEND: open recipe recommend surface and fetch tiers without 500.
 */
test.describe('E2E-RECOMMEND', () => {
  test('recommend panel fetches tiers for uploaded dataset', async ({ page }) => {
    await uploadCsv(page, FIXTURES.tabular);
    await goToBuild(page);

    // Prefer UI recommend CTA; fall back to API contract with resolved dataset id.
    // The Recipe headline row carries a "Recommend steps" button. ONE press
    // opens the studio and the step library with the recommendations already
    // requested: the RecommendPanel (data-testid="recommend-steps") is open
    // and no second press is needed.
    const headlineRecommend = page.getByTestId('headline-recommend-steps');
    if (await headlineRecommend.isVisible({ timeout: 5_000 }).catch(() => false)) {
      const requested = page.waitForRequest(
        (request) => request.url().includes('/recipes/recommend') && request.method() === 'POST',
      );
      await headlineRecommend.click();
      await requested;
      const recommendBtn = page.getByTestId('recommend-steps');
      await expect(recommendBtn).toBeVisible({ timeout: 15_000 });
      await expect(recommendBtn).toHaveAttribute('aria-expanded', 'true');
      await expect(
        page.getByText(/^(Essential|Recommended|Optional)$|no suggestions for this dataset/i).first(),
      ).toBeVisible({ timeout: 30_000 });
      return;
    }

    const datasetId = await page.evaluate(() => {
      try {
        const raw = localStorage.getItem('workflow-storage');
        if (!raw) return null;
        const parsed = JSON.parse(raw);
        return (
          parsed?.state?.dataConfig?.selectedFileId ||
          parsed?.dataConfig?.selectedFileId ||
          null
        );
      } catch {
        return null;
      }
    });

    expect(datasetId, 'dataset id after upload').toBeTruthy();
    const resp = await page.request.post('/api/recipes/recommend', {
      data: {
        dataset_id: datasetId,
        outcome: 'y',
        model_type: 'linear_reg',
      },
    });
    expect(resp.status(), await resp.text()).toBe(200);
    const body = await resp.json();
    expect(body).toHaveProperty('essential');
    expect(body).toHaveProperty('recommended');
    expect(body).toHaveProperty('optional');
  });
});
