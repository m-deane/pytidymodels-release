import { test, expect } from '@playwright/test';
import { FIXTURES, goToBuild, openPredictionAdjustments, openSectionPanel, uploadCsv } from './helpers';

/**
 * R16: the model step sends a calibration method, a tail proportion, and an
 * equivocal buffer with the workflow run.
 */
test.describe('E2E-CALIBRATION', () => {
  test('calibration and equivocal buffer are sent with the run', async ({ page }) => {
    test.setTimeout(120_000);
    await uploadCsv(page, FIXTURES.tabular);
    await goToBuild(page);
    await openSectionPanel(page, 'model');
    await openPredictionAdjustments(page);

    const editor = page.getByTestId('postprocessor-editor');
    await expect(editor).toBeVisible({ timeout: 30_000 });
    await editor.getByLabel('Calibration', { exact: true }).selectOption('isotonic');
    await editor.getByLabel('Calibration proportion').fill('0.2');
    await editor.getByLabel('Threshold').fill('0.5');
    await editor.getByLabel('Equivocal buffer').fill('0.1');

    const posted = page.waitForRequest(
      (request) => request.url().includes('/api/workflow/run') && request.method() === 'POST',
    );
    await page.locator('[data-testid="start-workflow"]:visible').click();
    const request = await posted;
    const body = request.postDataJSON() as {
      postprocessor?: {
        calibrate?: string;
        calibration_prop?: number;
        threshold?: number;
        buffer?: number;
      };
    };
    expect(body.postprocessor?.calibrate).toBe('isotonic');
    expect(body.postprocessor?.calibration_prop).toBe(0.2);
    expect(body.postprocessor?.threshold).toBe(0.5);
    expect(body.postprocessor?.buffer).toBe(0.1);
  });
});
