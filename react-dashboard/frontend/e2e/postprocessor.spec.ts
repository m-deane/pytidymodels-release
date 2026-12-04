import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { test, expect } from '@playwright/test';
import { FIXTURES, goToBuild, openPredictionAdjustments, openSectionPanel, uploadCsv } from './helpers';

/**
 * R16: the model step sends clip and round, and the fitted predictions honor them.
 */
test.describe('E2E-POSTPROCESSOR', () => {
  test('clip and round are sent with the run and floor the predictions', async ({ page }) => {
    test.setTimeout(180_000);
    await uploadCsv(page, FIXTURES.tabular);
    await goToBuild(page);
    await openSectionPanel(page, 'model');
    await openPredictionAdjustments(page);

    const editor = page.getByTestId('postprocessor-editor');
    await expect(editor).toBeVisible({ timeout: 30_000 });
    await editor.getByLabel('Clip lower').fill('0');
    await editor.getByLabel('Decimal places').fill('0');

    const posted = page.waitForRequest(
      (request) => request.url().includes('/api/workflow/run') && request.method() === 'POST',
    );
    await page.locator('[data-testid="start-workflow"]:visible').click();
    const request = await posted;
    const body = request.postDataJSON() as {
      postprocessor?: { clip_lower?: number; round?: number };
    };
    expect(body.postprocessor?.clip_lower).toBe(0);
    expect(body.postprocessor?.round).toBe(0);

    const response = await request.response();
    expect(response?.ok(), await response?.text()).toBeTruthy();
    const { job_id: jobId } = await response!.json();

    let status = 'pending';
    for (let attempt = 0; attempt < 60; attempt += 1) {
      const poll = await page.request.get(`/api/workflow/status/${jobId}`);
      const polled = await poll.json();
      status = polled.status;
      if (status === 'completed' || status === 'completed_with_errors' || status === 'failed') {
        break;
      }
      await page.waitForTimeout(2000);
    }
    expect(status === 'completed' || status === 'completed_with_errors', status).toBeTruthy();

    const outputs = await page.request.get(`/api/results/${jobId}/outputs?limit=500`);
    expect(outputs.ok(), await outputs.text()).toBeTruthy();
    const rows = await outputs.json();
    const list = Array.isArray(rows) ? rows : rows.outputs || rows.data || [];
    const preds = list
      .map((row: { fitted?: unknown; forecast?: unknown }) => {
        const value = row.fitted ?? row.forecast;
        return typeof value === 'number' ? value : Number.NaN;
      })
      .filter((value: number) => Number.isFinite(value));
    expect(preds.length).toBeGreaterThan(0);
    expect(preds.every((value) => value >= 0)).toBeTruthy();
    expect(preds.every((value) => value === Math.round(value))).toBeTruthy();

    const artifactDir = path.join(process.cwd(), 'e2e', 'artifacts');
    mkdirSync(artifactDir, { recursive: true });
    await page.screenshot({
      path: path.join(artifactDir, 'postprocessor.png'),
      fullPage: true,
    });
  });
});
