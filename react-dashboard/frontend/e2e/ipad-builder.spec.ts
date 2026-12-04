import { expect, test, type Page } from '@playwright/test';

import { FIXTURES, goToBuild, gotoStudioData, uploadCsv } from './helpers';

/**
 * Slice B: Workflow Builder and Data on iPad Pro 12.9 (Safari sizes).
 * Chromium touch emulation is not WebKit, so a pass here does not replace a
 * device pass; it pins the DOM and CSS contracts the Slice B items change.
 */

const ORIENTATIONS = [
  { name: 'portrait 1024x1366', viewport: { width: 1024, height: 1366 }, portrait: true },
  { name: 'landscape 1366x1024', viewport: { width: 1366, height: 1024 }, portrait: false },
] as const;

/** Open the hub on a deep-linked station with the tour dismissed. */
async function openHub(page: Page, search: string) {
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
  await page.goto(`/${search}`);
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
    await skip.click();
  }
}

/** The wizard entry: inline in landscape, in the overflow menu on a portrait touch device. */
async function openWizard(page: Page) {
  const inline = page.getByRole('button', { name: 'Setup workflow with AI wizard' });
  if (await inline.isVisible().catch(() => false)) {
    await inline.tap();
    return;
  }
  await page.getByRole('button', { name: 'More workflow actions' }).tap();
  await page.getByRole('menuitem', { name: 'Setup with AI' }).tap();
}

for (const orientation of ORIENTATIONS) {
  test.describe(`builder and data, ${orientation.name}`, () => {
    test.use({
      viewport: orientation.viewport,
      hasTouch: true,
      isMobile: true,
      deviceScaleFactor: 2,
    });

    test('sample dataset to Start takes at most four taps in Classic', async ({ page }) => {
      // The run itself is not the subject; answer it so the UI settles.
      let runRequests = 0;
      await page.route('**/api/workflow/run', async (route) => {
        runRequests += 1;
        await route.fulfill({ status: 500, contentType: 'application/json', body: '{"detail":"e2e stop"}' });
      });
      await gotoStudioData(page);
      let taps = 0;

      await page.getByRole('button', { name: /airpassengers\.csv/ }).tap();
      taps += 1;

      const target = page.getByLabel('Target variable (required)');
      await expect(target).toBeVisible({ timeout: 30_000 });
      await expect(target).not.toHaveValue('', { timeout: 30_000 });

      // H-P1-35: Continue is docked, so it is on screen without scrolling.
      const dock = page.getByTestId('data-continue-dock');
      const cont = page.getByRole('button', { name: /continue to build/i });
      await expect(cont).toBeVisible();
      await expect(cont).not.toHaveAttribute('aria-disabled', 'true');
      const box = await cont.boundingBox();
      expect(box).not.toBeNull();
      expect(box!.y + box!.height).toBeLessThanOrEqual(orientation.viewport.height);
      expect(box!.height).toBeGreaterThanOrEqual(44);
      await expect(dock).toBeVisible();
      await cont.tap();
      taps += 1;

      const start = page.getByTestId('start-workflow');
      await expect(start).toBeVisible({ timeout: 30_000 });
      await expect(start).toBeEnabled({ timeout: 30_000 });
      await start.tap();
      taps += 1;

      await expect.poll(() => runRequests, { timeout: 30_000 }).toBeGreaterThan(0);
      expect(taps).toBeLessThanOrEqual(4);
    });

    test('a stepper pill scrolls the builder in Classic', async ({ page }) => {
      await uploadCsv(page, FIXTURES.tabular);
      await goToBuild(page);
      const main = page.locator('#main-content');
      await expect(page.getByRole('tab', { name: /^Split section/ })).toBeVisible({ timeout: 30_000 });
      expect(await main.evaluate((el) => el.scrollTop)).toBe(0);
      await page.getByRole('tab', { name: /^Split section/ }).tap();
      await expect.poll(() => main.evaluate((el) => el.scrollTop), { timeout: 10_000 }).toBeGreaterThan(0);
    });

    test('a stepper pill scrolls the builder in the hub (?section=build)', async ({ page }) => {
      // The builder needs a loaded file; the store persists in localStorage.
      await uploadCsv(page, FIXTURES.tabular);
      await openHub(page, '?section=build');
      const pill = page.getByRole('tab', { name: /^Split section/ });
      await expect(pill).toBeVisible({ timeout: 30_000 });
      const root = page.locator('[data-scroll-root]').first();
      expect(await root.evaluate((el) => el.scrollTop)).toBe(0);
      await pill.tap();
      await expect.poll(() => root.evaluate((el) => el.scrollTop), { timeout: 10_000 }).toBeGreaterThan(0);
    });

    test('the FormulaBuilder Templates menu opens on tap', async ({ page }) => {
      await uploadCsv(page, FIXTURES.tabular);
      await goToBuild(page);
      await expect(page.getByTestId('builder-header')).toBeVisible({ timeout: 30_000 });
      await openWizard(page);
      await page.getByRole('button', { name: /advanced formula builder/i }).tap();
      const templates = page.getByRole('button', { name: /^Templates$/ });
      await expect(templates).toBeVisible({ timeout: 30_000 });
      await expect(templates).toHaveAttribute('aria-expanded', 'false');
      await templates.tap();
      await expect(templates).toHaveAttribute('aria-expanded', 'true');
      await expect(page.locator('#formula-templates-menu')).toBeVisible();
      // An outside tap closes it.
      await page.getByRole('heading', { name: /advanced formula builder/i }).tap();
      await expect(templates).toHaveAttribute('aria-expanded', 'false');
    });

    test('the Execute pill explains itself on tap when blocked', async ({ page }) => {
      await uploadCsv(page, FIXTURES.tabular);
      // Drop the auto-picked target so Execute is gated, then reload into Build.
      await page.evaluate(() => {
        const raw = localStorage.getItem('workflow-storage');
        if (!raw) throw new Error('workflow-storage missing');
        const parsed = JSON.parse(raw);
        const dc = parsed.state.dataConfig;
        dc.outcomeColumn = null;
        dc.columnRoles = (dc.columnRoles || []).map((r: { column: string; role: string }) =>
          r.role === 'outcome' ? { ...r, role: 'predictor' } : r,
        );
        localStorage.setItem('workflow-storage', JSON.stringify(parsed));
      });
      await goToBuild(page);
      const execute = page.getByRole('tab', { name: /^Execute section/ });
      await expect(execute).toBeVisible({ timeout: 30_000 });
      await expect(execute).toHaveAttribute('aria-disabled', 'true');
      // Playwright treats aria-disabled as not-enabled; a real finger can still tap it.
      await execute.tap({ force: true });
      await expect(page.getByText(/select an outcome/i).first()).toBeVisible();
    });

    if (orientation.portrait) {
      test('in portrait the Target select is above the preview and Code and AI live in the menu', async ({ page }) => {
        await uploadCsv(page, FIXTURES.tabular);
        const target = page.getByLabel('Target variable (required)');
        await expect(target).toBeVisible({ timeout: 30_000 });
        const preview = page.getByText(/^Data Preview/).first();
        await expect(preview).toBeVisible();
        const targetBox = await target.boundingBox();
        const previewBox = await preview.boundingBox();
        expect(targetBox!.y).toBeLessThan(previewBox!.y);

        await goToBuild(page);
        await expect(page.getByTestId('builder-header')).toBeVisible({ timeout: 30_000 });
        await expect(page.getByRole('button', { name: 'Show live code preview' })).toBeHidden();
        await page.getByRole('button', { name: 'More workflow actions' }).tap();
        await expect(page.getByRole('menuitem', { name: 'Show live code' })).toBeVisible();
        await expect(page.getByRole('menuitem', { name: 'Setup with AI' })).toBeVisible();
      });
    }

    test('Add model opens the gallery as a sheet', async ({ page }) => {
      await uploadCsv(page, FIXTURES.tabular);
      await goToBuild(page);
      await page.getByTestId('headline-add-model').tap();
      const sheet = page.getByRole('dialog', { name: /add a model/i });
      await expect(sheet).toBeVisible({ timeout: 15_000 });
      // The headline chips stay on screen behind the sheet.
      await expect(page.getByTestId('model-headline')).toBeAttached();
    });
  });
}
