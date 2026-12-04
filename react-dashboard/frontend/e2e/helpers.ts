import { expect, type Page } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export const FIXTURES = {
  tabular: path.join(__dirname, 'fixtures', 'tabular_nodate.csv'),
  miniTs: path.join(__dirname, 'fixtures', 'mini_ts.csv'),
  priceFamily: path.join(__dirname, 'fixtures', 'price_family.csv'),
};

/** Dismiss Getting Started wizard and land on Data upload. */
export async function gotoStudioData(page: Page) {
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
  await page.goto('/workflow/data');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 2_000 }).catch(() => false)) {
    await skip.click();
  }
}

export async function uploadCsv(page: Page, fixturePath: string) {
  await gotoStudioData(page);
  const input = page.getByTestId('data-upload-input');
  await expect(input).toBeAttached({ timeout: 30_000 });
  await input.setInputFiles(fixturePath);
  // Wait for preview / column roles to appear
  await expect(
    page.getByText(/columns|outcome|target|preview|\by\b/i).filter({ visible: true }).first(),
  ).toBeVisible({ timeout: 30_000 });
  // …and for the upload to land in the persisted store. On a cold backend the
  // preview text can appear before the upload request resolves; navigating to
  // /workflow/build before `selectedFileId` is persisted leaves the builder
  // with "No data file selected" (flaky first-test failure).
  await page.waitForFunction(
    () => {
      try {
        const raw = localStorage.getItem('workflow-storage');
        if (!raw) return false;
        const parsed = JSON.parse(raw);
        return !!(parsed?.state?.dataConfig?.selectedFileId || parsed?.dataConfig?.selectedFileId);
      } catch {
        return false;
      }
    },
    undefined,
    { timeout: 60_000 },
  );
}

export async function goToBuild(page: Page) {
  await page.goto('/workflow/build');
  const skip = page.getByRole('button', { name: /skip tour/i });
  if (await skip.isVisible({ timeout: 1_500 }).catch(() => false)) {
    await skip.click();
  }
}

/**
 * Each builder section is a sentence + headline row; the full panel sits
 * behind its "Customise →" button. Open it (no-op when the panel is already
 * in view).
 */
export async function openSectionPanel(page: Page, sectionId: 'recipe' | 'model' | 'split' | 'tuning' | 'execute') {
  const section = page.locator(`#section-${sectionId}`);
  await expect(section).toBeVisible({ timeout: 30_000 });
  const hatch = section.getByRole('button', { name: /customise/i }).first();
  if (await hatch.isVisible({ timeout: 2_000 }).catch(() => false)) {
    const expanded = await hatch.getAttribute('aria-expanded');
    if (expanded !== 'true') await hatch.click();
  }
}

/**
 * The Model panel keeps Expected signs and Post-processing inside one
 * collapsible "Prediction adjustments" group, closed until something is set.
 * Open the Model panel first, then call this (no-op when already open).
 */
export async function openPredictionAdjustments(page: Page) {
  const toggle = page.locator('#section-model').getByRole('button', { name: /prediction adjustments/i });
  await expect(toggle).toBeVisible({ timeout: 30_000 });
  if ((await toggle.getAttribute('aria-expanded')) !== 'true') await toggle.click();
  await expect(toggle).toHaveAttribute('aria-expanded', 'true');
}
