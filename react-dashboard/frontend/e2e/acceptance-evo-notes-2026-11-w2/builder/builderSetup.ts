import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, type Locator, type Page } from '@playwright/test';
import { goToBuild, uploadCsv } from '../../helpers';

/**
 * Shared set-up for the Workflow Builder acceptance specs. Every spec uploads
 * the repo's real `_md/__data/preem.csv` (56 monthly rows: `date`, seven
 * crack-spread predictors, `target`, `totaltar`) through the Data tab, exactly
 * as a user would, then opens Build & Execute.
 */

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const PREEM_CSV = path.resolve(HERE, '../../../../../_md/__data/preem.csv');

export type BuilderSection = 'recipe' | 'model' | 'split' | 'tuning' | 'execute';

/** Upload preem.csv on the Data tab (the app picks `target` and `date` itself). */
export async function uploadPreem(page: Page): Promise<void> {
  await uploadCsv(page, PREEM_CSV);
  await page.waitForFunction(() => {
    try {
      const state = JSON.parse(localStorage.getItem('workflow-storage') ?? '{}').state;
      return state?.dataConfig?.outcomeColumn === 'target' && state?.dataConfig?.dateColumn === 'date';
    } catch {
      return false;
    }
  });
}

/** Upload preem.csv and land on Build & Execute with the builder mounted. */
export async function openBuilderWithPreem(page: Page): Promise<void> {
  await uploadPreem(page);
  await goToBuild(page);
  await expect(page.getByTestId('builder-header')).toBeVisible({ timeout: 30_000 });
  await expect(page.locator('#section-execute')).toBeVisible({ timeout: 30_000 });
}

export function section(page: Page, id: BuilderSection): Locator {
  return page.locator(`#section-${id}`);
}

/**
 * Open a section's full panel when it sits behind a "Customise" button. A
 * no-op when the panel is already in view, so the specs do not depend on how
 * much of a section is shown by default.
 */
export async function openSectionPanel(page: Page, id: BuilderSection): Promise<void> {
  const hatch = section(page, id).getByRole('button', { name: /^customise/i }).first();
  if (await hatch.isVisible({ timeout: 2_000 }).catch(() => false)) {
    if ((await hatch.getAttribute('aria-expanded')) !== 'true') await hatch.click();
  }
}

/** Open the step library from the Recipe section's "Add step" entry point. */
export async function openStepLibrary(page: Page): Promise<Locator> {
  const library = page.getByTestId('step-library-palette');
  if (!(await library.isVisible().catch(() => false))) {
    const headline = page.getByTestId('headline-add-step');
    if (await headline.isVisible({ timeout: 2_000 }).catch(() => false)) {
      await headline.click();
    } else {
      await page.getByTestId('toolbar-add-step').click();
    }
  }
  await expect(library).toBeVisible({ timeout: 15_000 });
  return library;
}

/** Add a step by clicking its row in the open step library. */
export async function addStepFromLibrary(page: Page, stepName: RegExp): Promise<void> {
  const library = await openStepLibrary(page);
  await library.getByRole('button', { name: stepName }).first().click();
}

/** One real mouse click (press, short hold, release) at the centre of a locator. */
export async function realClick(page: Page, target: Locator): Promise<void> {
  await target.scrollIntoViewIfNeeded();
  const box = await target.boundingBox();
  if (!box) throw new Error('target has no bounding box');
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.waitForTimeout(100);
  await page.mouse.up();
}

/** True when something else is painted over the centre of the target. */
export async function isCovered(page: Page, target: Locator): Promise<boolean> {
  await target.scrollIntoViewIfNeeded();
  const box = await target.boundingBox();
  if (!box) return true;
  const handle = await target.elementHandle();
  return page.evaluate(
    ({ x, y, el }) => {
      const top = document.elementFromPoint(x, y);
      return !(top && el && (top === el || el.contains(top)));
    },
    { x: box.x + box.width / 2, y: box.y + box.height / 2, el: handle },
  );
}
