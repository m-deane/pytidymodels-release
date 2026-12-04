import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type Locator, type Page } from '@playwright/test';

import { goToBuild, uploadCsv } from './helpers';

/**
 * The Step Library on studios too narrow to dock it beside the pipeline.
 *
 * On a wide studio (>= 960px) the library is a column next to the pipeline.
 * Below that it stacks above the pipeline. A stacked library must still leave
 * the recipe usable:
 *   - its height is bounded (60% of the visible area at most), so the pipeline
 *     starts within reach under it;
 *   - a step added from it is brought into view BETWEEN the sticky builder
 *     header and the sticky run bar, never underneath either;
 *   - the library's step list is still on screen afterwards, so the next step
 *     can be added without scrolling back up.
 *
 * Runs on the repo's real `_md/__data/preem.csv`, uploaded through the Data tab.
 */
const HERE = path.dirname(fileURLToPath(import.meta.url));
const PREEM_CSV = path.resolve(HERE, '../../../_md/__data/preem.csv');

async function openBuilder(page: Page): Promise<void> {
  await uploadCsv(page, PREEM_CSV);
  await goToBuild(page);
  await expect(page.getByTestId('builder-header')).toBeVisible({ timeout: 30_000 });
  await expect(page.locator('#section-execute')).toBeVisible({ timeout: 30_000 });
}

async function openLibrary(page: Page): Promise<Locator> {
  await page.getByTestId('headline-add-step').click();
  const library = page.getByTestId('step-library-palette');
  await expect(library).toBeVisible({ timeout: 15_000 });
  return library;
}

/** Where the element sits relative to the sticky header band and the run bar. */
async function clearance(page: Page, target: Locator) {
  const handle = await target.elementHandle();
  return page.evaluate((el) => {
    const rect = el!.getBoundingClientRect();
    const band = document.querySelector('[data-testid="builder-header"]')!.getBoundingClientRect();
    const bar = document.querySelector('.run-bar')!.getBoundingClientRect();
    const x = rect.left + rect.width / 2;
    const top = document.elementFromPoint(x, rect.top + 4);
    const bottom = document.elementFromPoint(x, rect.bottom - 4);
    return {
      belowHeader: rect.top >= band.bottom - 0.5,
      aboveRunBar: rect.bottom <= bar.top + 0.5,
      topEdgeUncovered: !!top && el!.contains(top),
      bottomEdgeUncovered: !!bottom && el!.contains(bottom),
    };
  }, handle);
}

const CLEAR = { belowHeader: true, aboveRunBar: true, topEdgeUncovered: true, bottomEdgeUncovered: true };

/** Scroll position of the builder's scroller (the page never scrolls itself). */
async function scrollTop(page: Page): Promise<number> {
  return page.evaluate(() => {
    const section = document.getElementById('section-data');
    const scroller =
      section?.closest<HTMLElement>('[data-scroll-root]') ??
      document.querySelector<HTMLElement>('[data-scroll-root]') ??
      document.getElementById('main-content');
    return scroller ? scroller.scrollTop : -1;
  });
}

async function addTwoStepsWithoutScrollingBack(page: Page, library: Locator): Promise<void> {
  await library.getByRole('button', { name: /^Add Mean Imputation step/ }).first().click();
  const cards = page.getByTestId('recipe-step-card');
  await expect(cards).toHaveCount(1);
  await expect(cards.first()).toBeInViewport({ ratio: 0.99 });
  expect(await clearance(page, cards.first())).toEqual(CLEAR);
  await expect(cards.first()).toHaveAttribute('data-just-added', 'true');

  // The next step can be added from where the page now stands: its row in the
  // library is on screen, and pressing it does not move the page.
  const next = library.getByRole('button', { name: /^Add Median Imputation step/ }).first();
  await expect(next).toBeInViewport({ ratio: 0.99 });
  const before = await scrollTop(page);
  await next.click();
  await expect(cards).toHaveCount(2);
  const second = cards.nth(1);
  await expect(second).toBeInViewport({ ratio: 0.99 });
  expect(await clearance(page, second)).toEqual(CLEAR);
  // The page moved only as far as the second card needed (a card's height).
  const moved = (await scrollTop(page)) - before;
  expect(moved).toBeGreaterThanOrEqual(0);
  expect(moved).toBeLessThan(200);
  // One click on Remove still works with the library open.
  await page.getByRole('button', { name: 'Remove Mean Imputation step' }).click();
  await expect(cards).toHaveCount(1);
  await expect(library).toBeVisible();
}

test.describe('step library, stacked (iPad portrait 1024x1366)', () => {
  test.use({ viewport: { width: 1024, height: 1366 } });

  test('is height-bounded and keeps added steps clear of the header and run bar', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilder(page);
    const library = await openLibrary(page);
    await expect(library).toHaveAttribute('data-layout', 'stacked');

    const box = await library.boundingBox();
    const viewport = page.viewportSize()!;
    // At most 60% of the visible area: the pipeline starts within reach below it.
    expect(box!.height).toBeLessThanOrEqual(viewport.height * 0.6 + 1);
    expect(box!.height).toBeGreaterThanOrEqual(320);

    // Opening the Recommend panel adds a long list above the step list. It
    // scrolls inside the library; the library keeps its bound.
    await library.getByTestId('recommend-steps').click();
    await expect(library.getByText('Essential', { exact: true })).toBeVisible({ timeout: 15_000 });
    const withRecommendations = await library.boundingBox();
    expect(withRecommendations!.height).toBeLessThanOrEqual(viewport.height * 0.6 + 1);
    await library.getByTestId('recommend-steps').click();

    await addTwoStepsWithoutScrollingBack(page, library);
  });
});

test.describe('step library, stacked beside the Code pane (1440x900)', () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test('stacks when the Code pane halves the builder, and stays usable', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilder(page);
    await page.getByRole('button', { name: 'Show live code preview' }).click();
    await expect(page.getByRole('button', { name: 'Hide live code preview' })).toBeVisible();

    const library = await openLibrary(page);
    await expect(library).toHaveAttribute('data-layout', 'stacked');
    // On a screen this short the library takes a little more than 60% so its
    // step list keeps a few rows, but never more than the gap between the
    // header band and the run bar.
    const box = (await library.boundingBox())!;
    const gap = await page.evaluate(() => {
      const band = document.querySelector('[data-testid="builder-header"]')!.getBoundingClientRect();
      const bar = document.querySelector('.run-bar')!.getBoundingClientRect();
      const shellHeader = Number.parseFloat(
        getComputedStyle(document.getElementById('main-content')!).getPropertyValue('--chrome-header'),
      );
      return bar.top - ((Number.isFinite(shellHeader) ? shellHeader : 52) + band.height);
    });
    expect(box.height).toBeLessThanOrEqual(gap);
    expect(box.height).toBeGreaterThanOrEqual(320);

    await addTwoStepsWithoutScrollingBack(page, library);
  });
});

test.describe('step library, docked (1280x800)', () => {
  test.use({ viewport: { width: 1280, height: 800 } });

  test('sits beside the pipeline, under the header and above the run bar', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilder(page);
    const library = await openLibrary(page);
    await expect(library).toHaveAttribute('data-layout', 'docked');

    // Side by side: the pipeline starts level with the library, to its right.
    const libraryBox = (await library.boundingBox())!;
    const pipelineBox = (await page.getByTestId('recipe-studio-rail').boundingBox())!;
    expect(pipelineBox.x).toBeGreaterThanOrEqual(libraryBox.x + libraryBox.width - 1);
    expect(Math.abs(pipelineBox.y - libraryBox.y)).toBeLessThan(4);

    await library.getByRole('button', { name: /^Add Mean Imputation step/ }).first().click();
    const card = page.getByTestId('recipe-step-card').first();
    await expect(card).toBeInViewport({ ratio: 0.99 });
    expect(await clearance(page, card)).toEqual(CLEAR);

    // The docked library never reaches under the run bar, however far the
    // builder is scrolled.
    await page.getByTestId('recipe-step-card').first().scrollIntoViewIfNeeded();
    const fit = await page.evaluate(() => {
      const lib = document.querySelector('[data-testid="step-library-palette"]')!.getBoundingClientRect();
      const bar = document.querySelector('.run-bar')!.getBoundingClientRect();
      return { libraryBottom: lib.bottom, barTop: bar.top };
    });
    expect(fit.libraryBottom).toBeLessThanOrEqual(fit.barTop + 0.5);
  });

  test('a step\'s settings open in the library column and the pipeline does not move', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilder(page);
    const library = await openLibrary(page);
    await library.getByRole('button', { name: /^Add Mean Imputation step/ }).first().click();
    const card = page.getByTestId('recipe-step-card').first();
    const cardBefore = (await card.boundingBox())!;

    await page.getByRole('button', { name: 'Open settings for Mean Imputation' }).click();
    const side = page.getByTestId('recipe-studio-side');
    const inspector = side.getByTestId('recipe-inspector-drawer');
    await expect(inspector).toBeVisible();
    // Inline in the side column: no sheet, the library is out of sight, and
    // the card the user pressed is exactly where it was.
    await expect(page.getByRole('dialog', { name: /step settings/i })).toHaveCount(0);
    await expect(library).toBeHidden();
    const cardWhileEditing = (await card.boundingBox())!;
    expect(Math.abs(cardWhileEditing.x - cardBefore.x)).toBeLessThan(1);
    expect(Math.abs(cardWhileEditing.y - cardBefore.y)).toBeLessThan(1);
    expect(Math.abs(cardWhileEditing.width - cardBefore.width)).toBeLessThan(1);

    await inspector.getByRole('button', { name: 'Close inspector' }).click();
    await expect(library).toBeVisible();
    await expect(inspector).toHaveCount(0);
    const cardAfter = (await card.boundingBox())!;
    expect(Math.abs(cardAfter.y - cardBefore.y)).toBeLessThan(1);
  });
});
