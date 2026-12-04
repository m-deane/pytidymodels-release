import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type Locator, type Page } from '@playwright/test';

import { goToBuild, openPredictionAdjustments, openSectionPanel, uploadCsv } from './helpers';

/**
 * The Workflow Builder on a phone (390x844, touch).
 *
 * The builder's sections are cards that clip what does not fit, and the page
 * does not scroll sideways, so anything wider than a card cannot be reached at
 * all. These checks hold the Recipe and Model sections to the card's width:
 *   - a recipe step's controls and the step library's close button are on
 *     screen, and one tap on each works;
 *   - the section pills in the builder header do not sit on top of each other;
 *   - the Expected signs text and labels wrap inside their group;
 *   - a "?" help pop-out is wholly on screen, wherever its button sits.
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

/** True when the centre of the element is on screen and nothing is painted over it. */
async function isTappable(target: Locator): Promise<boolean> {
  await target.scrollIntoViewIfNeeded();
  return target.evaluate((el) => {
    const rect = el.getBoundingClientRect();
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    if (rect.left < 0 || rect.right > window.innerWidth) return false;
    const top = document.elementFromPoint(x, y);
    return !!top && (top === el || el.contains(top) || top.contains(el));
  });
}

/**
 * Visible descendants of `root` that reach past its right edge and are not
 * inside a strip that scrolls sideways on purpose.
 */
async function spillingPastRightEdge(root: Locator): Promise<string[]> {
  return root.evaluate((el) => {
    const limit = el.getBoundingClientRect().right + 0.5;
    const out: string[] = [];
    const inScroller = (node: Element): boolean => {
      for (let p = node.parentElement; p && p !== el.parentElement; p = p.parentElement) {
        const ox = getComputedStyle(p).overflowX;
        if ((ox === 'auto' || ox === 'scroll') && p.scrollWidth > p.clientWidth) return true;
      }
      return false;
    };
    for (const node of el.querySelectorAll('*')) {
      if (node.closest('svg') && node.tagName.toLowerCase() !== 'svg') continue;
      const rect = node.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) continue;
      if (rect.right <= limit || inScroller(node)) continue;
      const name =
        node.getAttribute('data-testid') ??
        node.getAttribute('aria-label') ??
        (node.textContent ?? '').trim().slice(0, 40);
      out.push(`${node.tagName.toLowerCase()} "${name}" right=${Math.round(rect.right)}`);
    }
    return out;
  });
}

/** Text elements under `root` whose own content is wider than their box (cut off). */
async function cutOffText(root: Locator, selector: string): Promise<string[]> {
  return root.locator(selector).evaluateAll((nodes) =>
    nodes
      .filter((n) => n.scrollWidth > n.clientWidth + 1)
      .map((n) => `${(n.textContent ?? '').trim().slice(0, 40)} (${n.scrollWidth} > ${n.clientWidth})`),
  );
}

async function expectWhollyOnScreen(page: Page, target: Locator): Promise<void> {
  const box = (await target.boundingBox())!;
  const viewport = page.viewportSize()!;
  expect(box.x, 'left edge').toBeGreaterThanOrEqual(0);
  expect(box.y, 'top edge').toBeGreaterThanOrEqual(0);
  expect(box.x + box.width, 'right edge').toBeLessThanOrEqual(viewport.width);
  expect(box.y + box.height, 'bottom edge').toBeLessThanOrEqual(viewport.height);
}

test.describe('builder on a phone (390x844, touch)', () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });

  test('a recipe step can be toggled, configured and removed, and the library closed', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilder(page);

    await page.getByTestId('headline-add-step').tap();
    const library = page.getByTestId('step-library-palette');
    await expect(library).toBeVisible({ timeout: 15_000 });
    await library.getByRole('button', { name: /^Add Mean Imputation step/ }).first().tap();
    const cards = page.getByTestId('recipe-step-card');
    await expect(cards).toHaveCount(1);

    // Nothing in the Recipe section reaches past the card that clips it.
    expect(await spillingPastRightEdge(page.getByTestId('section-recipe-card'))).toEqual([]);

    const card = cards.first();
    const remove = page.getByRole('button', { name: 'Remove Mean Imputation step' });
    const settings = page.getByRole('button', { name: 'Open settings for Mean Imputation' });
    const enable = card.getByRole('switch');
    const close = page.getByRole('button', { name: 'Close step library' });
    for (const control of [enable, settings, remove, close]) {
      expect(await isTappable(control), await control.evaluate((el) => el.outerHTML.slice(0, 90))).toBe(true);
    }

    // The step's name is not underneath its controls.
    const name = (await card.getByText('Mean Imputation', { exact: true }).boundingBox())!;
    for (const control of [enable, settings, remove]) {
      const box = (await control.boundingBox())!;
      const apart =
        box.x >= name.x + name.width - 0.5 ||
        box.x + box.width <= name.x + 0.5 ||
        box.y >= name.y + name.height - 0.5 ||
        box.y + box.height <= name.y + 0.5;
      expect(apart, 'a step control overlaps the step name').toBe(true);
    }
    // The pipeline header's count sits clear of its buttons.
    const count = (await page.getByTestId('recipe-studio-canvas').getByText('1 step', { exact: true }).boundingBox())!;
    const enableAll = (await page.getByRole('button', { name: 'Enable all steps' }).boundingBox())!;
    expect(
      enableAll.x >= count.x + count.width - 0.5 || enableAll.y >= count.y + count.height - 0.5,
      '"Enable All" overlaps the step count',
    ).toBe(true);

    // One tap each.
    await enable.tap();
    await expect(enable).toHaveAttribute('aria-checked', 'false');
    await close.tap();
    await expect(library).toBeHidden();
    await remove.tap();
    await expect(cards).toHaveCount(0);
  });

  test('the section pills in the header do not overlap', async ({ page }) => {
    test.setTimeout(120_000);
    await openBuilder(page);
    const boxes = await page
      .getByTestId('builder-header')
      .getByRole('tab')
      .evaluateAll((tabs) =>
        tabs.map((tab) => {
          const rect = tab.getBoundingClientRect();
          const label = tab.querySelector('span')!.getBoundingClientRect();
          return { left: rect.left, right: rect.right, labelRight: label.right };
        }),
      );
    expect(boxes).toHaveLength(6);
    boxes.forEach((box, i) => {
      // A pill is as wide as its label, and the next pill starts after it.
      expect(box.labelRight, `pill ${i} label`).toBeLessThanOrEqual(box.right + 0.5);
      if (i > 0) expect(box.left, `pill ${i} start`).toBeGreaterThanOrEqual(boxes[i - 1].right - 0.5);
    });
  });

  test('Expected signs wraps inside its group and its help is wholly on screen', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilder(page);
    await openSectionPanel(page, 'model');
    await openPredictionAdjustments(page);
    const editor = page.getByTestId('expected-signs-editor');
    await expect(editor).toBeVisible();

    expect(await spillingPastRightEdge(page.getByTestId('prediction-adjustments'))).toEqual([]);
    expect(await cutOffText(editor, 'p, label, h4')).toEqual([]);

    // With the "?" just under the top of the screen there is no room above it.
    const help = editor.getByRole('button', { name: 'Help' });
    await help.evaluate((el) => el.scrollIntoView({ block: 'start' }));
    await help.focus();
    const tooltip = page.getByRole('tooltip');
    await expect(tooltip).toBeVisible();
    await expect(tooltip).toContainText('Declare the direction you expect');
    await expectWhollyOnScreen(page, tooltip);
  });
});

test.describe('help pop-out on a desktop (1440x900)', () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test('opens below a "?" that sits near the top of the screen', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilder(page);
    await openSectionPanel(page, 'model');
    await openPredictionAdjustments(page);
    const help = page.getByTestId('expected-signs-editor').getByRole('button', { name: 'Help' });

    await help.evaluate((el) => el.scrollIntoView({ block: 'start' }));
    await help.focus();
    const tooltip = page.getByRole('tooltip');
    await expect(tooltip).toBeVisible();
    await expectWhollyOnScreen(page, tooltip);
    await expect(tooltip).toHaveAttribute('data-side', 'bottom');
    await help.blur();
    await expect(tooltip).toHaveCount(0);

    // With room above, it still opens above.
    await help.evaluate((el) => el.scrollIntoView({ block: 'center' }));
    await help.focus();
    await expect(tooltip).toBeVisible();
    await expectWhollyOnScreen(page, tooltip);
    await expect(tooltip).toHaveAttribute('data-side', 'top');
  });
});
