import { test, expect } from '@playwright/test';
import { addStepFromLibrary, openBuilderWithPreem, openStepLibrary } from './builderSetup';

/**
 * W4: "Add recipe step + recipe studio user experience and workflow needs to
 * be more streamlined."
 *
 * Today the step library opens in the page flow between the studio toolbar and
 * the pipeline. On a 1440 x 900 screen it is about 870 px tall, so:
 *   - a step added from it lands in a pipeline that is below the fold, and the
 *     only feedback is a one-line "Added ... to the pipeline." status;
 *   - the open library is painted over the Start Workflow bar.
 * Done when the step just added is on screen without scrolling and the open
 * library leaves the run bar usable.
 */
test.describe('builder W4 add a recipe step', () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test('a step added from the library is visible without scrolling', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilderWithPreem(page);

    await addStepFromLibrary(page, /Mean Imputation/);

    const card = page.getByTestId('recipe-step-card').first();
    await expect(card).toHaveCount(1);
    // On screen where it stands: no scrolling, and not hidden behind the library.
    await expect(card).toBeInViewport({ timeout: 5_000 });
    const name = card.getByText('Mean Imputation', { exact: true }).first();
    const box = await name.boundingBox();
    expect(box).not.toBeNull();
    const onTop = await page.evaluate(
      ({ x, y }) => !!document.elementFromPoint(x, y)?.closest('[data-testid="recipe-step-card"]'),
      { x: box!.x + box!.width / 2, y: box!.y + box!.height / 2 },
    );
    expect(onTop, 'the new step is hidden behind another panel').toBe(true);
  });

  test('the open step library does not cover the Start Workflow bar', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilderWithPreem(page);
    await openStepLibrary(page);

    const start = page.getByTestId('start-workflow');
    await expect(start).toBeVisible();
    const box = await start.boundingBox();
    expect(box).not.toBeNull();
    const onTop = await page.evaluate(
      ({ x, y }) => {
        const el = document.elementFromPoint(x, y);
        return {
          insideStart: !!el?.closest('[data-testid="start-workflow"]'),
          insideLibrary: !!el?.closest('[data-testid="step-library-palette"]'),
        };
      },
      { x: box!.x + box!.width / 2, y: box!.y + box!.height / 2 },
    );
    expect(onTop.insideLibrary, 'the step library is painted over the Start Workflow button').toBe(false);
    expect(onTop.insideStart).toBe(true);
  });
});
