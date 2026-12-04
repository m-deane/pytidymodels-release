import { expect, test, type Browser, type Page } from '@playwright/test';
import { openDashboard, runNestedRefinery } from './acceptance-evo-notes-2026-11/compare/compareRun';

/**
 * Model Comparison at phone width (390x844) on a real nested refinery run
 * (Algeria + Denmark, linear_reg + rand_forest), in the classic shell and the
 * Spatial Hub, with a mouse (fine pointer) and with touch:
 *
 * - the page never scrolls sideways;
 * - every visible control (buttons, links, selects, inputs, switches, tabs,
 *   disclosure summaries, the Plotly modebar) is at least 44px tall;
 * - every visible control lies inside the viewport, or inside a sideways
 *   scroller that does (the station rail);
 * - a control in a panel header badge does not toggle the panel;
 * - the header's "Clear All Runs" is reached through the Results menu, sits on
 *   screen and is 44px tall;
 * - the Spatial Hub station rail fades only on a side where stations are hidden.
 */

const VIEWPORT = { width: 390, height: 844 };
const MIN = 44;
const CONTROLS =
  'button, a[href], [role="button"], select, input:not([type="hidden"]), textarea, [role="tab"], [role="switch"], [role="checkbox"], summary';

interface Problem {
  text: string;
  height: number;
  left: number;
  right: number;
}

async function audit(page: Page): Promise<{ sideways: number; small: Problem[]; offscreen: Problem[] }> {
  return page.evaluate(
    ({ selector, min }) => {
      const vw = document.documentElement.clientWidth;
      const describe = (el: HTMLElement, r: DOMRect) => ({
        text: `${el.tagName} ${(el.getAttribute('aria-label') || el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 60)}`,
        height: Math.round(r.height * 10) / 10,
        left: Math.round(r.left),
        right: Math.round(r.right),
      });
      // A sideways scroller that itself fits the viewport holds controls that
      // are reached by scrolling it (the hub's station rail).
      const inVisibleScroller = (el: HTMLElement) => {
        for (let n = el.parentElement; n && n !== document.body; n = n.parentElement) {
          const cs = getComputedStyle(n);
          if (/(auto|scroll)/.test(cs.overflowX)) {
            const nr = n.getBoundingClientRect();
            if (nr.left >= -1 && nr.right <= vw + 1) return true;
          }
        }
        return false;
      };
      const small: ReturnType<typeof describe>[] = [];
      const offscreen: ReturnType<typeof describe>[] = [];
      for (const el of Array.from(document.querySelectorAll<HTMLElement>(selector))) {
        const r = el.getBoundingClientRect();
        if (r.width === 0 || r.height === 0) continue;
        const cs = getComputedStyle(el);
        if (cs.visibility === 'hidden' || cs.display === 'none') continue;
        if (el.closest('[aria-hidden="true"], [inert]')) continue;
        if (r.height < min - 0.5) small.push(describe(el, r));
        if ((r.left < -1 || r.right > vw + 1) && !inVisibleScroller(el)) offscreen.push(describe(el, r));
      }
      return { sideways: document.documentElement.scrollWidth - vw, small, offscreen };
    },
    { selector: CONTROLS, min: MIN },
  );
}

async function phonePage(browser: Browser, touch: boolean) {
  const context = await browser.newContext({
    viewport: VIEWPORT,
    hasTouch: touch,
    isMobile: touch,
    deviceScaleFactor: 1,
    baseURL: test.info().project.use.baseURL,
  });
  return { context, page: await context.newPage() };
}

test.describe('Model Comparison at 390px', () => {
  let jobId = '';

  test.beforeAll(async ({ request }) => {
    test.setTimeout(400_000);
    jobId = await runNestedRefinery(request);
  });

  for (const touch of [false, true]) {
    const pointer = touch ? 'touch' : 'mouse';

    test(`classic shell, ${pointer}: no sideways scroll, 44px controls, Clear All Runs on screen`, async ({
      browser,
    }) => {
      test.setTimeout(240_000);
      const { context, page } = await phonePage(browser, touch);
      await openDashboard(page, jobId, '/dashboard/comparison');
      await expect(page.getByText('Summary Statistics', { exact: true }).first()).toBeVisible({ timeout: 60_000 });

      const result = await audit(page);
      expect(result.sideways, 'page scrolls sideways').toBeLessThanOrEqual(0);
      expect(result.small, 'controls under 44px').toEqual([]);
      expect(result.offscreen, 'controls off screen').toEqual([]);

      // A control in a panel header's badge works on its own: switching Summary
      // Statistics to the heatmap leaves the panel open (it used to sit inside
      // the header's toggle button, so the click collapsed the panel).
      const summaryToggle = page.getByRole('button', { name: 'Summary Statistics', exact: true });
      await expect(summaryToggle).toHaveAttribute('aria-expanded', 'true');
      await page.getByRole('button', { name: 'Heatmap', exact: true }).click();
      await expect(summaryToggle).toHaveAttribute('aria-expanded', 'true');
      await page.getByRole('button', { name: 'Table', exact: true }).click();
      await expect(summaryToggle).toHaveAttribute('aria-expanded', 'true');

      // At phone width the header's run actions live in the Results menu.
      const trigger = page.getByRole('button', { name: 'Results', exact: true });
      await expect(trigger).toBeVisible();
      await trigger.click();
      const clear = page.getByRole('button', { name: /Clear All Runs/ });
      await expect(clear).toBeVisible();
      await expect
        .poll(async () => {
          const box = await clear.boundingBox();
          return box ? box.x >= 0 && box.x + box.width <= VIEWPORT.width && box.height >= MIN : false;
        })
        .toBe(true);
      await context.close();
    });

    test(`Spatial Hub, ${pointer}: no sideways scroll, 44px controls, rail fades on the hidden side`, async ({
      browser,
    }) => {
      test.setTimeout(240_000);
      const { context, page } = await phonePage(browser, touch);
      await openDashboard(page, jobId, '/?section=comparison');
      await expect(page.getByRole('button', { name: 'Back to hub' })).toBeVisible({ timeout: 60_000 });
      await expect(page.getByText('Summary Statistics', { exact: true }).first()).toBeVisible({ timeout: 60_000 });

      const result = await audit(page);
      expect(result.sideways, 'page scrolls sideways').toBeLessThanOrEqual(0);
      expect(result.small, 'controls under 44px').toEqual([]);
      expect(result.offscreen, 'controls off screen').toEqual([]);

      // The HUD's last buttons are on screen (they used to sit past the right edge).
      for (const name of ['Keyboard shortcuts', 'Getting started', 'Settings']) {
        const box = await page.getByRole('button', { name, exact: true }).boundingBox();
        expect(box, name).not.toBeNull();
        expect(box!.x + box!.width, name).toBeLessThanOrEqual(VIEWPORT.width);
      }

      // The rail holds more stations than fit; it fades only where some are hidden.
      const rail = page.getByRole('navigation', { name: /stations/ });
      await rail.evaluate((el) => {
        el.scrollLeft = 0;
      });
      await expect(rail).toHaveAttribute('data-fade', 'end');
      await rail.evaluate((el) => {
        el.scrollLeft = el.scrollWidth;
      });
      await expect(rail).toHaveAttribute('data-fade', 'start');
      expect(await rail.evaluate((el) => getComputedStyle(el).maskImage)).toContain('linear-gradient');
      await context.close();
    });
  }
});
