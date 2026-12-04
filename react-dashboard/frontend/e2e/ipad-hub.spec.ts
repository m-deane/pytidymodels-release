import { expect, test, type Page } from '@playwright/test';

/**
 * Slice A: Spatial Hub on iPad Pro 12.9 (Safari sizes), shell at `/`.
 * Chromium touch emulation is not WebKit, so a pass here does not replace a
 * device pass; it pins the DOM and CSS contracts the Slice A items change.
 */

const ORIENTATIONS = [
  { name: 'portrait 1024x1366', viewport: { width: 1024, height: 1366 }, portrait: true },
  { name: 'landscape 1366x1024', viewport: { width: 1366, height: 1024 }, portrait: false },
] as const;

/** Open the hub, optionally deep-linked to a station, with the tour dismissed. */
async function openHub(page: Page, search = '') {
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

const backToHub = (page: Page) => page.getByRole('button', { name: 'Back to hub' });

/** Open Comparison, seed a two-model result, and return to the overview. */
async function seedResultAndGoHome(page: Page) {
  await openHub(page, '?section=comparison');
  await expect(page.getByRole('heading', { name: 'No run loaded' })).toBeVisible({ timeout: 30_000 });
  await page.evaluate(() => {
    const seed = (window as unknown as { __seedComparisonResult?: (result: unknown) => void })
      .__seedComparisonResult;
    if (!seed) throw new Error('comparison seed hook is missing');
    seed({
      id: 'e2e-hub',
      name: 'e2e hub run',
      timestamp: new Date(),
      jobId: 'job-e2e-hub',
      isImported: false,
      outputs: [],
      coefficients: [],
      stats: [],
      modelStats: [
        { model_id: 'a | linear', model: 'Hub Linear', wflow_id: 'linear', test_rmse: 1, test_rsq: 0.9 },
        { model_id: 'b | forest', model: 'Hub Forest', wflow_id: 'forest', test_rmse: 2, test_rsq: 0.4 },
      ],
      config: { cvFolds: 0, tuningMethod: 'none', metrics: ['rmse'] },
      filterOptions: {
        workflows: [],
        groups: [],
        models: ['linear', 'forest'],
        modelTypes: [],
        modelGroups: [],
        splits: ['train', 'test'],
        years: [],
        months: [],
      },
    });
  });
  await backToHub(page).tap();
  await expect(backToHub(page)).toHaveCount(0);
  await expect(page.getByText('Top models')).toBeVisible({ timeout: 15_000 });
}

for (const orientation of ORIENTATIONS) {
  test.describe(`spatial hub, ${orientation.name}`, () => {
    test.use({
      viewport: orientation.viewport,
      hasTouch: true,
      isMobile: true,
      deviceScaleFactor: 2,
    });

    test('tapping a pipeline node leaves the overview (H-P0-1, H-P1-16)', async ({ page }) => {
      await openHub(page);
      await expect(page.getByText('Mission Overview')).toBeVisible({ timeout: 30_000 });
      await expect(backToHub(page)).toHaveCount(0);
      await page.getByRole('button', { name: /Stage 3 of 7: Model/ }).tap();
      await expect(backToHub(page)).toBeVisible();
      await expect(page).toHaveURL(/section=build/);
      // H-P1-16: Execute is no longer the stage marked current while on Model.
      await backToHub(page).tap();
      await expect(page.getByText('Mission Overview')).toBeVisible();
      const pending = await page.evaluate(() => {
        const nodes = Array.from(document.querySelectorAll('[data-orbital-pipeline] button'));
        return nodes
          .filter((n) => n.getAttribute('aria-current') === 'step')
          .map((n) => n.getAttribute('aria-label') ?? '');
      });
      expect(pending.join('|')).toContain('Model');
      expect(pending.join('|')).not.toContain('Execute');
    });

    test('a ResultsGlance row and Compare all leave the overview; Compare all is 44px (H-P0-1, H-P0-2)', async ({
      page,
    }) => {
      await seedResultAndGoHome(page);

      const compareAll = page.getByRole('button', { name: 'Compare all' });
      const box = await compareAll.boundingBox();
      expect(box?.height ?? 0).toBeGreaterThanOrEqual(43.5);

      await page.getByRole('button', { name: /Open model details/ }).first().tap();
      await expect(backToHub(page)).toBeVisible();
      await expect(page.locator('nav[aria-label$="stations"] [aria-current="page"]')).toHaveText(
        'Model Details',
      );

      await backToHub(page).tap();
      await expect(page.getByText('Top models')).toBeVisible();
      await compareAll.tap();
      await expect(backToHub(page)).toBeVisible();
      await expect(page.locator('nav[aria-label$="stations"] [aria-current="page"]')).toHaveText(
        'Model Comparison',
      );
    });

    test('Back to hub and every jump-rail button are at least 44px (H-P0-4)', async ({ page }) => {
      await openHub(page, '?section=whatif');
      await expect(backToHub(page)).toBeVisible({ timeout: 30_000 });
      const back = await backToHub(page).boundingBox();
      expect(back?.height ?? 0).toBeGreaterThanOrEqual(43.5);
      const rail = page.locator('nav[aria-label$="stations"] button');
      expect(await rail.count()).toBeGreaterThan(1);
      const heights = await rail.evaluateAll((els) =>
        els.map((el) => el.getBoundingClientRect().height),
      );
      for (const h of heights) expect(h).toBeGreaterThanOrEqual(43.5);
    });

    if (orientation.portrait) {
      test('the focus bar is one row in portrait (H-P1-10)', async ({ page }) => {
        await openHub(page, '?section=whatif');
        await expect(backToHub(page)).toBeVisible({ timeout: 30_000 });
        const centres = await page.evaluate(() => {
          const back = Array.from(document.querySelectorAll('button')).find(
            (b) => (b.textContent || '').trim() === 'Back to hub',
          );
          const rail = document.querySelector('nav[aria-label$="stations"]');
          const mid = (el: Element | null | undefined) => {
            const r = el?.getBoundingClientRect();
            return r ? r.top + r.height / 2 : NaN;
          };
          const railButtons = Array.from(rail?.querySelectorAll('button') ?? []);
          return { back: mid(back), rail: mid(rail), buttons: railButtons.map(mid) };
        });
        expect(Math.abs(centres.back - centres.rail)).toBeLessThanOrEqual(4);
        for (const c of centres.buttons) expect(Math.abs(c - centres.back)).toBeLessThanOrEqual(4);
      });
    }

    test('browser back from a focused station returns to the overview (H-P1-9)', async ({ page }) => {
      await openHub(page);
      await expect(page.getByText('Mission Overview')).toBeVisible({ timeout: 30_000 });
      await page.getByRole('button', { name: /Inspect the series/ }).tap();
      await expect(backToHub(page)).toBeVisible();
      await expect(page).toHaveURL(/section=exploration/);
      await page.goBack();
      await expect(page.getByText('Mission Overview')).toBeVisible();
      await expect(backToHub(page)).toHaveCount(0);
      await expect(page).not.toHaveURL(/section=/);
    });

    test('the sticky Leaderboard header sits at the top of the focus surface (H-P1-14)', async ({
      page,
    }) => {
      await openHub(page, '?section=comparison');
      await expect(page.getByRole('heading', { name: 'No run loaded' })).toBeVisible({ timeout: 30_000 });
      await page.evaluate(() => {
        const seed = (window as unknown as { __seedComparisonResult?: (result: unknown) => void })
          .__seedComparisonResult;
        if (!seed) throw new Error('comparison seed hook is missing');
        seed({
          id: 'e2e-hub-lb',
          name: 'e2e leaderboard',
          timestamp: new Date(),
          jobId: 'job-e2e-lb',
          isImported: false,
          outputs: [],
          coefficients: [],
          stats: [],
          modelStats: [
            { model_id: 'a | linear', model: 'LB Linear', wflow_id: 'linear', test_rmse: 1, test_rsq: 0.9 },
            { model_id: 'b | forest', model: 'LB Forest', wflow_id: 'forest', test_rmse: 2, test_rsq: 0.4 },
          ],
          config: { cvFolds: 0, tuningMethod: 'none', metrics: ['rmse'] },
          filterOptions: {
            workflows: [],
            groups: [],
            models: ['linear', 'forest'],
            modelTypes: [],
            modelGroups: [],
            splits: ['train', 'test'],
            years: [],
            months: [],
          },
        });
      });
      // The leaderboard is a card of the Compare section opened above.
      const heading = page.getByRole('heading', { name: 'Model Leaderboard' });
      await expect(heading).toBeVisible({ timeout: 30_000 });
      // The header carries `top: var(--chrome-header)`. Inside the hub scrollport the
      // token resolves to 0px (Classic: 52px), so it pins at the surface's top edge.
      // The header overrides the card-header's `position: relative`, so it does pin.
      const offsets = await heading.evaluate((el) => {
        const scroller = el.closest('[data-scroll-root]') as HTMLElement | null;
        let node: HTMLElement | null = el as HTMLElement;
        while (node && getComputedStyle(node).top === 'auto') node = node.parentElement;
        return {
          token: scroller ? getComputedStyle(scroller).getPropertyValue('--chrome-header').trim() : null,
          top: node ? getComputedStyle(node).top : null,
          position: node ? getComputedStyle(node).position : null,
        };
      });
      expect(offsets).toEqual({ token: '0px', top: '0px', position: 'sticky' });
    });

    test('no requestAnimationFrame runs after 10s idle in the overview (H-P0-3)', async ({ page }) => {
      test.setTimeout(90_000);
      await page.addInitScript(() => {
        const w = window as unknown as { __rafRuns: number; __rafCalls: number };
        w.__rafRuns = 0;
        w.__rafCalls = 0;
        const native = window.requestAnimationFrame.bind(window);
        window.requestAnimationFrame = (cb: FrameRequestCallback) => {
          w.__rafCalls += 1;
          return native((t) => {
            w.__rafRuns += 1;
            cb(t);
          });
        };
      });
      await openHub(page);
      await expect(page.getByText('Mission Overview')).toBeVisible({ timeout: 30_000 });
      // The scene chunk loads lazily and IdleTicker keeps drawing for ~8s after the
      // last input, so sample successive 2s windows (with no input from the test)
      // until one is silent, then require the next window to stay silent too.
      const sample = async () => {
        await page.evaluate(() => {
          const w = window as unknown as { __rafRuns: number; __rafCalls: number };
          w.__rafRuns = 0;
          w.__rafCalls = 0;
        });
        await page.waitForTimeout(2_000);
        return page.evaluate(() => {
          const w = window as unknown as { __rafRuns: number; __rafCalls: number };
          return { runs: w.__rafRuns, calls: w.__rafCalls };
        });
      };
      let counts = await sample();
      for (let i = 0; i < 12 && (counts.runs > 0 || counts.calls > 0); i += 1) {
        counts = await sample();
      }
      await page.waitForTimeout(2_000);
      counts = await sample();
      expect(counts).toEqual({ runs: 0, calls: 0 });
    });
  });
}
