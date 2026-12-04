import path from 'node:path';
import { expect, test, type Locator, type Page } from '@playwright/test';

import { FIXTURES, goToBuild, uploadCsv } from './helpers';

/**
 * Report 08 section 4 / row 7, task T4: from a freshly loaded dataset to an
 * ENABLED Start with two models (Linear Regression, seeded, plus Random Forest
 * added from the gallery), tuning on with method Bayesian optimisation, and
 * time-series cross-validation on, on iPad landscape. Every click, tap, fill
 * and key press counts as one action. Each path uses the fewest actions the
 * current UI allows. The builder has one layout, so there is one gallery path
 * and one quick-add path.
 *
 * Measured on fixture long_ts.csv (600 daily rows):
 *   Gallery = 4: Add model; fill gallery search; tap Add Random Forest (the
 *     sheet closes itself); tap the Tuning switch (it writes method bayes).
 * Time-series CV is already on by default and the Tuning switch already
 * selects Bayesian optimisation, so neither costs an action today. The
 * Recommended gallery filter hides Random Forest, so the search (2 actions)
 * is the cheapest way to reach it; the category select would take 3.
 */
const BASELINE_GALLERY = 4;
/**
 * Short path: the one-tap quick-add chip for Random Forest in the Model
 * headline replaces the gallery trip, so the path is chip + Tuning switch.
 * Within the 10 budget.
 */
const AFTER_QUICK_ADD = 2;

test.use({
  viewport: { width: 1366, height: 1024 },
  hasTouch: true,
  isMobile: true,
  deviceScaleFactor: 2,
});

const LONG_TS = path.join(path.dirname(FIXTURES.miniTs), 'long_ts.csv');

class Counter {
  n = 0;
  readonly log: string[] = [];
  private note(what: string): void {
    this.n += 1;
    this.log.push(`${this.n}. ${what}`);
  }
  async tap(loc: Locator, what: string): Promise<void> {
    this.note(`tap ${what}`);
    await loc.tap();
  }
  async fill(loc: Locator, value: string, what: string): Promise<void> {
    this.note(`fill ${what}`);
    await loc.fill(value);
  }
  async press(loc: Locator, key: string, what: string): Promise<void> {
    this.note(`press ${key} in ${what}`);
    await loc.press(key);
  }
}

interface BuilderState {
  models: Array<{ type: string; enabled: boolean }>;
  tuningMethod: string;
  cvEnabled: boolean;
  splitType: string;
  outcome: string | null;
}

async function builderState(page: Page): Promise<BuilderState> {
  return page.evaluate(() => {
    const raw = localStorage.getItem('workflow-storage');
    const parsed = raw ? JSON.parse(raw) : {};
    const s = parsed.state ?? parsed;
    return {
      models: (s.models ?? []).map((m: { type: string; enabled: boolean }) => ({ type: m.type, enabled: m.enabled })),
      tuningMethod: s.workflowSetConfig?.tuningMethod,
      cvEnabled: s.timeSeriesSplitConfig?.cvEnabled,
      splitType: s.timeSeriesSplitConfig?.splitType,
      outcome: s.dataConfig?.outcomeColumn ?? null,
    };
  });
}

async function openBuilder(page: Page): Promise<void> {
  await uploadCsv(page, LONG_TS);
  await goToBuild(page);
  await expect(page.getByTestId('headline-add-model')).toBeVisible({ timeout: 30_000 });
  // Seeded state before any counted action: one model, tuning off, CV on.
  await expect.poll(async () => (await builderState(page)).outcome, { timeout: 30_000 }).toBe('y');
  const before = await builderState(page);
  expect(before.models.map((m) => m.type)).toEqual(['linear_reg']);
  // No level control is offered: the builder has one layout.
  await expect(page.getByTestId('depth-picker')).toHaveCount(0);
}

async function addRandomForestFromGallery(page: Page, c: Counter): Promise<void> {
  const dialog = page.getByRole('dialog', { name: /add a model/i });
  await expect(dialog).toBeVisible();
  await c.fill(dialog.getByLabel('Search models'), 'Random Forest', 'gallery search "Random Forest"');
  await c.tap(dialog.getByRole('button', { name: /^Add Random Forest/ }).first(), 'Add Random Forest');
  await expect(dialog).toBeHidden();
}

async function expectStartEnabled(page: Page): Promise<void> {
  const start = page.getByRole('button', { name: /start workflow/i });
  await expect(start).toBeVisible();
  await expect(start).toBeEnabled();
  await expect(start).not.toHaveAttribute('aria-disabled', 'true');
}

async function expectGoalState(page: Page): Promise<void> {
  await expect
    .poll(async () => {
      const s = await builderState(page);
      return {
        types: s.models.filter((m) => m.enabled).map((m) => m.type).sort(),
        tuningMethod: s.tuningMethod,
        cvEnabled: s.cvEnabled,
        splitType: s.splitType,
      };
    })
    .toEqual({
      types: ['linear_reg', 'rand_forest'],
      tuningMethod: 'bayes',
      cvEnabled: true,
      splitType: 'time',
    });
  await expectStartEnabled(page);
}

test.describe('T4 multi-model tuning tap count (iPad landscape)', () => {
  test('gallery path', async ({ page }) => {
    await openBuilder(page);
    const c = new Counter();
    await c.tap(page.getByTestId('headline-add-model'), 'Add model (Model headline)');
    await addRandomForestFromGallery(page, c);
    await c.tap(page.getByRole('switch', { name: 'Enable hyperparameter tuning' }), 'Tuning switch (writes method bayes)');
    console.log(`T4 GALLERY ${c.n}\n${c.log.join('\n')}`);
    await expectGoalState(page);
    await expect(page.getByTestId('tuning-headline')).toContainText('Bayesian optimisation');
    expect(c.n).toBe(BASELINE_GALLERY);
  });

  test('quick-add chip', async ({ page }) => {
    expect(AFTER_QUICK_ADD).toBeLessThanOrEqual(10);
    expect(AFTER_QUICK_ADD).toBeLessThan(BASELINE_GALLERY);
    await openBuilder(page);
    const c = new Counter();
    await c.tap(page.getByTestId('headline-quick-add-model-rand_forest'), 'Quick add Random Forest (Model headline)');
    await c.tap(page.getByRole('switch', { name: 'Enable hyperparameter tuning' }), 'Tuning switch (writes method bayes)');
    console.log(`T4 QUICK ${c.n}\n${c.log.join('\n')}`);
    await expectGoalState(page);
    await expect(page.getByTestId('tuning-headline')).toContainText('Bayesian optimisation');
    expect(c.n).toBe(AFTER_QUICK_ADD);
  });
});
