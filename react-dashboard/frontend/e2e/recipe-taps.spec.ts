import { expect, test, type Locator, type Page } from '@playwright/test';

import { FIXTURES, goToBuild, uploadCsv } from './helpers';

/**
 * Report 08 section 4 / row 7, task T3: add step_lag, step_rolling and a
 * feature-selection step (step_vif) to the recipe and edit one parameter on
 * each, from a loaded dataset, on iPad landscape. Every click, tap, fill and
 * key press counts as one action.
 *
 * BASELINE_ACTIONS (14, measured before the toolbar quick-add existed) = the
 * fewest actions the library path allows (headline Add step,
 * per step: fill the library search, tap the result; close the library;
 * then per step: open it from the pipeline and fill the edited field).
 */
const BASELINE_ACTIONS = 14;
const QUICK_ACTIONS = 7;

test.use({
  viewport: { width: 1366, height: 1024 },
  hasTouch: true,
  isMobile: true,
  deviceScaleFactor: 2,
});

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

function editorField(page: Page, label: string): Locator {
  return page
    .getByTestId('step-editor')
    .locator('div.flex.flex-col', { hasText: label })
    .locator('input')
    .first();
}

async function recipeSteps(page: Page): Promise<Array<{ type: string; params: Record<string, unknown> }>> {
  return page.evaluate(() => {
    const raw = localStorage.getItem('workflow-storage');
    const parsed = raw ? JSON.parse(raw) : {};
    const state = parsed.state ?? parsed;
    return state.recipes[0].steps;
  });
}

async function openBuilder(page: Page): Promise<void> {
  await uploadCsv(page, FIXTURES.miniTs);
  await goToBuild(page);
  await expect(page.getByTestId('headline-add-step')).toBeVisible({ timeout: 30_000 });
}

test.describe('T3 recipe tap count (iPad landscape)', () => {
  test('baseline: search + Enter path', async ({ page }) => {
    await openBuilder(page);
    const c = new Counter();
    await c.tap(page.getByTestId('headline-add-step'), 'Add step (headline)');
    const search = page.getByLabel('Search preprocessing steps');
    await expect(search).toBeVisible();
    for (const [term, addName] of [
      ['Lag Features', /^Add Lag Features step/],
      ['Rolling Statistics', /^Add Rolling Statistics step/],
      ['VIF Filter', /^Add VIF Filter/],
    ] as const) {
      await c.fill(search, term, `search ${term}`);
      await c.tap(page.getByRole('button', { name: addName }).first(), `add ${term}`);
    }
    await c.tap(page.getByRole('button', { name: 'Close step library' }), 'close library');
    const edits: Array<[string, string, string, string]> = [
      ['Lag Features', 'Lag Values', '1,7', 'lags'],
      ['Rolling Statistics', 'Window Size', '14', 'window'],
      ['VIF Filter', 'VIF Threshold', '5', 'threshold'],
    ];
    for (const [stepName, label, value, what] of edits) {
      await c.tap(page.getByTestId('recipe-studio').getByText(stepName, { exact: false }).first(), `open ${stepName}`);
      await c.fill(editorField(page, label), value, what);
      if (await page.getByRole('dialog', { name: /step settings/i }).isVisible().catch(() => false)) {
        await c.tap(page.getByRole('button', { name: 'Close inspector' }).first(), 'close inspector');
      }
    }
    console.log(`BASELINE ${c.n}\n${c.log.join('\n')}`);
    const steps = await recipeSteps(page);
    expect(steps.map((s) => s.type)).toEqual(expect.arrayContaining(['step_lag', 'step_rolling', 'step_vif']));
    expect(c.n).toBe(BASELINE_ACTIONS);
  });

  test('one-tap Add: strictly fewer actions than the baseline', async ({ page }) => {
    await openBuilder(page);
    const c = new Counter();
    await c.tap(page.getByTestId('headline-add-step'), 'Add step (headline)');
    const edits: Array<[string, string, string, string]> = [
      ['step_lag', 'Lag Values', '1,7', 'lags'],
      ['step_rolling', 'Window Size', '14', 'window'],
      ['step_vif', 'VIF Threshold', '5', 'threshold'],
    ];
    for (const [type, label, value, what] of edits) {
      await c.tap(page.getByTestId(`toolbar-quick-add-${type}`), `quick add ${type}`);
      await c.fill(editorField(page, label), value, what);
      const close = page.getByRole('button', { name: 'Close inspector' }).first();
      if (await page.getByRole('dialog', { name: /step settings/i }).isVisible().catch(() => false)) {
        await c.tap(close, 'close inspector');
      }
    }
    console.log(`QUICKADD ${c.n}\n${c.log.join('\n')}`);
    const steps = await recipeSteps(page);
    expect(steps.map((s) => s.type)).toEqual(expect.arrayContaining(['step_lag', 'step_rolling', 'step_vif']));
    expect(steps.find((s) => s.type === 'step_lag')?.params.lags).toBe('1,7');
    expect(c.n).toBeLessThan(BASELINE_ACTIONS);
    expect(c.n).toBe(QUICK_ACTIONS);
  });
});
