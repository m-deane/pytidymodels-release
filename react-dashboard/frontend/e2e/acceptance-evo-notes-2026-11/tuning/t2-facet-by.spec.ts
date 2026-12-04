import { expect, test, type Locator, type Page } from '@playwright/test';

import { TWO_TREE_MODELS, mainChartCard, openTuning, runTuningJob } from './tuningRun';

/**
 * T2: the Tuning chart can be faceted by group, by model type and by workflow.
 * A "Facet by" control offers the three dimensions; choosing one splits the
 * main chart into one labelled panel per level present in the run.
 *
 * Real run: refinery_margins.csv for Norway + Germany, nested fit, rand_forest
 * and boost_tree both tuning `trees` (so every workflow has values for the
 * plotted parameter). The landscape reports `model` only on the per-group rows,
 * so the model-type facet must still find both model types.
 */

const WORKFLOWS = ['formula_1_rand_forest', 'formula_1_boost_tree'];
const MODEL_TYPES = ['rand_forest', 'boost_tree'];
const GROUPS = ['Germany', 'Norway'];

function facetControl(page: Page): Locator {
  return page.getByRole('combobox', { name: /facet/i });
}

/** Cartesian subplots across every Plotly figure inside the chart card. */
async function panelCount(card: Locator): Promise<number> {
  return card.evaluate((root) => {
    let total = 0;
    for (const gd of Array.from(root.querySelectorAll('.js-plotly-plot'))) {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const subplots = (gd as any)._fullLayout?._subplots?.cartesian;
      total += Array.isArray(subplots) ? subplots.length : 0;
    }
    return total;
  });
}

/** Text in the chart card, SVG annotations and titles included. */
async function cardText(card: Locator): Promise<string> {
  return card.evaluate((root) => root.textContent ?? '');
}

/** A level label that is not merely the tail of a longer identifier. */
function labelPattern(level: string): RegExp {
  return new RegExp(`(?<![\\w])${level}(?![\\w])`);
}

async function chooseFacet(page: Page, card: Locator, option: RegExp, levels: string[]) {
  const control = facetControl(page);
  const value = await control.locator('option').filter({ hasText: option }).first().getAttribute('value');
  expect(value, `facet control has no option matching ${option}`).not.toBeNull();
  await control.selectOption(value as string);
  await expect.poll(() => panelCount(card), { timeout: 15_000 }).toBeGreaterThanOrEqual(levels.length);
  const text = await cardText(card);
  for (const level of levels) {
    expect(text, `no panel labelled "${level}" after faceting by ${option}`).toMatch(labelPattern(level));
  }
}

test.describe('T2 tuning charts facet by group, model type and workflow', () => {
  test.setTimeout(300_000);

  test('facet control splits the tuning chart into one labelled panel per level', async ({ page, request }) => {
    const jobId = await runTuningJob(request, {
      countries: ['Norway', 'Germany'],
      fitMode: 'nested',
      models: TWO_TREE_MODELS,
    });
    await openTuning(page, jobId, 'light');

    const card = mainChartCard(page);
    await expect(card).toBeVisible();
    await page.getByRole('combobox', { name: 'Parameter to plot' }).selectOption('trees');

    const control = facetControl(page);
    await expect(control, 'no "Facet by" control on the Tuning tab').toBeVisible({ timeout: 10_000 });
    const options = (await control.locator('option').allTextContents()).join(' | ');
    expect(options).toMatch(/workflow/i);
    expect(options).toMatch(/model/i);
    expect(options).toMatch(/group/i);

    await chooseFacet(page, card, /workflow/i, WORKFLOWS);
    await chooseFacet(page, card, /model/i, MODEL_TYPES);
    await chooseFacet(page, card, /group/i, GROUPS);
  });
});
