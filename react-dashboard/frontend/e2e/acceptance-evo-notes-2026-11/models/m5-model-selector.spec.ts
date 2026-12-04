import { test, expect } from '@playwright/test';
import { modelSelect, openModelDetails, runRefineryJob } from './modelsRun';

/**
 * M5: viewing single / grouped / pooled / global models.
 *
 * A global fit of one model over two countries with walk-forward validation
 * offers the per-country entries and the pooled entry, plus one extra entry per
 * country whose id is the same workflow with " | linear_reg" appended. Those
 * extra entries come from the CV rows being keyed differently from the fit
 * rows; they have no outputs and no coefficients. Done when each model/group
 * appears once in the selector.
 */
test.describe('models M5 model selector', () => {
  test('a global fit lists each model and group once', async ({ page }) => {
    test.setTimeout(300_000);
    const jobId = await runRefineryJob(page.request, {
      countries: ['Algeria', 'Denmark'],
      fitMode: 'global',
      walkForwardCv: true,
    });
    await openModelDetails(page, jobId);

    const values = await modelSelect(page).locator('option').evaluateAll((opts) =>
      opts.map((o) => (o as HTMLOptionElement).value),
    );
    expect(values.length).toBeGreaterThan(0);

    const split = (v: string) => {
      const [id, group = ''] = v.split('::');
      return { id, group };
    };
    const keys = new Set(values);
    const duplicates = values.filter((v) => {
      const { id, group } = split(v);
      const bare = id.split(' | ')[0];
      return bare !== id && (keys.has(group ? `${bare}::${group}` : bare));
    });
    expect(duplicates, `entries duplicating another model id: ${JSON.stringify(values)}`).toEqual([]);
  });
});
