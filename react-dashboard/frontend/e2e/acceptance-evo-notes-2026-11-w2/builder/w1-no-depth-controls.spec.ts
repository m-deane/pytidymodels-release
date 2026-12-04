import { test, expect, type Page } from '@playwright/test';
import { goToBuild } from '../../helpers';
import { openBuilderWithPreem, uploadPreem } from './builderSetup';

/**
 * W1: "Remove standard/guided/expert presets and buttons."
 *
 * Today three controls switch the builder between a Guided, a Standard and an
 * Expert layout: the segmented control in the builder header, the
 * "Detail: Guided" chip on the Data tab and the "Set depth" entries of the
 * command palette. The chosen level is stored with the workflow. Done when
 * none of the three is offered and a level stored by an earlier session no
 * longer changes what the builder shows.
 */

/** Names of the controls a user can see and operate in the builder sections. */
async function visibleControls(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const names: string[] = [];
    for (const id of ['recipe', 'model', 'split', 'tuning', 'execute']) {
      const root = document.getElementById(`section-${id}`);
      if (!root) continue;
      for (const el of Array.from(root.querySelectorAll<HTMLElement>('button, input, select, textarea'))) {
        if (el.closest('[inert]')) continue;
        const rect = el.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) continue;
        const label = el.getAttribute('aria-label') || el.textContent?.trim() || el.getAttribute('name') || el.tagName;
        names.push(`${id}: ${label}`);
      }
    }
    return names;
  });
}

test.describe('builder W1 depth presets removed', () => {
  test('no Guided / Standard / Expert control on the Data tab, the header or the command palette', async ({ page }) => {
    test.setTimeout(180_000);
    await uploadPreem(page);
    await expect(page.getByTestId('data-verdict')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('data-depth-chip')).toHaveCount(0);
    await expect(page.getByRole('button', { name: /detail level/i })).toHaveCount(0);

    await goToBuild(page);
    await expect(page.getByTestId('builder-header')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('depth-picker')).toHaveCount(0);
    await expect(page.getByRole('radiogroup', { name: /builder depth/i })).toHaveCount(0);
    for (const label of ['Guided', 'Standard', 'Expert']) {
      await expect(page.getByRole('radio', { name: label, exact: true })).toHaveCount(0);
    }

    await page.keyboard.press('Control+k');
    const palette = page.getByRole('dialog', { name: 'Command palette' });
    await expect(palette).toBeVisible();
    await palette.getByRole('combobox').fill('depth');
    await expect(palette.getByRole('option', { name: /set depth/i })).toHaveCount(0);
  });

  test('a level stored by an earlier session does not change the builder', async ({ page }) => {
    test.setTimeout(180_000);
    await openBuilderWithPreem(page);
    const fresh = await visibleControls(page);
    expect(fresh.length).toBeGreaterThan(0);

    // An earlier session left the builder at the Expert level.
    await page.evaluate(() => {
      const stored = JSON.parse(localStorage.getItem('workflow-storage') ?? '{}');
      stored.state = { ...(stored.state ?? {}), builderDepth: 3 };
      localStorage.setItem('workflow-storage', JSON.stringify(stored));
    });
    await page.reload();
    await expect(page.getByTestId('builder-header')).toBeVisible({ timeout: 30_000 });
    await expect(page.locator('#section-execute')).toBeVisible({ timeout: 30_000 });
    await page.waitForTimeout(1_000);

    expect(await visibleControls(page)).toEqual(fresh);
  });
});
