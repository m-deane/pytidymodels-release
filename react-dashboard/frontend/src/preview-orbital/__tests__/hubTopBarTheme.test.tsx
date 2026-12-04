/**
 * U31: the Spatial Hub has one theme control (the menu the classic header
 * has), no label names a preset as unfinished, and the top bar is built so the
 * link back to the classic shell is not pushed off a phone screen.
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';

import { useThemeStore } from '../../store/themeStore';
import { THEME_PRESETS } from '../../theme/presets';
import OrbitalPreviewApp from '../OrbitalPreviewApp';
import { ORBITAL_THEMES } from '../theme/types';
import { useOrbitalTheme } from '../theme/useOrbitalTheme';

vi.mock('../variations/hub', () => ({
  default: () => <div data-testid="stub-hub" />,
}));

beforeEach(() => {
  document.documentElement.removeAttribute('data-orbital-theme');
  document.documentElement.removeAttribute('data-theme-preset');
  useOrbitalTheme.setState({ theme: 'ayuemerald', goldHighlights: false });
  useThemeStore.setState({ presetId: 'dark', theme: 'dark', presetLocked: false });
});

afterEach(() => cleanup());

async function renderHub() {
  render(<OrbitalPreviewApp />);
  await act(async () => {});
  return screen.getByTestId('hub-top-bar');
}

describe('hub top bar', () => {
  it('has exactly one theme control', async () => {
    const bar = await renderHub();
    expect(within(bar).getAllByRole('button', { name: /^Colour palette:/ })).toHaveLength(1);
    // The palette row, the preset row and the gold pill are gone from the bar.
    expect(within(bar).queryByRole('radiogroup')).not.toBeInTheDocument();
    expect(within(bar).queryByRole('radio')).not.toBeInTheDocument();
    expect(within(bar).queryByRole('button', { name: 'Gold highlights' })).not.toBeInTheDocument();
    expect(within(bar).queryByRole('button', { name: 'Appearance' })).not.toBeInTheDocument();
  });

  it('the one menu holds every palette, every preset and the gold option', async () => {
    const bar = await renderHub();
    fireEvent.click(within(bar).getByRole('button', { name: /^Colour palette:/ }));
    const menu = within(bar).getByRole('menu', { name: 'Colour palette' });
    const names = within(menu)
      .getAllByRole('menuitemradio')
      .map((item) => item.textContent);
    expect(names).toEqual([...ORBITAL_THEMES.map((t) => t.name), ...THEME_PRESETS.map((p) => p.label)]);
    expect(within(menu).getByRole('menuitemcheckbox', { name: 'Gold highlights' })).toBeInTheDocument();
  });

  it('choosing a preset in the menu applies it', async () => {
    const bar = await renderHub();
    fireEvent.click(within(bar).getByRole('button', { name: /^Colour palette:/ }));
    fireEvent.click(within(bar).getByTestId('theme-preset-light'));
    await act(async () => {});
    expect(document.documentElement.getAttribute('data-theme-preset')).toBe('light');
    expect(within(bar).getByRole('button', { name: 'Colour palette: Light' })).toBeInTheDocument();
  });

  it('no preset is labelled as pending or unfinished', () => {
    for (const preset of THEME_PRESETS) expect(preset.label).not.toMatch(/pending|confirm|todo|draft/i);
    expect(THEME_PRESETS.map((p) => p.label)).toEqual(['Dark', 'Light', 'BP']);
  });

  it('the title shrinks before the controls, so the link to classic stays on screen', async () => {
    const bar = await renderHub();
    const link = within(bar).getByRole('link', { name: /Classic/ });
    expect(link).toHaveClass('shrink-0', 'whitespace-nowrap');
    expect(link.parentElement).toHaveClass('shrink-0');
    const title = within(bar).getByText(/Tidymodels Studio/);
    expect(title).toHaveClass('min-w-0', 'truncate');
  });
});

describe('hub toolbar', () => {
  it('has no second theme toggle', () => {
    const source = readFileSync(resolve(__dirname, '../hud/OrbitalHud.tsx'), 'utf8');
    expect(source).not.toMatch(/toggleTheme/);
    expect(source).not.toMatch(/aria-label="Light theme"/);
  });
});
