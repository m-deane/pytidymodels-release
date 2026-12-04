import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeEach, describe, expect, it } from 'vitest';

import { useThemeStore } from '../../store/themeStore';
import { THEME_PRESETS, getPreset } from '../presets';

const css = readFileSync(
  resolve(dirname(fileURLToPath(import.meta.url)), '../presets.css'),
  'utf8',
);

describe('theme presets', () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.removeAttribute('data-theme-preset');
    useThemeStore.setState({ presetId: 'dark', theme: 'dark', presetLocked: false });
  });

  it('registers dark, light, and a pending bp placeholder', () => {
    expect(THEME_PRESETS.map((preset) => preset.id)).toEqual(['dark', 'light', 'bp']);
    const bp = getPreset('bp');
    expect(bp.label).toBe('BP');
    expect(bp.pendingConfirmation).toBe(true);
    expect(bp.mode).toBe('light');
    expect(bp.tokens.background).not.toBe(getPreset('light').tokens.background);
    expect(bp.tokens.primary).not.toMatch(/#059669|#10b981|#047857/i);
  });

  it('keeps each preset background in the CSS token layer', () => {
    for (const preset of THEME_PRESETS) {
      expect(css).toContain(`html[data-theme-preset='${preset.id}']`);
      expect(css).toContain(`--background: ${preset.tokens.background}`);
      expect(css).toContain(`--chart-accent: ${preset.tokens.chartAccent}`);
    }
  });

  it('locks a preset onto the document and restores it from persisted state', () => {
    useThemeStore.getState().setPreset('light');
    expect(document.documentElement.getAttribute('data-theme-preset')).toBe('light');
    expect(document.documentElement.getAttribute('data-theme')).toBe('light');
    expect(useThemeStore.getState().theme).toBe('light');
    expect(useThemeStore.getState().presetLocked).toBe(true);

    useThemeStore.getState().setPreset('bp');
    expect(document.documentElement.getAttribute('data-theme-preset')).toBe('bp');
    const raw = localStorage.getItem('theme-storage');
    expect(raw).toBeTruthy();
    const saved = JSON.parse(raw as string) as { state: { presetId: string; presetLocked: boolean } };
    expect(saved.state.presetId).toBe('bp');
    expect(saved.state.presetLocked).toBe(true);
  });

  it('migrates a legacy light flag to the light preset', async () => {
    localStorage.setItem(
      'theme-storage',
      JSON.stringify({ state: { theme: 'light' }, version: 0 }),
    );
    await useThemeStore.persist.rehydrate();
    const state = useThemeStore.getState();
    expect(state.presetId).toBe('light');
    expect(state.theme).toBe('light');
    expect(state.presetLocked).toBe(true);
    expect(document.documentElement.getAttribute('data-theme-preset')).toBe('light');
  });
});
