/**
 * U9: a status token used as text has a text-safe twin (`--success-text`,
 * `--warning-text`, `--destructive-text`, `--error-text`, `--info-text`),
 * defined once in index.css from the theme's status token and its body text
 * colour. Each reaches 4.5:1 on every surface of every theme, palette and
 * preset; the plain status tokens do not.
 */
import { readFileSync } from 'node:fs';
import { resolve as resolvePath } from 'node:path';
import { describe, expect, it } from 'vitest';

import {
  SURFACE_TOKENS,
  contrast,
  mix,
  resolveColor,
  themeStates,
  tokenColor,
} from '../../test/__tests__/themeContrast';
import { STATUS_TEXT } from '../statusColors';

const SRC = resolvePath(__dirname, '../..');
const TEXT_TOKENS = ['--success-text', '--warning-text', '--destructive-text', '--error-text', '--info-text'] as const;
/** The status token each text token is derived from. */
const SOURCE: Record<(typeof TEXT_TOKENS)[number], string> = {
  '--success-text': '--success',
  '--warning-text': '--warning',
  '--destructive-text': '--destructive',
  '--error-text': '--destructive',
  '--info-text': '--info',
};

describe('text-safe status tokens', () => {
  it.each(TEXT_TOKENS)('%s is at least 4.5:1 on every surface of every theme', (token) => {
    const failures: string[] = [];
    for (const state of themeStates()) {
      const text = resolveColor(state.tokens, `var(${token})`);
      for (const surface of SURFACE_TOKENS) {
        const ratio = contrast(text, tokenColor(state.tokens, surface));
        if (ratio < 4.5) failures.push(`${state.name} on ${surface}: ${ratio.toFixed(2)}`);
      }
    }
    expect(failures).toEqual([]);
  });

  it.each(TEXT_TOKENS)('%s is at least 4.5:1 on a 20%% tint of its own status colour', (token) => {
    const failures: string[] = [];
    for (const state of themeStates()) {
      const text = resolveColor(state.tokens, `var(${token})`);
      const status = tokenColor(state.tokens, SOURCE[token]);
      for (const surface of SURFACE_TOKENS) {
        const tint = mix(status, tokenColor(state.tokens, surface), 0.2);
        const ratio = contrast(text, tint);
        if (ratio < 4.5) failures.push(`${state.name} on tinted ${surface}: ${ratio.toFixed(2)}`);
      }
    }
    expect(failures).toEqual([]);
  });

  it('the plain success token fails as text in the light theme, so this test can fail', () => {
    const light = themeStates().find((s) => s.name === 'classic light')!;
    expect(contrast(tokenColor(light.tokens, '--success'), tokenColor(light.tokens, '--surface'))).toBeLessThan(4.5);
  });

  it('is declared once, on every element that sets theme tokens', () => {
    const css = readFileSync(resolvePath(SRC, 'index.css'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    const blocks = [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].filter((m) => /--success-text\s*:/.test(m[2]));
    expect(blocks).toHaveLength(1);
    const selectors = blocks[0][1].split(',').map((s) => s.trim());
    // The classic themes, the presets and the hub palettes each set status
    // tokens on the element that carries their attribute; the text tokens
    // must be worked out again there, or they keep the outer theme's colours.
    expect(selectors).toEqual(
      expect.arrayContaining([':root', '[data-theme]', '[data-theme-preset]', '[data-orbital-theme]']),
    );
    for (const file of ['theme/presets.css', 'preview-orbital/theme/themes.css']) {
      expect(readFileSync(resolvePath(SRC, file), 'utf8')).not.toMatch(/--(success|warning|destructive|error|info)-text\s*:/);
    }
  });

  it('STATUS_TEXT reads the same tokens', () => {
    expect(STATUS_TEXT).toEqual({
      good: 'var(--success-text)',
      fair: 'var(--warning-text)',
      poor: 'var(--destructive-text)',
    });
  });
});
