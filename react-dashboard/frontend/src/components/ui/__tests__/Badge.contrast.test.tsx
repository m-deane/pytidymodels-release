/**
 * U36: badge text passes 4.5:1 at 12px in every theme. The ratios are computed
 * from the tokens in the stylesheets and the colour recipe in the rendered
 * class, so a palette change or a recipe change that breaks them fails here.
 */
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';

import { describe, it, expect } from 'vitest';
import { cleanup, render } from '@testing-library/react';
import '@testing-library/jest-dom';

import { SURFACE_TOKENS, contrast, mix, resolveColor, themeStates, tokenColor } from '../../../test/__tests__/themeContrast';
import { Badge, type BadgeProps } from '../Badge';

const TINTED: Array<NonNullable<BadgeProps['variant']>> = ['success', 'warning', 'error', 'info', 'secondary'];

/** A status token's text-safe twin: `--success` -> `--success-text`. */
const TEXT_CLASS = String.raw`text-\[(var\((--[\w-]+)-text\)|color-mix\(in_srgb,var\((--[\w-]+)\)_\d+%,var\(--on-surface\)\))\]`;

/** A Tailwind arbitrary colour value as CSS (`_` stands for a space). */
const cssValue = (classValue: string) => classValue.replace(/_/g, ' ').replace(/,(?! )/g, ', ');

/** The recipe a tinted badge is painted with, read off the rendered class. */
function recipeOf(variant: NonNullable<BadgeProps['variant']>) {
  const { container } = render(<Badge variant={variant}>Completed</Badge>);
  const cls = container.firstElementChild?.className ?? '';
  cleanup();
  const bg = /(?:^|\s)bg-\[color-mix\(in_srgb,var\((--[\w-]+)\)_(\d+)%,transparent\)\]/.exec(cls);
  const text = new RegExp(`(?:^|\\s)${TEXT_CLASS}`).exec(cls);
  if (!bg || !text) throw new Error(`Unexpected ${variant} badge class: ${cls}`);
  return {
    cls,
    tintToken: bg[1],
    tint: Number(bg[2]) / 100,
    /** The status token the text colour is made from. */
    textToken: text[2] ?? text[3],
    /** The text colour as a CSS value. */
    text: cssValue(text[1]),
  };
}

describe('Badge contrast', () => {
  it.each(TINTED)('%s text is at least 4.5:1 on its tint in every theme and on every surface', (variant) => {
    const recipe = recipeOf(variant);
    expect(recipe.textToken).toBe(recipe.tintToken);
    const failures: string[] = [];
    for (const state of themeStates()) {
      const hue = tokenColor(state.tokens, recipe.tintToken);
      const text = resolveColor(state.tokens, recipe.text);
      for (const surface of SURFACE_TOKENS) {
        const background = mix(hue, tokenColor(state.tokens, surface), recipe.tint);
        const ratio = contrast(text, background);
        if (ratio < 4.5) failures.push(`${state.name} on ${surface}: ${ratio.toFixed(2)}`);
      }
    }
    expect(failures).toEqual([]);
  });

  it('the old recipe (the status colour on a 20% tint of itself) fails, so this test can fail', () => {
    const worst = Math.min(
      ...themeStates().flatMap((state) => {
        const hue = tokenColor(state.tokens, '--success');
        return SURFACE_TOKENS.map((surface) => contrast(hue, mix(hue, tokenColor(state.tokens, surface), 0.2)));
      }),
    );
    expect(worst).toBeLessThan(4.5);
  });

  it('badge text is 12px at the smallest size', () => {
    const { container } = render(<Badge size="sm">x</Badge>);
    expect(container.firstElementChild).toHaveClass('text-xs');
  });
});

describe('inline copies of the badge style', () => {
  function sources(dir: string): string[] {
    return readdirSync(dir).flatMap((name) => {
      const path = join(dir, name);
      if (statSync(path).isDirectory()) return name === '__tests__' ? [] : sources(path);
      return /\.tsx$/.test(name) ? [path] : [];
    });
  }

  it('no component paints a status colour as text on a tint of the same colour', () => {
    const old =
      /bg-\[color-mix\(in_srgb,var\(--(success|warning|info|destructive|series-4)\)_\d+%,transparent\)\] text-\[var\(--\1\)\]/;
    const offenders = sources(resolve(__dirname, '../../..')).filter((file) => old.test(readFileSync(file, 'utf8')));
    expect(offenders).toEqual([]);
  });

  it('every inline tinted badge passes 4.5:1 with the recipe it uses', () => {
    const recipe = new RegExp(
      String.raw`bg-\[color-mix\(in_srgb,var\((--[\w-]+)\)_(\d+)%,transparent\)\] ${TEXT_CLASS}`,
      'g',
    );
    const states = themeStates();
    const failures: string[] = [];
    let seen = 0;
    for (const file of sources(resolve(__dirname, '../../..'))) {
      for (const match of readFileSync(file, 'utf8').matchAll(recipe)) {
        // Text made from another colour than the tint is not this recipe.
        if ((match[4] ?? match[5]) !== match[1]) continue;
        seen += 1;
        for (const state of states) {
          const hue = tokenColor(state.tokens, match[1]);
          const text = resolveColor(state.tokens, cssValue(match[3]));
          for (const surface of SURFACE_TOKENS) {
            const ratio = contrast(text, mix(hue, tokenColor(state.tokens, surface), Number(match[2]) / 100));
            if (ratio < 4.5) failures.push(`${file} ${match[1]} ${state.name} ${surface}: ${ratio.toFixed(2)}`);
          }
        }
      }
    }
    expect(seen).toBeGreaterThan(20);
    expect(failures).toEqual([]);
  });

  it('the Feature Selection "heavy" tag is 12px in the body text colour', () => {
    const source = readFileSync(resolve(__dirname, '../../../features/featureSelection/MethodPicker.tsx'), 'utf8');
    const tag = /<span className="([^"]*)">\s*heavy\s*<\/span>/.exec(source);
    expect(tag).not.toBeNull();
    expect(tag?.[1]).toContain('text-xs');
    expect(tag?.[1]).toContain('text-[var(--on-surface)]');
    expect(tag?.[1]).not.toMatch(/text-\[0\.625rem\]/);
  });
});
