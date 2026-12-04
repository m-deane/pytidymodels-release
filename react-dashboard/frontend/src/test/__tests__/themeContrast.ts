/**
 * Test helper: read the app's real theme tokens out of its stylesheets and
 * compute WCAG contrast from them, so a contrast test fails when a palette or
 * a component's colour recipe changes.
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const SRC = resolve(__dirname, '../..');

export type Rgb = [number, number, number];
export type Tokens = Record<string, string>;

/** One state the app can be in: a name and the tokens in force. */
export interface ThemeState {
  name: string;
  tokens: Tokens;
}

function declarationsOf(file: string, selector: string): Tokens {
  const css = readFileSync(resolve(SRC, file), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
  const out: Tokens = {};
  let found = false;
  for (const match of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selectors = match[1].split(',').map((s) => s.trim().split(/\s+/).pop());
    if (!selectors.includes(selector)) continue;
    found = true;
    for (const decl of match[2].matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) out[decl[1]] = decl[2].trim();
  }
  if (!found) throw new Error(`No ${selector} block in ${file}`);
  return out;
}

/**
 * Every theme state a page can render in: the classic dark and light themes,
 * the three presets laid over them, and the five Spatial Hub palettes.
 */
export function themeStates(): ThemeState[] {
  const dark = declarationsOf('index.css', ':root');
  const light = { ...dark, ...declarationsOf('index.css', "[data-theme='light']") };
  const preset = (name: string) => declarationsOf('theme/presets.css', `html[data-theme-preset='${name}']`);
  const palette = (name: string) =>
    declarationsOf('preview-orbital/theme/themes.css', `[data-orbital-theme='${name}']`);
  return [
    { name: 'classic dark', tokens: dark },
    { name: 'classic light', tokens: light },
    { name: 'preset dark', tokens: { ...dark, ...preset('dark') } },
    { name: 'preset light', tokens: { ...light, ...preset('light') } },
    { name: 'preset bp', tokens: { ...light, ...preset('bp') } },
    ...['ayuemerald', 'ayuowl', 'light', 'mono', 'nightowl'].map((name) => ({
      name: `hub ${name}`,
      tokens: { ...dark, ...palette(name) },
    })),
  ];
}

/** Resolve a token to a hex colour, following var() references. */
export function tokenColor(tokens: Tokens, name: string): Rgb {
  let value = tokens[name];
  for (let hop = 0; hop < 8 && value; hop += 1) {
    const ref = /^var\((--[\w-]+)\)$/.exec(value);
    if (!ref) break;
    value = tokens[ref[1]];
  }
  const hex = /^#([0-9a-f]{6})$/i.exec(value ?? '');
  if (!hex) throw new Error(`Token ${name} is not a 6-digit hex colour: ${value}`);
  const n = parseInt(hex[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/**
 * Resolve a CSS colour value against a theme's tokens: a hex colour, a
 * `var(--token)`, or `color-mix(in srgb, <colour> N%, <colour>)` of those.
 */
export function resolveColor(tokens: Tokens, value: string, depth = 0): Rgb {
  if (depth > 8) throw new Error(`Colour does not resolve: ${value}`);
  const text = value.trim();
  const hex = /^#([0-9a-f]{6})$/i.exec(text);
  if (hex) {
    const n = parseInt(hex[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const ref = /^var\((--[\w-]+)\)$/.exec(text);
  if (ref) {
    const next = tokens[ref[1]];
    if (!next) throw new Error(`Token ${ref[1]} is not defined`);
    return resolveColor(tokens, next, depth + 1);
  }
  const mixed = /^color-mix\(in srgb, (var\(--[\w-]+\)|#[0-9a-f]{6}) (\d+)%, (var\(--[\w-]+\)|#[0-9a-f]{6})\)$/i.exec(text);
  if (!mixed) throw new Error(`Not a colour this helper reads: ${value}`);
  return mix(
    resolveColor(tokens, mixed[1], depth + 1),
    resolveColor(tokens, mixed[3], depth + 1),
    Number(mixed[2]) / 100,
  );
}

/** `color-mix(in srgb, a share%, b)`. */
export function mix(a: Rgb, b: Rgb, share: number): Rgb {
  return [0, 1, 2].map((i) => a[i] * share + b[i] * (1 - share)) as Rgb;
}

function luminance(c: Rgb): number {
  const [r, g, b] = c.map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG 2 contrast ratio of two colours. */
export function contrast(a: Rgb, b: Rgb): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

/** The surfaces a card, a nested panel and the page body are painted with. */
export const SURFACE_TOKENS = ['--surface', '--surface-2', '--background'] as const;
