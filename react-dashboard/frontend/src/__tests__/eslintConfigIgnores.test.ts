/**
 * R4 (eslint-debt) source pin — the ESLint flat config must not lint
 * gitignored, generated / vendored directories.
 *
 * Vite's `.vite/` dependency pre-bundle cache holds minified vendor bundles
 * (e.g. framer-motion) with `eslint-disable` comments baked into them. When
 * `.vite` was not in `globalIgnores`, ESLint linted those bundles and reported
 * phantom "rule definition not found" errors plus unused-directive warnings —
 * lint debt that has nothing to do with the project's source.
 *
 * This is a cheap source-level contract (no ESLint run): it pins that the dirs
 * `.gitignore` marks as generated output stay out of the lint surface, so the
 * fix cannot silently regress if the config is reformatted later.
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'fs';
import { join } from 'path';

const CONFIG_SRC = readFileSync(
  join(__dirname, '..', '..', 'eslint.config.js'),
  'utf-8'
);

const GITIGNORE_SRC = readFileSync(
  join(__dirname, '..', '..', '.gitignore'),
  'utf-8'
);

/**
 * Extract the string-literal arguments of the `globalIgnores(...)` call from
 * the flat-config source. Returns the de-quoted entries (e.g. ['dist', '.vite']).
 */
function parseGlobalIgnores(src: string): string[] {
  const call = /globalIgnores\(\s*\[([\s\S]*?)\]\s*\)/.exec(src);
  expect(call, 'eslint.config.js must call globalIgnores([...])').not.toBeNull();
  const body = call![1];
  return [...body.matchAll(/['"]([^'"]+)['"]/g)].map((m) => m[1]);
}

describe('R4: eslint config ignores gitignored generated output', () => {
  const ignores = parseGlobalIgnores(CONFIG_SRC);

  it('keeps the Vite dependency pre-bundle cache (.vite) out of linting', () => {
    // Sanity: `.gitignore` treats `.vite/` as generated output we never track.
    expect(GITIGNORE_SRC).toMatch(/^\.vite\/?$/m);
    // Therefore ESLint must not lint it either.
    expect(ignores).toContain('.vite');
  });

  it('keeps the build output (dist) out of linting', () => {
    expect(ignores).toContain('dist');
  });

  it('keeps coverage output out of linting', () => {
    expect(ignores).toContain('coverage');
  });

  it('does not accidentally ignore the src tree', () => {
    expect(ignores).not.toContain('src');
    expect(ignores.some((p) => p.startsWith('src'))).toBe(false);
  });
});
