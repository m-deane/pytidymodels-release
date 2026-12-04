/**
 * BR3 source-level pin — ReconcilePanel must load its reconcile method list
 * from a mount effect, NOT from the `useState(initializer)` form whose
 * initializer runs during render and fires an unguarded async setState.
 *
 * Cheap (no React render): pins the contract against the specific anti-pattern
 * that produced the "Can't perform a React state update on a component that
 * hasn't mounted yet" warning when the lazy-loaded Reconcile tab unmounted
 * before getReconcileMethods() resolved.
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'fs';
import { join } from 'path';

const SRC = readFileSync(
  join(__dirname, '..', 'ReconcilePanel.tsx'),
  'utf-8'
);

describe('BR3: ReconcilePanel source contract', () => {
  it('does not fetch methods inside a useState initializer', () => {
    // The bug: `useState(() => { getReconcileMethods().then(setMethods)... })`.
    // Match a useState(arrow) whose body calls getReconcileMethods.
    const useStateInit = /useState\(\s*\(\)\s*=>\s*\{[^}]*getReconcileMethods/s;
    expect(useStateInit.test(SRC)).toBe(false);
  });

  it('loads methods from a mount useEffect with a cancellation guard', () => {
    // A useEffect block that references getReconcileMethods and a cancellation flag.
    const effectIdx = SRC.indexOf('getReconcileMethods');
    expect(effectIdx).toBeGreaterThan(-1);
    expect(SRC).toMatch(/useEffect\(/);
    // The fetch must be guarded so a late resolve cannot setState post-unmount.
    expect(SRC).toMatch(/cancelled/);
    expect(SRC).toMatch(/if\s*\(\s*!cancelled\s*\)\s*setMethods/);
  });

  it('imports useEffect from react', () => {
    expect(SRC).toMatch(/import\s*\{[^}]*useEffect[^}]*\}\s*from\s*['"]react['"]/);
  });
});
