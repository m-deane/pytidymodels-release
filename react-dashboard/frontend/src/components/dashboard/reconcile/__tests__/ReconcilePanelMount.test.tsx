/**
 * BR3 regression — ReconcilePanel must not perform a render-phase side effect
 * that asynchronously updates state after the (lazy-loaded) tab unmounts.
 *
 * Fail-before: the component loaded the reconcile method list via the
 * `useState(initializer)` form:
 *
 *     useState(() => { getReconcileMethods().then(setMethods).catch(() => {}); });
 *
 * The initializer runs DURING render and fires an async fetch whose
 * `.then(setMethods)` could resolve after the component unmounted, logging
 * React's "Can't perform a React state update on a component that hasn't
 * mounted yet. This indicates a side-effect in your render function..." warning.
 *
 * Pass-after: the fetch lives in a mount `useEffect` with a `cancelled` guard,
 * so unmounting before the promise resolves never calls `setMethods`, and no
 * such warning is logged.
 *
 * This test resolves `getReconcileMethods` only AFTER unmount, then flushes the
 * microtask queue and asserts no unmounted-update / render-side-effect warning
 * reached console.error.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, cleanup } from '@testing-library/react';
import type { ReconcileMethodInfo } from '../../../../types';

// Controllable deferred so we decide exactly when getReconcileMethods resolves.
let resolveMethods!: (m: ReconcileMethodInfo[]) => void;
const methodsPromise = new Promise<ReconcileMethodInfo[]>((res) => {
  resolveMethods = res;
});

vi.mock('../../../../api/reconcile', () => ({
  getReconcileMethods: vi.fn(() => methodsPromise),
  runReconciliation: vi.fn(),
  compareReconciliation: vi.fn(),
  checkCoherence: vi.fn(),
}));

// Empty results store → component renders its early empty-state, but the mount
// effect (and the OLD render-phase side effect) still runs regardless.
vi.mock('../../../../store/resultsStore', () => ({
  useResultsStore: () => ({ results: [] }),
}));

import { ReconcilePanel } from '../ReconcilePanel';

const SIDE_EFFECT_PATTERNS = [
  /hasn't mounted yet/i,
  /side-effect in your render function/i,
  /unmounted component/i,
  /state update on an unmounted/i,
];

describe('BR3: ReconcilePanel mount/unmount lifecycle', () => {
  let errorSpy: ReturnType<typeof vi.spyOn>;
  let warnSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
  });

  afterEach(() => {
    cleanup();
    errorSpy.mockRestore();
    warnSpy.mockRestore();
  });

  it('does not setState after unmount when getReconcileMethods resolves late', async () => {
    const { unmount } = render(<ReconcilePanel />);

    // Unmount BEFORE the methods promise resolves.
    unmount();

    // Now resolve the late fetch and flush microtasks. The guarded effect must
    // swallow this (cancelled === true) and never call setMethods.
    resolveMethods([{ name: 'bottom_up' } as ReconcileMethodInfo]);
    await methodsPromise;
    await Promise.resolve();
    await new Promise((r) => setTimeout(r, 0));

    const offending = [...errorSpy.mock.calls, ...warnSpy.mock.calls]
      .map((args) => args.map(String).join(' '))
      .filter((msg) => SIDE_EFFECT_PATTERNS.some((re) => re.test(msg)));

    expect(offending).toEqual([]);
  });

  it('uses a mount effect (not the useState-initializer side-effect anti-pattern)', () => {
    // Guard against regression of the exact anti-pattern at the source level.
    // useState(() => { ...fetch().then(setX) }) must not return.
    // (Source pinned below in ReconcilePanelSource.test — kept here as a smoke
    //  render that mounts cleanly with no synchronous throw.)
    expect(() => {
      const { unmount } = render(<ReconcilePanel />);
      unmount();
    }).not.toThrow();
  });
});
