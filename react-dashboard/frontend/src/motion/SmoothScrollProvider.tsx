/**
 * SmoothScrollProvider — pass-through by default.
 *
 * Lenis only mounts when ALL of:
 *   - `enabled` prop is true  OR  import.meta.env.VITE_SMOOTH_SCROLL === '1'
 *   - tier === 'full'
 *   - pointer:fine (desktop)
 *
 * Always attaches a passive native scroll listener on `target` and publishes
 * scrollProgress 0–1 via ScrollContext so the canvas parallax hook can read it.
 */
import { useRef, useEffect, useMemo, type ReactNode, type RefObject } from 'react';
import { ScrollContext } from './scrollContext';

export interface SmoothScrollProviderProps {
  children: ReactNode;
  /** The scrollable container to observe (defaults to #main-content). */
  target?: RefObject<HTMLElement | null>;
  /**
   * When true AND tier=full AND pointer:fine, mounts Lenis on the target
   * container. Default: false unless VITE_SMOOTH_SCROLL=1.
   */
  enabled?: boolean;
  /** Optional device-quality tier gate. Pass-through when absent. */
  tier?: 'full' | 'lite' | 'static';
}

export function SmoothScrollProvider({
  children,
  target,
  enabled = import.meta.env.VITE_SMOOTH_SCROLL === '1',
  tier,
}: SmoothScrollProviderProps) {
  const progressRef = useRef<number>(0);

  const ctx = useMemo(() => ({ progressRef }), []);

  // Native passive scroll listener — always active, zero cost.
  useEffect(() => {
    const el = target?.current ?? document.getElementById('main-content');
    if (!el) return;

    const scrollHeight = el.scrollHeight - el.clientHeight;

    const onScroll = () => {
      progressRef.current = scrollHeight > 0 ? el.scrollTop / scrollHeight : 0;
    };

    el.addEventListener('scroll', onScroll, { passive: true });
    return () => el.removeEventListener('scroll', onScroll);
  }, [target]);

  // Lenis — optional, desktop-only, feature-flagged.
  useEffect(() => {
    const shouldMount =
      enabled &&
      (tier === 'full' || tier === undefined) &&
      window.matchMedia('(pointer: fine)').matches;

    if (!shouldMount) return;

    const el = target?.current ?? document.getElementById('main-content');
    if (!el) return;

    let cleanup: (() => void) | undefined;

    // I-3: Lenis stays OFF the default runtime path — this dynamic import only
    // executes behind the VITE_SMOOTH_SCROLL=1 flag (or an explicit `enabled`
    // prop), so the chunk never downloads in normal operation. The catch keeps
    // a failed chunk load from surfacing as an unhandled rejection — the
    // provider simply stays a pass-through.
    void import('lenis').then((mod) => {
      // Lenis default export differs between CJS/ESM builds.
      const LenisClass =
        (mod as unknown as { default: new (...args: unknown[]) => { destroy(): void; raf(t: number): void } }).default;

      const lenis = new LenisClass({
        wrapper: el,
        content: el.firstElementChild ?? undefined,
        lerp: 0.12,
        syncTouch: false,
      });

      // Stamp data-lenis-prevent on chart/table containers so Lenis
      // yields control to Plotly zoom and virtual scrollers.
      const preventEls = document.querySelectorAll(
        '[data-chart-container],[data-table-container]',
      );
      preventEls.forEach((node) => node.setAttribute('data-lenis-prevent', ''));

      let rafId: number;
      const raf = (time: number) => {
        lenis.raf(time);
        rafId = requestAnimationFrame(raf);
      };
      rafId = requestAnimationFrame(raf);

      cleanup = () => {
        cancelAnimationFrame(rafId);
        lenis.destroy();
        preventEls.forEach((node) => node.removeAttribute('data-lenis-prevent'));
      };
    }).catch(() => {
      // lenis not installed — flagged path degrades to the pass-through.
    });

    return () => cleanup?.();
  }, [enabled, tier, target]);

  return (
    <ScrollContext.Provider value={ctx}>
      {children}
    </ScrollContext.Provider>
  );
}
