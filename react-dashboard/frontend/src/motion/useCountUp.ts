/**
 * useCountUp — GSAP snap count-up for KPI numerals.
 *
 * Contract (concept §10):
 * - gsap.to with snap:{ textContent: 1 }
 * - ease: power2.out
 * - duration: 1.0s (default, clamp to hero band)
 * - Sets final value instantly under reduced motion
 * - Gated via gsap.matchMedia
 */
import { useEffect, type RefObject } from 'react';
import gsap from 'gsap';

export interface CountUpOptions {
  /** Animation duration in seconds. Default 1.0. */
  duration?: number;
  /** GSAP ease string. Default 'power2.out'. */
  ease?: string;
}

export function useCountUp(
  ref: RefObject<HTMLElement | null>,
  value: number,
  opts: CountUpOptions = {},
): void {
  const { duration = 1.0, ease = 'power2.out' } = opts;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const mm = gsap.matchMedia();

    mm.add('(prefers-reduced-motion: no-preference)', () => {
      // Proxy object: GSAP tweens { val } and snaps the textContent.
      const proxy = { val: 0 };
      gsap.to(proxy, {
        val: value,
        duration,
        ease,
        snap: { val: 1 },
        onUpdate() {
          el.textContent = String(Math.round(proxy.val));
        },
        onComplete() {
          el.textContent = String(Math.round(value));
        },
      });
    });

    mm.add('(prefers-reduced-motion: reduce)', () => {
      el.textContent = String(Math.round(value));
    });

    return () => mm.revert();
  }, [ref, value, duration, ease]);
}
