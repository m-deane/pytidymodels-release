/**
 * useRevealOnScroll — imperative twin of <Reveal> for existing wrappers.
 *
 * Uses gsap.context for automatic cleanup on unmount. Gated via
 * gsap.matchMedia so reduced-motion users see the element immediately.
 */
import { useEffect, type RefObject } from 'react';
import gsap from 'gsap';
import { MOTION } from './constants';

export interface RevealOnScrollOptions {
  /** Initial y offset in px. Default 18. */
  y?: number;
  /** Stagger seconds between child elements. Default 0 (no stagger). */
  stagger?: number;
  /** Only animate once. Default true. */
  once?: boolean;
}

export function useRevealOnScroll(
  ref: RefObject<HTMLElement | null>,
  opts: RevealOnScrollOptions = {},
): void {
  const { y = 18, stagger = 0, once = true } = opts;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const ctx = gsap.context(() => {
      const mm = gsap.matchMedia();

      mm.add('(prefers-reduced-motion: no-preference)', () => {
        const targets = stagger > 0 ? Array.from(el.children) : [el];

        // Set initial hidden state.
        gsap.set(targets, { opacity: 0, y });

        const observer = new IntersectionObserver(
          (entries) => {
            entries.forEach((entry) => {
              if (!entry.isIntersecting) return;
              gsap.to(targets, {
                opacity: 1,
                y: 0,
                duration: MOTION.dur.base,
                ease: MOTION.ease.enter,
                stagger,
              });
              if (once) observer.unobserve(el);
            });
          },
          { threshold: 0.15 },
        );

        observer.observe(el);

        return () => observer.disconnect();
      });

      mm.add('(prefers-reduced-motion: reduce)', () => {
        gsap.set(stagger > 0 ? Array.from(el.children) : [el], {
          opacity: 1,
          y: 0,
        });
      });
    }, el);

    return () => ctx.revert();
  }, [ref, y, stagger, once]);
}
