/**
 * <Reveal> — IntersectionObserver-driven GSAP entrance.
 *
 * Rules:
 * - Always gated behind gsap.matchMedia('(prefers-reduced-motion: no-preference)')
 * - gsap.set() establishes initial states to prevent FOUC
 * - Instant-visible (no animation) under reduced motion
 * - Never wraps a framer motion.* element
 */
import { useRef, useEffect, type ReactNode } from 'react';
import gsap from 'gsap';
import { MOTION } from './constants';

export interface RevealProps {
  children: ReactNode;
  /** Initial y offset in px. Default 18. */
  y?: number;
  /** Delay before entrance starts in seconds. Default 0. */
  delay?: number;
  /** Only animate once (default true). Set false to re-animate on re-entry. */
  once?: boolean;
}

export function Reveal({ children, y = 18, delay = 0, once = true }: RevealProps) {
  const wrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;

    // Establish initial state before any paint so there is no FOUC.
    gsap.set(el, { opacity: 0, y });

    const mm = gsap.matchMedia();
    let observer: IntersectionObserver | null = null;

    mm.add('(prefers-reduced-motion: no-preference)', () => {
      observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            gsap.to(el, {
              opacity: 1,
              y: 0,
              duration: MOTION.dur.base,
              ease: MOTION.ease.enter,
              delay,
            });
            if (once) observer?.unobserve(el);
          });
        },
        { threshold: 0.15 },
      );
      observer.observe(el);

      // Cleanup returned from the matchMedia condition.
      return () => {
        observer?.disconnect();
        observer = null;
      };
    });

    // Under reduced motion: make element immediately visible.
    mm.add('(prefers-reduced-motion: reduce)', () => {
      gsap.set(el, { opacity: 1, y: 0 });
    });

    return () => {
      observer?.disconnect();
      mm.revert();
    };
  }, [y, delay, once]);

  return (
    <div ref={wrapRef} style={{ willChange: 'opacity, transform' }}>
      {children}
    </div>
  );
}
