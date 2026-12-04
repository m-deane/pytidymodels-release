/**
 * StaggeredHeading — animated page h1 / KPI labels.
 *
 * Manual word/char span splitting — GSAP's paid split-text plugin is banned.
 * Accessibility: aria-hidden animated spans + a visually-hidden full-text copy.
 *
 * Animation contract (concept §10):
 * - from: { y: 18, opacity: 0 }
 * - ease: power3.out
 * - total duration: MOTION.dur.entrance (0.9s)
 * - per-word stagger: MOTION.stagger (0.06s)
 * - gated behind gsap.matchMedia('(prefers-reduced-motion: no-preference)')
 * - gsap.set() establishes initial state to avoid FOUC
 * - under reduced motion: single 0.4s opacity fade
 */
import { useRef, useEffect, type ElementType, type ReactNode, type Ref } from 'react';
import gsap from 'gsap';
import { MOTION } from './constants';

export interface StaggeredHeadingProps {
  text: string;
  /** Rendered element. Default 'h1'. */
  as?: ElementType;
  /** Split mode. Default 'word'. */
  mode?: 'word' | 'char';
  className?: string;
}

/**
 * Polymorphic render tag with explicit props. @react-three/fiber v9 augments the
 * global JSX namespace; a bare `ElementType` tag then collapses its props to
 * `never` here even though this file never touches three.js. Giving the tag an
 * explicit component type restores ref/className/children typing. Type-only — the
 * runtime value (the original `as`) is unchanged.
 */
type RenderTag = (props: {
  ref?: Ref<HTMLElement>;
  className?: string;
  children?: ReactNode;
}) => ReactNode;

export function StaggeredHeading({
  text,
  as = 'h1',
  mode = 'word',
  className,
}: StaggeredHeadingProps) {
  const containerRef = useRef<HTMLElement>(null);
  const Tag = as as unknown as RenderTag;

  // Build the spans array at render time (SSR-safe, no GSAP at this point).
  const spans: { key: string; content: string; isSpace: boolean }[] = [];

  if (mode === 'word') {
    const words = text.split(' ');
    words.forEach((word, i) => {
      spans.push({ key: `w${i}`, content: word, isSpace: false });
      if (i < words.length - 1) {
        spans.push({ key: `s${i}`, content: ' ', isSpace: true });
      }
    });
  } else {
    text.split('').forEach((char, i) => {
      spans.push({
        key: `c${i}`,
        content: char === ' ' ? ' ' : char,
        isSpace: char === ' ',
      });
    });
  }

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    // Select only the animated spans, not the sr-only copy.
    const animatedSpans = Array.from(
      container.querySelectorAll<HTMLSpanElement>('[data-gsap-stagger]'),
    );

    if (animatedSpans.length === 0) return;

    const mm = gsap.matchMedia();

    mm.add('(prefers-reduced-motion: no-preference)', () => {
      // Set initial state immediately — no FOUC.
      gsap.set(animatedSpans, { opacity: 0, y: 18 });

      gsap.to(animatedSpans, {
        opacity: 1,
        y: 0,
        duration: MOTION.dur.entrance,
        ease: MOTION.ease.enter,
        stagger: MOTION.stagger,
      });
    });

    mm.add('(prefers-reduced-motion: reduce)', () => {
      // Make visible immediately; apply a single gentle fade.
      gsap.set(animatedSpans, { opacity: 0, y: 0 });
      gsap.to(animatedSpans, {
        opacity: 1,
        duration: 0.4,
        ease: 'none',
        stagger: 0,
      });
    });

    return () => mm.revert();
  }, [text, mode]);

  return (
    <Tag ref={containerRef} className={className}>
      {/* Visually-hidden full-text copy for screen readers. */}
      <span className="sr-only">{text}</span>

      {/* Animated spans — aria-hidden so SR reads the full copy above. */}
      <span aria-hidden="true">
        {spans.map((s) =>
          s.isSpace ? (
            <span key={s.key}>{s.content}</span>
          ) : (
            <span
              key={s.key}
              data-gsap-stagger
              style={{ display: 'inline-block' }}
            >
              {s.content}
            </span>
          ),
        )}
      </span>
    </Tag>
  );
}
