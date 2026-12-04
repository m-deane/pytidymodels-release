/**
 * Which ends of a horizontal scroller hide content, for the station rail's
 * edge fade: a side fades only while there is more to scroll to on it.
 */
import { useCallback, useEffect, useState, type RefObject } from 'react';

export interface ScrollFadeSides {
  /** Content is hidden off the start (left) edge. */
  start: boolean;
  /** Content is hidden off the end (right) edge. */
  end: boolean;
}

export interface ScrollMetrics {
  scrollLeft: number;
  scrollWidth: number;
  clientWidth: number;
}

/**
 * Sub-pixel layout and zoom leave `scrollLeft` a fraction short of the end,
 * so a side counts as hidden only beyond this many pixels.
 */
export const SCROLL_FADE_TOLERANCE = 1;

export const NO_FADE: ScrollFadeSides = { start: false, end: false };

export function scrollFadeSides({ scrollLeft, scrollWidth, clientWidth }: ScrollMetrics): ScrollFadeSides {
  const overflow = scrollWidth - clientWidth;
  if (!(overflow > SCROLL_FADE_TOLERANCE)) return NO_FADE;
  // RTL scrollers report a negative scrollLeft; the distance is what counts.
  const travelled = Math.min(Math.abs(scrollLeft), overflow);
  return {
    start: travelled > SCROLL_FADE_TOLERANCE,
    end: overflow - travelled > SCROLL_FADE_TOLERANCE,
  };
}

/** `data-fade` value for the rail: `none`, `start`, `end` or `both`. */
export function scrollFadeAttr(sides: ScrollFadeSides): 'none' | 'start' | 'end' | 'both' {
  if (sides.start && sides.end) return 'both';
  if (sides.start) return 'start';
  if (sides.end) return 'end';
  return 'none';
}

/**
 * Tracks the fade sides of `ref`'s element on scroll and on resize.
 * `contentKey` names what the scroller holds; a new key re-measures it.
 */
export function useScrollFade(ref: RefObject<HTMLElement | null>, contentKey: string): ScrollFadeSides {
  const [sides, setSides] = useState<ScrollFadeSides>(NO_FADE);

  const measure = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    const next = scrollFadeSides(el);
    setSides((prev) => (prev.start === next.start && prev.end === next.end ? prev : next));
  }, [ref]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    measure();
    el.addEventListener('scroll', measure, { passive: true });
    window.addEventListener('resize', measure);
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure);
    observer?.observe(el);
    for (const child of Array.from(el.children)) observer?.observe(child);
    return () => {
      el.removeEventListener('scroll', measure);
      window.removeEventListener('resize', measure);
      observer?.disconnect();
    };
  }, [ref, measure, contentKey]);

  return sides;
}
