import { act, render, screen } from '@testing-library/react';
import { useRef } from 'react';
import { describe, expect, it } from 'vitest';

import {
  scrollFadeAttr,
  scrollFadeSides,
  useScrollFade,
} from '../variations/hub/scrollFade';

describe('scrollFadeSides', () => {
  it('fades nothing when the rail fits', () => {
    expect(scrollFadeSides({ scrollLeft: 0, scrollWidth: 300, clientWidth: 300 })).toEqual({
      start: false,
      end: false,
    });
    // A sub-pixel overflow is layout rounding, not a hidden station.
    expect(scrollFadeSides({ scrollLeft: 0, scrollWidth: 300.6, clientWidth: 300 })).toEqual({
      start: false,
      end: false,
    });
  });

  it('fades only the end at the start of an overflowing rail', () => {
    expect(scrollFadeSides({ scrollLeft: 0, scrollWidth: 600, clientWidth: 300 })).toEqual({
      start: false,
      end: true,
    });
  });

  it('fades both sides in the middle', () => {
    expect(scrollFadeSides({ scrollLeft: 120, scrollWidth: 600, clientWidth: 300 })).toEqual({
      start: true,
      end: true,
    });
  });

  it('fades only the start once scrolled to the end, allowing for sub-pixel rounding', () => {
    expect(scrollFadeSides({ scrollLeft: 300, scrollWidth: 600, clientWidth: 300 })).toEqual({
      start: true,
      end: false,
    });
    expect(scrollFadeSides({ scrollLeft: 299.4, scrollWidth: 600, clientWidth: 300 })).toEqual({
      start: true,
      end: false,
    });
  });

  it('reads an RTL (negative) scrollLeft as distance travelled', () => {
    expect(scrollFadeSides({ scrollLeft: -300, scrollWidth: 600, clientWidth: 300 })).toEqual({
      start: true,
      end: false,
    });
  });

  it('names the sides for the data-fade attribute', () => {
    expect(scrollFadeAttr({ start: false, end: false })).toBe('none');
    expect(scrollFadeAttr({ start: false, end: true })).toBe('end');
    expect(scrollFadeAttr({ start: true, end: false })).toBe('start');
    expect(scrollFadeAttr({ start: true, end: true })).toBe('both');
  });
});

function Rail() {
  const ref = useRef<HTMLDivElement>(null);
  const sides = useScrollFade(ref, 'a|b|c');
  return (
    <div ref={ref} data-testid="rail" data-fade={scrollFadeAttr(sides)}>
      rail
    </div>
  );
}

/** jsdom does no layout, so give the element the metrics a browser would. */
function setMetrics(el: HTMLElement, m: { scrollLeft: number; scrollWidth: number; clientWidth: number }) {
  Object.defineProperty(el, 'scrollWidth', { configurable: true, value: m.scrollWidth });
  Object.defineProperty(el, 'clientWidth', { configurable: true, value: m.clientWidth });
  Object.defineProperty(el, 'scrollLeft', { configurable: true, writable: true, value: m.scrollLeft });
}

describe('useScrollFade', () => {
  it('follows the rail as it scrolls from start to end', () => {
    render(<Rail />);
    const rail = screen.getByTestId('rail');
    expect(rail.getAttribute('data-fade')).toBe('none');

    setMetrics(rail, { scrollLeft: 0, scrollWidth: 600, clientWidth: 300 });
    act(() => {
      window.dispatchEvent(new Event('resize'));
    });
    expect(rail.getAttribute('data-fade')).toBe('end');

    setMetrics(rail, { scrollLeft: 150, scrollWidth: 600, clientWidth: 300 });
    act(() => {
      rail.dispatchEvent(new Event('scroll'));
    });
    expect(rail.getAttribute('data-fade')).toBe('both');

    setMetrics(rail, { scrollLeft: 300, scrollWidth: 600, clientWidth: 300 });
    act(() => {
      rail.dispatchEvent(new Event('scroll'));
    });
    expect(rail.getAttribute('data-fade')).toBe('start');
  });
});
