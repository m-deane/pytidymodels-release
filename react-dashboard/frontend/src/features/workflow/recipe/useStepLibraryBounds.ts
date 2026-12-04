/**
 * useStepLibraryBounds — where a side panel of the Recipe Studio may sit.
 *
 * The builder has a sticky header band at the top of its scroller and a sticky
 * run bar at the bottom. A panel that stays in view while the pipeline scrolls
 * (the docked step library, a step's settings) has to fit between the two:
 * `top` is the offset a sticky panel needs to clear the band, `available` is
 * the height left above the run bar.
 *
 * Kept apart from StepLibraryPalette.tsx so that file exports components only.
 */
import { useEffect, useState } from 'react';
import { builderChromeOffset, getMainScroller } from '../builder/sections';

/** Space a side panel may use, measured from the builder's scroller. */
export interface PanelBounds {
  /**
   * Distance from the scroller's top edge to just below the builder's header
   * band, where the band sits once it is stuck (the `top` a sticky panel needs).
   */
  top: number;
  /** Height between the header band and the run bar. */
  available: number;
  /** Height of the scroller's visible area. */
  viewport: number;
}

const PANEL_GAP_PX = 12;

export function measurePanelBounds(): PanelBounds | null {
  const scroller = getMainScroller();
  if (!scroller || scroller.clientHeight === 0) return null;
  // The band is sticky under the shell header. Where it sits right now depends
  // on the scroll position, so use where it sits once stuck: the shell header's
  // height plus its own.
  const band = document.querySelector('[data-testid="builder-header"]');
  const bandPx = band instanceof HTMLElement ? band.getBoundingClientRect().height : 0;
  const bandBottom = builderChromeOffset() + bandPx;
  const runBar = document.querySelector('.run-bar');
  const barPx = runBar instanceof HTMLElement ? runBar.getBoundingClientRect().height : 0;
  const top = Math.max(0, Math.round(bandBottom)) + PANEL_GAP_PX;
  const available = scroller.clientHeight - top - Math.round(barPx) - PANEL_GAP_PX;
  return { top, available, viewport: scroller.clientHeight };
}

/**
 * The space between the builder header and the run bar, re-measured when the
 * scroller, the header band or the run bar resizes. Null while `active` is
 * false or when there is no measurable scroller.
 */
export function useStepLibraryBounds(active: boolean): PanelBounds | null {
  const [bounds, setBounds] = useState<PanelBounds | null>(null);
  useEffect(() => {
    if (!active) return;
    const update = (): void => setBounds(measurePanelBounds());
    update();
    window.addEventListener('resize', update);
    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(update);
      const scroller = getMainScroller();
      const band = document.querySelector('[data-testid="builder-header"]');
      const runBar = document.querySelector('.run-bar');
      for (const el of [scroller, band, runBar]) {
        if (el instanceof HTMLElement) observer.observe(el);
      }
    }
    return () => {
      window.removeEventListener('resize', update);
      observer?.disconnect();
    };
  }, [active]);
  return active ? bounds : null;
}
