/**
 * SafePlot — react-plotly.js wrapper that cleans up the underlying graph div
 * on unmount.
 *
 * Fixes the recurring `TypeError: Cannot read properties of undefined
 * (reading '_plots')` originating in `axes.drawOne -> updateSubplot -> doFrame`.
 *
 * Root cause: Plotly schedules redraws via requestAnimationFrame. When a tab /
 * pill switch unmounts a `<Plot>` while a frame is still pending, the queued
 * `doFrame` callback fires against a graph div whose `_fullLayout._plots`
 * reference has already been torn down.
 *
 * The fix is to:
 *   1. Capture the actual graph div via `onInitialized` / `onUpdate`.
 *   2. On unmount, call `Plotly.purge(gd)` which both cancels any pending
 *      animation frames and clears Plotly internal state, so a stale
 *      `doFrame` cannot deref `gd._fullLayout._plots`.
 *
 * Use SafePlot exactly like react-plotly.js's default `Plot` export.
 *
 * PALETTE THEMING
 * SafePlot is the single funnel for palette-driven chart chrome. It pulls the
 * themed layout from `usePlotlyThemeLayout()` (read live off the active
 * `data-orbital-theme` CSS tokens) and DEEP-MERGES it UNDER the caller's `layout`
 * via `deepMergeLayout`. The chart's own layout always wins; anything it omits
 * (paper/plot background, font colour, axis grid/zero/line/tick colours, legend
 * font, series colourway) falls back to the active palette. A palette switch
 * changes `themeKey`, which is folded into the Plot `key` so Plotly re-renders
 * against the new tokens instead of diffing stale colours.
 */
import { useEffect, useRef, useSyncExternalStore } from 'react';
import type { ComponentProps } from 'react';
import Plot from 'react-plotly.js';

import { useCoarsePortrait } from '../../hooks/useChartTheme';
import { useReducedMotion } from './useReducedMotion';
import { applySharedChartChrome, deepMergeLayout, usePlotlyThemeLayout } from './plotlyTheme';

// react-plotly.js does not export a PlotParams type in all @types versions; derive
// the prop type from the default Plot component so SafePlot stays a drop-in replacement.
type PlotParams = ComponentProps<typeof Plot>;

const COARSE_POINTER = '(pointer: coarse)';

/** H-P0-12: true on touch-first devices (iPad). Fine pointers stay false. */
function useCoarsePointer(): boolean {
  return useSyncExternalStore(
    (onChange) => {
      if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
        return () => undefined;
      }
      const mql = window.matchMedia(COARSE_POINTER);
      if (typeof mql.addEventListener === 'function') {
        mql.addEventListener('change', onChange);
        return () => mql.removeEventListener('change', onChange);
      }
      mql.addListener(onChange);
      return () => mql.removeListener(onChange);
    },
    () => {
      if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
      return window.matchMedia(COARSE_POINTER).matches;
    },
    () => false,
  );
}

/** H-P1-48: modebar buttons dropped on coarse pointers (zoom, pan, reset, download stay). */
const COARSE_MODEBAR_REMOVE = ['lasso2d', 'select2d', 'zoomIn2d', 'zoomOut2d', 'autoScale2d'];

export function SafePlot(props: PlotParams) {
  const gdRef = useRef<HTMLElement | null>(null);
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();
  const reducedMotion = useReducedMotion();
  const portrait = useCoarsePortrait();
  const coarse = useCoarsePointer();

  useEffect(() => {
    return () => {
      const gd = gdRef.current;
      if (!gd) return;
      try {
        // Resolve Plotly lazily from the global registered by plotly.js.
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const Plotly: any = (window as any).Plotly;
        if (Plotly && typeof Plotly.purge === 'function') {
          Plotly.purge(gd);
        }
      } catch {
        // best-effort cleanup — never throw from an unmount handler
      }
      gdRef.current = null;
    };
  }, []);

  const userOnInitialized = props.onInitialized;
  const userOnUpdate = props.onUpdate;
  const userOnPurge = props.onPurge;

  // Theme the chart: deep-merge the palette layout UNDER the caller's own layout
  // (caller wins per key), then re-key on palette change so Plotly re-renders.
  const { layout: callerLayout, config: callerConfig, ...restProps } = props;
  const mergedLayout = applySharedChartChrome(
    deepMergeLayout(themedLayout, callerLayout),
    { portrait, reducedMotion },
  );
  if (coarse) {
    // H-P0-12: Plotly's default dragmode 'zoom' captures a one-finger drag that
    // starts on a chart, trapping page scroll. The modebar zoom/pan buttons
    // stay as the opt-in. Charts that never set dragmode get the page-friendly
    // default; an explicit non-zoom mode (e.g. 'pan') is respected.
    const requested = (callerLayout as { dragmode?: unknown } | undefined)?.dragmode;
    if (requested === undefined || requested === 'zoom') {
      (mergedLayout as { dragmode?: unknown }).dragmode = false;
    }
  }
  const mergedConfig = {
    responsive: true,
    ...(coarse ? { scrollZoom: false } : {}),
    ...callerConfig,
  };
  if (coarse && callerConfig?.displayModeBar === undefined) {
    mergedConfig.displayModeBar = true;
  }
  if (coarse) {
    const removed = new Set<string>([
      ...COARSE_MODEBAR_REMOVE,
      ...((callerConfig?.modeBarButtonsToRemove as string[] | undefined) ?? []),
    ]);
    mergedConfig.modeBarButtonsToRemove = [...removed] as never;
    mergedConfig.scrollZoom = false;
  }

  return (
    <Plot
      {...restProps}
      key={themeKey}
      config={mergedConfig}
      layout={mergedLayout}
      onInitialized={(figure, graphDiv) => {
        gdRef.current = graphDiv;
        userOnInitialized?.(figure, graphDiv);
      }}
      onUpdate={(figure, graphDiv) => {
        gdRef.current = graphDiv;
        userOnUpdate?.(figure, graphDiv);
      }}
      onPurge={(figure, graphDiv) => {
        gdRef.current = null;
        userOnPurge?.(figure, graphDiv);
      }}
    />
  );
}

export default SafePlot;
