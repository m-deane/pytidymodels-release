/**
 * ChartFigure — accessible wrapper for every Plotly chart (roadmap Phase 4 #3,
 * doc 04 §1.8 / A15).
 *
 * Plotly emits SVG/canvas with no role, label, or text alternative, so a
 * screen-reader user gets nothing from a bare `<Plot>`. ChartFigure wraps the
 * plot in a `<figure role="group" aria-label>` and injects an `.sr-only` data
 * summary (e.g. "Forecast vs actual, RMSE 12.4, 3 models, 240 points") generated
 * from the same data the chart already has. The visual chart is unchanged.
 *
 * VERNIER chrome (cinematic concept 2026-06-10 §6): the figure carries
 * `.bezel-ticks` corner brackets and a 6px status LED. The LED is driven by
 * the existing render lifecycle — Plotly's `onInitialized` path adds the
 * `.js-plotly-plot` class and commits a `.main-svg`, observed here via a
 * MutationObserver (SafePlot itself is untouched); an error-boundary fallback
 * surfaces as `[role="alert"]`. Purely presentational `data-state` attribute,
 * `aria-hidden`, degrades gracefully to idle when no signal exists (I-16).
 *
 * Usage — wrap the `<Plot>`/`<SafePlot>` JSX:
 *   <ChartFigure label="Forecast vs actuals" summary={`RMSE ${rmse}, ${n} points`}>
 *     <SafePlot ... />
 *   </ChartFigure>
 */
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';

export type ChartLedState = 'idle' | 'live' | 'warn';

export interface ChartFigureProps {
  /** Accessible name announced for the figure (the chart's title/purpose). */
  label: string;
  /**
   * Off-screen prose data summary read after the label. Keep it to the key
   * facts a sighted user would read off the chart (series, ranges, metrics).
   * Omit for purely decorative figures.
   */
  summary?: string;
  /** The chart itself (a `<Plot>` / `<SafePlot>` element). */
  children: ReactNode;
  className?: string;
}

/** Derive the LED state from the figure's committed DOM. */
function readLedState(root: HTMLElement): ChartLedState {
  // Error-boundary fallback wins: the chart it replaced is gone.
  if (root.querySelector('[role="alert"]')) return 'warn';
  // Plotly's render lifecycle: `onInitialized` has fired exactly when the
  // graph div carries .js-plotly-plot and its .main-svg has been committed.
  if (root.querySelector('.js-plotly-plot .main-svg')) return 'live';
  return 'idle';
}

export function ChartFigure({ label, summary, children, className }: ChartFigureProps) {
  const figureRef = useRef<HTMLElement | null>(null);
  const [ledState, setLedState] = useState<ChartLedState>('idle');

  useEffect(() => {
    const root = figureRef.current;
    if (!root || typeof MutationObserver === 'undefined') return;

    // Initial check (chart may already be rendered, e.g. after a re-mount).
    setLedState(readLedState(root));

    const observer = new MutationObserver(() => {
      setLedState(readLedState(root));
    });
    observer.observe(root, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['class'],
    });
    return () => observer.disconnect();
  }, []);

  return (
    <figure
      ref={figureRef}
      role="group"
      aria-label={label}
      className={clsx('chart-figure ipad-landscape-bleed relative m-0 max-w-full bezel-ticks', className)}
    >
      {/* Instrument status LED — decoration only (I-16); sits inside the
          top-left corner bracket, clear of the Plotly modebar (top-right). */}
      <span
        className="led pointer-events-none absolute left-[3px] top-[3px] z-[1]"
        data-state={ledState}
        aria-hidden="true"
      />
      {summary && <p className="sr-only">{summary}</p>}
      {/* Portrait keeps a slot under the plot for the horizontal legend.
          Landscape bleeds to the main padding via ipad-landscape-bleed. */}
      <div className="chart-portrait-legend min-w-0 max-w-full">{children}</div>
    </figure>
  );
}

export default ChartFigure;
