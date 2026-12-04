/**
 * Test double for SafePlot: jsdom cannot draw a Plotly chart, so the figure a
 * tile hands to Plotly is written into the DOM where a test can read it.
 *
 * Use in a test file:
 *   vi.mock('../../charts/SafePlot', async () => (await import('./plotMock')).safePlotModule());
 */

export interface DrawnPlot {
  data: Array<Record<string, unknown>>;
  layout: Record<string, unknown>;
  height: string;
}

/** Keep NaN and Infinity visible: JSON would turn them into null. */
const keepNonFinite = (_key: string, value: unknown) =>
  typeof value === 'number' && !Number.isFinite(value) ? String(value) : value;

export function safePlotModule() {
  const SafePlot = ({
    data,
    layout,
    style,
  }: {
    data: unknown;
    layout?: unknown;
    style?: { height?: number | string };
  }) => (
    <div
      data-testid="plot"
      data-height={String(style?.height ?? '')}
      data-traces={JSON.stringify(data, keepNonFinite)}
      data-layout={JSON.stringify(layout ?? {}, keepNonFinite)}
    />
  );
  return { SafePlot, default: SafePlot };
}

/** Every figure drawn inside `container`, in document order. */
export function drawnPlots(container: HTMLElement): DrawnPlot[] {
  return Array.from(container.querySelectorAll('[data-testid="plot"]')).map((el) => ({
    data: JSON.parse(el.getAttribute('data-traces') || '[]'),
    layout: JSON.parse(el.getAttribute('data-layout') || '{}'),
    height: el.getAttribute('data-height') || '',
  }));
}

/** Raw text of every drawn figure, for "no NaN anywhere" checks. */
export function drawnText(container: HTMLElement): string {
  return Array.from(container.querySelectorAll('[data-testid="plot"]'))
    .map((el) => `${el.getAttribute('data-traces')}${el.getAttribute('data-layout')}`)
    .join('\n');
}
