/**
 * SignalsCharts — server-rendered Plotly figures for a finished signals job.
 * The backend draws each chart; this component only fetches and displays it.
 */
import { useEffect, useMemo, useState, type ComponentProps } from 'react';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import { ChartEmptyState } from '../../components/charts/ChartEmptyState';
import { getSignalsFigure, type SignalsFigure } from '../../api/signals';
import { usePlotlyThemeLayout } from '../../components/charts/plotlyTheme';
import { ASOF_CHART_KINDS, resolveChartKinds } from './signalsChartCatalog';
import { themeServerFigure } from './signalsFigureTheme';

type PlotParams = ComponentProps<typeof Plot>;

function SignalFigure({
  jobId,
  kind,
  label,
  variant,
  emptyMessage,
}: {
  jobId: string;
  kind: string;
  label: string;
  variant?: string;
  /** Shown instead of empty axes when the server's figure has no traces. */
  emptyMessage?: string;
}) {
  const requestKey = `${jobId}|${kind}|${variant ?? ''}`;
  const [loaded, setLoaded] = useState<{
    requestKey: string;
    figure: SignalsFigure | null;
    error: string | null;
  } | null>(null);
  // Ignore a previous request's payload during render so a new key shows the
  // empty state immediately, without a synchronous setState in the effect.
  const view = loaded?.requestKey === requestKey ? loaded : null;
  const { layout: themed } = usePlotlyThemeLayout();
  const textColour = (themed.font as { color?: unknown } | undefined)?.color;
  const served = view?.figure?.figure;
  const drawn = useMemo(
    () =>
      served && served.data.length > 0
        ? themeServerFigure(served, typeof textColour === 'string' ? textColour : undefined)
        : null,
    [served, textColour],
  );

  useEffect(() => {
    let live = true;
    getSignalsFigure(jobId, kind, variant)
      .then((value) => {
        if (live) setLoaded({ requestKey, figure: value, error: null });
      })
      .catch((err: unknown) => {
        if (live) {
          setLoaded({
            requestKey,
            figure: null,
            error: err instanceof Error ? err.message : String(err),
          });
        }
      });
    return () => {
      live = false;
    };
  }, [jobId, kind, variant, requestKey]);

  return (
    <figure className="ipad-portrait-full min-w-0 rounded-md border border-[var(--border)] p-3" data-testid={variant ? `signal-chart-${variant}-${kind}` : `signal-chart-${kind}`}>
      <figcaption className="mb-2 text-sm font-medium">
        {label}
        {drawn?.title && !label.toLowerCase().startsWith(drawn.title.toLowerCase()) && (
          <span className="block text-xs font-normal text-[var(--text-muted)]" data-testid="signal-chart-title">{drawn.title}</span>
        )}
      </figcaption>
      {view?.error ? (
        <ChartEmptyState message="Chart unavailable" reason={view.error} height={240} />
      ) : !view?.figure ? (
        <ChartEmptyState message="Loading chart…" height={240} />
      ) : !drawn ? (
        <ChartEmptyState message={emptyMessage ?? 'Nothing to plot'} height={240} />
      ) : (
        <Plot
          data={drawn.data as PlotParams['data']}
          layout={{
            ...(drawn.layout as PlotParams['layout']),
            autosize: true,
            height: 340,
          }}
          config={{ displaylogo: false, responsive: true }}
          useResizeHandler
          style={{ width: '100%' }}
        />
      )}
    </figure>
  );
}

export function SignalsCharts({ jobId, kinds }: { jobId: string; kinds?: readonly string[] | null }) {
  return (
    <div className="ipad-portrait-stack ipad-landscape-bleed grid grid-cols-1 gap-4 xl:grid-cols-2">
      {resolveChartKinds(kinds).map(({ kind, label }) => (
        <SignalFigure key={kind} jobId={jobId} kind={kind} label={label} />
      ))}
    </div>
  );
}

/** Charts for one variant of an as-of job; reuses the same fetch-and-display figure component. */
export function AsofCharts({ jobId, variant }: { jobId: string; variant: string }) {
  return (
    <div className="ipad-portrait-stack ipad-landscape-bleed grid grid-cols-1 gap-4" data-testid={`asof-charts-${variant}`}>
      {ASOF_CHART_KINDS.map(({ kind, label, empty }) => (
        <SignalFigure key={kind} jobId={jobId} kind={kind} label={`${label} (${variant})`} variant={variant} emptyMessage={empty} />
      ))}
    </div>
  );
}
