/**
 * DriftPanel - one-glance drift summary of a completed backtest.
 *
 * Reads GET /backtest/drift-analysis/{id}: whether the recent vintages are
 * less accurate than the earlier ones (the library's recent-window check, with
 * its threshold and window in the text), the fold RMSE per vintage, and how
 * far the data was revised. Rendered by BacktestTab once a backtest has
 * finished, keyed by the backtest id so a new backtest starts from loading.
 */

import { useEffect, useState } from 'react';
import { AlertCircle, Loader2, TrendingDown } from 'lucide-react';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import { Card, CardContent, CardHeader } from '../../components/ui/Card';
import { useChartTheme } from '../../hooks/useChartTheme';
import { getDriftAnalysis } from '../../api/backtest';
import type { DriftAnalysis } from '../../types';
import { buildDriftFigure, driftVerdict, revisionLine, type DriftTone } from './driftSummary';
import { headingForModel } from './backtestSetup';

const TONE_CLASSES: Record<DriftTone, string> = {
  ok: 'border-emerald-500/30 bg-emerald-500/10',
  warn: 'border-amber-500/30 bg-amber-500/10',
  neutral: 'border-[var(--border-primary)] bg-[var(--bg-secondary)]',
};

interface DriftPanelProps {
  backtestId: string;
  /** The workflow the backtest scored; named in the heading. */
  wflowId?: string | null;
}

type DriftState =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'ready'; drift: DriftAnalysis };

export function DriftPanel({ backtestId, wflowId }: DriftPanelProps) {
  const { baseLayout, groupColors } = useChartTheme();
  const [state, setState] = useState<DriftState>({ status: 'loading' });

  useEffect(() => {
    let cancelled = false;
    getDriftAnalysis(backtestId)
      .then((drift) => {
        if (!cancelled) setState({ status: 'ready', drift });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setState({
          status: 'error',
          message: err instanceof Error ? err.message : 'Could not load the drift analysis.',
        });
      });
    return () => {
      cancelled = true;
    };
  }, [backtestId]);

  let body: React.ReactNode;
  if (state.status === 'loading') {
    body = (
      <div role="status" className="flex items-center gap-2 text-sm text-[var(--text-muted)]">
        <Loader2 className="w-4 h-4 animate-spin" />
        Loading the drift summary...
      </div>
    );
  } else if (state.status === 'error') {
    body = (
      <div
        role="alert"
        className="flex items-start gap-2 px-4 py-3 rounded-lg bg-red-500/10 border border-red-500/30"
      >
        <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
        <span className="text-sm text-red-400 break-words min-w-0">
          Could not load the drift summary: {state.message}
        </span>
      </div>
    );
  } else {
    const { drift } = state;
    const figure = buildDriftFigure(drift, groupColors);
    if (!figure) {
      body = (
        <p className="text-sm text-[var(--text-muted)]" data-testid="drift-empty">
          This backtest recorded no RMSE per vintage, so there is no drift to show. Run the
          backtest again with at least two vintages (N Vintages) whose folds fit and predict.
        </p>
      );
    } else {
      const verdict = driftVerdict(drift);
      const revisions = revisionLine(drift);
      body = (
        <div className="space-y-3">
          <div
            data-testid="drift-verdict"
            data-tone={verdict.tone}
            className={`rounded-lg border px-4 py-3 ${TONE_CLASSES[verdict.tone]}`}
          >
            <p className="text-sm font-medium text-[var(--text-primary)]">{verdict.headline}</p>
            <p className="mt-1 text-sm text-[var(--text-secondary)] break-words">{verdict.detail}</p>
          </div>
          {revisions && (
            <p className="text-sm text-[var(--text-muted)]" data-testid="drift-revisions">
              {revisions}
            </p>
          )}
          <div data-testid="drift-plot" className="min-w-0">
            <p className="text-xs text-[var(--text-muted)]">Fold RMSE by vintage</p>
            <Plot
              data={figure.traces}
              layout={{
                ...baseLayout,
                ...figure.layout,
                xaxis: { ...baseLayout.xaxis, ...figure.layout.xaxis },
                yaxis: { ...baseLayout.yaxis, ...figure.layout.yaxis },
                legend: { ...baseLayout.legend, ...figure.layout.legend },
                margin: { t: 12, b: 50, l: 60, r: 20 },
                hovermode: 'closest' as const,
              }}
              config={{ responsive: true, displayModeBar: false }}
              style={{ width: '100%', height: '320px' }}
            />
          </div>
        </div>
      );
    }
  }

  return (
    <div data-testid="drift-panel">
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <TrendingDown className="w-4 h-4 text-[var(--text-muted)]" />
            <span className="font-medium text-[var(--text-primary)] break-words min-w-0">
              {headingForModel('Drift Summary', wflowId)}
            </span>
          </div>
        </CardHeader>
        <CardContent>{body}</CardContent>
      </Card>
    </div>
  );
}
