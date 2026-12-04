/**
 * Side-by-side partial residual panels for the models selected on Compare.
 * Each panel plots the points returned by POST /api/results/partial-residuals.
 */

import { useEffect, useMemo, useState } from 'react';
import { SafePlot as Plot } from '../../../components/charts/SafePlot';
import { AlertCircle } from 'lucide-react';
import { Select } from '../../../components/ui/Select';
import {
  fetchPartialResiduals,
  type PartialResidualPanel,
  type PartialResidualPoint,
} from '../../../api/partialResiduals';

export interface PartialResidualModel {
  id: string;
  label: string;
}

interface PartialResidualViewProps {
  jobId?: string;
  models: PartialResidualModel[];
}

const EMPTY_PANELS: PartialResidualPanel[] = [];

function pointPayload(points: PartialResidualPoint[]): string {
  return JSON.stringify(points);
}

export function PartialResidualView({ jobId, models }: PartialResidualViewProps) {
  const [term, setTerm] = useState('');
  const [loaded, setLoaded] = useState<{
    key: string;
    panels: PartialResidualPanel[];
    split: string;
    error: string | null;
  } | null>(null);

  const modelKey = models.map((model) => model.id).join('\n');
  const requestKey = `${jobId ?? ''}|${modelKey}|${term}`;
  const labels = useMemo(() => {
    const map: Record<string, string> = {};
    for (const model of models) map[model.id] = model.label;
    return map;
  }, [models]);

  useEffect(() => {
    if (!jobId || models.length === 0) return undefined;
    let cancelled = false;
    const key = requestKey;
    fetchPartialResiduals({
      job_id: jobId,
      model_ids: models.map((model) => model.id),
      term: term || undefined,
      split: 'train',
    })
      .then((response) => {
        if (cancelled) return;
        setLoaded({
          key,
          panels: response.panels,
          split: response.split,
          error: null,
        });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setLoaded({
          key,
          panels: [],
          split: 'train',
          error: err instanceof Error ? err.message : 'Could not load partial residuals',
        });
      });
    return () => {
      cancelled = true;
    };
  }, [jobId, modelKey, models, requestKey, term]);

  const current = loaded?.key === requestKey ? loaded : null;
  const panels = current?.panels ?? EMPTY_PANELS
  const split = current?.split ?? 'train';
  const error = current?.error ?? null;
  const loading = Boolean(jobId) && models.length > 0 && current == null;

  const terms = useMemo(() => {
    const seen: string[] = [];
    for (const panel of panels) {
      for (const name of panel.terms) {
        if (!seen.includes(name)) seen.push(name);
      }
    }
    return seen;
  }, [panels]);

  const shownTerm = term || panels.find((panel) => panel.term)?.term || '';

  if (!jobId) {
    return (
      <div className="flex items-center gap-2 text-sm text-[var(--text-muted)] p-4" data-testid="partial-residuals">
        <AlertCircle className="w-4 h-4" />
        Partial residuals need a fitted workflow from this run.
      </div>
    );
  }

  if (models.length === 0) {
    return (
      <div className="flex items-center gap-2 text-sm text-[var(--text-muted)] p-4" data-testid="partial-residuals">
        <AlertCircle className="w-4 h-4" />
        Select a model with a fitted workflow to plot partial residuals.
      </div>
    );
  }

  return (
    <div className="space-y-3" data-testid="partial-residuals">
      <div className="flex flex-wrap items-end gap-3">
        <Select
          label="Term"
          aria-label="Partial residual term"
          value={shownTerm}
          options={(terms.length > 0 ? terms : shownTerm ? [shownTerm] : []).map((name) => ({
            label: name,
            value: name,
          }))}
          onChange={setTerm}
        />
        <p className="text-xs text-[var(--text-muted)] pb-2">
          Split {split}. Points are residual + coefficient × x on the design matrix.
        </p>
      </div>
      {loading && <p className="text-sm text-[var(--text-muted)]">Loading partial residuals…</p>}
      {error && (
        <div className="flex items-center gap-2 text-sm text-[var(--error-text)]" role="alert">
          <AlertCircle className="w-4 h-4" />
          {error}
        </div>
      )}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {panels.map((panel) => (
          <article
            key={panel.model_id}
            data-testid="partial-residual-panel"
            data-model-id={panel.model_id}
            data-split={panel.split}
            data-n={String(panel.n)}
            data-points={pointPayload(panel.points)}
            className="rounded-md border border-[var(--border)] p-3"
          >
            <h3 className="text-sm font-medium mb-2">
              {labels[panel.model_id] || panel.model_id}
              {panel.term ? ` · ${panel.term}` : ''}
            </h3>
            {panel.error ? (
              <p className="text-sm text-[var(--text-muted)]" role="status">
                {panel.error}
              </p>
            ) : (
              <Plot
                data={[
                  {
                    x: panel.points.map((point) => point.x),
                    y: panel.points.map((point) => point.partial_residual),
                    type: 'scatter',
                    mode: 'markers',
                    name: 'Partial residual',
                    marker: { color: '#10b981', size: 7 },
                  },
                  {
                    x: panel.smoother_x,
                    y: panel.smoother_y,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Smoother',
                    line: { color: '#ef4444', width: 2 },
                  },
                ]}
                layout={{
                  margin: { t: 10, r: 10, b: 40, l: 48 },
                  height: 280,
                  paper_bgcolor: 'rgba(0,0,0,0)',
                  plot_bgcolor: 'rgba(0,0,0,0)',
                  xaxis: { title: { text: panel.term || 'x' } },
                  yaxis: { title: { text: 'Partial residual' } },
                  showlegend: false,
                }}
                config={{ responsive: true, displayModeBar: false }}
                style={{ width: '100%', height: '280px' }}
              />
            )}
            <p className="text-xs text-[var(--text-muted)] mt-1">
              {panel.split} · {panel.n} row{panel.n === 1 ? '' : 's'}
              {panel.sampled ? ` (sampled from ${panel.n_available})` : ''}
            </p>
          </article>
        ))}
      </div>
    </div>
  );
}
