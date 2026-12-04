/**
 * Mean |SHAP| by period for the models selected on Compare.
 * Raw-path, Bayesian, and missing-shap fits show the endpoint message
 * and a link to What-If resample importance.
 */

import { useEffect, useMemo, useState } from 'react';
import { SafePlot as Plot } from '../../../components/charts/SafePlot';
import { AlertCircle } from 'lucide-react';
import { Select } from '../../../components/ui/Select';
import { MultiSelect } from '../../../components/ui/MultiSelect';
import { Button } from '../../../components/ui/Button';
import { useNavigationStore } from '../../../store/navigationStore';
import {
  RESAMPLE_IMPORTANCE_HINT,
  fetchShapTemporal,
  type ShapTemporalPoint,
} from '../../../api/shapTemporal';
import type { PartialResidualModel } from './PartialResidualView';

interface ShapTemporalViewProps {
  jobId?: string;
  models: PartialResidualModel[];
}

const PERIODS: Array<{ label: string; value: 'observation' | 'day' | 'week' | 'month' | 'quarter' | 'year' }> = [
  { label: 'Observation', value: 'observation' },
  { label: 'Day', value: 'day' },
  { label: 'Week', value: 'week' },
  { label: 'Month', value: 'month' },
  { label: 'Quarter', value: 'quarter' },
  { label: 'Year', value: 'year' },
];

const EMPTY_POINTS: ShapTemporalPoint[] = [];

function pointPayload(points: ShapTemporalPoint[]): string {
  return JSON.stringify(points);
}

export function ShapTemporalView({ jobId, models }: ShapTemporalViewProps) {
  const setDashboardTab = useNavigationStore((state) => state.setDashboardTab);
  const [period, setPeriod] = useState<(typeof PERIODS)[number]['value']>('month');
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [loaded, setLoaded] = useState<{
    key: string;
    points: ShapTemporalPoint[];
    features: string[];
    split: string;
    nRows: number;
    nAvailable: number;
    sampled: boolean;
    error: string | null;
  } | null>(null);

  const modelKey = models.map((model) => model.id).join('\n');
  const featureKey = selectedFeatures.join('\n');
  const requestKey = `${jobId ?? ''}|${modelKey}|${period}|${featureKey}`;
  const labels = useMemo(() => {
    const map: Record<string, string> = {};
    for (const model of models) map[model.id] = model.label;
    return map;
  }, [models]);

  useEffect(() => {
    if (!jobId || models.length === 0) return undefined;
    let cancelled = false;
    const key = requestKey;
    fetchShapTemporal({
      job_id: jobId,
      model_ids: models.map((model) => model.id),
      split: 'train',
      period,
      features: selectedFeatures.length > 0 ? selectedFeatures : undefined,
    })
      .then((response) => {
        if (cancelled) return;
        setLoaded({
          key,
          points: response.points,
          features: response.features,
          split: response.split,
          nRows: response.n_rows,
          nAvailable: response.n_available,
          sampled: response.sampled,
          error: null,
        });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setLoaded({
          key,
          points: [],
          features: [],
          split: 'train',
          nRows: 0,
          nAvailable: 0,
          sampled: false,
          error: err instanceof Error ? err.message : 'Could not load SHAP over time',
        });
      });
    return () => {
      cancelled = true;
    };
  }, [featureKey, jobId, modelKey, models, period, requestKey, selectedFeatures]);

  const current = loaded?.key === requestKey ? loaded : null;
  const points = current?.points ?? EMPTY_POINTS;
  const features = current?.features ?? [];
  const error = current?.error ?? null;
  const loading = Boolean(jobId) && models.length > 0 && current == null;
  const showResampleLink = Boolean(error && error.includes(RESAMPLE_IMPORTANCE_HINT));
  const featureOptions = features.map((feature) => ({ label: feature, value: feature }));

  if (!jobId) {
    return (
      <div className="flex items-center gap-2 text-sm text-[var(--text-muted)] p-4" data-testid="shap-temporal">
        <AlertCircle className="w-4 h-4" />
        SHAP over time needs a fitted workflow from this run.
      </div>
    );
  }

  if (models.length === 0) {
    return (
      <div className="flex items-center gap-2 text-sm text-[var(--text-muted)] p-4" data-testid="shap-temporal">
        <AlertCircle className="w-4 h-4" />
        Select a model with a fitted workflow to plot SHAP over time.
      </div>
    );
  }

  return (
    <div className="space-y-3" data-testid="shap-temporal">
      <div className="flex flex-wrap items-end gap-3">
        <Select
          label="Period"
          aria-label="SHAP period"
          value={period}
          options={PERIODS}
          onChange={(value) => setPeriod(value as (typeof PERIODS)[number]['value'])}
        />
        <MultiSelect
          label="Features"
          aria-label="SHAP features"
          options={featureOptions}
          value={selectedFeatures}
          onChange={setSelectedFeatures}
          placeholder="All features"
        />
      </div>
      {loading && <p className="text-sm text-[var(--text-muted)]">Loading SHAP over time…</p>}
      {error && (
        <div className="space-y-2 p-4" role="alert" data-testid="shap-temporal-unavailable">
          <div className="flex items-start gap-2 text-sm text-[var(--text-muted)]">
            <AlertCircle className="w-4 h-4 mt-0.5" />
            <p>{error}</p>
          </div>
          {showResampleLink && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              data-testid="shap-resample-link"
              onClick={() => setDashboardTab('whatif')}
            >
              Use resample importance instead
            </Button>
          )}
        </div>
      )}
      {!error && current && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {models.map((model) => {
            const modelPoints = points.filter((point) => point.model_id === model.id);
            const series = Array.from(new Set(modelPoints.map((point) => point.feature)));
            return (
              <article
                key={model.id}
                data-testid="shap-temporal-panel"
                data-model-id={model.id}
                data-split={current.split}
                data-n-rows={String(current.nRows)}
                data-n-available={String(current.nAvailable)}
                data-sampled={current.sampled ? 'true' : 'false'}
                data-points={pointPayload(modelPoints)}
                className="rounded-md border border-[var(--border)] p-3"
              >
                <h3 className="text-sm font-medium mb-2">{labels[model.id] || model.id}</h3>
                <Plot
                  data={series.map((feature) => {
                    const rows = modelPoints.filter((point) => point.feature === feature);
                    return {
                      x: rows.map((point) => point.period),
                      y: rows.map((point) => point.mean_abs_shap),
                      type: 'scatter' as const,
                      mode: 'lines+markers' as const,
                      name: feature,
                    };
                  })}
                  layout={{
                    margin: { t: 10, r: 10, b: 40, l: 48 },
                    height: 280,
                    paper_bgcolor: 'rgba(0,0,0,0)',
                    plot_bgcolor: 'rgba(0,0,0,0)',
                    xaxis: { title: { text: period } },
                    yaxis: { title: { text: 'Mean |SHAP|' } },
                    showlegend: true,
                  }}
                  config={{ responsive: true, displayModeBar: false }}
                  style={{ width: '100%', height: '280px' }}
                />
                <p className="text-xs text-[var(--text-muted)] mt-1">
                  {current.split} · {current.nRows} row{current.nRows === 1 ? '' : 's'} explained
                  {current.sampled ? ` (sampled from ${current.nAvailable})` : ''}
                </p>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
