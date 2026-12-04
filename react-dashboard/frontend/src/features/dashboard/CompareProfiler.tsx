/**
 * Side-by-side prediction profiler for the models selected on Compare.
 * One shared x slider, one What-If sweep per model. The numbers rendered
 * are the arrays returned by POST /api/whatif/profiler.
 */

import { useEffect, useMemo, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { Select } from '../../components/ui/Select';
import {
  getFeatureMetadata,
  whatIfProfiler,
  type FeatureInfo,
  type ProfilerCurve,
} from '../../api/whatif';
import { gridLength, readingAt, type ProfilerModelRef } from './compareProfilerUtils';

export interface CompareProfilerProps {
  workflowId: string;
  models: ProfilerModelRef[];
}

function sparkline(predictions: number[], index: number): { path: string; marker: number } {
  if (predictions.length < 2) return { path: '', marker: 0 };
  const min = Math.min(...predictions);
  const max = Math.max(...predictions);
  const span = max - min || 1;
  const width = 280;
  const height = 88;
  const path = predictions
    .map((prediction, i) => {
      const x = (i / (predictions.length - 1)) * width;
      const y = height - ((prediction - min) / span) * (height - 8) - 4;
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  const marker = (Math.min(index, predictions.length - 1) / (predictions.length - 1)) * width;
  return { path, marker };
}

export function CompareProfiler({ workflowId, models }: CompareProfilerProps) {
  const [features, setFeatures] = useState<FeatureInfo[]>([]);
  const [featureName, setFeatureName] = useState('');
  const [curves, setCurves] = useState<ProfilerCurve[] | null>(null);
  const [index, setIndex] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const modelKey = models.map((model) => model.id).join('\n');
  const labels = useMemo(() => {
    const map: Record<string, string> = {};
    for (const model of models) map[model.id] = model.label;
    return map;
  }, [models]);

  useEffect(() => {
    let cancelled = false;
    const first = models[0]?.id;
    if (!workflowId || !first) return undefined;
    getFeatureMetadata(workflowId, first)
      .then((meta) => {
        if (cancelled) return;
        const numeric = meta.features.filter(
          (feature) =>
            feature.type === 'numeric' &&
            feature.min != null &&
            feature.max != null &&
            feature.min < feature.max,
        );
        setFeatures(numeric);
        setFeatureName((current) =>
          current && numeric.some((feature) => feature.name === current)
            ? current
            : numeric[0]?.name || '',
        );
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setFeatures([]);
        setError(err instanceof Error ? err.message : 'Could not load profiler features');
      });
    return () => {
      cancelled = true;
    };
  }, [workflowId, modelKey, models]);

  const feature = features.find((item) => item.name === featureName) || null;

  useEffect(() => {
    if (!feature || models.length < 2) {
      return undefined;
    }
    let cancelled = false;
    const start = window.setTimeout(() => {
      if (cancelled) return;
      setLoading(true);
      setError(null);
    }, 0);
    const baseline: Record<string, unknown> = {};
    for (const item of features) {
      if (item.name === feature.name) continue;
      if (item.mean != null) baseline[item.name] = item.mean;
    }
    whatIfProfiler({
      workflow_id: workflowId,
      model_ids: models.map((model) => model.id),
      vary_feature: feature.name,
      baseline_features: baseline,
      vary_min: feature.min,
      vary_max: feature.max,
      n_points: 21,
    })
      .then((response) => {
        if (cancelled) return;
        setCurves(response.curves);
        const length = gridLength(response.curves);
        setIndex(length > 0 ? Math.floor((length - 1) / 2) : 0);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setCurves(null);
        setError(err instanceof Error ? err.message : 'Profiler request failed');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
      window.clearTimeout(start);
    };
  }, [workflowId, modelKey, feature, features, models]);

  const activeCurves = feature && models.length >= 2 ? curves : null;
  const showLoading = Boolean(feature && models.length >= 2 && loading);
  const reading = activeCurves ? readingAt(activeCurves, labels, index) : null;
  const length = activeCurves ? gridLength(activeCurves) : 0;

  return (
    <div className="space-y-3" data-testid="prediction-profiler">
      <p className="text-xs text-[var(--text-muted)]">
        Each panel is the What-If sweep for that model. Other numeric features stay at
        their training means. The marker is one point on the shared grid returned by
        the profiler endpoint.
      </p>
      {features.length > 0 && (
        <Select
          aria-label="Profiler variable"
          value={featureName}
          onChange={setFeatureName}
          options={features.map((item) => ({ value: item.name, label: item.name }))}
        />
      )}
      {showLoading && (
        <p className="text-sm text-[var(--text-muted)] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin" />
          Scoring the selected models
        </p>
      )}
      {error && <p className="text-sm text-red-600">{error}</p>}
      {reading && length > 1 && (
        <label className="block text-sm text-[var(--text-secondary)]">
          Shared position
          <input
            className="block w-full mt-1"
            type="range"
            aria-label="Profiler position"
            min={0}
            max={length - 1}
            step={1}
            value={Math.min(index, length - 1)}
            onChange={(event) => setIndex(Number(event.target.value))}
          />
          <span data-testid="profiler-x">{reading.featureValue}</span>
        </label>
      )}
      <div className="grid gap-3 md:grid-cols-2">
        {reading?.rows.map((row) => {
          const curve = activeCurves?.find((item) => item.model_id === row.modelId);
          const drawn = curve ? sparkline(curve.predictions, index) : { path: '', marker: 0 };
          return (
            <section
              key={row.modelId}
              data-testid="profiler-curve"
              data-model-id={row.modelId}
              className="border border-[var(--border-primary)] rounded-md p-3"
            >
              <h3 className="text-sm font-medium text-[var(--text-primary)]">{row.label}</h3>
              {row.error ? (
                <p className="text-sm text-red-600">{row.error}</p>
              ) : (
                <p data-testid="profiler-reading" data-prediction={String(row.prediction)}>
                  {row.prediction}
                </p>
              )}
              {drawn.path && (
                <svg viewBox="0 0 280 88" width="280" height="88" role="img" aria-label={`${row.label} profile`}>
                  <path d={drawn.path} fill="none" stroke="#3498DB" strokeWidth="2" />
                  <line x1={drawn.marker} y1="0" x2={drawn.marker} y2="88" stroke="#2C3E50" />
                </svg>
              )}
            </section>
          );
        })}
      </div>
    </div>
  );
}
