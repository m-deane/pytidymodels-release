/**
 * Quick Compare Panel
 * Side-by-side comparison of 2-3 selected models.
 * Shows metric table with better/worse highlighting, overlaid time series,
 * residual comparison, and coefficient comparison.
 */

import { useMemo, useState } from 'react';
import { SafePlot as Plot } from '../charts/SafePlot';
import { Badge } from '../ui/Badge';
import type { RankedModel, OutputRow, CoefficientRow } from '../../types/modelResults';
import { outputTimestamp } from '../../utils/outputDates';
import { formatMda, isMdaMetric } from '../../utils/metricCalculations';

type SplitType = 'test' | 'train' | 'all';

const COMPARE_COLORS = ['#10b981', '#3b82f6', '#f59e0b', '#ef4444', '#8b5cf6'];

interface QuickComparePanelProps {
  models: RankedModel[];
  outputs: OutputRow[];
  coefficients: CoefficientRow[];
  isDark: boolean;
}

/** Metrics where lower is better */
const LOWER_IS_BETTER = new Set([
  'test_rmse', 'test_mae', 'test_mape', 'test_smape',
  'train_rmse', 'train_mae', 'train_mape', 'train_smape',
  'max_p_value', 'max_vif',
]);

/** Metrics where higher is better */
const HIGHER_IS_BETTER = new Set([
  'test_rsq', 'test_mda', 'train_rsq', 'train_mda',
]);

/** Target-based metrics */
const TARGET_METRICS: Record<string, number> = {
  durbin_watson: 2,
};

interface MetricDef {
  key: string;
  label: string;
}

const COMPARE_METRICS_BY_SPLIT: Record<SplitType, MetricDef[]> = {
  test: [
    { key: 'test_rmse', label: 'RMSE' },
    { key: 'test_mae', label: 'MAE' },
    { key: 'test_smape', label: 'SMAPE' },
    { key: 'test_rsq', label: 'R²' },
    { key: 'test_mda', label: 'MDA' },
    { key: 'durbin_watson', label: 'Durbin-Watson' },
    { key: 'max_p_value', label: 'Max p-value' },
    { key: 'max_vif', label: 'Max VIF' },
  ],
  train: [
    { key: 'train_rmse', label: 'RMSE' },
    { key: 'train_mae', label: 'MAE' },
    { key: 'train_smape', label: 'SMAPE' },
    { key: 'train_rsq', label: 'R²' },
    { key: 'train_mda', label: 'MDA' },
    { key: 'durbin_watson', label: 'Durbin-Watson' },
    { key: 'max_p_value', label: 'Max p-value' },
    { key: 'max_vif', label: 'Max VIF' },
  ],
  all: [
    { key: 'train_rmse', label: 'Train RMSE' },
    { key: 'test_rmse', label: 'Test RMSE' },
    { key: 'train_mae', label: 'Train MAE' },
    { key: 'test_mae', label: 'Test MAE' },
    { key: 'train_rsq', label: 'Train R²' },
    { key: 'test_rsq', label: 'Test R²' },
    { key: 'durbin_watson', label: 'Durbin-Watson' },
  ],
};

function getVal(model: RankedModel, key: string): number | undefined {
  return (model as unknown as Record<string, unknown>)[key] as number | undefined;
}

function bestIndex(values: (number | undefined)[], key: string): number {
  const defined = values.map((v, i) => ({ v, i })).filter(({ v }) => v !== undefined && !isNaN(v!));
  if (defined.length === 0) return -1;

  if (LOWER_IS_BETTER.has(key)) {
    return defined.reduce((best, cur) => (cur.v! < best.v! ? cur : best)).i;
  }
  if (HIGHER_IS_BETTER.has(key)) {
    return defined.reduce((best, cur) => (cur.v! > best.v! ? cur : best)).i;
  }
  if (key in TARGET_METRICS) {
    const target = TARGET_METRICS[key];
    return defined.reduce((best, cur) =>
      Math.abs(cur.v! - target) < Math.abs(best.v! - target) ? cur : best
    ).i;
  }
  return -1;
}

export function QuickComparePanel({ models, outputs, coefficients, isDark }: QuickComparePanelProps) {
  const modelIds = models.map((m) => m.model_id);
  const [splitType, setSplitType] = useState<SplitType>('test');

  const compareMetrics = COMPARE_METRICS_BY_SPLIT[splitType];

  // H7: Win counting - count how many metrics each model wins
  const winCounts = useMemo(() => {
    const counts = new Map<number, number>();
    models.forEach((_, idx) => counts.set(idx, 0));

    for (const metric of compareMetrics) {
      const values = models.map((m) => getVal(m, metric.key));
      const best = bestIndex(values, metric.key);
      if (best >= 0) {
        counts.set(best, (counts.get(best) || 0) + 1);
      }
    }
    return counts;
  }, [models, compareMetrics]);

  // H7: Overall winner (model with most wins, handle ties)
  const overallWinner = useMemo(() => {
    const maxWins = Math.max(...winCounts.values());
    if (maxWins === 0) return null;
    const winners = [...winCounts.entries()].filter(([, w]) => w === maxWins);
    if (winners.length === 1) return { index: winners[0][0], tied: false };
    return { index: winners[0][0], tied: true, tiedIndices: winners.map(([i]) => i) };
  }, [winCounts]);

  // Time series traces
  const timeSeriesTraces = useMemo(() => {
    const traces: Plotly.Data[] = [];

    // Actuals from first model
    const splitFilter = splitType === 'all' ? () => true : (o: OutputRow) => o.split === splitType;
    const firstOutputs = outputs
      .filter((o) => o.model_id === modelIds[0] && o.date && splitFilter(o))
      .sort((a, b) => new Date(a.date!).getTime() - new Date(b.date!).getTime());

    if (firstOutputs.length > 0) {
      traces.push({
        x: firstOutputs.map((o) => outputTimestamp(o.date) ?? ''),
        y: firstOutputs.map((o) => o.actuals),
        type: 'scatter',
        mode: 'lines',
        name: 'Actuals',
        line: { color: 'var(--on-surface)', width: 2 },
      });
    }

    models.forEach((model, idx) => {
      const modelOutputs = outputs
        .filter((o) => o.model_id === model.model_id && o.date && splitFilter(o))
        .sort((a, b) => new Date(a.date!).getTime() - new Date(b.date!).getTime());

      if (modelOutputs.length === 0) return;

      traces.push({
        x: modelOutputs.map((o) => outputTimestamp(o.date) ?? ''),
        y: modelOutputs.map((o) => o.fitted),
        type: 'scatter',
        mode: 'lines',
        name: `${model.model} (Fitted)`,
        line: { color: COMPARE_COLORS[idx], width: 1.5, dash: 'dot' },
      });
    });

    return traces;
  }, [models, outputs, modelIds, isDark, splitType]);

  // Residual traces
  const residualTraces = useMemo(() => {
    const traces: Plotly.Data[] = [];

    const splitFilter = splitType === 'all' ? () => true : (o: OutputRow) => o.split === splitType;
    models.forEach((model, idx) => {
      const modelOutputs = outputs
        .filter((o) => o.model_id === model.model_id && o.date && splitFilter(o))
        .sort((a, b) => new Date(a.date!).getTime() - new Date(b.date!).getTime());

      if (modelOutputs.length === 0) return;

      traces.push({
        x: modelOutputs.map((o) => outputTimestamp(o.date) ?? ''),
        y: modelOutputs.map((o) => o.residuals),
        type: 'scatter',
        mode: 'lines',
        name: `${model.model}`,
        line: { color: COMPARE_COLORS[idx], width: 1.5 },
      });
    });

    return traces;
  }, [models, outputs, splitType]);

  // Coefficients per model
  const coefByModel = useMemo(() => {
    const map = new Map<string, Map<string, CoefficientRow>>();
    for (const model of models) {
      const modelCoefs = coefficients.filter((c) => c.model_id === model.model_id);
      const coefMap = new Map<string, CoefficientRow>();
      for (const c of modelCoefs) {
        coefMap.set(c.variable, c);
      }
      map.set(model.model_id, coefMap);
    }
    return map;
  }, [models, coefficients]);

  const allVariables = useMemo(() => {
    const vars = new Set<string>();
    for (const [, coefMap] of coefByModel) {
      for (const v of coefMap.keys()) vars.add(v);
    }
    return [...vars].sort();
  }, [coefByModel]);

  const plotLayout = (title: string, yTitle: string, zeroline = false) => ({
    title: { text: title },
    xaxis: { title: { text: 'Date' }, gridcolor: 'var(--border)' },
    yaxis: {
      title: { text: yTitle },
      gridcolor: 'var(--border)',
      zeroline,
      zerolinecolor: zeroline ? '#ef4444' : undefined,
    },
    paper_bgcolor: 'var(--surface)',
    plot_bgcolor: 'var(--surface)',
    font: { color: 'var(--on-surface)' },
    legend: { orientation: 'h' as const, y: -0.25, x: 0.5, xanchor: 'center' as const },
    margin: { t: 40, b: 70, l: 60, r: 20 },
    hovermode: 'x unified' as const,
  });

  return (
    <div className="space-y-6">
      {/* Model badges and split selector */}
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div className="flex items-center gap-3 flex-wrap">
          <span className="text-sm font-medium text-[var(--text-muted)]">Comparing:</span>
          {models.map((m, idx) => (
            <Badge
              key={m.model_id}
              variant="outline"
              size="sm"
              style={{ borderColor: COMPARE_COLORS[idx % COMPARE_COLORS.length], color: COMPARE_COLORS[idx % COMPARE_COLORS.length] }}
            >
              {m.model}{m.engine ? ` [${m.engine}]` : ''} ({m.wflow_id})
            </Badge>
          ))}
        </div>
        <div className="flex items-center gap-1 bg-[var(--bg-secondary)] rounded-lg p-0.5">
          {(['test', 'train', 'all'] as SplitType[]).map((s) => (
            <button
              key={s}
              onClick={() => setSplitType(s)}
              className={`px-3 py-1 text-xs font-medium rounded-md transition-colors ${
                splitType === s
                  ? 'bg-[var(--primary)] text-[var(--on-primary)] shadow-sm'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)]'
              }`}
            >
              {s === 'all' ? 'All' : s.charAt(0).toUpperCase() + s.slice(1)}
            </button>
          ))}
        </div>
      </div>

      {/* H7: Overall winner announcement */}
      {overallWinner && (
        <div className="rounded-lg border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)] bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] px-4 py-2">
          {overallWinner.tied ? (
            <span className="text-sm font-medium text-[var(--accent-text)]">
              Tied: {overallWinner.tiedIndices!.map((i) => models[i]?.model).join(' & ')} ({winCounts.get(overallWinner.index)} wins each)
            </span>
          ) : (
            <span className="text-sm font-medium text-[var(--accent-text)]">
              Overall Winner: {models[overallWinner.index]?.model} ({winCounts.get(overallWinner.index)} / {compareMetrics.length} metrics)
            </span>
          )}
        </div>
      )}

      {/* Metric comparison table */}
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-[var(--border-primary)]">
              <th className="text-left py-2 px-3 font-medium text-[var(--text-muted)]">Metric</th>
              {models.map((m, idx) => (
                <th
                  key={m.model_id}
                  className="text-right py-2 px-3 font-medium"
                  style={{ color: COMPARE_COLORS[idx] }}
                >
                  <div className="flex flex-col items-end">
                    <span>{m.model}</span>
                    {m.engine && (
                      <span className="text-xs font-normal opacity-70">{m.engine}</span>
                    )}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {compareMetrics.map((metric) => {
              const values = models.map((m) => getVal(m, metric.key));
              const best = bestIndex(values, metric.key);

              return (
                <tr key={metric.key} className="border-b border-[var(--border-primary)]">
                  <td className="py-2 px-3 text-[var(--text-muted)]">{metric.label}</td>
                  {values.map((val, idx) => (
                    <td
                      key={models[idx].model_id}
                      className={`py-2 px-3 text-right ${idx === best ? 'font-bold' : ''}`}
                      style={idx === best ? { color: COMPARE_COLORS[idx] } : undefined}
                    >
                      {val !== undefined && !isNaN(val) ? (isMdaMetric(metric.key) ? formatMda(val) : val.toFixed(4)) : '-'}
                      {idx === best && val !== undefined && (
                        <span className="ml-1 text-xs text-[var(--accent-text)]">&#9733;</span>
                      )}
                    </td>
                  ))}
                </tr>
              );
            })}
            {/* H7: Win counting summary row */}
            <tr className="border-t-2 border-[var(--border-primary)] bg-[var(--bg-tertiary)]">
              <td className="py-2 px-3 font-semibold text-[var(--text-primary)]">Wins</td>
              {models.map((m, idx) => (
                <td key={m.model_id} className="py-2 px-3 text-right font-bold" style={{ color: COMPARE_COLORS[idx] }}>
                  {winCounts.get(idx) || 0} / {compareMetrics.length}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>

      {/* Hyperparameters comparison */}
      {models.some((m) => m.parameters) && (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-[var(--border-primary)]">
                <th className="text-left py-2 px-3 font-medium text-[var(--text-muted)]">Hyperparameter</th>
                {models.map((m, idx) => (
                  <th
                    key={m.model_id}
                    className="text-right py-2 px-3 font-medium"
                    style={{ color: COMPARE_COLORS[idx] }}
                  >
                    {m.model}{m.engine ? ` [${m.engine}]` : ''}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(() => {
                // Collect all hyperparameter keys across models
                const allParams: Record<string, Record<string, string>> = {};
                models.forEach((m) => {
                  if (!m.parameters) return;
                  try {
                    const params = typeof m.parameters === 'string'
                      ? JSON.parse(m.parameters)
                      : m.parameters;
                    for (const [k, v] of Object.entries(params)) {
                      if (!allParams[k]) allParams[k] = {};
                      allParams[k][m.model_id] = String(v);
                    }
                  } catch {
                    // Skip malformed parameters
                  }
                });
                const paramKeys = Object.keys(allParams).sort();
                if (paramKeys.length === 0) return null;
                return paramKeys.map((paramKey) => (
                  <tr key={paramKey} className="border-b border-[var(--border-primary)]">
                    <td className="py-1.5 px-3 text-[var(--text-muted)] font-mono text-xs">{paramKey}</td>
                    {models.map((m) => {
                      const val = allParams[paramKey]?.[m.model_id];
                      return (
                        <td key={m.model_id} className="py-1.5 px-3 text-right text-[var(--text-secondary)] font-mono text-xs">
                          {val ?? '-'}
                        </td>
                      );
                    })}
                  </tr>
                ));
              })()}
            </tbody>
          </table>
        </div>
      )}

      {/* Time series overlay */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {timeSeriesTraces.length > 0 && (
          <Plot
            data={timeSeriesTraces}
            layout={plotLayout('Fitted vs Actuals (Test)', 'Value')}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: '100%', height: '500px' }}
          />
        )}

        {residualTraces.length > 0 && (
          <Plot
            data={residualTraces}
            layout={plotLayout('Residuals (Test)', 'Residual', true)}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: '100%', height: '500px' }}
          />
        )}
      </div>

      {/* Coefficient comparison */}
      {allVariables.length > 0 && (
        <div className="overflow-x-auto max-h-64">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-[var(--border-primary)]">
                <th className="text-left py-2 px-3 font-medium text-[var(--text-muted)]">Variable</th>
                {models.map((m, idx) => (
                  <th key={m.model_id} className="text-right py-2 px-3 font-medium" style={{ color: COMPARE_COLORS[idx] }}>
                    {m.model}{m.engine ? ` [${m.engine}]` : ''} (coef)
                  </th>
                ))}
                {models.map((m, idx) => (
                  <th key={`${m.model_id}-p`} className="text-right py-2 px-3 font-medium" style={{ color: COMPARE_COLORS[idx] }}>
                    p-value
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {allVariables.map((v) => (
                <tr key={v} className="border-b border-[var(--border-primary)]">
                  <td className="py-1.5 px-3 text-[var(--text-primary)] font-mono text-xs">{v}</td>
                  {models.map((m) => {
                    const coef = coefByModel.get(m.model_id)?.get(v);
                    return (
                      <td key={m.model_id} className="py-1.5 px-3 text-right text-[var(--text-secondary)]">
                        {coef && coef.coefficient != null && !isNaN(coef.coefficient) ? coef.coefficient.toFixed(4) : '-'}
                      </td>
                    );
                  })}
                  {models.map((m) => {
                    const coef = coefByModel.get(m.model_id)?.get(v);
                    const pVal = coef?.p_value;
                    return (
                      <td
                        key={`${m.model_id}-p`}
                        className={`py-1.5 px-3 text-right ${pVal != null && pVal < 0.05 ? 'text-[var(--success-text)]' : 'text-[var(--text-muted)]'}`}
                      >
                        {pVal != null ? pVal.toFixed(4) : '-'}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
