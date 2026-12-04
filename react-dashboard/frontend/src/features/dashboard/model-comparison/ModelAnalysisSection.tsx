/**
 * ModelAnalysisSection - Single model analysis with coefficients table and diagnostic plots.
 * C2: Added ACF/PACF, Actual vs Fitted Time Series, Feature Importance views
 * H5: Added importance, std_error, vif, z_stat columns to coefficients
 * H6: Changed Actual vs Fitted from scatter to time series overlay
 */

import { useState, useMemo } from 'react';
import { SafePlot as Plot } from '../../../components/charts/SafePlot';
import { Table2, Target, AlertCircle, SlidersHorizontal } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../../components/ui/Card';
import { Button } from '../../../components/ui/Button';
import { Badge } from '../../../components/ui/Badge';
import { MetricTooltip } from '../../../components/ui/MetricTooltip';
import { getMetricColor, formatMetricValue } from './helpers';
import type { OutputRow, CoefficientRow, ModelAnalysisView } from '../../../types/modelResults';
import { PartialResidualView, type PartialResidualModel } from './PartialResidualView';
import { ShapTemporalView } from './ShapTemporalView';
import { outputTimestamp } from '../../../utils/outputDates';

interface ModelAnalysisSectionProps {
  modelId: string;
  outputs: OutputRow[];
  coefficients: CoefficientRow[];
  stats?: Array<Record<string, unknown>>;
  isDark: boolean;
  groupFilter?: string[];
  jobId?: string;
  compareModels?: PartialResidualModel[];
}

const ANALYSIS_VIEWS: { key: ModelAnalysisView; label: string }[] = [
  { key: 'actual_vs_fitted', label: 'Actual vs Fitted' },
  { key: 'resid_vs_fitted', label: 'Resid vs Fitted' },
  { key: 'residual_diag', label: 'Residual Diag' },
  { key: 'acf_pacf', label: 'ACF/PACF' },
  { key: 'shap_summary', label: 'Feature Importance' },
  { key: 'scatterplot', label: 'Scatter (Pred vs Actual)' },
  { key: 'partial_resid', label: 'Partial residuals' },
  { key: 'shap_temporal', label: 'SHAP over time' },
];

/**
 * Compute autocorrelation function for a series
 */
function computeACF(values: number[], maxLag: number): number[] {
  const n = values.length;
  if (n === 0) return [];
  const mean = values.reduce((s, v) => s + v, 0) / n;
  const variance = values.reduce((s, v) => s + (v - mean) ** 2, 0) / n;
  if (variance === 0) return new Array(maxLag + 1).fill(0);

  const acf: number[] = [];
  for (let lag = 0; lag <= maxLag; lag++) {
    let sum = 0;
    for (let i = lag; i < n; i++) {
      sum += (values[i] - mean) * (values[i - lag] - mean);
    }
    acf.push(sum / (n * variance));
  }
  return acf;
}

/**
 * Compute partial autocorrelation using Durbin-Levinson recursion
 */
function computePACF(acfValues: number[], maxLag: number): number[] {
  if (acfValues.length <= 1) return [];

  const pacf: number[] = [1]; // lag 0
  const phi: number[][] = [];

  for (let k = 1; k <= maxLag; k++) {
    if (k === 1) {
      pacf.push(acfValues[1]);
      phi[1] = [0, acfValues[1]];
    } else {
      let num = acfValues[k];
      let den = 1;
      for (let j = 1; j < k; j++) {
        num -= phi[k - 1][j] * acfValues[k - j];
        den -= phi[k - 1][j] * acfValues[j];
      }
      const pkk = den === 0 ? 0 : num / den;
      pacf.push(pkk);

      phi[k] = new Array(k + 1).fill(0);
      phi[k][k] = pkk;
      for (let j = 1; j < k; j++) {
        phi[k][j] = phi[k - 1][j] - pkk * phi[k - 1][k - j];
      }
    }
  }

  return pacf;
}

/**
 * Reads a CSS custom property's LIVE value off the document root. Plotly
 * consumes literal colour strings (not CSS `var()` references) for its
 * paper/plot/font/gridline chrome, so passing `'var(--token)'` directly would
 * not resolve — mirrors the fix in `components/charts/plotlyTheme.ts`
 * (2026-07-07 palette-awareness note) so charts here follow the active named
 * palette (Ayu Owl / Ayu Emerald / Mono / Night Owl / ...) instead of a
 * light/dark binary. `fallback` (the original isDark-ternary value) covers
 * SSR / no-document environments.
 */
function cssVar(name: string, fallback: string): string {
  if (typeof document === 'undefined' || typeof getComputedStyle === 'undefined') return fallback;
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value.length > 0 ? value : fallback;
}

export function ModelAnalysisSection({
  modelId,
  outputs,
  coefficients,
  stats,
  isDark,
  groupFilter,
  jobId,
  compareModels,
}: ModelAnalysisSectionProps) {
  const [analysisView, setAnalysisView] = useState<ModelAnalysisView>('actual_vs_fitted');

  const modelOutputs = useMemo(() => outputs.filter((o) => o.model_id === modelId), [outputs, modelId]);

  const modelCoefs = useMemo(() => {
    let coefs = coefficients.filter((c) => c.model_id === modelId);

    // If a group filter is active, use it to select which group's coefficients to show.
    // If multiple groups match (or no filter), fall back to the first available group
    // so we never show a concatenated mix from multiple groups.
    const hasGroups = coefs.some((c) => c.group != null && c.group !== '');
    if (hasGroups) {
      const activeGroups = groupFilter && groupFilter.length > 0 ? groupFilter : null;
      if (activeGroups) {
        const filtered = coefs.filter((c) => activeGroups.includes(c.group ?? ''));
        // If exactly one group matched, use it; otherwise fall back to first group
        const matchedGroups = [...new Set(filtered.map((c) => c.group))];
        const fallbackGroup = matchedGroups[0] ?? coefs[0]?.group;
        coefs = matchedGroups.length === 1 ? filtered : coefs.filter((c) => c.group === fallbackGroup);
      } else {
        // No group filter active — show first group only
        const firstGroup = coefs[0]?.group;
        coefs = coefs.filter((c) => c.group === firstGroup);
      }
    }

    // Sort by absolute coefficient value descending
    return [...coefs].sort((a, b) => Math.abs(b.coefficient ?? 0) - Math.abs(a.coefficient ?? 0));
  }, [coefficients, modelId, groupFilter]);

  // Extract hyperparameters from stats (hyperparam_* metric rows for this model)
  const hyperparams = useMemo(() => {
    if (!stats || stats.length === 0) return [];
    // Derive wflow_id from modelId: "wflow_id | model_type" → "wflow_id"
    const wflowId = modelId.includes(' | ') ? modelId.split(' | ')[0].trim() : modelId;
    const hpRows = stats.filter((s) => {
      const metric = String(s.metric ?? '');
      if (!metric.startsWith('hyperparam_')) return false;
      const sWflow = String(s.wflow_id ?? '');
      const sModelId = String(s.model_id ?? '');
      return sWflow === wflowId || sModelId === modelId;
    });
    // If grouped, pick first matching group (or the active group filter)
    const groups = [...new Set(hpRows.map((r) => r.group).filter(Boolean))];
    let filtered = hpRows;
    if (groups.length > 1) {
      const activeGroup = groupFilter && groupFilter.length > 0 ? groupFilter[0] : groups[0];
      filtered = hpRows.filter((r) => r.group === activeGroup || !r.group);
    }
    return filtered.map((r) => ({
      name: String(r.metric ?? '').replace('hyperparam_', ''),
      value: r.value,
    })).filter((p) => p.name !== 'engine');
  }, [stats, modelId, groupFilter]);

  // Extract engine name from stats
  const engineName = useMemo(() => {
    if (!stats) return null;
    const wflowId = modelId.includes(' | ') ? modelId.split(' | ')[0].trim() : modelId;
    const engineRow = stats.find((s) =>
      String(s.metric ?? '') === 'engine' &&
      (String(s.wflow_id ?? '') === wflowId || String(s.model_id ?? '') === modelId)
    );
    return engineRow ? String(engineRow.value ?? '') : null;
  }, [stats, modelId]);

  // H6: Actual vs Fitted as time series overlay (group-aware)
  const actualVsFittedTimeSeriesData = useMemo(() => {
    const validDate = (d: string | Date | undefined): boolean => {
      if (!d) return false;
      return !isNaN(new Date(d).getTime());
    };
    const toISO = (d: string | Date) => outputTimestamp(d) ?? '';

    const sorted = [...modelOutputs]
      .filter((o) => validDate(o.date))
      .sort((a, b) => new Date(a.date!).getTime() - new Date(b.date!).getTime());

    // Detect unique groups
    const groups = [...new Set(sorted.map((o) => o.group).filter(Boolean))];
    const isSingleGroup = groups.length <= 1;

    const traces: Plotly.Data[] = [];

    if (isSingleGroup) {
      // Single group or no groups: simple 3-trace view
      const trainData = sorted.filter((o) => o.split === 'train');
      const testData = sorted.filter((o) => o.split === 'test');

      if (sorted.length > 0) {
        traces.push({
          x: sorted.map((o) => toISO(o.date!)),
          y: sorted.map((o) => o.actuals),
          type: 'scatter',
          mode: 'lines',
          name: 'Actuals',
          line: { color: cssVar('--on-surface', '#e2e8f0'), width: 2 },
        });
      }

      if (trainData.length > 0) {
        traces.push({
          x: trainData.map((o) => toISO(o.date!)),
          y: trainData.map((o) => o.fitted),
          type: 'scatter',
          mode: 'lines',
          name: 'Fitted (Train)',
          line: { color: '#3b82f6', width: 1.5, dash: 'dot' },
        });
      }

      if (testData.length > 0) {
        traces.push({
          x: testData.map((o) => toISO(o.date!)),
          y: testData.map((o) => o.fitted),
          type: 'scatter',
          mode: 'lines',
          name: 'Fitted (Test)',
          line: { color: '#ef4444', width: 1.5, dash: 'dot' },
        });
      }
    } else {
      // Multiple groups: one actuals trace per group, colored by group
      const groupColors = [
        '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6',
        '#ec4899', '#14b8a6', '#f97316', '#6366f1', '#84cc16',
      ];

      groups.forEach((group, idx) => {
        const groupData = sorted.filter((o) => o.group === group);
        const color = groupColors[idx % groupColors.length];
        const showLegend = idx < 10; // Limit legend entries

        if (groupData.length > 0) {
          traces.push({
            x: groupData.map((o) => toISO(o.date!)),
            y: groupData.map((o) => o.actuals),
            type: 'scatter',
            mode: 'lines',
            name: `${group}`,
            line: { color, width: 1.5 },
            showlegend: showLegend,
            legendgroup: group,
          } as Plotly.Data);
        }
      });
    }

    return traces;
  }, [modelOutputs, isDark]);

  const residVsFittedData = useMemo(() => {
    return [
      {
        x: modelOutputs.map((o) => o.fitted),
        y: modelOutputs.map((o) => o.residuals),
        type: 'scatter' as const,
        mode: 'markers' as const,
        name: 'Residuals',
        marker: {
          color: modelOutputs.map((o) => o.residuals >= 0 ? '#10b981' : '#ef4444'),
          size: 6,
        },
      },
    ];
  }, [modelOutputs]);

  const residualHistData = useMemo(() => {
    return [
      {
        x: modelOutputs.map((o) => o.residuals),
        type: 'histogram' as const,
        name: 'Residuals',
        marker: { color: '#3b82f6' },
        nbinsx: 30,
      },
    ];
  }, [modelOutputs]);

  // C2: ACF/PACF data
  const acfPacfData = useMemo(() => {
    const residuals = modelOutputs
      .filter((o) => o.date && !isNaN(new Date(o.date).getTime()))
      .sort((a, b) => new Date(a.date!).getTime() - new Date(b.date!).getTime())
      .map((o) => o.residuals);

    if (residuals.length < 10) return null;

    const maxLag = Math.min(40, Math.floor(residuals.length / 2));
    const acf = computeACF(residuals, maxLag);
    const pacf = computePACF(acf, maxLag);

    const lags = Array.from({ length: maxLag + 1 }, (_, i) => i);
    const confBound = 1.96 / Math.sqrt(residuals.length);

    return { acf, pacf, lags, confBound };
  }, [modelOutputs]);

  // C2: Feature importance (from coefficient magnitudes)
  const featureImportanceData = useMemo(() => {
    if (modelCoefs.length === 0) return null;

    // Use importance if available, otherwise absolute coefficient
    const coefs = modelCoefs
      .filter((c) => c.variable !== 'Intercept' && c.variable !== '(Intercept)')
      .slice(0, 20); // Top 20

    const variables = coefs.map((c) => c.variable);
    const values = coefs.map((c) => {
      const importance = (c as Record<string, unknown>).importance;
      return typeof importance === 'number' ? importance : Math.abs(c.coefficient ?? 0);
    });

    return { variables, values };
  }, [modelCoefs]);

  // Scatter plot (Predicted vs Actual)
  const scatterData = useMemo(() => {
    const trainData = modelOutputs.filter((o) => o.split === 'train');
    const testData = modelOutputs.filter((o) => o.split === 'test');

    return [
      {
        x: trainData.map((o) => o.actuals),
        y: trainData.map((o) => o.fitted),
        type: 'scatter' as const,
        mode: 'markers' as const,
        name: 'Train',
        marker: { color: '#3b82f6', size: 6 },
      },
      {
        x: testData.map((o) => o.actuals),
        y: testData.map((o) => o.fitted),
        type: 'scatter' as const,
        mode: 'markers' as const,
        name: 'Test',
        marker: { color: '#ef4444', size: 6 },
      },
      ...(modelOutputs.length > 0 ? [{
        x: [Math.min(...modelOutputs.map((o) => o.actuals)), Math.max(...modelOutputs.map((o) => o.actuals))],
        y: [Math.min(...modelOutputs.map((o) => o.actuals)), Math.max(...modelOutputs.map((o) => o.actuals))],
        type: 'scatter' as const,
        mode: 'lines' as const,
        name: 'Perfect Fit',
        line: { color: '#10b981', dash: 'dash' as const },
      }] : []),
    ];
  }, [modelOutputs]);

  const plotLayout: Partial<Plotly.Layout> = {
    paper_bgcolor: cssVar('--surface', '#1e293b'),
    plot_bgcolor: cssVar('--surface', '#1e293b'),
    font: { color: cssVar('--on-surface', '#e2e8f0') },
    margin: { t: 40, b: 50, l: 60, r: 20 },
    xaxis: { gridcolor: cssVar('--border', '#334155') },
    yaxis: { gridcolor: cssVar('--border', '#334155') },
  };

  function renderPlot() {
    const loadsFromFit = analysisView === 'partial_resid' || analysisView === 'shap_temporal';
    if (modelOutputs.length === 0 && !loadsFromFit) {
      return (
        <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
          <AlertCircle className="w-5 h-5 mr-2" />
          No output data available for this model
        </div>
      );
    }

    switch (analysisView) {
      case 'actual_vs_fitted':
        return (
          <Plot
            data={actualVsFittedTimeSeriesData}
            layout={{
              ...plotLayout,
              title: { text: 'Actual vs Fitted (Time Series)' },
              xaxis: { ...plotLayout.xaxis, title: { text: 'Date' } },
              yaxis: { ...plotLayout.yaxis, title: { text: 'Value' } },
              hovermode: 'x unified' as const,
              legend: { orientation: 'h' as const, y: -0.2, x: 0.5, xanchor: 'center' as const },
            }}
            config={{ responsive: true }}
            style={{ width: '100%', height: '500px' }}
          />
        );

      case 'resid_vs_fitted':
        return (
          <Plot
            data={residVsFittedData}
            layout={{
              ...plotLayout,
              title: { text: 'Residuals vs Fitted' },
              xaxis: { ...plotLayout.xaxis, title: { text: 'Fitted' }, zeroline: true },
              yaxis: { ...plotLayout.yaxis, title: { text: 'Residual' }, zeroline: true, zerolinecolor: '#ef4444' },
            }}
            config={{ responsive: true }}
            style={{ width: '100%', height: '500px' }}
          />
        );

      case 'residual_diag':
        return (
          <Plot
            data={residualHistData}
            layout={{
              ...plotLayout,
              title: { text: 'Residual Distribution' },
              xaxis: { ...plotLayout.xaxis, title: { text: 'Residual' } },
              yaxis: { ...plotLayout.yaxis, title: { text: 'Count' } },
            }}
            config={{ responsive: true }}
            style={{ width: '100%', height: '500px' }}
          />
        );

      case 'acf_pacf':
        if (!acfPacfData) {
          return (
            <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
              <AlertCircle className="w-5 h-5 mr-2" />
              Need at least 10 data points for ACF/PACF
            </div>
          );
        }
        return (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Plot
              data={[
                {
                  x: acfPacfData.lags,
                  y: acfPacfData.acf,
                  type: 'bar',
                  name: 'ACF',
                  marker: { color: '#3b82f6' },
                },
                {
                  x: [acfPacfData.lags[0], acfPacfData.lags[acfPacfData.lags.length - 1]],
                  y: [acfPacfData.confBound, acfPacfData.confBound],
                  type: 'scatter',
                  mode: 'lines',
                  name: '95% CI',
                  line: { color: '#ef4444', dash: 'dash' },
                  showlegend: true,
                },
                {
                  x: [acfPacfData.lags[0], acfPacfData.lags[acfPacfData.lags.length - 1]],
                  y: [-acfPacfData.confBound, -acfPacfData.confBound],
                  type: 'scatter',
                  mode: 'lines',
                  name: '-95% CI',
                  line: { color: '#ef4444', dash: 'dash' },
                  showlegend: false,
                },
              ]}
              layout={{
                ...plotLayout,
                title: { text: 'Autocorrelation Function (ACF)' },
                xaxis: { ...plotLayout.xaxis, title: { text: 'Lag' } },
                yaxis: { ...plotLayout.yaxis, title: { text: 'Autocorrelation' }, range: [-1, 1] },
                showlegend: true,
                bargap: 0.3,
              }}
              config={{ responsive: true }}
              style={{ width: '100%', height: '400px' }}
            />
            <Plot
              data={[
                {
                  x: acfPacfData.lags.slice(1),
                  y: acfPacfData.pacf.slice(1),
                  type: 'bar',
                  name: 'PACF',
                  marker: { color: '#10b981' },
                },
                {
                  x: [1, acfPacfData.lags[acfPacfData.lags.length - 1]],
                  y: [acfPacfData.confBound, acfPacfData.confBound],
                  type: 'scatter',
                  mode: 'lines',
                  name: '95% CI',
                  line: { color: '#ef4444', dash: 'dash' },
                  showlegend: true,
                },
                {
                  x: [1, acfPacfData.lags[acfPacfData.lags.length - 1]],
                  y: [-acfPacfData.confBound, -acfPacfData.confBound],
                  type: 'scatter',
                  mode: 'lines',
                  name: '-95% CI',
                  line: { color: '#ef4444', dash: 'dash' },
                  showlegend: false,
                },
              ]}
              layout={{
                ...plotLayout,
                title: { text: 'Partial Autocorrelation Function (PACF)' },
                xaxis: { ...plotLayout.xaxis, title: { text: 'Lag' } },
                yaxis: { ...plotLayout.yaxis, title: { text: 'Partial Autocorrelation' }, range: [-1, 1] },
                showlegend: true,
                bargap: 0.3,
              }}
              config={{ responsive: true }}
              style={{ width: '100%', height: '400px' }}
            />
          </div>
        );

      case 'partial_resid': {
        const models =
          compareModels && compareModels.length > 0
            ? compareModels
            : [{ id: modelId, label: modelId }];
        return <PartialResidualView jobId={jobId} models={models} />;
      }

      case 'shap_temporal': {
        const models =
          compareModels && compareModels.length > 0
            ? compareModels
            : [{ id: modelId, label: modelId }];
        return <ShapTemporalView jobId={jobId} models={models} />;
      }

      case 'shap_summary':
        if (!featureImportanceData) {
          return (
            <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
              <AlertCircle className="w-5 h-5 mr-2" />
              No coefficient data available for feature importance
            </div>
          );
        }
        return (
          <Plot
            data={[
              {
                x: featureImportanceData.values.slice().reverse(),
                y: featureImportanceData.variables.slice().reverse(),
                type: 'bar',
                orientation: 'h',
                marker: {
                  color: featureImportanceData.values.slice().reverse().map((_, i, arr) => {
                    const t = i / Math.max(arr.length - 1, 1);
                    return `rgb(${Math.round(16 + t * 59)}, ${Math.round(185 - t * 117)}, ${Math.round(129 - t * 61)})`;
                  }),
                },
              },
            ]}
            layout={{
              ...plotLayout,
              title: { text: 'Feature Importance (|Coefficient|)' },
              xaxis: { ...plotLayout.xaxis, title: { text: 'Importance' } },
              yaxis: { ...plotLayout.yaxis, automargin: true },
              margin: { ...plotLayout.margin, l: 150 },
            }}
            config={{ responsive: true }}
            style={{ width: '100%', height: `${Math.max(400, featureImportanceData.variables.length * 25)}px` }}
          />
        );

      case 'scatterplot':
        return (
          <Plot
            data={scatterData}
            layout={{
              ...plotLayout,
              title: { text: 'Predicted vs Actual' },
              xaxis: { ...plotLayout.xaxis, title: { text: 'Actual' } },
              yaxis: { ...plotLayout.yaxis, title: { text: 'Predicted' } },
            }}
            config={{ responsive: true }}
            style={{ width: '100%', height: '500px' }}
          />
        );

      default: {
        const uncovered: never = analysisView;
        return uncovered;
      }
    }
  }

  return (
    <div className="space-y-4">
      {/* Analysis Plot — full width */}
      <Card>
        <CardHeader>
          <Target className="w-4 h-4" />
          Model Analysis
          <div className="ml-auto flex gap-1 flex-wrap">
            {ANALYSIS_VIEWS.map((view) => (
              <Button
                key={view.key}
                variant={analysisView === view.key ? 'primary' : 'ghost'}
                size="sm"
                onClick={() => setAnalysisView(view.key)}
              >
                {view.label}
              </Button>
            ))}
          </div>
        </CardHeader>
        <CardContent>
          {renderPlot()}
        </CardContent>
      </Card>

      {/* Coefficients + Hyperparameters — full width below plots */}
      {(modelCoefs.length > 0 || hyperparams.length > 0) && (
        <div className={`grid grid-cols-1 ${modelCoefs.length > 0 && hyperparams.length > 0 ? 'lg:grid-cols-3' : ''} gap-4`}>
          {/* Coefficients Table — spans 2 cols when hyperparams present */}
          {modelCoefs.length > 0 && (
            <Card className={hyperparams.length > 0 ? 'lg:col-span-2' : ''}>
              <CardHeader>
                <Table2 className="w-4 h-4" />
                Coefficients
                <Badge variant="outline" size="sm" className="ml-2">{modelCoefs.length}</Badge>
              </CardHeader>
              <CardContent>
                <div className="max-h-80 overflow-y-auto overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead className="sticky top-0 bg-[var(--bg-secondary)] z-10">
                      <tr className="border-b border-[var(--border-primary)]">
                        <th className="text-left py-1 px-2 text-[var(--text-muted)] whitespace-nowrap">Variable</th>
                        <th className="text-right py-1 px-2 text-[var(--text-muted)] whitespace-nowrap">Coef</th>
                        <th className="text-right py-1 px-2 text-[var(--text-muted)] whitespace-nowrap">Std Err</th>
                        <th className="text-right py-1 px-2 text-[var(--text-muted)] whitespace-nowrap">
                          <span className="inline-flex items-center gap-1">P-Val <MetricTooltip metric="p_value" /></span>
                        </th>
                        <th className="text-right py-1 px-2 text-[var(--text-muted)] whitespace-nowrap">
                          <span className="inline-flex items-center gap-1">VIF <MetricTooltip metric="vif" /></span>
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {modelCoefs.map((coef, idx) => (
                        <tr key={`${coef.variable}-${idx}`} className="border-b border-[var(--border-primary)]">
                          <td className="py-1 px-2 font-mono text-xs whitespace-nowrap">{coef.variable}</td>
                          <td className="py-1 px-2 text-right tabular-nums">{typeof coef.coefficient === 'number' && !isNaN(coef.coefficient) ? coef.coefficient.toFixed(4) : '-'}</td>
                          <td className="py-1 px-2 text-right text-[var(--text-muted)] tabular-nums">
                            {typeof coef.std_error === 'number' && !isNaN(coef.std_error) ? coef.std_error.toFixed(4) : '-'}
                          </td>
                          <td className="py-1 px-2 text-right">
                            {typeof coef.p_value === 'number' && !isNaN(coef.p_value) ? (
                              <span
                                className="inline-block px-1 rounded text-xs tabular-nums"
                                style={{
                                  backgroundColor: coef.p_value < 0.05 ? 'rgba(16,185,129,0.2)' : coef.p_value < 0.1 ? 'rgba(245,158,11,0.2)' : 'rgba(239,68,68,0.2)',
                                  color: getMetricColor(coef.p_value, 'p_value', isDark),
                                }}
                              >
                                {formatMetricValue(coef.p_value, 'p_value')}
                              </span>
                            ) : '-'}
                          </td>
                          <td className="py-1 px-2 text-right">
                            {typeof coef.vif === 'number' && !isNaN(coef.vif) ? (
                              <span
                                className="inline-block px-1 rounded text-xs tabular-nums"
                                style={{
                                  backgroundColor: coef.vif < 5 ? 'rgba(16,185,129,0.2)' : coef.vif < 10 ? 'rgba(245,158,11,0.2)' : 'rgba(239,68,68,0.2)',
                                  color: getMetricColor(coef.vif, 'vif', isDark),
                                }}
                              >
                                {coef.vif.toFixed(2)}
                              </span>
                            ) : '-'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>
          )}

          {/* Hyperparameters Table */}
          {hyperparams.length > 0 && (
            <Card className={modelCoefs.length === 0 ? 'lg:col-span-3' : ''}>
              <CardHeader>
                <SlidersHorizontal className="w-4 h-4" />
                Hyperparameters
                {engineName && <Badge variant="outline" size="sm" className="ml-2">{engineName}</Badge>}
              </CardHeader>
              <CardContent>
                <div className="max-h-80 overflow-y-auto">
                  <table className="w-full text-sm">
                    <thead className="sticky top-0 bg-[var(--bg-secondary)] z-10">
                      <tr className="border-b border-[var(--border-primary)]">
                        <th className="text-left py-1 px-2 text-[var(--text-muted)]">Parameter</th>
                        <th className="text-right py-1 px-2 text-[var(--text-muted)]">Value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {hyperparams.map((hp) => {
                        const val = hp.value;
                        let display: string;
                        if (val == null || val === 'None' || val === 'null') {
                          display = '-';
                        } else if (typeof val === 'number') {
                          display = Number.isInteger(val) ? String(val) : val.toFixed(4);
                        } else if (typeof val === 'boolean') {
                          display = String(val);
                        } else {
                          display = String(val);
                        }
                        return (
                          <tr key={hp.name} className="border-b border-[var(--border-primary)]">
                            <td className="py-1 px-2 font-mono text-xs">{hp.name}</td>
                            <td className="py-1 px-2 text-right tabular-nums">{display}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>
          )}
        </div>
      )}

    </div>
  );
}
