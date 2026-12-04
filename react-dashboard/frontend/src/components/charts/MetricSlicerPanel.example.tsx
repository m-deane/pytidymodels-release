/**
 * Usage Example for MetricSlicerPanel
 *
 * This example demonstrates how to integrate the MetricSlicerPanel
 * component into a Model Comparison view.
 */

import { useState, useMemo } from 'react';
import { MetricSlicerPanel } from './MetricSlicerPanel';
import { filterModelsBySlicers } from './filterModelsBySlicers';
import type { ModelStats } from '../../types/modelResults';

// Example mock data
const MOCK_MODEL_STATS: ModelStats[] = [
  {
    model_id: 'model1',
    model: 'Linear Regression',
    wflow_id: 'wf1',
    test_smape: 12.5,
    test_rmse: 2.3,
    test_rsq: 0.85,
    train_smape: 10.2,
    train_rmse: 1.9,
    train_rsq: 0.89,
    durbin_watson: 1.95,
    max_p_value: 0.03,
    max_vif: 2.1,
    aic: 234.5,
    bic: 245.2,
  },
  {
    model_id: 'model2',
    model: 'Random Forest',
    wflow_id: 'wf1',
    test_smape: 8.7,
    test_rmse: 1.6,
    test_rsq: 0.92,
    train_smape: 5.3,
    train_rmse: 1.2,
    train_rsq: 0.96,
    durbin_watson: 2.1,
    max_p_value: 0.01,
    max_vif: 1.5,
    aic: 198.3,
    bic: 212.1,
  },
  {
    model_id: 'model3',
    model: 'XGBoost',
    wflow_id: 'wf1',
    test_smape: 9.2,
    test_rmse: 1.8,
    test_rsq: 0.90,
    train_smape: 6.1,
    train_rmse: 1.4,
    train_rsq: 0.94,
    durbin_watson: 2.0,
    max_p_value: 0.02,
    max_vif: 1.8,
    aic: 205.7,
    bic: 218.4,
  },
  {
    model_id: 'model4',
    model: 'ARIMA',
    wflow_id: 'wf2',
    test_smape: 15.3,
    test_rmse: 3.1,
    test_rsq: 0.78,
    train_smape: 12.8,
    train_rmse: 2.7,
    train_rsq: 0.82,
    durbin_watson: 1.85,
    max_p_value: 0.08,
    max_vif: 3.2,
    aic: 267.9,
    bic: 281.5,
  },
  {
    model_id: 'model5',
    model: 'Prophet',
    wflow_id: 'wf2',
    test_smape: 11.4,
    test_rmse: 2.1,
    test_rsq: 0.87,
    train_smape: 9.6,
    train_rmse: 1.8,
    train_rsq: 0.91,
    durbin_watson: 2.05,
    max_p_value: 0.04,
    max_vif: 2.3,
    aic: 228.4,
    bic: 242.7,
  },
];

export function MetricSlicerPanelExample() {
  const [selectedMetrics, setSelectedMetrics] = useState<string[]>([
    'test_smape',
    'test_rsq',
    'durbin_watson',
  ]);

  const [slicerRanges, setSlicerRanges] = useState<Record<string, [number, number]>>({});

  const [isDark, setIsDark] = useState(true);

  // Filter models based on slicer ranges
  const filteredModels = useMemo(() => {
    return filterModelsBySlicers(MOCK_MODEL_STATS, slicerRanges);
  }, [slicerRanges]);

  // Count active filters
  const activeFilterCount = Object.keys(slicerRanges).length;

  return (
    <div className="p-6 space-y-4">
      {/* Theme Toggle */}
      <div className="flex justify-between items-center">
        <h1 className="text-2xl font-bold" style={{ color: 'var(--on-surface)' }}>
          Metric Slicer Panel Example
        </h1>
        <button
          onClick={() => setIsDark(!isDark)}
          className="px-4 py-2 rounded"
          style={{
            backgroundColor: isDark ? 'rgba(71, 85, 105, 0.5)' : 'rgba(226, 232, 240, 0.8)',
            color: 'var(--on-surface)',
          }}
        >
          Toggle Theme ({isDark ? 'Dark' : 'Light'})
        </button>
      </div>

      {/* Status Bar */}
      <div
        className="p-3 rounded"
        style={{
          backgroundColor: isDark ? 'rgba(30, 41, 59, 0.4)' : 'rgba(241, 245, 249, 0.6)',
          border: `1px solid ${isDark ? 'rgba(71, 85, 105, 0.5)' : 'rgba(226, 232, 240, 0.8)'}`,
        }}
      >
        <div className="flex items-center justify-between">
          <div>
            <span style={{ color: 'var(--on-surface-muted)', fontSize: '14px' }}>
              Showing{' '}
              <span className="font-bold" style={{ color: '#10b981' }}>
                {filteredModels.length}
              </span>{' '}
              of{' '}
              <span className="font-bold">{MOCK_MODEL_STATS.length}</span> models
            </span>
          </div>
          <div>
            <span style={{ color: 'var(--muted)', fontSize: '12px' }}>
              {activeFilterCount} active filter{activeFilterCount !== 1 ? 's' : ''}
            </span>
          </div>
        </div>
      </div>

      {/* Metric Slicer Panel */}
      <MetricSlicerPanel
        modelStats={MOCK_MODEL_STATS}
        selectedMetrics={selectedMetrics}
        onSelectedMetricsChange={setSelectedMetrics}
        slicerRanges={slicerRanges}
        onSlicerRangesChange={setSlicerRanges}
        isDark={isDark}
      />

      {/* Filtered Models Table */}
      <div
        className="rounded overflow-hidden"
        style={{
          backgroundColor: isDark ? 'rgba(30, 41, 59, 0.4)' : 'rgba(255, 255, 255, 0.8)',
          border: `1px solid ${isDark ? 'rgba(71, 85, 105, 0.5)' : 'rgba(226, 232, 240, 0.8)'}`,
        }}
      >
        <table className="w-full text-sm">
          <thead>
            <tr
              style={{
                backgroundColor: 'color-mix(in srgb, var(--background) 80%, transparent)',
                borderBottom: `1px solid ${isDark ? 'rgba(71, 85, 105, 0.5)' : 'rgba(226, 232, 240, 0.8)'}`,
              }}
            >
              <th className="px-4 py-2 text-left" style={{ color: 'var(--on-surface-muted)' }}>
                Model
              </th>
              <th className="px-4 py-2 text-right" style={{ color: 'var(--on-surface-muted)' }}>
                Test SMAPE
              </th>
              <th className="px-4 py-2 text-right" style={{ color: 'var(--on-surface-muted)' }}>
                Test R²
              </th>
              <th className="px-4 py-2 text-right" style={{ color: 'var(--on-surface-muted)' }}>
                Durbin-Watson
              </th>
              <th className="px-4 py-2 text-right" style={{ color: 'var(--on-surface-muted)' }}>
                AIC
              </th>
            </tr>
          </thead>
          <tbody>
            {filteredModels.map((model, idx) => (
              <tr
                key={model.model_id}
                style={{
                  backgroundColor:
                    idx % 2 === 0
                      ? isDark
                        ? 'rgba(30, 41, 59, 0.2)'
                        : 'rgba(248, 250, 252, 0.4)'
                      : 'transparent',
                }}
              >
                <td className="px-4 py-2" style={{ color: 'var(--on-surface)' }}>
                  {model.model}
                </td>
                <td className="px-4 py-2 text-right" style={{ color: 'var(--on-surface-muted)' }}>
                  {model.test_smape?.toFixed(1)}%
                </td>
                <td className="px-4 py-2 text-right" style={{ color: 'var(--on-surface-muted)' }}>
                  {model.test_rsq?.toFixed(3)}
                </td>
                <td className="px-4 py-2 text-right" style={{ color: 'var(--on-surface-muted)' }}>
                  {model.durbin_watson?.toFixed(2)}
                </td>
                <td className="px-4 py-2 text-right" style={{ color: 'var(--on-surface-muted)' }}>
                  {model.aic?.toFixed(1)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        {filteredModels.length === 0 && (
          <div className="p-8 text-center">
            <p style={{ color: 'var(--muted)' }}>
              No models match the current filter criteria
            </p>
            <button
              onClick={() => setSlicerRanges({})}
              className="mt-4 px-4 py-2 rounded"
              style={{
                backgroundColor: 'rgba(16, 185, 129, 0.2)',
                color: '#10b981',
                border: '1px solid rgba(16, 185, 129, 0.5)',
              }}
            >
              Reset Filters
            </button>
          </div>
        )}
      </div>

      {/* Debug Info */}
      <details className="text-xs" style={{ color: 'var(--muted)' }}>
        <summary className="cursor-pointer hover:text-emerald-400">
          Debug Info (click to expand)
        </summary>
        <pre className="mt-2 p-2 rounded overflow-auto" style={{ backgroundColor: 'color-mix(in srgb, var(--background) 80%, transparent)' }}>
          {JSON.stringify(
            {
              selectedMetrics,
              slicerRanges,
              filteredModelCount: filteredModels.length,
              totalModels: MOCK_MODEL_STATS.length,
            },
            null,
            2
          )}
        </pre>
      </details>
    </div>
  );
}

export default MetricSlicerPanelExample;
